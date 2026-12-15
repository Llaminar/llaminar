/**
 * @file ROCmFlashAttentionKernels.hip
 * @brief Ordered-wave HIP device kernels for Flash Attention 2 and Flash Decoding.
 *
 * This file contains the HIP device kernels and extern "C" wrapper functions
 * called from the C++ implementation file.
 *
 * Physical launch tiles bind the admitted participant's LDS limit before
 * capture. Existing compiled tile sets and ordered arithmetic remain unchanged.
 *
 * Algorithms implemented:
 * - Flash Attention 2: Tiled attention with online softmax
 *   - Uses v_dot2_f32_f16 for native FP16 dot products with FP32 accumulation
 *   - Geometry-owned LDS buffering and aligned cooperative vector copies
 *   - Three resident context workgroups via nonoverlapping K/V LDS lifetimes
 *   - Four resident native-half M512 query groups with register-owned scores
 *   - XOR Q/K tiles preserve every operand and canonical FP32 reduction order
 *   - Query scans retain concurrent K/V loads; reducer scales are shared by stripes
 *   - Fully valid context P/V tiles unroll four ordered keys without changing
 *     FP32 accumulation, masked-tile semantics or three-workgroup residency
 *   - Explicit wavefront reductions via DPP
 *   - Native gfx1100 four-plane WMMA retains the ordered half-dot Q/K contract
 * - Flash Decoding: Split-K parallelism for single-token decode
 *   - Compile immutable 256-dimension geometry into the decode body.
 *   - Retain FP16 query operands in registers and advance native ring rows
 *     without repeating integer division for every historical token.
 *   - Ordinary and grouped rows share the same ordered parallel reduction,
 *     including deterministic mode; there is no serial-only policy branch.
 *   - Explicit grouped gfx1100 WMMA preserves all original score lanes in LDS,
 *     including independent row splits/rings and lane-specific NaN payloads.
 *
 * MI50 Optimization Strategy:
 *   1. Maximize LDS utilization (64KB per CU)
 *   2. Use FP16 packed math where possible for 2x ALU throughput
 *   3. Wavefront-wide reductions using __shfl_xor (DPP under the hood)
 *   4. Balance VGPR usage for occupancy (256 VGPRs per wavefront limit)
 *   5. Explicit prefetching via buffer load instructions
 *
 * @author David Sanftenberg
 * Physical device limits are immutable inventory facts, without an ordinal cap
 * or a lazy MI50-only cache; compiled wave/reduction contracts remain separate.
 */

#include "backends/rocm/ROCmHardwareMetadata.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include "../../attention/AttentionDeviceParams.h"
#include "ROCmFlashAttentionLaunchPolicy.h"
#include "ROCmFlashAttentionQK.h"
#include "ROCmVerifierAttentionWmma.h"
#include "ROCmFlashAttentionPrefillTiled.cuh"
#include "../../common/KVHadamardQ81Contract.h"
#include "../../../tensors/BlockStructures.h"
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <limits>
#include <type_traits>

#include "../../../backends/rocm/HipDeviceGuard.h"
#include "../../../utils/DebugEnv.h"

namespace llaminar2::rocm
{
namespace
{
thread_local FlashAttentionQKEngine recording_qk_engine = FlashAttentionQKEngine::Automatic;
thread_local VerifierAttentionEngine recording_verifier_engine = VerifierAttentionEngine::Automatic;
}
ScopedFlashAttentionQKEngine::ScopedFlashAttentionQKEngine(FlashAttentionQKEngine engine)
    : previous_(recording_qk_engine)
{
    switch (engine)
    {
    case FlashAttentionQKEngine::Automatic:
    case FlashAttentionQKEngine::OrderedDot2:
    case FlashAttentionQKEngine::WmmaFourPlane:
    case FlashAttentionQKEngine::ContextAdaptive: recording_qk_engine = engine; return;
    }
    throw std::invalid_argument("unknown ROCm attention Q/K engine");
}
ScopedFlashAttentionQKEngine::~ScopedFlashAttentionQKEngine() { recording_qk_engine = previous_; }

/** @copydoc ScopedVerifierAttentionEngine::ScopedVerifierAttentionEngine */
ScopedVerifierAttentionEngine::ScopedVerifierAttentionEngine(VerifierAttentionEngine engine)
    : previous_(recording_verifier_engine)
{
    switch (engine)
    {
    case VerifierAttentionEngine::Automatic:
    case VerifierAttentionEngine::OrderedDot2:
    case VerifierAttentionEngine::WmmaLaneExact: recording_verifier_engine = engine; return;
    }
    throw std::invalid_argument("unknown ROCm grouped verifier attention engine");
}
/** @copydoc ScopedVerifierAttentionEngine::~ScopedVerifierAttentionEngine */
ScopedVerifierAttentionEngine::~ScopedVerifierAttentionEngine() { recording_verifier_engine = previous_; }
}

namespace
{
    // =========================================================================
    // Constants - MI50 Specific
    // =========================================================================

    // Wavefront size on GCN/CDNA architectures
    constexpr int WAVEFRONT_SIZE = 64;

    /// Maximum compact verifier rows represented by DEVICE_PARAMS.
    constexpr int MAX_DYNAMIC_ATTENTION_PARAM_ROWS =
        llaminar2::attention::kMaxGroupedVerifierAttentionRows;

    // =========================================================================
    // KV Cache Type Tags for Template Dispatch
    // =========================================================================
    //
    // The decode kernel is templated on KV_TYPE so it can read K/V
    // directly in their native storage format.
    //   FP32: K/V are float*    (4 bytes/element) — baseline
    //   FP16: K/V are __half*   (2 bytes/element) — 2× BW savings + fdot2
    //   BF16: K/V are hip_bfloat16* (2 bytes/element) — native FP32 conversion
    //   Q8_1: K/V are Q8_1Block* (36 bytes/32 elements) — ~3.5× BW savings
    enum class KVTypeTag { FP32, FP16, BF16, Q8_1 };

    /**
     * @brief Derive graph-captured attention params from live KV cache count.
     *
     * This tiny helper runs in graph order immediately before attention, after
     * KV append has advanced the device-owned cache count. The resulting
     * `AttentionDeviceParams` block remains device-owned through MTP replay.
     */
    __global__ void hip_derive_attention_params_from_cached_tokens_kernel(
        llaminar2::attention::AttentionDeviceParams *__restrict__ out,
        const int *__restrict__ post_append_cached_tokens,
        int seq_len,
        int query_rows,
        int kv_stride,
        const int *__restrict__ active_query_rows_device,
        const int *__restrict__ ring_head_device,
        int ring_capacity)
    {
        const int row = static_cast<int>(threadIdx.x);
        if (!out || !post_append_cached_tokens || row >= query_rows)
            return;

        const int raw_kv_len = *post_append_cached_tokens;
        const int kv_len = raw_kv_len > 1 ? raw_kv_len : 1;
        const int launch_seq_len = seq_len > 1 ? seq_len : 1;
        const int raw_logical_seq_len = active_query_rows_device
                                            ? *active_query_rows_device
                                            : launch_seq_len;
        const int logical_seq_len =
            raw_logical_seq_len > 1
                ? (raw_logical_seq_len < launch_seq_len
                       ? raw_logical_seq_len
                       : launch_seq_len)
                : 1;
        int ring_row_origin = 0;
        if (ring_head_device && ring_capacity > 0)
        {
            ring_row_origin = (*ring_head_device - kv_len) % ring_capacity;
            if (ring_row_origin < 0)
                ring_row_origin += ring_capacity;
        }

        /*
         * Ordinary prefill and M=1 decode share one parameter record across the
         * launch.  The attention kernel owns per-query causal masking, so this
         * record exposes the full resident KV span and identifies only the first
         * query's absolute position.  Multiple records instead denote grouped
         * verifier rows and intentionally shorten the visible prefix per row.
         */
        if (query_rows == 1)
        {
            out[0].kv_len = kv_len;
            out[0].kv_stride = kv_stride > kv_len ? kv_stride : kv_len;
            const int base_position = kv_len - logical_seq_len;
            out[0].position_offset = base_position > 0 ? base_position : 0;
            out[0].mask_stride = kv_len;
            out[0].ring_row_origin = ring_row_origin;
            out[0].ring_row_capacity = ring_head_device ? ring_capacity : 0;
            return;
        }

        const int grouped_logical_seq_len =
            logical_seq_len < query_rows ? logical_seq_len : query_rows;
        if (row >= grouped_logical_seq_len)
        {
            out[row].kv_len = 1;
            out[row].kv_stride = kv_stride > kv_len ? kv_stride : kv_len;
            out[row].position_offset = 0;
            out[row].mask_stride = 1;
            out[row].ring_row_origin = ring_row_origin;
            out[row].ring_row_capacity = ring_head_device ? ring_capacity : 0;
            return;
        }
        const int base_position_raw = kv_len - grouped_logical_seq_len;
        const int base_position = base_position_raw > 0 ? base_position_raw : 0;
        const int row_kv_len_raw =
            kv_len - (grouped_logical_seq_len - 1 - row);
        const int row_kv_len = row_kv_len_raw > 1 ? row_kv_len_raw : 1;
        out[row].kv_len = row_kv_len;
        out[row].kv_stride = kv_stride > kv_len ? kv_stride : kv_len;
        out[row].position_offset = base_position + row;
        out[row].mask_stride = kv_len;
        out[row].ring_row_origin = ring_row_origin;
        out[row].ring_row_capacity = ring_head_device ? ring_capacity : 0;
    }

    /**
     * @brief Materialize explicit attention geometry directly in device memory.
     *
     * This is the stream-owned counterpart to the device-count path above for
     * eager tests and callers that already possess fixed launch geometry.  A
     * tiny HIP kernel writes the canonical parameter records, so capture never
     * depends on a pinned host allocation or an H2D parameter transfer.
     *
     * Earlier verifier rows expose successively shorter KV prefixes, matching
     * independent serial decode calls byte for byte.  Absolute positions still
     * advance from @p position_offset and all rows share the full KV mask
     * stride supplied by @p kv_len.
     */
    __global__ void hip_write_attention_params_from_geometry_kernel(
        llaminar2::attention::AttentionDeviceParams *__restrict__ out,
        int kv_len,
        int kv_stride,
        int position_offset,
        int query_rows)
    {
        const int row = static_cast<int>(threadIdx.x);
        if (!out || row >= query_rows)
            return;

        const int row_kv_len_raw = kv_len - (query_rows - 1 - row);
        const int row_kv_len = row_kv_len_raw > 1 ? row_kv_len_raw : 1;
        out[row].kv_len = row_kv_len;
        out[row].kv_stride = kv_stride > kv_len ? kv_stride : kv_len;
        out[row].position_offset = position_offset + row;
        out[row].mask_stride = kv_len;
        out[row].ring_row_origin = 0;
        out[row].ring_row_capacity = 0;
    }

    /**
     * @brief Derive request-major attention metadata from canonical device counts.
     *
     * The resident request cache exposes one post-append token count per
     * request.  A request may contribute several compact verifier rows, so an
     * earlier row must see a shorter prefix than the final row.  Flattening the
     * request/query coordinates here keeps that visibility rule entirely on
     * the execution stream and makes the operation legal inside HIP graph
     * capture and replay.
     *
     * @param out Device workspace containing one parameter record per flat row.
     * @param post_append_cached_tokens Contiguous cache-owned request counts.
     * @param request_count Number of independent request cache banks.
     * @param query_rows Number of consecutive decode rows owned by each request.
     */
    __global__ void hip_derive_attention_params_from_request_counts_kernel(
        llaminar2::attention::AttentionDeviceParams *__restrict__ out,
        const int *__restrict__ post_append_cached_tokens,
        int request_count,
        int query_rows,
        int kv_stride)
    {
        const int flat_row = static_cast<int>(threadIdx.x);
        const int total_rows = request_count * query_rows;
        if (!out || !post_append_cached_tokens || flat_row >= total_rows)
            return;

        const int request = flat_row / query_rows;
        const int query_row = flat_row - request * query_rows;
        const int raw_post_append_kv_len = post_append_cached_tokens[request];
        const int post_append_kv_len =
            raw_post_append_kv_len > 1 ? raw_post_append_kv_len : 1;
        const int base_position_raw = post_append_kv_len - query_rows;
        const int base_position = base_position_raw > 0 ? base_position_raw : 0;
        const int row_kv_len_raw =
            post_append_kv_len - (query_rows - 1 - query_row);
        const int row_kv_len = row_kv_len_raw > 1 ? row_kv_len_raw : 1;

        out[flat_row].kv_len = row_kv_len;
        out[flat_row].kv_stride =
            kv_stride > post_append_kv_len ? kv_stride : post_append_kv_len;
        out[flat_row].position_offset = base_position + query_row;
        out[flat_row].mask_stride = post_append_kv_len;
        out[flat_row].ring_row_origin = 0;
        out[flat_row].ring_row_capacity = 0;
    }

    // Hardware exponential helper is defined beside the decode implementation
    // and forward-declared here for the context reducer above prefill utilities.
    __device__ __forceinline__ float fast_expf(float x);

    /**
     * @brief Merge two scaled online-softmax terms with one fixed instruction order.
     *
     * gfx906 LLVM can otherwise choose a fused multiply-add in one kernel
     * specialization and two rounded operations in another. Calling this same
     * explicit primitive from direct FA2 and the context reducer makes physical
     * scheduling irrelevant to both output and denominator bytes.
     */
    __device__ __forceinline__ float merge_fa2_scaled_terms(
        float previous,
        float previous_scale,
        float partition,
        float partition_scale)
    {
        const float scaled_previous = previous * previous_scale;
        return fmaf(partition, partition_scale, scaled_previous);
    }

    /**
     * @brief Merge canonical ROCm FA2 context summaries in ascending K/V order.
     *
     * Phase one publishes an unnormalized `(m, l, O)` tuple for every logical
     * 256-key interval. Each lane below owns disjoint output dimensions and
     * traverses every live interval in the same ascending order. Dimension
     * striping changes occupancy only: there are no atomics, cross-workgroup
     * reductions, allocations, transfers, or stream synchronizations.
     *
     * The graph grid is fixed by the captured query geometry. Live partition
     * count comes directly from the device-owned attention parameter record,
     * so stale summary bytes above a shorter replay can never participate.
     *
     * @tparam DIMENSION_WAVEFRONTS Number of independent 64-dimension stripes
     *         assigned to one query-row/head reduction.
     */
    template <int DIMENSION_WAVEFRONTS>
    __global__ __launch_bounds__(256, 2)
    void flash_attention_2_context_reduce_mi50_kernel(
        const float *__restrict__ O_partial,
        const float *__restrict__ m_partial,
        const float *__restrict__ l_partial,
        float *__restrict__ O,
        int batch_size,
        int seq_len,
        int n_heads,
        int head_dim,
        int max_context_partitions,
        int device_direct_partition_limit,
        const llaminar2::attention::AttentionDeviceParams *__restrict__
            device_params)
    {
        constexpr int wavefronts_per_block =
            256 / WAVEFRONT_SIZE;
        static_assert(
            DIMENSION_WAVEFRONTS == 1 ||
                DIMENSION_WAVEFRONTS == 2 ||
                DIMENSION_WAVEFRONTS == 4,
            "MI50 FA2 reducer supports one, two, or four dimension wavefronts");
        static_assert(
            wavefronts_per_block % DIMENSION_WAVEFRONTS == 0,
            "Reducer dimension stripes must divide the physical workgroup");
        constexpr int rows_per_block =
            wavefronts_per_block / DIMENSION_WAVEFRONTS;

        const int live_kv_len = device_params->kv_len;
        const int live_partitions = min(
            max_context_partitions,
            max(
                1,
                (live_kv_len +
                 llaminar2::rocm::fa2_policy::
                     kROCmFA2CanonicalContextPartitionKeys -
                 1) /
                    llaminar2::rocm::fa2_policy::
                        kROCmFA2CanonicalContextPartitionKeys));
        if (live_partitions <= device_direct_partition_limit)
            return;

        const int wavefront = threadIdx.x / WAVEFRONT_SIZE;
        const int lane = threadIdx.x % WAVEFRONT_SIZE;
        const int row_in_block = wavefront / DIMENSION_WAVEFRONTS;
        const int dimension_wavefront =
            wavefront % DIMENSION_WAVEFRONTS;
        const int logical_row_blocks =
            (seq_len + rows_per_block - 1) / rows_per_block;
        const int blocks_per_batch = n_heads * logical_row_blocks;
        const int logical_blocks = batch_size * blocks_per_batch;

        /*
         * Grid width is an economy choice embedded at capture time. Each
         * physical workgroup strides disjoint logical row/head tasks, making
         * the grid persistent without introducing an atomic work queue. The
         * arithmetic performed for one output element is therefore identical
         * for every physical block count.
         */
        for (int logical_block = static_cast<int>(blockIdx.x);
             logical_block < logical_blocks;
             logical_block += static_cast<int>(gridDim.x))
        {
            const int batch = logical_block / blocks_per_batch;
            const int batch_block = logical_block % blocks_per_batch;
            const int head = batch_block / logical_row_blocks;
            const int row_block = batch_block % logical_row_blocks;
            const int query_row =
                row_block * rows_per_block + row_in_block;
            if (query_row >= seq_len)
                continue;

            const size_t scalar_base =
                ((static_cast<size_t>(batch) * seq_len + query_row) *
                     n_heads +
                 head) *
                max_context_partitions;
            float *O_row =
                O +
                ((static_cast<size_t>(batch) * seq_len + query_row) *
                     n_heads +
                 head) *
                    static_cast<size_t>(head_dim);

            // The ascending (m,l) fold is independent of output dimension.
            // Retain one accumulator per owned stripe and evaluate each scale
            // once; every output still consumes the same ordered FP32 FMA.
            constexpr int dimensions_per_lane =
                256 / (DIMENSION_WAVEFRONTS * WAVEFRONT_SIZE);
            const int first_dimension =
                dimension_wavefront * WAVEFRONT_SIZE + lane;
            if (first_dimension >= head_dim)
                continue;
            float merged_m = -FLT_MAX;
            float merged_l = 0.0f;
            float merged_output[dimensions_per_lane] = {};

            for (int partition = 0; partition < live_partitions; ++partition)
            {
                const size_t summary_index =
                    scalar_base + static_cast<size_t>(partition);
                const float partition_l = l_partial[summary_index];
                if (!(partition_l > 0.0f))
                    continue;
                const float partition_m = m_partial[summary_index];
                const float *partition_output =
                    O_partial + summary_index * static_cast<size_t>(head_dim);
                if (!(merged_l > 0.0f))
                {
                    merged_m = partition_m;
                    merged_l = partition_l;
                    #pragma unroll
                    for (int slot = 0; slot < dimensions_per_lane; ++slot)
                    {
                        const int dimension = first_dimension +
                            slot * DIMENSION_WAVEFRONTS * WAVEFRONT_SIZE;
                        if (dimension < head_dim)
                            merged_output[slot] = partition_output[dimension];
                    }
                    continue;
                }
                const float next_m = fmaxf(merged_m, partition_m);
                const float previous_scale = fast_expf(merged_m - next_m);
                const float partition_scale = fast_expf(partition_m - next_m);
                #pragma unroll
                for (int slot = 0; slot < dimensions_per_lane; ++slot)
                {
                    const int dimension = first_dimension +
                        slot * DIMENSION_WAVEFRONTS * WAVEFRONT_SIZE;
                    if (dimension < head_dim)
                    {
                        merged_output[slot] = merge_fa2_scaled_terms(
                            merged_output[slot], previous_scale,
                            partition_output[dimension], partition_scale);
                    }
                }
                merged_l = merge_fa2_scaled_terms(
                    merged_l, previous_scale, partition_l, partition_scale);
                merged_m = next_m;
            }

            // Match direct FA2's reciprocal-then-multiply rounding, including
            // empty masked rows. Invalid tail dimensions never touch output.
            const float inverse_l = merged_l > 0.0f ? 1.0f / merged_l : 0.0f;
            #pragma unroll
            for (int slot = 0; slot < dimensions_per_lane; ++slot)
            {
                const int dimension = first_dimension +
                    slot * DIMENSION_WAVEFRONTS * WAVEFRONT_SIZE;
                if (dimension < head_dim)
                    O_row[dimension] = merged_l > 0.0f
                        ? merged_output[slot] * inverse_l : 0.0f;
            }
        }
    }

    // =========================================================================
    // Flash Attention 2 Configuration for MI50
    // =========================================================================
    //
    // Key design decisions for MI50 (no Matrix Cores):
    //   1. Tile sizes chosen to balance LDS usage and occupancy
    //   2. Use vectorized FP16 for Q@K^T computation
    //   3. FP32 accumulation for numerical stability
    //   4. Double-buffered K/V loading to hide memory latency
    //
    // LDS Layout:
    //   Q_tile:    [TILE_Q, head_dim] in FP16
    //   K_buffer:  [2, TILE_KV, head_dim] in FP16 (double-buffered)
    //   V_buffer:  [2, TILE_KV, head_dim] in FP16 (double-buffered)
    //   Scores:    [TILE_Q, TILE_KV] in FP32
    //
    // =========================================================================

    // Tile sizes for prefill kernel
    // Chosen to fit comfortably in 64KB LDS with good occupancy
    constexpr int FA2_TILE_Q = 64;   // Q tile rows
    constexpr int FA2_TILE_KV = 64;  // KV tile rows

    // The launch policy owns the LDS layout used by both planning and kernels.
    // Eight half elements keep compiled rows aligned for wide vector traffic.
    constexpr int FA2_LDS_PAD_FP16 =
        llaminar2::rocm::fa2_policy::kROCmFA2QKVLDSPad;
    constexpr int FA2_LDS_PAD_FP32 =
        llaminar2::rocm::fa2_policy::kROCmFA2ScoreLDSPad;

    // Block configuration
    // We use 256 threads = 4 wavefronts per block for good occupancy
    constexpr int FA2_THREADS_PER_BLOCK = 256;
    constexpr int FA2_WAVEFRONTS_PER_BLOCK = FA2_THREADS_PER_BLOCK / WAVEFRONT_SIZE; // 4

    // =========================================================================
    // Flash Decoding Configuration for MI50
    // =========================================================================

    // Max splits supported by reduction kernel & Fused LBR shared-memory staging
    constexpr int FD_LEGACY_MAX_SPLITS =
        llaminar2::attention_workspace::kMaximumDecodeSplits;
    constexpr int FD_MAX_SPLITS_SUPPORTED =
        llaminar2::rocm::fa2_policy::kMaximumROCmGQADecodeSplits;

    constexpr int FD_TARGET_ELEMS_PER_SPLIT = 16384;

    // =========================================================================
    // Device Property Caching
    // =========================================================================

    // =========================================================================
    // HIP-specific Intrinsics and Helpers
    // =========================================================================

    /**
     * @brief Wavefront-wide reduction using DPP (Data Parallel Primitives)
     *
     * On AMD GPUs, __shfl_xor maps to DPP instructions for fast cross-lane ops.
     * Wavefront size is 64, so we need 6 steps for full reduction.
     */
    __device__ __forceinline__ float wavefrontReduceSum(float val)
    {
        // Butterfly reduction pattern for wavefront size 64
        for (int offset = WAVEFRONT_SIZE / 2; offset > 0; offset /= 2)
        {
            val += __shfl_xor(val, offset);
        }
        return val;
    }

    __device__ __forceinline__ float wavefrontReduceMax(float val)
    {
        for (int offset = WAVEFRONT_SIZE / 2; offset > 0; offset /= 2)
        {
            val = fmaxf(val, __shfl_xor(val, offset));
        }
        return val;
    }

    // exp2f(x * LOG2E) maps to hardware v_exp_f32 on GCN.
    // Forward-declared here so both prefill and decode kernels can use it.
    __device__ __forceinline__ float fast_expf(float x);

    /**
     * @brief Warp-level reduction of softmax state (m, l, O) for Flash Decoding
     *
     * Reduces across all 64 lanes in a wavefront.
     */
    __device__ void wavefrontReduceSoftmaxState(
        float &m, float &l, float *O, int head_dim)
    {
        for (int offset = WAVEFRONT_SIZE / 2; offset > 0; offset /= 2)
        {
            float other_m = __shfl_xor(m, offset);
            float other_l = __shfl_xor(l, offset);

            float m_new = fmaxf(m, other_m);
            float scale_self = expf(m - m_new);
            float scale_other = expf(other_m - m_new);

            l = scale_self * l + scale_other * other_l;

            for (int d = 0; d < head_dim; d++)
            {
                float other_O = __shfl_xor(O[d], offset);
                O[d] = scale_self * O[d] + scale_other * other_O;
            }

            m = m_new;
        }
    }

    /**
     * @brief Convert FP32 to FP16 using HIP intrinsics
     */
    __device__ __forceinline__ __half float_to_half(float x)
    {
        return __float2half(x);
    }

    /**
     * @brief Convert FP16 to FP32 using HIP intrinsics
     */
    __device__ __forceinline__ float half_to_float(__half x)
    {
        return __half2float(x);
    }

    // =========================================================================
    // Flash Attention 2 - Prefill Kernel for MI50
    // =========================================================================
    //
    // The ordered vector implementation serves gfx906; the explicitly selected
    // gfx1100 matrix implementation preserves its four-chain Q/K arithmetic.
    // Shared optimizations:
    //   1. Vectorized FP16 dot products (2 elements at a time)
    //   2. LDS buffering selected jointly with physical workgroup residency
    //   3. Online softmax to avoid materializing full attention matrix
    //   4. FP32 accumulators for numerical stability
    //
    // Grid: (n_heads, num_q_tiles, batch_size)
    // Block: (256,) threads = 4 wavefronts
    //
    // =========================================================================

    /**
     * @brief Compute LDS layout sizes for given head_dim
     */
    struct FA2LDSLayout
    {
        int q_tile_size;      // Q tile in FP16 with padding
        int kv_tile_size;     // K or V tile in FP16 with padding
        int scores_size;      // Scores tile in FP32 with padding
        int total_size;       // Total LDS bytes
        int q_stride;         // Q leading dimension
        int kv_stride;        // K/V leading dimension
        int scores_stride;    // Scores leading dimension

        /**
         * @brief Bind the exact register-score XOR Q/K storage lifetime.
         *
         * K retires before V overwrites the same 8KB plane. Vector Q/K retains
         * each score in its consumer lane. Native matrix Q/K briefly borrows
         * the retired K plane to transpose scores into those same lanes; it
         * needs no additional storage. The host validates this typed tile plan.
         */
        __host__ __device__ void computeRegisterScores()
        {
            q_stride=256;
            kv_stride=256;
            scores_stride=16;
            q_tile_size=16*256*sizeof(__half);
            kv_tile_size=q_tile_size;
            scores_size=0;
            total_size=q_tile_size+kv_tile_size;
        }


        /**
         * @brief Resolve the same LDS layout used by capture-time admission.
         * @param head_dim Width of a Q/K/V head.
         * @param tile_q Physical query rows in the compiled tile.
         * @param tile_kv Physical K/V rows in the compiled tile.
         * @param schedule Physical query/context reader lifetime.
         *
         * Buffer count and padding come from the launch policy. The launcher
         * compares total_size with its admitted tile before recording a graph.
         */
        __host__ __device__ void compute(int head_dim, int tile_q, int tile_kv,
            llaminar2::rocm::fa2_policy::ROCmFA2PrefillPhysicalMode schedule)
        {
            // Add padding to avoid bank conflicts
            q_stride = head_dim + FA2_LDS_PAD_FP16;
            kv_stride = head_dim + FA2_LDS_PAD_FP16;
            scores_stride = tile_kv + FA2_LDS_PAD_FP32;

            q_tile_size = tile_q * q_stride * sizeof(__half);
            kv_tile_size = tile_kv * kv_stride * sizeof(__half);
            scores_size = tile_q * scores_stride * sizeof(float);

            // The schedule owns each plane until its last consumer barrier.
            const int stages = llaminar2::rocm::fa2_policy::rocmFA2KVStages(
                head_dim, tile_q, tile_kv);
            total_size = q_tile_size + stages *
                llaminar2::rocm::fa2_policy::rocmFA2LiveKVPlanes(head_dim, tile_q, tile_kv, schedule) *
                kv_tile_size + scores_size;
        }
    };

    /**
     * @brief Load one logical KV element and convert it to the FP16 LDS format.
     *
     * The prefill kernel keeps K and V in their native cache representation
     * while they reside in HBM.  Conversion happens only as the live tile is
     * staged into LDS, preserving the bandwidth advantage of FP16 and Q8_1
     * caches without allocating a graph-unstable full-cache conversion buffer.
     *
     * @tparam KV_TYPE Physical cache representation selected at kernel launch.
     * @param source Beginning of the request-major native cache allocation.
     * @param logical_element Dense FP32-equivalent element index.  Q8_1 rows
     *        are block aligned because every supported head dimension is a
     *        multiple of the 32-element Q8_1 block width.
     * @return The requested value rounded to the FP16 arithmetic format used
     *         by the MI50 dot-product pipeline.
     */
    template <KVTypeTag KV_TYPE>
    __device__ __forceinline__ __half load_fa2_kv_element_as_half(
        const void *__restrict__ source,
        size_t logical_element)
    {
        if constexpr (KV_TYPE == KVTypeTag::FP32)
        {
            return float_to_half(static_cast<const float *>(source)[logical_element]);
        }
        else if constexpr (KV_TYPE == KVTypeTag::FP16)
        {
            return static_cast<const __half *>(source)[logical_element];
        }
        else if constexpr (KV_TYPE == KVTypeTag::BF16)
        {
            return float_to_half(
                static_cast<float>(
                    static_cast<const hip_bfloat16 *>(source)[logical_element]));
        }
        else
        {
            constexpr size_t ELEMENTS_PER_BLOCK = llaminar2::Q8_1Block::BLOCK_SIZE;
            const auto *blocks = static_cast<const llaminar2::Q8_1Block *>(source);
            const auto &block = blocks[logical_element / ELEMENTS_PER_BLOCK];
            const int element_in_block =
                static_cast<int>(logical_element % ELEMENTS_PER_BLOCK);
            const float scale = __half2float(
                *reinterpret_cast<const __half *>(&block.d));
            return float_to_half(scale * static_cast<float>(block.qs[element_in_block]));
        }
    }

    /**
     * @brief Load two adjacent KV values in the packed format consumed by fdot2.
     *
     * FP32 and FP16 caches retain vectorized global-memory reads.  Q8_1 uses
     * two scalar block lookups because its scale metadata is shared by 32
     * values; the resulting pair is still packed before entering LDS.
     */
    template <KVTypeTag KV_TYPE>
    __device__ __forceinline__ __half2 load_fa2_kv_pair_as_half2(
        const void *__restrict__ source,
        size_t logical_element)
    {
        if constexpr (KV_TYPE == KVTypeTag::FP32)
        {
            const float2 values = *reinterpret_cast<const float2 *>(
                static_cast<const float *>(source) + logical_element);
            return __float22half2_rn(values);
        }
        else if constexpr (KV_TYPE == KVTypeTag::FP16)
        {
            return *reinterpret_cast<const __half2 *>(
                static_cast<const __half *>(source) + logical_element);
        }
        else if constexpr (KV_TYPE == KVTypeTag::BF16)
        {
            return __halves2half2(
                load_fa2_kv_element_as_half<KV_TYPE>(source, logical_element),
                load_fa2_kv_element_as_half<KV_TYPE>(source, logical_element + 1));
        }
        else
        {
            return __halves2half2(
                load_fa2_kv_element_as_half<KV_TYPE>(source, logical_element),
                load_fa2_kv_element_as_half<KV_TYPE>(source, logical_element + 1));
        }
    }

    /**
     * @brief Map an admitted logical row into its native physical KV ring.
     * @param logical_row Live row in [0, ring_capacity), or a linear row.
     * @param ring_origin Canonical normalized physical origin.
     * @param ring_capacity Positive ring capacity, or zero for linear storage.
     * @return Physical row after at most one wrap.
     *
     * The cache count bounds every consumed logical row by physical capacity.
     * Unsigned addition also remains defined when two valid signed extents sum
     * above INT_MAX. Repeated integer division is unnecessary in each tile copy.
     */
    __device__ __forceinline__ unsigned fa2_physical_kv_row(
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
     * @brief Assign adjacent output pairs to each row lane.
     * @tparam THREADS_PER_ROW Number of cooperating lanes for one query.
     * @param lane Lane within that query row.
     * @param slot Private output-accumulator index.
     * @return Unique dimension owned by this lane/slot pair.
     *
     * Adjacent halves share one LDS word and feed two mixed FP32/FP16 FMAs.
     * The order of accumulation for each output dimension stays unchanged.
     * Both partial-summary publication and final output use this same map.
     */
    template <int THREADS_PER_ROW>
    __device__ __forceinline__ int fa2_output_dimension(int lane, int slot)
    {
        return (slot / 2) * THREADS_PER_ROW * 2 + lane * 2 + slot % 2;
    }

    /**
     * @brief Cooperatively publish one live K/V tile into its owned LDS pair.
     * @tparam KV_TYPE Native cache encoding consumed by this specialization.
     * @tparam STATIC_HEAD_DIM Compiled head width, or zero for generic geometry.
     * @param K Native key allocation.
     * @param V Native value allocation.
     * @param K_dst Destination key tile, owned until its consumer barrier.
     * @param V_dst Destination value tile, owned until its consumer barrier.
     * @param request_offset Element offset of the batch participant.
     * @param first_row First logical live row in this tile.
     * @param live_rows Exact live row count; capacity padding is never fetched.
     * @param n_kv_heads Native physical head count per row.
     * @param kv_head Participant-local or replicated GQA head index.
     * @param head_dim Width of one head.
     * @param lds_stride Padded LDS row stride in FP16 elements.
     * @param ring_origin Normalized native ring origin.
     * @param ring_capacity Ring capacity, or zero for linear storage.
     * @param tid Physical thread index in the admitted 256-thread block.
     *
     * The 256-wide FP16 specialization copies sixteen elements per lane with
     * aligned global/LDS vectors. Other encodings retain their exact conversion
     * and rounding operations. The caller owns the producer/consumer barriers;
     * this helper neither synchronizes nor changes online-softmax arithmetic.
     */
    template <KVTypeTag KV_TYPE>
    __host__ __device__ constexpr int kv_type_tag_to_kind()
    {
        if constexpr (KV_TYPE == KVTypeTag::FP32) return 0;
        else if constexpr (KV_TYPE == KVTypeTag::FP16) return 1;
        else if constexpr (KV_TYPE == KVTypeTag::BF16) return 2;
        else return 3;
    }

    template <KVTypeTag KV_TYPE, int STATIC_HEAD_DIM>
    __device__ __forceinline__ void load_fa2_kv_tile(
        const void *K, const void *V, __half *K_dst, __half *V_dst,
        size_t request_offset, int first_row, int live_rows, int n_kv_heads,
        int kv_head, int head_dim, int lds_stride,
        int ring_origin, int ring_capacity, int tid)
    {
        constexpr int threads =
            llaminar2::rocm::fa2_policy::kROCmFA2ThreadsPerBlock;
        if constexpr (STATIC_HEAD_DIM == 64 || STATIC_HEAD_DIM == 128 || STATIC_HEAD_DIM == 256)
        {
            constexpr int kv_kind = kv_type_tag_to_kind<KV_TYPE>();
            llaminar2::rocm::fa2_prefill_detail::loadFA2KVPlaneVectorized<kv_kind, STATIC_HEAD_DIM, false>(
                K, K_dst, request_offset, first_row, live_rows, n_kv_heads, kv_head,
                lds_stride, ring_origin, ring_capacity, tid);
            llaminar2::rocm::fa2_prefill_detail::loadFA2KVPlaneVectorized<kv_kind, STATIC_HEAD_DIM, false>(
                V, V_dst, request_offset, first_row, live_rows, n_kv_heads, kv_head,
                lds_stride, ring_origin, ring_capacity, tid);
        }
        else if ((head_dim & 1) == 0)
        {
            const int pairs_per_row = head_dim / 2;
            for (int i = tid; i < live_rows * pairs_per_row; i += threads)
            {
                const int row = i / pairs_per_row;
                const int dimension = (i % pairs_per_row) * 2;
                const unsigned physical_row = fa2_physical_kv_row(
                    first_row + row, ring_origin, ring_capacity);
                const size_t element = request_offset +
                    (static_cast<size_t>(physical_row) * n_kv_heads + kv_head) *
                        head_dim + dimension;
                reinterpret_cast<__half2 *>(
                    K_dst + row * lds_stride + dimension)[0] =
                    load_fa2_kv_pair_as_half2<KV_TYPE>(K, element);
                reinterpret_cast<__half2 *>(
                    V_dst + row * lds_stride + dimension)[0] =
                    load_fa2_kv_pair_as_half2<KV_TYPE>(V, element);
            }
        }
        else
        {
            for (int i = tid; i < live_rows * head_dim; i += threads)
            {
                const int row = i / head_dim;
                const int dimension = i % head_dim;
                const unsigned physical_row = fa2_physical_kv_row(
                    first_row + row, ring_origin, ring_capacity);
                const size_t element = request_offset +
                    (static_cast<size_t>(physical_row) * n_kv_heads + kv_head) *
                        head_dim + dimension;
                K_dst[row * lds_stride + dimension] =
                    load_fa2_kv_element_as_half<KV_TYPE>(K, element);
                V_dst[row * lds_stride + dimension] =
                    load_fa2_kv_element_as_half<KV_TYPE>(V, element);
            }
        }
    }

    /**
     * @brief Publish one native 256-wide plane into reusable shared LDS.
     * @tparam KV_TYPE Cache format with unchanged half-conversion arithmetic.
     * @param source Native key or value allocation for this phase.
     * @param destination LDS plane whose previous readers have retired.
     * @param request_offset Element offset of the batch participant.
     * @param first_row First logical row in the live tile.
     * @param live_rows Exact consumed row count; capacity padding is never fetched.
     * @param n_kv_heads Physical native head count per row.
     * @param kv_head Participant-local or replicated GQA head index.
     * @param lds_stride Padded LDS row stride in FP16 elements.
     * @param ring_origin Normalized ring origin.
     * @param ring_capacity Ring capacity, or zero for linear storage.
     * @param tid Thread index in the admitted 256-thread block.
     *
     * The caller owns the prior-reader and following publication barriers.
     * QK consumes K completely before V replaces the same physical LDS region.
     */
    template <KVTypeTag KV_TYPE, bool SWIZZLE_KEYS = false>
    __device__ __forceinline__ void load_fa2_wide_kv_plane(
        const void *source, __half *destination, size_t request_offset,
        int first_row, int live_rows, int n_kv_heads, int kv_head,
        int lds_stride, int ring_origin, int ring_capacity, int tid)
    {
        constexpr int kv_kind = kv_type_tag_to_kind<KV_TYPE>();
        llaminar2::rocm::fa2_prefill_detail::loadFA2KVPlaneVectorized<kv_kind, 256, SWIZZLE_KEYS>(
            source, destination, request_offset, first_row, live_rows, n_kv_heads, kv_head,
            SWIZZLE_KEYS ? 256 : lds_stride, ring_origin, ring_capacity, tid);
    }

    /**
     * @brief Compute the canonical four half-dot chains with native wave64 WMMA.
     *
     * Plane c gathers dimension 8*(k/2)+2*c+(k%2). Each K16 update therefore
     * appends eight adjacent pairs to one original fdot2 chain. Folding completed
     * planes in ascending order preserves every FP32 rounding point. One wave
     * produces the 16x16 score tile. Register-score readers borrow the retired
     * K plane for a short transpose; its barriers precede the existing V loader.
     *
     * @tparam REGISTER_SCORE_TILE Q/K use XOR pairs and scores return to owners.
     * @param query Persistent half query tile.
     * @param key Current half key tile; may be reused only after its last read.
     * @param scores Existing padded score matrix for the shared-score schedule.
     * @param layout Admitted Q/K/score strides.
     * @param query_rows Live rows in this query tile.
     * @param key_rows Live keys in this tile.
     * @param scale Canonical final FP32 score scale.
     * @param tid Workgroup lane, with exactly 256 threads participating.
     * @return Register-owned score, or zero for shared-score schedules.
     */
    template<bool REGISTER_SCORE_TILE>
    __device__ __forceinline__ float fa2_wmma_four_plane_qk(
        const __half *query, __half *key, float *scores,
        const FA2LDSLayout &layout, int query_rows, int key_rows, float scale, int tid)
    {
#if defined(__gfx1100__)
        static_assert(__builtin_amdgcn_is_invocable(__builtin_amdgcn_wmma_f32_16x16x16_f16_w64));
        using Half16 = _Float16 __attribute__((ext_vector_type(16)));
        using Float4 = float __attribute__((ext_vector_type(4)));
        float *destination = REGISTER_SCORE_TILE ? reinterpret_cast<float *>(key) : scores;
        const int score_stride = REGISTER_SCORE_TILE ? 16 : layout.scores_stride;
        if (tid < 64)
        {
            const int row = tid % 16;
            const auto *q = reinterpret_cast<const unsigned *>(query + row * layout.q_stride);
            const auto *k = reinterpret_cast<const unsigned *>(key + row * layout.kv_stride);
            Float4 folded{};
            #pragma unroll
            for (int plane = 0; plane < 4; ++plane)
            {
                Float4 accumulator{};
                #pragma unroll
                for (int chunk = 0; chunk < 4; ++chunk)
                {
                    Half16 a{}, b{};
                    #pragma unroll
                    for (int pair = 0; pair < 8; ++pair)
                    {
                        const int logical_pair = chunk * 32 + pair * 4 + plane;
                        const int physical_pair = REGISTER_SCORE_TILE
                            ? logical_pair ^ ((row & 7) << 2) : logical_pair;
                        const _Float16_2 x = __builtin_bit_cast(_Float16_2,
                            row < query_rows ? q[physical_pair] : 0U);
                        const _Float16_2 y = __builtin_bit_cast(_Float16_2,
                            row < key_rows ? k[physical_pair] : 0U);
                        a[2 * pair] = x[0]; a[2 * pair + 1] = x[1];
                        b[2 * pair] = y[0]; b[2 * pair + 1] = y[1];
                    }
                    accumulator = __builtin_amdgcn_wmma_f32_16x16x16_f16_w64(a, b, accumulator);
                }
                // Assignment for plane zero preserves the original signed-zero
                // behavior; adding an artificial initial zero is not equivalent.
                if (plane == 0) folded = accumulator;
                else folded += accumulator;
            }
            #pragma unroll
            for (int element = 0; element < 4; ++element)
                destination[(element * 4 + tid / 16) * score_stride + row] = folded[element] * scale;
        }
        if constexpr (REGISTER_SCORE_TILE)
        {
            __syncthreads();
            // The caller's following barrier retires all transpose readers
            // before V overwrites the borrowed K plane.
            return destination[tid];
        }
#endif
        return 0.0f;
    }

    /**
     * @brief Evaluate a direct attention scan or canonical context summaries.
     *
     * The launch authority admits one 256-thread workgroup geometry. Context
     * workgroups stride logical head/query/partition tasks, retain Q in LDS
     * across their partitions, and publish disjoint summaries. Each partition
     * owns a fresh register softmax tuple; the separate ordered reducer keeps
     * the same arithmetic tree as the direct scan. All KV formats use the
     * same FP16 dot-product and FP32 accumulation contract on gfx906.
     *
     * @tparam KV_TYPE Physical cache element format.
     * @tparam THREADS_PER_ROW Lanes owning disjoint output dimensions per query.
     * @tparam STATIC_HEAD_DIM Admitted static head width, or zero for dynamic width.
     * @tparam STATIC_TILE_Q Static query tile, or zero for the supplied tile.
     * @tparam STATIC_TILE_KV Static key tile, or zero for the supplied tile.
     * @tparam WRITE_CONTEXT_PARTIAL Publish summaries instead of normalized output.
     * @tparam REGISTER_SCORE_TILE Retain scores in their P/V consumer lanes.
     * @tparam WMMA_FOUR_PLANE Use native matrix instructions with identical Q/K chains.
     * @tparam QK_POLICY Unconditional arithmetic or one uniform live-prefix choice.
     * @param Q FP32 query rows in batch/row/head/dimension order.
     * @param K Physical key-cache storage in KV_TYPE's layout.
     * @param V Physical value-cache storage in KV_TYPE's layout.
     * @param O Final FP32 output, also used by the direct ordered partition fold.
     * @param batch_size Admitted batch count.
     * @param seq_len Live query count.
     * @param kv_len Captured cache capacity, or live length without device_params.
     * @param n_heads Local query-head count.
     * @param n_kv_heads Physically available key/value heads.
     * @param head_dim Dynamic head width; static specializations use their width.
     * @param softmax_scale Scale applied after the ordered Q/K dot product.
     * @param causal Apply the absolute-position causal mask.
     * @param window_size Positive sliding-window radius, or zero for no window.
     * @param position_offset Absolute position of the first query without device_params.
     * @param device_params Optional device-owned live lengths and ring geometry.
     * @param mask Optional additive mask, indexed with the live mask stride.
     * @param tile_q Dynamic query-tile width.
     * @param tile_kv Dynamic key-tile width.
     * @param head_start Global query-head origin for replicated GQA caches.
     * @param gqa_n_rep Replicated GQA ratio, or zero for locally sharded heads.
     * @param O_partial Persistent unnormalized output summaries by logical partition.
     * @param m_partial Persistent summary maxima, published by row lane zero.
     * @param l_partial Persistent summary denominators, published by row lane zero.
     * @param max_context_partitions Admitted summary capacity per query/head.
     * @param context_partition_slots Physical persistent partition concurrency.
     * @param device_direct_partition_limit Device-live direct/context crossover.
     */
    template <KVTypeTag KV_TYPE,
              int THREADS_PER_ROW,
              int STATIC_HEAD_DIM = 0,
              int STATIC_TILE_Q = 0,
              int STATIC_TILE_KV = 0,
              bool WRITE_CONTEXT_PARTIAL = false, bool REGISTER_SCORE_TILE = false,
              llaminar2::rocm::FlashAttentionQKBranchPolicy QK_POLICY =
                  llaminar2::rocm::FlashAttentionQKBranchPolicy::Unconditional,
              bool WMMA_FOUR_PLANE = false>
    __global__ __launch_bounds__(
        256,
        REGISTER_SCORE_TILE
            ? 4
            : (((STATIC_HEAD_DIM == 128 && STATIC_TILE_Q == 64 && STATIC_TILE_KV == 32) ||
                (STATIC_HEAD_DIM == 64 && STATIC_TILE_Q == 64 && STATIC_TILE_KV == 64))
                   ? 1
                   : ((WRITE_CONTEXT_PARTIAL && KV_TYPE == KVTypeTag::Q8_1 && STATIC_HEAD_DIM == 256)
                          ? 3
                          : 2)))
    void flash_attention_2_mi50_kernel(
        const float *__restrict__ Q,
        const void *__restrict__ K,
        const void *__restrict__ V,
        float *__restrict__ O,
        int batch_size,
        int seq_len,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        float softmax_scale,
        bool causal,
        int window_size,
        int position_offset,
        const llaminar2::attention::AttentionDeviceParams *__restrict__ device_params,
        const float *__restrict__ mask,
        int tile_q,
        int tile_kv,
        int head_start,
        int gqa_n_rep,
        float *__restrict__ O_partial = nullptr,
        float *__restrict__ m_partial = nullptr,
        float *__restrict__ l_partial = nullptr,
        int max_context_partitions = 0,
        int context_partition_slots = 0,
        int device_direct_partition_limit = 0,
        llaminar2::kv_hadamard::KVHadamardBasis k_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
        int rotary_dim = 0)
    {
        static_assert(QK_POLICY == llaminar2::rocm::FlashAttentionQKBranchPolicy::Unconditional ||
            (WMMA_FOUR_PLANE && REGISTER_SCORE_TILE && !WRITE_CONTEXT_PARTIAL && KV_TYPE == KVTypeTag::FP16),
            "Adaptive Q/K requires its native FP16 register-score query specialization");
        constexpr auto schedule = WRITE_CONTEXT_PARTIAL
            ? llaminar2::rocm::fa2_policy::ROCmFA2PrefillPhysicalMode::KeyValueContext
            : llaminar2::rocm::fa2_policy::ROCmFA2PrefillPhysicalMode::QuerySequence;
        constexpr int kv_planes = llaminar2::rocm::fa2_policy::rocmFA2LiveKVPlanes(
            STATIC_HEAD_DIM, STATIC_TILE_Q, STATIC_TILE_KV, schedule,
            REGISTER_SCORE_TILE
                ? llaminar2::rocm::fa2_policy::ROCmFA2ScoreStorage::RegisterOwnedXorTile
                : llaminar2::rocm::fa2_policy::ROCmFA2ScoreStorage::SharedMatrix);
        constexpr bool shared_kv_storage = kv_planes == 1;
        constexpr int pipeline_stages =
            llaminar2::rocm::fa2_policy::rocmFA2KVStages(
                STATIC_HEAD_DIM, STATIC_TILE_Q, STATIC_TILE_KV);
        const int kernel_head_dim =
            STATIC_HEAD_DIM > 0 ? STATIC_HEAD_DIM : head_dim;
        const int kernel_tile_q =
            STATIC_TILE_Q > 0 ? STATIC_TILE_Q : tile_q;
        const int kernel_tile_kv =
            STATIC_TILE_KV > 0 ? STATIC_TILE_KV : tile_kv;
        // Admission accepts exactly this arithmetic partition width. Express
        // that invariant here rather than retaining a runtime divider and its
        // reciprocal/sign temporaries through every persistent task. The
        // direct scan and summary reducer use the same canonical boundary.
        constexpr int canonical_partition_keys =
            llaminar2::rocm::fa2_policy::
                kROCmFA2CanonicalContextPartitionKeys;

        int kv_stride = kv_len;
        int kv_len_runtime = kv_len;
        int position_offset_runtime = position_offset;
        int mask_stride = kv_len;
        int ring_row_origin = 0;
        int ring_row_capacity = 0;

        if (device_params)
        {
            kv_len_runtime = device_params->kv_len;
            kv_stride = device_params->kv_stride;
            position_offset_runtime = device_params->position_offset;
            mask_stride = device_params->mask_stride;
            ring_row_origin = device_params->ring_row_origin;
            ring_row_capacity = device_params->ring_row_capacity;
        }

        // This decision is uniform for the complete workgroup and independent
        // of key partitions or query tiles. Branch-local dot temporaries die
        // before the shared softmax/PV body, allowing register reuse. The two
        // unconditional specializations fold this expression and branch away.
        const bool use_wmma_qk =
            QK_POLICY == llaminar2::rocm::FlashAttentionQKBranchPolicy::Unconditional ||
            llaminar2::rocm::useContextAdaptiveAttentionWmma(kv_len_runtime, kv_stride,
                position_offset_runtime, ring_row_origin, ring_row_capacity);

        const int logical_query_tiles =
            (seq_len + kernel_tile_q - 1) / kernel_tile_q;
        const int phase_blocks_per_slot =
            batch_size * logical_query_tiles * n_heads;
        int graph_live_context_partitions = 1;
        int active_context_partition_slots = 1;
        if constexpr (WRITE_CONTEXT_PARTIAL)
        {
            graph_live_context_partitions = min(
                max_context_partitions,
                max(
                    1,
                    (kv_len_runtime + canonical_partition_keys - 1) /
                        canonical_partition_keys));
            if (graph_live_context_partitions <=
                device_direct_partition_limit)
            {
                return;
            }
            active_context_partition_slots = min(
                context_partition_slots,
                graph_live_context_partitions);
        }
        else if (device_direct_partition_limit > 0)
        {
            const int live_context_partitions = max(
                1,
                (kv_len_runtime +
                 llaminar2::rocm::fa2_policy::
                     kROCmFA2CanonicalContextPartitionKeys -
                 1) /
                    llaminar2::rocm::fa2_policy::
                        kROCmFA2CanonicalContextPartitionKeys);
            if (live_context_partitions > device_direct_partition_limit)
                return;
        }
        const int logical_phase_blocks = WRITE_CONTEXT_PARTIAL
                                             ? phase_blocks_per_slot *
                                                   active_context_partition_slots
                                             : 1;
        const int first_logical_block = WRITE_CONTEXT_PARTIAL
                                            ? static_cast<int>(blockIdx.x)
                                            : 0;
        const int logical_block_stride = WRITE_CONTEXT_PARTIAL
                                             ? static_cast<int>(gridDim.x)
                                             : 1;
        const int tid = threadIdx.x;
        // The sole launch authority always submits this exact workgroup size.
        // Do not turn its cooperative LDS stride into another runtime value
        // that must survive the persistent task/partition loops.
        constexpr int threads_per_block =
            llaminar2::rocm::fa2_policy::kROCmFA2ThreadsPerBlock;
        const int wavefront_id = tid / WAVEFRONT_SIZE;
        const int lane_id = tid % WAVEFRONT_SIZE;

        /*
         * Context graphs expose an LDS-resident physical grid. Every workgroup
         * deterministically strides the larger logical space of partition
         * slots, batches, query tiles, and heads. All threads in a workgroup
         * execute the same task sequence, so the barriers in the tiled
         * attention body remain valid and no atomic work queue is required.
         */
        for (int logical_block = first_logical_block;
             logical_block < logical_phase_blocks;
             logical_block += logical_block_stride)
        {
            int batch_idx = static_cast<int>(blockIdx.z);
            int q_tile_idx = static_cast<int>(blockIdx.y);
            int head_idx = static_cast<int>(blockIdx.x);
            int context_partition_slot = 0;
            if constexpr (WRITE_CONTEXT_PARTIAL)
            {
                // These admitted geometry extents and task IDs are positive
                // or zero. Use their unsigned contract for quotient/remainder
                // instead of keeping signed-divider correction temporaries
                // live through the later attention scan.
                const unsigned task_phase_blocks = phase_blocks_per_slot;
                const unsigned task_heads = n_heads;
                const unsigned task_query_tiles = logical_query_tiles;
                unsigned participant_block =
                    static_cast<unsigned>(logical_block);
                context_partition_slot =
                    participant_block / task_phase_blocks;
                participant_block %= task_phase_blocks;
                head_idx = participant_block % task_heads;
                participant_block /= task_heads;
                q_tile_idx = participant_block % task_query_tiles;
                batch_idx = participant_block / task_query_tiles;
            }

        // GQA mapping: multiple Q heads can share one KV head
        // When gqa_n_rep > 0, KV heads are REPLICATED (each device has all KV heads),
        // so use the global head position (head_start + head_idx). When gqa_n_rep == 0,
        // KV heads are SHARDED (each device has only local_n_kv_heads), so use local indexing.
        const int effective_gqa_ratio = (gqa_n_rep > 0) ? gqa_n_rep : (n_heads / n_kv_heads);
        const int kv_head_idx = (gqa_n_rep > 0)
            ? static_cast<unsigned>(head_start + head_idx) /
                  static_cast<unsigned>(effective_gqa_ratio)
            : static_cast<unsigned>(head_idx) /
                  static_cast<unsigned>(effective_gqa_ratio);

        // Q row range for this block
        const int q_block_start = q_tile_idx * kernel_tile_q;
        if (q_block_start >= seq_len)
        {
            if constexpr (WRITE_CONTEXT_PARTIAL)
                continue;
            else
                return;
        }
        const int q_tile_rows = min(kernel_tile_q, seq_len - q_block_start);

        /*
         * Context execution launches a bounded persistent partition grid. Each
         * physical slot strides over logical partitions, while summary storage
         * is indexed by the logical partition number. The reducer can therefore
         * traverse one fixed ascending arithmetic order regardless of the
         * physical slot count selected by the capture-time policy.
         */
        int first_context_partition = 0;
        int context_partition_stride = 1;
        int live_context_partitions = 1;
        if constexpr (WRITE_CONTEXT_PARTIAL)
        {
            live_context_partitions = graph_live_context_partitions;
            first_context_partition = context_partition_slot;
            context_partition_stride = context_partition_slots;
            if (first_context_partition >= live_context_partitions ||
                context_partition_stride <= 0)
            {
                continue;
            }
        }

        // LDS allocation
        extern __shared__ char smem[];

        constexpr bool use_wave64_narrow =
            ((STATIC_HEAD_DIM == 128 && STATIC_TILE_Q == 64 && STATIC_TILE_KV == 32) ||
             (STATIC_HEAD_DIM == 64 && STATIC_TILE_Q == 64 && STATIC_TILE_KV == 64)) &&
            !REGISTER_SCORE_TILE && !WMMA_FOUR_PLANE;

        if constexpr (use_wave64_narrow)
        {
            llaminar2::rocm::fa2_prefill_detail::fa2Wave64NarrowHeadBody<
                kv_type_tag_to_kind<KV_TYPE>(),
                STATIC_HEAD_DIM,
                STATIC_TILE_Q,
                STATIC_TILE_KV,
                WRITE_CONTEXT_PARTIAL>(
                smem, Q, K, V, O,
                batch_idx, seq_len, kv_len_runtime, kv_stride,
                n_heads, n_kv_heads, kv_head_idx, head_idx,
                q_block_start, q_tile_rows, softmax_scale,
                causal, window_size, position_offset_runtime,
                mask, mask_stride, ring_row_origin, ring_row_capacity,
                O_partial, m_partial, l_partial, max_context_partitions,
                first_context_partition, live_context_partitions,
                context_partition_stride, tid, k_basis, rotary_dim);
        }
        else
        {
        // Compute LDS layout
        FA2LDSLayout lds_layout;
        if constexpr (REGISTER_SCORE_TILE) lds_layout.computeRegisterScores();
        else lds_layout.compute(kernel_head_dim, kernel_tile_q, kernel_tile_kv, schedule);

        __half *Q_tile = reinterpret_cast<__half *>(smem);
        __half *KV_buffers = Q_tile + kernel_tile_q * lds_layout.q_stride;
        float *scores = REGISTER_SCORE_TILE ? nullptr : reinterpret_cast<float *>(
            KV_buffers + pipeline_stages * kv_planes * kernel_tile_kv * lds_layout.kv_stride);

        // Resolve the buffer pair owned by this compile-time pipeline stage.
        auto get_K_tile = [&](int stage) -> __half *
        {
            return KV_buffers + stage * kv_planes * kernel_tile_kv * lds_layout.kv_stride;
        };
        auto get_V_tile = [&](int stage) -> __half *
        {
            return KV_buffers + (stage * kv_planes + (shared_kv_storage ? 0 : 1)) * kernel_tile_kv * lds_layout.kv_stride;
        };

        // =====================================================================
        // Thread-local accumulators for output
        // =====================================================================
        // Each thread is responsible for a subset of Q rows
        // With 256 threads and tile_q=64, each thread handles 64/256 = 0.25 rows
        // So we use a strided pattern where thread t handles rows t, t+256, ...

        // Use 4 threads per Q row so all 256 threads participate when tile_q=64.
        // Each thread owns a disjoint subset of output dims for that row.
        const int local_q_row = tid / THREADS_PER_ROW;
        const int row_lane = tid % THREADS_PER_ROW;
        const bool thread_has_row = (local_q_row < q_tile_rows);

        /*
         * Size static Qwen instantiations from their exact head dimension so
         * LLVM never reserves a 256-wide accumulator for HD64/HD128. Generic
         * uncommon dimensions retain the maximum bound and runtime predicate.
         * Four lanes cooperate through HD128 and sixteen lanes above it; each
         * thread therefore owns only the output values that can be live for its
         * compiled geometry, keeping the array in VGPRs instead of scratch.
         * The generic four-lane launcher only admits heads through 128;
         * wider heads always use sixteen lanes. Its bound must express that
         * contract instead of retaining another 32 unreachable accumulators.
         */
        constexpr int COMPILED_HEAD_DIM =
            STATIC_HEAD_DIM > 0 ? STATIC_HEAD_DIM
                               : (THREADS_PER_ROW == 4 ? 128 : 256);
        constexpr int OUTPUTS_PER_THREAD =
            (COMPILED_HEAD_DIM + THREADS_PER_ROW - 1) /
            THREADS_PER_ROW;
        float merged_m = -FLT_MAX;
        float merged_l = 0.0f;

        // Batch/head pointers
        const float *Q_batch = Q + batch_idx * seq_len * n_heads * kernel_head_dim;
        const size_t request_element_offset =
            static_cast<size_t>(batch_idx) * static_cast<size_t>(kv_stride) *
            static_cast<size_t>(n_kv_heads) * static_cast<size_t>(kernel_head_dim);

        // =====================================================================
        // Load Q tile into LDS (done once per block)
        // =====================================================================
        // Q-copy coordinates are dead before the K scan begins. Recreate
        // them at this phase boundary rather than retaining a derived per-lane
        // address through every persistent logical task. The physical thread
        // identity is unchanged and this constraint emits no GPU instruction.
        int query_copy_tid = tid;
        asm volatile("" : "+v"(query_copy_tid));
        bool hadamard_q_loaded = false;
        if constexpr (KV_TYPE == KVTypeTag::Q8_1)
        {
            if (k_basis != llaminar2::kv_hadamard::KVHadamardBasis::None)
            {
                int htid = tid;
                asm volatile("" : "+v"(htid));
                float *q_f32_tmp = reinterpret_cast<float *>(get_K_tile(0));
                for (int local_row = 0; local_row < q_tile_rows; ++local_row)
                {
                    const int global_row = q_block_start + local_row;
                    const float *q_src = Q_batch +
                        static_cast<size_t>(global_row) * n_heads * kernel_head_dim +
                        static_cast<size_t>(head_idx) * kernel_head_dim;
                    float qv = (htid < kernel_head_dim) ? q_src[htid] : 0.0f;
                    qv = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                        qv, q_f32_tmp, htid, kernel_head_dim, k_basis, rotary_dim);
                    if (htid < kernel_head_dim)
                    {
                        const int physical_column = REGISTER_SCORE_TILE ? htid ^ ((local_row & 7) << 3) : htid;
                        Q_tile[local_row * lds_layout.q_stride + physical_column] = float_to_half(qv);
                    }
                }
                __syncthreads();
                hadamard_q_loaded = true;
            }
        }
        if (!hadamard_q_loaded)
        {
        if ((kernel_head_dim & 1) == 0)
        {
            const int head_dim_vec2 = kernel_head_dim / 2;
            for (int i = query_copy_tid;
                 i < q_tile_rows * head_dim_vec2;
                 i += threads_per_block)
            {
                int local_row = i / head_dim_vec2;
                int d2 = i % head_dim_vec2;
                int d = d2 * 2;
                int global_row = q_block_start + local_row;

                const float2 qv = *reinterpret_cast<const float2 *>(
                    Q_batch + global_row * n_heads * kernel_head_dim + head_idx * kernel_head_dim + d);
                const int physical_column=REGISTER_SCORE_TILE ? d^((local_row&7)<<3) : d;
                reinterpret_cast<__half2 *>(Q_tile + local_row * lds_layout.q_stride + physical_column)[0] = __float22half2_rn(qv);
            }
        }
        else
        {
            for (int i = query_copy_tid;
                 i < q_tile_rows * kernel_head_dim;
                 i += threads_per_block)
            {
                int local_row = i / kernel_head_dim;
                int d = i % kernel_head_dim;
                int global_row = q_block_start + local_row;
                float val = Q_batch[global_row * n_heads * kernel_head_dim + head_idx * kernel_head_dim + d];
                Q_tile[local_row * lds_layout.q_stride + d] = float_to_half(val);
            }
        }
        __syncthreads();
        }

        for (int context_partition = first_context_partition;
             context_partition < live_context_partitions;
             context_partition += context_partition_stride)
        {
            /*
             * A persistent physical slot may own several logical partitions.
             * Own the private online-softmax tuple inside this exact partition;
             * no accumulator survives into the next persistent task. Keeping
             * its C++ lifetime aligned with that contract prevents LLVM from
             * carrying a 32-value array through outer-loop register phis and
             * spilling it while preparing the next task. Q stays resident in
             * LDS and the graph launches no additional work.
             */
            float O_acc[OUTPUTS_PER_THREAD];
            float m_i = -FLT_MAX;
            float l_i = 0.0f;
            #pragma unroll
            for (int d_local = 0;
                 d_local < OUTPUTS_PER_THREAD;
                 ++d_local)
            {
                O_acc[d_local] = 0.0f;
            }

            const int kv_partition_begin = WRITE_CONTEXT_PARTIAL
                                               ? context_partition *
                                                     canonical_partition_keys
                                               : 0;
            const int kv_partition_end = WRITE_CONTEXT_PARTIAL
                                             ? min(
                                                   kv_partition_begin +
                                                       canonical_partition_keys,
                                                   kv_len_runtime)
                                             : kv_len_runtime;
            const int partition_kv_len =
                max(0, kv_partition_end - kv_partition_begin);
            const int num_kv_tiles =
                (partition_kv_len + kernel_tile_kv - 1) /
                kernel_tile_kv;

            // =================================================================
            // Prologue: Load the first K/V tile in this arithmetic partition.
            // =================================================================
            {
            const int kv_start = kv_partition_begin;
            const int kv_end = min(
                kv_start + kernel_tile_kv,
                kv_partition_end);
            const int actual_len = kv_end - kv_start;

            if constexpr (shared_kv_storage)
                load_fa2_wide_kv_plane<KV_TYPE,REGISTER_SCORE_TILE>(K, get_K_tile(0), request_element_offset,
                    kv_start, actual_len, n_kv_heads, kv_head_idx, lds_layout.kv_stride,
                    ring_row_origin, ring_row_capacity, tid);
            else
            load_fa2_kv_tile<KV_TYPE, STATIC_HEAD_DIM>(
                K, V, get_K_tile(0), get_V_tile(0), request_element_offset,
                kv_start, actual_len, n_kv_heads, kv_head_idx,
                kernel_head_dim, lds_layout.kv_stride,
                ring_row_origin, ring_row_capacity, tid);
        }
        __syncthreads();

        // =====================================================================
        // Main loop over KV tiles
        // =====================================================================
        for (int kv_tile_iter = 0; kv_tile_iter < num_kv_tiles; kv_tile_iter++)
        {
            const int current_stage = kv_tile_iter % pipeline_stages;
            const int next_stage = (kv_tile_iter + 1) % pipeline_stages;

            const int kv_start =
                kv_partition_begin + kv_tile_iter * kernel_tile_kv;
            const int kv_end = min(
                kv_start + kernel_tile_kv,
                kv_partition_end);
            const int actual_kv_len = kv_end - kv_start;

            // Every later tile is also masked for the complete query block.
            if (causal && kv_start > (q_block_start + kernel_tile_q - 1) + position_offset_runtime)
            {
                break;
            }

            __half *K_tile = get_K_tile(current_stage);
            __half *V_tile = get_V_tile(current_stage);

            // =================================================================
            // PHASE 1: Start loading next KV tile (if any)
            // =================================================================
            if constexpr (pipeline_stages > 1)
            {
                if (kv_tile_iter + 1 < num_kv_tiles)
                {
                    const int next_start = kv_start + kernel_tile_kv;
                    const int next_rows = min(
                        kernel_tile_kv, kv_partition_end - next_start);
                    if constexpr (shared_kv_storage)
                        load_fa2_wide_kv_plane<KV_TYPE,REGISTER_SCORE_TILE>(K, get_K_tile(next_stage), request_element_offset,
                            next_start, next_rows, n_kv_heads, kv_head_idx, lds_layout.kv_stride,
                            ring_row_origin, ring_row_capacity, tid);
                    else
                    load_fa2_kv_tile<KV_TYPE, STATIC_HEAD_DIM>(
                        K, V, get_K_tile(next_stage), get_V_tile(next_stage),
                        request_element_offset, next_start, next_rows,
                        n_kv_heads, kv_head_idx, kernel_head_dim,
                        lds_layout.kv_stride, ring_row_origin,
                        ring_row_capacity, tid);
                }
            }

            // =================================================================
            // PHASE 2: Compute Q @ K^T (v_dot2_f32_f16 with FP32 accumulator)
            // =================================================================

            // QK and P/V assign the same (query,key) pair to each lane. Keeping
            // the score here removes its LDS round trip without changing any
            // QK operand, four-chain FP32 accumulation, or softmax operation.
            float owned_score = 0.0f;
            if (WMMA_FOUR_PLANE && use_wmma_qk)
            {
                if constexpr (WMMA_FOUR_PLANE)
                {
                static_assert(STATIC_HEAD_DIM == 256 && STATIC_TILE_Q == 16 && STATIC_TILE_KV == 16);
                owned_score = fa2_wmma_four_plane_qk<REGISTER_SCORE_TILE>(
                    Q_tile, K_tile, scores, lds_layout, q_tile_rows, actual_kv_len, softmax_scale, tid);
                }
            }
            else if constexpr (REGISTER_SCORE_TILE)
            {
                static_assert(KV_TYPE == KVTypeTag::FP16 && STATIC_HEAD_DIM == 256 &&
                              STATIC_TILE_Q == 16 && STATIC_TILE_KV == 16 && !WRITE_CONTEXT_PARTIAL);
                const int row = tid / 16;
                const int key = tid % 16;
                if (row < q_tile_rows && key < actual_kv_len)
                {
                    const __half2 *q = reinterpret_cast<const __half2 *>(Q_tile+row*256);
                    const __half2 *k = reinterpret_cast<const __half2 *>(K_tile+key*256);
                    float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f;
                    using Pairs = unsigned int __attribute__((ext_vector_type(4),aligned(16)));
                    using LocalPairs = Pairs __attribute__((address_space(3)));
                    // Two iterations expose independent LDS reads while keeping
                    // the four original accumulator chains in ascending order.
                    #pragma unroll 2
                    for (int dimension=0; dimension<128; dimension+=4)
                    {
                        const Pairs x=*(const LocalPairs *)(q+(dimension^((row&7)<<2)));
                        const Pairs y=*(const LocalPairs *)(k+(dimension^((key&7)<<2)));
                        a0=__builtin_amdgcn_fdot2(__builtin_bit_cast(_Float16_2,static_cast<unsigned>(x[0])),__builtin_bit_cast(_Float16_2,static_cast<unsigned>(y[0])),a0,false);
                        a1=__builtin_amdgcn_fdot2(__builtin_bit_cast(_Float16_2,static_cast<unsigned>(x[1])),__builtin_bit_cast(_Float16_2,static_cast<unsigned>(y[1])),a1,false);
                        a2=__builtin_amdgcn_fdot2(__builtin_bit_cast(_Float16_2,static_cast<unsigned>(x[2])),__builtin_bit_cast(_Float16_2,static_cast<unsigned>(y[2])),a2,false);
                        a3=__builtin_amdgcn_fdot2(__builtin_bit_cast(_Float16_2,static_cast<unsigned>(x[3])),__builtin_bit_cast(_Float16_2,static_cast<unsigned>(y[3])),a3,false);
                    }
                    owned_score=(a0+a1+a2+a3)*softmax_scale;
                }
            }
            else
            {
            // Each thread computes a subset of score matrix elements

            // Score matrix is [q_tile_rows, actual_kv_len]
            // We distribute computation: thread t computes elements at stride
            const int total_score_elements = q_tile_rows * kernel_tile_kv;
            int score_copy_tid = tid;
            // In particular, do not hoist the score-row LDS offset over the
            // register-heavy P/V accumulation that follows this phase.
            asm volatile("" : "+v"(score_copy_tid));
            for (int s_idx = score_copy_tid;
                 s_idx < total_score_elements;
                 s_idx += threads_per_block)
            {
                int q_row = s_idx / kernel_tile_kv;
                int kv_col = s_idx % kernel_tile_kv;
                if (kv_col >= actual_kv_len) continue;

                // Compute dot product Q[q_row] @ K[kv_col]
                float score = 0.0f;

                const __half *Q_ptr = Q_tile + q_row * lds_layout.q_stride;
                const __half *K_ptr = K_tile + kv_col * lds_layout.kv_stride;

                // Vectorized dot product using v_dot2_f32_f16 (MI50 gfx906+)
                // Each instruction: d.f32 = a.f16x2 · b.f16x2 + c.f32
                // Replaces 4× fp16→fp32 convert + 2× FP32 FMA per half2 pair
                // with a single hardware dot-product instruction.
                if ((kernel_head_dim & 1) == 0)
                {
                    const int head_dim_vec2 = kernel_head_dim / 2;
                    const __half2 *Q_ptr2 = reinterpret_cast<const __half2 *>(Q_ptr);
                    const __half2 *K_ptr2 = reinterpret_cast<const __half2 *>(K_ptr);

                    // Use 4 independent accumulators to break dependency chain.
                    // v_dot2_f32_f16 has ~4 cycle latency; with 4 accumulators
                    // the pipeline stays full (ILP hiding).
                    float score0 = 0.0f, score1 = 0.0f, score2 = 0.0f, score3 = 0.0f;
                    int d2 = 0;
                    const int head_dim_vec2_aligned = head_dim_vec2 & ~3; // round down to multiple of 4
                    // Bound the context producer's operand live range without
                    // changing the order of its four FP32 accumulation chains.
                    constexpr int qk_pack_pairs = WRITE_CONTEXT_PARTIAL && STATIC_HEAD_DIM == 256 ? 8 : 16;
                    for (; d2 < head_dim_vec2_aligned;
                         d2 += (STATIC_HEAD_DIM > 0 ? qk_pack_pairs : 4))
                    {
                        if constexpr (STATIC_HEAD_DIM == 64 ||
                                      STATIC_HEAD_DIM == 128 ||
                                      STATIC_HEAD_DIM == 256)
                        {
                            // Wide LDS reads expose independent operands before the four
                            // ordered accumulators consume them. Scalarize vector lanes
                            // before bit_cast: the lane value, not its vector lvalue,
                            // must supply the packed half pair. Both barriers protect
                            // every loaded byte without changing arithmetic order.
                            using PackedPairs = unsigned int
                                __attribute__((ext_vector_type(qk_pack_pairs), aligned(16)));
                            using LocalPairs = PackedPairs
                                __attribute__((address_space(3)));
                            const PackedPairs q = *(const LocalPairs *)(Q_ptr2 + d2);
                            const PackedPairs k = *(const LocalPairs *)(K_ptr2 + d2);
                            #pragma unroll
                            for (int group = 0; group < qk_pack_pairs; group += 4)
                            {
                                score0 = __builtin_amdgcn_fdot2(
                                    __builtin_bit_cast(_Float16_2, static_cast<unsigned int>(q[group + 0])),
                                    __builtin_bit_cast(_Float16_2, static_cast<unsigned int>(k[group + 0])),
                                    score0, false);
                                score1 = __builtin_amdgcn_fdot2(
                                    __builtin_bit_cast(_Float16_2, static_cast<unsigned int>(q[group + 1])),
                                    __builtin_bit_cast(_Float16_2, static_cast<unsigned int>(k[group + 1])),
                                    score1, false);
                                score2 = __builtin_amdgcn_fdot2(
                                    __builtin_bit_cast(_Float16_2, static_cast<unsigned int>(q[group + 2])),
                                    __builtin_bit_cast(_Float16_2, static_cast<unsigned int>(k[group + 2])),
                                    score2, false);
                                score3 = __builtin_amdgcn_fdot2(
                                    __builtin_bit_cast(_Float16_2, static_cast<unsigned int>(q[group + 3])),
                                    __builtin_bit_cast(_Float16_2, static_cast<unsigned int>(k[group + 3])),
                                    score3, false);
                            }
                        }
                        else
                        {
                            score0 = __builtin_amdgcn_fdot2(Q_ptr2[d2 + 0], K_ptr2[d2 + 0], score0, false);
                            score1 = __builtin_amdgcn_fdot2(Q_ptr2[d2 + 1], K_ptr2[d2 + 1], score1, false);
                            score2 = __builtin_amdgcn_fdot2(Q_ptr2[d2 + 2], K_ptr2[d2 + 2], score2, false);
                            score3 = __builtin_amdgcn_fdot2(Q_ptr2[d2 + 3], K_ptr2[d2 + 3], score3, false);
                        }
                    }
                    // Handle remaining pairs (head_dim not multiple of 8)
                    for (; d2 < head_dim_vec2; d2++)
                    {
                        score0 = __builtin_amdgcn_fdot2(Q_ptr2[d2], K_ptr2[d2], score0, false);
                    }
                    score = score0 + score1 + score2 + score3;
                }
                else
                {
                    for (int d = 0; d < kernel_head_dim; d++)
                    {
                        score += half_to_float(Q_ptr[d]) * half_to_float(K_ptr[d]);
                    }
                }

                scores[q_row * lds_layout.scores_stride + kv_col] = score * softmax_scale;
            }
            }
            __syncthreads();

            if constexpr (shared_kv_storage)
            {
                // The barrier retires every K reader. Scores either remain in
                // their owning lanes or are published in the canonical matrix.
                // The next barrier makes the replacement V visible to P/V.
                load_fa2_wide_kv_plane<KV_TYPE>(V, V_tile, request_element_offset,
                    kv_start, actual_kv_len, n_kv_heads, kv_head_idx, lds_layout.kv_stride,
                    ring_row_origin, ring_row_capacity, tid);
                __syncthreads();
            }

            // =================================================================
            // PHASE 3: Apply softmax and accumulate O = softmax(QK^T) @ V
            // =================================================================
            // Each thread processes its assigned Q rows
            //
            // Optimization: check at the tile level whether ALL scores in this
            // tile are unmasked (fully valid). For causal attention, ~90% of
            // tiles are fully valid since only the diagonal tiles need masking.
            // This eliminates 3-5 conditional branches per score element.

            if constexpr (STATIC_HEAD_DIM == 256 && STATIC_TILE_Q == 16 &&
                          STATIC_TILE_KV == 16 && THREADS_PER_ROW == 16)
            {
                // Sixteen adjacent lanes own one row and one score each.
                // The original FP32 score and exponent are unchanged; the
                // probability is computed once, then consumed in original key
                // order by every disjoint P/V output owner. A wave ballot retains
                // a validity mask so even zero-probability signed-zero behavior
                // has the same conditional FMA contract as the scalar path.
                const float *my_scores = REGISTER_SCORE_TILE ? nullptr :
                    scores + local_q_row * lds_layout.scores_stride;
                float score = -FLT_MAX;
                if (thread_has_row && row_lane < actual_kv_len)
                {
                    if constexpr (REGISTER_SCORE_TILE) score=owned_score;
                    else score=my_scores[row_lane];
                    const int global_q_row = q_block_start + local_q_row;
                    const int kv_pos = kv_start + row_lane;
                    const int q_pos = global_q_row + position_offset_runtime;
                    bool masked = causal && kv_pos > q_pos;
                    if (window_size > 0 &&
                        (kv_pos < q_pos - window_size || kv_pos > q_pos + window_size))
                        masked = true;
                    if (mask)
                    {
                        const float mask_value = mask[
                            (batch_idx * seq_len + global_q_row) * mask_stride + kv_pos];
                        if (mask_value <= -1.0e20f) masked = true;
                        else score += mask_value;
                    }
                    if (masked) score = -FLT_MAX;
                }
                float row_maximum = fmaxf(-FLT_MAX, score);
                #pragma unroll
                for (int shift = THREADS_PER_ROW / 2; shift > 0; shift >>= 1)
                    row_maximum = fmaxf(row_maximum, __shfl_xor(row_maximum, shift, THREADS_PER_ROW));
                const float m_i_new = fmaxf(m_i, row_maximum);
                const float scale_old = fast_expf(m_i - m_i_new);
                const bool contributes = thread_has_row && row_lane < actual_kv_len &&
                                         score > -FLT_MAX / 2;
                const unsigned long long wave_valid = __ballot(contributes);
                const int group_origin =
                    (tid & (WAVEFRONT_SIZE - 1)) & ~(THREADS_PER_ROW - 1);
                const unsigned int valid =
                    static_cast<unsigned int>(wave_valid >> group_origin) & 0xffffU;
                const float probability = contributes ? fast_expf(score - m_i_new) : 0.0f;
                // Every score owner and P/V consumer for this query belongs to
                // one fixed 16-lane group. Register shuffles publish the exact
                // FP32 probability without another block barrier or LDS roundtrip.
                if (thread_has_row)
                {
                    #pragma unroll
                    for (int d_local = 0; d_local < OUTPUTS_PER_THREAD; ++d_local)
                        O_acc[d_local] *= scale_old;
                    l_i *= scale_old;
                    float l_ij = 0.0f;
                    if (valid == 0xffffU)
                    {
                        // A complete validity ballot proves all sixteen keys
                        // contribute across all HD=256 schedules (direct,
                        // context-parallel, and register-score) while preserving
                        // ascending key and exact FP32 FMA order.
                        #pragma unroll 4
                        for (int j = 0; j < 16; ++j)
                        {
                            const float p = __shfl(probability, j, THREADS_PER_ROW);
                            l_ij += p;
                            const __half *V_row = V_tile + j * lds_layout.kv_stride;
                            #pragma unroll
                            for (int d_local = 0; d_local < OUTPUTS_PER_THREAD; ++d_local)
                            {
                                const int dimension = fa2_output_dimension<THREADS_PER_ROW>(row_lane, d_local);
                                O_acc[d_local] += p * half_to_float(V_row[dimension]);
                            }
                        }
                    }
                    else
                    {
                        // Masked keys must skip the FMA, rather than multiply
                        // by zero: signed-zero behavior belongs to the direct
                        // query oracle's exact arithmetic contract.
                        for (int j = 0; j < actual_kv_len; ++j)
                        {
                            if ((valid & (1U << j)) != 0)
                            {
                                const float p = __shfl(probability, j, THREADS_PER_ROW);
                                l_ij += p;
                                const __half *V_row = V_tile + j * lds_layout.kv_stride;
                                #pragma unroll
                                for (int d_local = 0; d_local < OUTPUTS_PER_THREAD; ++d_local)
                                {
                                    const int dimension = fa2_output_dimension<THREADS_PER_ROW>(row_lane, d_local);
                                    O_acc[d_local] += p * half_to_float(V_row[dimension]);
                                }
                            }
                        }
                    }
                    l_i += l_ij;
                    m_i = m_i_new;
                }
            }
            else
            {
                if (thread_has_row)
                {
                    int global_q_row = q_block_start + local_q_row;
                    float *my_scores = scores + local_q_row * lds_layout.scores_stride;

                    // Determine if this tile needs per-element masking
                    // Tile is fully unmasked when:
                    //   - No external mask
                    //   - No sliding window (or window covers entire tile)
                    //   - For causal: last KV position <= first Q position in block
                    const bool tile_needs_masking =
                        mask != nullptr ||
                        (window_size > 0) ||
                        (causal && (kv_start + actual_kv_len - 1) > (global_q_row + position_offset_runtime));

                    // Find max for this row (with masking)
                    float m_ij = -FLT_MAX;

                    if (!tile_needs_masking)
                    {
                        // FAST PATH: no masking needed — scores already pre-scaled
                        for (int j = 0; j < actual_kv_len; j++)
                        {
                            m_ij = fmaxf(m_ij, my_scores[j]);
                        }
                    }
                    else
                    {
                        // SLOW PATH: per-element masking
                        for (int j = 0; j < actual_kv_len; j++)
                        {
                            int kv_pos = kv_start + j;
                            bool masked = false;

                            // Causal masking
                            if (causal && kv_pos > global_q_row + position_offset_runtime)
                                masked = true;

                            // Sliding window
                            if (window_size > 0)
                            {
                                int q_pos = global_q_row + position_offset_runtime;
                                if (kv_pos < q_pos - window_size || kv_pos > q_pos + window_size)
                                    masked = true;
                            }

                            if (mask)
                            {
                                float mask_val = mask[(batch_idx * seq_len + global_q_row) * mask_stride + kv_pos];
                                if (mask_val <= -1.0e20f)
                                {
                                    masked = true;
                                }
                                else
                                {
                                    my_scores[j] += mask_val;
                                }
                            }

                            if (masked)
                            {
                                my_scores[j] = -FLT_MAX;
                            }
                            else
                            {
                                m_ij = fmaxf(m_ij, my_scores[j]);
                            }
                        }
                    }

                    // Online softmax update
                    float m_i_new = fmaxf(m_i, m_ij);
                    float scale_old = fast_expf(m_i - m_i_new);

                    // Rescale previous accumulators
                    #pragma unroll
                    for (int d_local = 0; d_local < OUTPUTS_PER_THREAD; ++d_local)
                    {
                        const int d = fa2_output_dimension<THREADS_PER_ROW>(row_lane, d_local);
                        if (d < kernel_head_dim)
                            O_acc[d_local] *= scale_old;
                    }
                    l_i *= scale_old;

                    // Accumulate P @ V for this tile
                    float l_ij = 0.0f;
                    for (int j = 0; j < actual_kv_len; j++)
                    {
                        float s = my_scores[j];
                        if (s > -FLT_MAX / 2)
                        {
                            float p = fast_expf(s - m_i_new);
                            l_ij += p;

                            const __half *V_row = V_tile + j * lds_layout.kv_stride;
                            #pragma unroll
                            for (int d_local = 0; d_local < OUTPUTS_PER_THREAD; ++d_local)
                            {
                                const int d = fa2_output_dimension<THREADS_PER_ROW>(row_lane, d_local);
                                if (d < kernel_head_dim)
                                    O_acc[d_local] += p * half_to_float(V_row[d]);
                            }
                        }
                    }

                    l_i += l_ij;
                    m_i = m_i_new;
                }
            }

            const int maximum_visible_key =
                q_block_start + kernel_tile_q - 1 +
                position_offset_runtime;
            const bool next_tile_is_causally_empty =
                causal && kv_end > maximum_visible_key;

            if constexpr (!WRITE_CONTEXT_PARTIAL)
            {
                const bool closes_canonical_partition =
                    kv_end % canonical_partition_keys == 0;
                const bool closes_scan =
                    kv_tile_iter + 1 == num_kv_tiles ||
                    next_tile_is_causally_empty;
                if ((closes_canonical_partition || closes_scan) &&
                    thread_has_row)
                {
                    const int global_q_row =
                        q_block_start + local_q_row;
                    float *O_row =
                        O +
                        ((static_cast<size_t>(batch_idx) * seq_len +
                          global_q_row) *
                             n_heads +
                         head_idx) *
                            static_cast<size_t>(kernel_head_dim);

                    if (l_i > 0.0f)
                    {
                        if (!(merged_l > 0.0f))
                        {
                            merged_m = m_i;
                            merged_l = l_i;
                            #pragma unroll
                            for (int d_local = 0;
                                 d_local < OUTPUTS_PER_THREAD;
                                 ++d_local)
                            {
                                const int d =
                                    fa2_output_dimension<THREADS_PER_ROW>(row_lane, d_local);
                                if (d < kernel_head_dim)
                                    O_row[d] = O_acc[d_local];
                            }
                        }
                        else
                        {
                            const float next_m =
                                fmaxf(merged_m, m_i);
                            const float previous_scale =
                                fast_expf(merged_m - next_m);
                            const float partition_scale =
                                fast_expf(m_i - next_m);
                            #pragma unroll
                            for (int d_local = 0;
                                 d_local < OUTPUTS_PER_THREAD;
                                 ++d_local)
                            {
                                const int d =
                                    fa2_output_dimension<THREADS_PER_ROW>(row_lane, d_local);
                                if (d < kernel_head_dim)
                                {
                                    O_row[d] = merge_fa2_scaled_terms(
                                        O_row[d],
                                        previous_scale,
                                        O_acc[d_local],
                                        partition_scale);
                                }
                            }
                            merged_l = merge_fa2_scaled_terms(
                                merged_l,
                                previous_scale,
                                l_i,
                                partition_scale);
                            merged_m = next_m;
                        }
                    }

                    if (!closes_scan)
                    {
                        #pragma unroll
                        for (int d_local = 0;
                             d_local < OUTPUTS_PER_THREAD;
                             ++d_local)
                        {
                            O_acc[d_local] = 0.0f;
                        }
                        m_i = -FLT_MAX;
                        l_i = 0.0f;
                    }
                }
            }

            __syncthreads();
            if (next_tile_is_causally_empty)
                break;
            if constexpr (pipeline_stages == 1)
            {
                if (kv_tile_iter + 1 < num_kv_tiles)
                {
                    const int next_start = kv_start + kernel_tile_kv;
                    const int next_rows = min(
                        kernel_tile_kv, kv_partition_end - next_start);
                    if constexpr (shared_kv_storage)
                        load_fa2_wide_kv_plane<KV_TYPE,REGISTER_SCORE_TILE>(K, get_K_tile(next_stage), request_element_offset,
                            next_start, next_rows, n_kv_heads, kv_head_idx, lds_layout.kv_stride,
                            ring_row_origin, ring_row_capacity, tid);
                    else
                    load_fa2_kv_tile<KV_TYPE, STATIC_HEAD_DIM>(
                        K, V, get_K_tile(next_stage), get_V_tile(next_stage),
                        request_element_offset, next_start, next_rows,
                        n_kv_heads, kv_head_idx, kernel_head_dim,
                        lds_layout.kv_stride, ring_row_origin,
                        ring_row_capacity, tid);
                }
                // The prior consumer barrier releases this same LDS pair;
                // this producer barrier publishes its replacement to all waves.
                __syncthreads();
            }
        }

        // =====================================================================
        // Publish one canonical summary or the final normalized output.
        // =====================================================================
        if (thread_has_row)
        {
            const int global_q_row = q_block_start + local_q_row;
            float *O_row =
                O +
                ((static_cast<size_t>(batch_idx) * seq_len +
                  global_q_row) *
                     n_heads +
                 head_idx) *
                    static_cast<size_t>(kernel_head_dim);

            if constexpr (WRITE_CONTEXT_PARTIAL)
            {
                // Form the summary address only after the register-heavy scan
                // completes. Otherwise LLVM keeps both the per-lane base and
                // the 64-bit query/head index live through every K tile. These
                // identity constraints are instruction-free and preserve the
                // original pointer provenance and disjoint publication map.
                int summary_query_start = q_block_start;
                int summary_tid = tid;
                int summary_batch = batch_idx;
                int summary_head = head_idx;
                int summary_capacity = max_context_partitions;
                asm volatile("" : "+s"(summary_query_start), "+v"(summary_tid),
                                   "+s"(summary_batch), "+s"(summary_head),
                                   "+s"(summary_capacity));
                const unsigned summary_row =
                    static_cast<unsigned>(summary_query_start) +
                    static_cast<unsigned>(summary_tid) / THREADS_PER_ROW;
                const unsigned summary_lane =
                    static_cast<unsigned>(summary_tid) % THREADS_PER_ROW;
                const size_t summary_index =
                    ((static_cast<size_t>(static_cast<unsigned>(summary_batch)) * seq_len +
                      summary_row) *
                         n_heads +
                     static_cast<unsigned>(summary_head)) *
                        static_cast<unsigned>(summary_capacity) +
                    context_partition;
                float *O_summary =
                    O_partial +
                    summary_index * static_cast<size_t>(kernel_head_dim);
                #pragma unroll
                for (int d_local = 0;
                     d_local < OUTPUTS_PER_THREAD;
                     ++d_local)
                {
                    const int d =
                        fa2_output_dimension<THREADS_PER_ROW>(summary_lane, d_local);
                    if (d < kernel_head_dim)
                        O_summary[d] = O_acc[d_local];
                }
                if (row_lane == 0)
                {
                    m_partial[summary_index] = m_i;
                    l_partial[summary_index] = l_i;
                }
            }
            else
            {
                const float inverse_l =
                    merged_l > 0.0f ? 1.0f / merged_l : 0.0f;
                #pragma unroll
                for (int d_local = 0;
                     d_local < OUTPUTS_PER_THREAD;
                     ++d_local)
                {
                    const int d =
                        fa2_output_dimension<THREADS_PER_ROW>(row_lane, d_local);
                    if (d < kernel_head_dim)
                    {
                        O_row[d] = merged_l > 0.0f
                                       ? O_row[d] * inverse_l
                                       : 0.0f;
                    }
                }
            }
        }

        if constexpr (WRITE_CONTEXT_PARTIAL)
        {
            // Every thread must finish consuming LDS before this persistent
            // slot advances and reuses it for the next logical partition.
            __syncthreads();
        }
        }
        }
        }
    }

    // =========================================================================
    // Flash Decoding - Split-K Kernel for MI50 (v3: wavefront-cooperative)
    // =========================================================================
    //
    // For single-token decode (seq_len=1), we parallelize over the KV cache
    // using split-K. Each block handles a portion of the KV cache and produces
    // partial (m, l, O) that are merged in a reduction kernel.
    //
    // Grid: (n_heads, num_splits, batch_size)
    // Block: (256,) threads = 4 wavefronts
    //
    // v3 architecture (2026-02-09):
    //   LANES OWN OUTPUT DIMS, NOT KV POSITIONS.
    //
    //   Each wavefront cooperates on one KV position at a time:
    //     1. All 64 lanes load contiguous K elements (coalesced!)
    //     2. Partial dot product → wavefrontReduceSum → full score
    //     3. Online softmax update (score is uniform across lanes)
    //     4. All 64 lanes load contiguous V elements (coalesced!)
    //     5. Each lane updates only its 2 output dims of O
    //
    //   Benefits vs v2:
    //     - Coalesced K/V memory access (adjacent lanes → adjacent addresses)
    //     - 2-4 VGPRs for O per lane instead of 128 → 4x occupancy potential
    //     - Zero cross-lane O reduction (no shuffles for O at all)
    //     - Only 6 shuffles per KV position (dot product reduce)
    //     - v2 had 128 × wavefrontReduceSum = 768 shuffles TOTAL for O
    //
    //   v3+ optimization: exp2f hardware intrinsic
    //     - All expf() replaced with exp2f(x * LOG2E) for single-cycle v_exp_f32
    //     - GCN ISA: v_exp_f32 is a transcendental ALU op (~4 cycles vs ~50+ for expf)
    //
    // =========================================================================

    // exp2f(x * LOG2E) maps to hardware v_exp_f32 on GCN (single-cycle transcendental)
    __device__ __forceinline__ float fast_expf(float x)
    {
        return exp2f(x * 1.4426950408889634f); // log2(e) = 1/ln(2)
    }

    /**
     * @brief Physical cache ownership represented by one decode grid row.
     *
     * The arithmetic body is shared across all policies.  Only parameter-row
     * selection and the K/V bank base differ, which is essential for proving
     * grouped execution byte-identical to the ordinary scalar decode kernel.
     */
    enum class FlashDecodeRowMode
    {
        OrdinaryBatch,      ///< One physical K/V bank per ordinary batch row.
        SharedKVVerifier,   ///< Every verifier row reads one shared cache bank.
        IndependentRequest ///< Flat rows map to fixed-stride request cache banks.
    };

    /**
     * @brief Scalar-equivalent launch policy for one grouped decode row.
     */
    struct FlashDecodeRowConfig
    {
        int splits;
        int threads_per_block;
    };

    /**
     * @brief Clamp an integer without relying on host-only standard-library code.
     */
    __device__ __forceinline__ int deviceClampInt(int value, int lo, int hi)
    {
        return value < lo ? lo : (value > hi ? hi : value);
    }

    /**
     * @brief Round upward to a power of two, bounded by a row's split cap.
     */
    __device__ __forceinline__ int deviceRoundUpPow2Clamped(
        int value,
        int max_allowed)
    {
        int result = 1;
        while (result < value && result < max_allowed)
            result <<= 1;
        return deviceClampInt(result, 1, max_allowed);
    }

    /**
     * @brief Reproduce the production scalar ROCm decode policy on device.
     *
     * Grouped rows can own unequal live KV lengths even though graph capture
     * requires one fixed grid and block shape. The phase kernel launches the
     * maximum physical geometry, then only the
     * split and wavefront prefix selected from the live device-owned KV length
     * participates. Consequently ordinary M=1 and grouped verifier rows retain
     * the same KV partition, wavefront merge order, and reduction order while
     * one graph executable spans every short- and long-sequence regime.
     */
    __device__ __forceinline__ FlashDecodeRowConfig selectDecodeRowConfig(
        int kv_len,
        int head_dim,
        int n_heads,
        int num_cus,
        int max_launch_splits,
        bool forced_splits_present,
        int forced_splits,
        bool forced_tpb_present,
        int forced_tpb)
    {
        /*
         * These regimes are offline-tuned launch policy, not online
         * autotuning. The 256-thread physical workgroup is immutable in the
         * graph. Only the active split prefix changes from device-owned
         * sequence metadata:
         *
         *   - eight splits amortize phase/reduction overhead at short context;
         *   - sixteen splits fill gfx906 for ordinary Qwen3.6 head counts;
         *   - a LocalTP shard with at most eight query heads needs 32 splits
         *     from 1K onward to expose the same block-level parallelism;
         *   - ordinary 16-head execution crosses to 32 splits at 8K.
         *
         * The byte-equivalence sweep compares grouped rows against independent
         * M=1 calls across every boundary, so changing prefix size cannot
         * silently change grouped verifier arithmetic.
         */
        if (max_launch_splits > FD_LEGACY_MAX_SPLITS)
        {
            const int capped_launch = deviceClampInt(
                max_launch_splits, 1, FD_MAX_SPLITS_SUPPORTED);
            int row_splits = capped_launch;
            if (forced_splits_present)
            {
                row_splits = deviceClampInt(forced_splits, 1, capped_launch);
            }
            else if (kv_len >= 4096)
            {
                // Multi-subgroup geometries on 60-CU MI50 (e.g. blk.48 n_heads=24: 4 sub6 groups x 30
                // splits = 120 CTAs = 1 full 2-WG/CU wave) avoid 2-wave 240-CTA L2 KV thrash and halve
                // split-reduction work (-46.7 us/hop on FP16 64K), while narrower shards (n_heads <= 12)
                // keep the full capped_launch to saturate all 120 resident slots.
                const bool prefer_single_wave_half =
                    (n_heads >= 24 && capped_launch >= 60 && (capped_launch % 30) == 0);
                row_splits = prefer_single_wave_half
                    ? deviceClampInt(capped_launch / 2, 1, capped_launch)
                    : capped_launch;
            }
            else if (kv_len >= 1024)
            {
                row_splits = deviceClampInt(capped_launch / 2, 1, capped_launch);
            }
            else if (kv_len >= 256)
            {
                // Keep short-KV split counts divisible by MI50's 30-split half-CU wave
                // boundary when capped_launch is a multiple of 30 (e.g. 60/120), avoiding
                // a 2-split tail wave (32 vs 30 -> -21 us/hop on p595 -c65536!).
                const int short_target =
                    (capped_launch >= 60 && (capped_launch % 30) == 0) ? 30 : 32;
                row_splits = deviceClampInt(short_target, 1, capped_launch);
            }
            else
            {
                const int short_splits = (kv_len + 15) / 16;
                row_splits = deviceClampInt(
                    short_splits, 1, deviceClampInt(16, 1, capped_launch));
            }
            row_splits = deviceClampInt(row_splits, 1, kv_len > 0 ? kv_len : 1);
            int row_threads = 256;
            if (forced_tpb_present)
                row_threads = deviceClampInt(forced_tpb, 64, 256);
            return FlashDecodeRowConfig{row_splits, row_threads};
        }

        int requested_cap = 8;
        if (kv_len >= 8192)
            requested_cap = 32;
        else if (n_heads <= 8 && kv_len >= 1024)
            requested_cap = 32;
        else if (kv_len >= 256)
            requested_cap = 16;

        const int max_allowed = deviceClampInt(
            deviceClampInt(
                requested_cap < max_launch_splits
                    ? requested_cap
                    : max_launch_splits,
                1,
                kv_len > 0 ? kv_len : 1),
            1,
            FD_LEGACY_MAX_SPLITS);
        const int safe_head_dim = head_dim > 0 ? head_dim : 1;
        const int64_t total_elements =
            static_cast<int64_t>(kv_len) * static_cast<int64_t>(safe_head_dim);
        int base_splits = static_cast<int>(
            (total_elements + FD_TARGET_ELEMS_PER_SPLIT - 1) /
            FD_TARGET_ELEMS_PER_SPLIT);
        if (base_splits < 1)
            base_splits = 1;

        if (kv_len >= safe_head_dim * 8)
            base_splits = (base_splits * 3 + 1) / 2;
        else if (kv_len <= safe_head_dim * 2)
            base_splits = (base_splits + 1) / 2 > 1
                              ? (base_splits + 1) / 2
                              : 1;

        if (base_splits > kv_len)
            base_splits = kv_len > 0 ? kv_len : 1;
        int row_splits =
            deviceRoundUpPow2Clamped(base_splits, max_allowed);

        if (n_heads > 0 && num_cus > 0)
        {
            /*
             * The 36-VGPR FP16 specialization sustains seven resident
             * workgroups per CU. Filling that envelope is especially
             * important for LocalTP shards whose reduced head count would
             * otherwise leave most CUs idle at long context.
             */
            constexpr int target_resident_blocks_per_cu = 7;
            const int target_blocks =
                num_cus * target_resident_blocks_per_cu;
            if (n_heads * row_splits < target_blocks)
            {
                const int occupancy_splits =
                    (target_blocks + n_heads - 1) / n_heads;
                const int rounded_occupancy_splits =
                    deviceRoundUpPow2Clamped(occupancy_splits, max_allowed);
                if (rounded_occupancy_splits > row_splits)
                    row_splits = rounded_occupancy_splits;
            }
        }
        row_splits = deviceClampInt(row_splits, 1, max_allowed);
        if (forced_splits_present)
        {
            /*
             * Offline profiling must be able to compare every split count
             * admitted by the immutable capture envelope, including counts
             * above the production heuristic for this live KV length.
             */
            row_splits = deviceClampInt(
                forced_splits,
                1,
                deviceClampInt(
                    max_launch_splits,
                    1,
                    FD_MAX_SPLITS_SUPPORTED));
        }

        /*
         * Offline A/B measurements showed that deactivating two wavefronts
         * roughly doubled short-context latency and remained slower at every
         * tested Qwen3.6 sequence length. Keep the logical workgroup identical
         * to the captured 256-thread workgroup in production.
         */
        int row_threads = 256;
        if (forced_tpb_present)
            row_threads = deviceClampInt(forced_tpb, 64, 256);

        return FlashDecodeRowConfig{row_splits, row_threads};
    }

    /**
     * @brief Scalar-equivalent, wavefront-cooperative decode over native K/V.
     * @tparam KV_TYPE Physical K/V storage format, shared by scalar and grouped rows.
     * @tparam HEAD_DIM Immutable head width, or zero for the runtime-width body.
     *
     * A static width removes inner-loop bounds and variable register indexing;
     * it does not change KV partitions, dot-product order, or softmax merges.
     * Both row modes select the same compiled specialization for a given width.
     */
    template <KVTypeTag KV_TYPE = KVTypeTag::FP32, int HEAD_DIM = 0>
#if defined(__GFX9__)
    __global__ __launch_bounds__(256, (KV_TYPE == KVTypeTag::Q8_1 && HEAD_DIM == 256) ? 4 : 7)
#else
    __global__ __launch_bounds__(256, 4)
#endif
    void flash_decoding_mi50_kernel(
        const float *__restrict__ Q,
        const void *__restrict__ K_cache,
        const void *__restrict__ V_cache,
        float *__restrict__ O_partial,
        float *__restrict__ m_partial,
        float *__restrict__ l_partial,
        int kv_len,
        int n_heads,
        int n_kv_heads,
        int runtime_head_dim,
        int num_splits,
        float softmax_scale,
        const llaminar2::attention::AttentionDeviceParams *__restrict__ device_params,
        FlashDecodeRowMode row_mode,
        int query_rows_per_request,
        int num_cus,
        bool forced_splits_present,
        int forced_splits,
        bool forced_tpb_present,
        int forced_tpb,
        int head_start = 0,
        int gqa_n_rep = 0,
        const int *__restrict__ direct_post_append_cached_tokens = nullptr,
        const int *__restrict__ direct_ring_head = nullptr,
        int direct_ring_capacity = 0,
        int direct_kv_stride = 0,
        float *__restrict__ fused_O_out = nullptr,
        unsigned *__restrict__ fused_split_done_counters = nullptr,
        llaminar2::kv_hadamard::KVHadamardBasis k_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
        llaminar2::kv_hadamard::KVHadamardBasis v_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
        int rotary_dim = 0)
    {
        const int head_dim = HEAD_DIM > 0 ? HEAD_DIM : runtime_head_dim;
        /*
         * Ownership is runtime metadata, not a template axis. Ordinary M=1
         * and grouped verifier rows select the same format/width specialization
         * and therefore the same arithmetic instruction stream. Row mode
         * affects addresses only; live lengths remain device-owned.
         */
        const bool row_local_params =
            row_mode != FlashDecodeRowMode::OrdinaryBatch;
        const bool shared_kv =
            row_mode == FlashDecodeRowMode::SharedKVVerifier;

        int kv_len_runtime = kv_len;
        int kv_batch_stride = kv_len;
        int ring_row_origin = 0;
        int ring_row_capacity = 0;
        if (device_params)
        {
            const int param_row = row_local_params ? blockIdx.z : 0;
            kv_len_runtime = device_params[param_row].kv_len;
            kv_batch_stride = device_params[param_row].kv_stride;
            ring_row_origin = device_params[param_row].ring_row_origin;
            ring_row_capacity = device_params[param_row].ring_row_capacity;
        }
        else if (direct_post_append_cached_tokens && !row_local_params)
        {
            // Inline equivalent of `hip_derive_attention_params_from_cached_tokens_kernel`
            // for ordinary M=1 decode/draft (eliminates a separate graph node!).
            const int raw_kv_len = *direct_post_append_cached_tokens;
            kv_len_runtime = raw_kv_len > 1 ? raw_kv_len : 1;
            kv_batch_stride =
                direct_kv_stride > kv_len_runtime ? direct_kv_stride : kv_len_runtime;
            if (direct_ring_head && direct_ring_capacity > 0)
            {
                const int diff = *direct_ring_head - kv_len_runtime;
                if ((direct_ring_capacity & (direct_ring_capacity - 1)) == 0)
                {
                    ring_row_origin = diff & (direct_ring_capacity - 1);
                }
                else
                {
                    ring_row_origin = diff % direct_ring_capacity;
                    if (ring_row_origin < 0)
                        ring_row_origin += direct_ring_capacity;
                }
                ring_row_capacity = direct_ring_capacity;
            }
        }

        const int head_idx = blockIdx.x;
        const int split_idx = blockIdx.y;
        const int batch_idx = blockIdx.z;

        FlashDecodeRowConfig row_config{
            num_splits,
            static_cast<int>(blockDim.x)};
        row_config = selectDecodeRowConfig(
            kv_len_runtime,
            head_dim,
            n_heads,
            num_cus,
            num_splits,
            forced_splits_present,
            forced_splits,
            forced_tpb_present,
            forced_tpb);
        const int row_num_splits = row_config.splits;
        const int logical_threads = row_config.threads_per_block;

        /*
         * Every thread in the physical 256-thread block still reaches both
         * barriers.  Only the scalar-selected prefix performs arithmetic.  In
         * particular, a row whose ordinary decode uses 128 threads executes
         * with exactly two active wavefronts and merges those two wavefronts in
         * the same order even when another row in this grid needs four.
         */
        const int tid = threadIdx.x;
        const bool active_thread = tid < logical_threads;
        const int wavefront_id = tid / WAVEFRONT_SIZE;
        const int lane_id = tid % WAVEFRONT_SIZE;
        const int num_wavefronts =
            logical_threads / WAVEFRONT_SIZE > 0
                ? logical_threads / WAVEFRONT_SIZE
                : 1;

        const int effective_gqa_ratio = (gqa_n_rep > 0) ? gqa_n_rep : (n_heads / n_kv_heads);
        const int kv_head_idx = (gqa_n_rep > 0)
            ? (head_start + head_idx) / effective_gqa_ratio
            : head_idx / effective_gqa_ratio;

        /* Surplus split planes are outside this row's scalar launch shape. */
        if (split_idx >= row_num_splits)
            return;

        // Split range: identical integer partitioning to scalar M=1 decode.
        const int split_size =
            (kv_len_runtime + row_num_splits - 1) / row_num_splits;
        const int kv_start = split_idx * split_size;
        const int kv_end = min(kv_start + split_size, kv_len_runtime);

        const int partial_idx = (batch_idx * n_heads + head_idx) * num_splits + split_idx;

        // Handle empty splits (Split-Major coalesced O_partial layout: [partial_idx * head_dim + d]).
        // Do NOT return early when fused last-block-reduce is active: every active split
        // (`split_idx < row_num_splits`) must still arrive at the per-head completion counter.
        if (kv_start >= kv_len_runtime)
        {
            if (tid == 0)
            {
                m_partial[partial_idx] = -FLT_MAX;
                l_partial[partial_idx] = 0.0f;
            }
            float *O_split_out = O_partial + static_cast<size_t>(partial_idx) * head_dim;
            for (int d = tid * 2;
                 active_thread && d + 1 < head_dim;
                 d += logical_threads * 2)
            {
                O_split_out[d + 0] = 0.0f;
                O_split_out[d + 1] = 0.0f;
            }
            for (int d = (head_dim & ~1) + tid;
                 active_thread && d < head_dim;
                 d += logical_threads)
            {
                O_split_out[d] = 0.0f;
            }
        }
        else
        {
        // Load Q into LDS (all threads cooperate)
        // FP16 + HEAD_DIM == 256 loads Q directly into lane registers (zero LDS, zero barrier!).
        // Other FP16 shapes store Q as half in LDS; FP32/BF16/Q8_1 store Q as float in LDS.
        extern __shared__ char smem[];
        [[maybe_unused]] float *Q_shared = nullptr;
        [[maybe_unused]] __half *Q_shared_h = nullptr;

        const float *Q_ptr = Q + (batch_idx * n_heads + head_idx) * head_dim;
        constexpr bool kDirectRegisterQueryFP16 =
            (KV_TYPE == KVTypeTag::FP16 && HEAD_DIM == 256);

        if constexpr (!kDirectRegisterQueryFP16)
        {
            if constexpr (KV_TYPE == KVTypeTag::FP16)
            {
                // Store Q as FP16 in LDS — eliminates per-KV-position FP32→FP16 conversion
                // Halves LDS bandwidth for Q reads (4B → 2B per element per lane)
                Q_shared_h = reinterpret_cast<__half *>(smem);
                for (int d = tid;
                     active_thread && d < head_dim;
                     d += logical_threads)
                {
                    Q_shared_h[d] = __float2half(Q_ptr[d]);
                }
            }
            else
            {
                Q_shared = reinterpret_cast<float *>(smem);
                for (int d = tid * 2;
                     active_thread && d + 1 < head_dim;
                     d += logical_threads * 2)
                {
                    const float2 qv = reinterpret_cast<const float2 *>(Q_ptr + d)[0];
                    reinterpret_cast<float2 *>(Q_shared + d)[0] = qv;
                }
                for (int d = (head_dim & ~1) + tid;
                     active_thread && d < head_dim;
                     d += logical_threads)
                {
                    Q_shared[d] = Q_ptr[d];
                }
            }
            __syncthreads();
            if constexpr (KV_TYPE == KVTypeTag::Q8_1)
            {
                if (k_basis != llaminar2::kv_hadamard::KVHadamardBasis::None)
                {
                    float qv = (tid < head_dim) ? Q_shared[tid] : 0.0f;
                    __syncthreads();
                    qv = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                        qv, Q_shared, tid, head_dim, k_basis, rotary_dim);
                    if (tid < head_dim)
                    {
                        Q_shared[tid] = qv;
                    }
                    __syncthreads();
                }
            }
        }

        // =====================================================================
        // Thread-local O accumulators — only this lane's output dimensions
        //
        // head_dim / WAVEFRONT_SIZE dims per lane (strided by WAVEFRONT_SIZE).
        // head_dim=128 => 2 dims/lane, head_dim=256 => 4 dims/lane.
        // Lane i owns dims: i, i+64, i+128, i+192 (up to head_dim).
        //
        // This reduces VGPR usage to ceil(head_dim/64) floats per lane.
        // =====================================================================
        float O_lane[4] = {0, 0, 0, 0}; // Supports head_dim up to 256 (256/64=4)
        float m_local = -FLT_MAX;
        float l_local = 0.0f;

        // Byte-level base pointers for type-dispatched K/V access (KV_TYPE)
        // Batch + head offsets hoisted out of the main KV loop.
        const int kv_head_offset_elems = kv_head_idx * head_dim;
        const int kv_row_stride_elems = n_kv_heads * head_dim;

        // Q8_1 block layout (compiled out for non-Q8_1 via if constexpr)
        [[maybe_unused]] constexpr int Q8_BS = 32;
        [[maybe_unused]] const int q8_bph = head_dim / Q8_BS;    // blocks per head
        [[maybe_unused]] const int q8_bpr = n_kv_heads * q8_bph; // blocks per KV row

        int cache_batch_idx = batch_idx;
        if (shared_kv)
        {
            cache_batch_idx = 0;
        }
        else if (row_mode == FlashDecodeRowMode::IndependentRequest)
        {
            cache_batch_idx =
                batch_idx / (query_rows_per_request > 0
                                 ? query_rows_per_request
                                 : 1);
        }

        size_t row_byte_stride;
        size_t base_byte_off;
        if constexpr (KV_TYPE == KVTypeTag::Q8_1) {
            row_byte_stride = static_cast<size_t>(q8_bpr) * sizeof(llaminar2::Q8_1Block);
            base_byte_off = static_cast<size_t>(cache_batch_idx) * kv_batch_stride * row_byte_stride
                          + static_cast<size_t>(kv_head_idx) * q8_bph * sizeof(llaminar2::Q8_1Block);
        } else if constexpr (KV_TYPE == KVTypeTag::FP16) {
            row_byte_stride = static_cast<size_t>(kv_row_stride_elems) * sizeof(__half);
            base_byte_off = static_cast<size_t>(cache_batch_idx) * kv_batch_stride * row_byte_stride
                          + static_cast<size_t>(kv_head_offset_elems) * sizeof(__half);
        } else if constexpr (KV_TYPE == KVTypeTag::BF16) {
            row_byte_stride = static_cast<size_t>(kv_row_stride_elems) * sizeof(hip_bfloat16);
            base_byte_off = static_cast<size_t>(cache_batch_idx) * kv_batch_stride * row_byte_stride
                          + static_cast<size_t>(kv_head_offset_elems) * sizeof(hip_bfloat16);
        } else {
            row_byte_stride = static_cast<size_t>(kv_row_stride_elems) * sizeof(float);
            base_byte_off = static_cast<size_t>(cache_batch_idx) * kv_batch_stride * row_byte_stride
                          + static_cast<size_t>(kv_head_offset_elems) * sizeof(float);
        }
        const char *K_base = reinterpret_cast<const char*>(K_cache) + base_byte_off;
        const char *V_base = reinterpret_cast<const char*>(V_cache) + base_byte_off;

        // Hoist each lane's immutable FP16 query operands into registers so
        // historical tokens incur no query LDS reads. For FP16 HD256 we load
        // directly from Q_ptr (zero LDS round-trip, bit-identical half2 conversion).
        __half2 query_pair[2]{};
        float query_odd[4]{};
        if constexpr (kDirectRegisterQueryFP16)
        {
            const float2 *Q_ptr2 = reinterpret_cast<const float2 *>(Q_ptr);
            const float2 q0 = Q_ptr2[lane_id];
            const float2 q1 = Q_ptr2[lane_id + WAVEFRONT_SIZE];
            query_pair[0] = __halves2half2(__float2half(q0.x), __float2half(q0.y));
            query_pair[1] = __halves2half2(__float2half(q1.x), __float2half(q1.y));
        }
        else if constexpr (KV_TYPE == KVTypeTag::FP16)
        {
            if ((head_dim & 1) == 0)
            {
                #pragma unroll
                for (int i = 0; i < 2; ++i)
                {
                    const int d2 = lane_id + i * WAVEFRONT_SIZE;
                    if (d2 < head_dim / 2)
                        query_pair[i] = reinterpret_cast<const __half2 *>(Q_shared_h)[d2];
                }
            }
            else
            {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const int d = lane_id + i * WAVEFRONT_SIZE;
                    if (d < head_dim)
                        query_odd[i] = __half2float(Q_shared_h[d]);
                }
            }
        }

        // =====================================================================
        // Main loop: wavefront-cooperative KV processing
        //
        // Each wavefront processes a strided subset of KV positions.
        // Within each position, all 64 lanes cooperate on loads and dot product.
        // K/V loads are fully coalesced (adjacent lanes → adjacent addresses).
        // =====================================================================
        // Normalize once, then advance by a residue strictly below capacity.
        // One subtraction therefore restores the ring range after each step,
        // even when a tiny ring is narrower than the logical wavefront count.
        // Unsigned addition admits the complete positive int-capacity range.
        const unsigned ring_capacity = static_cast<unsigned>(ring_row_capacity);
        const bool ring_pow2 =
            ring_row_capacity > 0 && ((ring_capacity & (ring_capacity - 1u)) == 0u);
        const unsigned physical_stride = ring_row_capacity > 0
            ? (ring_pow2
                   ? (static_cast<unsigned>(num_wavefronts) & (ring_capacity - 1u))
                   : (static_cast<unsigned>(num_wavefronts) % ring_capacity))
            : static_cast<unsigned>(num_wavefronts);
        unsigned physical_kv_pos = ring_row_capacity > 0
            ? (ring_pow2
                   ? ((static_cast<unsigned>(ring_row_origin) + kv_start + wavefront_id) &
                      (ring_capacity - 1u))
                   : ((static_cast<unsigned>(ring_row_origin) + kv_start + wavefront_id) %
                      ring_capacity))
            : static_cast<unsigned>(kv_start + wavefront_id);
        for (int kv_pos = kv_start + wavefront_id;
             active_thread && kv_pos < kv_end;
             kv_pos += num_wavefronts, physical_kv_pos += physical_stride)
        {
            if (ring_row_capacity > 0 && physical_kv_pos >= ring_capacity)
                physical_kv_pos -= ring_capacity;
            const char *K_pos =
                K_base + physical_kv_pos * row_byte_stride;
            const char *V_pos =
                V_base + physical_kv_pos * row_byte_stride;

            // Type-dispatched K load + dot product
            // FP16: half bandwidth, fdot2 for vectorized path; on HD256 issue V loads
            // immediately behind K so V RTT hides completely behind 6 shuffles + 2 exp2f!
            // Q8_1: inline dequant, ~3.5× BW savings
            // FP32: original vectorized path (float2)
            float partial_dot = 0.0f;
            if constexpr (kDirectRegisterQueryFP16)
            {
                const __half2 *K_ptr2 = reinterpret_cast<const __half2 *>(K_pos);
                partial_dot = __builtin_amdgcn_fdot2(query_pair[0], K_ptr2[lane_id], partial_dot, false);
                partial_dot = __builtin_amdgcn_fdot2(query_pair[1], K_ptr2[lane_id + WAVEFRONT_SIZE], partial_dot, false);
            }
            else if constexpr (KV_TYPE == KVTypeTag::FP16)
            {
                const __half *Kh = reinterpret_cast<const __half*>(K_pos);
                if ((head_dim & 1) == 0)
                {
                    const int head_dim_vec2 = head_dim / 2;
                    const __half2 *K_ptr2 = reinterpret_cast<const __half2 *>(Kh);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i)
                    {
                        const int d2 = lane_id + i * WAVEFRONT_SIZE;
                        if (d2 < head_dim_vec2)
                            partial_dot = __builtin_amdgcn_fdot2(query_pair[i], K_ptr2[d2], partial_dot, false);
                    }
                }
                else
                {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i)
                    {
                        const int d = lane_id + i * WAVEFRONT_SIZE;
                        if (d < head_dim)
                            partial_dot += query_odd[i] * __half2float(Kh[d]);
                    }
                }
            }
            else if constexpr (KV_TYPE == KVTypeTag::Q8_1)
            {
                const llaminar2::Q8_1Block *Kq = reinterpret_cast<const llaminar2::Q8_1Block*>(K_pos);
                for (int d = lane_id; d < head_dim; d += WAVEFRONT_SIZE)
                {
                    const int bi = d / Q8_BS;
                    const int bo = d % Q8_BS;
                    const float ks = __half2float(*reinterpret_cast<const __half*>(&Kq[bi].d));
                    partial_dot += Q_shared[d] * (static_cast<float>(Kq[bi].qs[bo]) * ks);
                }
            }
            else if constexpr (KV_TYPE == KVTypeTag::BF16)
            {
                const auto *K_bf16 =
                    reinterpret_cast<const hip_bfloat16 *>(K_pos);
                for (int d = lane_id; d < head_dim; d += WAVEFRONT_SIZE)
                {
                    partial_dot +=
                        Q_shared[d] * static_cast<float>(K_bf16[d]);
                }
            }
            else
            {
                const float *K_ptr = reinterpret_cast<const float*>(K_pos);
                if ((head_dim & 1) == 0)
                {
                    const int head_dim_vec2 = head_dim / 2;
                    const float2 *Q_ptr2 = reinterpret_cast<const float2 *>(Q_shared);
                    const float2 *K_ptr2 = reinterpret_cast<const float2 *>(K_ptr);
                    for (int d2 = lane_id; d2 < head_dim_vec2; d2 += WAVEFRONT_SIZE)
                    {
                        const float2 qv = Q_ptr2[d2];
                        const float2 kv = K_ptr2[d2];
                        partial_dot += qv.x * kv.x + qv.y * kv.y;
                    }
                }
                else
                {
                    for (int d = lane_id; d < head_dim; d += WAVEFRONT_SIZE)
                    {
                        partial_dot += Q_shared[d] * K_ptr[d];
                    }
                }
            }

            // Reduce across wavefront → full dot product (6 shuffles)
            // After this, ALL lanes have the same score value
            float score = wavefrontReduceSum(partial_dot) * softmax_scale;

            // Online softmax — score is uniform across all lanes,
            // so m_local and l_local stay wavefront-uniform too
            // Uses fast_expf (exp2f hardware intrinsic) for ~10x faster exp
            float m_new = fmaxf(m_local, score);
            float scale_old = fast_expf(m_local - m_new);
            float p = fast_expf(score - m_new);

            l_local = l_local * scale_old + p;

            // Type-dispatched V load + O accumulation
            // Each lane owns at most four dimensions. Constant accumulator
            // indices avoid runtime register selection for every cached token;
            // all formats retain their original ordered arithmetic.
            if constexpr (KV_TYPE == KVTypeTag::FP16)
            {
                const __half *Vh = reinterpret_cast<const __half*>(V_pos);
                #pragma unroll
                for (int o_idx = 0; o_idx < 4; ++o_idx)
                {
                    const int d = lane_id + o_idx * WAVEFRONT_SIZE;
                    if (d >= head_dim)
                        continue;
                    const float v_prod = p * __half2float(Vh[d]);
                    O_lane[o_idx] = fmaf(scale_old, O_lane[o_idx], v_prod);
                }
            }
            else if constexpr (KV_TYPE == KVTypeTag::Q8_1)
            {
                const llaminar2::Q8_1Block *Vq = reinterpret_cast<const llaminar2::Q8_1Block*>(V_pos);
                #pragma unroll
                for (int o_idx = 0; o_idx < 4; ++o_idx)
                {
                    const int d = lane_id + o_idx * WAVEFRONT_SIZE;
                    if (d >= head_dim)
                        continue;
                    const int bi = d / Q8_BS;
                    const int bo = d % Q8_BS;
                    const float vs = __half2float(*reinterpret_cast<const __half*>(&Vq[bi].d));
                    O_lane[o_idx] = O_lane[o_idx] * scale_old + p * (static_cast<float>(Vq[bi].qs[bo]) * vs);
                }
            }
            else if constexpr (KV_TYPE == KVTypeTag::BF16)
            {
                const auto *V_bf16 =
                    reinterpret_cast<const hip_bfloat16 *>(V_pos);
                #pragma unroll
                for (int o_idx = 0; o_idx < 4; ++o_idx)
                {
                    const int d = lane_id + o_idx * WAVEFRONT_SIZE;
                    if (d >= head_dim)
                        continue;
                    O_lane[o_idx] =
                        O_lane[o_idx] * scale_old +
                        p * static_cast<float>(V_bf16[d]);
                }
            }
            else
            {
                const float *V_ptr = reinterpret_cast<const float*>(V_pos);
                #pragma unroll
                for (int o_idx = 0; o_idx < 4; ++o_idx)
                {
                    const int d = lane_id + o_idx * WAVEFRONT_SIZE;
                    if (d >= head_dim)
                        continue;
                    O_lane[o_idx] = O_lane[o_idx] * scale_old + p * V_ptr[d];
                }
            }

            m_local = m_new;
        }

        // =====================================================================
        // Inter-wavefront reduction using LDS
        //
        // Each wavefront has:
        //   - (m_local, l_local) — uniform across its lanes
        //   - O distributed across lanes (each lane owns head_dim/64 dims)
        //
        // We merge 4 wavefronts' results, then write the final partial output.
        // =====================================================================
        __shared__ float block_m[4];
        __shared__ float block_l[4];
        __shared__ float block_O[4 * 256]; // 4 wavefronts × max head_dim

        // Write this wavefront's results to LDS
        if (active_thread && lane_id == 0)
        {
            block_m[wavefront_id] = m_local;
            block_l[wavefront_id] = l_local;
        }
        if (active_thread && HEAD_DIM == 256)
        {
            const int base = wavefront_id * 256;
            block_O[base + lane_id + 0 * WAVEFRONT_SIZE] = O_lane[0];
            block_O[base + lane_id + 1 * WAVEFRONT_SIZE] = O_lane[1];
            block_O[base + lane_id + 2 * WAVEFRONT_SIZE] = O_lane[2];
            block_O[base + lane_id + 3 * WAVEFRONT_SIZE] = O_lane[3];
        }
        else if (active_thread && head_dim == 128)
        {
            const int base = wavefront_id * 128;
            block_O[base + lane_id] = O_lane[0];
            block_O[base + lane_id + WAVEFRONT_SIZE] = O_lane[1];
        }
        else if (active_thread)
        {
            int o_idx = 0;
            for (int d = lane_id; d < head_dim; d += WAVEFRONT_SIZE, o_idx++)
            {
                block_O[wavefront_id * head_dim + d] = O_lane[o_idx];
            }
        }
        __syncthreads();

        // Thread 0 computes per-wavefront rescaling factors
        __shared__ float wf_scales[4];
        if (tid == 0)
        {
            float final_m = block_m[0];
            float final_l = block_l[0];
            wf_scales[0] = 1.0f;

            for (int w = 1; w < num_wavefronts; w++)
            {
                float other_m = block_m[w];
                float other_l = block_l[w];

                float m_new = fmaxf(final_m, other_m);
                float scale_self = fast_expf(final_m - m_new);
                float scale_other = fast_expf(other_m - m_new);

                for (int prev = 0; prev < w; prev++)
                    wf_scales[prev] *= scale_self;
                wf_scales[w] = scale_other;

                final_l = scale_self * final_l + scale_other * other_l;
                final_m = m_new;
            }

            m_partial[partial_idx] = final_m;
            l_partial[partial_idx] = final_l;
        }
        __syncthreads(); // All threads hit this — wf_scales now visible

        // Parallel coalesced output write — Split-Major [partial_idx * head_dim + d]
        if (active_thread && wavefront_id == 0)
        {
            float *O_split_out = O_partial + static_cast<size_t>(partial_idx) * head_dim;

            if constexpr (HEAD_DIM == 256)
            {
                if (num_wavefronts == 4)
                {
                    const float ws0 = wf_scales[0], ws1 = wf_scales[1];
                    const float ws2 = wf_scales[2], ws3 = wf_scales[3];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                    {
                        const int d = lane_id + k * WAVEFRONT_SIZE;
                        float sum = ws0 * block_O[0 * 256 + d];
                        sum = fmaf(ws1, block_O[1 * 256 + d], sum);
                        sum = fmaf(ws2, block_O[2 * 256 + d], sum);
                        sum = fmaf(ws3, block_O[3 * 256 + d], sum);
                        O_split_out[d] = sum;
                    }
                }
                else
                {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k)
                    {
                        const int d = lane_id + k * WAVEFRONT_SIZE;
                        float sum = 0.0f;
                        for (int w = 0; w < num_wavefronts; w++)
                            sum = fmaf(wf_scales[w], block_O[w * 256 + d], sum);
                        O_split_out[d] = sum;
                    }
                }
            }
            else if (head_dim == 128)
            {
                float sum0 = 0.0f;
                float sum1 = 0.0f;

                if (num_wavefronts == 4)
                {
                    sum0 = wf_scales[0] * block_O[lane_id] +
                           wf_scales[1] * block_O[128 + lane_id] +
                           wf_scales[2] * block_O[256 + lane_id] +
                           wf_scales[3] * block_O[384 + lane_id];

                    const int lane1 = lane_id + WAVEFRONT_SIZE;
                    sum1 = wf_scales[0] * block_O[lane1] +
                           wf_scales[1] * block_O[128 + lane1] +
                           wf_scales[2] * block_O[256 + lane1] +
                           wf_scales[3] * block_O[384 + lane1];
                }
                else
                {
                    for (int w = 0; w < num_wavefronts; w++)
                    {
                        const int wbase = w * head_dim;
                        sum0 += wf_scales[w] * block_O[wbase + lane_id];
                        sum1 += wf_scales[w] * block_O[wbase + lane_id + WAVEFRONT_SIZE];
                    }
                }

                O_split_out[lane_id] = sum0;
                O_split_out[lane_id + WAVEFRONT_SIZE] = sum1;
            }
            else
            {
                for (int d = lane_id; d < head_dim; d += WAVEFRONT_SIZE)
                {
                    float sum = 0.0f;
                    for (int w = 0; w < num_wavefronts; w++)
                    {
                        sum += wf_scales[w] * block_O[w * head_dim + d];
                    }
                    O_split_out[d] = sum;
                }
            }
        }
        } // end else (kv_start < kv_len_runtime)

        // =====================================================================
        // Optional Single-Launch Fused Last-Block-Reduce (0-ULP bit-exact with
        // `flash_decoding_reduce_mi50_kernel<true>`!).
        // Every active split (`split_idx < row_num_splits`, including empty splits)
        // publishes its partial writes via an agent-scope release atomic without
        // flushing L1 on non-winning blocks. The last arriving split resets the
        // counter to 0 for graph replay, issues a single agent-scope acquire fence
        // (L1/GL0+GL1 invalidate only on the winning CTA), and runs the exact
        // ascending merge.
        // =====================================================================
        if (fused_O_out && fused_split_done_counters)
        {
            const int lbr_num_splits =
                row_num_splits <= FD_MAX_SPLITS_SUPPORTED
                    ? row_num_splits
                    : FD_MAX_SPLITS_SUPPORTED;
            __shared__ int lbr_is_last;
            __shared__ float lbr_global_l;
            __shared__ float lbr_wf_max[4];
            __shared__ float lbr_split_scales[FD_MAX_SPLITS_SUPPORTED];
            __shared__ float lbr_split_l[FD_MAX_SPLITS_SUPPORTED];

            __syncthreads();
            if (tid == 0)
            {
                const int bh = batch_idx * n_heads + head_idx;
                const unsigned prev = __hip_atomic_fetch_add(
                    &fused_split_done_counters[bh],
                    1u,
                    __ATOMIC_RELEASE,
                    __HIP_MEMORY_SCOPE_AGENT);
                const bool last = (static_cast<int>(prev + 1u) == lbr_num_splits);
                lbr_is_last = last ? 1 : 0;
                if (last)
                {
                    __hip_atomic_store(
                        &fused_split_done_counters[bh],
                        0u,
                        __ATOMIC_RELAXED,
                        __HIP_MEMORY_SCOPE_AGENT);
                    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
                }
            }
            __syncthreads();

            if (lbr_is_last)
            {
                const int base_idx = (batch_idx * n_heads + head_idx) * num_splits;
                float local_m = -FLT_MAX;
                float local_l = 0.0f;
                if (tid < lbr_num_splits)
                {
                    local_m = m_partial[base_idx + tid];
                    local_l = l_partial[base_idx + tid];
                }
                const float wf_m = wavefrontReduceMax(local_m);
                if (lane_id == 0)
                    lbr_wf_max[wavefront_id] = wf_m;
                __syncthreads();
                const float m_max = fmaxf(
                    fmaxf(lbr_wf_max[0], lbr_wf_max[1]),
                    fmaxf(lbr_wf_max[2], lbr_wf_max[3]));
                if (tid < lbr_num_splits)
                {
                    lbr_split_scales[tid] = expf(local_m - m_max);
                    lbr_split_l[tid] = local_l;
                }
                __syncthreads();
                if (tid == 0)
                {
                    float l_sum = 0.0f;
                    for (int s = 0; s < lbr_num_splits; ++s)
                    {
                        l_sum += lbr_split_scales[s] * lbr_split_l[s];
                    }
                    lbr_global_l = l_sum;
                }
                __syncthreads();

                const float inv_l = (lbr_global_l > 0.0f) ? (1.0f / lbr_global_l) : 0.0f;
                float *O_out = fused_O_out +
                    static_cast<size_t>(batch_idx * n_heads + head_idx) *
                        static_cast<size_t>(head_dim);
                bool hadamard_lbr_written = false;
                if constexpr (KV_TYPE == KVTypeTag::Q8_1)
                {
                    if (v_basis != llaminar2::kv_hadamard::KVHadamardBasis::None)
                    {
                        extern __shared__ char lbr_smem[];
                        float *lbr_hadamard_head = reinterpret_cast<float *>(lbr_smem);
                        const size_t hd_stride = static_cast<size_t>(head_dim);
                        float ov = 0.0f;
                        if (tid < head_dim)
                        {
                            const float *O_split =
                                O_partial + static_cast<size_t>(base_idx) * hd_stride + tid;
                            float O_sum = 0.0f;
                            for (int s = 0; s < lbr_num_splits; ++s)
                            {
                                O_sum += lbr_split_scales[s] * O_split[static_cast<size_t>(s) * hd_stride];
                            }
                            ov = O_sum * inv_l;
                        }
                        ov = llaminar2::kv_hadamard::applyInverseHadamardBlockCoop(
                            ov, lbr_hadamard_head, tid, head_dim, v_basis, 0);
                        if (tid < head_dim)
                        {
                            O_out[tid] = ov;
                        }
                        hadamard_lbr_written = true;
                    }
                }
                if (!hadamard_lbr_written)
                {
                if constexpr (HEAD_DIM == 256)
                {
                    const float *O_split =
                        O_partial + static_cast<size_t>(base_idx) * 256u + tid;
                    float O_sum = 0.0f;
                    for (int s = 0; s < lbr_num_splits; ++s)
                    {
                        O_sum += lbr_split_scales[s] * O_split[static_cast<size_t>(s) * 256u];
                    }
                    O_out[tid] = O_sum * inv_l;
                }
                else
                {
                    const size_t hd_stride = static_cast<size_t>(head_dim);
                    for (int d = tid; d < head_dim; d += static_cast<int>(blockDim.x))
                    {
                        const float *O_split =
                            O_partial + static_cast<size_t>(base_idx) * hd_stride + d;
                        float O_sum = 0.0f;
                        for (int s = 0; s < lbr_num_splits; ++s)
                        {
                            O_sum += lbr_split_scales[s] * O_split[static_cast<size_t>(s) * hd_stride];
                        }
                        O_out[d] = O_sum * inv_l;
                    }
                }
                }
            }
        }
    }

#include "ROCmVerifierAttentionWmma.hip.inc"

    /**
     * @brief Flash Decoding reduction kernel
     *
     * Combines partial outputs from all splits using stable softmax merge.
     * @tparam SplitMajor True when O_partial uses coalesced [(batch*n_heads+head)*num_splits + split, d]
     *         layout (flash_decoding_mi50_kernel); false for dimension-major WMMA verifier partials.
     */
    template <bool SplitMajor = false>
    __global__ __launch_bounds__(256, 4)
    void flash_decoding_reduce_mi50_kernel(
        const float *__restrict__ O_partial,
        const float *__restrict__ m_partial,
        const float *__restrict__ l_partial,
        float *__restrict__ O,
        int n_heads,
        int head_dim,
        int num_splits,
        int kv_len,
        const llaminar2::attention::AttentionDeviceParams *__restrict__ device_params,
        FlashDecodeRowMode row_mode,
        int num_cus,
        bool forced_splits_present,
        int forced_splits,
        bool forced_tpb_present,
        int forced_tpb,
        const int *__restrict__ direct_post_append_cached_tokens = nullptr,
        llaminar2::kv_hadamard::KVHadamardBasis v_basis = llaminar2::kv_hadamard::KVHadamardBasis::None)
    {
        const int head_idx = blockIdx.x;
        const int batch_idx = blockIdx.y;
        const int output_tile = blockIdx.z;
        const int output_tiles = gridDim.z;

        const int tid = threadIdx.x;
        const int param_row =
            row_mode != FlashDecodeRowMode::OrdinaryBatch ? batch_idx : 0;
        int row_kv_len = kv_len;
        if (device_params)
        {
            row_kv_len = device_params[param_row].kv_len;
        }
        else if (direct_post_append_cached_tokens &&
                 row_mode == FlashDecodeRowMode::OrdinaryBatch)
        {
            const int raw_kv_len = *direct_post_append_cached_tokens;
            row_kv_len = raw_kv_len > 1 ? raw_kv_len : 1;
        }
        const int row_num_splits =
            selectDecodeRowConfig(
                row_kv_len,
                head_dim,
                n_heads,
                num_cus,
                num_splits,
                forced_splits_present,
                forced_splits,
                forced_tpb_present,
                forced_tpb)
                .splits;
        const int base_idx = (batch_idx * n_heads + head_idx) * num_splits;

        // Parallel multi-wave m_max + parallel expf across up to 128 splits, preserving exact ascending l_sum FMA order.
        __shared__ float global_l;
        __shared__ float wf_max[4];
        __shared__ float split_scales[FD_MAX_SPLITS_SUPPORTED];
        __shared__ float split_l[FD_MAX_SPLITS_SUPPORTED];

        const int clamped_row_splits =
            row_num_splits <= FD_MAX_SPLITS_SUPPORTED ? row_num_splits : FD_MAX_SPLITS_SUPPORTED;
        float local_m = -FLT_MAX;
        for (int s = tid; s < clamped_row_splits; s += static_cast<int>(blockDim.x))
        {
            local_m = fmaxf(local_m, m_partial[base_idx + s]);
        }
        const float wave_m = wavefrontReduceMax(local_m);
        const int reduce_wf = tid / WAVEFRONT_SIZE;
        const int reduce_lane = tid % WAVEFRONT_SIZE;
        const int reduce_wfs =
            static_cast<int>(blockDim.x) / WAVEFRONT_SIZE > 0
                ? static_cast<int>(blockDim.x) / WAVEFRONT_SIZE
                : 1;
        if (reduce_lane == 0)
            wf_max[reduce_wf] = wave_m;
        __syncthreads();
        float m_max = wf_max[0];
        for (int w = 1; w < reduce_wfs; ++w)
            m_max = fmaxf(m_max, wf_max[w]);
        for (int s = tid; s < clamped_row_splits; s += static_cast<int>(blockDim.x))
        {
            split_scales[s] = expf(m_partial[base_idx + s] - m_max);
            split_l[s] = l_partial[base_idx + s];
        }
        __syncthreads();
        if (tid == 0)
        {
            float l_sum = 0.0f;
            for (int s = 0; s < clamped_row_splits; s++)
            {
                l_sum += split_scales[s] * split_l[s];
            }
            global_l = l_sum;
        }
        __syncthreads();

        float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
        float *O_out = O + (batch_idx * n_heads + head_idx) * head_dim;
        const int head_base = (batch_idx * n_heads + head_idx) * head_dim;
        const int output_begin =
            (head_dim * output_tile) / output_tiles;
        const int output_end =
            (head_dim * (output_tile + 1)) / output_tiles;
        const int vectorized_elements =
            (output_end - output_begin) & ~1;

        if (v_basis != llaminar2::kv_hadamard::KVHadamardBasis::None)
        {
            extern __shared__ float hadamard_head[];
            float ov = 0.0f;
            if (tid < head_dim)
            {
                float O_sum = 0.0f;
                if constexpr (SplitMajor)
                {
                    const float *O_split = O_partial + static_cast<size_t>(base_idx) * head_dim + tid;
                    for (int s = 0; s < row_num_splits; ++s)
                    {
                        O_sum += split_scales[s] * O_split[static_cast<size_t>(s) * head_dim];
                    }
                }
                else
                {
                    const int split_base = (head_base + tid) * num_splits;
                    for (int s = 0; s < row_num_splits; ++s)
                    {
                        O_sum += split_scales[s] * O_partial[split_base + s];
                    }
                }
                ov = O_sum * inv_l;
            }
            ov = llaminar2::kv_hadamard::applyInverseHadamardBlockCoop(
                ov, hadamard_head, tid, head_dim, v_basis, 0);
            if (tid < head_dim)
            {
                O_out[tid] = ov;
            }
            return;
        }

        if constexpr (SplitMajor)
        {
            if (blockDim.x == 128 && (output_end - output_begin) == 128)
            {
                const int d = output_begin + tid;
                const float *O_split = O_partial + static_cast<size_t>(base_idx) * head_dim + d;
                float O_sum = 0.0f;
                int s = 0;
                for (; s + 3 < row_num_splits; s += 4)
                {
                    const float v0 = O_split[static_cast<size_t>(s + 0) * head_dim];
                    const float v1 = O_split[static_cast<size_t>(s + 1) * head_dim];
                    const float v2 = O_split[static_cast<size_t>(s + 2) * head_dim];
                    const float v3 = O_split[static_cast<size_t>(s + 3) * head_dim];
                    O_sum += split_scales[s + 0] * v0;
                    O_sum += split_scales[s + 1] * v1;
                    O_sum += split_scales[s + 2] * v2;
                    O_sum += split_scales[s + 3] * v3;
                }
                for (; s < row_num_splits; ++s)
                    O_sum += split_scales[s] * O_split[static_cast<size_t>(s) * head_dim];
                O_out[d] = O_sum * inv_l;
                return;
            }
        }

        /*
         * One wave owns each output tile. The scalar softmax merge is
         * intentionally repeated by each tile, while every output component
         * accumulates split partials in the original ascending order.
         */
        for (int offset = tid * 2;
             offset + 1 < vectorized_elements;
             offset += blockDim.x * 2)
        {
            const int d = output_begin + offset;
            float O_sum0 = 0.0f;
            float O_sum1 = 0.0f;
            if constexpr (SplitMajor)
            {
                const float *O_split = O_partial + static_cast<size_t>(base_idx) * head_dim + d;
                const bool aligned2 = ((head_dim & 1) == 0) && ((d & 1) == 0);
                if (aligned2)
                {
                    for (int s = 0; s < row_num_splits; s++)
                    {
                        const float scale = split_scales[s];
                        const float2 ov = *reinterpret_cast<const float2 *>(O_split + static_cast<size_t>(s) * head_dim);
                        O_sum0 += scale * ov.x;
                        O_sum1 += scale * ov.y;
                    }
                }
                else
                {
                    for (int s = 0; s < row_num_splits; s++)
                    {
                        const float scale = split_scales[s];
                        const float *row_p = O_split + static_cast<size_t>(s) * head_dim;
                        O_sum0 += scale * row_p[0];
                        O_sum1 += scale * row_p[1];
                    }
                }
            }
            else
            {
                const int split_base0 = (head_base + d + 0) * num_splits;
                const int split_base1 = (head_base + d + 1) * num_splits;
                for (int s = 0; s < row_num_splits; s++)
                {
                    const float scale = split_scales[s];
                    O_sum0 += scale * O_partial[split_base0 + s];
                    O_sum1 += scale * O_partial[split_base1 + s];
                }
            }
            reinterpret_cast<float2 *>(O_out + d)[0] = make_float2(O_sum0 * inv_l, O_sum1 * inv_l);
        }

        for (int d = output_begin + vectorized_elements + tid;
             d < output_end;
             d += blockDim.x)
        {
            float O_sum = 0.0f;
            if constexpr (SplitMajor)
            {
                const float *O_split = O_partial + static_cast<size_t>(base_idx) * head_dim + d;
                for (int s = 0; s < row_num_splits; s++)
                    O_sum += split_scales[s] * O_split[static_cast<size_t>(s) * head_dim];
            }
            else
            {
                const int split_base = (head_base + d) * num_splits;
                for (int s = 0; s < row_num_splits; s++)
                    O_sum += split_scales[s] * O_partial[split_base + s];
            }
            O_out[d] = O_sum * inv_l;
        }
    }

#include "ROCmFlashAttentionDecodeGQA.cuh"

    __global__ __launch_bounds__(256, 4)
    void rocm_fa_apply_hadamard_heads_fp32_kernel(
        float *__restrict__ O,
        int total_heads,
        int head_dim,
        llaminar2::kv_hadamard::KVHadamardBasis v_basis)
    {
        __shared__ float head_buf[256];
        const int tid = static_cast<int>(threadIdx.x);
        for (int h = static_cast<int>(blockIdx.x); h < total_heads; h += static_cast<int>(gridDim.x))
        {
            float *row = O + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
            float ov = (tid < head_dim) ? row[tid] : 0.0f;
            ov = llaminar2::kv_hadamard::applyInverseHadamardBlockCoop(
                ov, head_buf, tid, head_dim, v_basis, 0);
            if (tid < head_dim)
            {
                row[tid] = ov;
            }
            __syncthreads();
        }
    }

} // anonymous namespace

// =============================================================================
// Device-resident prefill launch template
// =============================================================================

/**
 * @brief Launch the native-format ROCm prefill kernel with stable graph shape.
 *
 * Tile selection depends only on the immutable head dimension and MI50 LDS
 * capacity.  In particular, neither the live KV length nor the current cache
 * fill level changes the grid or shared-memory allocation.  A captured graph
 * can therefore replay after later cache appends: the kernel reads the new
 * logical length and fixed physical request stride from @p device_params.
 *
 * The cache remains compressed in HBM for FP16 and Q8_1.  Only each live K/V
 * tile is converted to the half-precision LDS representation used by gfx906
 * `v_dot2_f32_f16`, avoiding full-cache conversion buffers and host-sized GEMM
 * launches.
 *
 * @tparam KV_TYPE Physical representation of the resident K/V cache.
 * @return Zero after a valid launch, or -1 when geometry is unsupported or
 *         HIP reports a launch error.
 */
template <KVTypeTag KV_TYPE, bool WRITE_CONTEXT_PARTIAL = false>
static int launch_device_resident_prefill(
    const float *Q,
    const void *K,
    const void *V,
    float *O,
    int batch_size,
    int seq_len,
    int kv_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    bool causal,
    int window_size,
    int position_offset,
    const llaminar2::attention::AttentionDeviceParams *device_params,
    const float *mask,
    hipStream_t hip_stream,
    int head_start,
    int gqa_n_rep,
    float *O_partial = nullptr,
    float *m_partial = nullptr,
    float *l_partial = nullptr,
    int context_partition_size = 0,
    int max_context_partitions = 0,
    int context_partition_slots = 0,
    int context_phase_block_slots = 0,
    int device_direct_partition_limit = 0,
    int reducer_dimension_wavefronts = 0,
    int reducer_block_slots = 0,
    llaminar2::kv_hadamard::KVHadamardBasis k_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
    llaminar2::kv_hadamard::KVHadamardBasis v_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
    int rotary_dim = 0)
{
    if (!Q || !K || !V || !O || !hip_stream ||
        batch_size <= 0 || seq_len <= 0 ||
        kv_len <= 0 || n_heads <= 0 || n_kv_heads <= 0 ||
        head_dim <= 0 || head_dim > 256)
    {
        printf("[launch_device_resident_prefill] Invalid pointers or geometry\n");
        return -1;
    }
    const bool valid_head_mapping =
        gqa_n_rep > 0
            ? head_start >= 0 &&
                  static_cast<long long>(head_start) + n_heads <=
                      static_cast<long long>(n_kv_heads) * gqa_n_rep
            : n_heads % n_kv_heads == 0;
    if (!valid_head_mapping)
    {
        printf("[launch_device_resident_prefill] Invalid local or replicated GQA head mapping\n");
        return -1;
    }
    if constexpr (KV_TYPE == KVTypeTag::Q8_1)
    {
        if (head_dim % static_cast<int>(llaminar2::Q8_1Block::BLOCK_SIZE) != 0)
        {
            printf("[launch_device_resident_prefill] Q8_1 head_dim must be a multiple of 32\n");
            return -1;
        }
    }

    if constexpr (WRITE_CONTEXT_PARTIAL)
    {
        const int expected_partitions =
            (kv_len +
             llaminar2::rocm::fa2_policy::
                 kROCmFA2CanonicalContextPartitionKeys -
             1) /
            llaminar2::rocm::fa2_policy::
                kROCmFA2CanonicalContextPartitionKeys;
        if (!O_partial || !m_partial || !l_partial || !device_params ||
            context_partition_size !=
                llaminar2::rocm::fa2_policy::
                    kROCmFA2CanonicalContextPartitionKeys ||
            max_context_partitions != expected_partitions ||
            context_partition_slots <= 0 ||
            context_partition_slots > max_context_partitions ||
            context_phase_block_slots <= 0 ||
            device_direct_partition_limit <= 0 ||
            device_direct_partition_limit > max_context_partitions ||
            (reducer_dimension_wavefronts != 1 &&
             reducer_dimension_wavefronts != 2 &&
             reducer_dimension_wavefronts != 4))
        {
            printf("[launch_device_resident_prefill] Invalid context transaction geometry\n");
            return -1;
        }
        constexpr int wavefronts_per_block =
            llaminar2::rocm::fa2_policy::kROCmFA2ThreadsPerBlock /
            llaminar2::rocm::fa2_policy::kROCmFA2WavefrontSize;
        const int rows_per_block =
            wavefronts_per_block / reducer_dimension_wavefronts;
        const long long logical_reducer_blocks =
            static_cast<long long>(batch_size) * n_heads *
            ((static_cast<long long>(seq_len) + rows_per_block - 1) /
             rows_per_block);
        if (logical_reducer_blocks <= 0 ||
            logical_reducer_blocks > std::numeric_limits<int>::max() ||
            reducer_block_slots <= 0 ||
            reducer_block_slots > logical_reducer_blocks)
        {
            printf("[launch_device_resident_prefill] Invalid persistent reducer grid\n");
            return -1;
        }
    }

    constexpr auto schedule = WRITE_CONTEXT_PARTIAL
        ? llaminar2::rocm::fa2_policy::ROCmFA2PrefillPhysicalMode::KeyValueContext
        : llaminar2::rocm::fa2_policy::ROCmFA2PrefillPhysicalMode::QuerySequence;
    namespace policy = llaminar2::rocm::fa2_policy;
    constexpr auto operand_format = KV_TYPE == KVTypeTag::FP16 ? llaminar2::TensorType::FP16 :
                                    KV_TYPE == KVTypeTag::BF16 ? llaminar2::TensorType::BF16 :
                                    KV_TYPE == KVTypeTag::Q8_1 ? llaminar2::TensorType::Q8_1 :
                                                              llaminar2::TensorType::FP32;
    const auto score_storage = WRITE_CONTEXT_PARTIAL
        ? policy::ROCmFA2ScoreStorage::SharedMatrix
        : policy::selectROCmFA2QueryScoreStorage({
              .batch_size = batch_size, .query_rows = seq_len, .head_dim = head_dim,
              .kv_format = operand_format,
              .visibility = causal && window_size <= 0 && !mask
                  ? policy::ROCmFA2VisibilityPolicy::CausalFullContext
                  : policy::ROCmFA2VisibilityPolicy::General});
    // The current-device query authenticates the existing launch context only;
    // immutable physical limits were admitted explicitly before graph recording.
    // Use the same hardware binding as planning, including the guarded direct
    // leg's own schedule, rather than silently assuming an MI50 LDS capacity.
    const auto &hardware = llaminar2::requireROCmCurrentHardware(
        [](int *ordinal) { return hipGetDevice(ordinal); },
        [](int ordinal) -> const llaminar2::ROCmDeviceHardware & {
            return llaminar2::rocmHardwareMetadata().at(ordinal);
        });
    const auto tile_plan = policy::selectROCmFA2TileForHardware(
        hardware, head_dim, 0, schedule, score_storage);
    if (!tile_plan.valid)
    {
        printf("[launch_device_resident_prefill] No LDS tile fits head_dim=%d\n", head_dim);
        return -1;
    }
    const int tile_q = tile_plan.query_rows;
    const int tile_kv = tile_plan.kv_rows;
    const int threads_per_row = tile_plan.threads_per_row;
    // Capture binds this deterministic selection to the native function pointer.
    // Only the retained adaptive body observes live work; no host prefix readback
    // or topology change occurs as the context grows or resets.
    const llaminar2::attention::AttentionPrefillCaptureGeometry qk_geometry{
        .batch_size = batch_size, .query_rows = seq_len, .local_query_heads = n_heads,
        .head_dim = head_dim, .kv_capacity = kv_len,
        .native_kv_format = KV_TYPE == KVTypeTag::FP16 ? llaminar2::TensorType::FP16 :
            KV_TYPE == KVTypeTag::BF16 ? llaminar2::TensorType::BF16 :
            KV_TYPE == KVTypeTag::Q8_1 ? llaminar2::TensorType::Q8_1 : llaminar2::TensorType::FP32,
        .visibility = causal && window_size <= 0 && !mask
            ? llaminar2::attention::AttentionVisibilityPolicy::CausalFullContext
            : llaminar2::attention::AttentionVisibilityPolicy::General,
        .visible_kv_heads = n_kv_heads, .head_start = head_start, .replicated_gqa_n_rep = gqa_n_rep};
    const auto qk_selection = llaminar2::rocm::resolveFlashAttentionQKEngine(
        llaminar2::rocm::recording_qk_engine, hardware.isa_target, qk_geometry, tile_plan,
        device_params ? llaminar2::rocm::FlashAttentionQKParameterSource::DevicePublication
                      : llaminar2::rocm::FlashAttentionQKParameterSource::StaticArguments,
        device_direct_partition_limit);
    if (!qk_selection)
    {
        printf("[launch_device_resident_prefill] Requested Q/K engine %s is unsupported for the admitted native geometry\n",
            llaminar2::rocm::flashAttentionQKEngineName(llaminar2::rocm::recording_qk_engine));
        return -1;
    }
    const bool adaptive_qk = *qk_selection == llaminar2::rocm::FlashAttentionQKEngine::ContextAdaptive;
    const bool use_wmma = adaptive_qk || *qk_selection == llaminar2::rocm::FlashAttentionQKEngine::WmmaFourPlane;
    if constexpr (KV_TYPE == KVTypeTag::FP16)
    {
        if (head_dim == 256 && tile_q == 16 && tile_kv == 16 &&
            ((reinterpret_cast<std::uintptr_t>(K) |
              reinterpret_cast<std::uintptr_t>(V)) & 15U) != 0)
        {
            printf("[launch_device_resident_prefill] FP16 wide copies require 16-byte-aligned native K/V allocations\n");
            return -1;
        }
    }
    FA2LDSLayout lds_layout{};
    if (tile_plan.score_storage == policy::ROCmFA2ScoreStorage::RegisterOwnedXorTile)
        lds_layout.computeRegisterScores();
    else
        lds_layout.compute(head_dim, tile_q, tile_kv, schedule);
    if (static_cast<size_t>(lds_layout.total_size) != tile_plan.lds_bytes)
    {
        printf("[launch_device_resident_prefill] Policy/kernel LDS layout mismatch\n");
        return -1;
    }

    const float softmax_scale = 1.0f / sqrtf(static_cast<float>(head_dim));
    const int num_q_tiles = (seq_len + tile_q - 1) / tile_q;
    if constexpr (WRITE_CONTEXT_PARTIAL)
    {
        /*
         * Capture the exact direct schedule before the partition transaction.
         * Its kernel reads the same device-owned live length and returns before
         * touching output when that length exceeds the immutable direct span.
         * The following phase and reducer apply the opposite predicate. This
         * three-node transaction gives HIP conditional execution without host
         * dispatch, graph recapture, atomics, or a merged high-register kernel.
         */
        const int direct_status =
            launch_device_resident_prefill<KV_TYPE, false>(
                Q, K, V, O,
                batch_size, seq_len, kv_len,
                n_heads, n_kv_heads, head_dim,
                causal, window_size, position_offset,
                device_params, mask,
                hip_stream,
                head_start, gqa_n_rep,
                nullptr, nullptr, nullptr,
                0,
                max_context_partitions,
                0,
                0,
                device_direct_partition_limit,
                0,
                0,
                k_basis,
                llaminar2::kv_hadamard::KVHadamardBasis::None,
                rotary_dim);
        if (direct_status != 0)
        {
            printf("[launch_device_resident_prefill] Guarded direct launch failed\n");
            return -1;
        }

        const long long logical_phase_blocks =
            static_cast<long long>(batch_size) * n_heads * num_q_tiles *
            context_partition_slots;
        if (logical_phase_blocks <= 0 ||
            logical_phase_blocks > std::numeric_limits<int>::max() ||
            context_phase_block_slots > logical_phase_blocks)
        {
            printf("[launch_device_resident_prefill] Invalid persistent context phase grid\n");
            return -1;
        }
    }
    const dim3 grid(
        WRITE_CONTEXT_PARTIAL
            ? context_phase_block_slots
            : n_heads,
        WRITE_CONTEXT_PARTIAL ? 1 : num_q_tiles,
        WRITE_CONTEXT_PARTIAL ? 1 : batch_size);
    const dim3 block(
        llaminar2::rocm::fa2_policy::kROCmFA2ThreadsPerBlock);

    // Discard an error left by an earlier asynchronous operation before the
    // launch, then report only the status produced by this kernel.
    (void)hipGetLastError();

    if constexpr (KV_TYPE == KVTypeTag::FP16 && !WRITE_CONTEXT_PARTIAL)
    {
        if (tile_plan.score_storage == policy::ROCmFA2ScoreStorage::RegisterOwnedXorTile)
        {
            if (adaptive_qk)
            {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1100__)
                hipLaunchKernelGGL(
                    (flash_attention_2_mi50_kernel<KVTypeTag::FP16,16,256,16,16,false,true,
                        llaminar2::rocm::FlashAttentionQKBranchPolicy::ContextAdaptive,true>),
                    grid,block,lds_layout.total_size,hip_stream,
                    Q,K,V,O,batch_size,seq_len,kv_len,n_heads,n_kv_heads,head_dim,softmax_scale,
                    causal,window_size,position_offset,device_params,mask,tile_q,tile_kv,head_start,gqa_n_rep,
                    O_partial,m_partial,l_partial,max_context_partitions,context_partition_slots,device_direct_partition_limit);
#endif
            }
            else if (use_wmma)
            {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1100__)
                hipLaunchKernelGGL(
                    (flash_attention_2_mi50_kernel<KVTypeTag::FP16,16,256,16,16,false,true,
                        llaminar2::rocm::FlashAttentionQKBranchPolicy::Unconditional,true>),
                    grid,block,lds_layout.total_size,hip_stream,
                    Q,K,V,O,batch_size,seq_len,kv_len,n_heads,n_kv_heads,head_dim,softmax_scale,
                    causal,window_size,position_offset,device_params,mask,tile_q,tile_kv,head_start,gqa_n_rep,
                    O_partial,m_partial,l_partial,max_context_partitions,context_partition_slots,device_direct_partition_limit);
#endif
            }
            else
            hipLaunchKernelGGL(
                (flash_attention_2_mi50_kernel<KVTypeTag::FP16,16,256,16,16,false,true>),
                grid,block,lds_layout.total_size,hip_stream,
                Q,K,V,O,batch_size,seq_len,kv_len,n_heads,n_kv_heads,head_dim,softmax_scale,
                causal,window_size,position_offset,device_params,mask,tile_q,tile_kv,head_start,gqa_n_rep,
                O_partial,m_partial,l_partial,max_context_partitions,context_partition_slots,device_direct_partition_limit);
            const hipError_t status=hipGetLastError();
            if (status!=hipSuccess)
            {
                printf("[register_score_prefill] Native launch failed: %s\n",hipGetErrorString(status));
                return -1;
            }
            llaminar2::rocm::recordFlashAttentionQKSubmission(*qk_selection,qk_geometry,tile_plan,
                hardware.isa_target,hardware.ordinal);
            return 0;
        }
    }
    if (use_wmma)
    {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1100__)
        hipLaunchKernelGGL(
            (flash_attention_2_mi50_kernel<KV_TYPE,16,256,16,16,WRITE_CONTEXT_PARTIAL,false,
                llaminar2::rocm::FlashAttentionQKBranchPolicy::Unconditional,true>),
            grid,block,lds_layout.total_size,hip_stream,
            Q,K,V,O,batch_size,seq_len,kv_len,n_heads,n_kv_heads,head_dim,softmax_scale,
            causal,window_size,position_offset,device_params,mask,tile_q,tile_kv,head_start,gqa_n_rep,
            O_partial,m_partial,l_partial,max_context_partitions,context_partition_slots,device_direct_partition_limit,
            k_basis,rotary_dim);
#endif
    }
    else if (head_dim == 64 && tile_q == 64 && tile_kv == 64)
    {
        hipLaunchKernelGGL(
            (flash_attention_2_mi50_kernel<
                KV_TYPE, 4, 64, 64, 64, WRITE_CONTEXT_PARTIAL>),
            grid, block, lds_layout.total_size, hip_stream,
            Q, K, V, O,
            batch_size, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            softmax_scale, causal, window_size, position_offset,
            device_params, mask,
            tile_q, tile_kv,
            head_start, gqa_n_rep,
            O_partial, m_partial, l_partial,
            max_context_partitions,
            context_partition_slots,
            device_direct_partition_limit,
            k_basis, rotary_dim);
    }
    else if (head_dim == 128 && tile_q == 64 && tile_kv == 32)
    {
        hipLaunchKernelGGL(
            (flash_attention_2_mi50_kernel<
                KV_TYPE, 4, 128, 64, 32, WRITE_CONTEXT_PARTIAL>),
            grid, block, lds_layout.total_size, hip_stream,
            Q, K, V, O,
            batch_size, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            softmax_scale, causal, window_size, position_offset,
            device_params, mask,
            tile_q, tile_kv,
            head_start, gqa_n_rep,
            O_partial, m_partial, l_partial,
            max_context_partitions,
            context_partition_slots,
            device_direct_partition_limit,
            k_basis, rotary_dim);
    }
    else if (threads_per_row == 4)
    {
        hipLaunchKernelGGL(
            (flash_attention_2_mi50_kernel<
                KV_TYPE, 4, 0, 0, 0, WRITE_CONTEXT_PARTIAL>),
            grid, block, lds_layout.total_size, hip_stream,
            Q, K, V, O,
            batch_size, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            softmax_scale, causal, window_size, position_offset,
            device_params, mask,
            tile_q, tile_kv,
            head_start, gqa_n_rep,
            O_partial, m_partial, l_partial,
            max_context_partitions,
            context_partition_slots,
            device_direct_partition_limit,
            k_basis, rotary_dim);
    }
    else if (head_dim == 256 && tile_q == 16 && tile_kv == 16)
    {
        hipLaunchKernelGGL(
            (flash_attention_2_mi50_kernel<
                KV_TYPE, 16, 256, 16, 16, WRITE_CONTEXT_PARTIAL>),
            grid, block, lds_layout.total_size, hip_stream,
            Q, K, V, O,
            batch_size, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            softmax_scale, causal, window_size, position_offset,
            device_params, mask,
            tile_q, tile_kv,
            head_start, gqa_n_rep,
            O_partial, m_partial, l_partial,
            max_context_partitions,
            context_partition_slots,
            device_direct_partition_limit,
            k_basis, rotary_dim);
    }
    else
    {
        hipLaunchKernelGGL(
            (flash_attention_2_mi50_kernel<
                KV_TYPE, 16, 0, 0, 0, WRITE_CONTEXT_PARTIAL>),
            grid, block, lds_layout.total_size, hip_stream,
            Q, K, V, O,
            batch_size, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            softmax_scale, causal, window_size, position_offset,
            device_params, mask,
            tile_q, tile_kv,
            head_start, gqa_n_rep,
            O_partial, m_partial, l_partial,
            max_context_partitions,
            context_partition_slots,
            device_direct_partition_limit,
            k_basis, rotary_dim);
    }

    hipError_t error = hipGetLastError();
    if (error != hipSuccess)
    {
        printf("[launch_device_resident_prefill] Kernel launch failed: %s\n",
               hipGetErrorString(error));
        return -1;
    }

    llaminar2::rocm::recordFlashAttentionQKSubmission(*qk_selection,qk_geometry,tile_plan,
        hardware.isa_target,hardware.ordinal);

    if constexpr (WRITE_CONTEXT_PARTIAL)
    {
        const dim3 reducer_grid(reducer_block_slots);
        if (reducer_dimension_wavefronts == 1)
        {
            hipLaunchKernelGGL(
                (flash_attention_2_context_reduce_mi50_kernel<1>),
                reducer_grid, block, 0, hip_stream,
                O_partial, m_partial, l_partial, O,
                batch_size, seq_len, n_heads, head_dim,
                max_context_partitions,
                device_direct_partition_limit,
                device_params);
        }
        else if (reducer_dimension_wavefronts == 2)
        {
            hipLaunchKernelGGL(
                (flash_attention_2_context_reduce_mi50_kernel<2>),
                reducer_grid, block, 0, hip_stream,
                O_partial, m_partial, l_partial, O,
                batch_size, seq_len, n_heads, head_dim,
                max_context_partitions,
                device_direct_partition_limit,
                device_params);
        }
        else
        {
            hipLaunchKernelGGL(
                (flash_attention_2_context_reduce_mi50_kernel<4>),
                reducer_grid, block, 0, hip_stream,
                O_partial, m_partial, l_partial, O,
                batch_size, seq_len, n_heads, head_dim,
                max_context_partitions,
                device_direct_partition_limit,
                device_params);
        }
        error = hipGetLastError();
        if (error != hipSuccess)
        {
            printf("[launch_device_resident_prefill] Context reducer launch failed: %s\n",
                   hipGetErrorString(error));
            return -1;
        }
    }
    if constexpr (KV_TYPE == KVTypeTag::Q8_1)
    {
        if (v_basis != llaminar2::kv_hadamard::KVHadamardBasis::None)
        {
            const long long total_heads_ll =
                static_cast<long long>(batch_size) * static_cast<long long>(seq_len) * static_cast<long long>(n_heads);
            if (total_heads_ll <= 0 || total_heads_ll > std::numeric_limits<int>::max())
            {
                printf("[launch_device_resident_prefill] Invalid Hadamard output head count\n");
                return -1;
            }
            const int total_heads = static_cast<int>(total_heads_ll);
            const int grid_x = std::min(total_heads, 65535);
            const int block_x = head_dim <= 64 ? 64 : (head_dim <= 128 ? 128 : 256);
            hipLaunchKernelGGL(
                rocm_fa_apply_hadamard_heads_fp32_kernel,
                dim3(grid_x), dim3(block_x), 0, hip_stream,
                O, total_heads, head_dim, v_basis);
            error = hipGetLastError();
            if (error != hipSuccess)
            {
                printf("[launch_device_resident_prefill] Hadamard output inverse launch failed: %s\n",
                       hipGetErrorString(error));
                return -1;
            }
        }
    }
    return 0;
}

// =============================================================================
// Flash Decoding launch template (outside extern "C" — templates need C++ linkage)
// KV_TYPE selects native K/V format:
//   FP16: half bandwidth, fdot2 dot product on gfx906
//   Q8_1: inline dequant, ~3.5× BW savings
//   FP32: original path (backward-compatible)
// =============================================================================
template <KVTypeTag KV_TYPE>
static int launch_decode(
    const float *Q, const void *K_cache, const void *V_cache, float *O,
    float *O_partial, float *m_partial, float *l_partial,
    int batch_size, int kv_len,
    int n_heads, int n_kv_heads, int head_dim,
    int num_splits,
    const llaminar2::attention::AttentionDeviceParams *device_params,
    hipStream_t hip_stream,
    int head_start = 0, int gqa_n_rep = 0,
    const int *direct_post_append_cached_tokens = nullptr,
    const int *direct_ring_head = nullptr,
    int direct_ring_capacity = 0,
    int direct_kv_stride = 0,
    unsigned *fused_split_done_counters = nullptr,
    llaminar2::kv_hadamard::KVHadamardBasis k_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
    llaminar2::kv_hadamard::KVHadamardBasis v_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
    int rotary_dim = 0)
{
    if (!Q || !K_cache || !V_cache || !O || !O_partial || !m_partial ||
        !l_partial || !hip_stream || batch_size <= 0 || kv_len <= 0 ||
        n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 ||
        head_dim > 256 || num_splits <= 0 ||
        num_splits > FD_MAX_SPLITS_SUPPORTED)
    {
        printf("[launch_decode] Invalid stable decode geometry: "
               "batch=%d kv_len=%d heads=%d kv_heads=%d head_dim=%d "
               "split_envelope=%d stream=%p\n",
               batch_size,
               kv_len,
               n_heads,
               n_kv_heads,
               head_dim,
               num_splits,
               static_cast<void *>(hip_stream));
        return -1;
    }

    const float softmax_scale =
        1.0f / sqrtf(static_cast<float>(head_dim));

    // Host launch bridges run while recording/setup, never during native graph
    // replay. Preserve the explicit current-device boundary; metadata lookup
    // itself performs no runtime query or kernel-resource cache refresh.
    const auto &hardware = llaminar2::requireROCmCurrentHardware(
        [](int *ordinal) { return hipGetDevice(ordinal); },
        [](int ordinal) -> const llaminar2::ROCmDeviceHardware & {
            return llaminar2::rocmHardwareMetadata().at(ordinal);
        });
    const int num_cus = hardware.compute_units;
    const auto &rocm_env = llaminar2::debugEnv().rocm;
    const bool forced_splits_present =
        rocm_env.fa_decode_num_splits_present &&
        rocm_env.fa_decode_num_splits.has_value();
    const int forced_splits =
        forced_splits_present ? *rocm_env.fa_decode_num_splits : 0;
    // The wave-count override is independent of split-count presence. Both
    // scalar and grouped recording must embed the same requested arithmetic.
    const bool forced_tpb_present = rocm_env.fa_decode_tpb.has_value();
    const int forced_tpb =
        forced_tpb_present ? *rocm_env.fa_decode_tpb : 0;

    // Split-K kernel (type-dispatched via template)
    // FP16 + HD256 loads Q directly into lane registers (0 B dynamic LDS);
    // other FP16 shapes store Q as half in LDS.
    size_t smem_size;
    if constexpr (KV_TYPE == KVTypeTag::FP16) {
        smem_size = (head_dim == 256) ? 0u : static_cast<size_t>(head_dim) * sizeof(__half);
    } else {
        smem_size = static_cast<size_t>(head_dim) * sizeof(float);
    }
    const dim3 grid_split(n_heads, num_splits, batch_size);
    constexpr int physical_threads = 256;
    const bool allow_gqa_decode =
        llaminar2::rocm::recording_verifier_engine ==
        llaminar2::rocm::VerifierAttentionEngine::Automatic;
    const bool launched_gqa = allow_gqa_decode && rocm_gqa_decode_detail::tryLaunchROCmGQADecode<KV_TYPE>(
        Q, K_cache, V_cache,
        O_partial, m_partial, l_partial,
        batch_size, kv_len,
        n_heads, n_kv_heads, head_dim, num_splits,
        softmax_scale, device_params,
        FlashDecodeRowMode::OrdinaryBatch,
        /*query_rows_per_request=*/1,
        num_cus,
        forced_splits_present, forced_splits,
        forced_tpb_present, forced_tpb,
        head_start, gqa_n_rep,
        direct_post_append_cached_tokens,
        direct_ring_head,
        direct_ring_capacity,
        direct_kv_stride,
        hip_stream,
        k_basis,
        rotary_dim);

    // Parallel multi-CU reduction beats serial single-CU Fused LBR at >32 splits.
    const bool use_fused_lbr =
        (!launched_gqa && fused_split_done_counters != nullptr && num_splits <= FD_MAX_SPLITS_SUPPORTED);

    if (!launched_gqa)
    {
        hipLaunchKernelGGL(
            (head_dim == 256
                 ? flash_decoding_mi50_kernel<KV_TYPE, 256>
                 : flash_decoding_mi50_kernel<KV_TYPE, 0>),
            grid_split, dim3(physical_threads), smem_size, hip_stream,
            Q, K_cache, V_cache,
            O_partial, m_partial, l_partial,
            kv_len, n_heads, n_kv_heads, head_dim,
            num_splits, softmax_scale, device_params,
            FlashDecodeRowMode::OrdinaryBatch,
            /*query_rows_per_request=*/1,
            num_cus,
            forced_splits_present,
            forced_splits,
            forced_tpb_present,
            forced_tpb,
            head_start, gqa_n_rep,
            direct_post_append_cached_tokens,
            direct_ring_head,
            direct_ring_capacity,
            direct_kv_stride,
            use_fused_lbr ? O : nullptr,
            fused_split_done_counters,
            k_basis, v_basis, rotary_dim);
    }

    if (!use_fused_lbr)
    {
        if (launched_gqa)
        {
            rocm_gqa_decode_detail::launchROCmGQADecodeReduce(
                O_partial, m_partial, l_partial, O,
                batch_size, n_heads, head_dim, num_splits, kv_len,
                device_params, FlashDecodeRowMode::OrdinaryBatch, num_cus,
                forced_splits_present, forced_splits,
                forced_tpb_present, forced_tpb,
                direct_post_append_cached_tokens,
                hip_stream,
                v_basis);
        }
        else
        {
            // Reduction kernel (coalesced Split-Major O_partial layout)
            const bool need_hadamard_v = (v_basis != llaminar2::kv_hadamard::KVHadamardBasis::None);
            const int output_tiles = need_hadamard_v ? 1 : (head_dim >= 256 ? 2 : 1);
            dim3 grid_reduce(n_heads, batch_size, output_tiles);
            dim3 block_reduce(need_hadamard_v
                                  ? (head_dim <= 64 ? 64 : (head_dim <= 128 ? 128 : 256))
                                  : (head_dim == 256 ? 128 : 64));
            const size_t reduce_smem = need_hadamard_v ? static_cast<size_t>(head_dim) * sizeof(float) : 0u;

            hipLaunchKernelGGL(
                flash_decoding_reduce_mi50_kernel<true>,
                grid_reduce, block_reduce, reduce_smem, hip_stream,
                O_partial, m_partial, l_partial, O,
                n_heads, head_dim, num_splits,
                kv_len,
                device_params,
                FlashDecodeRowMode::OrdinaryBatch,
                num_cus,
                forced_splits_present,
                forced_splits,
                forced_tpb_present,
                forced_tpb,
                direct_post_append_cached_tokens,
                v_basis);
        }
    }

    (void)hipGetLastError();  // Clear stale errors
    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        printf("[launch_decode] Kernel launch failed: %s\n", hipGetErrorString(err));
        return -1;
    }

    return 0;
}

/**
 * @brief Launch one economical decode phase and reduction for grouped rows.
 *
 * Unlike an ordinary batch, grouped verifier rows may share one K/V bank and
 * grouped request rows may map several query rows to each independent bank.
 * Device-resident metadata supplies every row's logical KV length.  The phase
 * grid uses the longest row's split cap and a 256-thread physical block, while
 * the kernel activates only the split and wavefront prefix selected by the
 * ordinary scalar ROCm policy for that row.  This preserves byte identity
 * without host count reads or one launch pair per row.
 *
 * Explicit fixed split/TPB overrides remain available for offline profiling.
 * Production never rotates candidates online; the device-owned row policy is
 * deterministic for a given geometry and live KV length.
 */
template <KVTypeTag KV_TYPE, FlashDecodeRowMode ROW_MODE>
static int launch_grouped_decode(
    const float *Q,
    const void *K_cache,
    const void *V_cache,
    float *O,
    float *O_partial,
    float *m_partial,
    float *l_partial,
    int row_count,
    int query_rows_per_request,
    int max_kv_len,
    int n_heads,
    int n_kv_heads,
    int head_dim,
    int max_num_splits,
    const llaminar2::attention::AttentionDeviceParams *device_params,
    hipStream_t hip_stream,
    int head_start,
    int gqa_n_rep,
    llaminar2::kv_hadamard::KVHadamardBasis k_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
    llaminar2::kv_hadamard::KVHadamardBasis v_basis = llaminar2::kv_hadamard::KVHadamardBasis::None,
    int rotary_dim = 0)
{
    static_assert(
        ROW_MODE != FlashDecodeRowMode::OrdinaryBatch,
        "Grouped launcher requires a row-local cache ownership policy");

    if (!Q || !K_cache || !V_cache || !O || !O_partial || !m_partial ||
        !l_partial || !device_params || !hip_stream || hip_stream == hipStreamLegacy ||
        hip_stream == hipStreamPerThread || row_count < 2 ||
        row_count >
            llaminar2::attention::kMaxGroupedVerifierAttentionRows ||
        query_rows_per_request <= 0 || max_kv_len <= 0 ||
        n_heads <= 0 || n_kv_heads <= 0 || head_dim <= 0 || head_dim > 256 ||
        max_num_splits <= 0 || max_num_splits > FD_MAX_SPLITS_SUPPORTED)
    {
        printf("[launch_grouped_decode] Invalid grouped decode contract: "
               "rows=%d query_rows=%d max_kv_len=%d heads=%d kv_heads=%d "
               "head_dim=%d max_splits=%d stream=%p\n",
               row_count,
               query_rows_per_request,
               max_kv_len,
               n_heads,
               n_kv_heads,
               head_dim,
               max_num_splits,
               static_cast<void *>(hip_stream));
        return -1;
    }

    const auto &rocm_env = llaminar2::debugEnv().rocm;
    const bool forced_splits_present =
        rocm_env.fa_decode_num_splits_present &&
        rocm_env.fa_decode_num_splits.has_value();
    const int forced_splits =
        forced_splits_present ? *rocm_env.fa_decode_num_splits : 0;
    // The wave-count override is independent of split-count presence. Both
    // scalar and grouped recording must embed the same requested arithmetic.
    const bool forced_tpb_present = rocm_env.fa_decode_tpb.has_value();
    const int forced_tpb =
        forced_tpb_present ? *rocm_env.fa_decode_tpb : 0;

    // Host launch bridges run while recording/setup, never during native graph
    // replay. Preserve the explicit current-device boundary; metadata lookup
    // itself performs no runtime query or kernel-resource cache refresh.
    const auto &hardware = llaminar2::requireROCmCurrentHardware(
        [](int *ordinal) { return hipGetDevice(ordinal); },
        [](int ordinal) -> const llaminar2::ROCmDeviceHardware & {
            return llaminar2::rocmHardwareMetadata().at(ordinal);
        });
    int stream_device = -1;
    if (hipStreamGetDevice(hip_stream, &stream_device) != hipSuccess || stream_device != hardware.ordinal)
    {
        printf("[launch_grouped_decode] Explicit stream must belong to the admitted current device\n");
        return -1;
    }
    const bool valid_head_mapping = gqa_n_rep > 0
        ? head_start >= 0 && static_cast<long long>(head_start) + n_heads <= static_cast<long long>(n_kv_heads) * gqa_n_rep
        : n_heads % n_kv_heads == 0;
    if (!valid_head_mapping)
    {
        printf("[launch_grouped_decode] Invalid local or replicated GQA ownership\n");
        return -1;
    }
    using VerifierEngine = llaminar2::rocm::VerifierAttentionEngine;
    const auto requested_engine = llaminar2::rocm::recording_verifier_engine;
    const bool native_verifier = requested_engine == VerifierEngine::WmmaLaneExact;
    if (native_verifier)
    {
        const bool valid_native = KV_TYPE == KVTypeTag::FP16 && ROW_MODE == FlashDecodeRowMode::SharedKVVerifier &&
            head_dim == 256 && (hardware.isa_target == "gfx1100" || hardware.isa_target.starts_with("gfx1100:")) &&
            hardware.maximum_threads_per_block >= 1024 &&
            hardware.lds_per_block >= sizeof(verifier_attention_wmma_detail::Storage) &&
            (!forced_tpb_present || (forced_tpb >= 64 && forced_tpb <= 256 && forced_tpb % 64 == 0));
        if (!valid_native)
        {
            printf("[launch_grouped_decode] Lane-exact WMMA requires gfx1100 shared-KV FP16 HD256, 1024-thread/LDS resources and whole original waves\n");
            return -1;
        }
    }
    const int num_cus = hardware.compute_units;
    const float softmax_scale =
        1.0f / sqrtf(static_cast<float>(head_dim));
    const size_t smem_size =
        KV_TYPE == KVTypeTag::FP16
            ? ((head_dim == 256) ? 0u : static_cast<size_t>(head_dim) * sizeof(__half))
            : static_cast<size_t>(head_dim) * sizeof(float);

    /* Clear a pre-existing asynchronous launch error before attributing one. */
    (void)hipGetLastError();

    bool launched_gqa = false;
    if (native_verifier)
    {
        const int native_ratio = gqa_n_rep > 0 ? gqa_n_rep : n_heads / n_kv_heads;
        const dim3 native_grid(n_kv_heads * ((native_ratio - 1) / 4 + 1),
            max_num_splits, row_count);
        hipLaunchKernelGGL(verifier_attention_wmma_detail::flash_decode_verifier_wmma_fp16_hd256_kernel,
            native_grid, dim3(1024), 0, hip_stream, Q,
            static_cast<const __half *>(K_cache), static_cast<const __half *>(V_cache),
            O_partial, m_partial, l_partial, device_params, row_count, n_heads, n_kv_heads,
            max_num_splits, num_cus, softmax_scale, forced_splits_present, forced_splits,
            forced_tpb_present, forced_tpb, head_start, gqa_n_rep);
    }
    else
    {
        const bool allow_gqa_decode = (requested_engine == VerifierEngine::Automatic);
        launched_gqa = allow_gqa_decode && rocm_gqa_decode_detail::tryLaunchROCmGQADecode<KV_TYPE>(
            Q, K_cache, V_cache,
            O_partial, m_partial, l_partial,
            row_count, max_kv_len,
            n_heads, n_kv_heads, head_dim, max_num_splits,
            softmax_scale, device_params,
            ROW_MODE, query_rows_per_request, num_cus,
            forced_splits_present, forced_splits,
            forced_tpb_present, forced_tpb,
            head_start, gqa_n_rep,
            static_cast<const int *>(nullptr),
            static_cast<const int *>(nullptr),
            0, 0,
            hip_stream,
            k_basis,
            rotary_dim);
        if (!launched_gqa)
        {
            const dim3 split_grid(n_heads, max_num_splits, row_count);
            constexpr int physical_threads = 256;
            hipLaunchKernelGGL(
                (head_dim == 256
                     ? flash_decoding_mi50_kernel<KV_TYPE, 256>
                     : flash_decoding_mi50_kernel<KV_TYPE, 0>),
                split_grid,
                dim3(physical_threads),
                smem_size,
                hip_stream,
                Q,
                K_cache,
                V_cache,
                O_partial,
                m_partial,
                l_partial,
                max_kv_len,
                n_heads,
                n_kv_heads,
                head_dim,
                max_num_splits,
                softmax_scale,
                device_params,
                ROW_MODE,
                query_rows_per_request,
                num_cus,
                forced_splits_present,
                forced_splits,
                forced_tpb_present,
                forced_tpb,
                head_start,
                gqa_n_rep,
                static_cast<const int *>(nullptr),
                static_cast<const int *>(nullptr),
                0,
                0,
                static_cast<float *>(nullptr),
                static_cast<unsigned *>(nullptr),
                k_basis,
                llaminar2::kv_hadamard::KVHadamardBasis::None,
                rotary_dim);
        }
    }
    hipError_t error = hipGetLastError();
    if (error != hipSuccess)
    {
        printf("[launch_grouped_decode] Decode phase launch failed: %s\n",
               hipGetErrorString(error));
        return -1;
    }

    if (launched_gqa)
    {
        rocm_gqa_decode_detail::launchROCmGQADecodeReduce(
            O_partial, m_partial, l_partial, O,
            row_count, n_heads, head_dim, max_num_splits, max_kv_len,
            device_params, ROW_MODE, num_cus,
            forced_splits_present, forced_splits,
            forced_tpb_present, forced_tpb,
            static_cast<const int *>(nullptr),
            hip_stream,
            v_basis);
    }
    else
    {
        const bool need_hadamard_v = (v_basis != llaminar2::kv_hadamard::KVHadamardBasis::None);
        const int output_tiles = need_hadamard_v ? 1 : (head_dim >= 256 ? 2 : 1);
        const dim3 reduce_grid(n_heads, row_count, output_tiles);
        const dim3 reduce_block(need_hadamard_v
                                    ? (head_dim <= 64 ? 64 : (head_dim <= 128 ? 128 : 256))
                                    : ((!native_verifier && head_dim == 256) ? 128 : 64));
        const size_t reduce_smem = need_hadamard_v ? static_cast<size_t>(head_dim) * sizeof(float) : 0u;
        hipLaunchKernelGGL(
            (native_verifier
                 ? flash_decoding_reduce_mi50_kernel<false>
                 : flash_decoding_reduce_mi50_kernel<true>),
            reduce_grid,
            reduce_block,
            reduce_smem,
            hip_stream,
            O_partial,
            m_partial,
            l_partial,
            O,
            n_heads,
            head_dim,
            max_num_splits,
            max_kv_len,
            device_params,
            ROW_MODE,
            num_cus,
            forced_splits_present,
            forced_splits,
            forced_tpb_present,
            forced_tpb,
            static_cast<const int *>(nullptr),
            v_basis);
    }
    error = hipGetLastError();
    if (error != hipSuccess)
    {
        printf("[launch_grouped_decode] Reduction launch failed: %s\n",
               hipGetErrorString(error));
        return -1;
    }

    if constexpr (KV_TYPE == KVTypeTag::FP16 && ROW_MODE == FlashDecodeRowMode::SharedKVVerifier)
        llaminar2::rocm::recordVerifierAttentionSubmission(native_verifier ? VerifierEngine::WmmaLaneExact : VerifierEngine::OrderedDot2,
            {row_count,max_kv_len,n_heads,n_kv_heads,head_dim,max_num_splits,head_start,gqa_n_rep},
            hardware.isa_target,hardware.ordinal);
    return 0;
}

// =============================================================================
// Extern "C" Wrapper Functions
// =============================================================================

extern "C"
{
    /**
     * @brief Launch Flash Attention 2 prefill kernel for MI50 (FP32 KV)
     *
     * @return 0 on success, -1 on invalid input, -2 on unsupported arch
     */
    int hipFlashAttn_prefill_fa2(
        const float *Q, const float *K, const float *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_device_resident_prefill<KVTypeTag::FP32>(
            Q, K, V, O,
            batch_size, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset,
            device_params, mask,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch Flash Attention 2 prefill kernel with FP16 KV cache
     *
     * Reads K/V directly as FP16 from device memory, eliminating the
     * FP32 conversion kernel. For head_dim >= 64 (DIMS_PER_LANE=2), uses
     * v_dot2_f32_f16 for 2× ALU throughput on the Q@K^T dot product.
     * Halves HBM bandwidth for K/V reads vs FP32.
     *
     * @return 0 on success, -1 on error
     */
    int hipFlashAttn_prefill_fa2_fp16(
        const float *Q, const void *K, const void *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_device_resident_prefill<KVTypeTag::FP16>(
            Q, K, V, O,
            batch_size, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset,
            device_params, mask,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch device-resident prefill over a native BF16 KV cache.
     *
     * BF16 values remain two-byte resident data through HBM and are converted
     * only while the current tile enters LDS.  This avoids the packed FP32
     * shadow whose request stride could not follow a growing captured cache.
     */
    int hipFlashAttn_prefill_fa2_bf16(
        const float *Q, const void *K, const void *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_device_resident_prefill<KVTypeTag::BF16>(
            Q, K, V, O,
            batch_size, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset,
            device_params, mask,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch Flash Attention 2 prefill kernel with Q8_1 KV cache
     *
     * Reads K/V directly as Q8_1Block from device memory, performing inline
     * dequantization (scale × int8 → float) per element. Eliminates the
     * FP32 conversion kernel and reduces HBM bandwidth ~3.5× vs FP32.
     *
     * @return 0 on success, -1 on error
     */
    int hipFlashAttn_prefill_fa2_q8_1(
        const float *Q, const void *K, const void *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_device_resident_prefill<KVTypeTag::Q8_1>(
            Q, K, V, O,
            batch_size, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset,
            device_params, mask,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    int hipFlashAttn_prefill_fa2_q8_1_hadamard(
        const float *Q, const void *K, const void *V, float *O,
        int batch_size, int seq_len, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        void *stream,
        int head_start, int gqa_n_rep,
        std::uint8_t k_basis_raw,
        std::uint8_t v_basis_raw,
        int rotary_dim)
    {
        return launch_device_resident_prefill<KVTypeTag::Q8_1>(
            Q, K, V, O,
            batch_size, seq_len, kv_len,
            n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset,
            device_params, mask,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            nullptr, nullptr, nullptr,
            0, 0, 0, 0, 0, 0, 0,
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(k_basis_raw),
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(v_basis_raw),
            rotary_dim);
    }

    /**
     * @brief Launch captured context-parallel FA2 over an FP32 K/V cache.
     *
     * The guarded direct kernel, guarded phase, and guarded reducer are
     * submitted to the same explicit stream and therefore captured as one
     * ordered, device-owned transaction.
     */
    int hipFlashAttn_prefill_fa2_context_parallel(
        const float *Q, const void *K, const void *V, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int seq_len, int kv_capacity,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int context_phase_block_slots,
        int device_direct_partition_limit,
        int reducer_dimension_wavefronts,
        int reducer_block_slots,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_device_resident_prefill<
            KVTypeTag::FP32,
            true>(
            Q, K, V, O,
            batch_size, seq_len, kv_capacity,
            n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset,
            device_params, mask,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            O_partial, m_partial, l_partial,
            context_partition_size,
            max_context_partitions,
            context_partition_slots,
            context_phase_block_slots,
            device_direct_partition_limit,
            reducer_dimension_wavefronts,
            reducer_block_slots);
    }

    /** @brief Launch captured context-parallel FA2 over native FP16 K/V. */
    int hipFlashAttn_prefill_fa2_fp16_context_parallel(
        const float *Q, const void *K, const void *V, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int seq_len, int kv_capacity,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int context_phase_block_slots,
        int device_direct_partition_limit,
        int reducer_dimension_wavefronts,
        int reducer_block_slots,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_device_resident_prefill<
            KVTypeTag::FP16,
            true>(
            Q, K, V, O,
            batch_size, seq_len, kv_capacity,
            n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset,
            device_params, mask,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            O_partial, m_partial, l_partial,
            context_partition_size,
            max_context_partitions,
            context_partition_slots,
            context_phase_block_slots,
            device_direct_partition_limit,
            reducer_dimension_wavefronts,
            reducer_block_slots);
    }

    /** @brief Launch captured context-parallel FA2 over native BF16 K/V. */
    int hipFlashAttn_prefill_fa2_bf16_context_parallel(
        const float *Q, const void *K, const void *V, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int seq_len, int kv_capacity,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int context_phase_block_slots,
        int device_direct_partition_limit,
        int reducer_dimension_wavefronts,
        int reducer_block_slots,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_device_resident_prefill<
            KVTypeTag::BF16,
            true>(
            Q, K, V, O,
            batch_size, seq_len, kv_capacity,
            n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset,
            device_params, mask,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            O_partial, m_partial, l_partial,
            context_partition_size,
            max_context_partitions,
            context_partition_slots,
            context_phase_block_slots,
            device_direct_partition_limit,
            reducer_dimension_wavefronts,
            reducer_block_slots);
    }

    /** @brief Launch captured context-parallel FA2 over native Q8_1 K/V. */
    int hipFlashAttn_prefill_fa2_q8_1_context_parallel(
        const float *Q, const void *K, const void *V, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int seq_len, int kv_capacity,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int context_phase_block_slots,
        int device_direct_partition_limit,
        int reducer_dimension_wavefronts,
        int reducer_block_slots,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_device_resident_prefill<
            KVTypeTag::Q8_1,
            true>(
            Q, K, V, O,
            batch_size, seq_len, kv_capacity,
            n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset,
            device_params, mask,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            O_partial, m_partial, l_partial,
            context_partition_size,
            max_context_partitions,
            context_partition_slots,
            context_phase_block_slots,
            device_direct_partition_limit,
            reducer_dimension_wavefronts,
            reducer_block_slots);
    }

    int hipFlashAttn_prefill_fa2_q8_1_context_parallel_hadamard(
        const float *Q, const void *K, const void *V, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int seq_len, int kv_capacity,
        int n_heads, int n_kv_heads, int head_dim,
        bool causal, int window_size, int position_offset,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const float *mask,
        int context_partition_size,
        int max_context_partitions,
        int context_partition_slots,
        int context_phase_block_slots,
        int device_direct_partition_limit,
        int reducer_dimension_wavefronts,
        int reducer_block_slots,
        void *stream,
        int head_start, int gqa_n_rep,
        std::uint8_t k_basis_raw,
        std::uint8_t v_basis_raw,
        int rotary_dim)
    {
        return launch_device_resident_prefill<
            KVTypeTag::Q8_1,
            true>(
            Q, K, V, O,
            batch_size, seq_len, kv_capacity,
            n_heads, n_kv_heads, head_dim,
            causal, window_size, position_offset,
            device_params, mask,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            O_partial, m_partial, l_partial,
            context_partition_size,
            max_context_partitions,
            context_partition_slots,
            context_phase_block_slots,
            device_direct_partition_limit,
            reducer_dimension_wavefronts,
            reducer_block_slots,
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(k_basis_raw),
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(v_basis_raw),
            rotary_dim);
    }

    /**
     * @brief Launch Flash Decoding kernel for MI50 (FP32 KV cache)
     */
    int hipFlashAttn_decode_fp32(
        const float *Q, const float *K_cache, const float *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_decode<KVTypeTag::FP32>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            batch_size, kv_len, n_heads, n_kv_heads, head_dim,
            num_splits, device_params, static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch Flash Decoding kernel for MI50 (FP16 KV cache — native half reads)
     *
     * K_cache/V_cache point to __half data in the same logical layout as FP32.
     * Halves KV read bandwidth; uses fdot2 (v_dot2_f32_f16) for K·Q dot product.
     */
    int hipFlashAttn_decode_fp16(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_decode<KVTypeTag::FP16>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            batch_size, kv_len, n_heads, n_kv_heads, head_dim,
            num_splits, device_params, static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch ordinary split-K decode with native BF16 K/V reads.
     */
    int hipFlashAttn_decode_bf16(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_decode<KVTypeTag::BF16>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            batch_size, kv_len, n_heads, n_kv_heads, head_dim,
            num_splits, device_params, static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch Flash Decoding kernel for MI50 (Q8_1 KV cache — inline dequant)
     *
     * K_cache/V_cache point to Q8_1Block data. Each block covers 32 elements.
     * ~3.5× bandwidth savings vs FP32. head_dim must be multiple of 32.
     */
    int hipFlashAttn_decode_q8_1(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        if (head_dim % 32 != 0)
        {
            printf("[hipFlashAttn_decode_q8_1] Error: head_dim must be multiple of 32 for Q8_1 (got %d)\n", head_dim);
            return -1;
        }
        return launch_decode<KVTypeTag::Q8_1>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            batch_size, kv_len, n_heads, n_kv_heads, head_dim,
            num_splits, device_params, static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    int hipFlashAttn_decode_q8_1_hadamard(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep,
        std::uint8_t k_basis_raw,
        std::uint8_t v_basis_raw,
        int rotary_dim)
    {
        if (head_dim % 32 != 0)
        {
            printf("[hipFlashAttn_decode_q8_1_hadamard] Error: head_dim must be multiple of 32 for Q8_1 (got %d)\n", head_dim);
            return -1;
        }
        return launch_decode<KVTypeTag::Q8_1>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            batch_size, kv_len, n_heads, n_kv_heads, head_dim,
            num_splits, device_params, static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            nullptr, nullptr, 0, 0, nullptr,
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(k_basis_raw),
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(v_basis_raw),
            rotary_dim);
    }

    /**
     * @brief Single-launch FlashDecode + inline device-count derivation + fused last-block-reduce.
     */
    int hipFlashAttn_decode_fp32_fused(
        const float *Q, const float *K_cache, const float *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        unsigned *fused_split_done_counters,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_decode<KVTypeTag::FP32>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            batch_size, kv_len, n_heads, n_kv_heads, head_dim,
            num_splits, device_params, static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            direct_post_append_cached_tokens, direct_ring_head,
            direct_ring_capacity, direct_kv_stride,
            fused_split_done_counters);
    }

    int hipFlashAttn_decode_fp16_fused(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        unsigned *fused_split_done_counters,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_decode<KVTypeTag::FP16>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            batch_size, kv_len, n_heads, n_kv_heads, head_dim,
            num_splits, device_params, static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            direct_post_append_cached_tokens, direct_ring_head,
            direct_ring_capacity, direct_kv_stride,
            fused_split_done_counters);
    }

    int hipFlashAttn_decode_bf16_fused(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        unsigned *fused_split_done_counters,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_decode<KVTypeTag::BF16>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            batch_size, kv_len, n_heads, n_kv_heads, head_dim,
            num_splits, device_params, static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            direct_post_append_cached_tokens, direct_ring_head,
            direct_ring_capacity, direct_kv_stride,
            fused_split_done_counters);
    }

    int hipFlashAttn_decode_q8_1_fused(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        unsigned *fused_split_done_counters,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        if (head_dim % 32 != 0)
        {
            printf("[hipFlashAttn_decode_q8_1_fused] Error: head_dim must be multiple of 32 for Q8_1 (got %d)\n", head_dim);
            return -1;
        }
        return launch_decode<KVTypeTag::Q8_1>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            batch_size, kv_len, n_heads, n_kv_heads, head_dim,
            num_splits, device_params, static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            direct_post_append_cached_tokens, direct_ring_head,
            direct_ring_capacity, direct_kv_stride,
            fused_split_done_counters);
    }

    int hipFlashAttn_decode_q8_1_fused_hadamard(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int batch_size, int kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        const int *direct_post_append_cached_tokens,
        const int *direct_ring_head,
        int direct_ring_capacity,
        int direct_kv_stride,
        unsigned *fused_split_done_counters,
        void *stream,
        int head_start, int gqa_n_rep,
        std::uint8_t k_basis_raw,
        std::uint8_t v_basis_raw,
        int rotary_dim)
    {
        if (head_dim % 32 != 0)
        {
            printf("[hipFlashAttn_decode_q8_1_fused_hadamard] Error: head_dim must be multiple of 32 for Q8_1 (got %d)\n", head_dim);
            return -1;
        }
        return launch_decode<KVTypeTag::Q8_1>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            batch_size, kv_len, n_heads, n_kv_heads, head_dim,
            num_splits, device_params, static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            direct_post_append_cached_tokens, direct_ring_head,
            direct_ring_capacity, direct_kv_stride,
            fused_split_done_counters,
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(k_basis_raw),
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(v_basis_raw),
            rotary_dim);
    }

    /**
     * @brief Launch shared-cache verifier rows through one grouped FP32 decode.
     */
    int hipFlashAttn_decode_fp32_grouped_verifier_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int verifier_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_grouped_decode<
            KVTypeTag::FP32,
            FlashDecodeRowMode::SharedKVVerifier>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            verifier_rows,
            /*query_rows_per_request=*/1,
            max_kv_len,
            n_heads, n_kv_heads, head_dim,
            max_num_splits, device_params,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch shared-cache verifier rows through one grouped FP16 decode.
     */
    int hipFlashAttn_decode_fp16_grouped_verifier_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int verifier_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_grouped_decode<
            KVTypeTag::FP16,
            FlashDecodeRowMode::SharedKVVerifier>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            verifier_rows,
            /*query_rows_per_request=*/1,
            max_kv_len,
            n_heads, n_kv_heads, head_dim,
            max_num_splits, device_params,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch shared-cache verifier rows with native BF16 K/V reads.
     */
    int hipFlashAttn_decode_bf16_grouped_verifier_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int verifier_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_grouped_decode<
            KVTypeTag::BF16,
            FlashDecodeRowMode::SharedKVVerifier>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            verifier_rows,
            /*query_rows_per_request=*/1,
            max_kv_len,
            n_heads, n_kv_heads, head_dim,
            max_num_splits, device_params,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch shared-cache verifier rows through one grouped Q8_1 decode.
     */
    int hipFlashAttn_decode_q8_1_grouped_verifier_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int verifier_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        if (head_dim % 32 != 0)
            return -1;
        return launch_grouped_decode<
            KVTypeTag::Q8_1,
            FlashDecodeRowMode::SharedKVVerifier>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            verifier_rows,
            /*query_rows_per_request=*/1,
            max_kv_len,
            n_heads, n_kv_heads, head_dim,
            max_num_splits, device_params,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    int hipFlashAttn_decode_q8_1_grouped_verifier_rows_hadamard(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int verifier_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep,
        std::uint8_t k_basis_raw,
        std::uint8_t v_basis_raw,
        int rotary_dim)
    {
        if (head_dim % 32 != 0)
            return -1;
        return launch_grouped_decode<
            KVTypeTag::Q8_1,
            FlashDecodeRowMode::SharedKVVerifier>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            verifier_rows,
            /*query_rows_per_request=*/1,
            max_kv_len,
            n_heads, n_kv_heads, head_dim,
            max_num_splits, device_params,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(k_basis_raw),
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(v_basis_raw),
            rotary_dim);
    }

    /**
     * @brief Launch independent FP32 request banks through one grouped decode.
     */
    int hipFlashAttn_decode_fp32_grouped_request_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int request_count, int query_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_grouped_decode<
            KVTypeTag::FP32,
            FlashDecodeRowMode::IndependentRequest>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            request_count * query_rows,
            query_rows,
            max_kv_len,
            n_heads, n_kv_heads, head_dim,
            max_num_splits, device_params,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch independent FP16 request banks through one grouped decode.
     */
    int hipFlashAttn_decode_fp16_grouped_request_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int request_count, int query_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_grouped_decode<
            KVTypeTag::FP16,
            FlashDecodeRowMode::IndependentRequest>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            request_count * query_rows,
            query_rows,
            max_kv_len,
            n_heads, n_kv_heads, head_dim,
            max_num_splits, device_params,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch independent request banks with native BF16 K/V reads.
     */
    int hipFlashAttn_decode_bf16_grouped_request_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int request_count, int query_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        return launch_grouped_decode<
            KVTypeTag::BF16,
            FlashDecodeRowMode::IndependentRequest>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            request_count * query_rows,
            query_rows,
            max_kv_len,
            n_heads, n_kv_heads, head_dim,
            max_num_splits, device_params,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    /**
     * @brief Launch independent Q8_1 request banks through one grouped decode.
     */
    int hipFlashAttn_decode_q8_1_grouped_request_rows(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int request_count, int query_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep)
    {
        if (head_dim % 32 != 0)
            return -1;
        return launch_grouped_decode<
            KVTypeTag::Q8_1,
            FlashDecodeRowMode::IndependentRequest>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            request_count * query_rows,
            query_rows,
            max_kv_len,
            n_heads, n_kv_heads, head_dim,
            max_num_splits, device_params,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep);
    }

    int hipFlashAttn_decode_q8_1_grouped_request_rows_hadamard(
        const float *Q, const void *K_cache, const void *V_cache, float *O,
        float *O_partial, float *m_partial, float *l_partial,
        int request_count, int query_rows, int max_kv_len,
        int n_heads, int n_kv_heads, int head_dim,
        int max_num_splits,
        const llaminar2::attention::AttentionDeviceParams *device_params,
        void *stream,
        int head_start, int gqa_n_rep,
        std::uint8_t k_basis_raw,
        std::uint8_t v_basis_raw,
        int rotary_dim)
    {
        if (head_dim % 32 != 0)
            return -1;
        return launch_grouped_decode<
            KVTypeTag::Q8_1,
            FlashDecodeRowMode::IndependentRequest>(
            Q, K_cache, V_cache, O,
            O_partial, m_partial, l_partial,
            request_count * query_rows,
            query_rows,
            max_kv_len,
            n_heads, n_kv_heads, head_dim,
            max_num_splits, device_params,
            static_cast<hipStream_t>(stream),
            head_start, gqa_n_rep,
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(k_basis_raw),
            static_cast<llaminar2::kv_hadamard::KVHadamardBasis>(v_basis_raw),
            rotary_dim);
    }

    /**
     * @brief Derive AttentionDeviceParams from device-owned KV cache count.
     */
    int hipFlashAttn_prepare_device_params_from_count(
        void *device_params,
        const int *post_append_cached_tokens,
        int seq_len,
        int query_rows,
        int kv_stride,
        const int *active_query_rows_device,
        const int *ring_head_device,
        int ring_capacity,
        void *stream)
    {
        if (!device_params || !post_append_cached_tokens || seq_len <= 0 ||
            query_rows <= 0 || kv_stride <= 0 ||
            query_rows > MAX_DYNAMIC_ATTENTION_PARAM_ROWS || !stream ||
            ((ring_head_device == nullptr) != (ring_capacity == 0)) ||
            (ring_capacity > 0 && ring_capacity != kv_stride))
        {
            return -1;
        }

        hipLaunchKernelGGL(hip_derive_attention_params_from_cached_tokens_kernel,
                           dim3(1), dim3(query_rows), 0, static_cast<hipStream_t>(stream),
                           static_cast<llaminar2::attention::AttentionDeviceParams *>(device_params),
                           post_append_cached_tokens,
                           seq_len,
                           query_rows,
                           kv_stride,
                           active_query_rows_device,
                           ring_head_device,
                           ring_capacity);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess)
        {
            printf("[hipFlashAttn_prepare_device_params_from_count] Kernel launch failed: %s\n",
                   hipGetErrorString(err));
            return -1;
        }
        return 0;
    }

    /**
     * @brief Write explicit decode geometry to the device-owned param block.
     */
    int hipFlashAttn_prepare_device_params_from_geometry(
        void *device_params,
        int kv_len,
        int kv_stride,
        int position_offset,
        int query_rows,
        void *stream)
    {
        if (!device_params || kv_len <= 0 || kv_stride < kv_len ||
            position_offset < 0 ||
            query_rows <= 0 ||
            query_rows > MAX_DYNAMIC_ATTENTION_PARAM_ROWS || !stream)
        {
            return -1;
        }

        hipLaunchKernelGGL(
            hip_write_attention_params_from_geometry_kernel,
            dim3(1),
            dim3(query_rows),
            0,
            static_cast<hipStream_t>(stream),
            static_cast<llaminar2::attention::AttentionDeviceParams *>(device_params),
            kv_len,
            kv_stride,
            position_offset,
            query_rows);
        const hipError_t error = hipGetLastError();
        if (error != hipSuccess)
        {
            printf("[hipFlashAttn_prepare_device_params_from_geometry] "
                   "Kernel launch failed: %s\n",
                   hipGetErrorString(error));
            return -1;
        }
        return 0;
    }

    /**
     * @brief Derive grouped request-row params from contiguous device counts.
     */
    int hipFlashAttn_prepare_device_params_from_request_counts(
        void *device_params,
        const int *post_append_cached_tokens,
        int request_count,
        int query_rows,
        int kv_stride,
        void *stream)
    {
        const int total_rows = request_count * query_rows;
        if (!device_params || !post_append_cached_tokens || request_count < 2 ||
            query_rows <= 0 ||
            total_rows >
                llaminar2::attention::kMaxGroupedVerifierAttentionRows ||
            kv_stride <= 0 || !stream)
        {
            return -1;
        }

        hipLaunchKernelGGL(
            hip_derive_attention_params_from_request_counts_kernel,
            dim3(1),
            dim3(total_rows),
            0,
            static_cast<hipStream_t>(stream),
            static_cast<llaminar2::attention::AttentionDeviceParams *>(device_params),
            post_append_cached_tokens,
            request_count,
            query_rows,
            kv_stride);
        const hipError_t error = hipGetLastError();
        if (error != hipSuccess)
        {
            printf("[hipFlashAttn_prepare_device_params_from_request_counts] "
                   "Kernel launch failed: %s\n",
                   hipGetErrorString(error));
            return -1;
        }
        return 0;
    }

    /**
     * @brief Set active HIP device
     */
    int hipFlashAttn_setDevice(int device_idx)
    {
        return llaminar2::HipDeviceGuard::setDevice(device_idx);
    }

    // hipFlashAttn_synchronize() removed - caller manages coherence via events
}
