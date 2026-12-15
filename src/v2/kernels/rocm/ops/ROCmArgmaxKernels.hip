/**
 * @file ROCmArgmaxKernels.hip
 * @brief ROCm/HIP Argmax kernel for greedy sampling
 *
 * Provides a GPU-side argmax over FP32 logits, returning the index and value
 * of the maximum element. Used for greedy decode sampling to avoid D2H of
 * the entire logits tensor (~600 KB for 152K vocab).
 *
 * Mirrors the CUDA implementation in CUDASamplingKernels.cu for cross-backend
 * parity: a two-pass multi-block reduction (pass 1 spreads the vocab across
 * many blocks/CUs producing one partial per block; pass 2 reduces the partials
 * in a single small block). The caller supplies the per-block partial scratch
 * (owned by the orchestrator's BufferArena); there is no single-block fallback.
 *
 * Performance: ~5µs for 76K elements on MI50 vs ~170µs for CPU std::max_element
 */

#include <hip/hip_runtime.h>
#include <cfloat>
#include <climits>
#include <cstdio>
#include "../../../backends/rocm/HipDeviceGuard.h"
#include "../../common/SamplingMath.h"
#include "../../../execution/mtp/MTPVerifierOutcomeGraph.h"

// ── Argmax multi-block reduction tuning ─────────────────────────────────────
// Threads per block for both reduction passes. Every production geometry is a
// power-of-two multiple of the target wave size, allowing the deterministic
// shuffle reduction below to avoid repeated workgroup-wide barriers.
constexpr int ARGMAX_REDUCE_THREADS = 256;
constexpr int ARGMAX_FINALIZE_THREADS = 256;
// Target elements processed per thread in pass 1.  The production Qwen 3.6
// vocabulary has 248,320 columns, so four elements per thread launches 243
// blocks at the 256-thread geometry.  Repeated full-matrix Perf__ sweeps on an
// MI50 selected this geometry while preserving the serial lower-token tie
// break exactly.
constexpr int ARGMAX_ELEMS_PER_THREAD = 4;

__device__ __forceinline__ bool rocm_argmax_better(float candidate_value,
                                                   int candidate_index,
                                                   float current_value,
                                                   int current_index)
{
    return candidate_value > current_value ||
           (candidate_value == current_value && candidate_index < current_index);
}

/**
 * @brief Value/index pair carrying serial argmax tie-breaking semantics.
 */
struct ROCmArgmaxPair
{
    float value;
    int index;
};

/**
 * @brief Reduce one complete AMD wave with deterministic token-id ties.
 */
__device__ __forceinline__ ROCmArgmaxPair rocm_argmax_wave_reduce(
    ROCmArgmaxPair pair)
{
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    {
        const ROCmArgmaxPair candidate{
            __shfl_down(pair.value, offset),
            __shfl_down(pair.index, offset)};
        if (rocm_argmax_better(
                candidate.value,
                candidate.index,
                pair.value,
                pair.index))
        {
            pair = candidate;
        }
    }
    return pair;
}

/**
 * @brief Reduce one workgroup with one barrier and one final wave.
 */
__device__ __forceinline__ ROCmArgmaxPair rocm_argmax_block_reduce(
    ROCmArgmaxPair pair,
    float *wave_values,
    int *wave_indices)
{
    const int lane = static_cast<int>(threadIdx.x) & (warpSize - 1);
    const int wave = static_cast<int>(threadIdx.x) / warpSize;
    const int wave_count = static_cast<int>(blockDim.x) / warpSize;

    pair = rocm_argmax_wave_reduce(pair);
    if (lane == 0)
    {
        wave_values[wave] = pair.value;
        wave_indices[wave] = pair.index;
    }
    __syncthreads();

    if (wave == 0)
    {
        pair = lane < wave_count
                   ? ROCmArgmaxPair{
                         wave_values[lane],
                         wave_indices[lane]}
                   : ROCmArgmaxPair{-FLT_MAX, INT_MAX};
        pair = rocm_argmax_wave_reduce(pair);
    }
    return pair;
}

// ============================================================================
// Argmax Pass 1 — Multi-block partial reduction
// ============================================================================
//
// Each block performs a grid-strided scan over its slice of the input and
// reduces it (in shared memory) to a single (value, index) partial, written to
// partial_vals[blockIdx.x] / partial_idxs[blockIdx.x]. Spreading the work over
// gridDim.x blocks lets the reduction use many CUs instead of a single one.
__global__ void rocm_argmax_partial_f32_kernel(
    const float *__restrict__ data,
    int n,
    float *__restrict__ partial_vals,
    int *__restrict__ partial_idxs)
{
    extern __shared__ char shared_mem[];
    float *smax = reinterpret_cast<float *>(shared_mem);
    int *sidx = reinterpret_cast<int *>(shared_mem + blockDim.x * sizeof(float));

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int grid_stride = blockDim.x * gridDim.x;

    // Phase 1: Grid-strided scan — each thread reduces its share to a local max.
    float local_max = -FLT_MAX;
    int local_idx = INT_MAX;
    for (int i = gid; i < n; i += grid_stride)
    {
        float val = data[i];
        if (rocm_argmax_better(val, i, local_max, local_idx))
        {
            local_max = val;
            local_idx = i;
        }
    }

    smax[tid] = local_max;
    sidx[tid] = local_idx;
    __syncthreads();

    // Phase 2: In-block tree reduction (blockDim.x is a power of two).
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            if (rocm_argmax_better(smax[tid + stride], sidx[tid + stride],
                                   smax[tid], sidx[tid]))
            {
                smax[tid] = smax[tid + stride];
                sidx[tid] = sidx[tid + stride];
            }
        }
        __syncthreads();
    }

    // Phase 3: Thread 0 emits this block's partial result.
    if (tid == 0)
    {
        partial_vals[blockIdx.x] = smax[0];
        partial_idxs[blockIdx.x] = sidx[0];
    }
}

// ============================================================================
// Argmax Pass 2 — Finalize over per-block partials (single block)
// ============================================================================
//
// Reduces the `num_partials` partial results from pass 1 into the final
// (value, index). Runs as a single small block; num_partials is bounded by the
// pass-1 grid size (a few hundred at most), so this is cheap.
__global__ void rocm_argmax_finalize_f32_kernel(
    const float *__restrict__ partial_vals,
    const int *__restrict__ partial_idxs,
    int num_partials,
    float *__restrict__ out_value,
    int *__restrict__ out_index)
{
    extern __shared__ char shared_mem[];
    float *smax = reinterpret_cast<float *>(shared_mem);
    int *sidx = reinterpret_cast<int *>(shared_mem + blockDim.x * sizeof(float));

    const int tid = threadIdx.x;

    // Phase 1: Strided scan of the partials into a per-thread local max.
    float local_max = -FLT_MAX;
    int local_idx = INT_MAX;
    for (int i = tid; i < num_partials; i += blockDim.x)
    {
        float val = partial_vals[i];
        int idx = partial_idxs[i];
        if (rocm_argmax_better(val, idx, local_max, local_idx))
        {
            local_max = val;
            local_idx = idx;
        }
    }

    smax[tid] = local_max;
    sidx[tid] = local_idx;
    __syncthreads();

    // Phase 2: In-block tree reduction (blockDim.x is a power of two).
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            if (rocm_argmax_better(smax[tid + stride], sidx[tid + stride],
                                   smax[tid], sidx[tid]))
            {
                smax[tid] = smax[tid + stride];
                sidx[tid] = sidx[tid + stride];
            }
        }
        __syncthreads();
    }

    // Phase 3: Thread 0 writes the global argmax.
    if (tid == 0)
    {
        *out_value = smax[0];
        *out_index = sidx[0];
    }
}

__global__ void rocm_argmax_partial_f32_batched_rows_kernel(
    const float *__restrict__ data,
    int rows,
    int cols,
    int row_stride,
    float *__restrict__ partial_vals,
    int *__restrict__ partial_idxs,
    int row_partial_capacity)
{
    extern __shared__ char shared_mem[];
    const int wave_count = static_cast<int>(blockDim.x) / warpSize;
    float *wave_values = reinterpret_cast<float *>(shared_mem);
    int *wave_indices = reinterpret_cast<int *>(
        shared_mem + wave_count * sizeof(float));

    const int row = blockIdx.y;
    if (row >= rows)
        return;

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int grid_stride = blockDim.x * gridDim.x;
    const float *row_data = data + static_cast<size_t>(row) * static_cast<size_t>(row_stride);

    float local_max = -FLT_MAX;
    int local_idx = INT_MAX;
    for (int i = gid; i < cols; i += grid_stride)
    {
        const float val = row_data[i];
        if (rocm_argmax_better(val, i, local_max, local_idx))
        {
            local_max = val;
            local_idx = i;
        }
    }

    const ROCmArgmaxPair block_max = rocm_argmax_block_reduce(
        ROCmArgmaxPair{local_max, local_idx},
        wave_values,
        wave_indices);

    if (tid == 0)
    {
        const int offset = row * row_partial_capacity + blockIdx.x;
        partial_vals[offset] = block_max.value;
        partial_idxs[offset] = block_max.index;
    }
}

/**
 * @brief HIP fused history-aware argmax with serial-row penalty semantics.
 *
 * The persistent histogram owns prior emitted tokens.  Verifier input tokens
 * up to the current row complete that row's speculative branch history, so one
 * grouped launch observes exactly the same counts as serial decode.
 * Ordinary sampling compiles out speculative-prefix reads and retains this
 * exact reducer, so it needs neither dummy branch state nor a separate pass.
 */
template <bool SPECULATIVE_HISTORY>
__global__ void rocm_argmax_partial_f32_batched_rows_mtp_penalty_kernel(
    const float *__restrict__ data,
    int rows,
    int cols,
    int row_stride,
    const int *__restrict__ verifier_input_tokens,
    const int *__restrict__ generated_token_counts,
    const llaminar2::MTPGreedyPenaltyPolicy *__restrict__ policy,
    const int *__restrict__ active_rows_device,
    float *__restrict__ partial_vals,
    int *__restrict__ partial_idxs,
    int row_partial_capacity)
{
    extern __shared__ char shared_mem[];
    float *smax = reinterpret_cast<float *>(shared_mem);
    int *sidx = reinterpret_cast<int *>(
        shared_mem + blockDim.x * sizeof(float));

    const int row = blockIdx.y;
    const int active_rows = SPECULATIVE_HISTORY ? *active_rows_device : rows;
    if (active_rows <= 0 || active_rows > rows || row >= active_rows)
        return;

    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int grid_stride = blockDim.x * gridDim.x;
    const float *row_data =
        data + static_cast<size_t>(row) * static_cast<size_t>(row_stride);
    const llaminar2::MTPGreedyPenaltyPolicy request_policy = *policy;
    const int prefix_begin =
        request_policy.first_token_already_in_history != 0 ? 1 : 0;

    float local_max = -FLT_MAX;
    int local_idx = INT_MAX;
    for (int token = gid; token < cols; token += grid_stride)
    {
        float value = row_data[token];
        if (request_policy.enabled != 0)
        {
            const int history = generated_token_counts[token];
        int count = llaminar2::sampling_math::TokenPenaltyHistory::generatedCount(history);
            if constexpr (SPECULATIVE_HISTORY)
            {
                // Ordinary sampling consumes only the committed histogram.
                // Compile out branch reads instead of fabricating a verifier
                // row or adding a separate logit transformation pass.
                for (int history_index = prefix_begin;
                     history_index <= row;
                     ++history_index)
                    count += verifier_input_tokens[history_index] == token ? 1 : 0;
            }

            if (count > 0 || (request_policy.repetition_penalty != 1.0f &&
                llaminar2::sampling_math::TokenPenaltyHistory::inPrompt(history)))
            {
                float penalty = 0.0f;
                if (count > 0 && request_policy.presence_penalty != 0.0f)
                    penalty += request_policy.presence_penalty;
                if (request_policy.frequency_penalty != 0.0f)
                {
                    const float frequency_component =
                        request_policy.frequency_penalty *
                        static_cast<float>(count);
                    penalty += frequency_component;
                }
                value = llaminar2::sampling_math::penalizedLogit(
                    value, request_policy.repetition_penalty, penalty);
            }
        }
        if (rocm_argmax_better(value, token, local_max, local_idx))
        {
            local_max = value;
            local_idx = token;
        }
    }

    smax[tid] = local_max;
    sidx[tid] = local_idx;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1)
    {
        if (tid < stride &&
            rocm_argmax_better(
                smax[tid + stride],
                sidx[tid + stride],
                smax[tid],
                sidx[tid]))
        {
            smax[tid] = smax[tid + stride];
            sidx[tid] = sidx[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0)
    {
        const int offset =
            row * row_partial_capacity + static_cast<int>(blockIdx.x);
        partial_vals[offset] = smax[0];
        partial_idxs[offset] = sidx[0];
    }
}

/**
 * @brief Publish request policy into graph-stable device storage.
 */
__global__ void rocm_configure_mtp_greedy_penalty_policy_kernel(
    llaminar2::MTPGreedyPenaltyPolicy *__restrict__ controls,
    float presence_penalty,
    float frequency_penalty,
    int first_token_already_in_history, float repetition_penalty)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;

    controls->presence_penalty = presence_penalty;
    controls->frequency_penalty = frequency_penalty;
    controls->repetition_penalty = repetition_penalty;
    controls->first_token_already_in_history =
        first_token_already_in_history != 0 ? 1 : 0;
    controls->enabled =
        presence_penalty != 0.0f || frequency_penalty != 0.0f || repetition_penalty != 1.0f ? 1 : 0;
}

/**
 * @brief Apply durable-history penalties without a verifier prefix.
 *
 * This M=1 specialization gives adjacent work-items adjacent vocabulary
 * entries and excludes every verifier-only branch. Ordinary serial decode
 * therefore retains a compact VGPR/SGPR footprint and low launch latency.
 */
__global__ void rocm_apply_mtp_durable_penalties_f32_rows_kernel(
    float *__restrict__ data,
    int rows,
    int cols,
    int row_stride,
    const int *__restrict__ generated_token_counts,
    const llaminar2::MTPGreedyPenaltyPolicy *__restrict__ policy,
    const int *__restrict__ active_rows_device)
{
    const int active_rows = active_rows_device ? *active_rows_device : rows;
    if (active_rows <= 0 || active_rows > rows)
        return;

    const llaminar2::MTPGreedyPenaltyPolicy request_policy = *policy;
    if (request_policy.enabled == 0)
        return;

    for (int token = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
         token < cols;
         token += static_cast<int>(blockDim.x * gridDim.x))
    {
        const int history = generated_token_counts[token];
        const int count = llaminar2::sampling_math::TokenPenaltyHistory::generatedCount(history);
        if (count <= 0 && (request_policy.repetition_penalty == 1.0f ||
            !llaminar2::sampling_math::TokenPenaltyHistory::inPrompt(history)))
            continue;

        float penalty = 0.0f;
        if (count > 0 && request_policy.presence_penalty != 0.0f)
            penalty += request_policy.presence_penalty;
        if (request_policy.frequency_penalty != 0.0f)
        {
            penalty += request_policy.frequency_penalty *
                       static_cast<float>(count);
        }
        for (int row = 0; row < active_rows; ++row)
        {
            data[static_cast<size_t>(row) * static_cast<size_t>(row_stride) +
                 static_cast<size_t>(token)] = llaminar2::sampling_math::penalizedLogit(
                data[static_cast<size_t>(row) * static_cast<size_t>(row_stride) +
                 static_cast<size_t>(token)], request_policy.repetition_penalty, penalty);
        }
    }
}

/**
 * @brief Apply device-owned serial-decode penalties to verifier logit rows.
 *
 * Adjacent work-items own adjacent vocabulary entries, preserving coalesced
 * accesses on AMD wavefronts. Tokens named anywhere in the verifier branch are
 * left to sparse row owners in workgroup zero. Every other token has one
 * durable count shared by all rows, allowing this pass to scan the short
 * branch once per vocabulary token instead of once per row.
 *
 * The two-kernel ownership split removes O(rows^2 * vocabulary) redundant
 * comparisons while retaining one captured launch. Dense and sparse owners
 * touch disjoint token addresses, requiring no grid-wide barrier, atomics,
 * temporary buffers, transfers, or synchronization points.
 */
__global__ void rocm_apply_mtp_verifier_penalties_f32_rows_kernel(
    float *__restrict__ data,
    int rows,
    int cols,
    int row_stride,
    const int *__restrict__ verifier_input_tokens,
    const int *__restrict__ generated_token_counts,
    const llaminar2::MTPGreedyPenaltyPolicy *__restrict__ policy,
    const int *__restrict__ active_rows_device)
{
    const int active_rows = active_rows_device ? *active_rows_device : rows;
    if (active_rows <= 0 || active_rows > rows)
        return;

    const llaminar2::MTPGreedyPenaltyPolicy request_policy = *policy;
    if (request_policy.enabled == 0)
        return;

    const int prefix_begin =
        request_policy.first_token_already_in_history != 0 ? 1 : 0;

    // Verifier launches reserve workgroup zero for sparse branch-token rows.
    // The sparse workgroup runs concurrently with dense workgroups and exits;
    // dense workgroups skip every address the sparse owner can modify.
    if (blockIdx.x == 0)
    {
        for (int row = static_cast<int>(threadIdx.x);
             row < active_rows;
             row += static_cast<int>(blockDim.x))
        {
            for (int candidate_index = prefix_begin;
                 candidate_index < active_rows;
                 ++candidate_index)
            {
                const int token = verifier_input_tokens[candidate_index];
                if (token < 0 || token >= cols)
                    continue;

                bool already_processed = false;
                for (int earlier = prefix_begin;
                     earlier < candidate_index;
                     ++earlier)
                {
                    already_processed |=
                        verifier_input_tokens[earlier] == token;
                }
                if (already_processed)
                    continue;

                const int history = generated_token_counts[token];
        int count = llaminar2::sampling_math::TokenPenaltyHistory::generatedCount(history);
                for (int visible = prefix_begin; visible <= row; ++visible)
                    count += verifier_input_tokens[visible] == token ? 1 : 0;
                if (count <= 0 && (request_policy.repetition_penalty == 1.0f ||
            !llaminar2::sampling_math::TokenPenaltyHistory::inPrompt(history)))
                    continue;

                float penalty = 0.0f;
                if (count > 0 && request_policy.presence_penalty != 0.0f)
                    penalty += request_policy.presence_penalty;
                if (request_policy.frequency_penalty != 0.0f)
                {
                    penalty += request_policy.frequency_penalty *
                               static_cast<float>(count);
                }
                data[static_cast<size_t>(row) *
                         static_cast<size_t>(row_stride) +
                     static_cast<size_t>(token)] = llaminar2::sampling_math::penalizedLogit(
                data[static_cast<size_t>(row) *
                         static_cast<size_t>(row_stride) +
                     static_cast<size_t>(token)], request_policy.repetition_penalty, penalty);
            }
        }
        return;
    }

    const int dense_block = static_cast<int>(blockIdx.x) - 1;
    const int dense_blocks = static_cast<int>(gridDim.x) - 1;
    for (int token = dense_block * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x);
         token < cols;
         token += static_cast<int>(blockDim.x) * dense_blocks)
    {
        bool verifier_branch_token = false;
        for (int history_index = prefix_begin;
             history_index < active_rows;
             ++history_index)
        {
            verifier_branch_token |=
                verifier_input_tokens[history_index] == token;
        }
        if (verifier_branch_token)
            continue;

        const int history = generated_token_counts[token];
        const int count = llaminar2::sampling_math::TokenPenaltyHistory::generatedCount(history);
        if (count <= 0 && (request_policy.repetition_penalty == 1.0f ||
            !llaminar2::sampling_math::TokenPenaltyHistory::inPrompt(history)))
            continue;

        float penalty = 0.0f;
        if (count > 0 && request_policy.presence_penalty != 0.0f)
            penalty += request_policy.presence_penalty;
        if (request_policy.frequency_penalty != 0.0f)
        {
            penalty += request_policy.frequency_penalty *
                       static_cast<float>(count);
        }
        for (int row = 0; row < active_rows; ++row)
        {
            data[static_cast<size_t>(row) * static_cast<size_t>(row_stride) +
                 static_cast<size_t>(token)] = llaminar2::sampling_math::penalizedLogit(
                data[static_cast<size_t>(row) * static_cast<size_t>(row_stride) +
                 static_cast<size_t>(token)], request_policy.repetition_penalty, penalty);
        }
    }

}

/** @brief Resolve one token from persistent condition and draft branch rows. */
__device__ __forceinline__ int rocm_mtp_branch_token_at(
    int branch_index,
    int include_first_condition,
    const int *__restrict__ first_condition_token,
    const int *__restrict__ prior_draft_tokens)
{
    if (include_first_condition != 0 && branch_index == 0)
        return first_condition_token[0];
    return prior_draft_tokens[
        branch_index - (include_first_condition != 0 ? 1 : 0)];
}

/**
 * @brief Apply one proposal row's durable and speculative branch penalties.
 *
 * Sparse branch tokens belong to block zero; dense durable-only tokens belong
 * to every later block.  This disjoint ownership preserves serial arithmetic
 * without atomics, scratch, or a grid-wide synchronization point.
 */
__global__ void rocm_apply_mtp_branch_penalties_f32_row_kernel(
    float *__restrict__ data,
    int cols,
    const int *__restrict__ first_condition_token,
    const int *__restrict__ prior_draft_tokens,
    int prior_draft_count,
    const int *__restrict__ generated_token_counts,
    const llaminar2::MTPGreedyPenaltyPolicy *__restrict__ policy)
{
    const llaminar2::MTPGreedyPenaltyPolicy request_policy = *policy;
    if (request_policy.enabled == 0)
        return;

    const int include_first_condition =
        request_policy.first_token_already_in_history == 0 ? 1 : 0;
    const int branch_count = include_first_condition + prior_draft_count;

    if (blockIdx.x == 0)
    {
        for (int branch_index = static_cast<int>(threadIdx.x);
             branch_index < branch_count;
             branch_index += static_cast<int>(blockDim.x))
        {
            const int token = rocm_mtp_branch_token_at(
                branch_index,
                include_first_condition,
                first_condition_token,
                prior_draft_tokens);
            if (token < 0 || token >= cols)
                continue;

            bool already_processed = false;
            for (int earlier = 0; earlier < branch_index; ++earlier)
            {
                already_processed |=
                    rocm_mtp_branch_token_at(
                        earlier,
                        include_first_condition,
                        first_condition_token,
                        prior_draft_tokens) == token;
            }
            if (already_processed)
                continue;

            const int history = generated_token_counts[token];
        int count = llaminar2::sampling_math::TokenPenaltyHistory::generatedCount(history);
            for (int visible = 0; visible < branch_count; ++visible)
            {
                count += rocm_mtp_branch_token_at(
                             visible,
                             include_first_condition,
                             first_condition_token,
                             prior_draft_tokens) == token
                             ? 1
                             : 0;
            }
            if (count <= 0 && (request_policy.repetition_penalty == 1.0f ||
            !llaminar2::sampling_math::TokenPenaltyHistory::inPrompt(history)))
                continue;

            float penalty = 0.0f;
            if (count > 0 && request_policy.presence_penalty != 0.0f)
                penalty += request_policy.presence_penalty;
            if (request_policy.frequency_penalty != 0.0f)
            {
                penalty += request_policy.frequency_penalty *
                           static_cast<float>(count);
            }
            data[token] = llaminar2::sampling_math::penalizedLogit(
                data[token], request_policy.repetition_penalty, penalty);
        }
        return;
    }

    const int dense_block = static_cast<int>(blockIdx.x) - 1;
    const int dense_blocks = static_cast<int>(gridDim.x) - 1;
    for (int token = dense_block * static_cast<int>(blockDim.x) +
                     static_cast<int>(threadIdx.x);
         token < cols;
         token += dense_blocks * static_cast<int>(blockDim.x))
    {
        bool branch_owned = false;
        for (int branch_index = 0;
             branch_index < branch_count;
             ++branch_index)
        {
            branch_owned |=
                rocm_mtp_branch_token_at(
                    branch_index,
                    include_first_condition,
                    first_condition_token,
                    prior_draft_tokens) == token;
        }
        if (branch_owned)
            continue;

        const int history = generated_token_counts[token];
        const int count = llaminar2::sampling_math::TokenPenaltyHistory::generatedCount(history);
        if (count <= 0 && (request_policy.repetition_penalty == 1.0f ||
            !llaminar2::sampling_math::TokenPenaltyHistory::inPrompt(history)))
            continue;

        float penalty = 0.0f;
        if (count > 0 && request_policy.presence_penalty != 0.0f)
            penalty += request_policy.presence_penalty;
        if (request_policy.frequency_penalty != 0.0f)
        {
            penalty += request_policy.frequency_penalty *
                       static_cast<float>(count);
        }
        data[token] = llaminar2::sampling_math::penalizedLogit(
                data[token], request_policy.repetition_penalty, penalty);
    }
}

/**
 * @brief Advance the mirrored generated-token histogram after publication.
 */
__global__ void rocm_commit_mtp_greedy_penalty_history_kernel(
    const int *__restrict__ output_tokens,
    const int *__restrict__ output_meta,
    llaminar2::MTPGreedyPenaltyPolicy *__restrict__ policy,
    const int *__restrict__ accepted_state_counts,
    const int *__restrict__ stopped_flags,
    int output_token_capacity,
    int vocab_size,
    int *__restrict__ generated_token_counts)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    if (output_meta[llaminar2::sampling_math::kSpecBatchMetaOk] == 0)
        return;

    if (policy->enabled == 0)
    {
        policy->first_token_already_in_history = 0;
        return;
    }

    int output_count =
        output_meta[llaminar2::sampling_math::kSpecBatchMetaOutputCount];
    if (output_count < 0)
        output_count = 0;
    if (output_count > output_token_capacity)
        output_count = output_token_capacity;
    const int accepted_state_count = accepted_state_counts[0];
    if (accepted_state_count < 0 || accepted_state_count > output_count)
        return;
    const int begin =
        policy->first_token_already_in_history != 0 ? 1 : 0;
    for (int i = begin; i < output_count; ++i)
    {
        const int token = output_tokens[i];
        if (token >= 0 && token < vocab_size)
            ++generated_token_counts[token];
    }

    policy->first_token_already_in_history =
        stopped_flags[0] == 0 && output_count > accepted_state_count ? 1 : 0;
}

/** Commit one forced policy token with the same serial history order as sampling. */
__global__ void rocm_commit_generation_token_history_kernel(
    const int *__restrict__ token,
    int vocab_size,
    int *__restrict__ generated_token_counts,
    llaminar2::MTPGreedyPenaltyPolicy *__restrict__ direct_output_policy)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    const int value = token[0];
    if (value >= 0 && value < vocab_size)
    {
        ++generated_token_counts[value];
        // Only the direct MTP API supplies this original policy owner. Its
        // nonterminal token is consumed by the committed main row before the
        // next fresh target sampler; a grouped carried condition never enters
        // this transition. Preserve every admitted policy magnitude unchanged.
        if (direct_output_policy)
            direct_output_policy->first_token_already_in_history = 0;
    }
}

template <bool PUBLISH_MTP_CHAIN, bool DEVICE_ACTIVE_ROWS = false>
__global__ void rocm_argmax_finalize_f32_batched_rows_kernel(
    const float *__restrict__ partial_vals,
    const int *__restrict__ partial_idxs,
    int num_partials,
    int row_partial_capacity,
    float *__restrict__ out_values,
    int *__restrict__ out_indices,
    int output_stride,
    int *__restrict__ chain_condition_tokens,
    int *__restrict__ chain_position_ids,
    int chain_position_increment,
    const int *__restrict__ active_rows_device,
    int *__restrict__ generation_control = nullptr,
    int draft_slot = 0)
{
    extern __shared__ char shared_mem[];
    const int wave_count = static_cast<int>(blockDim.x) / warpSize;
    float *wave_values = reinterpret_cast<float *>(shared_mem);
    int *wave_indices = reinterpret_cast<int *>(
        shared_mem + wave_count * sizeof(float));

    const int row = blockIdx.x;
    if constexpr (DEVICE_ACTIVE_ROWS)
    {
        const int active_rows = *active_rows_device;
        if (active_rows <= 0 || active_rows > static_cast<int>(gridDim.x) ||
            row >= active_rows)
        {
            return;
        }
    }
    const int tid = threadIdx.x;
    const int base = row * row_partial_capacity;

    float local_max = -FLT_MAX;
    int local_idx = INT_MAX;
    for (int i = tid; i < num_partials; i += blockDim.x)
    {
        const float val = partial_vals[base + i];
        const int idx = partial_idxs[base + i];
        if (rocm_argmax_better(val, idx, local_max, local_idx))
        {
            local_max = val;
            local_idx = idx;
        }
    }

    const ROCmArgmaxPair block_max = rocm_argmax_block_reduce(
        ROCmArgmaxPair{local_max, local_idx},
        wave_values,
        wave_indices);

    if (tid == 0)
    {
        const int out_row = row * output_stride;
        out_values[out_row] = block_max.value;
        out_indices[out_row] = block_max.index;
        if constexpr (PUBLISH_MTP_CHAIN)
        {
            chain_condition_tokens[row] = block_max.index;
            chain_position_ids[row] += chain_position_increment;
            if (generation_control != nullptr && row == 0)
            {
                float second_val = -FLT_MAX;
                for (int i = 0; i < num_partials; ++i)
                {
                    if (partial_idxs[base + i] != block_max.index)
                    {
                        const float v = partial_vals[base + i];
                        if (v > second_val)
                            second_val = v;
                    }
                }
                const float q = llaminar2::mtp2::mtpConfidenceFromLogitMargin(
                    block_max.value, second_val);
                (void)llaminar2::sampling_math::mtp2_after_draft_hop_device(
                    draft_slot, q, generation_control);
            }
        }
    }
}

/**
 * @brief Validate a workgroup width accepted by the wave reducer.
 *
 * Production gfx906 devices execute wave64.  Requiring a multiple of 64 also
 * remains valid on a future wave32 target, while shared-memory sizing below is
 * conservatively based on 32-lane waves.
 */
static bool validROCmArgmaxThreadCount(int threads)
{
    return threads >= 64 && threads <= 1024 &&
           (threads & (threads - 1)) == 0 &&
           threads % 64 == 0;
}

/**
 * @brief Launch one explicit HIP two-pass argmax geometry.
 *
 * The production entry point and Perf__ sweep share this exact launcher.  The
 * benchmark can therefore select a stable winner without creating a separate
 * implementation or a runtime autotuning branch in inference.
 */
static bool launchROCmArgmaxF32BatchedRowsGeometry(
    const float *data,
    int rows,
    int cols,
    int row_stride,
    float *out_values,
    int *out_indices,
    float *partial_vals,
    int *partial_idxs,
    int partial_capacity,
    int device_idx,
    void *stream,
    int output_stride,
    int reduce_threads,
    int elements_per_thread,
    int finalize_threads,
    int *chain_condition_tokens,
    int *chain_position_ids,
    int chain_position_increment,
    int *generation_control = nullptr,
    int draft_slot = 0)
{
    const bool publish_mtp_chain =
        chain_condition_tokens != nullptr || chain_position_ids != nullptr ||
        chain_position_increment != 0;
    if (rows <= 0 || cols <= 0 || row_stride < cols ||
        !data || !out_values || !out_indices ||
        !partial_vals || !partial_idxs || partial_capacity < rows ||
        !stream || output_stride <= 0 || elements_per_thread <= 0 ||
        !validROCmArgmaxThreadCount(reduce_threads) ||
        !validROCmArgmaxThreadCount(finalize_threads) ||
        (publish_mtp_chain &&
         (!chain_condition_tokens || !chain_position_ids ||
          chain_position_increment <= 0)))
    {
        return false;
    }

    llaminar2::HipDeviceGuard::setDevice(device_idx);
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int row_partial_capacity = partial_capacity / rows;
    if (row_partial_capacity < 1)
        return false;

    const long per_block =
        static_cast<long>(reduce_threads) * elements_per_thread;
    long blocks = (static_cast<long>(cols) + per_block - 1) / per_block;
    if (blocks < 1)
        blocks = 1;
    if (blocks > row_partial_capacity)
        blocks = row_partial_capacity;
    const int num_blocks = static_cast<int>(blocks);

    const size_t partial_shared_bytes =
        static_cast<size_t>(reduce_threads / 32) *
        (sizeof(float) + sizeof(int));
    hipLaunchKernelGGL(
        rocm_argmax_partial_f32_batched_rows_kernel,
        dim3(num_blocks, rows),
        dim3(reduce_threads),
        partial_shared_bytes,
        s,
        data,
        rows,
        cols,
        row_stride,
        partial_vals,
        partial_idxs,
        row_partial_capacity);

    const size_t finalize_shared_bytes =
        static_cast<size_t>(finalize_threads / 32) *
        (sizeof(float) + sizeof(int));
    if (publish_mtp_chain)
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(rocm_argmax_finalize_f32_batched_rows_kernel<true>),
            dim3(rows),
            dim3(finalize_threads),
            finalize_shared_bytes,
            s,
            partial_vals,
            partial_idxs,
            num_blocks,
            row_partial_capacity,
            out_values,
            out_indices,
            output_stride,
            chain_condition_tokens,
            chain_position_ids,
            chain_position_increment,
            nullptr,
            generation_control,
            draft_slot);
    }
    else
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(rocm_argmax_finalize_f32_batched_rows_kernel<false>),
            dim3(rows),
            dim3(finalize_threads),
            finalize_shared_bytes,
            s,
            partial_vals,
            partial_idxs,
            num_blocks,
            row_partial_capacity,
            out_values,
            out_indices,
            output_stride,
            nullptr,
            nullptr,
            0,
            nullptr);
    }

    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr,
                "ROCm Argmax FP32 batched rows launch failed: %s\n",
                hipGetErrorString(err));
        return false;
    }
    return true;
}

// ============================================================================
// Extern "C" Wrapper
// ============================================================================

/**
 * @brief Pass 1 of shard-local deterministic argmax with optional speculative history penalties.
 *
 * Scans only this participant's local vocabulary slice `[vocab_offset, vocab_offset + local_cols)`
 * while preserving exact global token IDs for serial-equivalent lowest-token tie-breaking and
 * history penalty lookup.
 */
template <bool SPECULATIVE_HISTORY>
__global__ void rocm_argmax_partial_f32_shard_local_kernel(
    const float *__restrict__ data,
    int rows,
    int local_cols,
    int row_stride,
    int vocab_offset,
    const int *__restrict__ verifier_input_tokens,
    const int *__restrict__ generated_token_counts,
    const llaminar2::MTPGreedyPenaltyPolicy *__restrict__ policy,
    const int *__restrict__ active_rows_device,
    float *__restrict__ partial_vals,
    int *__restrict__ partial_idxs,
    int row_partial_capacity)
{
    extern __shared__ char shared_mem[];
    const int wave_count = static_cast<int>(blockDim.x) / warpSize;
    float *wave_values = reinterpret_cast<float *>(shared_mem);
    int *wave_indices = reinterpret_cast<int *>(
        shared_mem + wave_count * sizeof(float));

    const int row = static_cast<int>(blockIdx.y);
    const int active_rows = active_rows_device ? *active_rows_device : rows;
    if (active_rows <= 0 || active_rows > rows || row >= active_rows)
        return;

    const int tid = static_cast<int>(threadIdx.x);
    const int gid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;
    const int grid_stride = static_cast<int>(blockDim.x) * static_cast<int>(gridDim.x);
    const float *row_data =
        data + static_cast<size_t>(row) * static_cast<size_t>(row_stride);

    llaminar2::MTPGreedyPenaltyPolicy request_policy{};
    int prefix_begin = 0;
    if constexpr (SPECULATIVE_HISTORY)
    {
        request_policy = *policy;
        prefix_begin = request_policy.first_token_already_in_history != 0 ? 1 : 0;
    }

    float local_max = -FLT_MAX;
    int local_idx = INT_MAX;
    for (int local_col = gid; local_col < local_cols; local_col += grid_stride)
    {
        const int global_token = vocab_offset + local_col;
        float value = row_data[local_col];
        if constexpr (SPECULATIVE_HISTORY)
        {
            if (request_policy.enabled != 0)
            {
                const int history = generated_token_counts[global_token];
                int count = llaminar2::sampling_math::TokenPenaltyHistory::generatedCount(history);
                for (int history_index = prefix_begin;
                     history_index <= row;
                     ++history_index)
                {
                    count += verifier_input_tokens[history_index] == global_token ? 1 : 0;
                }
                if (count > 0 || (request_policy.repetition_penalty != 1.0f &&
                    llaminar2::sampling_math::TokenPenaltyHistory::inPrompt(history)))
                {
                    float penalty = 0.0f;
                    if (count > 0 && request_policy.presence_penalty != 0.0f)
                        penalty += request_policy.presence_penalty;
                    if (request_policy.frequency_penalty != 0.0f)
                        penalty += request_policy.frequency_penalty * static_cast<float>(count);
                    value = llaminar2::sampling_math::penalizedLogit(
                        value, request_policy.repetition_penalty, penalty);
                }
            }
        }
        if (rocm_argmax_better(value, global_token, local_max, local_idx))
        {
            local_max = value;
            local_idx = global_token;
        }
    }

    const ROCmArgmaxPair block_max = rocm_argmax_block_reduce(
        ROCmArgmaxPair{local_max, local_idx},
        wave_values,
        wave_indices);

    if (tid == 0)
    {
        const int offset = row * row_partial_capacity + static_cast<int>(blockIdx.x);
        partial_vals[offset] = block_max.value;
        partial_idxs[offset] = block_max.index;
    }
}

/**
 * @brief Pass 2 of shard-local argmax: pack each active row's `(value, __int_as_float(global_token))`
 *        into 2 FP32 words (8 bytes/row) for compact cross-participant peer-push AllGather.
 */
__global__ void rocm_argmax_finalize_f32_shard_local_to_pairs_kernel(
    const float *__restrict__ partial_vals,
    const int *__restrict__ partial_idxs,
    int num_partials,
    int row_partial_capacity,
    const int *__restrict__ active_rows_device,
    int rows,
    float *__restrict__ out_pairs)
{
    extern __shared__ char shared_mem[];
    const int wave_count = static_cast<int>(blockDim.x) / warpSize;
    float *wave_values = reinterpret_cast<float *>(shared_mem);
    int *wave_indices = reinterpret_cast<int *>(
        shared_mem + wave_count * sizeof(float));

    const int row = static_cast<int>(blockIdx.x);
    const int active_rows = active_rows_device ? *active_rows_device : rows;
    if (active_rows <= 0 || active_rows > rows || row >= active_rows)
        return;

    const int tid = static_cast<int>(threadIdx.x);
    const int base = row * row_partial_capacity;
    float local_max = -FLT_MAX;
    int local_idx = INT_MAX;
    for (int i = tid; i < num_partials; i += static_cast<int>(blockDim.x))
    {
        const float val = partial_vals[base + i];
        const int idx = partial_idxs[base + i];
        if (rocm_argmax_better(val, idx, local_max, local_idx))
        {
            local_max = val;
            local_idx = idx;
        }
    }

    const ROCmArgmaxPair block_max = rocm_argmax_block_reduce(
        ROCmArgmaxPair{local_max, local_idx},
        wave_values,
        wave_indices);

    if (tid == 0)
    {
        out_pairs[static_cast<size_t>(row) * 2u + 0u] = block_max.value;
        out_pairs[static_cast<size_t>(row) * 2u + 1u] = __int_as_float(block_max.index);
    }
}

/**
 * @brief Pack shard runner-up confidence into `pairs_output[2]` directly from the L2-resident
 *        Track 70 Q4_0 shadow upper-bound vector `d_ub[0..local_vocab-1]` (`top1_val - max(0, ub[top1] - max_{j!=top1} ub[j])`).
 */
__global__ void rocm_pack_shard_top2_from_ub_kernel(
    float *__restrict__ pairs_output,
    const float *__restrict__ d_ub,
    int local_vocab,
    int vocab_offset)
{
    __shared__ float s_warp[16];
    const int tid = static_cast<int>(threadIdx.x);
    const float top1_val = pairs_output[0];
    const int top1_global_idx = __float_as_int(pairs_output[1]);
    if (top1_val <= -1e30f || local_vocab <= 1 || d_ub == nullptr)
    {
        if (tid == 0)
        {
            pairs_output[2] = -FLT_MAX;
            pairs_output[3] = 0.0f;
        }
        return;
    }
    const int top1_local = top1_global_idx - vocab_offset;
    float local_second = -FLT_MAX;
    const int vec_n = local_vocab >> 2;
    const float4 *ub4 = reinterpret_cast<const float4 *>(d_ub);
    for (int i = tid; i < vec_n; i += static_cast<int>(blockDim.x))
    {
        const float4 v = ub4[i];
        const int base = i << 2;
        if (base + 0 != top1_local && v.x > local_second) local_second = v.x;
        if (base + 1 != top1_local && v.y > local_second) local_second = v.y;
        if (base + 2 != top1_local && v.z > local_second) local_second = v.z;
        if (base + 3 != top1_local && v.w > local_second) local_second = v.w;
    }
    for (int c = (vec_n << 2) + tid; c < local_vocab; c += static_cast<int>(blockDim.x))
    {
        if (c != top1_local)
        {
            const float v = d_ub[c];
            if (v > local_second) local_second = v;
        }
    }
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1)
    {
        const float other = __shfl_down(local_second, offset);
        if (other > local_second) local_second = other;
    }
    const int warp_id = tid / warpSize;
    const int lane_id = tid & (warpSize - 1);
    if (lane_id == 0)
        s_warp[warp_id] = local_second;
    __syncthreads();
    if (tid == 0)
    {
        const int nwarps = static_cast<int>(blockDim.x) / warpSize;
        float ub_second = -FLT_MAX;
        for (int w = 0; w < nwarps; ++w)
            if (s_warp[w] > ub_second) ub_second = s_warp[w];
        const float ub_top1 =
            (top1_local >= 0 && top1_local < local_vocab) ? d_ub[top1_local] : ub_second;
        const float ub_margin = (ub_top1 > ub_second) ? (ub_top1 - ub_second) : 0.0f;
        pairs_output[2] = (ub_second > -1e30f) ? (top1_val - ub_margin) : -FLT_MAX;
        pairs_output[3] = 0.0f;
    }
}

/**
 * @brief Pack this shard's exact runner-up logit (`pairs_output[2]`) from already-produced
 *        partial `(val, idx)` arrays into the 16-byte `(top1_val, top1_idx, top2_val, 0)` quad.
 */
__global__ void rocm_pack_shard_top2_confidence_from_partials_kernel(
    float *__restrict__ pairs_output,
    const float *__restrict__ partial_vals,
    const int *__restrict__ partial_idxs,
    int scan_count,
    int vocab_offset,
    int indices_are_local)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    const float top1_val = pairs_output[0];
    const int top1_global_idx = __float_as_int(pairs_output[1]);
    float second_val = -FLT_MAX;
    if (top1_val > -1e30f && scan_count > 0 && partial_vals != nullptr && partial_idxs != nullptr)
    {
        for (int i = 0; i < scan_count; ++i)
        {
            const int idx = partial_idxs[i];
            if (idx == INT_MAX || idx < 0)
                continue;
            const int global_i = indices_are_local ? (vocab_offset + idx) : idx;
            if (global_i == top1_global_idx)
                continue;
            const float v = partial_vals[i];
            if (v > second_val && v <= top1_val)
                second_val = v;
        }
    }
    pairs_output[2] = second_val;
    pairs_output[3] = 0.0f;
}

/**
 * @brief Reduce `participants` gathered `(value, global_token[, shard_second, pad])` slots for 1 draft row and
 *        publish directly into the chained MTP sidecar draft/condition/position slots.
 */
__global__ void rocm_finalize_shard_argmax_publish_mtp_chain_kernel(
    const float *__restrict__ gathered_pairs,
    int participants,
    float *__restrict__ out_value,
    int *__restrict__ out_index,
    int *__restrict__ chain_condition_token,
    int *__restrict__ chain_position_id,
    int chain_position_increment,
    int *__restrict__ generation_control,
    int draft_slot,
    int pair_stride)
{
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    float best_val = -FLT_MAX;
    float second_val = -FLT_MAX;
    int best_idx = INT_MAX;
    const size_t stride = static_cast<size_t>(pair_stride >= 2 ? pair_stride : 2);
    for (int p = 0; p < participants; ++p)
    {
        const size_t base = static_cast<size_t>(p) * stride;
        const float val = gathered_pairs[base + 0u];
        const int idx = __float_as_int(gathered_pairs[base + 1u]);
        if (rocm_argmax_better(val, idx, best_val, best_idx))
        {
            if (best_val > second_val)
                second_val = best_val;
            best_val = val;
            best_idx = idx;
        }
        else if (val > second_val)
        {
            second_val = val;
        }
        if (stride >= 4u)
        {
            const float shard_second = gathered_pairs[base + 2u];
            if (shard_second > second_val)
                second_val = shard_second;
        }
    }
    out_value[0] = best_val;
    out_index[0] = best_idx;
    chain_condition_token[0] = best_idx;
    chain_position_id[0] += chain_position_increment;
    if (generation_control != nullptr)
    {
        const float q = llaminar2::mtp2::mtpConfidenceFromLogitMargin(
            best_val, second_val);
        (void)llaminar2::sampling_math::mtp2_after_draft_hop_device(
            draft_slot, q, generation_control);
    }
}

/**
 * @brief Reduce rank-major `[participants, row_capacity, 2]` gathered shard-argmax pairs
 *        across all active verifier rows with exact lowest-token-ID tie-breaking.
 */
__global__ void rocm_finalize_shard_argmax_rows_kernel(
    const float *__restrict__ gathered_pairs,
    int rows,
    int participants,
    const int *__restrict__ active_rows_device,
    float *__restrict__ out_values,
    int *__restrict__ out_indices,
    int output_stride)
{
    const int row = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                    static_cast<int>(threadIdx.x);
    const int active_rows = active_rows_device ? *active_rows_device : rows;
    if (active_rows <= 0 || active_rows > rows || row >= active_rows)
        return;

    float best_val = -FLT_MAX;
    int best_idx = INT_MAX;
    const size_t rank_stride = static_cast<size_t>(rows) * 2u;
    for (int p = 0; p < participants; ++p)
    {
        const size_t off = static_cast<size_t>(p) * rank_stride + static_cast<size_t>(row) * 2u;
        const float val = gathered_pairs[off];
        const int idx = __float_as_int(gathered_pairs[off + 1u]);
        if (rocm_argmax_better(val, idx, best_val, best_idx))
        {
            best_val = val;
            best_idx = idx;
        }
    }
    const size_t out_row = static_cast<size_t>(row) * static_cast<size_t>(output_stride);
    out_values[out_row] = best_val;
    out_indices[out_row] = best_idx;
}

extern "C"
{

bool rocmOps_argmax_f32_rows_shard_local_to_pairs(
    const float *data,
    int rows,
    int local_cols,
    int row_stride,
    int vocab_offset,
    const int *verifier_input_tokens,
    const int *generated_token_counts,
    const llaminar2::MTPGreedyPenaltyPolicy *policy,
    const int *active_rows,
    float *out_pairs,
    float *partial_vals,
    int *partial_idxs,
    int partial_capacity,
    int device_idx,
    void *stream)
{
    const bool use_speculative_history = (policy != nullptr);
    if (rows <= 0 || local_cols <= 0 || row_stride < local_cols || vocab_offset < 0 ||
        !data || !out_pairs || !partial_vals || !partial_idxs ||
        partial_capacity < rows || !stream ||
        (use_speculative_history &&
         (!verifier_input_tokens || !generated_token_counts || !active_rows)))
    {
        return false;
    }

    llaminar2::HipDeviceGuard::setDevice(device_idx);
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int row_partial_capacity = partial_capacity / rows;
    if (row_partial_capacity < 1)
        return false;

    const int threads = ARGMAX_REDUCE_THREADS;
    const long per_block = static_cast<long>(threads) * ARGMAX_ELEMS_PER_THREAD;
    long blocks = (static_cast<long>(local_cols) + per_block - 1) / per_block;
    if (blocks < 1)
        blocks = 1;
    if (blocks > row_partial_capacity)
        blocks = row_partial_capacity;
    const int num_blocks = static_cast<int>(blocks);

    const size_t partial_shared_bytes =
        static_cast<size_t>(threads / 32) * (sizeof(float) + sizeof(int));
    if (use_speculative_history)
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(rocm_argmax_partial_f32_shard_local_kernel<true>),
            dim3(num_blocks, rows),
            dim3(threads),
            partial_shared_bytes,
            s,
            data, rows, local_cols, row_stride, vocab_offset,
            verifier_input_tokens, generated_token_counts, policy, active_rows,
            partial_vals, partial_idxs, row_partial_capacity);
    }
    else
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(rocm_argmax_partial_f32_shard_local_kernel<false>),
            dim3(num_blocks, rows),
            dim3(threads),
            partial_shared_bytes,
            s,
            data, rows, local_cols, row_stride, vocab_offset,
            nullptr, nullptr, nullptr, active_rows,
            partial_vals, partial_idxs, row_partial_capacity);
    }

    const size_t finalize_shared_bytes =
        static_cast<size_t>(ARGMAX_FINALIZE_THREADS / 32) * (sizeof(float) + sizeof(int));
    hipLaunchKernelGGL(
        rocm_argmax_finalize_f32_shard_local_to_pairs_kernel,
        dim3(rows),
        dim3(ARGMAX_FINALIZE_THREADS),
        finalize_shared_bytes,
        s,
        partial_vals, partial_idxs, num_blocks, row_partial_capacity,
        active_rows, rows, out_pairs);

    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr, "ROCm shard-local argmax to pairs launch failed: %s\n",
                hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmOps_pack_shard_top2_confidence_from_partials(
    float *pairs_output,
    const float *partial_vals,
    const int *partial_idxs,
    int scan_count,
    int vocab_offset,
    int indices_are_local,
    int device_idx,
    void *stream)
{
    if (!pairs_output || !stream)
        return false;
    llaminar2::HipDeviceGuard::setDevice(device_idx);
    if (partial_idxs == nullptr && partial_vals != nullptr &&
        scan_count > 0 && indices_are_local != 0)
    {
        hipLaunchKernelGGL(
            rocm_pack_shard_top2_from_ub_kernel,
            dim3(1), dim3(512), 0, static_cast<hipStream_t>(stream),
            pairs_output, partial_vals, scan_count, vocab_offset);
    }
    else
    {
        hipLaunchKernelGGL(
            rocm_pack_shard_top2_confidence_from_partials_kernel,
            dim3(1), dim3(1), 0, static_cast<hipStream_t>(stream),
            pairs_output, partial_vals, partial_idxs,
            scan_count, vocab_offset, indices_are_local);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr, "ROCm pack shard top2 confidence launch failed: %s\n",
                hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmOps_finalize_shard_argmax_publish_mtp_chain_with_control(
    const float *gathered_pairs,
    int participants,
    float *out_value,
    int *out_index,
    int *chain_condition_token,
    int *chain_position_id,
    int chain_position_increment,
    int *generation_control,
    int draft_slot,
    int pair_stride,
    int device_idx,
    void *stream)
{
    if (!gathered_pairs || participants < 2 || !out_value || !out_index ||
        !chain_condition_token || !chain_position_id ||
        chain_position_increment <= 0 || pair_stride < 2 || !stream)
    {
        return false;
    }
    llaminar2::HipDeviceGuard::setDevice(device_idx);
    hipLaunchKernelGGL(
        rocm_finalize_shard_argmax_publish_mtp_chain_kernel,
        dim3(1), dim3(1), 0, static_cast<hipStream_t>(stream),
        gathered_pairs, participants, out_value, out_index,
        chain_condition_token, chain_position_id, chain_position_increment,
        generation_control, draft_slot, pair_stride);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr, "ROCm shard-argmax MTP chain publish launch failed: %s\n",
                hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmOps_finalize_shard_argmax_publish_mtp_chain(
    const float *gathered_pairs,
    int participants,
    float *out_value,
    int *out_index,
    int *chain_condition_token,
    int *chain_position_id,
    int chain_position_increment,
    int device_idx,
    void *stream)
{
    return rocmOps_finalize_shard_argmax_publish_mtp_chain_with_control(
        gathered_pairs, participants, out_value, out_index,
        chain_condition_token, chain_position_id, chain_position_increment,
        nullptr, 0, 2, device_idx, stream);
}

bool rocmOps_finalize_shard_argmax_rows(
    const float *gathered_pairs,
    int rows,
    int participants,
    const int *active_rows,
    float *out_values,
    int *out_indices,
    int output_stride,
    int device_idx,
    void *stream)
{
    if (!gathered_pairs || rows <= 0 || participants < 2 ||
        !out_values || !out_indices || output_stride <= 0 || !stream)
    {
        return false;
    }
    llaminar2::HipDeviceGuard::setDevice(device_idx);
    const int threads = 64;
    const int blocks = (rows + threads - 1) / threads;
    hipLaunchKernelGGL(
        rocm_finalize_shard_argmax_rows_kernel,
        dim3(blocks), dim3(threads), 0, static_cast<hipStream_t>(stream),
        gathered_pairs, rows, participants, active_rows,
        out_values, out_indices, output_stride);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr, "ROCm shard-argmax rows finalize launch failed: %s\n",
                hipGetErrorString(err));
        return false;
    }
    return true;
}

} // extern "C"

extern "C"
{

/**
 * @brief Launch argmax kernel on device (two-pass multi-block reduction)
 *
 * Finds the index and value of the maximum element in a float array.
 *
 * @param data             Device pointer to FP32 data
 * @param n                Number of elements
 * @param out_value        Device pointer to store max value (1 float)
 * @param out_index        Device pointer to store max index (1 int)
 * @param partial_vals     Device scratch for pass-1 per-block partial values
 * @param partial_idxs     Device scratch for pass-1 per-block partial indices
 * @param partial_capacity Number of entries in the partial scratch (bounds grid)
 * @param device_idx       GPU device index
 * @param stream           HIP stream (nullptr for default)
 * @return true on success
 */
bool rocmOps_argmax_f32(
    const float* data,
    int n,
    float* out_value,
    int* out_index,
    float* partial_vals,
    int* partial_idxs,
    int partial_capacity,
    int device_idx,
    void* stream)
{
    if (n <= 0 || !data || !out_value || !out_index)
        return false;

    // The partial-reduction scratch is mandatory: every production caller
    // supplies arena-owned scratch (single-device orchestrator and the
    // multi-device sampler). There is no single-block fallback — a missing
    // or undersized scratch buffer is a wiring bug, so fail loud.
    if (!partial_vals || !partial_idxs || partial_capacity < 1)
    {
        fprintf(stderr,
                "ROCm Argmax FP32: missing partial-reduction scratch "
                "(partial_vals=%p partial_idxs=%p capacity=%d)\n",
                (void *)partial_vals, (void *)partial_idxs, partial_capacity);
        return false;
    }

    llaminar2::HipDeviceGuard::setDevice(device_idx);
    hipStream_t s = static_cast<hipStream_t>(stream);

    // Two-pass multi-block reduction.
    // Size the pass-1 grid so each thread processes ~ARGMAX_ELEMS_PER_THREAD
    // elements, then clamp to the partial-buffer capacity. This spreads the
    // vocab across many blocks (and thus CUs) instead of a single block.
    const int threads = ARGMAX_REDUCE_THREADS;
    const long per_block = static_cast<long>(threads) * ARGMAX_ELEMS_PER_THREAD;
    long blocks = (static_cast<long>(n) + per_block - 1) / per_block;
    if (blocks < 1)
        blocks = 1;
    if (blocks > partial_capacity)
        blocks = partial_capacity;
    const int num_blocks = static_cast<int>(blocks);

    // Pass 1: each block reduces its slice to one partial.
    const size_t smem1 = threads * (sizeof(float) + sizeof(int));
    hipLaunchKernelGGL(
        rocm_argmax_partial_f32_kernel,
        dim3(num_blocks), dim3(threads), smem1, s,
        data, n, partial_vals, partial_idxs);

    // Pass 2: single small block reduces the partials to the final result.
    const int fthreads = ARGMAX_FINALIZE_THREADS;
    const size_t smem2 = fthreads * (sizeof(float) + sizeof(int));
    hipLaunchKernelGGL(
        rocm_argmax_finalize_f32_kernel,
        dim3(1), dim3(fthreads), smem2, s,
        partial_vals, partial_idxs, num_blocks, out_value, out_index);

    (void)hipGetLastError();  // Clear stale errors
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr, "ROCm Argmax FP32 (multi-block) launch failed: %s\n",
                hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmOps_argmax_f32_batched_rows(
    const float *data,
    int rows,
    int cols,
    int row_stride,
    float *out_values,
    int *out_indices,
    float *partial_vals,
    int *partial_idxs,
    int partial_capacity,
    int device_idx,
    void *stream,
    int output_stride)
{
    return launchROCmArgmaxF32BatchedRowsGeometry(
        data,
        rows,
        cols,
        row_stride,
        out_values,
        out_indices,
        partial_vals,
        partial_idxs,
        partial_capacity,
        device_idx,
        stream,
        output_stride,
        ARGMAX_REDUCE_THREADS,
        ARGMAX_ELEMS_PER_THREAD,
        ARGMAX_FINALIZE_THREADS,
        nullptr,
        nullptr,
        0);
}

bool rocmOps_argmax_f32_batched_rows_publish_mtp_chain_with_control(
    const float *data,
    int rows,
    int cols,
    int row_stride,
    float *out_values,
    int *out_indices,
    int *chain_condition_tokens,
    int *chain_position_ids,
    int chain_position_increment,
    float *partial_vals,
    int *partial_idxs,
    int partial_capacity,
    int device_idx,
    void *stream,
    int output_stride,
    int *generation_control,
    int draft_slot)
{
    return launchROCmArgmaxF32BatchedRowsGeometry(
        data,
        rows,
        cols,
        row_stride,
        out_values,
        out_indices,
        partial_vals,
        partial_idxs,
        partial_capacity,
        device_idx,
        stream,
        output_stride,
        ARGMAX_REDUCE_THREADS,
        ARGMAX_ELEMS_PER_THREAD,
        ARGMAX_FINALIZE_THREADS,
        chain_condition_tokens,
        chain_position_ids,
        chain_position_increment,
        generation_control,
        draft_slot);
}

bool rocmOps_argmax_f32_batched_rows_publish_mtp_chain(
    const float *data,
    int rows,
    int cols,
    int row_stride,
    float *out_values,
    int *out_indices,
    int *chain_condition_tokens,
    int *chain_position_ids,
    int chain_position_increment,
    float *partial_vals,
    int *partial_idxs,
    int partial_capacity,
    int device_idx,
    void *stream,
    int output_stride)
{
    return rocmOps_argmax_f32_batched_rows_publish_mtp_chain_with_control(
        data, rows, cols, row_stride, out_values, out_indices,
        chain_condition_tokens, chain_position_ids, chain_position_increment,
        partial_vals, partial_idxs, partial_capacity,
        device_idx, stream, output_stride, nullptr, 0);
}

/**
 * @brief Perf__ entry point for explicit HIP argmax launch geometry.
 */
bool rocmOps_argmax_f32_batched_rows_geometry(
    const float *data,
    int rows,
    int cols,
    int row_stride,
    float *out_values,
    int *out_indices,
    float *partial_vals,
    int *partial_idxs,
    int partial_capacity,
    int device_idx,
    void *stream,
    int output_stride,
    int reduce_threads,
    int elements_per_thread,
    int finalize_threads)
{
    return launchROCmArgmaxF32BatchedRowsGeometry(
        data,
        rows,
        cols,
        row_stride,
        out_values,
        out_indices,
        partial_vals,
        partial_idxs,
        partial_capacity,
        device_idx,
        stream,
        output_stride,
        reduce_threads,
        elements_per_thread,
        finalize_threads,
        nullptr,
        nullptr,
        0);
}

/**
 * @brief Perf__ entry point for producer-owned MTP-chain publication.
 *
 * This invokes the exact production template specialization while exposing only
 * launch geometry to the performance harness. Inference remains bound to one
 * stable capture-time geometry and never autotunes on the hot path.
 */
bool rocmOps_argmax_f32_batched_rows_publish_mtp_chain_geometry(
    const float *data,
    int rows,
    int cols,
    int row_stride,
    float *out_values,
    int *out_indices,
    int *chain_condition_tokens,
    int *chain_position_ids,
    int chain_position_increment,
    float *partial_vals,
    int *partial_idxs,
    int partial_capacity,
    int device_idx,
    void *stream,
    int output_stride,
    int reduce_threads,
    int elements_per_thread,
    int finalize_threads)
{
    return launchROCmArgmaxF32BatchedRowsGeometry(
        data,
        rows,
        cols,
        row_stride,
        out_values,
        out_indices,
        partial_vals,
        partial_idxs,
        partial_capacity,
        device_idx,
        stream,
        output_stride,
        reduce_threads,
        elements_per_thread,
        finalize_threads,
        chain_condition_tokens,
        chain_position_ids,
        chain_position_increment);
}

bool rocmOps_configure_mtp_greedy_penalty_policy(
    llaminar2::MTPGreedyPenaltyPolicy *controls,
    float presence_penalty,
    float frequency_penalty,
    bool first_token_already_in_history,
    int device_idx,
    void *stream, float repetition_penalty)
{
    if (!controls || !stream)
        return false;

    llaminar2::HipDeviceGuard::setDevice(device_idx);
    hipLaunchKernelGGL(
        rocm_configure_mtp_greedy_penalty_policy_kernel,
        dim3(1),
        dim3(1),
        0,
        static_cast<hipStream_t>(stream),
        controls,
        presence_penalty,
        frequency_penalty,
        first_token_already_in_history ? 1 : 0, repetition_penalty);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(
            stderr,
            "ROCm MTP greedy penalty policy launch failed: %s\n",
            hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmOps_argmax_f32_batched_rows_mtp_penalties(
    const float *data,
    int rows,
    int cols,
    int row_stride,
    const int *verifier_input_tokens,
    const int *generated_token_counts,
    const llaminar2::MTPGreedyPenaltyPolicy *policy,
    const int *active_rows,
    float *out_values,
    int *out_indices,
    float *partial_vals,
    int *partial_idxs,
    int partial_capacity,
    int device_idx,
    void *stream,
    int output_stride)
{
    if (rows <= 0 || cols <= 0 || row_stride < cols ||
        !data || !generated_token_counts ||
        !policy || !out_values || !out_indices ||
        ((verifier_input_tokens != nullptr) != (active_rows != nullptr)) ||
        (!verifier_input_tokens && rows != 1) ||
        !partial_vals || !partial_idxs || partial_capacity < rows ||
        !stream || output_stride <= 0)
    {
        return false;
    }

    llaminar2::HipDeviceGuard::setDevice(device_idx);
    const int row_partial_capacity = partial_capacity / rows;
    if (row_partial_capacity < 1)
        return false;

    const int threads = ARGMAX_REDUCE_THREADS;
    const long per_block =
        static_cast<long>(threads) * ARGMAX_ELEMS_PER_THREAD;
    long blocks =
        (static_cast<long>(cols) + per_block - 1) / per_block;
    if (blocks < 1)
        blocks = 1;
    if (blocks > row_partial_capacity)
        blocks = row_partial_capacity;
    const int num_blocks = static_cast<int>(blocks);
    const size_t shared_bytes =
        static_cast<size_t>(threads) * (sizeof(float) + sizeof(int));
    // Instantiate ordinary and verifier histories from the same arithmetic.
    // The ordinary specialization contains no branch or active-width loads.
    const auto launch = [&]<bool SpeculativeHistory>()
    {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(rocm_argmax_partial_f32_batched_rows_mtp_penalty_kernel<SpeculativeHistory>),
            dim3(num_blocks, rows),
            dim3(threads),
            shared_bytes,
            static_cast<hipStream_t>(stream),
            data,
            rows,
            cols,
            row_stride,
            verifier_input_tokens,
            generated_token_counts,
            policy,
            active_rows,
            partial_vals,
            partial_idxs,
            row_partial_capacity);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(
                rocm_argmax_finalize_f32_batched_rows_kernel<false, SpeculativeHistory>),
            dim3(rows),
            dim3(ARGMAX_FINALIZE_THREADS),
            static_cast<size_t>(ARGMAX_FINALIZE_THREADS) *
                (sizeof(float) + sizeof(int)),
            static_cast<hipStream_t>(stream),
            partial_vals,
            partial_idxs,
            num_blocks,
            row_partial_capacity,
            out_values,
            out_indices,
            output_stride,
            nullptr,
            nullptr,
            0,
            active_rows);
    };
    if (verifier_input_tokens)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(
            stderr,
            "ROCm MTP penalty-aware batched argmax launch failed: %s\n",
            hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmOps_apply_mtp_penalties_f32_rows(
    float *data,
    int rows,
    int cols,
    int row_stride,
    const int *verifier_input_tokens,
    const int *generated_token_counts,
    const llaminar2::MTPGreedyPenaltyPolicy *policy,
    const int *active_rows,
    int device_idx,
    void *stream)
{
    if (!data || rows <= 0 || cols <= 0 || row_stride < cols ||
        !generated_token_counts || !policy || !stream)
    {
        return false;
    }

    llaminar2::HipDeviceGuard::setDevice(device_idx);
    constexpr int threads = 256;
    int blocks = (cols + threads - 1) / threads;
    blocks = blocks > 1024 ? 1024 : blocks;
    if (verifier_input_tokens)
    {
        hipLaunchKernelGGL(
            rocm_apply_mtp_verifier_penalties_f32_rows_kernel,
            dim3(blocks + 1),
            dim3(threads),
            0,
            static_cast<hipStream_t>(stream),
            data,
            rows,
            cols,
            row_stride,
            verifier_input_tokens,
            generated_token_counts,
            policy,
            active_rows);
    }
    else
    {
        hipLaunchKernelGGL(
            rocm_apply_mtp_durable_penalties_f32_rows_kernel,
            dim3(blocks),
            dim3(threads),
            0,
            static_cast<hipStream_t>(stream),
            data,
            rows,
            cols,
            row_stride,
            generated_token_counts,
            policy,
            active_rows);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(
            stderr,
            "ROCm MTP penalty row transform launch failed: %s\n",
            hipGetErrorString(err));
        return false;
    }

    return true;
}

bool rocmOps_apply_mtp_branch_penalties_f32_row(
    float *data,
    int cols,
    const int *first_condition_token,
    const int *prior_draft_tokens,
    int prior_draft_count,
    const int *generated_token_counts,
    const llaminar2::MTPGreedyPenaltyPolicy *policy,
    int device_idx,
    void *stream)
{
    if (!data || cols <= 0 || !first_condition_token ||
        prior_draft_count < 0 ||
        (prior_draft_count > 0 && !prior_draft_tokens) ||
        !generated_token_counts || !policy || !stream)
    {
        return false;
    }

    llaminar2::HipDeviceGuard::setDevice(device_idx);
    constexpr int threads = 256;
    int dense_blocks = (cols + threads - 1) / threads;
    dense_blocks = dense_blocks > 1024 ? 1024 : dense_blocks;
    hipLaunchKernelGGL(
        rocm_apply_mtp_branch_penalties_f32_row_kernel,
        dim3(dense_blocks + 1),
        dim3(threads),
        0,
        static_cast<hipStream_t>(stream),
        data,
        cols,
        first_condition_token,
        prior_draft_tokens,
        prior_draft_count,
        generated_token_counts,
        policy);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(
            stderr,
            "ROCm MTP branch penalty row transform launch failed: %s\n",
            hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmOps_commit_mtp_greedy_penalty_history(
    const int *output_tokens,
    const int *output_meta,
    llaminar2::MTPGreedyPenaltyPolicy *policy,
    const int *accepted_state_counts,
    const int *stopped_flags,
    int output_token_capacity,
    int vocab_size,
    int *generated_token_counts,
    int device_idx,
    void *stream)
{
    if (!output_tokens || !output_meta || !policy ||
        !accepted_state_counts || !stopped_flags ||
        output_token_capacity <= 0 || vocab_size <= 0 ||
        !generated_token_counts || !stream)
    {
        return false;
    }

    llaminar2::HipDeviceGuard::setDevice(device_idx);
    hipLaunchKernelGGL(
        rocm_commit_mtp_greedy_penalty_history_kernel,
        dim3(1),
        dim3(1),
        0,
        static_cast<hipStream_t>(stream),
        output_tokens,
        output_meta,
        policy,
        accepted_state_counts,
        stopped_flags,
        output_token_capacity,
        vocab_size,
        generated_token_counts);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(
            stderr,
            "ROCm MTP greedy penalty history commit launch failed: %s\n",
            hipGetErrorString(err));
        return false;
    }
    return true;
}

bool rocmOps_commit_generation_token_history(
    const int *token,
    int vocab_size,
    int *generated_token_counts,
    llaminar2::MTPGreedyPenaltyPolicy *direct_output_policy,
    int device_idx,
    void *stream)
{
    if (!token || vocab_size <= 0 || !generated_token_counts || !stream)
        return false;
    llaminar2::HipDeviceGuard::setDevice(device_idx);
    hipLaunchKernelGGL(
        rocm_commit_generation_token_history_kernel,
        dim3(1), dim3(1), 0, static_cast<hipStream_t>(stream),
        token, vocab_size, generated_token_counts, direct_output_policy);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess)
    {
        fprintf(stderr,
                "ROCm generation-token history commit launch failed: %s\n",
                hipGetErrorString(err));
        return false;
    }
    return true;
}

} // extern "C"
