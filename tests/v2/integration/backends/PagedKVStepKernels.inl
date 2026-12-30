/**
 * @file PagedKVStepKernels.inl
 * @brief What one block of the append and of the attention kernel does, for CUDA and HIP alike.
 */
#pragma once
#include "PagedKVFeasibility.h"

#include <cfloat>

namespace llaminar2::test::paged_kv
{
/** @brief One block writes the new rows of one page; one thread is one coordinate. */
__device__ inline void appendBlock(State &state, float *frames)
{
    const AppendTask task = state.append_tasks[blockIdx.x];
    const Record &record = state.records[task.record];
    float *page = frames + static_cast<std::size_t>(record.pages[task.page]) * kFrameFloats;
    for (int row = task.first; row < task.first + task.rows; ++row)
    {
        const int at = (row % kPageRows) * kWidth + threadIdx.x;
        page[at] = element(record.request, row, threadIdx.x);
        page[kPageRows * kWidth + at] = element(record.request, row, kWidth + threadIdx.x);
    }
    if (!threadIdx.x) atomicAdd(&state.submitted_appends, 1u);
}

/** @brief Shared memory of one attention block. */
struct AttendScratch { float products[kWidth], scale, weight; };

/** @brief One block attends for one new row over all rows up to it, in their logical order. */
__device__ inline void attendBlock(State &state, const float *frames, float *output, AttendScratch &shared)
{
    const RowTask task = state.row_tasks[blockIdx.x];
    const Record &record = state.records[task.record];
    const float query = element(record.request, task.row, 2 * kWidth + threadIdx.x);
    float sum = 0.0f, largest = -FLT_MAX, total = 0.0f;
    for (int row = 0; row <= task.row; ++row)
    {
        const float *page = frames + static_cast<std::size_t>(record.pages[row / kPageRows]) * kFrameFloats;
        const int at = (row % kPageRows) * kWidth + threadIdx.x;
        shared.products[threadIdx.x] = query * page[at];
        __syncthreads();
        if (!threadIdx.x)
        {
            float score = 0.0f;
            for (int i = 0; i < kWidth; ++i) score += shared.products[i];
            const float next = fmaxf(largest, score);
            shared.scale = expf(largest - next);
            shared.weight = expf(score - next);
            total = total * shared.scale + shared.weight;
            largest = next;
        }
        __syncthreads();
        sum = sum * shared.scale + shared.weight * page[kPageRows * kWidth + at];
        __syncthreads();
    }
    if (!threadIdx.x) { shared.scale = total; atomicAdd(&state.submitted_rows, 1u); }
    __syncthreads();
    output[static_cast<std::size_t>(task.output) * kWidth + threadIdx.x] = sum / shared.scale;
}
} // namespace llaminar2::test::paged_kv
