/**
 * @file CUDAServingDrafts.cu
 * @brief Hidden rows for the predictor, and the recurrent state behind the drafts that count.
 */
#include "kernels/cuda/serving/CUDAServingDrafts.h"

namespace llaminar2::cuda::serving
{
namespace
{
using serving_drafts::kStateElements;
using serving_drafts::TracedState;

/** @brief One block for each row. */
__global__ void pairKernel(const serving_step::Window *window, DraftBinding d, PairSource source)
{
    const std::uint32_t row = blockIdx.x;
    if (row >= window->rows) return;
    const float *from;
    if (source == PairSource::Seats) from = (window->turn ? d.drafted : d.pending) + static_cast<std::uint64_t>(window->owner[row]) * d.width;
    else if (row % window->width) from = d.hidden + static_cast<std::uint64_t>(row - 1u) * d.width;
    else from = d.pending + static_cast<std::uint64_t>(window->owner[row / window->width]) * d.width;
    float *to = d.pairs + static_cast<std::uint64_t>(row) * d.width;
    for (std::uint32_t i = threadIdx.x; i < d.width; i += blockDim.x) to[i] = from[i];
}

/** @brief The rows of a request that count change a part of its recurrence, in their order and with the arithmetic of a single token. */
__device__ __forceinline__ void applyRecurrence(const TracedState &s, float *state, std::uint64_t first_row, std::uint32_t rows, std::uint32_t block)
{
    const int floats = serving_drafts::recurrenceTraceFloats(s.key_width, s.value_width);
    const std::uint64_t matrix = static_cast<std::uint64_t>(s.key_width) * s.value_width, first = block * kStateElements;
    for (std::uint64_t at = first + threadIdx.x; at < first + kStateElements && at < s.floats; at += blockDim.x)
    {
        const std::uint32_t head = static_cast<std::uint32_t>(at / matrix), element = static_cast<std::uint32_t>(at % matrix);
        const std::uint32_t key = s.key_major ? element / s.value_width : element % s.key_width, value = s.key_major ? element % s.value_width : element / s.key_width;
        const float *trace = s.trace + (first_row * s.heads + head) * floats;
        float x = state[at];
        for (std::uint32_t row = 0; row < rows; ++row, trace += static_cast<std::uint64_t>(s.heads) * floats)
            x = __fmaf_rn(trace[key], trace[s.key_width + 1 + value], __fmul_rn(x, trace[s.key_width]));
        state[at] = x;
    }
}
/** @brief A convolution remembers the last inputs of each channel, the oldest one first. */
__device__ __forceinline__ void applyConvolution(const TracedState &s, float *state, std::uint64_t first_row, std::uint32_t rows, std::uint32_t block)
{
    const std::uint32_t of_block = static_cast<std::uint32_t>(kStateElements) / s.history;
    for (std::uint32_t channel = block * of_block + threadIdx.x; channel < (block + 1u) * of_block && channel < static_cast<std::uint32_t>(s.channels); channel += blockDim.x)
    {
        float *inputs = state + static_cast<std::uint64_t>(channel) * s.history;
        for (int i = 0; i < s.history; ++i)
        {
            const int row = static_cast<int>(rows) - s.history + i; // Reads only places that are behind the one it writes.
            inputs[i] = row >= 0 ? s.trace[(first_row + row) * s.channels + channel] : inputs[s.history + row];
        }
    }
}

/** @brief Rolling row-major history [history, channels] (e.g. PLE token & conv histories), bit-exact 32-bit copy, 0-stack. */
__device__ __forceinline__ void applyRowHistory(const TracedState &s, float *state, std::uint64_t first_row, std::uint32_t rows, std::uint32_t block)
{
    if (!rows) return;
    const std::uint32_t of_block = static_cast<std::uint32_t>(kStateElements) / static_cast<std::uint32_t>(s.history);
    auto *dst = reinterpret_cast<std::uint32_t *>(state);
    const auto *src = reinterpret_cast<const std::uint32_t *>(s.trace);
    const std::uint64_t channels = static_cast<std::uint64_t>(s.channels);
    for (std::uint32_t channel = block * of_block + threadIdx.x;
         channel < (block + 1u) * of_block && channel < static_cast<std::uint32_t>(s.channels);
         channel += blockDim.x)
    {
        for (int i = 0; i < s.history; ++i)
        {
            const int src_row = static_cast<int>(rows) - s.history + i; // With rows >= 1, s.history + src_row = i + rows > i.
            dst[static_cast<std::uint64_t>(i) * channels + channel] = src_row >= 0
                ? src[(first_row + static_cast<std::uint64_t>(src_row)) * channels + channel]
                : dst[static_cast<std::uint64_t>(s.history + src_row) * channels + channel];
        }
    }
}

/** @brief Modular group tail [history, channels] (e.g. QSA incomplete pool raw keys), zeroing trailing slots, 0-stack. */
__device__ __forceinline__ void applyGroupedRowHistory(const TracedState &s, float *state, std::uint64_t first_row, std::uint32_t rows,
    std::uint32_t first_position, std::uint32_t block)
{
    if (!rows) return;
    const std::uint32_t of_block = static_cast<std::uint32_t>(kStateElements) / static_cast<std::uint32_t>(s.history);
    auto *dst = reinterpret_cast<std::uint32_t *>(state);
    const auto *src = reinterpret_cast<const std::uint32_t *>(s.trace);
    const std::uint64_t channels = static_cast<std::uint64_t>(s.channels);
    const int old_count = static_cast<int>(first_position % static_cast<std::uint32_t>(s.history));
    const int total = old_count + static_cast<int>(rows);
    const int keep_from = (total / s.history) * s.history;
    const int new_count = total - keep_from;
    for (std::uint32_t channel = block * of_block + threadIdx.x;
         channel < (block + 1u) * of_block && channel < static_cast<std::uint32_t>(s.channels);
         channel += blockDim.x)
    {
        for (int i = 0; i < s.history; ++i)
        {
            if (i < new_count)
            {
                const int idx = keep_from + i;
                if (idx >= old_count)
                    dst[static_cast<std::uint64_t>(i) * channels + channel] =
                        src[(first_row + static_cast<std::uint64_t>(idx - old_count)) * channels + channel];
            }
            else
            {
                dst[static_cast<std::uint64_t>(i) * channels + channel] = 0u;
            }
        }
    }
}

constexpr int kKeptLanes = 256;
__global__ void keepRowsKernel(const serving_step::Window *window, serving_drafts::KeptRows k, int rows)
{
    const std::uint32_t column = blockIdx.x * blockDim.x + threadIdx.x;
    const bool lists = column == 0u;
    std::uint32_t to = 0u;
    for (std::uint32_t request = 0; request < window->settled; ++request)
    {
        const std::uint32_t last = window->settle_row[request];
        const std::uint32_t first = window->settle_end[request] ? window->settle_first[request] : (last - last % window->settle_width);
        if (last >= static_cast<std::uint32_t>(rows) || first > last) __trap();
        for (std::uint32_t row = first; row <= last; ++row, ++to)
        {
            // The place is never behind the row itself, and each thread goes through its column in order.
            if (column < k.width && to != row) k.features[static_cast<std::uint64_t>(to) * k.width + column] = k.features[static_cast<std::uint64_t>(row) * k.width + column];
            if (!lists) continue;
            k.positions[to] = static_cast<std::int32_t>(window->position[row]);
            k.seats[to] = window->settle_seat[request];
        }
    }
    if (lists) *k.count = static_cast<std::int32_t>(to);
}

__global__ void applySettledRows(const serving_step::Window *window, DraftBinding d)
{
    const std::uint32_t request = blockIdx.y, seat = window->settle_seat[request], last = window->settle_row[request];
    if (!blockIdx.x)
    {
        const float *from = (window->settles_drafts ? d.predicted : d.hidden) + static_cast<std::uint64_t>(last) * d.width;
        float *to = (window->settles_drafts ? d.drafted : d.pending) + static_cast<std::uint64_t>(seat) * d.width;
        for (std::uint32_t i = threadIdx.x; i < d.width; i += blockDim.x) to[i] = from[i];
        return;
    }
    const std::uint32_t block = blockIdx.x - 1u;
    const std::uint32_t first_row = window->settle_end[request] ? window->settle_first[request] : (last - last % window->settle_width);
    std::uint32_t low = 0u, high = d.state_count; // The state with the last first block that is not above this one.
    while (high - low > 1u)
    {
        const std::uint32_t middle = (low + high) / 2u;
        if (d.states[middle].first_block <= block) low = middle; else high = middle;
    }
    const TracedState &s = d.states[low];
    float *state = s.bank + static_cast<std::uint64_t>(seat) * s.floats;
    const std::uint32_t count = last - first_row + 1u;
    const std::uint32_t rel_block = block - s.first_block;
    if (s.kind == serving_drafts::TracedStateKind::Recurrence || s.heads > 0)
        applyRecurrence(s, state, first_row, count, rel_block);
    else if (s.kind == serving_drafts::TracedStateKind::RowHistory)
        applyRowHistory(s, state, first_row, count, rel_block);
    else if (s.kind == serving_drafts::TracedStateKind::GroupedRowHistory)
        applyGroupedRowHistory(s, state, first_row, count, window->position[first_row], rel_block);
    else
        applyConvolution(s, state, first_row, count, rel_block);
}
} // namespace

void *settleKernel() { return reinterpret_cast<void *>(applySettledRows); }
cudaError_t recordPairs(const serving_step::Window *window, const DraftBinding &drafts, PairSource source, int rows, cudaStream_t stream)
{
    if (!window || !drafts.pairs || !drafts.pending || !drafts.width || (source == PairSource::Model ? !drafts.hidden : !drafts.drafted) || rows <= 0 || !stream)
        return cudaErrorInvalidValue;
    pairKernel<<<rows, 256, 0, stream>>>(window, drafts, source);
    return cudaGetLastError();
}
cudaError_t recordKeptRows(const serving_step::Window *window, const serving_drafts::KeptRows &kept, int rows, cudaStream_t stream)
{
    if (!window || !kept.features || !kept.width || !kept.count || !kept.positions || !kept.seats || rows <= 0 || static_cast<std::uint32_t>(rows) > kept.most_rows || !stream)
        return cudaErrorInvalidValue;
    keepRowsKernel<<<(kept.width + kKeptLanes - 1u) / kKeptLanes, kKeptLanes, 0, stream>>>(window, kept, rows);
    return cudaGetLastError();
}
} // namespace llaminar2::cuda::serving
