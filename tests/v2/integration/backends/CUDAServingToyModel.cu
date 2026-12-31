/**
 * @file CUDAServingToyModel.cu
 * @brief Kernels of the toy model. The result of a row never depends on how many rows are computed.
 */
#include "CUDAServingToyModel.h"

namespace serving_toy_model
{
namespace
{
__device__ float noise(std::uint32_t x)
{
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return static_cast<float>(static_cast<std::int32_t>(x)) * 4.656612873e-10f;
}
__global__ void project(int layer, const std::int32_t *tokens, const std::int32_t *positions, const float *before, float *Q, float *K, float *V)
{
    const int row = blockIdx.x, all = (kQueries + 2 * kKeys) * kWidth;
    const std::uint32_t token = tokens[row], position = positions[row];
    for (int i = threadIdx.x; i < all; i += blockDim.x)
    {
        float x = noise(token * 7919u + layer * 104729u + i) + 0.5f * noise(position * 31u + i + 17u);
        if (before) x += before[row * kQueries * kWidth + i % (kQueries * kWidth)];
        if (i < kQueries * kWidth) Q[row * kQueries * kWidth + i] = 2.0f * x;
        else if (i < (kQueries + kKeys) * kWidth) K[row * kKeys * kWidth + i - kQueries * kWidth] = x;
        else V[row * kKeys * kWidth + i - (kQueries + kKeys) * kWidth] = x;
    }
}
using llaminar2::serving_drafts::TracedState;
/** @return What a row does to a state: its key, correction and decay in a recurrence, its input in a convolution. */
__device__ float keyOf(std::int32_t token, int k) { return noise(static_cast<std::uint32_t>(token) * 911u + k); }
__device__ float correctionOf(std::int32_t token, int v) { return noise(static_cast<std::uint32_t>(token) * 353u + v + 7u); }
/** @return One element of a state after @p rows more tokens. */
__device__ float after(const TracedState &s, const float *state, const std::int32_t *tokens, int rows, int element)
{
    if (!s.heads)
    {
        const int channel = element / s.history, row = rows - s.history + element % s.history;
        return row >= 0 ? keyOf(tokens[row], channel) : state[(channel + 1) * s.history + row];
    }
    const int at = element % (s.key_width * s.value_width), head = element / (s.key_width * s.value_width);
    const int key = s.key_major ? at / s.value_width : at % s.key_width, value = s.key_major ? at % s.value_width : at / s.key_width;
    float x = state[element];
    for (int row = 0; row < rows; ++row) x = __fmaf_rn(keyOf(tokens[row], key + 100 * head), correctionOf(tokens[row], value + 100 * head), __fmul_rn(x, 0.8f));
    return x;
}
/** @brief One block for each request. */
__global__ void recur(TracedState s, const std::uint32_t *seats, const std::int32_t *tokens, float *outputs, int width, bool drafts)
{
    const int request = blockIdx.x, lane = threadIdx.x, lanes = blockDim.x, floats = static_cast<int>(s.floats);
    float *state = s.bank + static_cast<std::size_t>(seats[request]) * floats;
    const std::int32_t *own = tokens + request * width;
    for (int row = 0; row < width; ++row)
        for (int i = lane; i < kQueries * kWidth; i += lanes) outputs[(request * width + row) * kQueries * kWidth + i] += after(s, state, own, row + 1, i * 7 % floats);
    __syncthreads();
    if (drafts)
    {
        // The state stays. The trace says what each row would do to it.
        const int trace = llaminar2::serving_drafts::recurrenceTraceFloats(s.key_width, s.value_width);
        for (int row = 0; row < width; ++row)
        {
            float *to = const_cast<float *>(s.trace) + static_cast<std::size_t>(request * width + row) * (s.heads ? s.heads * trace : s.channels);
            if (!s.heads) for (int c = lane; c < s.channels; c += lanes) to[c] = keyOf(own[row], c);
            else for (int h = 0; h < s.heads; ++h, to += trace)
            {
                for (int k = lane; k < s.key_width; k += lanes) to[k] = keyOf(own[row], k + 100 * h);
                if (!lane) to[s.key_width] = 0.8f;
                for (int v = lane; v < s.value_width; v += lanes) to[s.key_width + 1 + v] = correctionOf(own[row], v + 100 * h);
            }
        }
        return;
    }
    // A lane has all elements of its channels, so it never reads what another one has written.
    const int group = s.heads ? 1 : s.history;
    for (int first = lane * group; first < floats; first += lanes * group)
        for (int e = first; e < first + group; ++e) state[e] = after(s, state, own, width, e);
}
__global__ void hide(const std::int32_t *tokens, const std::int32_t *positions, float *hidden)
{
    const int row = blockIdx.x, i = threadIdx.x;
    const float token = static_cast<float>(tokens[row]), place = static_cast<float>(positions[row] + 1);
    hidden[row * kHidden + i] = i == 0 ? token : i == 1 ? place : noise(static_cast<std::uint32_t>(tokens[row]) * 77u + positions[row] * 13u + i);
}
__global__ void countRows(Seen *seen, unsigned rows) { seen->decoded += rows; }
__global__ void checkPairs(Seen *seen, const float *pairs, const std::int32_t *tokens, const std::int32_t *positions, int width)
{
    const int row = blockIdx.x;
    const float *pair = pairs + row * kHidden;
    bool right = pair[1] == static_cast<float>(positions[row]); // The first token of a text has none, that is zeros.
    if (row % width) right = right && pair[0] == static_cast<float>(tokens[row - 1]);
    for (int i = 0; i < kHidden; ++i)
    {
        const float want = !positions[row] ? 0.0f : i < 2 ? pair[i] : noise(static_cast<std::uint32_t>(pair[0]) * 77u + (positions[row] - 1) * 13u + i);
        right = right && pair[i] == want;
    }
    atomicAdd(&seen->pairs, 1u);
    if (!right) atomicAdd(&seen->wrong, 1u);
}
__global__ void score(const float *outputs, int first, float *logits, int vocabulary)
{
    const int row = blockIdx.x;
    const float *x = outputs + (first + row) * kQueries * kWidth;
    for (int token = threadIdx.x; token < vocabulary; token += blockDim.x)
    {
        float sum = 0.0f;
        for (int i = 0; i < kQueries * kWidth; ++i) sum += x[i] * noise(token * 257u + i);
        logits[row * vocabulary + token] = sum;
    }
}
} // namespace
cudaError_t recordProjection(int layer, const std::int32_t *tokens, const std::int32_t *positions, const float *before, float *Q, float *K, float *V, int rows, cudaStream_t stream)
{
    project<<<rows, 128, 0, stream>>>(layer, tokens, positions, before, Q, K, V);
    return cudaGetLastError();
}
cudaError_t recordRecurrence(const TracedState &state, const std::uint32_t *seats, const std::int32_t *tokens, float *outputs, int rows, int width, bool drafts, cudaStream_t stream)
{
    recur<<<rows / width, 128, 0, stream>>>(state, seats, tokens, outputs, width, drafts);
    return cudaGetLastError();
}
cudaError_t recordHidden(const std::int32_t *tokens, const std::int32_t *positions, float *hidden, int rows, cudaStream_t stream)
{
    hide<<<rows, kHidden, 0, stream>>>(tokens, positions, hidden);
    return cudaGetLastError();
}
cudaError_t recordDecoded(Seen *seen, int rows, cudaStream_t stream)
{
    countRows<<<1, 1, 0, stream>>>(seen, static_cast<unsigned>(rows));
    return cudaGetLastError();
}
cudaError_t recordPairCheck(Seen *seen, const float *pairs, const std::int32_t *tokens, const std::int32_t *positions, int rows, int width, cudaStream_t stream)
{
    checkPairs<<<rows, 1, 0, stream>>>(seen, pairs, tokens, positions, width);
    return cudaGetLastError();
}
cudaError_t recordLogits(const float *outputs, int first, int rows, float *logits, int vocabulary, cudaStream_t stream)
{
    score<<<rows, 128, 0, stream>>>(outputs, first, logits, vocabulary);
    return cudaGetLastError();
}
namespace
{
__global__ void troubleKernel(const std::uint32_t *word, const volatile std::uint32_t *abort, float *logits)
{
    if (*word == 1u) logits[7] = 1e30f;
    if (*word == 2u && abort) for (int i = 0; i < 20000000 && !*abort; ++i) {}
}
} // namespace
cudaError_t recordTrouble(const std::uint32_t *word, const volatile std::uint32_t *abort, float *logits, cudaStream_t stream)
{
    troubleKernel<<<1, 1, 0, stream>>>(word, abort, logits);
    return cudaGetLastError();
}
} // namespace serving_toy_model
