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
__global__ void recur(float *bank, int floats, const std::uint32_t *seats, const std::int32_t *tokens, float *outputs, int rows, bool piece)
{
    // The rows of a piece are one history, so one block goes through them in order.
    for (int row = piece ? 0 : blockIdx.x; row < (piece ? rows : static_cast<int>(blockIdx.x) + 1); ++row)
    {
        float *state = bank + static_cast<std::size_t>(seats[piece ? 0 : row]) * floats;
        for (int i = threadIdx.x; i < floats; i += blockDim.x) state[i] = 0.8f * state[i] + noise(static_cast<std::uint32_t>(tokens[row]) * 911u + i);
        __syncthreads();
        for (int i = threadIdx.x; i < kQueries * kWidth; i += blockDim.x) outputs[row * kQueries * kWidth + i] += state[i * 7 % floats];
        __syncthreads();
    }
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
cudaError_t recordRecurrence(float *bank, int floats, const std::uint32_t *seats, const std::int32_t *tokens, float *outputs, int rows, bool piece, cudaStream_t stream)
{
    recur<<<piece ? 1 : rows, 128, 0, stream>>>(bank, floats, seats, tokens, outputs, rows, piece);
    return cudaGetLastError();
}
cudaError_t recordLogits(const float *outputs, int first, int rows, float *logits, int vocabulary, cudaStream_t stream)
{
    score<<<rows, 128, 0, stream>>>(outputs, first, logits, vocabulary);
    return cudaGetLastError();
}
} // namespace serving_toy_model
