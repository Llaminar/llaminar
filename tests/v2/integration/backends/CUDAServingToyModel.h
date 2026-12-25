/**
 * @file CUDAServingToyModel.h
 * @brief A small model with real attention over the pages: hashes instead of weights.
 */
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace serving_toy_model
{
inline constexpr int kQueries = 4, kKeys = 2, kWidth = 64;
/** @brief Q, K and V of a layer from the token, its position and the output of the layer before. */
cudaError_t recordProjection(int layer, const std::int32_t *tokens, const std::int32_t *positions, const float *before, float *Q, float *K, float *V, int rows, cudaStream_t stream);
/** @brief Logits of @p rows rows from the outputs of the last layer, starting with row @p first. */
cudaError_t recordLogits(const float *outputs, int first, int rows, float *logits, int vocabulary, cudaStream_t stream);
} // namespace serving_toy_model
