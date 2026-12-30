/**
 * @file CUDAServingToyModel.h
 * @brief A small model with real attention over the pages: hashes instead of weights.
 */
#pragma once

#include "kernels/common/ServingDraftTypes.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace serving_toy_model
{
inline constexpr int kQueries = 4, kKeys = 2, kWidth = 64;
/** @brief Q, K and V of a layer from the token, its position and the output of the layer before. */
cudaError_t recordProjection(int layer, const std::int32_t *tokens, const std::int32_t *positions, const float *before, float *Q, float *K, float *V, int rows, cudaStream_t stream);
/**
 * @brief Feed each row to the recurrent state of its seat, and add that state to the row's output.
 * @param seats Seat of each request in the body. @param width Rows of each request, one after another.
 * @param drafts The state stays as it is, and its trace gets what each row does to it.
 */
cudaError_t recordRecurrence(const llaminar2::serving_drafts::TracedState &state, const std::uint32_t *seats, const std::int32_t *tokens, float *outputs, int rows, int width, bool drafts, cudaStream_t stream);
/** Floats of a hidden row. It says which token at which position it belongs to. */
inline constexpr int kHidden = 32;
/** @brief The hidden rows of a body. */
cudaError_t recordHidden(const std::int32_t *tokens, const std::int32_t *positions, float *hidden, int rows, cudaStream_t stream);
/** @brief What the predictor has seen, counted on the device. */
struct Seen
{
    unsigned decoded;   ///< Rows that bodies for several requests have computed.
    unsigned pairs;     ///< Rows that the predictor has got.
    unsigned wrong;     ///< Of them, those with another hidden row than the one before their token.
};
/** @brief Count the rows of a body for several requests. */
cudaError_t recordDecoded(Seen *seen, int rows, cudaStream_t stream);
/** @brief Compare the hidden row before each row with what the model or the predictor has left. @param width Rows of each request. */
cudaError_t recordPairCheck(Seen *seen, const float *pairs, const std::int32_t *tokens, const std::int32_t *positions, int rows, int width, cudaStream_t stream);
/** @brief Logits of @p rows rows from the outputs of the last layer, starting with row @p first. */
cudaError_t recordLogits(const float *outputs, int first, int rows, float *logits, int vocabulary, cudaStream_t stream);
/**
 * @brief Do what the word asks for: nothing at 0, make one token certain at 1, wait for the abort word of the group at 2.
 * The wait also ends by itself, so a test that fails leaves no kernel behind.
 */
cudaError_t recordTrouble(const std::uint32_t *word, const volatile std::uint32_t *abort, float *logits, cudaStream_t stream);
} // namespace serving_toy_model
