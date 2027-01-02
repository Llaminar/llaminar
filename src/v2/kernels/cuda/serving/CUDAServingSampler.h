/**
 * @file CUDAServingSampler.h
 * @brief Draw one token for each row of a captured body, with the settings of the request in that row.
 *
 * The law is the one of the host sampler: repetition, presence, frequency and DRY penalties, temperature,
 * top-k, top-p, then one draw over the remaining tokens in the order of their probability. The random number depends
 * only on the seed of the request and on its position, and no result depends on another row.
 */
#pragma once

#include "kernels/common/ServingWindowTypes.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace llaminar2::cuda::serving
{
using serving_window::kSampledCandidates;
using serving_window::kSampledTokens;
using serving_window::sampledShards;
using serving_window::SamplerBinding;
using serving_window::SamplerScratch;
using serving_window::SeatSampling;

/** @brief Record the two kernels for exactly @p rows rows. */
cudaError_t recordSampler(const SamplerBinding &binding, int rows, cudaStream_t stream);
/** @brief Record the two kernels with device-sized grids matching @c window->rows (1..max_rows), zero idle blocks. */
cudaError_t recordCountedSampler(const SamplerBinding &binding, const serving_step::Window *window, int max_rows, cudaStream_t stream);
/** @brief Copy 1-row compact argmax token id from pairs[1] (__float_as_int) into sampled[0]. */
cudaError_t recordCompactArgmax(const float *pairs, std::int32_t *sampled, cudaStream_t stream);
} // namespace llaminar2::cuda::serving
