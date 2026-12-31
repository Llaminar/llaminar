/**
 * @file CUDAServingDrafts.h
 * @brief The kernels between a body of the model and the predictor.
 */
#pragma once

#include "kernels/common/ServingDraftTypes.h"
#include "kernels/common/ServingStepRules.h"

#include <cuda_runtime.h>

namespace llaminar2::cuda::serving
{
using serving_drafts::DraftBinding;

/** @brief Where a body of the predictor gets the hidden row before each of its rows. */
enum class PairSource
{
    Model, ///< Its rows follow those of the body of the model that has just run.
    Seats, ///< One row for each request, behind what it keeps or behind its last draft.
};
/** @brief Write DraftBinding::pairs. @param rows Of the body. */
cudaError_t recordPairs(const serving_step::Window *window, const DraftBinding &drafts, PairSource source, int rows, cudaStream_t stream);

/**
 * @brief Bring the rows that count to the front, behind a body with drafts of several requests. Their order stays.
 * @param rows Of that body. A piece of a prompt needs no such kernel: all its rows count.
 */
cudaError_t recordKeptRows(const serving_step::Window *window, const serving_drafts::KeptRows &kept, int rows, cudaStream_t stream);

/**
 * @brief The kernel that keeps what counts of the last body: the hidden row of each request, and the states behind its last row.
 *
 * Its grid is settleBlocks() by Window::settled.
 */
void *settleKernel();
inline constexpr int kSettleLanes = 256;
/** @return Blocks for one request. The first one copies its hidden row, the others belong to the states. */
__host__ __device__ inline std::uint32_t settleBlocks(const serving_step::Window &w, const DraftBinding &d) { return 1u + (w.settles_states ? d.blocks : 0u); }
} // namespace llaminar2::cuda::serving
