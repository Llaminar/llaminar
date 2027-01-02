/**
 * @file CUDAServingWindow.h
 * @brief Record the kernels around the bodies of a captured serving window.
 *
 * A window is one launch: open, then a loop of { next, the named body, after }. The rules are in
 * ServingStepRules.h. All state is on the device; the host writes commands before the launch and reads the
 * seats after it.
 */
#pragma once

#include "kernels/common/ServingWindowTypes.h"
#include "kernels/cuda/serving/CUDAServingDrafts.h"

#include <cuda_runtime.h>

namespace llaminar2::cuda::serving
{
using serving_window::BodyInput;
using serving_window::CopiedSection;
using serving_window::LogitRecord;
using serving_window::RepeatBinding;
using serving_window::ReportBinding;
using serving_window::StagingBinding;
using serving_window::StateSpan;
using serving_window::WindowBinding;
using serving_window::WindowOrder;
using serving_window::WindowReport;

/**
 * @brief The body of a loading step: copy the staged pages into the frames of their request, and the state behind the last one.
 * @param fed BodyInput::fed. A sampler over StagingBinding::logits goes behind this.
 */
cudaError_t recordLoad(const WindowBinding &binding, const StagingBinding &staging, std::uint32_t *fed, cudaStream_t stream);
/** @brief Between two windows: copy rows of a request, from the start of a page on, into @p pages, whose sections lie as in frames. */
cudaError_t collectRows(const WindowBinding &binding, std::uint32_t seat, std::uint32_t first_page, std::uint32_t rows, std::uint32_t page_rows, std::uint8_t *pages, cudaStream_t stream);
/** @brief Before recordAfterBody(): keep the logits behind the last token of a prompt, one row for each seat. */
cudaError_t recordPromptLogits(const WindowBinding &binding, float *of_seats, cudaStream_t stream);
/** @brief The recurrent state that was saved behind the last full page of a prompt. @p tokens gets the place, or zero if it is gone. */
cudaError_t collectCheckpoint(const WindowBinding &binding, std::uint32_t seat, std::uint8_t *image, std::uint32_t *tokens, cudaStream_t stream);
/** @brief The same for its recurrent state. */
cudaError_t collectState(const WindowBinding &binding, std::uint32_t seat, std::uint8_t *image, cudaStream_t stream);
/** @brief Diagnostic: keep the logits of the rows that decide an output. Runs behind the sampler of a body with @p rows outputs (or live window->rows when @p counted). */
cudaError_t recordLogitRecord(const WindowBinding &binding, const LogitRecord &record, const float *logits, const std::uint32_t *fed, int rows, cudaStream_t stream, bool counted = false);
/** @brief Apply the commands and open the window. Runs once, before the loop. */
cudaError_t recordOpenWindow(const WindowBinding &binding, cudaStream_t stream);
/** @brief Plan or continue a step, name its body, and copy the shared pages that the step will write. */
cudaError_t recordNextBody(const WindowBinding &binding, cudaStream_t stream);
/**
 * @brief For a card in a group, instead of recordNextBody(): plan the turn and write its digest.
 *
 * The caller records the exchange of serving_group::Words::digest into serving_group::Binding::seen behind this.
 */
cudaError_t recordProposedBody(const WindowBinding &binding, cudaStream_t stream);
/** @brief Behind that exchange: let the body run on all cards, or end the window on all of them. */
cudaError_t recordAgreedBody(const WindowBinding &binding, cudaStream_t stream);
/**
 * @brief Record the first kernel of a body: its tokens, positions and attention work from the window.
 * @param rows Rows the body is captured for (capacity when @p piece or @p counted is true).
 * @param piece Whether they belong to one prompt chunk.
 * @param counted Whether a decode body reads its live row count from @c window.rows on device.
 */
cudaError_t recordBodyInput(const WindowBinding &binding, const BodyInput &input, int rows, bool piece, const float *logits, cudaStream_t stream, bool counted = false);
/** @brief Take the tokens of the body and commit the step after its last one. */
cudaError_t recordAfterBody(const WindowBinding &binding, cudaStream_t stream);
/** @brief The same with a predictor: also keep what counts of a body, and the state of a seat then includes its hidden row. */
cudaError_t recordAfterBody(const WindowBinding &binding, const DraftBinding &drafts, cudaStream_t stream);
/** @brief Fill the report. Runs once, after the loop. */
cudaError_t recordCloseWindow(const WindowBinding &binding, const ReportBinding &report, int seats, cudaStream_t stream);
/**
 * @brief Empty the penalties of a seat and enter the tokens of its new request. Runs between two windows, before the admission.
 * @param known Prompt and outputs of the request so far; a new one has no outputs.
 */
cudaError_t resetSeatPenalties(const WindowBinding &binding, std::int32_t *history, const std::int32_t *tokens, int vocabulary, int seat,
                               int prompt_tokens, int known, cudaStream_t stream);
} // namespace llaminar2::cuda::serving
