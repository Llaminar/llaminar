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

#include <cuda_runtime.h>

namespace llaminar2::cuda::serving
{
using serving_window::BodyInput;
using serving_window::CopiedSection;
using serving_window::LogitRecord;
using serving_window::RepeatBinding;
using serving_window::ReportBinding;
using serving_window::StateSpan;
using serving_window::WindowBinding;
using serving_window::WindowOrder;
using serving_window::WindowReport;

/** @brief Diagnostic: keep the logits of the rows that decide an output. Runs behind the sampler of a body with @p rows outputs. */
cudaError_t recordLogitRecord(const WindowBinding &binding, const LogitRecord &record, const float *logits, const std::uint32_t *fed, int rows, cudaStream_t stream);
/** @brief Apply the commands and open the window. Runs once, before the loop. */
cudaError_t recordOpenWindow(const WindowBinding &binding, cudaStream_t stream);
/** @brief Plan or continue a step, name its body, and copy the shared pages that the step will write. */
cudaError_t recordNextBody(const WindowBinding &binding, cudaStream_t stream);
/**
 * @brief Record the first kernel of a body: its tokens, positions and attention work from the window.
 * @param rows Rows the body is captured for. @param piece Whether they belong to one request.
 */
cudaError_t recordBodyInput(const WindowBinding &binding, const BodyInput &input, int rows, bool piece, cudaStream_t stream);
/** @brief Take the tokens of the body and commit the step after its last one. */
cudaError_t recordAfterBody(const WindowBinding &binding, cudaStream_t stream);
/** @brief Fill the report. Runs once, after the loop. */
cudaError_t recordCloseWindow(const WindowBinding &binding, const ReportBinding &report, int seats, cudaStream_t stream);
/**
 * @brief Empty the penalties of a seat and enter the tokens of its new request. Runs between two windows, before the admission.
 * @param known Prompt and outputs of the request so far; a new one has no outputs.
 */
cudaError_t resetSeatPenalties(const WindowBinding &binding, std::int32_t *history, const std::int32_t *tokens, int vocabulary, int seat,
                               int prompt_tokens, int known, cudaStream_t stream);
} // namespace llaminar2::cuda::serving
