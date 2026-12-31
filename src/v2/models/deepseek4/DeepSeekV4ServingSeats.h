/**
 * @file DeepSeekV4ServingSeats.h
 * @brief The state of one DeepSeek-V4 layer in the memory of a serving session on a GPU.
 */
#pragma once

#include "kernels/common/PagedBodyRecorder.h"
#include "kernels/deepseek4/DeepSeekV4PagedEntries.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"

namespace llaminar2
{
/**
 * @brief Find raw window, carry and pages of a layer in what a body is captured with.
 * @param model The geometry whose servingState() the session was built from.
 * @param body Binding of a body with one row for each request, so its seat list has the seat of each row.
 * @throws std::invalid_argument if the session holds another state than the model declares.
 */
[[nodiscard]] deepseek4::PreAttentionSeats deepSeekV4ServingSeats(const DeepSeekV4MemoryGeometry &model, const PagedBodyBinding &body, int layer);
} // namespace llaminar2
