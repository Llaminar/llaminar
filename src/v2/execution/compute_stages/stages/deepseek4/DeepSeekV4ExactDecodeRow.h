/**
 * @file DeepSeekV4ExactDecodeRow.h
 * @brief Bind DeepSeek-V4 fixed decode programs to the original arena position owner.
 *
 * Capacity one is not evidence that a row is live. Only ordinary CUDA decode
 * with the original immutable position-snapshot binding admits the fixed
 * work schedule. This certificate borrows no host execution state.
 */
#pragma once

#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "execution/local_execution/graph/IGraphBuilder.h"

#include <optional>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    /** @brief Immutable fixed-row program admission, shared by compute and explicit state publication. */
    class ExactDecodeRow final
    {
    public:
        /**
         * @brief Recognize the original retained fixed-row execution context.
         * @param forward Current immutable forward declaration, or absent for a standalone graph description.
         * @param device Participant owning the position and arithmetic operands.
         * @param rows The original typed row authority for this layer.
         * @param position Position consumed by this layer, not a window or carry cursor.
         * @return Certified ordinary CUDA decode row or no fixed program for a different execution context.
         * @throws std::invalid_argument If a published snapshot is foreign to this participant or row.
         */
        [[nodiscard]] static std::optional<ExactDecodeRow> from(const ForwardInput *forward, DeviceId device,
            const Qwen4ExpStageRows &rows, const std::int32_t *position)
        {
            if (!forward || !device.is_cuda() || forward->execution_phase != ForwardExecutionPhase::Decode ||
                forward->execution_role != ForwardExecutionRole::MainInference ||
                !executableForwardSubmissionIntent(forward->graph_submission_intent) || !forward->device_decode_position)
                return std::nullopt;
            const auto &snapshot = *forward->device_decode_position;
            if (!snapshot.valid() || snapshot.position != position || forward->position_ids_device != position ||
                forward->position_ids || forward->position_policy != ForwardPositionPolicy::ExplicitRows ||
                forward->device != device || forward->batch_size != 1 || forward->seq_len != 1 ||
                rows.capacity != 1 || rows.liveRows)
                throw std::invalid_argument("DeepSeek-V4 fixed decode requires the original position snapshot and exact row");
            return ExactDecodeRow(device, snapshot);
        }
        /** @return Owner of the captured fixed-row arithmetic. */
        [[nodiscard]] DeviceId device() const noexcept { return device_; }
        /** @return Complete address identity, not the live token count or current position value. */
        [[nodiscard]] const DeviceDecodePositionBinding &snapshot() const noexcept { return snapshot_; }
    private:
        /** @brief Only the original forward materializer can authorize this fixed row. */
        ExactDecodeRow(DeviceId device, DeviceDecodePositionBinding snapshot) : device_(device), snapshot_(snapshot) {}
        DeviceId device_;
        DeviceDecodePositionBinding snapshot_;
    };
} // namespace llaminar2::deepseek4
