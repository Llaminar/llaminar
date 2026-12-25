/**
 * @file DeepSeekV4ROCmLowering.h
 * @brief Contract one DeepSeek-V4 layer of a resident ROCm participant into its fused programs.
 *
 * Scope is one device that owns the whole layer and every expert: no tensor
 * shard, hosted expert ticket, verifier child or drafter tape. HIP graphs
 * cannot resize a node at replay, so prefill uses the engine's retained
 * row-bucket graphs and the kernels read the live row count on the device.
 */
#pragma once

#include "DeepSeekV4DecodeIngressLowering.h"

namespace llaminar2::deepseek4
{
    /** @brief Original counted chunk of one retained ROCm prefill bucket. */
    struct ROCmPrefillRows
    {
        DeviceId device;
        DeviceRowRange rows;
        const std::int32_t *positions;

        /**
         * @brief Recognize the retained counted chunk of an ordinary ROCm prefill.
         * @return The device-owned row authority, or nothing for any other forward.
         * @throws std::invalid_argument If the published chunk does not own these stage rows.
         */
        [[nodiscard]] static std::optional<ROCmPrefillRows> from(const ForwardInput *forward, DeviceId device,
            const StageRows &stage, const std::int32_t *positions);
    };

    using ROCmResidentRows = std::variant<ExactDecodeRow, ROCmPrefillRows>;

    /**
     * @brief Row owner of an executable ROCm forward.
     *
     * The resident programs are the only production path. An executable forward
     * without its original owner is an error; it never keeps the unfused stages.
     * @return Nothing for a workspace declaration or a graph built without a forward.
     * @throws std::invalid_argument If an executable forward is neither the counted
     *         prefill chunk nor the exact decode row of ordinary inference.
     */
    [[nodiscard]] std::optional<ROCmResidentRows> requireROCmResidentRows(const ForwardInput *forward, DeviceId device,
        const StageRows &stage, const std::int32_t *positions);

    /** @brief Attention of one layer with the shortlist it reads and the window store that must follow it. */
    struct ROCmAttentionRegion
    {
        std::optional<GraphNodeRef> shortlist;
        GraphNodeRef attention, rawStore;
        GraphNodeRef grouped; ///< Only reader of the attention output; fixes its row order.
    };

    /** @brief The output projections and both residual writes that bound the post-attention region. */
    struct ROCmPostRegion
    {
        GraphNodeRef grouped, projection, attentionWrite, ffnWrite;
    };

    /**
     * @brief Replace everything before attention, including compact-state publication, with one launch.
     * @throws std::invalid_argument If a role, operand or edge is not the original one.
     */
    void lowerROCmAttentionIngress(ComputeGraph &graph, const ROCmResidentRows &rows, DecodeIngressRegion region);

    /**
     * @brief Replace shortlist, attention and window store with one prepared program.
     * @return Node that completes all three.
     */
    GraphNodeRef lowerROCmAttention(ComputeGraph &graph, const ROCmResidentRows &rows, const ROCmAttentionRegion &region);

    /** @brief Replace everything after attention, including routing and all experts, with one launch. */
    void lowerROCmPostAttention(ComputeGraph &graph, const ROCmResidentRows &rows, const ROCmPostRegion &region);

    /**
     * @brief Contract the same region of the non-executable declaration graph.
     *
     * The planner then admits the scratch of the fused program instead of the
     * scratch of the operators it retires.
     * @param rows Largest retained prefill bucket.
     */
    void declareROCmPostAttention(ComputeGraph &graph, DeviceId device, int rows, const ROCmPostRegion &region);
} // namespace llaminar2::deepseek4
