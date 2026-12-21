/**
 * @file DeepSeekV4Hyperconnection.h
 * @brief DeepSeek-V4 Sinkhorn hyper-connection read/write/expand/head helpers.
 *
 * Owned exclusively by `src/v2/models/deepseek4/` on top of neutral
 * `ParticipantGraphCore` and `StageValueBindings` (zero Qwen dependencies).
 */
#pragma once

#include "../common/ParticipantGraphCore.h"
#include "../../backends/DeviceId.h"
#include "../../execution/compute_stages/StageValueBindings.h"
#include "../../execution/compute_stages/stages/PrefillProjectionArithmetic.h"

#include <optional>
#include <string>
#include <utility>

namespace llaminar2
{
    /** @brief Semantic DeepSeek-V4 block role selecting its paired Sinkhorn mixer weights. */
    enum class DeepSeekV4ResidualBlock
    {
        Attention,
        FeedForward,
    };

    /** @brief Stable normalization frontier before optional indexed logits row selection. */
    inline constexpr char kDeepSeekV4HeadNorm[] = "final_norm";

    /** @brief Whether DeepSeek-V4 terminal head read consumes full forward rows or one selected row. */
    enum class DeepSeekV4TerminalTrunkRows
    {
        ForwardRows,
        SelectedRow,
    };

    /**
     * @brief Single-use DeepSeek-V4 Sinkhorn read capability consumed by its paired write.
     */
    class DeepSeekV4BlockRead final
    {
    public:
        DeepSeekV4BlockRead(std::string terminal, std::string prefix, DeviceId device, StageRows rows)
            : terminal_(std::move(terminal)), prefix_(std::move(prefix)), device_(device), rows_(std::move(rows)) {}
        DeepSeekV4BlockRead(DeepSeekV4BlockRead &&) noexcept = default;
        DeepSeekV4BlockRead(const DeepSeekV4BlockRead &) = delete;
        DeepSeekV4BlockRead &operator=(const DeepSeekV4BlockRead &) = delete;
        DeepSeekV4BlockRead &operator=(DeepSeekV4BlockRead &&) = delete;

        const std::string &terminal() const noexcept { return terminal_; }
        const std::string &prefix() const noexcept { return prefix_; }
        DeviceId device() const noexcept { return device_; }
        const StageRows &rows() const noexcept { return rows_; }

    private:
        std::string terminal_;
        std::string prefix_;
        DeviceId device_;
        StageRows rows_;
    };

    /** @brief Append a DeepSeek-V4 HC mix GEMM projecting flattened trunk into DSV4_HC_MIXES. */
    std::string addDeepSeekV4MixGEMM(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        const std::string &node,
        const WeightBinding *fn,
        TensorBase *trunk,
        BufferId trunk_id,
        int rows,
        DeviceId device,
        std::optional<DeviceRowRange> live_rows,
        PrefillProjectionArithmetic prefill_arithmetic = PrefillProjectionArithmetic::Ordinary);

    /** @brief Append DeepSeek-V4 Sinkhorn block read (mix GEMM + split/read/norm stage). */
    DeepSeekV4BlockRead addDeepSeekV4BlockRead(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        const std::string &prefix,
        ActivationBuffers &buffers,
        int layer_idx,
        int rows,
        DeviceId device,
        DeepSeekV4ResidualBlock block);

    /** @brief Append DeepSeek-V4 Sinkhorn trunk write consuming its paired read. */
    std::string addDeepSeekV4BlockWrite(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        DeepSeekV4BlockRead &&read,
        ActivationBuffers &buffers,
        const std::string &dependency);

    /** @brief Append DeepSeek-V4 terminal head read (pre mix + output RMSNorm) published as final_norm. */
    std::string addDeepSeekV4HeadRead(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        TensorBase *hidden,
        TensorBase *normalized_out,
        const std::string &dependency,
        int rows,
        DeviceId device,
        BufferId input_buffer_id,
        DeepSeekV4TerminalTrunkRows trunk_rows = DeepSeekV4TerminalTrunkRows::ForwardRows);

    /** @brief Expand reconstructed H-wide embedding rows into DeepSeek-V4's HC trunk (with optional vision bank). */
    std::string addDeepSeekV4EmbeddingTrunkExpansion(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        TensorBase *embedding,
        TensorBase *trunk,
        const std::string &dependency,
        int rows,
        DeviceId device,
        std::optional<IGraphBuilder::PromptEmbeddingBank> prefill_image_bank);

    /**
     * @brief Append DeepSeek-V4 terminal head read + LM-head row selection.
     *
     * On bucketed CUDA prefill, uses the typed `last_attention_retire_node` frontier
     * to verify attention retirement before borrowing retired Q scratch for the
     * single live terminal trunk row.
     */
    [[nodiscard]] ParticipantTerminalHeadInput addDeepSeekV4TerminalHeadInput(
        const ParticipantGraphCore &core,
        ComputeGraph &graph,
        const ForwardInput &input,
        const std::string &upstream,
        DeviceId device,
        const std::string &last_attention_retire_node);

} // namespace llaminar2
