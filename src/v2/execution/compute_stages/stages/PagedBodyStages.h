/**
 * @file PagedBodyStages.h
 * @brief Append and attention of one GPU layer in a captured serving body.
 *
 * Both stages only record launches. Requests, seats and positions are device data of the body, so neither stage
 * has parameters that change between steps, and a replay needs no preparation on the host.
 */
#pragma once

#include "../IComputeStage.h"
#include "../StageParamsBase.h"
#include "../../../memory/BufferId.h"

#include <optional>

namespace llaminar2
{
class IPagedBodyRecorder;

/** @brief Write the projected rows of a layer into the pages of their requests. */
class PagedBodyAppendStage final : public IComputeStage
{
public:
    struct Params
    {
        STAGE_PARAMS_COMMON_FIELDS;
        IPagedBodyRecorder *body = nullptr; ///< Owned by the runner; it outlives the capture.
        int layer = -1;                     ///< Attention layer in page section order.
        const ITensor *K = nullptr;         ///< FP32 rows x KV heads x width, as the ring append takes them.
        const ITensor *V = nullptr;
        std::optional<BufferId> k_buffer_id, v_buffer_id;
    };
    explicit PagedBodyAppendStage(Params params);
    bool execute(IDeviceContext *ctx) override;
    ComputeStageType type() const override { return ComputeStageType::KV_CACHE_APPEND; }
    bool supportsBackend(ComputeBackendType backend) const override;
    std::string name() const override { return "PagedBodyAppend"; }
    StageBufferContract bufferContract() const override;
    StageDumpInfo buildDumpInfoImpl() const override;

private:
    Params params_;
};

/** @brief Attention of a layer over the pages that its append completed. */
class PagedBodyAttentionStage final : public IComputeStage
{
public:
    struct Params
    {
        STAGE_PARAMS_COMMON_FIELDS;
        IPagedBodyRecorder *body = nullptr;
        int layer = -1;
        const ITensor *Q = nullptr; ///< FP32 rows x query heads x width, position encoded.
        ITensor *output = nullptr;
        std::optional<BufferId> q_buffer_id, output_buffer_id;
    };
    explicit PagedBodyAttentionStage(Params params);
    bool execute(IDeviceContext *ctx) override;
    ComputeStageType type() const override { return ComputeStageType::ATTENTION_COMPUTE; }
    bool supportsBackend(ComputeBackendType backend) const override;
    std::string name() const override { return "PagedBodyAttention"; }
    StageBufferContract bufferContract() const override;
    StageDumpInfo buildDumpInfoImpl() const override;

private:
    Params params_;
};
} // namespace llaminar2
