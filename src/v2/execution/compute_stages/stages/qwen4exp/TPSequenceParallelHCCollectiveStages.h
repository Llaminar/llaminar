/**
 * @file TPSequenceParallelHCCollectiveStages.h
 * @brief Graph-capturable row-sharded PeerPush collective stages for QFN Sequence-Parallel HyperConnections.
 *
 * Implements the three symmetric, capture-safe, live-only collective primitives
 * that bound the row-sharded persistent SP-HC megakernel across TP ranks:
 *   1. @ref PeerPushReduceScatterRowsStage: rank-ordered ReduceScatter (FP32 or FP16 wire)
 *      producing each rank's contiguous `[M_local, H]` slice of `block_out`.
 *   2. @ref PeerPushAllGatherRowsFP32Stage: bit-exact FP32 AllGather reconstructing
 *      contiguous `[L, cols]` (`mixed_out` or terminal `HIDDEN_STATE`) with zero repack.
 *   3. @ref PeerPushBroadcastLastRowFP32Stage: dynamic-owner broadcast of global row `(L - 1)`
 *      for both trunk (`4H`) and injection gates (`4`) at the trimmed `--no-mtp` terminal exit.
 */
#pragma once

#include "collective/ILocalTPContext.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/StageParamsBase.h"
#include "memory/BufferId.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace llaminar2
{
    /** @brief Rank-ordered row-sharded PeerPush ReduceScatter (FP32 or FP32ViaFP16). */
    class PeerPushReduceScatterRowsStage final : public IComputeStage
    {
    public:
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;

            ILocalTPContext *tp_ctx = nullptr;
            int participant_device_index = -1;
            TensorBase *input = nullptr;
            std::optional<BufferId> input_buffer_id;
            TensorBase *output = nullptr;
            std::optional<BufferId> output_buffer_id;
            std::size_t output_byte_offset = 0u;
            std::size_t rows = 0u;
            std::size_t columns = 0u;
            const std::int32_t *live_rows_device = nullptr;
            bool via_fp16 = false;
            std::string stage_name;
        };

        explicit PeerPushReduceScatterRowsStage(Params params);
        ~PeerPushReduceScatterRowsStage() override = default;

        bool execute(IDeviceContext *ctx) override;
        ComputeStageType type() const override { return ComputeStageType::ALLREDUCE; }
        std::string name() const override
        {
            return params_.stage_name.empty() ? "peer_push_reduce_scatter_rows" : params_.stage_name;
        }
        bool requiresAllreduce() const override { return true; }
        bool isCollectiveStage() const override { return true; }
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override;
        bool supportsPaddedPrefillGraphCapturePreflight() const override { return isGraphCapturable(); }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return isGraphCapturable(); }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }
        StageBufferRequirements getBufferRequirements() const override;
        StageBufferContract bufferContract() const override;
        StageDumpInfo buildDumpInfoImpl() const override;
        std::uint64_t graphCaptureVariantSignature() const override;

        [[nodiscard]] const Params &params() const noexcept { return params_; }

    private:
        Params params_;
    };

    /** @brief Contiguous bit-exact FP32 row-sharded PeerPush AllGather stage. */
    class PeerPushAllGatherRowsFP32Stage final : public IComputeStage
    {
    public:
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;

            ILocalTPContext *tp_ctx = nullptr;
            int participant_device_index = -1;
            TensorBase *input = nullptr;
            std::optional<BufferId> input_buffer_id;
            std::size_t input_byte_offset = 0u;
            TensorBase *output = nullptr;
            std::optional<BufferId> output_buffer_id;
            std::size_t rows = 0u;
            std::size_t columns = 0u;
            const std::int32_t *live_rows_device = nullptr;
            std::string stage_name;
        };

        explicit PeerPushAllGatherRowsFP32Stage(Params params);
        ~PeerPushAllGatherRowsFP32Stage() override = default;

        bool execute(IDeviceContext *ctx) override;
        ComputeStageType type() const override { return ComputeStageType::ALLGATHER; }
        std::string name() const override
        {
            return params_.stage_name.empty() ? "peer_push_allgather_rows_fp32" : params_.stage_name;
        }
        bool requiresAllreduce() const override { return true; }
        bool isCollectiveStage() const override { return true; }
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override;
        bool supportsPaddedPrefillGraphCapturePreflight() const override { return isGraphCapturable(); }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return isGraphCapturable(); }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }
        StageBufferRequirements getBufferRequirements() const override;
        StageBufferContract bufferContract() const override;
        StageDumpInfo buildDumpInfoImpl() const override;
        std::uint64_t graphCaptureVariantSignature() const override;

        [[nodiscard]] const Params &params() const noexcept { return params_; }

    private:
        Params params_;
    };

    /** @brief Dynamic-owner PeerPush broadcast of global row `(L - 1)` for trimmed terminal exit. */
    class PeerPushBroadcastLastRowFP32Stage final : public IComputeStage
    {
    public:
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;

            ILocalTPContext *tp_ctx = nullptr;
            int participant_device_index = -1;
            TensorBase *trunk_shard = nullptr;
            std::optional<BufferId> trunk_shard_buffer_id;
            TensorBase *trunk_row0 = nullptr;
            std::optional<BufferId> trunk_row0_buffer_id;
            std::size_t trunk_cols = 0u;
            TensorBase *gates_shard = nullptr;
            std::optional<BufferId> gates_shard_buffer_id;
            TensorBase *gates_row0 = nullptr;
            std::optional<BufferId> gates_row0_buffer_id;
            std::size_t gate_cols = 0u;
            std::size_t rows = 0u;
            const std::int32_t *live_rows_device = nullptr;
            std::string stage_name;
        };

        explicit PeerPushBroadcastLastRowFP32Stage(Params params);
        ~PeerPushBroadcastLastRowFP32Stage() override = default;

        bool execute(IDeviceContext *ctx) override;
        ComputeStageType type() const override { return ComputeStageType::ROOTED_COLLECTIVE; }
        std::string name() const override
        {
            return params_.stage_name.empty() ? "peer_push_broadcast_last_row_fp32" : params_.stage_name;
        }
        bool requiresAllreduce() const override { return true; }
        bool isCollectiveStage() const override { return true; }
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override;
        bool supportsPaddedPrefillGraphCapturePreflight() const override { return isGraphCapturable(); }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return isGraphCapturable(); }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::OUTPUT; }
        StageBufferRequirements getBufferRequirements() const override;
        StageBufferContract bufferContract() const override;
        StageDumpInfo buildDumpInfoImpl() const override;
        std::uint64_t graphCaptureVariantSignature() const override;

        [[nodiscard]] const Params &params() const noexcept { return params_; }

    private:
        Params params_;
    };
} // namespace llaminar2
