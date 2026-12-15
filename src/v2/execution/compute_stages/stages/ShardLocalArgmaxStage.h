/**
 * @file ShardLocalArgmaxStage.h
 * @brief Participant-local vocabulary-shard argmax packing `(value, global_token)` pairs.
 *
 * Reduces a column-parallel participant's local FP32 logits `[rows, local_vocabulary]`
 * (optionally applying serial-equivalent speculative history penalties in registers)
 * into `2` FP32 words per active row: `(best_val, __int_as_float(vocab_offset + best_local_idx))`.
 * An immediately following explicit `NativeVocabularyAllGatherStage` in `ShardArgmaxPairs`
 * mode then gathers only `8 * live_rows` bytes across TP participants instead of full logits.
 */
#pragma once

#include "../IComputeStage.h"
#include "../StageParamsBase.h"
#include "collective/NativeCollectiveRows.h"
#include "memory/BufferId.h"
#include <cstdint>
#include <string>

namespace llaminar2
{
    class IBackend;
    class ITensor;

    /** @brief Participant-local GPU vocabulary-shard argmax into compact `(val, id)` pairs. */
    class ShardLocalArgmaxStage final : public IComputeStage
    {
    public:
        struct Params
        {
            STAGE_PARAMS_COMMON_FIELDS;

            IBackend *backend = nullptr;
            ITensor *local_logits = nullptr;
            ITensor *pairs_output = nullptr; ///< Admitted FP32 bank receiving `[rows, 2]` at offset 0.
            DeviceRowRange rows = DeviceRowRange::fullyActive(1);
            int local_vocabulary = 0;
            int vocab_offset = 0;

            /// Optional speculative-history penalty bindings (all three non-null when enabled).
            const int32_t *verifier_input_tokens_device = nullptr;
            const int32_t *generated_token_counts_device = nullptr;
            const void *penalty_policy_device = nullptr;
            const int32_t *active_rows_device = nullptr;

            float *argmax_partial_values_device = nullptr;
            int32_t *argmax_partial_indices_device = nullptr;
            int argmax_partial_capacity = 0;

            BufferId input_id = BufferId::LOGITS_LOCAL;
            BufferId output_id = BufferId::LOGITS;
            std::string stage_name = "shard_local_argmax";
        };

        static_assert(StageParamsRequired<Params>);

        explicit ShardLocalArgmaxStage(Params params);

        bool execute(IDeviceContext *ctx) override;
        ComputeStageType type() const override { return ComputeStageType::SHARD_LOCAL_ARGMAX; }
        std::string name() const override { return params_.stage_name; }
        size_t estimatedFlops() const override;
        size_t estimatedMemoryBytes() const override;
        bool supportsBackend(ComputeBackendType backend) const override;
        bool isGraphCapturable() const override { return true; }
        bool isCollectiveStage() const override { return false; }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::NONE; }
        StageDumpInfo buildDumpInfoImpl() const override;
        StageBufferContract bufferContract() const override;

        const Params &params() const noexcept { return params_; }

    private:
        [[nodiscard]] bool validate() const;

        Params params_;
    };
} // namespace llaminar2
