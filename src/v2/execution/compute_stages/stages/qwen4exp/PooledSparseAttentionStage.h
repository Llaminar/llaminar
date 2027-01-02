/**
 * @file PooledSparseAttentionStage.h
 * @brief Selected attention of a CPU serving step, over the pages of its requests.
 *
 * The append stage has stored K and V of the step. For each request this stage
 * pools the raw index keys of the step into the pages, selects tokens for every
 * row, attends to them, and keeps the raw keys of the incomplete pool.
 */
#pragma once

#include "../../IComputeStage.h"
#include "../../StageParamsBase.h"
#include "kernels/attention/AttentionExecutionPolicy.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"

#include <cstddef>
#include <vector>

namespace llaminar2
{
class ActivationRotation;
class PooledKVBlockForward;

class PooledSparseAttentionStage final : public IComputeStage
{
public:
    /** @brief What the layer keeps for one request. */
    struct Request
    {
        PooledKVBlockForward *seat = nullptr;
        float *partial_keys = nullptr; ///< Raw index keys of the incomplete pool, four rows of 128.
    };
    /** @brief Rows of the requests follow each other in every tensor. */
    struct Params
    {
        STAGE_PARAMS_COMMON_FIELDS;
        std::vector<Request> requests; ///< In row order, with the same number of rows each.
        int rows = 0;                  ///< Rows of all requests.
        int section = -1;              ///< Page section with K and V of the layer; its index keys are the next one.
        int token_capacity = 0;        ///< Context of a request.
        int position_capacity = 0;     ///< Context of the model.
        int query_heads = 0;
        const TensorBase *query = nullptr;       ///< Prepared Q of every row.
        const TensorBase *index_query = nullptr; ///< Raw index query of every row; needed only by rows that rank pools.
        const TensorBase *index_keys = nullptr;  ///< Raw index key of every row.
        TensorBase *output = nullptr;
        TensorBase *prepared_query = nullptr, *scores = nullptr, *selected = nullptr, *selected_count = nullptr; ///< Scratch.
        const TensorBase *query_norm = nullptr, *key_norm = nullptr;
        float norm_epsilon = 1e-6f, rope_theta = 0.0f;
        attention::AttentionKeyCachePolicy key_policy;
        bool keeps_partial = true; ///< False for a verifier: its keys enter the incomplete pool when it settles.
        const ActivationRotation *kv_rotation = nullptr; ///< Basis of q16_1 K and V, if the graph rotates them.
    };

    /** @throws std::invalid_argument For missing operands or a geometry that the sparse kernels do not have. */
    explicit PooledSparseAttentionStage(Params params);
    bool execute(IDeviceContext *ctx) override;
    ComputeStageType type() const override { return ComputeStageType::MODEL_ATTENTION; }
    const char *stageTypeName() const override { return "QWEN4EXP_QSA_ATTENTION"; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::CPU; }
    std::string name() const override { return "PooledSparseAttention"; }
    StageDumpInfo buildDumpInfoImpl() const override;

private:
    void attend(const Request &request, std::size_t first_row, int rows) const;
    Params params_;
    qwen4exp::QwenSparsePowerFrequencies frequencies_{}; ///< Of the index keys and queries.
};
} // namespace llaminar2
