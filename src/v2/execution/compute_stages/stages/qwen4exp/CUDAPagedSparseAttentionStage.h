/**
 * @file CUDAPagedSparseAttentionStage.h
 * @brief Paged CUDA Qwen sparse attention stage inside a captured GPU serving body.
 */
#pragma once

#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/StageParamsBase.h"
#include "memory/BufferId.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"

#include <cstddef>
#include <cstdint>
#include <optional>

namespace llaminar2
{
class IPagedBodyRecorder;
class TensorBase;

/** @brief Pools index keys, scores/selects up to 2051 tokens, updates/traces partial keys, and runs paged QSA attention. */
class CUDAPagedSparseAttentionStage final : public IComputeStage
{
public:
    struct Params
    {
        STAGE_PARAMS_COMMON_FIELDS;
        IPagedBodyRecorder *body = nullptr; ///< Owned by the serving window; outlives the capture.
        int layer = -1;                     ///< Attention layer index in PagedBodyBinding::layers.
        int block_capacity = 0;             ///< Score row stride = ceil(context / 4).
        const TensorBase *Q = nullptr;
        const TensorBase *index_query = nullptr;
        const TensorBase *raw_keys = nullptr;
        const TensorBase *query_norm = nullptr;
        const TensorBase *key_norm = nullptr;
        float norm_epsilon = 1e-6f;
        float rope_theta = 10000.0f;
        float *partial_keys_bank = nullptr;  ///< Device pointer [seats, 4, 128].
        float *partial_keys_trace = nullptr; ///< Non-null iff verifier (width > 1): device pointer [rows, 128].
        TensorBase *prepared_query = nullptr;
        TensorBase *scores = nullptr;
        TensorBase *selected = nullptr;
        TensorBase *selected_count = nullptr;
        TensorBase *output = nullptr;
        std::optional<BufferId> q_buffer_id;
        std::optional<BufferId> index_query_buffer_id;
        std::optional<BufferId> raw_keys_buffer_id;
        std::optional<BufferId> prepared_query_buffer_id;
        std::optional<BufferId> scores_buffer_id;
        std::optional<BufferId> selected_buffer_id;
        std::optional<BufferId> selected_count_buffer_id;
        std::optional<BufferId> output_buffer_id;
    };

    explicit CUDAPagedSparseAttentionStage(Params params);
    bool execute(IDeviceContext *ctx) override;
    ComputeStageType type() const override { return ComputeStageType::MODEL_ATTENTION; }
    const char *stageTypeName() const override { return "QWEN4EXP_QSA_ATTENTION"; }
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
    std::string name() const override { return "CUDAPagedSparseAttention"; }
    StageBufferContract bufferContract() const override;
    StageDumpInfo buildDumpInfoImpl() const override;
    std::uint64_t graphCaptureVariantSignature() const override;

private:
    Params params_;
    qwen4exp::QwenSparsePowerFrequencies frequencies_{};
};
} // namespace llaminar2
