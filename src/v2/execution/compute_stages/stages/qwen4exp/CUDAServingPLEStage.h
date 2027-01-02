/**
 * @file CUDAServingPLEStage.h
 * @brief GPU serving PLE stages (per-seat n-gram hash, dilated conv, and commit/trace) for Qwen4Exp.
 */
#pragma once

#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/StageParamsBase.h"
#include "memory/BufferId.h"
#include "models/qwen4exp/Qwen4ExpBufferId.h"
#include "kernels/qwen4exp/Qwen4ExpKernels.h"

#include <cstdint>
#include <optional>
#include <variant>

namespace llaminar2
{
class IPagedBodyRecorder;
class TensorBase;

/** @brief Executes one GPU serving PLE operation over per-seat history banks in a captured serving body. */
class CUDAServingPLEStage final : public IComputeStage
{
public:
    struct Hash
    {
        const std::int32_t *tokens_device = nullptr; ///< Body live token IDs on device.
        const std::int32_t *token_history_bank = nullptr; ///< Persistent [seats, 2] device bank.
        TensorBase *output_ids = nullptr;            ///< INT32 [rows, 32] backing INT64 [rows, 16].
        BufferId output_buffer_id = qwen4exp::QFN_NGRAM_ROW_IDS;
        qwen4exp::NgramHashPolicy policy{};
    };
    struct Conv
    {
        int channels = 0;
        const TensorBase *normalized = nullptr;
        const float *conv_history_bank = nullptr;    ///< Persistent [seats, 9, channels] device bank.
        const TensorBase *weights = nullptr;         ///< Immutable [channels, 4] FP32 model weight.
        const TensorBase *gated = nullptr;
        const TensorBase *residual = nullptr;
        TensorBase *output = nullptr;
        BufferId normalized_buffer_id = qwen4exp::QFN_PLE_NORMALIZED;
        BufferId gated_buffer_id = qwen4exp::QFN_PLE_GATED;
        BufferId residual_buffer_id = BufferId::HIDDEN_STATE;
        BufferId output_buffer_id = BufferId::HIDDEN_STATE;
    };
    struct History
    {
        int channels = 0;
        const std::int32_t *tokens_device = nullptr;
        const TensorBase *normalized = nullptr;
        BufferId normalized_buffer_id = qwen4exp::QFN_PLE_NORMALIZED;
        std::int32_t *token_history_bank = nullptr;
        float *conv_history_bank = nullptr;
        std::int32_t *token_trace = nullptr;         ///< Non-null iff verifier (width > 1).
        float *conv_trace = nullptr;                 ///< Non-null iff verifier (width > 1).
    };

    using Operation = std::variant<Hash, Conv, History>;

    struct Params
    {
        STAGE_PARAMS_COMMON_FIELDS;
        IPagedBodyRecorder *body = nullptr;
        Operation operation;
    };

    explicit CUDAServingPLEStage(Params params);
    bool execute(IDeviceContext *ctx) override;
    ComputeStageType type() const override;
    const char *stageTypeName() const override;
    bool supportsBackend(ComputeBackendType backend) const override { return backend == ComputeBackendType::GPU_CUDA; }
    std::string name() const override;
    StageBufferContract bufferContract() const override;
    StageDumpInfo buildDumpInfoImpl() const override;
    std::uint64_t graphCaptureVariantSignature() const override;

private:
    Params params_;
};
} // namespace llaminar2
