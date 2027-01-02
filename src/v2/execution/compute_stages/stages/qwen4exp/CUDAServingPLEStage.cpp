/**
 * @file CUDAServingPLEStage.cpp
 * @brief Record GPU serving PLE hash, dilated conv, and history commit/trace kernels.
 */
#include "CUDAServingPLEStage.h"

#include "kernels/common/PagedBodyRecorder.h"
#include "kernels/cuda/serving/CUDAServingPLE.h"
#include "tensors/Tensors.h"
#include "utils/Logger.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
CUDAServingPLEStage::CUDAServingPLEStage(Params params)
    : IComputeStage(params.device_id), params_(std::move(params))
{
    if (!params_.device_id.is_cuda() || !params_.body)
        throw std::invalid_argument("CUDAServingPLEStage requires a CUDA device and paged serving body");
    std::visit([&](const auto &op) {
        using T = std::decay_t<decltype(op)>;
        if constexpr (std::is_same_v<T, Hash>)
        {
            op.policy.validate();
            if (!op.tokens_device || !op.token_history_bank || !op.output_ids)
                throw std::invalid_argument("CUDAServingPLEStage::Hash requires tokens, bank, and output IDs");
        }
        else if constexpr (std::is_same_v<T, Conv>)
        {
            if (op.channels <= 0 || !op.normalized || !op.conv_history_bank || !op.weights || !op.gated || !op.residual || !op.output)
                throw std::invalid_argument("CUDAServingPLEStage::Conv requires complete operands and history bank");
        }
        else
        {
            if (op.channels <= 0 || !op.tokens_device || !op.normalized || (op.token_trace != nullptr) != (op.conv_trace != nullptr) ||
                (!op.token_trace && (!op.token_history_bank || !op.conv_history_bank)))
                throw std::invalid_argument("CUDAServingPLEStage::History requires valid commit banks or verifier traces");
        }
    }, params_.operation);
}

bool CUDAServingPLEStage::execute(IDeviceContext *)
{
    const auto &b = params_.body->binding();
    const auto execution = gpuExecution();
    const auto stream = static_cast<cudaStream_t>(gpuStream());
    cudaError_t status = cudaErrorInvalidValue;

    std::visit([&](const auto &op) {
        using T = std::decay_t<decltype(op)>;
        if constexpr (std::is_same_v<T, Hash>)
        {
            execution.requirePreparedOutput(op.output_ids);
            cuda::serving::ServingPLEHashParams p{};
            p.decode = b.decode;
            p.piece = b.piece;
            p.rows = b.rows;
            p.width = b.width;
            p.tokens = op.tokens_device;
            p.token_history_bank = op.token_history_bank;
            p.output_ids = static_cast<std::int64_t *>(op.output_ids->gpu_data_ptr());
            p.policy = op.policy;
            status = cuda::serving::launchServingPLEHash(p, stream);
        }
        else if constexpr (std::is_same_v<T, Conv>)
        {
            execution.requirePreparedInput(const_cast<TensorBase *>(op.normalized));
            execution.requirePreparedInput(const_cast<TensorBase *>(op.weights));
            execution.requirePreparedInput(const_cast<TensorBase *>(op.gated));
            execution.requirePreparedInput(const_cast<TensorBase *>(op.residual));
            execution.requirePreparedOutput(op.output);
            cuda::serving::ServingPLEConvParams p{};
            p.decode = b.decode;
            p.piece = b.piece;
            p.rows = b.rows;
            p.width = b.width;
            p.channels = op.channels;
            p.normalized = static_cast<const float *>(op.normalized->gpu_data_ptr());
            p.conv_history_bank = op.conv_history_bank;
            p.weights = static_cast<const float *>(op.weights->gpu_data_ptr());
            p.gated = static_cast<const float *>(op.gated->gpu_data_ptr());
            p.residual = static_cast<const float *>(op.residual->gpu_data_ptr());
            p.output = static_cast<float *>(op.output->gpu_data_ptr());
            status = cuda::serving::launchServingPLEConv(p, stream);
        }
        else
        {
            execution.requirePreparedInput(const_cast<TensorBase *>(op.normalized));
            cuda::serving::ServingPLEHistoryParams p{};
            p.decode = b.decode;
            p.piece = b.piece;
            p.rows = b.rows;
            p.width = b.width;
            p.channels = op.channels;
            p.tokens = op.tokens_device;
            p.normalized = static_cast<const float *>(op.normalized->gpu_data_ptr());
            p.token_history_bank = op.token_history_bank;
            p.conv_history_bank = op.conv_history_bank;
            p.token_trace = op.token_trace;
            p.conv_trace = op.conv_trace;
            status = cuda::serving::launchServingPLEHistory(p, stream);
        }
    }, params_.operation);

    if (status != cudaSuccess)
    {
        LOG_ERROR("[" << name() << "] launch failed: " << cudaGetErrorString(status));
        return false;
    }
    std::visit([&](const auto &op) {
        using T = std::decay_t<decltype(op)>;
        if constexpr (std::is_same_v<T, Hash>) execution.publish(op.output_ids);
        else if constexpr (std::is_same_v<T, Conv>) execution.publish(op.output);
    }, params_.operation);
    return true;
}

ComputeStageType CUDAServingPLEStage::type() const
{
    if (std::holds_alternative<Hash>(params_.operation)) return ComputeStageType::MODEL_COMPUTE;
    if (std::holds_alternative<Conv>(params_.operation)) return ComputeStageType::MODEL_COMPUTE;
    return ComputeStageType::MODEL_STATE_UPDATE;
}

const char *CUDAServingPLEStage::stageTypeName() const
{
    if (std::holds_alternative<Hash>(params_.operation)) return "QWEN4EXP_NGRAM_HASH";
    if (std::holds_alternative<Conv>(params_.operation)) return "QWEN4EXP_PLE_CONV";
    return "QWEN4EXP_COMMIT_CONV_HISTORY";
}

std::string CUDAServingPLEStage::name() const
{
    if (std::holds_alternative<Hash>(params_.operation)) return "CUDAServingPLEHash";
    if (std::holds_alternative<Conv>(params_.operation)) return "CUDAServingPLEConv";
    return "CUDAServingPLEHistory";
}

StageBufferContract CUDAServingPLEStage::bufferContract() const
{
    StageBufferContract c;
    std::visit([&](const auto &op) {
        using T = std::decay_t<decltype(op)>;
        if constexpr (std::is_same_v<T, Hash>)
        {
            c.addOutput(op.output_buffer_id, "INT32");
        }
        else if constexpr (std::is_same_v<T, Conv>)
        {
            c.addInput(op.normalized_buffer_id, "FP32");
            c.addInput(op.gated_buffer_id, "FP32");
            if (op.residual_buffer_id == op.output_buffer_id)
                c.addPreallocatedInOut(op.output_buffer_id, "FP32");
            else
            {
                c.addInput(op.residual_buffer_id, "FP32");
                c.addOutput(op.output_buffer_id, "FP32");
            }
            c.addWeight(const_cast<TensorBase *>(op.weights));
        }
        else
        {
            c.addInput(op.normalized_buffer_id, "FP32");
        }
    }, params_.operation);
    return c;
}

StageDumpInfo CUDAServingPLEStage::buildDumpInfoImpl() const
{
    StageDumpInfo info;
    std::visit([&](const auto &op) {
        using T = std::decay_t<decltype(op)>;
        if constexpr (std::is_same_v<T, Hash>)
        {
            if (op.output_ids) info.addOutput("row_id_words", op.output_ids, op.output_ids->rows(), op.output_ids->cols());
        }
        else if constexpr (std::is_same_v<T, Conv>)
        {
            if (op.normalized) info.addInput("normalized", op.normalized, op.normalized->rows(), op.normalized->cols());
            if (op.gated) info.addInput("gated", op.gated, op.gated->rows(), op.gated->cols());
            if (op.residual) info.addInput("residual", op.residual, op.residual->rows(), op.residual->cols());
            if (op.output) info.addOutput("output", op.output, op.output->rows(), op.output->cols());
            if (op.weights) info.addWeight("weights", op.weights, op.weights->rows(), op.weights->cols(), "FP32");
        }
        else
        {
            if (op.normalized) info.addInput("normalized", op.normalized, op.normalized->rows(), op.normalized->cols());
            info.addScalarBool("traced", op.token_trace != nullptr);
        }
    }, params_.operation);
    return info;
}

std::uint64_t CUDAServingPLEStage::graphCaptureVariantSignature() const
{
    std::uint64_t h = 14695981039346656037ULL;
    const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    mix(static_cast<std::uint64_t>(device().type));
    mix(static_cast<std::uint64_t>(device().ordinal));
    mix(params_.body ? params_.body->captureIdentity() : 0ULL);
    mix(static_cast<std::uint64_t>(params_.operation.index()));
    std::visit([&](const auto &op) {
        using T = std::decay_t<decltype(op)>;
        if constexpr (std::is_same_v<T, Hash>)
        {
            mix(reinterpret_cast<std::uintptr_t>(op.tokens_device));
            mix(reinterpret_cast<std::uintptr_t>(op.token_history_bank));
            mix(reinterpret_cast<std::uintptr_t>(op.output_ids));
            mix(static_cast<std::uint64_t>(op.output_buffer_id));
            for (const auto m : op.policy.multipliers) mix(m);
            for (const auto m : op.policy.moduli) mix(m);
            for (const auto o : op.policy.offsets) mix(o);
            mix(static_cast<std::uint64_t>(op.policy.eosToken));
        }
        else if constexpr (std::is_same_v<T, Conv>)
        {
            mix(static_cast<std::uint64_t>(op.channels));
            mix(reinterpret_cast<std::uintptr_t>(op.normalized));
            mix(reinterpret_cast<std::uintptr_t>(op.conv_history_bank));
            mix(reinterpret_cast<std::uintptr_t>(op.weights));
            mix(reinterpret_cast<std::uintptr_t>(op.gated));
            mix(reinterpret_cast<std::uintptr_t>(op.residual));
            mix(reinterpret_cast<std::uintptr_t>(op.output));
        }
        else
        {
            mix(static_cast<std::uint64_t>(op.channels));
            mix(reinterpret_cast<std::uintptr_t>(op.tokens_device));
            mix(reinterpret_cast<std::uintptr_t>(op.normalized));
            mix(reinterpret_cast<std::uintptr_t>(op.token_history_bank));
            mix(reinterpret_cast<std::uintptr_t>(op.conv_history_bank));
            mix(reinterpret_cast<std::uintptr_t>(op.token_trace));
            mix(reinterpret_cast<std::uintptr_t>(op.conv_trace));
        }
    }, params_.operation);
    return h ? h : 1ULL;
}
} // namespace llaminar2
