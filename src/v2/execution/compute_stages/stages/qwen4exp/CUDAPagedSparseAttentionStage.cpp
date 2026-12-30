/**
 * @file CUDAPagedSparseAttentionStage.cpp
 * @brief Record paged CUDA QSA kernels inside a captured GPU serving body.
 */
#include "CUDAPagedSparseAttentionStage.h"

#include "kernels/common/PagedBodyRecorder.h"
#include "kernels/cuda/paged/CUDAPagedQwenSparseAttention.h"
#include "tensors/Tensors.h"
#include "utils/Logger.h"

#include <bit>
#include <cuda_runtime.h>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
CUDAPagedSparseAttentionStage::CUDAPagedSparseAttentionStage(Params params)
    : IComputeStage(params.device_id), params_(std::move(params))
{
    const auto &p = params_;
    if (!p.device_id.is_cuda() || !p.body || p.layer < 0 ||
        static_cast<std::size_t>(p.layer) >= p.body->binding().layers.size() || p.block_capacity <= 0 ||
        !p.Q || !p.index_query || !p.raw_keys || !p.query_norm || !p.key_norm || !p.partial_keys_bank ||
        !p.prepared_query || !p.scores || !p.selected || !p.selected_count || !p.output)
        throw std::invalid_argument("CUDAPagedSparseAttentionStage requires complete CUDA serving bindings");
    if (p.body->binding().decode && p.body->binding().width > 1 && !p.partial_keys_trace)
        throw std::invalid_argument("CUDAPagedSparseAttentionStage requires partial_keys_trace for verifier bodies");
    frequencies_ = qwen4exp::makeQwenSparsePowerFrequencies(p.rope_theta, 64);
}

bool CUDAPagedSparseAttentionStage::execute(IDeviceContext *)
{
    const auto &b = params_.body->binding();
    const auto &l = b.layers[static_cast<std::size_t>(params_.layer)];
    const auto execution = gpuExecution();
    execution.requirePreparedInput(const_cast<TensorBase *>(params_.Q));
    execution.requirePreparedInput(const_cast<TensorBase *>(params_.index_query));
    execution.requirePreparedInput(const_cast<TensorBase *>(params_.raw_keys));
    execution.requirePreparedInput(const_cast<TensorBase *>(params_.query_norm));
    execution.requirePreparedInput(const_cast<TensorBase *>(params_.key_norm));
    execution.requirePreparedOutput(params_.prepared_query);
    execution.requirePreparedOutput(params_.scores);
    execution.requirePreparedOutput(params_.selected);
    execution.requirePreparedOutput(params_.selected_count);
    execution.requirePreparedOutput(params_.output);

    cuda::paged::PagedQSAParams k{};
    k.layer = l;
    k.decode = b.decode;
    k.piece = b.piece;
    k.summaries = b.summaries;
    k.rows = b.rows;
    k.width = b.width;
    k.block_capacity = params_.block_capacity;
    k.Q = static_cast<const float *>(params_.Q->gpu_data_ptr());
    k.index_query = static_cast<const float *>(params_.index_query->gpu_data_ptr());
    k.raw_keys = static_cast<const float *>(params_.raw_keys->gpu_data_ptr());
    k.query_norm = static_cast<const float *>(params_.query_norm->gpu_data_ptr());
    k.key_norm = static_cast<const float *>(params_.key_norm->gpu_data_ptr());
    k.norm_epsilon = params_.norm_epsilon;
    k.inverse_frequencies = frequencies_;
    k.partial_keys_bank = params_.partial_keys_bank;
    k.partial_keys_trace = params_.partial_keys_trace;
    k.prepared_query = static_cast<float *>(params_.prepared_query->gpu_data_ptr());
    k.scores = static_cast<float *>(params_.scores->gpu_data_ptr());
    k.selected = static_cast<std::int32_t *>(params_.selected->gpu_data_ptr());
    k.selected_count = static_cast<std::int32_t *>(params_.selected_count->gpu_data_ptr());
    k.output = static_cast<float *>(params_.output->gpu_data_ptr());

    const auto status = cuda::paged::launchPagedQSA(k, static_cast<cudaStream_t>(gpuStream()));
    if (status != cudaSuccess)
    {
        LOG_ERROR("[CUDAPagedSparseAttention] layer " << params_.layer << ": " << cudaGetErrorString(status));
        return false;
    }
    if (auto reason = params_.body->markSparseAttended(params_.layer); !reason.empty())
    {
        LOG_ERROR("[CUDAPagedSparseAttention] layer " << params_.layer << ": " << reason);
        return false;
    }
    execution.publish(params_.prepared_query);
    execution.publish(params_.scores);
    execution.publish(params_.selected);
    execution.publish(params_.selected_count);
    execution.publish(params_.output);
    return true;
}

StageBufferContract CUDAPagedSparseAttentionStage::bufferContract() const
{
    StageBufferContract c;
    if (params_.q_buffer_id) c.addInput(*params_.q_buffer_id);
    if (params_.index_query_buffer_id) c.addInput(*params_.index_query_buffer_id);
    if (params_.raw_keys_buffer_id) c.addInput(*params_.raw_keys_buffer_id);
    if (params_.prepared_query_buffer_id) c.addOutput(*params_.prepared_query_buffer_id);
    if (params_.scores_buffer_id) c.addOutput(*params_.scores_buffer_id);
    if (params_.selected_buffer_id) c.addOutput(*params_.selected_buffer_id);
    if (params_.selected_count_buffer_id) c.addOutput(*params_.selected_count_buffer_id);
    if (params_.output_buffer_id) c.addOutput(*params_.output_buffer_id);
    c.addWeight(const_cast<TensorBase *>(params_.query_norm));
    c.addWeight(const_cast<TensorBase *>(params_.key_norm));
    return c;
}

StageDumpInfo CUDAPagedSparseAttentionStage::buildDumpInfoImpl() const
{
    StageDumpInfo info;
    if (params_.Q) info.addInput("Q", params_.Q, params_.Q->rows(), params_.Q->cols());
    if (params_.index_query) info.addInput("index_query", params_.index_query, params_.index_query->rows(), params_.index_query->cols());
    if (params_.raw_keys) info.addInput("raw_keys", params_.raw_keys, params_.raw_keys->rows(), params_.raw_keys->cols());
    if (params_.output) info.addOutput("output", params_.output, params_.output->rows(), params_.output->cols());
    info.addScalarInt("layer", params_.layer);
    return info;
}

std::uint64_t CUDAPagedSparseAttentionStage::graphCaptureVariantSignature() const
{
    std::uint64_t h = 14695981039346656037ULL;
    const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
    mix(static_cast<std::uint64_t>(device().type));
    mix(static_cast<std::uint64_t>(device().ordinal));
    mix(params_.body ? params_.body->captureIdentity() : 0ULL);
    mix(static_cast<std::uint64_t>(params_.layer));
    mix(static_cast<std::uint64_t>(params_.block_capacity));
    mix(std::bit_cast<std::uint32_t>(params_.norm_epsilon));
    mix(std::bit_cast<std::uint32_t>(params_.rope_theta));
    mix(reinterpret_cast<std::uintptr_t>(params_.partial_keys_bank));
    mix(reinterpret_cast<std::uintptr_t>(params_.partial_keys_trace));
    const auto mixTensor = [&](const TensorBase *t) {
        mix(reinterpret_cast<std::uintptr_t>(t));
        mix(t ? reinterpret_cast<std::uintptr_t>(t->gpu_data_ptr()) : 0ULL);
    };
    mixTensor(params_.Q);
    mixTensor(params_.index_query);
    mixTensor(params_.raw_keys);
    mixTensor(params_.query_norm);
    mixTensor(params_.key_norm);
    mixTensor(params_.prepared_query);
    mixTensor(params_.scores);
    mixTensor(params_.selected);
    mixTensor(params_.selected_count);
    mixTensor(params_.output);
    return h ? h : 1ULL;
}
} // namespace llaminar2
