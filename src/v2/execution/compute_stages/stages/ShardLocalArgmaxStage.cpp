/**
 * @file ShardLocalArgmaxStage.cpp
 * @brief Captured participant-local vocabulary-shard argmax into compact `(val, global_id)` pairs.
 */
#include "ShardLocalArgmaxStage.h"

#include "../../../backends/BackendManager.h"
#include "../../../backends/IBackend.h"
#include "../../../tensors/ITensor.h"
#include "../../../utils/Logger.h"

#include <algorithm>
#include <cstddef>
#include <utility>

namespace llaminar2
{
    ShardLocalArgmaxStage::ShardLocalArgmaxStage(Params params)
        : IComputeStage(params.device_id),
          params_(std::move(params))
    {
    }

    bool ShardLocalArgmaxStage::validate() const
    {
        if (!params_.device_id.is_gpu() || !params_.local_logits || !params_.pairs_output ||
            params_.local_logits == params_.pairs_output ||
            params_.rows.capacity() <= 0 || params_.local_vocabulary <= 0 ||
            params_.vocab_offset < 0 ||
            !params_.argmax_partial_values_device || !params_.argmax_partial_indices_device ||
            params_.argmax_partial_capacity < params_.rows.capacity())
        {
            LOG_ERROR("[ShardLocalArgmaxStage] Invalid device, tensor, geometry, or argmax scratch binding");
            return false;
        }
        if (params_.local_logits->native_type() != TensorType::FP32 ||
            params_.pairs_output->native_type() != TensorType::FP32)
        {
            LOG_ERROR("[ShardLocalArgmaxStage] Requires FP32 local logits and pairs output tensors");
            return false;
        }
        const bool has_policy = params_.penalty_policy_device != nullptr;
        if (has_policy && (!params_.verifier_input_tokens_device ||
                           !params_.generated_token_counts_device ||
                           !params_.active_rows_device))
        {
            LOG_ERROR("[ShardLocalArgmaxStage] Speculative penalty history binding is incomplete");
            return false;
        }
        const std::size_t need_in_bytes =
            static_cast<std::size_t>(params_.rows.capacity()) *
            static_cast<std::size_t>(params_.local_vocabulary) * sizeof(float);
        const std::size_t need_out_bytes =
            static_cast<std::size_t>(params_.rows.capacity()) * 2u * sizeof(float);
        if (params_.local_logits->size_bytes() < need_in_bytes ||
            params_.pairs_output->size_bytes() < need_out_bytes)
        {
            LOG_ERROR("[ShardLocalArgmaxStage] Local logits or pairs bank is smaller than declared geometry");
            return false;
        }
        return true;
    }

    bool ShardLocalArgmaxStage::execute(IDeviceContext *ctx)
    {
        if (!ensureContext(ctx, "ShardLocalArgmaxStage") || !validate())
            return false;
        void *const stream = requireGPUStream();
        if (!stream)
            return false;
        IBackend *backend = params_.backend ? params_.backend : getBackendFor(params_.device_id);
        if (!backend)
        {
            LOG_ERROR("[ShardLocalArgmaxStage] Missing GPU backend for " << params_.device_id.toString());
            return false;
        }
        const void *local_ptr = params_.local_logits->gpu_data_ptr();
        void *pairs_ptr = params_.pairs_output->gpu_data_ptr();
        if (!local_ptr || !pairs_ptr)
        {
            LOG_ERROR("[ShardLocalArgmaxStage] Local logits or pairs output lacks device storage");
            return false;
        }
        const int32_t *active_rows =
            params_.active_rows_device ? params_.active_rows_device : params_.rows.countOwner();
        if (!backend->enqueueArgmaxF32RowsShardLocalToPairsDevice(
                local_ptr,
                params_.rows.capacity(),
                params_.local_vocabulary,
                params_.vocab_offset,
                params_.verifier_input_tokens_device,
                params_.generated_token_counts_device,
                params_.penalty_policy_device,
                active_rows,
                pairs_ptr,
                params_.argmax_partial_values_device,
                params_.argmax_partial_indices_device,
                params_.argmax_partial_capacity,
                params_.device_id.gpu_ordinal(),
                stream))
        {
            LOG_ERROR("[ShardLocalArgmaxStage] Shard-local argmax launch failed");
            return false;
        }
        return true;
    }

    size_t ShardLocalArgmaxStage::estimatedFlops() const
    {
        return static_cast<size_t>(std::max(0, params_.rows.capacity())) *
               static_cast<size_t>(std::max(0, params_.local_vocabulary));
    }

    size_t ShardLocalArgmaxStage::estimatedMemoryBytes() const
    {
        return static_cast<size_t>(std::max(0, params_.rows.capacity())) *
               (static_cast<size_t>(std::max(0, params_.local_vocabulary)) + 2u) *
               sizeof(float);
    }

    bool ShardLocalArgmaxStage::supportsBackend(ComputeBackendType backend) const
    {
        return backend == ComputeBackendType::GPU_ROCM ||
               backend == ComputeBackendType::GPU_CUDA;
    }

    StageDumpInfo ShardLocalArgmaxStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        info.addScalarInt("rows_capacity", params_.rows.capacity());
        info.addScalarInt("local_vocabulary", params_.local_vocabulary);
        info.addScalarInt("vocab_offset", params_.vocab_offset);
        info.addScalarBool("with_speculative_penalties", params_.penalty_policy_device != nullptr);
        return info;
    }

    StageBufferContract ShardLocalArgmaxStage::bufferContract() const
    {
        StageBufferContract contract;
        contract.addInput(params_.input_id);
        if (params_.penalty_policy_device)
        {
            contract.addInput(BufferId::MTP_VERIFIER_INPUT_TOKENS);
            contract.addInput(BufferId::MTP_VERIFIER_REQUEST_LENGTHS, "INT32");
            contract.addInput(BufferId::MTP_GREEDY_PENALTY_POLICY);
            contract.addInput(BufferId::MTP_GENERATED_TOKEN_COUNTS, "INT32");
        }
        contract.addOutput(params_.output_id);
        contract.addOutput(BufferId::ARGMAX_PARTIAL_VALS);
        contract.addOutput(BufferId::ARGMAX_PARTIAL_IDXS);
        return contract;
    }
} // namespace llaminar2
