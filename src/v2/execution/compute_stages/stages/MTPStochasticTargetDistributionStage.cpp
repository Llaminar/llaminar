/**
 * @file MTPStochasticTargetDistributionStage.cpp
 * @brief Device-only implementation of captured stochastic target preparation.
 *
 * Canonical all-position logits remain raw for terminal accepted-row publication.
 * The selector consumes request history on candidate reads; only compact tables
 * and their already-admitted reduction scratch are outputs of this stage.
 */

#include "MTPStochasticTargetDistributionStage.h"

#include "../../../backends/IBackend.h"
#include "../../../collective/DistributedStochasticSamplerGPU.h"
#include "../../../collective/ILocalTPContext.h"
#include "../../../kernels/common/SamplingMath.h"
#include "../../../memory/BufferId.h"
#include "../../../utils/Logger.h"
#include "../../../utils/PerfStatsCollector.h"

#include <algorithm>
#include <utility>

namespace llaminar2
{
    MTPStochasticTargetDistributionStage::
        MTPStochasticTargetDistributionStage(Params params)
        : IComputeStage(params.device_id),
          params_(std::move(params))
    {
    }

    bool MTPStochasticTargetDistributionStage::validate() const
    {
        if (!params_.device_id.is_gpu() || !params_.backend)
        {
            LOG_ERROR("[MTPStochasticTargetDistributionStage] An explicit GPU backend is required");
            return false;
        }
        if (!params_.logits_device || params_.first_logit_row < 0 ||
            params_.row_count <= 0 ||
            params_.vocab_size <= 0 ||
            params_.logits_row_stride < params_.vocab_size)
        {
            LOG_ERROR("[MTPStochasticTargetDistributionStage] Invalid verifier-logit geometry or binding");
            return false;
        }
        if (params_.top_k <= 0 ||
            params_.top_k > params_.target_row_stride ||
            params_.top_p <= 0.0F || params_.top_p > 1.0F ||
            params_.temperature <= 0.0F ||
            !params_.target_token_ids_device ||
            !params_.target_probs_device ||
            params_.first_target_slot < 0 ||
            params_.target_row_stride <= 0 ||
            !params_.topk_partial_values_device ||
            !params_.topk_partial_indices_device ||
            params_.topk_partial_capacity == 0)
        {
            LOG_ERROR("[MTPStochasticTargetDistributionStage] Invalid compact-distribution policy or workspace");
            return false;
        }
        if (params_.apply_penalties &&
            (!params_.verifier_input_tokens_device ||
             !params_.generated_token_counts_device ||
             !params_.penalty_policy_device))
        {
            LOG_ERROR("[MTPStochasticTargetDistributionStage] Penalty-enabled capture has incomplete resident history bindings");
            return false;
        }
        const bool any_distributed_binding =
            params_.tp_ctx != nullptr ||
            params_.local_logits_device != nullptr ||
            params_.local_vocab_size > 0 ||
            params_.local_logits_row_stride > 0 ||
            params_.tp_participant >= 0;
        if (any_distributed_binding)
        {
            if (!params_.tp_ctx || !params_.local_logits_device ||
                params_.tp_ctx->degree() < 2 ||
                params_.tp_participant < 0 ||
                params_.tp_participant >= params_.tp_ctx->degree() ||
                params_.local_vocab_size <= 0 ||
                params_.local_logits_row_stride < params_.local_vocab_size ||
                params_.local_vocab_size * params_.tp_ctx->degree() != params_.vocab_size ||
                params_.top_k > sampling_math::kMaxTopK ||
                params_.min_p < 0.0F || params_.min_p > 1.0F)
            {
                LOG_ERROR("[MTPStochasticTargetDistributionStage] Invalid distributed shard-local PeerPush binding");
                return false;
            }
        }
        return true;
    }

    bool MTPStochasticTargetDistributionStage::execute(IDeviceContext *ctx)
    {
        if (!ensureContext(
                ctx,
                "MTPStochasticTargetDistributionStage") ||
            !validate())
        {
            return false;
        }
        void *const stream = requireGPUStream();
        if (!stream)
            return false;

        if (params_.tp_ctx && params_.local_logits_device)
        {
            PeerPushBinding peer_push{};
            if (!params_.tp_ctx->exportPeerPushBinding(params_.tp_participant, peer_push) ||
                !canUseDistributedStochasticPeerPush(peer_push, params_.row_count, params_.device_id.is_rocm()))
            {
                LOG_ERROR("[MTPStochasticTargetDistributionStage] Distributed shard-local PeerPush binding unavailable at capture time");
                return false;
            }

            DistributedTopKTopPParams dist_params{};
            dist_params.peer_push = peer_push;
            dist_params.local_logits_device =
                params_.local_logits_device +
                static_cast<std::size_t>(params_.first_logit_row) *
                    static_cast<std::size_t>(params_.local_logits_row_stride);
            dist_params.row_count = params_.row_count;
            dist_params.local_vocab = params_.local_vocab_size;
            dist_params.logits_row_stride = params_.local_logits_row_stride;
            dist_params.vocab_offset = params_.tp_participant * params_.local_vocab_size;
            dist_params.active_rows_device = params_.active_rows_device;
            dist_params.top_k = params_.top_k;
            dist_params.top_p = params_.top_p;
            dist_params.min_p = params_.min_p;
            dist_params.temperature = params_.temperature;
            if (params_.apply_penalties)
            {
                dist_params.penalty_history.generated_token_counts_device =
                    params_.generated_token_counts_device;
                dist_params.penalty_history.penalty_policy_device =
                    params_.penalty_policy_device;
                dist_params.penalty_history.verifier_input_tokens_device =
                    params_.verifier_input_tokens_device;
            }
            dist_params.out_token_ids_device =
                params_.target_token_ids_device +
                static_cast<std::size_t>(params_.first_target_slot) *
                    static_cast<std::size_t>(params_.target_row_stride);
            dist_params.out_probs_device =
                params_.target_probs_device +
                static_cast<std::size_t>(params_.first_target_slot) *
                    static_cast<std::size_t>(params_.target_row_stride);
            dist_params.output_row_stride = params_.target_row_stride;
            dist_params.payload_bytes_device = params_.distributed_payload_bytes_device;
            dist_params.device_ordinal = params_.device_id.gpu_ordinal();
            dist_params.stream = stream;

            bool dist_ok = false;
#ifdef HAVE_CUDA
            if (params_.device_id.is_cuda())
                dist_ok = launchCUDADistributedTopKTopPDistributionsF32(dist_params);
#endif
#ifdef HAVE_ROCM
            if (params_.device_id.is_rocm())
                dist_ok = launchROCmDistributedTopKTopPDistributionsF32(dist_params);
#endif
            if (!dist_ok)
            {
                LOG_ERROR("[MTPStochasticTargetDistributionStage] Distributed shard-local target-row construction failed");
                return false;
            }
            PerfStatsCollector::addCounter(
                "mtp",
                "distributed_stochastic_target_distribution_graph_nodes",
                1.0,
                "capture",
                params_.device_id.toString(),
                {{"rows", std::to_string(params_.row_count)},
                 {"top_k", std::to_string(params_.top_k)},
                 {"local_vocab", std::to_string(params_.local_vocab_size)},
                 {"penalties", params_.apply_penalties ? "true" : "false"}});
            return true;
        }

        const auto build = [&]()
        {
            if (params_.apply_penalties)
            {
                const auto history = params_.active_rows_device
                    ? GenerationPenaltyHistory::speculative(
                          params_.generated_token_counts_device, params_.penalty_policy_device,
                          params_.verifier_input_tokens_device, params_.active_rows_device)
                    : GenerationPenaltyHistory::speculativeFixedRows(
                          params_.generated_token_counts_device, params_.penalty_policy_device,
                          params_.verifier_input_tokens_device, params_.row_count);
                return params_.backend->enqueueBuildTopKTopPDistributionsF32WithHistoryDevice(
                    params_.logits_device,
                    params_.row_count,
                    params_.vocab_size,
                    params_.logits_row_stride,
                    params_.top_k,
                    params_.top_p,
                    params_.temperature,
                    params_.device_id.gpu_ordinal(),
                    stream,
                    params_.target_token_ids_device,
                    params_.target_row_stride,
                    params_.target_probs_device,
                    params_.topk_partial_values_device,
                    params_.topk_partial_indices_device,
                    params_.topk_partial_capacity,
                    history);
            }
            return params_.backend->enqueueBuildTopKTopPDistributionsF32Device(
                params_.logits_device,
                params_.row_count,
                params_.vocab_size,
                params_.logits_row_stride,
                params_.top_k,
                params_.top_p,
                params_.temperature,
                params_.device_id.gpu_ordinal(),
                stream,
                params_.target_token_ids_device,
                params_.target_row_stride,
                params_.target_probs_device,
                params_.topk_partial_values_device,
                params_.topk_partial_indices_device,
                params_.topk_partial_capacity,
                params_.active_rows_device);
        };
        if (!build())
        {
            LOG_ERROR("[MTPStochasticTargetDistributionStage] Compact target-row construction failed");
            return false;
        }
        return true;
    }

    size_t MTPStochasticTargetDistributionStage::estimatedFlops() const
    {
        const size_t rows = static_cast<size_t>(std::max(0, params_.row_count));
        const size_t cols = static_cast<size_t>(std::max(0, params_.vocab_size));
        return rows * cols * (params_.apply_penalties ? 8U : 6U);
    }

    size_t MTPStochasticTargetDistributionStage::estimatedMemoryBytes() const
    {
        const size_t rows = static_cast<size_t>(std::max(0, params_.row_count));
        const size_t cols = static_cast<size_t>(std::max(0, params_.vocab_size));
        const size_t compact_stride =
            static_cast<size_t>(std::max(0, params_.target_row_stride));
        return rows * cols * sizeof(float) +
               rows * compact_stride * (sizeof(int32_t) + sizeof(float));
    }

    bool MTPStochasticTargetDistributionStage::supportsBackend(
        ComputeBackendType backend) const
    {
        return backend == ComputeBackendType::GPU_CUDA ||
               backend == ComputeBackendType::GPU_ROCM;
    }

    StageDumpInfo
    MTPStochasticTargetDistributionStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        info.addScalarInt("first_logit_row", params_.first_logit_row);
        info.addScalarInt("row_count", params_.row_count);
        info.addScalarBool(
            "device_owned_active_rows",
            params_.active_rows_device != nullptr);
        info.addScalarInt("vocab_size", params_.vocab_size);
        info.addScalarInt("first_target_slot", params_.first_target_slot);
        info.addScalarInt("top_k", params_.top_k);
        info.addScalar("top_p", params_.top_p);
        info.addScalar("temperature", params_.temperature);
        info.addScalarBool("apply_penalties", params_.apply_penalties);
        info.addScalarBool("distributed_shard_peerpush", params_.tp_ctx != nullptr && params_.local_logits_device != nullptr);
        if (params_.local_vocab_size > 0)
            info.addScalarInt("local_vocab_size", params_.local_vocab_size);
        return info;
    }

    StageBufferContract
    MTPStochasticTargetDistributionStage::bufferContract() const
    {
        StageBufferContract contract;
        contract.inputs.reserve(
            (params_.apply_penalties ? 4U : 1U) +
            (params_.active_rows_device ? 1U : 0U) +
            (params_.local_logits_device ? 1U : 0U));
        contract.outputs.reserve(4U);
        contract.addInput(BufferId::ALL_POSITION_LOGITS);
        if (params_.local_logits_device)
            contract.addInput(BufferId::ALL_POSITION_LOGITS_LOCAL);
        if (params_.active_rows_device)
            contract.addInput(BufferId::MTP_VERIFIER_REQUEST_LENGTHS);
        if (params_.apply_penalties)
        {
            contract.addInput(BufferId::MTP_VERIFIER_INPUT_TOKENS);
            contract.addInput(BufferId::MTP_GENERATED_TOKEN_COUNTS);
            contract.addInput(BufferId::MTP_GREEDY_PENALTY_POLICY);
        }
        contract.addOutput(BufferId::STOCHASTIC_TARGET_TOKEN_IDS);
        contract.addOutput(BufferId::STOCHASTIC_TARGET_PROBS);
        contract.addOutput(BufferId::STOCHASTIC_TOPK_PARTIAL_VALS);
        contract.addOutput(BufferId::STOCHASTIC_TOPK_PARTIAL_IDXS);
        return contract;
    }

    bool MTPStochasticTargetDistributionStage::hasSameCaptureIdentity(
        const Params &other) const noexcept
    {
        return params_.device_id == other.device_id &&
               params_.backend == other.backend &&
               params_.logits_device == other.logits_device &&
               params_.first_logit_row == other.first_logit_row &&
               params_.row_count == other.row_count &&
               params_.vocab_size == other.vocab_size &&
               params_.logits_row_stride == other.logits_row_stride &&
               params_.active_rows_device == other.active_rows_device &&
               params_.apply_penalties == other.apply_penalties &&
               params_.verifier_input_tokens_device ==
                   other.verifier_input_tokens_device &&
               params_.generated_token_counts_device ==
                   other.generated_token_counts_device &&
               params_.penalty_policy_device == other.penalty_policy_device &&
               params_.top_k == other.top_k &&
               params_.top_p == other.top_p &&
               params_.temperature == other.temperature &&
               params_.target_token_ids_device ==
                   other.target_token_ids_device &&
               params_.target_probs_device == other.target_probs_device &&
               params_.first_target_slot == other.first_target_slot &&
               params_.target_row_stride == other.target_row_stride &&
               params_.topk_partial_values_device ==
                   other.topk_partial_values_device &&
               params_.topk_partial_indices_device ==
                   other.topk_partial_indices_device &&
               params_.topk_partial_capacity ==
                   other.topk_partial_capacity &&
               params_.tp_ctx == other.tp_ctx &&
               params_.local_logits_device == other.local_logits_device &&
               params_.local_vocab_size == other.local_vocab_size &&
               params_.local_logits_row_stride == other.local_logits_row_stride &&
               params_.tp_participant == other.tp_participant &&
               params_.min_p == other.min_p &&
               params_.distributed_payload_bytes_device ==
                   other.distributed_payload_bytes_device &&
               params_.stage_name == other.stage_name;
    }

} // namespace llaminar2
