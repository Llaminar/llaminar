/**
 * @file MTPSpeculativeStatePublicationStage.cpp
 * @brief Implementation of captured device-owned MTP accepted-state publication.
 *
 * An immutable authority separates acceptance/response decisions from local
 * state publication. Pipeline followers receive an ordered committed command;
 * they reuse the same KV, routing-history and recurrent-state publishers without
 * a sampler, shifted predictor or host shadow. Validation precedes every enqueue
 * so an accidental authority mix cannot partially mutate the model.
 */

#include "MTPSpeculativeStatePublicationStage.h"

#include "../../../backends/IBackend.h"
#include "../../../execution/mtp/MTPSpecStatePublisher.h"
#include "../../../execution/moe/IMoEGroupedVerifierHistogramPublisher.h"
#include "../../../execution/moe/MoERuntimeTable.h"
#include "../../../kernels/IKVCache.h"
#include "../../../kernels/IMoEKernel.h"
#include "../../../kernels/common/SamplingMath.h"
#include "../../../memory/BufferId.h"
#include "../../../utils/Logger.h"
#include "../../../utils/PerfStatsCollector.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
    MTPSpeculativeStatePublicationStage::
        MTPSpeculativeStatePublicationStage(Params params)
        : IComputeStage(params.device_id),
          params_(std::move(params))
    {
    }

    bool MTPSpeculativeStatePublicationStage::prepareGraphLaunch(
        IDeviceContext *ctx,
        void *stream)
    {
        (void)ctx;
        if (!stream)
        {
            LOG_ERROR(
                "[MTPSpeculativeStatePublicationStage] Graph preparation "
                "requires an exact non-null producer stream");
            return false;
        }
        if (!params_.moe_histogram_publishers.empty() &&
            stream != params_.moe_histogram_publication_stream)
        {
            LOG_ERROR(
                "[MTPSpeculativeStatePublicationStage] Graph preparation "
                "received a foreign histogram publication stream"
                << " stream=" << stream
                << " expected="
                << params_.moe_histogram_publication_stream);
            return false;
        }
        setGPUStream(stream);
        for (IMoEGroupedVerifierHistogramPublisher *publisher :
            params_.moe_histogram_publishers)
        {
            if (!publisher ||
                publisher->groupedVerifierHistogramRole() !=
                    MoEGroupedVerifierHistogramRole::DeferredAcceptedRows ||
                !publisher->prepareGroupedVerifierHistogramProducer(stream))
            {
                LOG_ERROR(
                    "[MTPSpeculativeStatePublicationStage] Failed to prepare "
                    "a deferred MoE histogram producer"
                    << " publisher="
                    << (publisher
                            ? publisher->groupedVerifierHistogramPublisherName()
                            : std::string_view{"null"})
                    << " layer="
                    << (publisher
                            ? publisher->groupedVerifierHistogramLayerIndex()
                            : -1));
                return false;
            }
        }
        return true;
    }

    bool MTPSpeculativeStatePublicationStage::transitionGraphCaptureActivity(
        IDeviceContext *ctx,
        void *stream,
        GraphCaptureActivityTransition transition)
    {
        if (!ctx || !stream)
        {
            LOG_ERROR(
                "[MTPSpeculativeStatePublicationStage] Native-capture "
                "activity requires an exact context and stream");
            return false;
        }
        if (params_.moe_histogram_publishers.empty())
            return true;
        if (stream != params_.moe_histogram_publication_stream)
        {
            LOG_ERROR(
                "[MTPSpeculativeStatePublicationStage] Native-capture "
                "activity received a foreign histogram publication stream"
                << " stream=" << stream
                << " expected="
                << params_.moe_histogram_publication_stream);
            return false;
        }

        RuntimeHistogramProducerCaptureTransition runtime_transition;
        switch (transition)
        {
        case GraphCaptureActivityTransition::Entering:
            runtime_transition =
                RuntimeHistogramProducerCaptureTransition::Entering;
            break;
        case GraphCaptureActivityTransition::Completed:
            runtime_transition =
                RuntimeHistogramProducerCaptureTransition::Completed;
            break;
        case GraphCaptureActivityTransition::Aborted:
            runtime_transition =
                RuntimeHistogramProducerCaptureTransition::Aborted;
            break;
        }

        if (transition != GraphCaptureActivityTransition::Entering)
        {
            bool accepted = true;
            for (IMoEGroupedVerifierHistogramPublisher *publisher :
                 params_.moe_histogram_publishers)
            {
                const bool publisher_accepted =
                    publisher &&
                    publisher
                        ->transitionGroupedVerifierHistogramProducerCapture(
                            stream, runtime_transition);
                if (!publisher_accepted)
                {
                    LOG_ERROR(
                        "[MTPSpeculativeStatePublicationStage] Failed to "
                        "publish a terminal deferred MoE histogram capture "
                        "transition"
                        << " publisher="
                        << (publisher
                                ? publisher
                                      ->groupedVerifierHistogramPublisherName()
                                : std::string_view{"null"})
                        << " layer="
                        << (publisher
                                ? publisher
                                      ->groupedVerifierHistogramLayerIndex()
                                : -1));
                }
                /* Terminal totality matters more than the first diagnostic:
                 * visit every publisher so one failure cannot strand later
                 * runtime tables in capture-active state. */
                accepted = publisher_accepted && accepted;
            }
            return accepted;
        }

        std::size_t transitioned_count = 0u;
        for (IMoEGroupedVerifierHistogramPublisher *publisher :
             params_.moe_histogram_publishers)
        {
            if (!publisher ||
                !publisher->transitionGroupedVerifierHistogramProducerCapture(
                    stream, runtime_transition))
            {
                LOG_ERROR(
                    "[MTPSpeculativeStatePublicationStage] Failed to publish "
                    "a deferred MoE histogram capture transition"
                    << " publisher="
                    << (publisher
                            ? publisher->groupedVerifierHistogramPublisherName()
                            : std::string_view{"null"})
                    << " layer="
                    << (publisher
                            ? publisher->groupedVerifierHistogramLayerIndex()
                            : -1));

                /* Entering creates state that must be unwound if a later
                 * publisher rejects the same transaction. */
                while (transitioned_count > 0u)
                {
                    --transitioned_count;
                    IMoEGroupedVerifierHistogramPublisher *entered =
                        params_.moe_histogram_publishers[
                            transitioned_count];
                    if (!entered ||
                        !entered
                             ->transitionGroupedVerifierHistogramProducerCapture(
                                 stream,
                                 RuntimeHistogramProducerCaptureTransition::
                                     Aborted))
                    {
                        LOG_ERROR(
                            "[MTPSpeculativeStatePublicationStage] Failed "
                            "to unwind a partial histogram capture entry"
                            << " layer="
                            << (entered
                                    ? entered
                                          ->groupedVerifierHistogramLayerIndex()
                                    : -1));
                    }
                }
                return false;
            }
            ++transitioned_count;
        }
        return true;
    }

    bool MTPSpeculativeStatePublicationStage::validate() const
    {
        if (!params_.device_id.is_gpu() || !params_.backend)
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Publication requires an explicit GPU backend");
            return false;
        }
        if (params_.request_count <= 0 ||
            params_.verifier_rows_per_request <= 0 ||
            params_.max_state_commit_rows < 0 ||
            params_.max_state_commit_rows >
                params_.verifier_rows_per_request ||
            !deviceVerifierStateMetadataCovers(params_.accepted_restore_rows_device, params_.request_count, 1) ||
            !params_.target_cached_tokens_device ||
            !params_.accepted_state_counts_device ||
            !params_.publication_ok_flags_device)
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Incomplete accepted-state publication geometry or metadata");
            return false;
        }
        switch (params_.authority)
        {
        case Authority::PipelineFollower:
            // A follower borrows only committed metadata. Reject unused owner
            // bindings rather than accepting a second sampler/controller which
            // happens not to be called by today's implementation.
            if (params_.outcome_tokens_device || params_.outcome_meta_device ||
                params_.outcome_token_stride || params_.outcome_meta_stride ||
                params_.base_cached_tokens_device || params_.max_state_commit_rows ||
                params_.next_condition_tokens_device || params_.all_drafts_accepted_flags_device ||
                params_.stopped_flags_device || params_.next_verifier_condition_tokens_device ||
                params_.next_sidecar_condition_tokens_device || params_.next_sidecar_position_ids_device ||
                params_.generation_response_tokens_device || params_.generation_response_token_stride ||
                params_.generation_control_device || params_.generation_control_stride ||
                params_.depth_transaction_trace_device ||
                params_.verifier_input_tokens_device || params_.verifier_input_token_stride ||
                params_.committed_verifier_identity_device || params_.publish_shifted_kv ||
                !params_.shifted_kv_caches.empty() || params_.shifted_target_cached_tokens_device ||
                params_.shifted_accepted_state_counts_device || params_.penalty_policy_device ||
                params_.generated_token_counts_device || params_.vocab_size ||
                params_.prompt_suffix_storage_device || params_.prompt_suffix_draft_tokens_device ||
                params_.prompt_suffix_draft_capacity)
            {
                LOG_ERROR("[MTPSpeculativeStatePublicationStage] Pipeline follower may not bind outcome, response, sidecar or penalty authority");
                return false;
            }
            break;
        case Authority::CompactOutcome:
        case Authority::BoundedGeneration:
            if (!params_.outcome_tokens_device || !params_.outcome_meta_device ||
                params_.outcome_token_stride <= 0 || params_.outcome_meta_stride <= 0 ||
                !params_.base_cached_tokens_device || !params_.next_condition_tokens_device ||
                !params_.all_drafts_accepted_flags_device || !params_.stopped_flags_device ||
                !params_.next_verifier_condition_tokens_device)
            {
                LOG_ERROR("[MTPSpeculativeStatePublicationStage] Outcome authority has incomplete compact-outcome bindings");
                return false;
            }
            break;
        case Authority::Unbound:
        default:
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Publication requires an explicit valid authority");
            return false;
        }
        if (static_cast<int>(params_.main_kv_bindings.size()) !=
                params_.request_count ||
            !std::all_of(
                params_.main_kv_bindings.begin(),
                params_.main_kv_bindings.end(),
                [](const MainKVBinding &binding)
                {
                    return binding.valid();
                }))
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Main-KV checkpoint cardinality does not match request geometry");
            return false;
        }
        if (params_.depth_transaction_trace_device &&
            (params_.authority != Authority::BoundedGeneration || params_.request_count != 1))
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Depth transaction trace requires its sole scalar response owner");
            return false;
        }
        const bool any_prompt_suffix_binding =
            params_.prompt_suffix_storage_device != nullptr ||
            params_.prompt_suffix_draft_tokens_device != nullptr ||
            params_.prompt_suffix_draft_capacity != 0;
        if (any_prompt_suffix_binding &&
            (params_.authority != Authority::BoundedGeneration ||
             params_.request_count != 1 ||
             !params_.prompt_suffix_storage_device ||
             !params_.prompt_suffix_draft_tokens_device ||
             params_.prompt_suffix_draft_capacity <= 0))
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Prompt-suffix automaton requires complete single-request BoundedGeneration bindings");
            return false;
        }
        if (params_.authority == Authority::BoundedGeneration &&
            (params_.max_state_commit_rows != 0 ||
             !params_.generation_response_tokens_device ||
             params_.generation_response_token_stride <= 0 ||
             !params_.generation_control_device ||
             params_.generation_control_stride <= 0 ||
             !params_.verifier_input_tokens_device ||
             params_.verifier_input_token_stride <
                 params_.verifier_rows_per_request ||
             !params_.committed_verifier_identity_device ||
             !params_.next_sidecar_condition_tokens_device ||
             !params_.next_sidecar_position_ids_device))
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Controller-owned publication requires its sole device response ledger, next-sidecar mailbox and no host commit limit");
            return false;
        }
        if (params_.dynamic_moe_commit_boundary &&
            ((params_.authority != Authority::BoundedGeneration && params_.authority != Authority::PipelineFollower) ||
             !params_.dynamic_moe_commit_boundary->valid() ||
             (params_.authority == Authority::PipelineFollower && !params_.pipeline_moe_commit_evidence)))
        {
            LOG_ERROR(
                "[MTPSpeculativeStatePublicationStage] Dynamic MoE cadence must be a complete controller-owned publication transition");
            return false;
        }
        if (params_.pipeline_moe_commit_evidence &&
            (!params_.pipeline_moe_commit_evidence->valid() ||
             (params_.authority != Authority::PipelineFollower &&
              (params_.pipeline_moe_commit_evidence->meta_device != params_.outcome_meta_device ||
               params_.pipeline_moe_commit_evidence->meta_stride != params_.outcome_meta_stride))))
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Pipeline cadence evidence changed its original compact-field producer");
            return false;
        }
        if (params_.publish_shifted_kv &&
            (params_.shifted_kv_caches.empty() ||
             !params_.shifted_target_cached_tokens_device ||
             !params_.shifted_accepted_state_counts_device ||
             !std::all_of(
                 params_.shifted_kv_caches.begin(),
                 params_.shifted_kv_caches.end(),
                 [](const IKVCache *cache)
                 {
                     return cache != nullptr;
                 })))
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Shifted-KV publication has incomplete persistent bindings");
            return false;
        }
        if (params_.authority != Authority::PipelineFollower && params_.request_count == 1 &&
            (!params_.penalty_policy_device ||
             !params_.generated_token_counts_device ||
             params_.vocab_size <= 0))
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Penalty-history publication has invalid scalar geometry or storage");
            return false;
        }
        if (!std::all_of(
                params_.moe_histogram_publishers.begin(),
                params_.moe_histogram_publishers.end(),
                [](const IMoEGroupedVerifierHistogramPublisher *publisher)
                {
                    return publisher != nullptr;
                }) ||
            !std::all_of(
                params_.verifier_state_stages.begin(),
                params_.verifier_state_stages.end(),
                [](const IComputeStage *stage)
                {
                    return stage != nullptr;
                }))
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Publication graph contains a null verifier stage binding");
            return false;
        }
        if (params_.moe_histogram_publishers.empty() !=
            (params_.moe_histogram_publication_stream == nullptr))
        {
            LOG_ERROR(
                "[MTPSpeculativeStatePublicationStage] Deferred MoE publishers and their table-owned stream must be bound together");
            return false;
        }
        return true;
    }

    bool MTPSpeculativeStatePublicationStage::publishMoEHistograms(
        void *stream) const
    {
        if (params_.moe_histogram_publishers.size() > 1u &&
            stream != nullptr &&
            params_.accepted_state_counts_device != nullptr &&
            params_.publication_ok_flags_device != nullptr &&
            params_.request_count > 0 &&
            params_.verifier_rows_per_request > 0)
        {
            const int expected_seq_len =
                params_.request_count * params_.verifier_rows_per_request;
            std::optional<MoEGroupedVerifierHistogramBatchBinding> first;
            bool batchable = true;
            for (std::size_t idx = 0u;
                 idx < params_.moe_histogram_publishers.size();
                 ++idx)
            {
                IMoEGroupedVerifierHistogramPublisher *const publisher =
                    params_.moe_histogram_publishers[idx];
                if (!publisher ||
                    publisher->groupedVerifierHistogramRole() !=
                        MoEGroupedVerifierHistogramRole::DeferredAcceptedRows ||
                    publisher->groupedVerifierHistogramPublicationStream() != stream)
                {
                    batchable = false;
                    break;
                }
                const auto binding =
                    publisher->groupedVerifierHistogramBatchBinding();
                if (!binding ||
                    !binding->kernel ||
                    !binding->runtime_table ||
                    !binding->runtime_layer ||
                    binding->seq_len != expected_seq_len ||
                    binding->num_experts <= 0 ||
                    binding->top_k <= 0)
                {
                    batchable = false;
                    break;
                }
                if (idx == 0u)
                {
                    first = binding;
                }
                else if (binding->runtime_table != first->runtime_table ||
                         binding->seq_len != first->seq_len ||
                         binding->num_experts != first->num_experts ||
                         binding->top_k != first->top_k ||
                         binding->runtime_layer != first->runtime_layer + idx)
                {
                    batchable = false;
                    break;
                }
            }
            if (batchable && first)
            {
                try
                {
                    first->runtime_table->recordDecodeHistogramProducerStream(
                        stream);
                }
                catch (const std::exception &error)
                {
                    LOG_ERROR(
                        "[MTPSpeculativeStatePublicationStage] Batched deferred "
                        "MoE histogram producer was not prepared before enqueue"
                        << " reason=" << error.what());
                    return false;
                }
                const MoEKernelLaunchContext launch{
                    .stream = stream,
                    .workspace = first->workspace};
                if (!first->kernel->commitGroupedVerifierHistogramsBatch(
                        launch,
                        first->runtime_layer,
                        static_cast<int>(params_.moe_histogram_publishers.size()),
                        sizeof(DeviceMoELayerRuntime),
                        params_.accepted_state_counts_device,
                        params_.publication_ok_flags_device,
                        params_.request_count,
                        params_.verifier_rows_per_request,
                        first->seq_len,
                        first->num_experts,
                        first->top_k))
                {
                    LOG_ERROR(
                        "[MTPSpeculativeStatePublicationStage] Backend rejected "
                        "batched committed MoE verifier history publication"
                        << " layers=" << params_.moe_histogram_publishers.size());
                    return false;
                }
                return true;
            }
        }

        for (IMoEGroupedVerifierHistogramPublisher *publisher :
             params_.moe_histogram_publishers)
        {
            if (publisher->groupedVerifierHistogramRole() !=
                    MoEGroupedVerifierHistogramRole::DeferredAcceptedRows ||
                !publisher->enqueueCommittedGroupedVerifierHistograms(
                    params_.accepted_state_counts_device,
                    params_.publication_ok_flags_device,
                    params_.request_count,
                    params_.verifier_rows_per_request,
                    stream))
            {
                LOG_ERROR("[MTPSpeculativeStatePublicationStage] Failed to enqueue committed MoE verifier history for "
                          << publisher->groupedVerifierHistogramPublisherName()
                          << " layer="
                          << publisher->groupedVerifierHistogramLayerIndex());
                return false;
            }
        }
        return true;
    }

    bool MTPSpeculativeStatePublicationStage::publishMainKV(
        void *stream) const
    {
        for (int request_index = 0;
             request_index < params_.request_count;
             ++request_index)
        {
            const MainKVBinding &binding =
                params_.main_kv_bindings[
                    static_cast<size_t>(request_index)];
            IKVCache::DeviceSequenceStatePublicationRequest request{
                .request_count = 1,
                .first_seq_idx = binding.first_sequence_index,
                .target_cached_tokens_device =
                    params_.target_cached_tokens_device + request_index,
                .accepted_state_counts_device =
                    params_.accepted_state_counts_device + request_index,
                .publication_ok_flags_device =
                    params_.publication_ok_flags_device + request_index,
                .basis =
                    IKVCache::DeviceSequenceStatePublicationBasis::
                        CapturedBase,
                .base_sequence_state_checkpoint_device =
                    binding.base_checkpoint_device,
                .base_sequence_state_checkpoint_bytes =
                    binding.base_checkpoint_bytes,
                .stream = stream,
            };
            std::string error;
            if (!binding.cache->publishSequenceStateFromDeviceMetadata(
                    request,
                    &error))
            {
                LOG_ERROR("[MTPSpeculativeStatePublicationStage] Main-KV publication failed for request "
                          << request_index << ": " << error);
                return false;
            }
        }
        return true;
    }

    bool MTPSpeculativeStatePublicationStage::publishShiftedKV(
        void *stream) const
    {
        if (!params_.publish_shifted_kv)
            return true;

        for (size_t depth = 0;
             depth < params_.shifted_kv_caches.size();
             ++depth)
        {
            if (!params_.backend
                     ->enqueueDeriveShiftedSpeculativePublicationMetadataFromPrimary(
                         params_.base_cached_tokens_device,
                         params_.target_cached_tokens_device,
                         params_.publication_ok_flags_device,
                         params_.request_count,
                         static_cast<int>(depth),
                         params_.device_id.gpu_ordinal(),
                         stream,
                         params_.shifted_target_cached_tokens_device,
                         params_.shifted_accepted_state_counts_device,
                         params_.publication_ok_flags_device,
                         params_.shifted_kv_caches[depth]->stateOwnership().shifted_origin))
            {
                LOG_ERROR("[MTPSpeculativeStatePublicationStage] Shifted publication metadata derivation failed at depth "
                          << depth);
                return false;
            }

            IKVCache::DeviceSequenceStatePublicationRequest request{
                .request_count = params_.request_count,
                .first_seq_idx = 0,
                .target_cached_tokens_device =
                    params_.shifted_target_cached_tokens_device,
                .accepted_state_counts_device =
                    params_.shifted_accepted_state_counts_device,
                .publication_ok_flags_device =
                    params_.publication_ok_flags_device,
                .basis =
                    IKVCache::DeviceSequenceStatePublicationBasis::
                        CurrentVisibleWindow,
                .base_sequence_state_checkpoint_device = nullptr,
                .base_sequence_state_checkpoint_bytes = 0,
                .stream = stream,
            };
            std::string error;
            if (!params_.shifted_kv_caches[depth]
                     ->publishSequenceStateFromDeviceMetadata(
                         request,
                         &error))
            {
                LOG_ERROR("[MTPSpeculativeStatePublicationStage] Shifted-KV publication failed at depth "
                          << depth << ": " << error);
                return false;
            }
        }
        return true;
    }

    bool MTPSpeculativeStatePublicationStage::publishPenaltyHistory(
        void *stream) const
    {
        /*
         * Request-batched publication has no shared token-history owner. Its
         * geometry is already a distinct capture identity. Every canonical
         * single-request graph, however, contains this node regardless of
         * whether penalties are enabled. The resident policy makes disabled
         * publication a deterministic device no-op and keeps policy values out
         * of graph topology.
         */
        if (params_.request_count != 1)
            return true;

        if (!params_.backend->enqueueCommitMTPGreedyPenaltyHistoryDevice(
                params_.outcome_tokens_device,
                params_.outcome_meta_device,
                params_.penalty_policy_device,
                params_.accepted_state_counts_device,
                params_.stopped_flags_device,
                params_.outcome_token_stride,
                params_.vocab_size,
                params_.generated_token_counts_device,
                params_.device_id.gpu_ordinal(),
                stream))
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Device-owned penalty-history commit failed");
            return false;
        }
        return true;
    }

    bool MTPSpeculativeStatePublicationStage::publishVerifierState(
        void *stream) const
    {
        MTPDeviceVerifierStatePublicationShape shape{
            .request_count = params_.request_count,
            .target_rows = params_.verifier_rows_per_request,
            .request_id = 0,
        };
        MTPSpecStatePublicationResult result;
        if (params_.request_count == 1)
        {
            result = publishAcceptedMTPSpecStateFromDeviceVerifierRow(
                shape,
                params_.accepted_restore_rows_device,
                params_.verifier_state_stages,
                params_.device_id,
                stream,
                params_.require_captured_verifier_state);
        }
        else
        {
            result = publishAcceptedMTPSpecStateFromDeviceVerifierRows(
                shape,
                params_.accepted_restore_rows_device,
                /*row_index_stride=*/1,
                params_.verifier_state_stages,
                params_.device_id,
                stream,
                params_.require_captured_verifier_state);
        }
        if (!result.ok)
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Accepted verifier-state publication failed: "
                      << result.error);
            return false;
        }
        return true;
    }

    bool MTPSpeculativeStatePublicationStage::publishDynamicMoECommitBoundary(
        void *stream) const
    {
        if (!params_.dynamic_moe_commit_boundary)
            return true;

        const DynamicMoECommitBoundaryBinding &boundary =
            *params_.dynamic_moe_commit_boundary;
        if (!params_.backend->enqueueAdvanceSpeculativeCommitBoundary(
                params_.authority == Authority::PipelineFollower ? params_.pipeline_moe_commit_evidence->meta_device : params_.outcome_meta_device,
                params_.request_count,
                params_.authority == Authority::PipelineFollower ? params_.pipeline_moe_commit_evidence->meta_stride : params_.outcome_meta_stride,
                boundary.decode_rounds_committed_device,
                boundary.decode_rounds_until_maintenance_device,
                boundary.maintenance_due_device,
                boundary.decode_boundary_advanced_device,
                params_.device_id.gpu_ordinal(),
                stream))
        {
            LOG_ERROR(
                "[MTPSpeculativeStatePublicationStage] Dynamic MoE maintenance-boundary advancement failed");
            return false;
        }
        return true;
    }

    bool MTPSpeculativeStatePublicationStage::publishAcceptanceMetadata(void *stream) const
    {
        // The enclosing native collective is the follower's producer edge.
        // Re-deriving here could publish more rows than the tail's clipped
        // response budget accepted, or apply its decision twice.
        if (params_.authority == Authority::PipelineFollower)
            return true;

        /*
         * The first kernel joins response visibility and state visibility.  A
         * controller-owned stochastic transaction is not allowed to mutate KV
         * or recurrent state unless its emitted bytes were accepted by the same
         * generation budget.  Greedy graph outcomes use the equivalent compact
         * metadata derivation because their response commit is already inside
         * the verifier graph.
         */
        const bool metadata_enqueued =
            params_.authority == Authority::BoundedGeneration
                ? params_.backend
                      ->enqueueCommitDeviceGenerationAndDeriveSpeculativePublicationMetadata(
                          params_.outcome_tokens_device,
                          params_.outcome_token_stride,
                          params_.outcome_meta_device,
                          params_.outcome_meta_stride,
                          params_.base_cached_tokens_device,
                          params_.request_count,
                          params_.verifier_rows_per_request,
                          params_.generation_response_tokens_device,
                          params_.generation_response_token_stride,
                          params_.generation_control_device,
                          params_.generation_control_stride,
                          params_.device_id.gpu_ordinal(),
                          stream,
                          params_.accepted_restore_rows_device.data(),
                          params_.target_cached_tokens_device,
                          params_.accepted_state_counts_device,
                          params_.publication_ok_flags_device,
                          params_.next_condition_tokens_device,
                          params_.all_drafts_accepted_flags_device,
                          params_.stopped_flags_device,
                          params_.next_sidecar_condition_tokens_device,
                          params_.next_sidecar_position_ids_device,
                          params_.next_verifier_condition_tokens_device,
                          params_.verifier_input_tokens_device,
                          params_.verifier_input_token_stride,
                          params_.committed_verifier_identity_device,
                          params_.depth_transaction_trace_device)
                : params_.backend
                      ->enqueueDeriveSpeculativePublicationMetadata(
                          params_.outcome_meta_device,
                          params_.outcome_meta_stride,
                          params_.base_cached_tokens_device,
                          params_.request_count,
                          params_.verifier_rows_per_request,
                          params_.max_state_commit_rows,
                          params_.device_id.gpu_ordinal(),
                          stream,
                          params_.accepted_restore_rows_device.data(),
                          params_.target_cached_tokens_device,
                          params_.accepted_state_counts_device,
                          params_.publication_ok_flags_device,
                          params_.next_condition_tokens_device,
                          params_.outcome_tokens_device,
                          params_.outcome_token_stride,
                          params_.all_drafts_accepted_flags_device,
                          params_.stopped_flags_device,
                          params_.next_verifier_condition_tokens_device);
        if (!metadata_enqueued)
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Response/state metadata transaction failed to enqueue");
            return false;
        }
        return true;
    }

    bool MTPSpeculativeStatePublicationStage::publishPromptSuffixNextDraft(
        void *stream) const
    {
        if (!params_.prompt_suffix_storage_device)
            return true;
        if (!params_.backend->enqueueCommitAndProbePromptSuffix(
                params_.prompt_suffix_storage_device,
                params_.generation_response_tokens_device,
                params_.generation_response_token_stride,
                params_.generation_control_device,
                params_.outcome_meta_device,
                params_.prompt_suffix_draft_tokens_device,
                params_.prompt_suffix_draft_capacity,
                params_.device_id.gpu_ordinal(),
                stream))
        {
            LOG_ERROR("[MTPSpeculativeStatePublicationStage] Device H-14 prompt-suffix commit/probe launch failed");
            return false;
        }
        return true;
    }

    bool MTPSpeculativeStatePublicationStage::execute(IDeviceContext *ctx)
    {
        if (!ensureContext(ctx, "MTPSpeculativeStatePublicationStage") || !validate())
            return false;
        void *const stream = requireGPUStream();

        if (!publishAcceptanceMetadata(stream) ||
            !publishMoEHistograms(stream) ||
            !publishMainKV(stream) ||
            (params_.authority != Authority::PipelineFollower &&
                (!publishShiftedKV(stream) || !publishPenaltyHistory(stream))) ||
            !publishVerifierState(stream) ||
            !publishDynamicMoECommitBoundary(stream) ||
            !publishPromptSuffixNextDraft(stream))
        {
            return false;
        }

        PerfStatsCollector::addCounter(
            "mtp",
            "captured_speculative_state_publication_stage_enqueues",
            1.0,
            "decode",
            params_.device_id.toString(),
            {{"requests", std::to_string(params_.request_count)},
             {"verifier_rows",
              std::to_string(params_.verifier_rows_per_request)},
             {"shifted_depths",
              std::to_string(params_.shifted_kv_caches.size())},
             {"moe_histogram_publishers",
              std::to_string(params_.moe_histogram_publishers.size())},
             {"controller_owned",
              params_.authority == Authority::BoundedGeneration ? "true" : "false"},
             {"dynamic_moe_commit_boundary",
              params_.dynamic_moe_commit_boundary ? "true" : "false"},
             {"publication_authority", std::to_string(static_cast<int>(params_.authority))}});
        return true;
    }

    size_t MTPSpeculativeStatePublicationStage::estimatedMemoryBytes() const
    {
        const size_t request_rows =
            static_cast<size_t>(std::max(0, params_.request_count));
        const size_t metadata_words =
            request_rows * (params_.authority == Authority::PipelineFollower ? 4U : 8U) * sizeof(int32_t);
        const size_t shifted_words =
            params_.publish_shifted_kv
                ? request_rows * 3U *
                      params_.shifted_kv_caches.size() * sizeof(int32_t)
                : 0U;
        const size_t committed_identity_bytes =
            params_.authority == Authority::BoundedGeneration
                ? request_rows *
                      sizeof(
                          sampling_math::
                              MTPCommittedVerifierIdentityRecord)
                : 0U;
        return metadata_words + shifted_words + committed_identity_bytes;
    }

    bool MTPSpeculativeStatePublicationStage::supportsBackend(
        ComputeBackendType backend) const
    {
        return backend == ComputeBackendType::GPU_CUDA ||
               backend == ComputeBackendType::GPU_ROCM;
    }

    StageDumpInfo
    MTPSpeculativeStatePublicationStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        info.addScalarInt("request_count", params_.request_count);
        info.addScalarInt(
            "verifier_rows_per_request",
            params_.verifier_rows_per_request);
        info.addScalarInt(
            "max_state_commit_rows",
            params_.max_state_commit_rows);
        info.addScalarInt("publication_authority", static_cast<int>(params_.authority));
        info.addScalarBool(
            "publish_shifted_kv",
            params_.publish_shifted_kv);
        info.addScalarBool(
            "dynamic_moe_commit_boundary",
            params_.dynamic_moe_commit_boundary.has_value());
        return info;
    }

    StageBufferContract
    MTPSpeculativeStatePublicationStage::bufferContract() const
    {
        StageBufferContract contract;
        // Restore hooks run beneath this stage's ledger, not their earlier
        // verifier stage. Declare the exact retained reads and accepted writes;
        // candidate scratch and raw backend state grant no arena write access.
        for (const auto *stage : params_.verifier_state_stages)
        {
            if (!stage)
                throw std::logic_error("MTP publication contract contains a null retained-state stage");
            // Restore kernels consume verifier-produced priors/candidates on a
            // distinct publication stream. Expose the original tensor frontier
            // before capture, rather than relying on a transitive stream edge
            // that the tensor coherence authority has not authenticated.
            for (const auto &binding : stage->verifierStatePublicationInputs())
            {
                if (binding.access != BufferAccess::READ || binding.prepare_write_storage ||
                    !binding.dtype || !*binding.dtype)
                    throw std::logic_error("MTP accepted-state input must be a typed preallocated read");
                const auto existing = std::find_if(contract.inputs.begin(), contract.inputs.end(),
                    [&](const auto &input) { return input.id == binding.id; });
                if (existing != contract.inputs.end())
                {
                    if (std::strcmp(existing->dtype, binding.dtype) != 0)
                        throw std::logic_error("MTP accepted-state input has conflicting tensor types");
                }
                else
                    contract.addInput(binding.id, binding.dtype);
            }
            for (const auto &binding : stage->verifierStatePublicationOutputs())
            {
                if (binding.access != BufferAccess::WRITE || binding.prepare_write_storage ||
                    !binding.dtype || !*binding.dtype)
                    throw std::logic_error("MTP accepted-state output must be a typed preallocated write");
                const auto existing = std::find_if(contract.outputs.begin(), contract.outputs.end(),
                    [&](const auto &output) { return output.id == binding.id; });
                if (existing != contract.outputs.end())
                {
                    if (std::strcmp(existing->dtype, binding.dtype) != 0)
                        throw std::logic_error("MTP accepted-state output has conflicting tensor types");
                }
                else
                    contract.addPreallocatedOutput(binding.id, binding.dtype);
            }
        }
        // A follower reads only exact tail-authored cadence fields when its
        // own controller consumes them. It never acquires outcome writes,
        // vocabulary, response or predictor storage through this dependency.
        if (params_.authority == Authority::PipelineFollower) {
            if (params_.dynamic_moe_commit_boundary && params_.pipeline_moe_commit_evidence)
                contract.addInput(BufferId::STOCHASTIC_BATCH_OUTPUT_META, "INT32");
            return contract;
        }
        contract.addInput(
            BufferId::STOCHASTIC_BATCH_OUTPUT_TOKENS,
            "INT32");
        contract.addInOut(
            BufferId::STOCHASTIC_BATCH_OUTPUT_META,
            "INT32");
        contract.addPreallocatedOutput(
            BufferId::STOCHASTIC_TARGET_SAMPLE_TOKENS,
            "INT32");
        if (params_.authority == Authority::BoundedGeneration)
        {
            if (params_.depth_transaction_trace_device)
                contract.addPreallocatedInOut(BufferId::MTP_FIRST_TRANSACTION_DIAGNOSTIC, "INT32");
            contract.addPreallocatedInOut(
                BufferId::MTP_GENERATION_RESPONSE_TOKENS,
                "INT32");
            contract.addPreallocatedInOut(
                BufferId::MTP_GENERATION_CONTROL,
                "INT32");
            contract.addInput(
                BufferId::MTP_VERIFIER_INPUT_TOKENS,
                "INT32");
            contract.addPreallocatedOutput(
                BufferId::MTP_COMMITTED_VERIFIER_IDENTITY,
                "INT32");
            contract.addPreallocatedOutput(
                BufferId::MTP_CONDITION_TOKEN,
                "INT32");
            contract.addPreallocatedOutput(
                BufferId::MTP_POSITION_IDS,
                "INT32");
            if (params_.prompt_suffix_storage_device)
            {
                contract.addPreallocatedInOut(
                    BufferId::MTP_PROMPT_SUFFIX_AUTOMATON,
                    "INT32");
                contract.addPreallocatedOutput(
                    BufferId::STOCHASTIC_DRAFT_SAMPLE_TOKENS,
                    "INT32");
            }
        }
        if (params_.request_count == 1)
        {
            contract.addPreallocatedInOut(
                BufferId::MTP_GREEDY_PENALTY_POLICY,
                "INT32");
            contract.addPreallocatedInOut(
                BufferId::MTP_GENERATED_TOKEN_COUNTS,
                "INT32");
        }
        return contract;
    }

    bool MTPSpeculativeStatePublicationStage::hasSameCaptureIdentity(
        const Params &other) const noexcept
    {
        const Params &self = params_;
        return self.device_id == other.device_id &&
               self.backend == other.backend &&
               self.outcome_tokens_device ==
                   other.outcome_tokens_device &&
               self.outcome_meta_device == other.outcome_meta_device &&
               self.outcome_token_stride == other.outcome_token_stride &&
               self.outcome_meta_stride == other.outcome_meta_stride &&
               self.base_cached_tokens_device ==
                   other.base_cached_tokens_device &&
               self.accepted_restore_rows_device.data() == other.accepted_restore_rows_device.data() &&
               self.accepted_restore_rows_device.size() == other.accepted_restore_rows_device.size() &&
               self.target_cached_tokens_device ==
                   other.target_cached_tokens_device &&
               self.accepted_state_counts_device ==
                   other.accepted_state_counts_device &&
               self.publication_ok_flags_device ==
                   other.publication_ok_flags_device &&
               self.next_condition_tokens_device ==
                   other.next_condition_tokens_device &&
               self.all_drafts_accepted_flags_device ==
                   other.all_drafts_accepted_flags_device &&
               self.stopped_flags_device == other.stopped_flags_device &&
               self.next_verifier_condition_tokens_device ==
                   other.next_verifier_condition_tokens_device &&
               self.next_sidecar_condition_tokens_device ==
                   other.next_sidecar_condition_tokens_device &&
               self.next_sidecar_position_ids_device ==
                   other.next_sidecar_position_ids_device &&
               self.authority == other.authority &&
               self.generation_response_tokens_device ==
                   other.generation_response_tokens_device &&
               self.generation_response_token_stride ==
                   other.generation_response_token_stride &&
               self.generation_control_device ==
                   other.generation_control_device &&
               self.generation_control_stride ==
                   other.generation_control_stride &&
               self.depth_transaction_trace_device == other.depth_transaction_trace_device &&
               self.verifier_input_tokens_device ==
                   other.verifier_input_tokens_device &&
               self.verifier_input_token_stride ==
                   other.verifier_input_token_stride &&
               self.committed_verifier_identity_device ==
                   other.committed_verifier_identity_device &&
               self.dynamic_moe_commit_boundary ==
                   other.dynamic_moe_commit_boundary &&
               self.pipeline_moe_commit_evidence == other.pipeline_moe_commit_evidence &&
               self.request_count == other.request_count &&
               self.verifier_rows_per_request ==
                   other.verifier_rows_per_request &&
               self.max_state_commit_rows ==
                   other.max_state_commit_rows &&
               self.moe_histogram_publishers ==
                   other.moe_histogram_publishers &&
               self.moe_histogram_publication_stream ==
                   other.moe_histogram_publication_stream &&
               self.main_kv_bindings == other.main_kv_bindings &&
               self.publish_shifted_kv == other.publish_shifted_kv &&
               self.shifted_kv_caches == other.shifted_kv_caches &&
               self.shifted_target_cached_tokens_device ==
                   other.shifted_target_cached_tokens_device &&
               self.shifted_accepted_state_counts_device ==
                   other.shifted_accepted_state_counts_device &&
               self.penalty_policy_device == other.penalty_policy_device &&
               self.generated_token_counts_device ==
                   other.generated_token_counts_device &&
               self.vocab_size == other.vocab_size &&
               self.prompt_suffix_storage_device ==
                   other.prompt_suffix_storage_device &&
               self.prompt_suffix_draft_tokens_device ==
                   other.prompt_suffix_draft_tokens_device &&
               self.prompt_suffix_draft_capacity ==
                   other.prompt_suffix_draft_capacity &&
               self.verifier_state_stages ==
                   other.verifier_state_stages &&
               self.require_captured_verifier_state ==
                   other.require_captured_verifier_state &&
               self.stage_name == other.stage_name;
    }

} // namespace llaminar2
