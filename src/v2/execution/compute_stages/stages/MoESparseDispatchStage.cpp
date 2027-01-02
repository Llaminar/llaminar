/**
 * @file MoESparseDispatchStage.cpp
 * @brief Implementation of graph-native sparse MoE dispatch payload stage.
 *
 * Host descriptors are consumed in canonical token-major order. Metadata is
 * validated and compacted before independent hidden-row copies; publication
 * occurs only after those copies join, using the graph's fixed workspace.
 */

#include "MoESparseDispatchStage.h"

#include "../../../execution/moe/MoEExpertOverlayProfiler.h"
#include "../../../execution/moe/MoEExpertShardCohort.h"
#include "../../../execution/moe/MoEOverlayHostDispatchRows.h"
#include "../../../execution/moe/MoEOverlayHostRowWork.h"
#include "../../../tensors/Tensors.h"
#include "../../../utils/Logger.h"
#include "../../../utils/PerfStatsCollector.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <utility>

namespace llaminar2
{
    namespace
    {
        bool validateHostStagedStage(IDeviceContext *ctx, DeviceId device, const char *stage_name)
        {
            if (!ctx)
            {
                LOG_ERROR("[" << stage_name << "] Null device context");
                return false;
            }
            if (device != DeviceId::cpu())
            {
                LOG_ERROR("[" << stage_name << "] Host-staged sparse dispatch requires CPU stage device, got "
                              << device.to_string());
                return false;
            }
            return true;
        }

        bool validateFP32Matrix(const TensorBase *tensor, int rows, int cols, const char *name)
        {
            if (!tensor)
            {
                LOG_ERROR("[MoESparseDispatchStage] Null " << name << " tensor");
                return false;
            }
            if (tensor->native_type() != TensorType::FP32)
            {
                LOG_ERROR("[MoESparseDispatchStage] " << name << " must be FP32, got " << tensor->dtype_name());
                return false;
            }
            const auto &shape = tensor->shape();
            if (shape.size() != 2 || shape[0] < static_cast<size_t>(rows) || shape[1] != static_cast<size_t>(cols))
            {
                LOG_ERROR("[MoESparseDispatchStage] " << name << " shape mismatch: expected at least ["
                                                      << rows << ", " << cols << "], got rank " << shape.size());
                return false;
            }
            return true;
        }

        const MoEExpertTierDispatch *resolveTierDispatch(const MoESparseDispatchStage::Params &params)
        {
            if (params.tier_dispatch)
                return params.tier_dispatch;

            const MoEExpertDispatchOutput *dispatch_output = params.dispatch_output;
            if (!dispatch_output)
                return nullptr;
            if (params.tier_index < 0 || params.tier_index >= static_cast<int>(dispatch_output->tiers.size()))
            {
                LOG_ERROR("[MoESparseDispatchStage] tier_index=" << params.tier_index
                                                                 << " outside dispatch tier count "
                                                                 << dispatch_output->tiers.size());
                return nullptr;
            }
            if (dispatch_output->seq_len != params.seq_len ||
                dispatch_output->top_k != params.top_k ||
                dispatch_output->d_model != params.d_model)
            {
                LOG_ERROR("[MoESparseDispatchStage] Dispatch descriptor dimension mismatch: descriptor seq_len="
                          << dispatch_output->seq_len << " top_k=" << dispatch_output->top_k
                          << " d_model=" << dispatch_output->d_model << ", stage seq_len="
                          << params.seq_len << " top_k=" << params.top_k
                          << " d_model=" << params.d_model);
                return nullptr;
            }
            return &dispatch_output->tiers[static_cast<size_t>(params.tier_index)];
        }

        bool validateTierEntries(const MoEExpertTierDispatch &tier,
                                 int seq_len,
                                 int top_k,
                                 size_t row_capacity,
                                 size_t entry_capacity)
        {
            if (tier.token_rows.size() > row_capacity || tier.entries.size() > entry_capacity)
            {
                LOG_ERROR("[MoESparseDispatchStage] Sparse dispatch capacity exceeded: rows="
                          << tier.token_rows.size() << "/" << row_capacity
                          << " entries=" << tier.entries.size() << "/" << entry_capacity);
                return false;
            }

            for (int token_row : tier.token_rows)
            {
                if (token_row < 0 || token_row >= seq_len)
                {
                    LOG_ERROR("[MoESparseDispatchStage] token_row=" << token_row
                                                                    << " outside seq_len=" << seq_len);
                    return false;
                }
            }

            for (const auto &entry : tier.entries)
            {
                if (entry.token_row < 0 || entry.token_row >= seq_len ||
                    entry.route_slot < 0 || entry.route_slot >= top_k ||
                    entry.expert_id < 0 || !std::isfinite(entry.route_weight))
                {
                    LOG_ERROR("[MoESparseDispatchStage] Invalid routed entry token=" << entry.token_row
                                                                                     << " slot=" << entry.route_slot
                                                                                     << " expert=" << entry.expert_id
                                                                                     << " weight=" << entry.route_weight);
                    return false;
                }
            }
            return true;
        }

        bool tierHasPayload(const MoEExpertTierDispatch *tier)
        {
            return tier && (!tier->token_rows.empty() || !tier->entries.empty());
        }

        bool dispatchOutputHasPayloadForNonRoot(const MoESparseDispatchStage::Params &params)
        {
            if (!params.dispatch_output)
                return false;

            if (params.tier_index >= 0 && params.tier_index < static_cast<int>(params.dispatch_output->tiers.size()))
                return tierHasPayload(&params.dispatch_output->tiers[static_cast<size_t>(params.tier_index)]);

            return std::any_of(params.dispatch_output->tiers.begin(),
                               params.dispatch_output->tiers.end(),
                               [](const auto &tier)
                               { return tierHasPayload(&tier); });
        }
    } // namespace

    MoESparseDispatchStage::MoESparseDispatchStage(Params params)
        : IComputeStage(params.device_id), params_(std::move(params))
    {
        if (!params_.collective_context && params_.collective_context_lifetime)
            params_.collective_context = params_.collective_context_lifetime.get();
        if (!params_.workspace && params_.workspace_lifetime)
            params_.workspace = params_.workspace_lifetime.get();
        if (!params_.dispatch_output && params_.dispatch_output_lifetime)
            params_.dispatch_output = params_.dispatch_output_lifetime.get();
        if (!params_.inbound_rows && params_.inbound_rows_lifetime)
            params_.inbound_rows = params_.inbound_rows_lifetime.get();
        if (params_.payload_publication_role ==
                PayloadPublicationRole::EmptyCollectiveParticipant &&
            (params_.hidden || params_.routing_indices ||
             params_.routing_weights || params_.hidden_buffer_id ||
             params_.routing_indices_buffer_id ||
             params_.routing_weights_buffer_id || params_.tier_dispatch ||
             params_.dispatch_output || params_.ticket_storage ||
             params_.fixed_residency_epoch != 0))
        {
            throw std::invalid_argument(
                "MoESparseDispatchStage empty collective participant cannot own payload-producing bindings");
        }
        if (params_.ticket_observation_role ==
                TicketObservationRole::MaterializedHostDispatch &&
            (!params_.ticket_storage || !params_.dispatch_output))
        {
            throw std::invalid_argument(
                "MoESparseDispatchStage materialized-host ticket role requires both ticket storage and its authoritative dispatch output");
        }
    }

    /**
     * @brief Receive the request/chunk identity selected by the overlay runner.
     *
     * This is deliberately a scalar host-side update. The stage is a manual
     * sparse-collective boundary, so the identity is consumed when it creates
     * its wire packet rather than being uploaded into a captured device graph.
     */
    void MoESparseDispatchStage::updateMoEOverlayCollectiveRuntimeParams(
        const MoEOverlayCollectiveRuntimeParams &params)
    {
        runtime_params_ = params;
    }

    bool MoESparseDispatchStage::execute(IDeviceContext *ctx)
    {
        last_collective_result_ = {};

        if (!validateHostStagedStage(ctx, params_.device_id, "MoESparseDispatchStage"))
            return false;
        if (!params_.collective_context || !params_.workspace || !params_.inbound_rows)
        {
            LOG_ERROR("[MoESparseDispatchStage] Missing collective context, workspace, or inbound rows view");
            return false;
        }
        if (params_.seq_len <= 0 || params_.top_k <= 0 || params_.d_model <= 0)
        {
            LOG_ERROR("[MoESparseDispatchStage] Invalid dimensions seq_len=" << params_.seq_len
                                                                             << " top_k=" << params_.top_k
                                                                             << " d_model=" << params_.d_model);
            return false;
        }
        MoEOverlayCollectiveKey runtime_key = params_.key;
        if (params_.require_explicit_transaction_identity)
        {
            /*
             * Do not derive distributed identity from this object's lifetime.
             * The continuation graph and a remote participant graph can be
             * captured or recreated independently, but they still service one
             * root-published logical chunk.
             */
            if (!runtime_params_.valid())
            {
                LOG_ERROR("[MoESparseDispatchStage] Distributed graph-native dispatch "
                          "started without a runner-stamped transaction identity");
                return false;
            }
            runtime_key.generation_id = runtime_params_.generation_id;
            runtime_key.step_id = runtime_params_.step_id;
        }
        else
        {
            /* Device-free local fixtures intentionally retain independent steps. */
            runtime_key.step_id = execution_count_++;
        }
        if (params_.require_explicit_execution_semantics)
        {
            if (!runtime_params_.valid() ||
                !runtime_params_.hasExecutionSemantics())
            {
                LOG_ERROR("[MoESparseDispatchStage] Production sparse dispatch "
                          "started without typed execution semantics");
                return false;
            }
            using Semantics =
                MoEOverlayCollectiveRuntimeParams::ExecutionSemantics;
            const auto semantics = runtime_params_.execution_semantics;
            if (semantics == Semantics::Decode ||
                semantics == Semantics::Prefill)
            {
                if (runtime_key.key_namespace !=
                        MoEOverlayCollectiveNamespace::Main ||
                    runtime_params_.mtp_depth != -1)
                {
                    LOG_ERROR("[MoESparseDispatchStage] Main execution semantics require the Main namespace and mtp_depth=-1");
                    return false;
                }
                runtime_key.histogram_source =
                    semantics == Semantics::Prefill
                        ? ExpertHistogramSource::PrefillChunk
                        : ExpertHistogramSource::DecodeToken;
            }
            else if (semantics == Semantics::MTPDraft)
            {
                if (runtime_key.key_namespace !=
                        MoEOverlayCollectiveNamespace::MTP ||
                    runtime_params_.mtp_depth < 0 ||
                    runtime_key.mtp_depth != runtime_params_.mtp_depth)
                {
                    LOG_ERROR("[MoESparseDispatchStage] MTP draft semantics require the matching retained sidecar namespace depth");
                    return false;
                }
                runtime_key = makeMTPMoEOverlayCollectiveKey(
                    runtime_key.generation_id,
                    runtime_key.step_id,
                    runtime_params_.mtp_depth,
                    runtime_key.layer_idx,
                    runtime_key.tier_idx,
                    runtime_key.domain_id,
                    runtime_key.participant_id,
                    runtime_key.direction);
            }
            else if (semantics == Semantics::GroupedVerifier)
            {
                if (runtime_key.key_namespace !=
                        MoEOverlayCollectiveNamespace::Main ||
                    runtime_params_.mtp_depth <= 0)
                {
                    LOG_ERROR("[MoESparseDispatchStage] Grouped verifier semantics require a Main graph and positive admitted draft depth");
                    return false;
                }
                runtime_key = makeMTPMoEOverlayCollectiveKey(
                    runtime_key.generation_id,
                    runtime_key.step_id,
                    runtime_params_.mtp_depth,
                    runtime_key.layer_idx,
                    runtime_key.tier_idx,
                    runtime_key.domain_id,
                    runtime_key.participant_id,
                    runtime_key.direction);
            }
            else
            {
                LOG_ERROR("[MoESparseDispatchStage] Unsupported execution semantics");
                return false;
            }
        }

        if (runtime_key.direction != MoEOverlayCollectiveDirection::Dispatch || !runtime_key.isValid())
        {
            LOG_ERROR("[MoESparseDispatchStage] Invalid dispatch key " << runtime_key.toString());
            return false;
        }
        if (params_.source_participant < 0 || params_.target_participant < 0)
        {
            LOG_ERROR("[MoESparseDispatchStage] Invalid participant ids source=" << params_.source_participant
                                                                                 << " target=" << params_.target_participant);
            return false;
        }
        if (params_.replicated_hidden_export && params_.logical_continuation_root_participant < 0)
        {
            LOG_ERROR("[MoESparseDispatchStage] replicated_hidden_export requires logical_continuation_root_participant >= 0");
            return false;
        }

        const bool is_replicated_hidden_non_root =
            params_.replicated_hidden_export &&
            params_.source_participant != params_.logical_continuation_root_participant;
        const bool is_explicit_empty_participant =
            params_.payload_publication_role ==
            PayloadPublicationRole::EmptyCollectiveParticipant;
        const bool must_publish_empty =
            is_explicit_empty_participant || is_replicated_hidden_non_root;

        if (is_explicit_empty_participant &&
            (params_.hidden || params_.routing_indices ||
             params_.routing_weights || params_.hidden_buffer_id ||
             params_.routing_indices_buffer_id ||
             params_.routing_weights_buffer_id || params_.tier_dispatch ||
             params_.dispatch_output || params_.ticket_storage ||
             params_.fixed_residency_epoch != 0))
        {
            LOG_ERROR(
                "[MoESparseDispatchStage] Empty collective participant was "
                "given a payload-producing binding");
            return false;
        }
        if (must_publish_empty &&
            (tierHasPayload(params_.tier_dispatch) || dispatchOutputHasPayloadForNonRoot(params_)))
        {
            LOG_ERROR("[MoESparseDispatchStage] Non-root replicated-hidden continuation participant "
                      << params_.source_participant
                      << " was given non-empty sparse dispatch payload for logical root "
                      << params_.logical_continuation_root_participant);
            return false;
        }

        const MoEExpertTierDispatch *tier =
            must_publish_empty ? nullptr : resolveTierDispatch(params_);
        const bool has_routed_rows = tier && !tier->entries.empty();
        const uint64_t residency_epoch =
            params_.dispatch_output
                ? params_.dispatch_output->residency_epoch
                : params_.fixed_residency_epoch;
        if (params_.dispatch_output && residency_epoch == 0)
        {
            LOG_ERROR("[MoESparseDispatchStage] Dispatch output is missing its residency epoch");
            return false;
        }
        if (has_routed_rows && residency_epoch == 0)
        {
            LOG_ERROR("[MoESparseDispatchStage] Routed sparse payload is missing its residency epoch");
            return false;
        }
        const MoEOverlayDispatchTicket *captured_ticket = nullptr;
        if (params_.ticket_storage)
        {
            if (params_.ticket_observation_role ==
                TicketObservationRole::DirectCapturedProducer)
            {
                std::optional<PerfStatsCollector::ScopedTimer> publication_wait;
                if (PerfStatsCollector::isDomainEnabled("moe_overlay_endpoint"))
                {
                    publication_wait.emplace(
                        "moe_overlay_endpoint",
                        "captured_ticket_publication_wait",
                        params_.seq_len == 1 ? "decode" : "prefill",
                        params_.ticket_storage->sourceDevice().toString(),
                        PerfStatsCollector::Tags{{"consumer", "sparse_dispatch"},
                         {"layer", std::to_string(runtime_key.layer_idx)},
                         {"ordering", "mapped_system_release_acquire"},
                         {"stream_synchronize", "false"}});
                }
                std::string publication_error;
                if (!params_.ticket_storage->awaitCapturedPublication(
                        &publication_error))
                {
                    LOG_ERROR(
                        "[MoESparseDispatchStage] Captured ticket publication "
                        "was not observable: "
                        << publication_error);
                    return false;
                }
            }
            captured_ticket = &params_.ticket_storage->ticket();
            if (!params_.ticket_storage->hasValidBoundIdentity() ||
                !captured_ticket->isValid() ||
                captured_ticket->header->bucket_row_capacity != params_.seq_len ||
                captured_ticket->header->top_k != params_.top_k ||
                captured_ticket->header->d_model != params_.d_model)
            {
                LOG_ERROR("[MoESparseDispatchStage] Captured dispatch ticket identity is invalid");
                return false;
            }
        }
        if (has_routed_rows)
        {
            if (!captured_ticket &&
                (!validateFP32Matrix(params_.hidden, params_.seq_len, params_.d_model, "hidden") ||
                 !validateFP32Matrix(params_.routing_indices, params_.seq_len, params_.top_k, "routing_indices") ||
                 !validateFP32Matrix(params_.routing_weights, params_.seq_len, params_.top_k, "routing_weights")))
            {
                return false;
            }
        }

        auto outbound = params_.workspace->localExpertInput(runtime_key.layer_idx, runtime_key.tier_idx);
        outbound.key = runtime_key;
        outbound.residency_epoch = residency_epoch;
        outbound.source_participant = params_.source_participant;
        outbound.target_participant = params_.target_participant;
        outbound.d_model = params_.d_model;
        outbound.top_k = params_.top_k;
        outbound.live_row_count = 0;
        outbound.live_entry_count = 0;
        outbound.hidden_rows_exact_q8 = false;
        if (outbound.entry_offsets_host && outbound.row_capacity > 0)
            outbound.entry_offsets_host[0] = 0;

        if (has_routed_rows && !must_publish_empty)
        {
            const int logical_seq_len =
                captured_ticket
                    ? captured_ticket->header->logical_row_count
                    : params_.seq_len;
            if (!validateTierEntries(*tier,
                                     logical_seq_len,
                                     params_.top_k,
                                     outbound.row_capacity,
                                     outbound.entry_capacity))
            {
                return false;
            }

            // A captured ticket holds hidden rows only for tokens with a CPU route. Read no other row of it.
            const float *hidden = captured_ticket
                                      ? captured_ticket->hidden_rows_fp32
                                      : params_.hidden->data();
            const MoEExpertShardCohort* original_cohort = nullptr;
            if (params_.dispatch_output && params_.dispatch_output->residency_lease)
            {
                const auto& snapshot = **params_.dispatch_output->residency_lease;
                if (!snapshot.valid() || snapshot.epoch != residency_epoch)
                {
                    LOG_ERROR("[MoESparseDispatchStage] Sparse descriptor lost its original residency epoch");
                    return false;
                }
                if (snapshot.ownershipKind() == MoEOverlayResidencyOwnershipKind::JointFragments)
                {
                    const auto& owners = snapshot.placementOwnerMap();
                    bool whole = false;
                    for (const auto& entry : tier->entries)
                    {
                        const auto* placement = owners.placementFor(runtime_key.layer_idx, entry.expert_id);
                        if (!placement || !placement->resident || placement->tier_idx != tier->tier_index)
                        {
                            LOG_ERROR("[MoESparseDispatchStage] Sparse route has no original physical placement");
                            return false;
                        }
                        if (!placement->shard_cohort) { whole = true; continue; }
                        const auto* cohort = placement->shard_cohort.get();
                        if (entry.destination_participant >= 0 || (original_cohort && original_cohort != cohort))
                        {
                            LOG_ERROR("[MoESparseDispatchStage] CPU joint routes replaced their original cohort destination");
                            return false;
                        }
                        original_cohort = cohort;
                    }
                    if (original_cohort)
                    {
                        const auto members = original_cohort->participants();
                        const bool required = std::any_of(members.begin(), members.end(), [&](const auto& member) {
                            return member.participant_id == params_.target_participant;
                        });
                        if (whole || !required)
                        {
                            LOG_ERROR("[MoESparseDispatchStage] CPU joint sparse target is outside its original cohort");
                            return false;
                        }
                    }
                }
            }
            // Cohort fanout is authorized by the exact retained snapshot above,
            // never by an unassigned scalar destination alone. Each member gets
            // only this original live route prefix, with no duplicate entries.
            const bool participant_targeted = std::any_of(
                tier->entries.begin(),
                tier->entries.end(),
                [](const MoEExpertDispatchEntry &entry)
                { return entry.destination_participant >= 0; });
            const bool has_untargeted_entry = std::any_of(
                tier->entries.begin(),
                tier->entries.end(),
                [](const MoEExpertDispatchEntry &entry)
                { return entry.destination_participant < 0; });
            if (participant_targeted && has_untargeted_entry)
            {
                LOG_ERROR(
                    "[MoESparseDispatchStage] Dispatch descriptor mixes owner-filtered and current-batch-targeted routes");
                return false;
            }
            const auto entry_targets_this_participant =
                [&](const MoEExpertDispatchEntry &entry)
            {
                // The joint producer skips zero-weight routes before GEMM.
                // Compact the same useful prefix for every original member,
                // preserving original route coordinates while sending no
                // inactive entry or its otherwise-unused hidden row.
                return original_cohort ? entry.route_weight != 0.0f
                    : (!participant_targeted || entry.destination_participant ==
                           params_.target_participant);
            };
            const size_t expected_entry_count =
                static_cast<size_t>(std::count_if(
                    tier->entries.begin(),
                    tier->entries.end(),
                    entry_targets_this_participant));
            size_t entry_cursor = 0;
            size_t compact_row = 0;
            const MoEOverlayHostDispatchRows ordered_rows(*tier, logical_seq_len);
            ordered_rows.forEachRow([&](int token_row, auto row_entries) {
                const size_t row_entry_begin = entry_cursor;
                for (const auto &entry : row_entries)
                {
                    if (!entry_targets_this_participant(entry))
                        continue;
                    const std::int32_t local_route =
                        static_cast<std::int32_t>(entry_cursor -
                                                  row_entry_begin);
                    outbound.expert_ids_host[entry_cursor] = entry.expert_id;
                    outbound.route_weights_host[entry_cursor] = entry.route_weight;
                    outbound.original_route_slots_host[entry_cursor] =
                        static_cast<std::int32_t>(token_row) * params_.top_k +
                        entry.route_slot;
                    outbound.compact_route_slots_host[entry_cursor] =
                        static_cast<std::int32_t>(compact_row) * params_.top_k +
                        local_route;
                    ++entry_cursor;
                }
                if (entry_cursor == row_entry_begin)
                    return true;

                outbound.row_ids_host[compact_row] = token_row;
                outbound.entry_offsets_host[compact_row] =
                    static_cast<int32_t>(row_entry_begin);
                ++compact_row;
                return true;
            });
            // The compact row map is immutable before workers copy payloads.
            // Counts become visible only after the workshare's implicit join.
            const bool exact_q8_wire =
                captured_ticket && captured_ticket->header->hidden_wire_encoding == 1u;
            if (exact_q8_wire && (params_.d_model % 32) != 0)
            {
                LOG_ERROR("[MoESparseDispatchStage] ExactQ8 dispatch ticket requires d_model divisible by 32");
                return false;
            }
            outbound.hidden_rows_exact_q8 = exact_q8_wire;
            const size_t copy_row_bytes = exact_q8_wire
                ? (static_cast<size_t>(params_.d_model) +
                   (static_cast<size_t>(params_.d_model) >> 5u) * sizeof(float))
                : static_cast<size_t>(params_.d_model) * sizeof(float);
            forEachMoEOverlayHostRow(compact_row, copy_row_bytes, [&](size_t row) {
                std::memcpy(
                    outbound.hidden_rows_fp32 + row * static_cast<size_t>(params_.d_model),
                    hidden + static_cast<size_t>(outbound.row_ids_host[row]) * params_.d_model,
                    copy_row_bytes);
            });
            outbound.live_row_count = compact_row;
            outbound.live_entry_count = entry_cursor;
            if (entry_cursor != expected_entry_count)
            {
                LOG_ERROR(
                    "[MoESparseDispatchStage] Tier descriptor token rows did not cover every target-assigned route: packed="
                    << entry_cursor
                    << " expected=" << expected_entry_count);
                return false;
            }
            outbound.entry_offsets_host[outbound.live_row_count] = static_cast<int32_t>(entry_cursor);
        }

        std::chrono::steady_clock::time_point t_dispatch_start;
        if (MoEExpertOverlayProfiler::isEnabled())
            t_dispatch_start = std::chrono::steady_clock::now();

        last_collective_result_ = params_.collective_context->dispatch(runtime_key, outbound, params_.inbound_rows, ctx);
        if (!last_collective_result_.ok)
        {
            LOG_ERROR("[MoESparseDispatchStage] Dispatch collective failed: " << last_collective_result_.error);
            return false;
        }

        if (MoEExpertOverlayProfiler::isEnabled())
        {
            const size_t compact_bytes = compactMoEOverlayDispatchBytes(outbound);
            const size_t dense_bytes = denseMoEOverlayDispatchBytes(params_.seq_len, params_.top_k, params_.d_model);
            const size_t inbound_row_count = params_.inbound_rows ? params_.inbound_rows->live_row_count : 0;
            const double dispatch_wait_ms = std::chrono::duration<double, std::milli>(
                                                std::chrono::steady_clock::now() - t_dispatch_start)
                                                .count();
            MoEExpertOverlayProfiler::recordGraphNativeSparseDispatch(
                params_.key.layer_idx,
                runtime_key.tier_idx,
                MoEOverlayProfileEdge{
                    .source_participant = params_.source_participant,
                    .target_participant = params_.target_participant,
                },
                outbound.live_row_count,
                outbound.live_entry_count,
                inbound_row_count,
                compact_bytes,
                dense_bytes,
                dispatch_wait_ms);
        }

        return true;
    }

    bool MoESparseDispatchStage::supportsBackend(ComputeBackendType backend) const
    {
        return backend == ComputeBackendType::CPU;
    }

    StageBufferRequirements MoESparseDispatchStage::getBufferRequirements() const
    {
        StageBufferRequirements reqs;
        if (!params_.ticket_storage && params_.hidden)
            reqs.addInput("hidden", params_.hidden->shape(), toBufferTensorType(params_.hidden->native_type()));
        if (!params_.ticket_storage && params_.routing_indices)
            reqs.addInput("routing_indices", params_.routing_indices->shape(), toBufferTensorType(params_.routing_indices->native_type()));
        if (!params_.ticket_storage && params_.routing_weights)
            reqs.addInput("routing_weights", params_.routing_weights->shape(), toBufferTensorType(params_.routing_weights->native_type()));
        return reqs;
    }

    StageBufferContract MoESparseDispatchStage::bufferContract() const
    {
        auto contract = StageBufferContract::build();
        if (!params_.ticket_storage && params_.hidden && params_.hidden_buffer_id)
            contract.addInput(*params_.hidden_buffer_id, "FP32");
        if (!params_.ticket_storage && params_.routing_indices && params_.routing_indices_buffer_id)
            contract.addInput(*params_.routing_indices_buffer_id, "FP32");
        if (!params_.ticket_storage && params_.routing_weights && params_.routing_weights_buffer_id)
            contract.addInput(*params_.routing_weights_buffer_id, "FP32");
        return contract;
    }

    StageDumpInfo MoESparseDispatchStage::buildDumpInfoImpl() const
    {
        StageDumpInfo info;
        if (params_.hidden)
            info.addInput("hidden", params_.hidden, static_cast<size_t>(params_.seq_len), static_cast<size_t>(params_.d_model));
        if (params_.routing_indices)
            info.addInput("routing_indices", params_.routing_indices, static_cast<size_t>(params_.seq_len), static_cast<size_t>(params_.top_k));
        if (params_.routing_weights)
            info.addInput("routing_weights", params_.routing_weights, static_cast<size_t>(params_.seq_len), static_cast<size_t>(params_.top_k));
        info.addScalarInt("source_participant", params_.source_participant);
        info.addScalarInt("target_participant", params_.target_participant);
        info.addScalarInt("seq_len", params_.seq_len);
        info.addScalarInt("top_k", params_.top_k);
        info.addScalarInt("d_model", params_.d_model);
        info.addScalarInt("tier_index", params_.tier_index);
        info.addScalarInt(
            "payload_publication_role",
            static_cast<int>(params_.payload_publication_role));
        info.addScalarBool("replicated_hidden_export", params_.replicated_hidden_export);
        info.addScalarBool("captured_ticket", params_.ticket_storage != nullptr);
        info.addScalarInt("logical_continuation_root_participant", params_.logical_continuation_root_participant);
        return info;
    }

} // namespace llaminar2
