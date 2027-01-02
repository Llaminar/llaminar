/**
 * @file ParticipantGraphCoreForward.cpp
 * @brief Model-neutral forward graph shell, terminal publication, and LM-head wiring.
 */

#include "ParticipantGraphCore.h"
#include "kernels/common/PagedBodyRecorder.h"
#include "kernels/common/SeatStateScope.h"
#include "../../collective/ILocalPPContext.h"
#ifdef HAVE_ROCM
#include "../../collective/ILocalTPContext.h"
#include "../../collective/PeerPushReduction.h"
#endif
#include "../../config/PipelineConfig.h"
#include "../../execution/compute_stages/ComputeStageFactory.h"
#include "../../execution/compute_stages/stages/CPULMHeadShadowScreen.h"
#include "../../execution/compute_stages/stages/LocalPPTransferStage.h"
#include "../../execution/compute_stages/stages/NativeVocabularyAllGatherStage.h"
#include "../../execution/compute_stages/stages/ShardLocalArgmaxStage.h"
#include "../../tensors/NativeQuantisedFormatInfo.h"
#include "../../execution/local_execution/graph/GraphBuildUtils.h"
#include "../../execution/mtp/MTPSpecDecodeMetadata.h"
#include "../../execution/prefix_cache/ResidualRowGeometry.h"
#include "../../memory/BufferId.h"
#include "../../utils/Logger.h"
#include "../../utils/PerfStatsCollector.h"

#include <algorithm>
#include <chrono>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
    namespace
    {
        class ColdForwardBuildTiming final
        {
            using Clock = std::chrono::steady_clock;

        public:
            explicit ColdForwardBuildTiming(DeviceId device)
                : enabled_(device.is_gpu() && PerfStatsCollector::isDomainEnabled("forward_graph")),
                  device_(device)
            {
                if (enabled_)
                    started_ = Clock::now();
            }

            auto begin() const { return enabled_ ? Clock::now() : Clock::time_point{}; }

            void end(unsigned category, Clock::time_point started)
            {
                if (enabled_)
                {
                    elapsed_[category] += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started).count();
                    ++samples_[category];
                }
            }

            void finish(std::size_t nodes) const
            {
                if (!enabled_)
                    return;
                const auto total = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started_).count();
                const auto remainder = total - elapsed_[0] - elapsed_[1] - elapsed_[2] - elapsed_[3];
                const auto device = device_.to_string();
                constexpr const char *names[]{"layer_binding", "attention", "ffn", "merge", "remainder"};
                for (unsigned i = 0; i < 5; ++i)
                {
                    PerfStatsCollector::recordTimingNs(
                        "forward_graph", "cold_graph_build_host",
                        i < 4 ? elapsed_[i] : remainder,
                        "setup", device, {{"phase", names[i]}});
                    if (i < 4)
                    {
                        PerfStatsCollector::addCounter(
                            "forward_graph", "cold_graph_build_samples", samples_[i],
                            "setup", device, {{"phase", names[i]}});
                    }
                }
                LOG_INFO("[ColdForwardGraphBuild] complete device=" << device
                                                                    << " nodes=" << nodes << " total_ms=" << total / 1.0e6
                                                                    << " binding_ms=" << elapsed_[0] / 1.0e6 << " attention_ms=" << elapsed_[1] / 1.0e6
                                                                    << " ffn_ms=" << elapsed_[2] / 1.0e6 << " merge_ms=" << elapsed_[3] / 1.0e6
                                                                    << " remainder_ms=" << remainder / 1.0e6 << " layer_samples=" << samples_[0]
                                                                    << " attention_samples=" << samples_[1] << " ffn_samples=" << samples_[2]
                                                                    << " merge_samples=" << samples_[3]);
            }

        private:
            bool enabled_;
            DeviceId device_;
            Clock::time_point started_{};
            std::int64_t elapsed_[4]{};
            std::uint64_t samples_[4]{};
        };

        BufferId logitsBufferId(bool column_parallel, bool all_positions)
        {
            if (all_positions)
                return column_parallel ? BufferId::ALL_POSITION_LOGITS_LOCAL : BufferId::ALL_POSITION_LOGITS;
            return column_parallel ? BufferId::LOGITS_LOCAL : BufferId::LOGITS;
        }

        BufferId gatheredLogitsBufferId(bool all_positions)
        {
            return all_positions ? BufferId::ALL_POSITION_LOGITS : BufferId::LOGITS;
        }

        const int *validatedHostPositionRows(
            const ForwardInput &input,
            const char *graph_name)
        {
            if (input.position_policy == ForwardPositionPolicy::ContiguousOffset)
            {
                if (input.batch_size != 1)
                {
                    throw std::runtime_error(
                        std::string(graph_name) +
                        ": contiguous position offsets require batch_size=1");
                }
                if (input.position_ids || input.position_ids_device)
                {
                    throw std::runtime_error(
                        std::string(graph_name) +
                        ": contiguous position offsets must not also provide position rows");
                }
                return nullptr;
            }

            if (!input.position_ids && !input.position_ids_device)
            {
                throw std::runtime_error(
                    std::string(graph_name) +
                    ": explicit position policy requires host or device rows");
            }
            if (input.position_ids_device && !input.device.is_gpu())
            {
                throw std::runtime_error(
                    std::string(graph_name) +
                    ": device position rows require a GPU graph");
            }
            return input.position_ids;
        }

        struct LMHeadInputLayout
        {
            int seq_len = 1;
            BufferId input_buffer_id = BufferId::NORMALIZED;
            bool compute_all_positions = false;
            bool use_prefill_replay_row_offset = true;
            std::optional<DeviceRowRange> verifier_rows;
        };

        LMHeadInputLayout describeLMHeadInputLayout(
            const GraphConfig &config,
            const ActivationBuffers &buffers,
            TensorBase *lm_head_input,
            int total_tokens,
            std::optional<DeviceRowRange> verifier_rows,
            bool pooled_group_decode_active)
        {
            const TensorBase *normalized = buffers.normalized;
            const TensorBase *compact_rows = buffers.get(BufferId::LM_HEAD_INPUT_ROWS);
            const bool input_is_normalized = lm_head_input == normalized;
            const bool input_is_compact_rows =
                config.compute_all_position_logits &&
                config.compute_row_indexed_logits &&
                lm_head_input == compact_rows;

            LMHeadInputLayout layout;
            if (input_is_compact_rows)
            {
                layout.seq_len = config.row_indexed_logits_row_count;
                layout.input_buffer_id = BufferId::LM_HEAD_INPUT_ROWS;
                layout.compute_all_positions = true;
                layout.use_prefill_replay_row_offset = false;
                return layout;
            }

            if (input_is_normalized)
            {
                layout.seq_len = total_tokens;
                layout.input_buffer_id = BufferId::NORMALIZED;
                layout.verifier_rows = verifier_rows;
                layout.compute_all_positions =
                    config.compute_all_position_logits ||
                    config.live_mtp_request_batch_condition ||
                    // P2 grouped pooled decode: N decode rows in one graph
                    // must ALL project logits (each request reads its own
                    // row) — the "prefill computes only the last row"
                    // heuristic would silently drop every request but one.
                    (pooled_group_decode_active && total_tokens > 1);
                layout.use_prefill_replay_row_offset =
                    !config.compute_row_indexed_logits;
                return layout;
            }

            layout.seq_len = 1;
            layout.input_buffer_id = BufferId::LM_HEAD_INPUT_ROW;
            layout.compute_all_positions = false;
            layout.use_prefill_replay_row_offset = false;
            return layout;
        }

        bool shouldForceDecodeEquivalentLMHeadVerifierPrefill(
            const GraphConfig &config,
            DeviceId device,
            const LMHeadInputLayout &layout,
            bool explicit_override)
        {
            return (device.is_cpu() || device.is_cuda() || device.is_rocm()) &&
                   layout.compute_all_positions &&
                   layout.seq_len > 1 &&
                   (config.usesMTPGroupedDecodeEquivalentRows() || explicit_override);
        }

        std::vector<int> resolveRowIndexedLogitRows(
            const GraphConfig &config,
            int row_count,
            int total_tokens,
            const char *context)
        {
            std::vector<int> selected_rows;
            if (config.row_indexed_logits_selected_rows.empty())
            {
                selected_rows.reserve(static_cast<size_t>(row_count));
                for (int row = 0; row < row_count; ++row)
                    selected_rows.push_back(row);
            }
            else
            {
                selected_rows = config.row_indexed_logits_selected_rows;
                if (static_cast<int>(selected_rows.size()) != row_count)
                {
                    LOG_ERROR("[ParticipantGraphCore] " << context
                                                        << " row plan length " << selected_rows.size()
                                                        << " does not match row_count=" << row_count);
                    throw std::runtime_error("row-indexed all-position logits row plan length mismatch");
                }
            }

            for (int row : selected_rows)
            {
                if (row < 0 || row >= total_tokens)
                {
                    LOG_ERROR("[ParticipantGraphCore] " << context
                                                        << " row plan selected row " << row
                                                        << " outside verifier token range 0.." << (total_tokens - 1));
                    throw std::runtime_error("row-indexed all-position logits row plan out of range");
                }
            }
            return selected_rows;
        }

        bool rowIndexedLogitsCoverFullPhysicalInput(
            const GraphConfig &config,
            int row_count,
            int total_tokens)
        {
            if (row_count <= 0 || row_count != total_tokens)
                return false;
            if (config.row_indexed_logits_selected_rows.empty())
                return true;
            if (static_cast<int>(config.row_indexed_logits_selected_rows.size()) != total_tokens)
                return false;
            for (int row = 0; row < total_tokens; ++row)
            {
                if (config.row_indexed_logits_selected_rows[static_cast<size_t>(row)] != row)
                    return false;
            }
            return true;
        }

        std::unique_ptr<ParticipantModelInvocationPrefix> invokeModelPrefix(
            const ParticipantForwardHooks &hooks,
            ComputeGraph &graph,
            const ForwardInput &input,
            DeviceId device,
            ParticipantInvocationShape shape)
        {
            if (hooks.add_model_invocation_prefix)
                return hooks.add_model_invocation_prefix(graph, input, device, shape);
            return std::make_unique<ParticipantModelInvocationPrefix>();
        }

        TensorBase *resolveEmbeddingDestination(
            const ParticipantForwardHooks &hooks,
            TensorBase *ordinary_trunk)
        {
            return hooks.embedding_destination ? hooks.embedding_destination(ordinary_trunk) : ordinary_trunk;
        }

        BufferId resolveEmbeddingBufferId(const ParticipantForwardHooks &hooks)
        {
            return hooks.embedding_buffer_id ? hooks.embedding_buffer_id() : BufferId::HIDDEN_STATE;
        }
    } // namespace

    // =========================================================================
    // Terminal Row Selection, Final Norm & MTP Publication
    // =========================================================================

    HiddenStateRowsSelectStage::DeviceRowIndexSource
    ParticipantGraphCore::resolveLMHeadDeviceRowIndexSource(
        bool has_request_sequence_lengths) const
    {
        return has_request_sequence_lengths &&
                       config_.row_indexed_logits_selected_rows.empty()
                   ? HiddenStateRowsSelectStage::DeviceRowIndexSource::RequestTerminalLengths
                   : HiddenStateRowsSelectStage::DeviceRowIndexSource::WorkspaceBoundDeviceIndices;
    }

    TensorBase *ParticipantGraphCore::maybeAddLMHeadRowSelect(
        ComputeGraph &graph,
        const std::string &dependency_node,
        TensorBase *final_norm_output,
        int total_tokens,
        int real_seq_len,
        int bucket_seq_len,
        DeviceId device,
        std::string &dependency_out,
        const int32_t *request_sequence_lengths_device,
        int request_row_stride,
        BufferId input_buffer_id) const
    {
        dependency_out = dependency_node;

        if (config_.compute_all_position_logits)
        {
            if (!config_.compute_row_indexed_logits)
                return final_norm_output;

            const int row_count = config_.row_indexed_logits_row_count;
            if (rowIndexedLogitsCoverFullPhysicalInput(config_, row_count, total_tokens))
                return final_norm_output;

            TensorBase *scratch_rows = buffers_.layer_buffers.get(BufferId::LM_HEAD_INPUT_ROWS);
            if (!scratch_rows)
            {
                LOG_ERROR("[ParticipantGraphCore] Row-indexed all-position logits require lm_head_input_rows scratch buffer");
                throw std::runtime_error("row-indexed all-position logits scratch buffer missing");
            }
            const int scratch_row_capacity = static_cast<int>(scratch_rows->rows());
            if (row_count <= 0 ||
                row_count > total_tokens ||
                row_count > scratch_row_capacity)
            {
                LOG_ERROR("[ParticipantGraphCore] Row-indexed all-position logits require "
                          << "1..min(scratch_rows,total_tokens) rows, got " << row_count
                          << " for total_tokens=" << total_tokens
                          << " scratch_rows=" << scratch_row_capacity);
                throw std::runtime_error("invalid row-indexed all-position logits row count");
            }

            std::vector<int> selected_rows = resolveRowIndexedLogitRows(
                config_, row_count, total_tokens, "LM-head row-select");

            HiddenStateRowsSelectStage::Params row_params;
            row_params.input = final_norm_output;
            row_params.output = scratch_rows;
            row_params.seq_len = total_tokens;
            row_params.d_model = config_.d_model;
            row_params.selected_row_count = row_count;
            row_params.selected_row_indices = std::move(selected_rows);
            row_params.device_id = device;
            row_params.input_buffer_id = input_buffer_id;
            row_params.output_buffer_id = BufferId::LM_HEAD_INPUT_ROWS;
            if (device.is_gpu())
            {
                const bool has_explicit_verifier_rows =
                    !config_.row_indexed_logits_selected_rows.empty();
                row_params.device_row_index_source =
                    resolveLMHeadDeviceRowIndexSource(request_sequence_lengths_device != nullptr);
                if (!has_explicit_verifier_rows &&
                    row_params.device_row_index_source ==
                        HiddenStateRowsSelectStage::DeviceRowIndexSource::RequestTerminalLengths)
                {
                    row_params.request_sequence_lengths_device = request_sequence_lengths_device;
                    row_params.request_row_stride = request_row_stride;
                }
                else
                {
                    row_params.workspace_buffer_name = MTPSpecDecodeWorkspaceBuffers::VERIFIER_LOGIT_ROWS;
                }
            }

            graph.addNode("lm_head_rows_select",
                          ComputeStageFactory::createHiddenStateRowsSelect(row_params),
                          device);
            graph.addDependency("lm_head_rows_select", dependency_node);
            dependency_out = "lm_head_rows_select";
            return scratch_rows;
        }

        const bool bucketed_prefill = bucket_seq_len > 0 && bucket_seq_len == total_tokens && total_tokens > 1;
        if (!bucketed_prefill)
            return final_norm_output;

        TensorBase *scratch_row = buffers_.layer_buffers.get(BufferId::LM_HEAD_INPUT_ROW);
        if (!scratch_row)
        {
            LOG_ERROR("[ParticipantGraphCore] Bucketed prefill LM head requires lm_head_input_row scratch buffer");
            throw std::runtime_error("Bucketed prefill LM head row-select scratch buffer missing");
        }

        const int initial_real_seq_len = real_seq_len > 0 ? real_seq_len : total_tokens;
        HiddenStateRowSelectStage::Params row_params;
        row_params.input = final_norm_output;
        row_params.output = scratch_row;
        row_params.seq_len = total_tokens;
        row_params.d_model = config_.d_model;
        row_params.selected_row_idx = initial_real_seq_len - 1;
        row_params.device_id = device;
        row_params.input_buffer_id = input_buffer_id;
        row_params.output_buffer_id = BufferId::LM_HEAD_INPUT_ROW;
        if (device.is_gpu())
        {
            if (!request_sequence_lengths_device ||
                request_row_stride != total_tokens)
            {
                throw std::runtime_error(
                    "Bucketed GPU LM-head row selection requires the exact "
                    "device-resident request length and padded row stride");
            }
            row_params.selection_policy =
                HiddenStateRowSelectStage::SelectionPolicy::DeviceResidentRequestLength;
            row_params.request_sequence_length_device = request_sequence_lengths_device;
        }
        else
        {
            row_params.selection_policy =
                HiddenStateRowSelectStage::SelectionPolicy::DynamicDeviceScalar;
        }

        graph.addNode("lm_head_row_select",
                      ComputeStageFactory::createHiddenStateRowSelect(row_params),
                      device);
        graph.addDependency("lm_head_row_select", dependency_node);
        dependency_out = "lm_head_row_select";
        return scratch_row;
    }

    std::string ParticipantGraphCore::addFinalNormToGraph(
        ComputeGraph &graph,
        TensorBase *hidden,
        TensorBase *normalized_out,
        const std::string &prev_node,
        int n_tokens,
        DeviceId device,
        BufferId input_buffer_id,
        const int32_t *sequence_lengths_device,
        const ParticipantForwardHooks *hooks) const
    {
        if (hooks && hooks->add_final_norm)
        {
            return hooks->add_final_norm(
                graph, hidden, normalized_out, prev_node, n_tokens,
                device, input_buffer_id, sequence_lengths_device);
        }

        RMSNormStage::Params norm_params;
        norm_params.input = hidden;
        norm_params.output = normalized_out;
        norm_params.gamma = modelFinalNorm();
        norm_params.eps = config_.rms_norm_eps;
        norm_params.seq_len = n_tokens;
        norm_params.device_id = device;
        norm_params.input_buffer_id = input_buffer_id;
        norm_params.output_buffer_id = BufferId::NORMALIZED;

        const std::string norm_dependency =
            (hooks && hooks->maybe_add_final_norm_diagnostic_checkpoint)
                ? hooks->maybe_add_final_norm_diagnostic_checkpoint(
                      graph, "final_norm_input", hidden, input_buffer_id,
                      prev_node, n_tokens, device, sequence_lengths_device)
                : prev_node;
        graph.addNode("final_norm",
                      ComputeStageFactory::createRMSNorm(norm_params),
                      device);

        if (!norm_dependency.empty())
            graph.addDependency("final_norm", norm_dependency);

        return (hooks && hooks->maybe_add_final_norm_diagnostic_checkpoint)
                   ? hooks->maybe_add_final_norm_diagnostic_checkpoint(
                         graph, "final_norm_output", normalized_out, BufferId::NORMALIZED,
                         "final_norm", n_tokens, device, sequence_lengths_device)
                   : std::string("final_norm");
    }

    ParticipantGraphCore::TerminalHeadInput
    ParticipantGraphCore::addStandardTerminalHeadInputToGraph(
        ComputeGraph &graph,
        const ForwardInput &input,
        const std::string &upstream,
        DeviceId device,
        const ParticipantForwardHooks *hooks) const
    {
        TensorBase *source = (config_.isHybridQ16() && buffers_.layer_buffers.residual)
                                 ? buffers_.layer_buffers.residual
                                 : buffers_.current_hidden;
        const BufferId source_id = source == buffers_.layer_buffers.residual
                                       ? BufferId::RESIDUAL
                                       : BufferId::HIDDEN_STATE;
        TensorBase *const normalized = buffers_.layer_buffers.normalized;
        const int rows = input.batch_size * input.seq_len;
        const auto norm = addFinalNormToGraph(
            graph, source, normalized, upstream, rows, device,
            source_id, input.sequence_lengths_device, hooks);
        std::string producer = norm;
        TensorBase *const selected = maybeAddLMHeadRowSelect(
            graph, norm, normalized, rows,
            input.real_seq_len, input.bucket_seq_len, device, producer,
            input.sequence_lengths_device, input.seq_len);
        return {.rows = selected, .producer = std::move(producer)};
    }

    std::string ParticipantGraphCore::addMTPVerifierOutcomeToGraph(
        ComputeGraph &graph,
        const std::string &dependency_node,
        TensorBase *logits,
        int verifier_row_count,
        DeviceId device) const
    {
        const MTPVerifierOutcomeGraphMode mode = config_.mtp_verifier_outcome_graph_mode;
        if (mode == MTPVerifierOutcomeGraphMode::Disabled)
            return dependency_node;

        if (!config_.grouped_mtp_verifier ||
            !config_.compute_all_position_logits ||
            !config_.compute_row_indexed_logits)
        {
            throw std::runtime_error(
                "MTP verifier outcome graph mode requires the explicit grouped, "
                "all-position, row-indexed verifier policy");
        }
        if (!device.is_gpu())
        {
            if (mode == MTPVerifierOutcomeGraphMode::Greedy)
                return dependency_node;
            throw std::runtime_error("Graph-owned MTP verifier outcomes are GPU-only");
        }
        if (mode != MTPVerifierOutcomeGraphMode::Greedy)
            throw std::runtime_error("Requested MTP verifier outcome graph mode is not implemented");
        if (!logits || verifier_row_count <= 0 ||
            verifier_row_count != config_.row_indexed_logits_row_count ||
            !config_.mtp_verifier_outcome_graph_binding.validForGreedy())
        {
            throw std::runtime_error(
                "Greedy MTP verifier outcome graph has malformed geometry or persistent device bindings");
        }
        if (config_.mtp_verifier_outcome_ownership !=
            MTPVerifierOutcomeOwnershipPolicy::ParticipantLocal)
        {
            throw std::runtime_error(
                "Graph-owned MTP verifier outcomes require an explicit participant-local ownership policy");
        }

        const bool multi_participant_tp = config_.tp_ctx && config_.tp_ctx->degree() > 1;
        const auto *producer = graph.getNode(dependency_node);
        const auto *native_gather = producer
                                        ? dynamic_cast<const NativeVocabularyAllGatherStage *>(producer->stage.get())
                                        : nullptr;
        const bool participant_full_vocabulary =
            config_.mtpParticipantOwnsFullVocabulary() ||
            (native_gather && native_gather->params().full_logits == logits &&
             native_gather->params().vocabulary == config_.vocab_size);
        if (multi_participant_tp && !participant_full_vocabulary)
        {
            throw std::runtime_error(
                "Participant-local MTP outcomes require a complete verifier head on every TP participant");
        }

        MTPVerifierOutcomeStage::Params params{
            .device_id = device,
            .logits = logits,
            .mode = mode,
            .binding = config_.mtp_verifier_outcome_graph_binding,
            .verifier_row_count = verifier_row_count,
            .vocab_size = config_.vocab_size,
            .ownership_policy = config_.mtp_verifier_outcome_ownership,
            .participant_full_vocabulary = participant_full_vocabulary,
            .shard_argmax_participants =
                (native_gather &&
                 native_gather->params().payload_mode ==
                     NativeVocabularyAllGatherStage::PayloadMode::ShardArgmaxPairs &&
                 native_gather->params().tp_ctx)
                    ? native_gather->params().tp_ctx->degree()
                    : 0,
            .stage_name = "mtp_verifier_outcome",
        };
        graph.addNode(
            params.stage_name,
            ComputeStageFactory::createMTPVerifierOutcome(params),
            device);
        graph.addDependency(params.stage_name, dependency_node);
        return params.stage_name;
    }

    void ParticipantGraphCore::sealInferenceTransactionGraph(
        ComputeGraph &graph,
        const std::string &terminal_node) const
    {
        if (!graph.getNode(terminal_node))
        {
            throw std::out_of_range(
                "Cannot seal inference transaction at missing graph node '" +
                terminal_node + "'");
        }

        graph.setTerminalNode(terminal_node);
        if (!requiresHeterogeneousTicketSegmentation(graph.nativeCaptureEnvelope()))
            return;

        graph.setHeterogeneousTicketUnitContract(
            terminal_node,
            GraphHeterogeneousTicketUnitContract{
                .identity = "heterogeneous_ticket_transaction_terminal",
                .disposition = GraphHeterogeneousTicketUnitDisposition::TransactionTerminal,
            });
    }

    std::string ParticipantGraphCore::maybeAddShiftedMTPPrefillTransaction(
        ComputeGraph &graph,
        const ForwardInput &input,
        const std::string &dependency_node,
        DeviceId device,
        IGraphBuilder *owner) const
    {
        if (!input.shifted_mtp_prefill.has_value())
            return dependency_node;

        if (!owner)
            throw std::logic_error("Shifted MTP prefill transaction requires an owning IGraphBuilder");

        const auto &binding = *input.shifted_mtp_prefill;
        if (input.batch_size <= 0 || input.seq_len <= 0 ||
            input.batch_size > std::numeric_limits<int>::max() / input.seq_len)
            throw std::invalid_argument("Shifted MTP residual packing requires positive representable request rows");
        const int total_tokens = input.batch_size * input.seq_len;
        const bool main_prefill =
            input.execution_phase == ForwardExecutionPhase::Prefill &&
            input.state_transaction == ForwardStateTransaction::Ordinary;
        const bool restored_prefix_decode_bridge =
            input.execution_phase == ForwardExecutionPhase::Decode &&
            input.state_transaction == ForwardStateTransaction::RestoredPrefixMTPDecodeBridge &&
            input.batch_size == 1 && input.seq_len == 1;
        if (!device.is_gpu() ||
            (input.execution_role != ForwardExecutionRole::MainInference &&
             !(restored_prefix_decode_bridge &&
               input.execution_role == ForwardExecutionRole::MTPCondition)) ||
            (!main_prefill && !restored_prefix_decode_bridge) ||
            total_tokens <= 0 ||
            !binding.validForRequestCount(input.batch_size) ||
            config_.mtp_shifted_prefill_hidden_publication !=
                MTPShiftedPrefillHiddenPublicationPolicy::GraphIntegratedKVTransaction)
        {
            throw std::runtime_error(
                "GPU shifted MTP transaction requires a complete typed main-prefill or restored-prefix decode binding");
        }
        if (weight_bindings_.mtp.empty() || weight_bindings_.mtp.depths.empty())
        {
            throw std::runtime_error(
                "GPU shifted MTP prefill requires depth-zero MTP weight bindings");
        }
        if (!buffers_.current_hidden || !binding.terminal_hidden_archive)
            throw std::invalid_argument("Shifted MTP residual packing requires source and terminal archive owners");

        const ResidualRowGeometry residual_rows(config_.residualWidth());
        (void)residual_rows.bytesForRows(buffers_.current_hidden->shape(), total_tokens);
        (void)residual_rows.bytesForRows(binding.terminal_hidden_archive->shape(), input.batch_size);
        const auto compute_shape = buffers_.layer_buffers.normalized
                                       ? std::span<const std::size_t>(buffers_.layer_buffers.normalized->shape())
                                       : std::span<const std::size_t>{};
        const auto wide_shape = binding.output.norm_hidden
                                    ? std::span<const std::size_t>(binding.output.norm_hidden->shape())
                                    : std::span<const std::size_t>{};
        const auto scratch = residual_rows.scratchSource(config_.d_model, compute_shape, wide_shape, total_tokens);
        const bool wide = scratch == ResidualRowGeometry::ScratchSource::ResidualRows;
        TensorBase *packed_hidden = wide ? binding.output.norm_hidden : buffers_.layer_buffers.normalized;
        const BufferId packed_hidden_id = wide ? BufferId::MTP_NORM_HIDDEN : BufferId::NORMALIZED;

        const std::string prepare_node = "mtp_shifted_prefill_prepare_and_archive";
        HiddenStateRowsSelectStage::Params prepare_params{
            .device_id = device,
            .input = buffers_.current_hidden,
            .output = packed_hidden,
            .seq_len = total_tokens,
            .d_model = residual_rows.columns(),
            .selected_row_count = total_tokens,
            .input_buffer_id = BufferId::HIDDEN_STATE,
            .output_buffer_id = packed_hidden_id,
            .device_row_index_source =
                HiddenStateRowsSelectStage::DeviceRowIndexSource::ShiftedPrefillTransaction,
            .request_sequence_lengths_device = binding.request_segment_lengths_device,
            .request_row_stride_source =
                HiddenStateRowsSelectStage::RequestRowStrideSource::ExternalDeviceScalar,
            .request_row_stride_device = binding.request_row_stride_device,
            .input_token_ids_device = binding.request_token_ids_device,
            .input_position_ids_device = binding.request_position_ids_device,
            .shifted_token_ids_output_device = binding.shifted_token_ids_device,
            .shifted_position_ids_output_device = binding.shifted_position_ids_device,
            .shifted_cache_origin = config_.mtpShiftedCacheOrigin(),
            .shifted_append_lengths_output_device = binding.append_lengths_device,
            .terminal_hidden_archive = binding.terminal_hidden_archive,
            .main_cached_tokens_by_request = binding.main_cached_tokens_device,
            .shifted_cached_tokens_by_request = binding.shifted_cached_tokens_device,
            .request_count = input.batch_size,
            .terminal_hidden_archive_buffer_id = BufferId::PREFIX_TERMINAL_HIDDEN,
        };
        graph.addNode(
            prepare_node,
            ComputeStageFactory::createHiddenStateRowsSelect(std::move(prepare_params)),
            device);
        graph.addDependency(prepare_node, dependency_node);

        MTPForwardInput mtp_input{
            .draft_token_ids = nullptr,
            .draft_token_ids_device = binding.shifted_token_ids_device,
            .terminal_hidden = packed_hidden,
            .kv_cache = binding.kv_cache,
            .position_ids = nullptr,
            .position_ids_device = binding.shifted_position_ids_device,
            .sequence_lengths = nullptr,
            .sequence_lengths_device = binding.append_lengths_device,
            .batch_size = input.batch_size,
            .seq_len = input.seq_len,
            .first_sequence_index = 0,
            .device_state_publication_stream = input.device_state_publication_stream,
            .device = device,
            .terminal_hidden_buffer_id = packed_hidden_id,
            .kv_cache_only = true,
            .graph_submission_intent = input.graph_submission_intent,
        };
        MTPForwardOutput mtp_output = binding.output;
        ComputeGraph mtp_kv_graph = owner->buildMTPGraph(
            /*depth_idx=*/0,
            weight_bindings_.mtp.depths.front(),
            mtp_input,
            mtp_output);
        if (mtp_kv_graph.size() == 0 || mtp_kv_graph.terminalNode().empty())
        {
            throw std::runtime_error(
                "GPU shifted MTP prefill produced an empty depth-zero KV graph");
        }
        const std::string transaction_terminal = mtp_kv_graph.terminalNode();
        graph.merge(std::move(mtp_kv_graph), prepare_node);
        graph.setTerminalNode(transaction_terminal);
        return transaction_terminal;
    }

    std::string ParticipantGraphCore::maybeAddMTPMainTerminalHiddenPublication(
        ComputeGraph &graph,
        const ForwardInput &input,
        const std::string &dependency_node,
        DeviceId device) const
    {
        if (!input.mtp_main_terminal_hidden.has_value())
            return dependency_node;

        const auto &binding = *input.mtp_main_terminal_hidden;
        const int total_tokens = input.batch_size * input.seq_len;
        if (input.shifted_mtp_prefill.has_value() ||
            input.execution_phase != ForwardExecutionPhase::Decode ||
            (input.execution_role != ForwardExecutionRole::MainInference &&
             input.execution_role != ForwardExecutionRole::MTPCondition) ||
            !binding.validForRequestCount(input.batch_size) ||
            binding.source_row_start + binding.request_count > total_tokens ||
            !buffers_.current_hidden ||
            buffers_.current_hidden->native_type() != TensorType::FP32 ||
            buffers_.current_hidden->rows() < static_cast<size_t>(total_tokens) ||
            binding.terminal_hidden_archive->native_type() != TensorType::FP32 ||
            binding.terminal_hidden_archive->rows() < static_cast<size_t>(binding.request_count) ||
            binding.terminal_hidden_archive->cols() < static_cast<size_t>(config_.residualWidth()))
        {
            throw std::runtime_error(
                "MTP main decode requires a complete graph-integrated terminal-hidden publication binding");
        }

        std::vector<int> selected_rows(static_cast<size_t>(binding.request_count));
        std::iota(selected_rows.begin(), selected_rows.end(), binding.source_row_start);
        HiddenStateRowsSelectStage::Params params{
            .device_id = device,
            .input = buffers_.current_hidden,
            .output = binding.terminal_hidden_archive,
            .seq_len = total_tokens,
            .d_model = config_.residualWidth(),
            .selected_row_count = binding.request_count,
            .selected_row_indices = std::move(selected_rows),
            .input_buffer_id = BufferId::HIDDEN_STATE,
            .output_buffer_id = BufferId::PREFIX_TERMINAL_HIDDEN,
            .device_row_index_source =
                device.is_gpu()
                    ? HiddenStateRowsSelectStage::DeviceRowIndexSource::FixedContiguousRange
                    : HiddenStateRowsSelectStage::DeviceRowIndexSource::StageOwnedIndices,
            .fixed_contiguous_row_start = binding.source_row_start,
        };
        constexpr const char *publication_node = "mtp_main_terminal_hidden_publish";
        graph.addNode(
            publication_node,
            ComputeStageFactory::createHiddenStateRowsSelect(std::move(params)),
            device);
        graph.addDependency(publication_node, dependency_node);
        graph.setTerminalNode(publication_node);
        return publication_node;
    }

    TensorBase *ParticipantGraphCore::canonicalMainLogitsDestination(
        const ForwardInput &input, bool column_parallel) const
    {
        auto *source = graphLMHeadOutput(column_parallel);
        if (!input.mtp_main_terminal_logits)
            return source;
        return source == buffers_.logits_local
                   ? input.mtp_main_terminal_logits->local
                   : input.mtp_main_terminal_logits->full;
    }

    std::string ParticipantGraphCore::maybeAddMTPMainTerminalLogitsPublication(
        ComputeGraph &graph, const ForwardInput &input,
        const std::string &dependency_node, DeviceId device,
        bool column_parallel, bool all_positions) const
    {
        if (!input.mtp_main_terminal_logits)
            return dependency_node;
        const auto &binding = *input.mtp_main_terminal_logits;
        auto *source = graphLMHeadOutput(column_parallel);
        const bool local = source == buffers_.logits_local;
        auto *destination = canonicalMainLogitsDestination(input, column_parallel);
        const int columns = local ? binding.local_columns : binding.full_columns;
        const int source_rows = all_positions ? input.batch_size * input.seq_len : input.batch_size;
        const int first_row = all_positions ? input.seq_len - 1 : 0;
        if (!device.is_gpu() || input.execution_phase != ForwardExecutionPhase::Decode ||
            (input.execution_role != ForwardExecutionRole::MainInference &&
             input.execution_role != ForwardExecutionRole::MTPCondition) ||
            !binding.validForRequestCount(input.batch_size) || !source || !destination ||
            columns <= 0 || source->native_type() != TensorType::FP32 ||
            destination->native_type() != TensorType::FP32 ||
            source->rows() < source_rows || source->cols() < columns ||
            destination->rows() < 1 || destination->cols() < columns ||
            source->cols() > std::numeric_limits<int>::max() || destination->cols() > std::numeric_limits<int>::max() ||
            (input.seq_len != 1 && input.batch_size != 1))
        {
            throw std::logic_error("MTP canonical logits require the original live vocabulary surface and physical row strides");
        }
        if (source == destination)
            return dependency_node;
        HiddenStateRowsSelectStage::Params params;
        params.device_id = device;
        params.input = source;
        params.output = destination;
        params.seq_len = source_rows;
        params.d_model = columns;
        params.selected_row_count = 1;
        params.device_row_index_source = HiddenStateRowsSelectStage::DeviceRowIndexSource::FixedContiguousRange;
        params.fixed_contiguous_row_start = first_row;
        params.input_buffer_id = logitsBufferId(local, all_positions);
        params.output_buffer_id = local ? BufferId::LOGITS_LOCAL : BufferId::LOGITS;
        params.row_copy_policy.source_stride = static_cast<int>(source->cols());
        params.row_copy_policy.destination_stride = static_cast<int>(destination->cols());
        constexpr const char *name = "mtp_main_terminal_logits_publish";
        graph.addNode(name, ComputeStageFactory::createHiddenStateRowsSelect(std::move(params)), device);
        graph.addDependency(name, dependency_node);
        graph.setTerminalNode(name);
        return name;
    }

    // =========================================================================
    // Parameterized Forward Graph Shells
    // =========================================================================

    ComputeGraph ParticipantGraphCore::buildForwardGraph(
        const ForwardInput &input,
        ForwardOutput &output,
        const ParticipantForwardHooks &hooks)
    {
        const int total_tokens = input.batch_size * input.seq_len;
        ForwardExecutionPhaseScope execution_phase_scope(*this, input.execution_phase);
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);
        // Declared before any LM head layout is described, so every row projects logits.
        struct ServingGroupDecodeScope
        {
            bool &active;
            const bool previous;
            ServingGroupDecodeScope(bool &flag, bool value) : active(flag), previous(flag) { active = value; }
            ~ServingGroupDecodeScope() { active = previous; }
        } serving_group_scope(
            config_.serving_group_decode,
            (input.pooled_kv_group && input.pooled_kv_group->size() > 1) || (input.paged_body && (input.batch_size > 1 || input.paged_body->binding().width > 1)));
        ServingGroupDecodeScope serving_piece_scope(config_.serving_prompt_piece,
            input.paged_body && input.paged_body->binding().width == 1 && input.batch_size == 1 && input.seq_len > 1 && input.seq_len <= kServingDecodeRows);

        ForwardInput forward_input = input;
        ForwardOutput forward_output;
        forward_output.logits = output.logits;
        forward_output.hidden = output.hidden;

        const bool previous_rehydration_scope = prefix_runtime_rehydration_graph_active_;
        prefix_runtime_rehydration_graph_active_ = forward_input.rehydrate_prefix_runtime_on_device;
        ComputeGraph graph;
        try
        {
            graph = hooks.owner
                        ? hooks.owner->buildFullForwardGraph(forward_input, forward_output)
                        : buildFullForwardGraph(forward_input, forward_output, hooks);
            prefix_runtime_rehydration_graph_active_ = previous_rehydration_scope;
        }
        catch (...)
        {
            prefix_runtime_rehydration_graph_active_ = previous_rehydration_scope;
            throw;
        }

        output.logits = forward_output.logits;
        output.hidden = forward_output.hidden;
        return graph;
    }

    ComputeGraph ParticipantGraphCore::buildLayerGraph(
        const LayerContext &ctx,
        const ParticipantForwardHooks &hooks)
    {
        DecodeReplicatedDenseScope decode_dense_scope(*this, ctx.seq_len * ctx.batch_size);

        const int max_layers = config_.total_n_layers > 0 ? config_.total_n_layers : config_.n_layers;
        if (ctx.layer_idx < 0 || ctx.layer_idx >= max_layers)
        {
            LOG_ERROR("[ParticipantGraphCore::buildLayerGraph] Invalid layer index: " << ctx.layer_idx);
            return ComputeGraph{};
        }

        if (!hasLayerWeightSource())
        {
            LOG_ERROR("[ParticipantGraphCore::buildLayerGraph] Layer weight accessor not set");
            return ComputeGraph{};
        }

        if (!hooks.build_attention || !hooks.build_ffn)
            throw std::logic_error("ParticipantGraphCore::buildLayerGraph requires attention and FFN builders");

        LayerWeights layer_weights = layerWeightsForGraph(ctx.layer_idx);

        ComputeGraph attn_graph = hooks.build_attention(
            layer_weights, buffers_.layer_buffers, ctx.layer_idx, ctx.seq_len,
            ctx.batch_size, ctx.kv_cache, ctx.position_ids, ctx.device,
            ctx.sequence_lengths, ctx.position_ids_device,
            ctx.sequence_lengths_device);

        ComputeGraph ffn_graph = hooks.build_ffn(
            layer_weights, buffers_.layer_buffers, ctx.layer_idx, ctx.seq_len,
            ctx.batch_size, ctx.device,
            ctx.device_state_publication_stream,
            ctx.sequence_lengths_device,
            static_cast<const int32_t *>(ctx.position_ids_device));

        std::string attn_last = attn_graph.terminalNode();
        const std::string ffn_last = ffn_graph.terminalNode().empty() ? attn_last : ffn_graph.terminalNode();
        attn_graph.merge(std::move(ffn_graph), attn_last);
        attn_graph.setTerminalNode(ffn_last);
        if (hooks.post_layer_composition)
            hooks.post_layer_composition(attn_graph, {ctx.layer_idx, ctx.device, {}, attn_last, ffn_last});

        return attn_graph;
    }

    ComputeGraph ParticipantGraphCore::buildFullForwardGraph(
        const ForwardInput &input,
        ForwardOutput &output,
        const ParticipantForwardHooks &hooks)
    {
        ColdForwardBuildTiming setup_timing(config_.default_device);
        ForwardInputConstructionScope model_input_scope(*this, input);
        const int total_tokens = input.batch_size * input.seq_len;
        PrefillCollectiveRowsScope collective_rows_scope(*this, input);
        ForwardExecutionPhaseScope execution_phase_scope(*this, input.execution_phase);
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);

        LOG_DEBUG("[ParticipantGraphCore] Building full forward graph: "
                  << "batch_size=" << input.batch_size
                  << ", seq_len=" << input.seq_len);

        if (!modelEmbeddingTable() || (!config_.usesResidualTrunk() && !modelFinalNorm()) || !modelLMHead())
        {
            LOG_ERROR("[ParticipantGraphCore] Weights not set! Call setWeights() first.");
            throw std::runtime_error("Model weights not initialized");
        }

        if (!buffers_.current_hidden || !buffers_.logits)
        {
            LOG_ERROR("[ParticipantGraphCore] Buffers not set! Call setBuffers() first.");
            throw std::runtime_error("Model buffers not initialized");
        }

        beginForwardGraphSpecialization(config_.default_device);

        DeviceId device = config_.default_device;
        ComputeGraph graph;
        auto invocation_prefix = invokeModelPrefix(hooks, graph, input, config_.default_device, ParticipantInvocationShape::FullLocal);

        TensorBase *embed_output = (buffers_.layer_buffers.residual && config_.isHybridQ16())
                                       ? buffers_.layer_buffers.residual
                                       : buffers_.current_hidden;
        embed_output = resolveEmbeddingDestination(hooks, embed_output);
        const BufferId embed_buffer_id = resolveEmbeddingBufferId(hooks);

        const int32_t *const embed_live_rows =
            device.is_cuda() && input.sequence_lengths_device &&
                    (input.serving_piece_rows_device || config_.grouped_mtp_verifier)
                ? input.sequence_lengths_device
                : nullptr;

        EmbeddingStage::Params embed_params;
        embed_params.embed_table = modelEmbeddingTable();
        embed_params.token_ids = input.token_ids;
        embed_params.token_ids_device = input.token_ids_device;
        embed_params.live_rows_device = embed_live_rows;
        embed_params.output = embed_output;
        embed_params.num_tokens = total_tokens;
        embed_params.d_model = config_.d_model;
        embed_params.vocab_size = config_.vocab_size;
        embed_params.vocab_offset = embeddingVocabOffsetForCurrentGraph(config_.default_device);
        embed_params.local_vocab_size = modelEmbeddingTable() ? static_cast<int>(modelEmbeddingTable()->rows()) : 0;
        embed_params.device_id = config_.default_device;
        embed_params.output_buffer_id = embed_buffer_id;
        embed_params.mpi_ctx = mpi_ctx_.get();
        embed_params.prepared_ref = preparedRefForGraphWeight(modelEmbeddingBinding(), config_.default_device);
        embed_params.prepared_store = prepared_weight_store_;

        graph.addNode("embedding", ComputeStageFactory::createEmbedding(embed_params), device);
        if (!invocation_prefix->terminal().empty())
            graph.addDependency("embedding", invocation_prefix->terminal());

        const bool embedding_is_sharded = usesVocabParallelEmbeddingForCurrentGraph();
        bool embedding_allreduce_added = false;
        if (embedding_is_sharded && needsTPAllreduce())
        {
            const size_t allreduce_count = static_cast<size_t>(total_tokens) * config_.d_model;
            auto allreduce_stage = createTPAllreduceStage(
                embed_output, allreduce_count, device, -1,
                /*is_attention=*/false, "embedding_allreduce",
                embed_buffer_id, {}, std::nullopt, std::nullopt, std::nullopt,
                embed_live_rows
                    ? std::optional<NativeCollectiveRows>(
                          NativeCollectiveRows(DeviceRowRange::deviceCounted(total_tokens, embed_live_rows), config_.d_model))
                    : std::nullopt);
            if (allreduce_stage)
            {
                graph.addNode("embedding_allreduce", std::move(allreduce_stage), device);
                graph.addDependency("embedding_allreduce", "embedding");
                embedding_allreduce_added = true;
            }
        }

        std::string prev_node = embedding_allreduce_added ? "embedding_allreduce" : "embedding";
        if (hooks.maybe_add_embedding_diagnostic_checkpoints)
        {
            prev_node = hooks.maybe_add_embedding_diagnostic_checkpoints(
                graph, embed_output, embed_buffer_id, prev_node, total_tokens, device);
        }

        bool terminal_layer_trimmed = false;
        TensorBase *lm_head_input = buffers_.layer_buffers.normalized;
        std::string lm_head_dependency;
        std::optional<std::string> custom_trunk_terminal =
            hooks.build_custom_trunk_and_final_norm
                ? hooks.build_custom_trunk_and_final_norm(graph, input, embed_output, prev_node, total_tokens, device)
                : std::nullopt;
        if (custom_trunk_terminal)
        {
            prev_node = *custom_trunk_terminal;
            lm_head_dependency = prev_node;
            lm_head_input = maybeAddLMHeadRowSelect(
                graph,
                prev_node,
                buffers_.layer_buffers.normalized,
                total_tokens,
                input.real_seq_len,
                input.bucket_seq_len,
                device,
                lm_head_dependency,
                input.sequence_lengths_device,
                input.seq_len);
        }
        else
        {
            if (hooks.add_embedding_trunk_expansion)
            {
                prev_node = hooks.add_embedding_trunk_expansion(
                    graph, embed_output, buffers_.current_hidden, prev_node, total_tokens, device);
            }

            const int *position_ids =
                validatedHostPositionRows(input, "Forward graph");

            if (!hasLayerWeightSource())
            {
                LOG_ERROR("[ParticipantGraphCore] Layer weight accessor not set!");
                throw std::runtime_error("Model layer weight accessor not initialized");
            }
            if (!hooks.build_attention || !hooks.build_ffn)
                throw std::logic_error("Forward graph requires attention and FFN builders");

            for (int layer = 0; layer < config_.n_layers; ++layer)
            {
                if (hooks.add_model_layer_input)
                    prev_node = hooks.add_model_layer_input(graph, input, layer, device, prev_node, *invocation_prefix);

                auto category_started = setup_timing.begin();
                LayerWeights layer_weights = layerWeightsForGraph(layer);
                setup_timing.end(0, category_started);
                category_started = setup_timing.begin();

                ComputeGraph attn_graph = hooks.build_attention(
                    layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                    input.batch_size, input.kv_cache, position_ids, device,
                    input.sequence_lengths, input.position_ids_device,
                    input.sequence_lengths_device);

                setup_timing.end(1, category_started);
                category_started = setup_timing.begin();

                std::string attn_last = attn_graph.terminalNode();
                if (attn_last.empty())
                    attn_last = prev_node;

                graph.merge(std::move(attn_graph), prev_node);

                setup_timing.end(3, category_started);
                category_started = setup_timing.begin();

                std::string ffn_boundary = attn_last;
                bool trimmed_this_layer = false;
                if (hooks.maybe_trim_terminal_layer_prefill)
                {
                    if (auto trimmed_boundary = hooks.maybe_trim_terminal_layer_prefill(
                            graph, input, layer, attn_last, total_tokens, device))
                    {
                        ffn_boundary = std::move(*trimmed_boundary);
                        trimmed_this_layer = true;
                        terminal_layer_trimmed = true;
                    }
                }

                ComputeGraph ffn_graph;
                if (trimmed_this_layer)
                {
                    ForwardInput trimmed_input = input;
                    trimmed_input.seq_len = 1;
                    trimmed_input.real_seq_len = 1;
                    trimmed_input.bucket_seq_len = 0;
                    trimmed_input.sequence_lengths = nullptr;
                    trimmed_input.sequence_lengths_device = nullptr;
                    trimmed_input.position_ids = nullptr;
                    trimmed_input.position_ids_device = nullptr;
                    trimmed_input.device_prefill_chunk.reset();
                    trimmed_input.device_request_query.reset();
                    trimmed_input.execution_phase = ForwardExecutionPhase::Decode;

                    ForwardInputConstructionScope trimmed_input_scope(*this, trimmed_input);
                    PrefillCollectiveRowsScope trimmed_collective_scope(*this, trimmed_input);
                    ForwardExecutionPhaseScope trimmed_phase_scope(*this, ForwardExecutionPhase::Decode);
                    ffn_graph = hooks.build_ffn(
                        layer_weights, buffers_.layer_buffers, layer, /*seq_len=*/1,
                        /*batch_size=*/1, device,
                        input.device_state_publication_stream,
                        /*sequence_lengths_device=*/nullptr,
                        /*position_ids_device=*/nullptr);
                }
                else
                {
                    ffn_graph = hooks.build_ffn(
                        layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                        input.batch_size, device,
                        input.device_state_publication_stream,
                        input.sequence_lengths_device,
                        static_cast<const int32_t *>(input.position_ids_device));
                }

                setup_timing.end(2, category_started);
                category_started = setup_timing.begin();

                std::string ffn_last = ffn_graph.terminalNode();
                if (ffn_last.empty())
                    ffn_last = ffn_boundary;

                graph.merge(std::move(ffn_graph), ffn_boundary);
                if (hooks.post_layer_composition)
                    hooks.post_layer_composition(graph, {layer, device, prev_node, ffn_boundary, ffn_last});

                prev_node = ffn_last;
                setup_timing.end(3, category_started);
            }

            if (terminal_layer_trimmed)
            {
                TensorBase *final_norm_input = (config_.isHybridQ16() && buffers_.layer_buffers.residual)
                                                   ? buffers_.layer_buffers.residual
                                                   : buffers_.current_hidden;
                const BufferId final_norm_input_id =
                    (final_norm_input == buffers_.layer_buffers.residual)
                        ? BufferId::RESIDUAL
                        : BufferId::HIDDEN_STATE;
                ForwardInput trimmed_input = input;
                trimmed_input.seq_len = 1;
                trimmed_input.real_seq_len = 1;
                trimmed_input.bucket_seq_len = 0;
                trimmed_input.sequence_lengths = nullptr;
                trimmed_input.sequence_lengths_device = nullptr;
                trimmed_input.position_ids = nullptr;
                trimmed_input.position_ids_device = nullptr;
                trimmed_input.device_prefill_chunk.reset();
                trimmed_input.device_request_query.reset();
                trimmed_input.execution_phase = ForwardExecutionPhase::Decode;

                ForwardInputConstructionScope trimmed_input_scope(*this, trimmed_input);
                PrefillCollectiveRowsScope trimmed_collective_scope(*this, trimmed_input);
                ForwardExecutionPhaseScope trimmed_phase_scope(*this, ForwardExecutionPhase::Decode);
                prev_node = addFinalNormToGraph(
                    graph,
                    final_norm_input,
                    buffers_.layer_buffers.normalized,
                    prev_node,
                    /*total_tokens=*/1,
                    device,
                    final_norm_input_id,
                    /*sequence_lengths_device=*/nullptr,
                    &hooks);
                lm_head_input = buffers_.layer_buffers.normalized;
                lm_head_dependency = prev_node;
            }
            else
            {
                auto head = hooks.add_terminal_head_input
                                ? hooks.add_terminal_head_input(graph, input, prev_node, device)
                                : addStandardTerminalHeadInputToGraph(graph, input, prev_node, device, &hooks);
                lm_head_input = head.rows;
                lm_head_dependency = std::move(head.producer);
            }
        }

        // LM Head + optional Column-Parallel AllGather + MTP terminal stages
        const bool use_column_parallel = useColumnParallelLMHeadForGraph(buffers_.logits_local);
        TensorBase *lm_head_output = use_column_parallel ? buffers_.logits_local : buffers_.logits;
        const int lm_head_vocab_size = use_column_parallel ? config_.vocab_local : config_.vocab_size;
        LOG_DEBUG("[ParticipantGraphCore] LM head in buildFullForwardGraph: use_column_parallel="
                  << use_column_parallel << " lm_head_vocab_size=" << lm_head_vocab_size);

        const LMHeadInputLayout lm_layout =
            terminal_layer_trimmed
                ? LMHeadInputLayout{
                      .seq_len = 1,
                      .input_buffer_id = BufferId::NORMALIZED,
                      .compute_all_positions = false,
                      .use_prefill_replay_row_offset = false,
                      .verifier_rows = std::nullopt,
                  }
                : describeLMHeadInputLayout(
                      config_, buffers_.layer_buffers, lm_head_input, total_tokens,
                      projectionVerifierRows(device, input.seq_len, input.batch_size, input.sequence_lengths_device),
                      config_.serving_group_decode);

        LMHeadStage::Params lm_params;
        lm_params.hidden_states = lm_head_input;
        lm_params.lm_head_weight = modelLMHeadForGraph(use_column_parallel);
        lm_params.prepared_ref = preparedRefForGraphWeight(
            modelLMHeadBindingForGraph(use_column_parallel), device);
        lm_params.logits = lm_head_output;
        lm_params.seq_len = lm_layout.seq_len;
        lm_params.d_model = config_.d_model;
        lm_params.vocab_size = lm_head_vocab_size;
        lm_params.serial_equivalent_partition_width =
            serialEquivalentLMHeadPartitionWidth(use_column_parallel);
        lm_params.bias_tensor = nullptr;
        lm_params.device_id = config_.default_device;
        lm_params.prepared_store = prepared_weight_store_;
        lm_params.input_buffer_id = lm_layout.input_buffer_id;
        lm_params.output_buffer_id = logitsBufferId(use_column_parallel, lm_layout.compute_all_positions);
        lm_params.use_prefill_replay_row_offset = lm_layout.use_prefill_replay_row_offset;
        lm_params.verifier_row_range = lm_layout.verifier_rows;
        lm_params.compute_all_positions = lm_layout.compute_all_positions;
        lm_params.force_decode_equivalent_verifier_prefill =
            shouldForceDecodeEquivalentLMHeadVerifierPrefill(
                config_, device, lm_layout, hooks.force_decode_equivalent_verifier_lm_head);

        const auto lm_terminal_collective = terminalLogitsCollective(use_column_parallel);
        const auto lm_gather_rows = lm_layout.compute_all_positions
                                        ? lm_layout.verifier_rows.value_or(DeviceRowRange::fullyActive(lm_layout.seq_len))
                                        : DeviceRowRange::fullyActive(1);
        const bool use_cpu_verifier_shard_argmax =
            !device.is_gpu() &&
            buffers_.logits != nullptr &&
            config_.mtp_verifier_outcome_graph_mode == MTPVerifierOutcomeGraphMode::Greedy &&
            lm_layout.compute_all_positions &&
            lm_layout.seq_len >= 2 && lm_layout.seq_len <= 16 &&
            !input.mtp_main_terminal_logits &&
            input.execution_role == ForwardExecutionRole::GroupedMTPVerifier &&
            (!use_column_parallel ||
             (lm_terminal_collective != MTPTerminalLogitsCollective::None &&
              config_.tp_ctx != nullptr &&
              config_.tp_ctx->degree() > 1));
        const bool use_verifier_shard_argmax =
            device.is_gpu() &&
            lm_terminal_collective == MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather &&
            config_.mtp_verifier_outcome_graph_mode == MTPVerifierOutcomeGraphMode::Greedy &&
            config_.mtp_verifier_outcome_ownership == MTPVerifierOutcomeOwnershipPolicy::ParticipantLocal &&
            config_.mtp_verifier_outcome_graph_binding.validForGreedy() &&
            lm_layout.compute_all_positions &&
            lm_layout.seq_len == config_.row_indexed_logits_row_count &&
            !input.mtp_main_terminal_logits &&
            input.execution_role == ForwardExecutionRole::GroupedMTPVerifier;
        const bool single_gpu_ordinary_argmax =
            !use_column_parallel &&
            lm_terminal_collective == MTPTerminalLogitsCollective::None &&
            (!config_.tp_ctx || config_.tp_ctx->degree() == 1);
        const bool use_ordinary_shard_argmax =
            device.is_gpu() &&
            (lm_terminal_collective == MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather ||
             single_gpu_ordinary_argmax) &&
            input.ordinary_compact_shard_argmax &&
            input.ordinary_compact_shard_argmax->valid() &&
            lm_layout.seq_len == 1 &&
            !input.mtp_main_terminal_logits &&
            input.execution_role == ForwardExecutionRole::MainInference;
        if (input.ordinary_compact_shard_argmax && input.ordinary_compact_shard_argmax->valid() &&
            !use_ordinary_shard_argmax)
        {
            throw std::logic_error(
                "Ordinary compact shard-argmax requested but graph terminal layout is ineligible");
        }
        lm_params.lm_head_shadow_screen_policy = config_.lm_head_shadow_screen_policy;
        const bool use_fused_ordinary_lm_head_argmax =
            use_ordinary_shard_argmax && !lm_layout.compute_all_positions;
        if (use_fused_ordinary_lm_head_argmax)
        {
            const auto &binding = *input.ordinary_compact_shard_argmax;
            lm_params.fused_shard_local_argmax = LMHeadStage::FusedShardLocalArgmax{
                .pairs_output = buffers_.logits,
                .vocab_offset = use_column_parallel ? (config_.tp_device_idx * config_.vocab_local) : 0,
                .argmax_partial_values_device = binding.argmax_partial_values_device,
                .argmax_partial_indices_device = binding.argmax_partial_indices_device,
                .argmax_partial_capacity = binding.argmax_partial_capacity,
                .pairs_output_buffer_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
            };
        }

        const bool use_ordinary_shadow_screen =
            use_fused_ordinary_lm_head_argmax &&
            (!lm_layout.verifier_rows.has_value() || !lm_layout.verifier_rows->countOwner()) &&
            LMHeadStage::isPreparedWeightEligibleForShadowScreen(
                config_.lm_head_shadow_screen_policy,
                prepared_weight_store_,
                lm_params.prepared_ref,
                lm_params.serial_equivalent_partition_width,
                lm_params.bias_tensor);
        const char *lm_quant_name = lm_params.lm_head_weight
            ? tensorTypeName(lm_params.lm_head_weight->native_type())
            : nullptr;
        const bool lm_is_native_quant =
            lm_quant_name != nullptr &&
            native_quantised_formats::forQuantType(lm_quant_name) != nullptr;
        const bool lm_wider_than_q4_shadow =
            cpu::lm_head_shadow::isNativeQuantWiderThanQ4Shadow(lm_quant_name);
        bool terminal_allgather_fused = false;
        const bool use_cpu_ordinary_shadow_screen =
            !device.is_gpu() &&
            input.cpu_ordinary_greedy_shadow_argmax &&
            input.execution_role == ForwardExecutionRole::MainInference &&
            !lm_layout.compute_all_positions &&
            lm_layout.seq_len == 1 &&
            !input.mtp_main_terminal_logits &&
            (!lm_layout.verifier_rows.has_value() || !lm_layout.verifier_rows->countOwner()) &&
            lm_params.bias_tensor == nullptr &&
            lm_params.serial_equivalent_partition_width == 0 &&
            lm_params.vocab_size >= kLMHeadShadowMinVocabShard &&
            lm_params.lm_head_weight != nullptr &&
            lm_params.prepared_store != nullptr &&
            lm_params.prepared_ref.has_value() &&
            lm_is_native_quant &&
            (!use_column_parallel ||
             (lm_terminal_collective != MTPTerminalLogitsCollective::None &&
              config_.tp_ctx != nullptr &&
              config_.tp_ctx->degree() > 1));
        if (use_cpu_ordinary_shadow_screen)
        {
            const auto cpu_ordinary_mode = lm_wider_than_q4_shadow
                ? cpu::lm_head_shadow::CPULMHeadShadowMode::ExactCertified
                : cpu::lm_head_shadow::CPULMHeadShadowMode::NativeCompactArgmax;
            lm_params.cpu_shadow_screen = LMHeadStage::CPUShadowScreenConfig{
                .mode = static_cast<std::uint8_t>(cpu_ordinary_mode),
                .gathered_logits = nullptr,
                .gathered_logits_buffer_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
                .vocab_offset = use_column_parallel ? (config_.tp_device_idx * config_.vocab_local) : 0,
                .full_vocab = config_.vocab_size,
                .prefix_cols = 0,
                .refine_top_k = 1,
                .tp_ctx = use_column_parallel ? config_.tp_ctx : nullptr,
                .skip_dense_logits_write = true,
                .compact_producer_tag = cpu::lm_head_shadow::CPULMHeadShadowCompactResult::kProducerMain,
            };
            terminal_allgather_fused = use_column_parallel;
        }
        if (use_cpu_verifier_shard_argmax)
        {
            const bool use_cpu_verifier_exact_shadow =
                lm_params.bias_tensor == nullptr &&
                lm_params.serial_equivalent_partition_width == 0 &&
                lm_params.vocab_size >= kLMHeadShadowMinVocabShard &&
                lm_params.lm_head_weight != nullptr &&
                lm_params.prepared_store != nullptr &&
                lm_params.prepared_ref.has_value() &&
                lm_wider_than_q4_shadow;
            lm_params.cpu_verifier_compact_argmax = LMHeadStage::CPUCompactVerifierArgmaxConfig{
                .pairs_output = buffers_.logits,
                .pairs_output_buffer_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
                .vocab_offset = use_column_parallel ? (config_.tp_device_idx * config_.vocab_local) : 0,
                .full_vocab = config_.vocab_size,
                .tp_ctx = use_column_parallel ? config_.tp_ctx : nullptr,
                .use_exact_certified_shadow = use_cpu_verifier_exact_shadow,
            };
            terminal_allgather_fused = use_column_parallel;
        }
        if (use_ordinary_shadow_screen && config_.tp_ctx && config_.tp_ctx->degree() > 1)
        {
            const int gather_offset_floats = static_cast<int>(
                NativeVocabularyAllGatherStage::shardArgmaxGatherOffsetFloats(lm_gather_rows.capacity()));
            bool fuse_rocm_pp_ag = false;
#ifdef HAVE_ROCM
            PeerPushBinding rocm_pp{};
            if (device.is_rocm() && lm_gather_rows.capacity() == 1 && gather_offset_floats >= 2)
            {
                const auto *local_tp = dynamic_cast<const ILocalTPContext *>(config_.tp_ctx);
                if (local_tp &&
                    local_tp->isLocal() &&
                    local_tp->degree() == 4 &&
                    local_tp->exportPeerPushBinding(config_.tp_device_idx, rocm_pp) &&
                    rocm_pp.endpoints != nullptr &&
                    rocm_pp.abort != nullptr &&
                    rocm_pp.layout.participants == 4 &&
                    rocm_pp.layout.blocks >= 1u &&
                    rocm_pp.layout.bank_elements >= 2u &&
                    rocm_pp.rank == config_.tp_device_idx)
                {
                    fuse_rocm_pp_ag = true;
                }
            }
#endif
            auto screen_params = lm_params;
            screen_params.fused_shard_local_argmax->shadow_phase =
                LMHeadStage::ShadowScreenPhase::ScreenAndSeed;
#ifdef HAVE_ROCM
            if (fuse_rocm_pp_ag)
            {
                screen_params.fused_shard_local_argmax->rocm_fused_peer_push_allgather = true;
                screen_params.fused_shard_local_argmax->rocm_peer_push_binding = rocm_pp;
                screen_params.fused_shard_local_argmax->rocm_fused_allgather_offset_floats = gather_offset_floats;
            }
#endif
            graph.addNode("lm_head_shadow_screen",
                          ComputeStageFactory::createLMHead(screen_params),
                          device);
            graph.addDependency("lm_head_shadow_screen", lm_head_dependency);
            const std::string seed_gathered = fuse_rocm_pp_ag
                ? std::string("lm_head_shadow_screen")
                : addTerminalLogitsCollectiveToGraph(graph, "lm_head_shadow_screen", {
                    .collective = lm_terminal_collective,
                    .local_logits = buffers_.logits_local,
                    .full_logits = buffers_.logits,
                    .rows = lm_gather_rows,
                    .input_id = logitsBufferId(true, lm_layout.compute_all_positions),
                    .output_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
                    .device = device,
                    .stage_name = "lm_head_shadow_seed_allgather",
                    .compact_shard_argmax = true,
                });
            lm_params.fused_shard_local_argmax->shadow_phase =
                LMHeadStage::ShadowScreenPhase::CompactAndRefine;
            lm_params.fused_shard_local_argmax->shadow_seed_participants = config_.tp_ctx->degree();
            lm_params.fused_shard_local_argmax->shadow_gather_offset_floats = gather_offset_floats;
#ifdef HAVE_ROCM
            if (fuse_rocm_pp_ag)
            {
                lm_params.fused_shard_local_argmax->rocm_fused_peer_push_allgather = true;
                lm_params.fused_shard_local_argmax->rocm_peer_push_binding = rocm_pp;
                lm_params.fused_shard_local_argmax->rocm_fused_allgather_offset_floats = gather_offset_floats;
                terminal_allgather_fused = true;
            }
#endif
            graph.addNode("lm_head", ComputeStageFactory::createLMHead(lm_params), device);
            graph.addDependency("lm_head", seed_gathered);
        }
        else
        {
            if (use_ordinary_shadow_screen)
            {
                lm_params.fused_shard_local_argmax->shadow_phase =
                    LMHeadStage::ShadowScreenPhase::SingleStageFull;
            }
            graph.addNode("lm_head", ComputeStageFactory::createLMHead(lm_params), device);
            graph.addDependency("lm_head", lm_head_dependency);
        }
        prev_node = "lm_head";

        const bool use_shard_argmax = use_verifier_shard_argmax || use_ordinary_shard_argmax;
        if (use_shard_argmax && !use_fused_ordinary_lm_head_argmax)
        {
            const std::string shard_stage_name = "lm_head_shard_argmax";
            ShardLocalArgmaxStage::Params shard_params;
            shard_params.device_id = device;
            shard_params.local_logits = buffers_.logits_local;
            shard_params.pairs_output = buffers_.logits;
            shard_params.rows = lm_gather_rows;
            shard_params.local_vocabulary = config_.vocab_local;
            shard_params.vocab_offset = config_.tp_device_idx * config_.vocab_local;
            if (use_verifier_shard_argmax)
            {
                const auto &binding = config_.mtp_verifier_outcome_graph_binding;
                shard_params.verifier_input_tokens_device = binding.verifier_input_tokens_device;
                shard_params.generated_token_counts_device = binding.generated_token_counts_device;
                shard_params.penalty_policy_device = binding.penalty_policy_device;
                shard_params.active_rows_device = binding.active_verifier_row_count_device;
                shard_params.argmax_partial_values_device = binding.argmax_partial_values_device;
                shard_params.argmax_partial_indices_device = binding.argmax_partial_indices_device;
                shard_params.argmax_partial_capacity = binding.argmax_partial_capacity;
            }
            else
            {
                const auto &binding = *input.ordinary_compact_shard_argmax;
                shard_params.argmax_partial_values_device = binding.argmax_partial_values_device;
                shard_params.argmax_partial_indices_device = binding.argmax_partial_indices_device;
                shard_params.argmax_partial_capacity = binding.argmax_partial_capacity;
            }
            shard_params.input_id = logitsBufferId(true, lm_layout.compute_all_positions);
            shard_params.output_id = gatheredLogitsBufferId(lm_layout.compute_all_positions);
            shard_params.stage_name = shard_stage_name;
            graph.addNode(shard_stage_name,
                          std::make_unique<ShardLocalArgmaxStage>(std::move(shard_params)),
                          device);
            graph.addDependency(shard_stage_name, prev_node);
            prev_node = shard_stage_name;
        }
        if (!terminal_allgather_fused)
        {
            prev_node = addTerminalLogitsCollectiveToGraph(graph, prev_node, {
                .collective = lm_terminal_collective,
                .local_logits = buffers_.logits_local,
                .full_logits = buffers_.logits,
                .rows = lm_gather_rows,
                .input_id = logitsBufferId(true, lm_layout.compute_all_positions),
                .output_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
                .device = device,
                .stage_name = "lm_head_allgather",
                .compact_shard_argmax = use_shard_argmax,
            });
        }

        prev_node = addMTPVerifierOutcomeToGraph(
            graph, prev_node, graphLMHeadOutput(use_column_parallel), lm_layout.seq_len, device);
        prev_node = maybeAddShiftedMTPPrefillTransaction(graph, input, prev_node, device, hooks.owner);
        prev_node = maybeAddMTPMainTerminalHiddenPublication(graph, input, prev_node, device);
        prev_node = maybeAddMTPMainTerminalLogitsPublication(
            graph, input, prev_node, device, use_column_parallel, lm_layout.compute_all_positions);
        if (hooks.post_forward_graph_composition)
            hooks.post_forward_graph_composition(graph, input, device, 0, config_.n_layers);
        sealInferenceTransactionGraph(graph, prev_node);

        output.logits = graphLMHeadOutput(use_column_parallel);

        LOG_DEBUG("[ParticipantGraphCore] Built full forward graph with " << graph.size() << " nodes");

        invocation_prefix->requireConsumed();
        setup_timing.finish(graph.size());
        return graph;
    }

    ComputeGraph ParticipantGraphCore::buildPartialForwardGraph(
        const ForwardInput &input,
        ForwardOutput &output,
        int first_layer,
        int last_layer,
        bool has_embedding,
        bool has_lm_head,
        const ParticipantForwardHooks &hooks)
    {
        ForwardInputConstructionScope model_input_scope(*this, input);
        PrefillCollectiveRowsScope collective_rows_scope(*this, input);
        ForwardExecutionPhaseScope execution_phase_scope(*this, input.execution_phase);
        const int total_tokens = input.batch_size * input.seq_len;
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);

        const int max_layers = config_.total_n_layers > 0 ? config_.total_n_layers : config_.n_layers;
        if (first_layer < 0 || last_layer > max_layers || first_layer >= last_layer)
        {
            LOG_ERROR("[ParticipantGraphCore] Invalid layer range: [" << first_layer << ", " << last_layer
                                                                      << ") for model with " << max_layers << " total layers");
            throw std::invalid_argument("Invalid layer range for partial forward graph");
        }

        if (has_embedding && !modelEmbeddingTable())
            throw std::runtime_error("Model embedding weights not initialized");
        if (has_lm_head && ((!config_.usesResidualTrunk() && !modelFinalNorm()) || !modelLMHead()))
            throw std::runtime_error("Model LM head weights not initialized");
        if (!hasLayerWeightSource())
            throw std::runtime_error("Model layer weight accessor not initialized");
        if (has_embedding && !buffers_.current_hidden && !buffers_.layer_buffers.residual)
            throw std::runtime_error("Model hidden buffer not initialized");
        if (has_lm_head && !buffers_.logits)
            throw std::runtime_error("Model logits buffer not initialized");
        if (!hooks.build_attention || !hooks.build_ffn)
            throw std::logic_error("Partial forward graph requires attention and FFN builders");

        DeviceId device = config_.default_device;
        ComputeGraph graph;
        auto invocation_prefix = invokeModelPrefix(hooks, graph, input, config_.default_device, ParticipantInvocationShape::Partial);
        std::string prev_node;

        if (has_embedding)
        {
            TensorBase *embed_output = (buffers_.layer_buffers.residual && config_.isHybridQ16())
                                           ? buffers_.layer_buffers.residual
                                           : buffers_.current_hidden;
            embed_output = resolveEmbeddingDestination(hooks, embed_output);
            const BufferId embed_buffer_id = resolveEmbeddingBufferId(hooks);

            EmbeddingStage::Params embed_params;
            embed_params.embed_table = modelEmbeddingTable();
            embed_params.token_ids = input.token_ids;
            embed_params.token_ids_device = input.token_ids_device;
            embed_params.output = embed_output;
            embed_params.num_tokens = total_tokens;
            embed_params.d_model = config_.d_model;
            embed_params.vocab_size = config_.vocab_size;
            embed_params.vocab_offset = embeddingVocabOffsetForCurrentGraph(config_.default_device);
            embed_params.local_vocab_size = modelEmbeddingTable() ? static_cast<int>(modelEmbeddingTable()->rows()) : 0;
            embed_params.device_id = config_.default_device;
            embed_params.output_buffer_id = embed_buffer_id;
            embed_params.mpi_ctx = mpi_ctx_.get();
            embed_params.prepared_ref = preparedRefForGraphWeight(modelEmbeddingBinding(), config_.default_device);
            embed_params.prepared_store = prepared_weight_store_;

            graph.addNode("embedding", ComputeStageFactory::createEmbedding(embed_params), device);
            if (!invocation_prefix->terminal().empty())
                graph.addDependency("embedding", invocation_prefix->terminal());
            prev_node = "embedding";

            if (usesVocabParallelEmbeddingForCurrentGraph() && needsTPAllreduce())
            {
                const size_t allreduce_count = static_cast<size_t>(total_tokens) * config_.d_model;
                auto allreduce_stage = createTPAllreduceStage(
                    embed_output, allreduce_count, device, -1,
                    /*is_attention=*/false, "embedding_allreduce",
                    embed_buffer_id);
                if (allreduce_stage)
                {
                    graph.addNode("embedding_allreduce", std::move(allreduce_stage), device);
                    graph.addDependency("embedding_allreduce", "embedding");
                    prev_node = "embedding_allreduce";
                }
            }
            if (hooks.add_embedding_trunk_expansion)
            {
                prev_node = hooks.add_embedding_trunk_expansion(
                    graph, embed_output, buffers_.current_hidden, prev_node, total_tokens, device);
            }
        }
        else if (input.external_hidden_state)
        {
            TensorBase *working_buffer = (buffers_.layer_buffers.residual && config_.isHybridQ16())
                                             ? buffers_.layer_buffers.residual
                                             : buffers_.current_hidden;
            if (input.external_hidden_state != working_buffer)
            {
                LOG_TRACE("[ParticipantGraphCore] PP external activation prepared in working buffer");
            }
        }
        else if (!has_embedding)
        {
            LOG_ERROR("[ParticipantGraphCore] PP stage without embedding requires external_hidden_state input");
            throw std::runtime_error("PP stage without embedding requires external_hidden_state");
        }

        beginForwardGraphSpecialization(config_.default_device);

        const int *position_ids =
            validatedHostPositionRows(input, "Partial pipeline forward graph");

        for (int layer = first_layer; layer < last_layer; ++layer)
        {
            if (hooks.add_model_layer_input)
                prev_node = hooks.add_model_layer_input(graph, input, layer, device, prev_node, *invocation_prefix);

            LayerWeights layer_weights = layerWeightsForGraph(layer);
            ComputeGraph attn_graph = hooks.build_attention(
                layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                input.batch_size, input.kv_cache, position_ids, device,
                input.sequence_lengths, input.position_ids_device,
                input.sequence_lengths_device);

            std::string attn_last = attn_graph.terminalNode();
            if (attn_last.empty())
                attn_last = prev_node;

            if (!prev_node.empty())
                graph.merge(std::move(attn_graph), prev_node);
            else
                graph.merge(std::move(attn_graph), "");

            ComputeGraph ffn_graph = hooks.build_ffn(
                layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                input.batch_size, device,
                input.device_state_publication_stream,
                input.sequence_lengths_device,
                static_cast<const int32_t *>(input.position_ids_device));

            std::string ffn_last = ffn_graph.terminalNode();
            if (ffn_last.empty())
                ffn_last = attn_last;

            graph.merge(std::move(ffn_graph), attn_last);
            if (hooks.post_layer_composition)
                hooks.post_layer_composition(graph, {layer, device, prev_node, attn_last, ffn_last});

            prev_node = ffn_last;
        }

        if (has_lm_head)
        {
            const auto [lm_head_input, lm_head_dependency] =
                hooks.add_terminal_head_input
                    ? hooks.add_terminal_head_input(graph, input, prev_node, device)
                    : addStandardTerminalHeadInputToGraph(graph, input, prev_node, device, &hooks);

            const bool use_column_parallel = useColumnParallelLMHeadForGraph(buffers_.logits_local);
            TensorBase *lm_head_output = use_column_parallel ? buffers_.logits_local : buffers_.logits;
            const int lm_head_vocab_size = use_column_parallel ? config_.vocab_local : config_.vocab_size;

            const LMHeadInputLayout lm_layout = describeLMHeadInputLayout(
                config_, buffers_.layer_buffers, lm_head_input, total_tokens,
                projectionVerifierRows(device, input.seq_len, input.batch_size, input.sequence_lengths_device),
                config_.serving_group_decode);

            LMHeadStage::Params lm_params;
            lm_params.hidden_states = lm_head_input;
            lm_params.lm_head_weight = modelLMHeadForGraph(use_column_parallel);
            lm_params.prepared_ref = preparedRefForGraphWeight(
                modelLMHeadBindingForGraph(use_column_parallel), device);
            lm_params.logits = lm_head_output;
            lm_params.seq_len = lm_layout.seq_len;
            lm_params.d_model = config_.d_model;
            lm_params.vocab_size = lm_head_vocab_size;
            lm_params.serial_equivalent_partition_width =
                serialEquivalentLMHeadPartitionWidth(use_column_parallel);
            lm_params.bias_tensor = nullptr;
            lm_params.device_id = config_.default_device;
            lm_params.prepared_store = prepared_weight_store_;
            lm_params.input_buffer_id = lm_layout.input_buffer_id;
            lm_params.output_buffer_id = logitsBufferId(use_column_parallel, lm_layout.compute_all_positions);
            lm_params.use_prefill_replay_row_offset = lm_layout.use_prefill_replay_row_offset;
            lm_params.verifier_row_range = lm_layout.verifier_rows;
            lm_params.compute_all_positions = lm_layout.compute_all_positions;
            lm_params.force_decode_equivalent_verifier_prefill =
                shouldForceDecodeEquivalentLMHeadVerifierPrefill(
                    config_, device, lm_layout, hooks.force_decode_equivalent_verifier_lm_head);

            const auto lm_terminal_collective = terminalLogitsCollective(use_column_parallel);
            const auto lm_gather_rows = lm_layout.compute_all_positions
                                            ? lm_layout.verifier_rows.value_or(DeviceRowRange::fullyActive(lm_layout.seq_len))
                                            : DeviceRowRange::fullyActive(1);
            const bool use_cpu_verifier_shard_argmax =
                !device.is_gpu() &&
                buffers_.logits != nullptr &&
                config_.mtp_verifier_outcome_graph_mode == MTPVerifierOutcomeGraphMode::Greedy &&
                lm_layout.compute_all_positions &&
                lm_layout.seq_len >= 2 && lm_layout.seq_len <= 16 &&
                !input.mtp_main_terminal_logits &&
                input.execution_role == ForwardExecutionRole::GroupedMTPVerifier &&
                (!use_column_parallel ||
                 (lm_terminal_collective != MTPTerminalLogitsCollective::None &&
                  config_.tp_ctx != nullptr &&
                  config_.tp_ctx->degree() > 1));
            const bool use_verifier_shard_argmax =
                device.is_gpu() &&
                lm_terminal_collective == MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather &&
                config_.mtp_verifier_outcome_graph_mode == MTPVerifierOutcomeGraphMode::Greedy &&
                config_.mtp_verifier_outcome_ownership == MTPVerifierOutcomeOwnershipPolicy::ParticipantLocal &&
                config_.mtp_verifier_outcome_graph_binding.validForGreedy() &&
                lm_layout.compute_all_positions &&
                lm_layout.seq_len == config_.row_indexed_logits_row_count &&
                !input.mtp_main_terminal_logits &&
                input.execution_role == ForwardExecutionRole::GroupedMTPVerifier;
            const bool single_gpu_ordinary_argmax =
                !use_column_parallel &&
                lm_terminal_collective == MTPTerminalLogitsCollective::None &&
                (!config_.tp_ctx || config_.tp_ctx->degree() == 1);
            const bool use_ordinary_shard_argmax =
                device.is_gpu() &&
                (lm_terminal_collective == MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather ||
                 single_gpu_ordinary_argmax) &&
                input.ordinary_compact_shard_argmax &&
                input.ordinary_compact_shard_argmax->valid() &&
                lm_layout.seq_len == 1 &&
                !input.mtp_main_terminal_logits &&
                input.execution_role == ForwardExecutionRole::MainInference;
            if (input.ordinary_compact_shard_argmax && input.ordinary_compact_shard_argmax->valid() &&
                !use_ordinary_shard_argmax)
            {
                throw std::logic_error(
                    "Ordinary compact shard-argmax requested but partial graph terminal layout is ineligible");
            }
            lm_params.lm_head_shadow_screen_policy = config_.lm_head_shadow_screen_policy;
            const bool use_fused_ordinary_lm_head_argmax =
                use_ordinary_shard_argmax && !lm_layout.compute_all_positions;
            if (use_fused_ordinary_lm_head_argmax)
            {
                const auto &binding = *input.ordinary_compact_shard_argmax;
                lm_params.fused_shard_local_argmax = LMHeadStage::FusedShardLocalArgmax{
                    .pairs_output = buffers_.logits,
                    .vocab_offset = use_column_parallel ? (config_.tp_device_idx * config_.vocab_local) : 0,
                    .argmax_partial_values_device = binding.argmax_partial_values_device,
                    .argmax_partial_indices_device = binding.argmax_partial_indices_device,
                    .argmax_partial_capacity = binding.argmax_partial_capacity,
                    .pairs_output_buffer_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
                };
            }

            const bool use_ordinary_shadow_screen =
                use_fused_ordinary_lm_head_argmax &&
                (!lm_layout.verifier_rows.has_value() || !lm_layout.verifier_rows->countOwner()) &&
                LMHeadStage::isPreparedWeightEligibleForShadowScreen(
                    config_.lm_head_shadow_screen_policy,
                    prepared_weight_store_,
                    lm_params.prepared_ref,
                    lm_params.serial_equivalent_partition_width,
                    lm_params.bias_tensor);
            const char *lm_quant_name = lm_params.lm_head_weight
                ? tensorTypeName(lm_params.lm_head_weight->native_type())
                : nullptr;
            const bool lm_is_native_quant =
                lm_quant_name != nullptr &&
                native_quantised_formats::forQuantType(lm_quant_name) != nullptr;
            const bool lm_wider_than_q4_shadow =
                cpu::lm_head_shadow::isNativeQuantWiderThanQ4Shadow(lm_quant_name);
            bool terminal_allgather_fused = false;
            const bool use_cpu_ordinary_shadow_screen =
                !device.is_gpu() &&
                input.cpu_ordinary_greedy_shadow_argmax &&
                input.execution_role == ForwardExecutionRole::MainInference &&
                !lm_layout.compute_all_positions &&
                lm_layout.seq_len == 1 &&
                !input.mtp_main_terminal_logits &&
                (!lm_layout.verifier_rows.has_value() || !lm_layout.verifier_rows->countOwner()) &&
                lm_params.bias_tensor == nullptr &&
                lm_params.serial_equivalent_partition_width == 0 &&
                lm_params.vocab_size >= kLMHeadShadowMinVocabShard &&
                lm_params.lm_head_weight != nullptr &&
                lm_params.prepared_store != nullptr &&
                lm_params.prepared_ref.has_value() &&
                lm_is_native_quant &&
                (!use_column_parallel ||
                 (lm_terminal_collective != MTPTerminalLogitsCollective::None &&
                  config_.tp_ctx != nullptr &&
                  config_.tp_ctx->degree() > 1));
            if (use_cpu_ordinary_shadow_screen)
            {
                const auto cpu_ordinary_mode = lm_wider_than_q4_shadow
                    ? cpu::lm_head_shadow::CPULMHeadShadowMode::ExactCertified
                    : cpu::lm_head_shadow::CPULMHeadShadowMode::NativeCompactArgmax;
                lm_params.cpu_shadow_screen = LMHeadStage::CPUShadowScreenConfig{
                    .mode = static_cast<std::uint8_t>(cpu_ordinary_mode),
                    .gathered_logits = nullptr,
                    .gathered_logits_buffer_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
                    .vocab_offset = use_column_parallel ? (config_.tp_device_idx * config_.vocab_local) : 0,
                    .full_vocab = config_.vocab_size,
                    .prefix_cols = 0,
                    .refine_top_k = 1,
                    .tp_ctx = use_column_parallel ? config_.tp_ctx : nullptr,
                    .skip_dense_logits_write = true,
                    .compact_producer_tag = cpu::lm_head_shadow::CPULMHeadShadowCompactResult::kProducerMain,
                };
                terminal_allgather_fused = use_column_parallel;
            }
            if (use_cpu_verifier_shard_argmax)
            {
                const bool use_cpu_verifier_exact_shadow =
                    lm_params.bias_tensor == nullptr &&
                    lm_params.serial_equivalent_partition_width == 0 &&
                    lm_params.vocab_size >= kLMHeadShadowMinVocabShard &&
                    lm_params.lm_head_weight != nullptr &&
                    lm_params.prepared_store != nullptr &&
                    lm_params.prepared_ref.has_value() &&
                    lm_wider_than_q4_shadow;
                lm_params.cpu_verifier_compact_argmax = LMHeadStage::CPUCompactVerifierArgmaxConfig{
                    .pairs_output = buffers_.logits,
                    .pairs_output_buffer_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
                    .vocab_offset = use_column_parallel ? (config_.tp_device_idx * config_.vocab_local) : 0,
                    .full_vocab = config_.vocab_size,
                    .tp_ctx = use_column_parallel ? config_.tp_ctx : nullptr,
                    .use_exact_certified_shadow = use_cpu_verifier_exact_shadow,
                };
                terminal_allgather_fused = use_column_parallel;
            }
            if (use_ordinary_shadow_screen && config_.tp_ctx && config_.tp_ctx->degree() > 1)
            {
                const int gather_offset_floats = static_cast<int>(
                    NativeVocabularyAllGatherStage::shardArgmaxGatherOffsetFloats(lm_gather_rows.capacity()));
                bool fuse_rocm_pp_ag = false;
#ifdef HAVE_ROCM
                PeerPushBinding rocm_pp{};
                if (device.is_rocm() && lm_gather_rows.capacity() == 1 && gather_offset_floats >= 2)
                {
                    const auto *local_tp = dynamic_cast<const ILocalTPContext *>(config_.tp_ctx);
                    if (local_tp &&
                        local_tp->isLocal() &&
                        local_tp->degree() == 4 &&
                        local_tp->exportPeerPushBinding(config_.tp_device_idx, rocm_pp) &&
                        rocm_pp.endpoints != nullptr &&
                        rocm_pp.abort != nullptr &&
                        rocm_pp.layout.participants == 4 &&
                        rocm_pp.layout.blocks >= 1u &&
                        rocm_pp.layout.bank_elements >= 2u &&
                        rocm_pp.rank == config_.tp_device_idx)
                    {
                        fuse_rocm_pp_ag = true;
                    }
                }
#endif
                auto screen_params = lm_params;
                screen_params.fused_shard_local_argmax->shadow_phase =
                    LMHeadStage::ShadowScreenPhase::ScreenAndSeed;
#ifdef HAVE_ROCM
                if (fuse_rocm_pp_ag)
                {
                    screen_params.fused_shard_local_argmax->rocm_fused_peer_push_allgather = true;
                    screen_params.fused_shard_local_argmax->rocm_peer_push_binding = rocm_pp;
                    screen_params.fused_shard_local_argmax->rocm_fused_allgather_offset_floats = gather_offset_floats;
                }
#endif
                graph.addNode("lm_head_shadow_screen",
                              ComputeStageFactory::createLMHead(screen_params),
                              device);
                graph.addDependency("lm_head_shadow_screen", lm_head_dependency);
                const std::string seed_gathered = fuse_rocm_pp_ag
                    ? std::string("lm_head_shadow_screen")
                    : addTerminalLogitsCollectiveToGraph(graph, "lm_head_shadow_screen", {
                        .collective = lm_terminal_collective,
                        .local_logits = buffers_.logits_local,
                        .full_logits = buffers_.logits,
                        .rows = lm_gather_rows,
                        .input_id = logitsBufferId(true, lm_layout.compute_all_positions),
                        .output_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
                        .device = device,
                        .stage_name = "lm_head_shadow_seed_allgather",
                        .compact_shard_argmax = true,
                    });
                lm_params.fused_shard_local_argmax->shadow_phase =
                    LMHeadStage::ShadowScreenPhase::CompactAndRefine;
                lm_params.fused_shard_local_argmax->shadow_seed_participants = config_.tp_ctx->degree();
                lm_params.fused_shard_local_argmax->shadow_gather_offset_floats = gather_offset_floats;
#ifdef HAVE_ROCM
                if (fuse_rocm_pp_ag)
                {
                    lm_params.fused_shard_local_argmax->rocm_fused_peer_push_allgather = true;
                    lm_params.fused_shard_local_argmax->rocm_peer_push_binding = rocm_pp;
                    lm_params.fused_shard_local_argmax->rocm_fused_allgather_offset_floats = gather_offset_floats;
                    terminal_allgather_fused = true;
                }
#endif
                graph.addNode("lm_head", ComputeStageFactory::createLMHead(lm_params), device);
                graph.addDependency("lm_head", seed_gathered);
            }
            else
            {
                if (use_ordinary_shadow_screen)
                {
                    lm_params.fused_shard_local_argmax->shadow_phase =
                        LMHeadStage::ShadowScreenPhase::SingleStageFull;
                }
                graph.addNode("lm_head", ComputeStageFactory::createLMHead(lm_params), device);
                graph.addDependency("lm_head", lm_head_dependency);
            }
            prev_node = "lm_head";

            const bool use_shard_argmax = use_verifier_shard_argmax || use_ordinary_shard_argmax;
            if (use_shard_argmax && !use_fused_ordinary_lm_head_argmax)
            {
                const std::string shard_stage_name = "lm_head_shard_argmax";
                ShardLocalArgmaxStage::Params shard_params;
                shard_params.device_id = device;
                shard_params.local_logits = buffers_.logits_local;
                shard_params.pairs_output = buffers_.logits;
                shard_params.rows = lm_gather_rows;
                shard_params.local_vocabulary = config_.vocab_local;
                shard_params.vocab_offset = config_.tp_device_idx * config_.vocab_local;
                if (use_verifier_shard_argmax)
                {
                    const auto &binding = config_.mtp_verifier_outcome_graph_binding;
                    shard_params.verifier_input_tokens_device = binding.verifier_input_tokens_device;
                    shard_params.generated_token_counts_device = binding.generated_token_counts_device;
                    shard_params.penalty_policy_device = binding.penalty_policy_device;
                    shard_params.active_rows_device = binding.active_verifier_row_count_device;
                    shard_params.argmax_partial_values_device = binding.argmax_partial_values_device;
                    shard_params.argmax_partial_indices_device = binding.argmax_partial_indices_device;
                    shard_params.argmax_partial_capacity = binding.argmax_partial_capacity;
                }
                else
                {
                    const auto &binding = *input.ordinary_compact_shard_argmax;
                    shard_params.argmax_partial_values_device = binding.argmax_partial_values_device;
                    shard_params.argmax_partial_indices_device = binding.argmax_partial_indices_device;
                    shard_params.argmax_partial_capacity = binding.argmax_partial_capacity;
                }
                shard_params.input_id = logitsBufferId(true, lm_layout.compute_all_positions);
                shard_params.output_id = gatheredLogitsBufferId(lm_layout.compute_all_positions);
                shard_params.stage_name = shard_stage_name;
                graph.addNode(shard_stage_name,
                              std::make_unique<ShardLocalArgmaxStage>(std::move(shard_params)),
                              device);
                graph.addDependency(shard_stage_name, prev_node);
                prev_node = shard_stage_name;
            }
            if (!terminal_allgather_fused)
            {
                prev_node = addTerminalLogitsCollectiveToGraph(graph, prev_node, {
                    .collective = lm_terminal_collective,
                    .local_logits = buffers_.logits_local,
                    .full_logits = buffers_.logits,
                    .rows = lm_gather_rows,
                    .input_id = logitsBufferId(true, lm_layout.compute_all_positions),
                    .output_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
                    .device = device,
                    .stage_name = "lm_head_allgather",
                    .compact_shard_argmax = use_shard_argmax,
                });
            }

            prev_node = addMTPVerifierOutcomeToGraph(
                graph, prev_node, graphLMHeadOutput(use_column_parallel), lm_layout.seq_len, device);
            prev_node = maybeAddShiftedMTPPrefillTransaction(graph, input, prev_node, device, hooks.owner);
            prev_node = maybeAddMTPMainTerminalHiddenPublication(graph, input, prev_node, device);
            prev_node = maybeAddMTPMainTerminalLogitsPublication(
                graph, input, prev_node, device, use_column_parallel, lm_layout.compute_all_positions);
            output.logits = graphLMHeadOutput(use_column_parallel);
        }
        else
        {
            if (input.shifted_mtp_prefill.has_value() ||
                input.mtp_main_terminal_hidden.has_value() ||
                input.mtp_main_terminal_logits.has_value())
            {
                throw std::invalid_argument(
                    "Non-terminal PP stage cannot bind shifted MTP prefill or terminal MTP publication");
            }
            output.hidden = (config_.isHybridQ16() && buffers_.layer_buffers.residual)
                                ? buffers_.layer_buffers.residual
                                : buffers_.current_hidden;
            output.logits = nullptr;
        }

        if (hooks.post_forward_graph_composition)
            hooks.post_forward_graph_composition(graph, input, device, first_layer, last_layer);
        if (has_lm_head)
            sealInferenceTransactionGraph(graph, prev_node);
        invocation_prefix->requireConsumed();
        return graph;
    }

    ComputeGraph ParticipantGraphCore::buildUnifiedPipelineGraph(
        const ForwardInput &input,
        ForwardOutput &output,
        const ParticipantForwardHooks &hooks)
    {
        ForwardInputConstructionScope model_input_scope(*this, input);
        if (!config_.pipeline_config)
            throw std::runtime_error("pipeline_config required for unified PP graph");

        std::string validation_error;
        if (!config_.pipeline_config->validate(&validation_error))
            throw std::runtime_error("Invalid pipeline_config: " + validation_error);

        if (!hasLayerWeightSource())
            throw std::runtime_error("Model layer weight accessor not initialized");
        if (!hooks.build_attention || !hooks.build_ffn)
            throw std::logic_error("Unified pipeline graph requires attention and FFN builders");

        ComputeGraph graph;
        auto invocation_prefix = invokeModelPrefix(hooks, graph, input, config_.default_device, ParticipantInvocationShape::UnifiedPipeline);
        std::string prev_node;
        const int total_tokens = input.batch_size * input.seq_len;
        const int *position_ids =
            validatedHostPositionRows(input, "Unified pipeline forward graph");

        for (const auto &pp_stage : config_.pipeline_config->pp_stages)
        {
            const TPDomainConfig *domain = config_.pipeline_config->getDomainForStage(pp_stage.stage_id);
            if (!domain)
            {
                throw std::runtime_error("Domain not found for PP stage " +
                                         std::to_string(pp_stage.stage_id));
            }

            DeviceId stage_device = domain->primaryDevice();
            ITPContext *stage_tp_ctx = nullptr;
            auto tp_it = config_.domain_tp_contexts.find(pp_stage.domain_name);
            if (tp_it != config_.domain_tp_contexts.end())
                stage_tp_ctx = tp_it->second;

            if (pp_stage.has_embedding)
            {
                if (!modelEmbeddingTable())
                    throw std::runtime_error("Embedding weights not initialized for unified PP graph");

                TensorBase *embed_output = buffers_.layer_buffers.residual && config_.isHybridQ16()
                                               ? buffers_.layer_buffers.residual
                                               : buffers_.current_hidden;
                embed_output = resolveEmbeddingDestination(hooks, embed_output);
                const BufferId embed_buffer_id = resolveEmbeddingBufferId(hooks);

                EmbeddingStage::Params embed_params;
                embed_params.embed_table = modelEmbeddingTable();
                embed_params.token_ids = input.token_ids;
                embed_params.token_ids_device = input.token_ids_device;
                embed_params.output = embed_output;
                embed_params.num_tokens = total_tokens;
                embed_params.d_model = config_.d_model;
                embed_params.vocab_size = config_.vocab_size;
                embed_params.vocab_offset = embeddingVocabOffsetForCurrentGraph(stage_device);
                embed_params.local_vocab_size = modelEmbeddingTable() ? static_cast<int>(modelEmbeddingTable()->rows()) : 0;
                embed_params.device_id = stage_device;
                embed_params.mpi_ctx = mpi_ctx_.get();
                embed_params.prepared_ref = preparedRefForGraphWeight(modelEmbeddingBinding(), stage_device);
                embed_params.prepared_store = prepared_weight_store_;

                graph.addNode("embedding", ComputeStageFactory::createEmbedding(embed_params), stage_device);
                prev_node = "embedding";

                if (usesVocabParallelEmbeddingForCurrentGraph() && needsTPAllreduce())
                {
                    const size_t allreduce_count = static_cast<size_t>(total_tokens) * config_.d_model;
                    auto allreduce_stage = createTPAllreduceStage(
                        embed_output, allreduce_count, stage_device, -1,
                        /*is_attention=*/false, "embedding_allreduce",
                        embed_buffer_id);
                    if (allreduce_stage)
                    {
                        graph.addNode("embedding_allreduce", std::move(allreduce_stage), stage_device);
                        graph.addDependency("embedding_allreduce", "embedding");
                        prev_node = "embedding_allreduce";
                    }
                }

                if (hooks.add_embedding_trunk_expansion)
                {
                    prev_node = hooks.add_embedding_trunk_expansion(
                        graph, embed_output, buffers_.current_hidden, prev_node, total_tokens, stage_device);
                }
            }

            struct ConfigGuard
            {
                GraphConfig &cfg;
                DeviceId original_device;
                ITPContext *original_tp_ctx;
                ConfigGuard(GraphConfig &c, DeviceId dev, ITPContext *tp)
                    : cfg(c), original_device(c.default_device), original_tp_ctx(c.tp_ctx)
                {
                    cfg.default_device = dev;
                    if (tp)
                        cfg.tp_ctx = tp;
                }
                ~ConfigGuard()
                {
                    cfg.default_device = original_device;
                    cfg.tp_ctx = original_tp_ctx;
                }
            } config_guard(config_, stage_device, stage_tp_ctx);

            for (int layer = pp_stage.first_layer; layer < pp_stage.last_layer; ++layer)
            {
                if (hooks.add_model_layer_input)
                    prev_node = hooks.add_model_layer_input(graph, input, layer, stage_device, prev_node, *invocation_prefix);

                LayerWeights layer_weights = layerWeightsForGraph(layer);
                IKVCache *layer_kv_cache = input.getKVCacheForDevice(stage_device);

                ComputeGraph attn_graph = hooks.build_attention(
                    layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                    input.batch_size, layer_kv_cache, position_ids, stage_device,
                    input.sequence_lengths, input.position_ids_device,
                    input.sequence_lengths_device);

                std::string attn_last = attn_graph.terminalNode();
                if (attn_last.empty())
                    attn_last = prev_node;

                if (!prev_node.empty())
                    graph.merge(std::move(attn_graph), prev_node);
                else
                    graph.merge(std::move(attn_graph), "");

                ComputeGraph ffn_graph = hooks.build_ffn(
                    layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                    input.batch_size, stage_device,
                    input.device_state_publication_stream,
                    input.sequence_lengths_device,
                    static_cast<const int32_t *>(input.position_ids_device));

                std::string ffn_last = ffn_graph.terminalNode();
                if (ffn_last.empty())
                    ffn_last = attn_last;

                graph.merge(std::move(ffn_graph), attn_last);
                if (hooks.post_layer_composition)
                    hooks.post_layer_composition(graph, {layer, stage_device, prev_node, attn_last, ffn_last});

                prev_node = ffn_last;
            }

            const int next_stage_id = pp_stage.stage_id + 1;
            if (next_stage_id < config_.pipeline_config->numStages())
            {
                auto pp_key = std::make_pair(pp_stage.stage_id, next_stage_id);
                ILocalPPContext *pp_ctx = nullptr;
                auto pp_it = config_.pp_contexts.find(pp_key);
                if (pp_it != config_.pp_contexts.end())
                    pp_ctx = pp_it->second;

                if (!pp_ctx)
                {
                    throw std::runtime_error("PP context not found for stage transfer " +
                                             std::to_string(pp_stage.stage_id) + " -> " +
                                             std::to_string(next_stage_id));
                }

                TensorBase *hidden_state = (config_.isHybridQ16() && buffers_.layer_buffers.residual)
                                               ? buffers_.layer_buffers.residual
                                               : buffers_.current_hidden;

                LocalPPTransferStage::Params transfer_params;
                transfer_params.pp_ctx = pp_ctx;
                transfer_params.tensor = hidden_state;
                transfer_params.stage_from = pp_stage.stage_id;
                transfer_params.stage_to = next_stage_id;
                transfer_params.stage_name = "pp_transfer_" +
                                             std::to_string(pp_stage.stage_id) + "_to_" +
                                             std::to_string(next_stage_id);
                transfer_params.device_id = stage_device;
                transfer_params.mpi_ctx = mpi_ctx_.get();

                const std::string transfer_name = transfer_params.stage_name;
                graph.addNode(transfer_name,
                              std::make_unique<LocalPPTransferStage>(transfer_params),
                              stage_device);
                graph.addDependency(transfer_name, prev_node);
                prev_node = transfer_name;
            }

            if (pp_stage.has_lm_head)
            {
                if ((!config_.usesResidualTrunk() && !modelFinalNorm()) || !modelLMHead())
                    throw std::runtime_error("LM head weights not initialized for unified PP graph");

                const auto [lm_head_input, lm_head_dependency] =
                    hooks.add_terminal_head_input
                        ? hooks.add_terminal_head_input(graph, input, prev_node, stage_device)
                        : addStandardTerminalHeadInputToGraph(graph, input, prev_node, stage_device, &hooks);

                const bool use_column_parallel = useColumnParallelLMHeadForGraph(buffers_.logits_local);
                TensorBase *lm_head_output = use_column_parallel ? buffers_.logits_local : buffers_.logits;
                const int lm_head_vocab_size = use_column_parallel ? config_.vocab_local : config_.vocab_size;

                const LMHeadInputLayout lm_layout = describeLMHeadInputLayout(
                    config_, buffers_.layer_buffers, lm_head_input, total_tokens,
                    projectionVerifierRows(stage_device, input.seq_len, input.batch_size, input.sequence_lengths_device),
                    config_.serving_group_decode);

                LMHeadStage::Params lm_params;
                lm_params.hidden_states = lm_head_input;
                lm_params.lm_head_weight = modelLMHeadForGraph(use_column_parallel);
                lm_params.prepared_ref = preparedRefForGraphWeight(
                    modelLMHeadBindingForGraph(use_column_parallel), stage_device);
                lm_params.logits = lm_head_output;
                lm_params.seq_len = lm_layout.seq_len;
                lm_params.d_model = config_.d_model;
                lm_params.vocab_size = lm_head_vocab_size;
                lm_params.serial_equivalent_partition_width =
                    serialEquivalentLMHeadPartitionWidth(use_column_parallel);
                lm_params.bias_tensor = nullptr;
                lm_params.device_id = stage_device;
                lm_params.prepared_store = prepared_weight_store_;
                lm_params.input_buffer_id = lm_layout.input_buffer_id;
                lm_params.output_buffer_id = logitsBufferId(use_column_parallel, lm_layout.compute_all_positions);
                lm_params.use_prefill_replay_row_offset = lm_layout.use_prefill_replay_row_offset;
                lm_params.verifier_row_range = lm_layout.verifier_rows;
                lm_params.compute_all_positions = lm_layout.compute_all_positions;
                lm_params.force_decode_equivalent_verifier_prefill =
                    shouldForceDecodeEquivalentLMHeadVerifierPrefill(
                        config_, stage_device, lm_layout, hooks.force_decode_equivalent_verifier_lm_head);
                lm_params.lm_head_shadow_screen_policy = config_.lm_head_shadow_screen_policy;

                graph.addNode("lm_head", ComputeStageFactory::createLMHead(lm_params), stage_device);
                graph.addDependency("lm_head", lm_head_dependency);
                prev_node = "lm_head";

                prev_node = addTerminalLogitsCollectiveToGraph(graph, prev_node, {
                    .collective = terminalLogitsCollective(use_column_parallel),
                    .local_logits = buffers_.logits_local,
                    .full_logits = buffers_.logits,
                    .rows = lm_layout.compute_all_positions
                                ? lm_layout.verifier_rows.value_or(DeviceRowRange::fullyActive(lm_layout.seq_len))
                                : DeviceRowRange::fullyActive(1),
                    .input_id = logitsBufferId(true, lm_layout.compute_all_positions),
                    .output_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
                    .device = stage_device,
                    .stage_name = "lm_head_allgather",
                });

                prev_node = addMTPVerifierOutcomeToGraph(
                    graph, prev_node, graphLMHeadOutput(use_column_parallel), lm_layout.seq_len, stage_device);
                prev_node = maybeAddShiftedMTPPrefillTransaction(graph, input, prev_node, stage_device, hooks.owner);
                prev_node = maybeAddMTPMainTerminalHiddenPublication(graph, input, prev_node, stage_device);
                prev_node = maybeAddMTPMainTerminalLogitsPublication(
                    graph, input, prev_node, stage_device, use_column_parallel, lm_layout.compute_all_positions);
                output.logits = graphLMHeadOutput(use_column_parallel);
                sealInferenceTransactionGraph(graph, prev_node);
            }
        }

        if (!output.logits &&
            (input.shifted_mtp_prefill.has_value() ||
             input.mtp_main_terminal_hidden.has_value() ||
             input.mtp_main_terminal_logits.has_value()))
        {
            throw std::invalid_argument(
                "Unified pipeline graph without a terminal LM-head stage cannot bind shifted MTP prefill or terminal MTP publication");
        }

        invocation_prefix->requireConsumed();
        return graph;
    }

    ComputeGraph ParticipantGraphCore::buildForwardGraphFromSchema(
        const ForwardInput &input,
        ForwardOutput &output,
        const ParticipantForwardHooks &hooks)
    {
        if (!hooks.owner)
            throw std::logic_error("buildForwardGraphFromSchema requires an owning IGraphBuilder");

        const int total_tokens = input.batch_size * input.seq_len;
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);

        GraphSchema schema = hooks.owner->getSchema();
        GraphResolverConfig config = hooks.owner->getResolverConfig(input.seq_len);
        config.batch_size = input.batch_size;
        config.has_kv_cache = (input.kv_cache != nullptr);
        if (config.has_kv_cache)
        {
            config.cached_tokens = std::max(
                0,
                input.token_offset != 0 ? input.token_offset : input.position_offset);
        }
        config.exec_policy = ExecutionPolicyFlags::fromDebugEnv();

        TensorContext tensors = buildTensorContext();
        GraphResolver resolver;
        ResolvedGraphSpec resolved = resolver.resolve(schema, config, tensors);
        ComputeGraph graph = GraphBuilder::build(resolved);

        output.logits = graphLMHeadOutput(useColumnParallelLMHeadForGraph(buffers_.logits_local));
        return graph;
    }

    ComputeGraph ParticipantGraphCore::buildEmbeddingGraph(
        const ForwardInput &input,
        TensorBase *output_hidden,
        const ParticipantForwardHooks &hooks)
    {
        const int total_tokens = input.batch_size * input.seq_len;
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);

        ComputeGraph graph;
        TensorBase *embedding = resolveEmbeddingDestination(hooks, output_hidden);
        const BufferId embed_buffer_id = resolveEmbeddingBufferId(hooks);
        std::string terminal = "embedding";

        EmbeddingStage::Params params;
        params.embed_table = modelEmbeddingTable();
        params.token_ids = input.token_ids;
        params.token_ids_device = input.token_ids_device;
        params.output = embedding;
        params.output_buffer_id = embed_buffer_id;
        params.num_tokens = total_tokens;
        params.d_model = config_.d_model;
        params.vocab_size = config_.vocab_size;
        params.vocab_offset = embeddingVocabOffsetForCurrentGraph(config_.default_device);
        params.local_vocab_size = modelEmbeddingTable() ? static_cast<int>(modelEmbeddingTable()->rows()) : 0;
        params.device_id = config_.default_device;
        params.prepared_ref = preparedRefForGraphWeight(modelEmbeddingBinding(), config_.default_device);
        params.prepared_store = prepared_weight_store_;

        graph.addNode("embedding", ComputeStageFactory::createEmbedding(params), config_.default_device);

        if (usesVocabParallelEmbeddingForCurrentGraph() && needsTPAllreduce())
        {
            const size_t allreduce_count = static_cast<size_t>(total_tokens) * config_.d_model;
            auto allreduce_stage = createTPAllreduceStage(
                embedding, allreduce_count, config_.default_device, -1,
                /*is_attention=*/false, "embedding_allreduce", embed_buffer_id);
            if (allreduce_stage)
            {
                graph.addNode("embedding_allreduce", std::move(allreduce_stage), config_.default_device);
                graph.addDependency("embedding_allreduce", "embedding");
                terminal = "embedding_allreduce";
            }
        }

        if (hooks.add_embedding_trunk_expansion)
        {
            terminal = hooks.add_embedding_trunk_expansion(
                graph, embedding, output_hidden, terminal, total_tokens, config_.default_device);
        }
        graph.setTerminalNode(terminal);
        return graph;
    }

    ComputeGraph ParticipantGraphCore::buildTransformerLayersGraph(
        TensorBase * /*input_hidden*/,
        IKVCache * /*kv_cache*/,
        const int * /*position_ids*/,
        const void * /*position_ids_device*/,
        DeviceId device)
    {
        ComputeGraph graph;
        std::string prev_node;
        for (int layer = 0; layer < config_.n_layers; ++layer)
        {
            std::string layer_name = "layer_" + std::to_string(layer);
            graph.addNode(layer_name, nullptr, device);
            if (!prev_node.empty())
                graph.addDependency(layer_name, prev_node);
            prev_node = layer_name;
        }
        return graph;
    }

    ComputeGraph ParticipantGraphCore::buildLayerPlaceholderGraph(
        int layer_idx,
        TensorBase * /*input_hidden*/,
        IKVCache * /*kv_cache*/,
        const int * /*position_ids*/,
        const void * /*position_ids_device*/,
        DeviceId device)
    {
        ComputeGraph graph;
        graph.addNode("layer_" + std::to_string(layer_idx), nullptr, device);
        return graph;
    }

    ComputeGraph ParticipantGraphCore::buildLMHeadGraph(
        TensorBase *hidden_states,
        TensorBase *output_logits,
        int total_tokens,
        DeviceId device,
        TensorBase *logits_local,
        const ParticipantForwardHooks &hooks)
    {
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);

        ComputeGraph graph;
        const FinalProjectionPolicy final_projection = resolveFinalProjectionPolicy({
            .norm_source = FinalNormSource::ModelOutputNorm,
            .mtp_norm = nullptr,
            .full_vocab_output = output_logits,
            .column_parallel_output = logits_local,
            .total_tokens = total_tokens,
            .force_full_vocabulary_head = false,
            .compute_all_positions =
                config_.compute_all_position_logits ||
                config_.live_mtp_request_batch_condition,
        });

        TensorBase *head_rows = hidden_states;
        BufferId head_rows_id = BufferId::HIDDEN_STATE;
        if (hooks.add_standalone_lm_head_norm)
        {
            auto [rows, id] = hooks.add_standalone_lm_head_norm(
                graph, hidden_states, final_projection.norm_gamma, total_tokens, device);
            head_rows = rows;
            head_rows_id = id;
        }
        else
        {
            RMSNormStage::Params norm_params;
            norm_params.input = hidden_states;
            norm_params.output = hidden_states;
            norm_params.gamma = final_projection.norm_gamma;
            norm_params.eps = config_.rms_norm_eps;
            norm_params.seq_len = total_tokens;
            norm_params.device_id = device;
            graph.addNode("final_norm", ComputeStageFactory::createRMSNorm(norm_params), device);
        }

        const bool use_column_parallel = final_projection.column_parallel;
        TensorBase *lm_head_output = final_projection.lm_head_output;
        const int lm_head_vocab_size = final_projection.lm_head_vocab_size;

        TensorBase *lm_head_input = head_rows;
        std::string lm_head_dependency = "final_norm";
        int lm_head_seq_len = total_tokens;
        BufferId lm_head_input_buffer_id = head_rows_id;
        bool lm_head_compute_all_positions =
            config_.compute_all_position_logits ||
            config_.live_mtp_request_batch_condition;
        bool lm_head_use_prefill_row_offset = true;

        if (config_.compute_all_position_logits && config_.compute_row_indexed_logits)
        {
            const int row_count = config_.row_indexed_logits_row_count;
            if (rowIndexedLogitsCoverFullPhysicalInput(config_, row_count, total_tokens))
            {
                lm_head_seq_len = total_tokens;
                lm_head_compute_all_positions = true;
                lm_head_use_prefill_row_offset = false;
            }
            else
            {
                TensorBase *scratch_rows = buffers_.layer_buffers.get(BufferId::LM_HEAD_INPUT_ROWS);
                if (!scratch_rows)
                    throw std::runtime_error("standalone row-indexed verifier scratch buffer missing");
                const int scratch_row_capacity = static_cast<int>(scratch_rows->rows());
                if (row_count <= 0 || row_count > total_tokens || row_count > scratch_row_capacity)
                    throw std::runtime_error("invalid standalone row-indexed all-position logits row count");

                std::vector<int> selected_rows = resolveRowIndexedLogitRows(
                    config_, row_count, total_tokens, "standalone LM-head row-select");

                HiddenStateRowsSelectStage::Params row_params;
                row_params.input = head_rows;
                row_params.output = scratch_rows;
                row_params.seq_len = total_tokens;
                row_params.d_model = config_.d_model;
                row_params.selected_row_count = row_count;
                row_params.selected_row_indices = std::move(selected_rows);
                row_params.device_id = device;
                row_params.input_buffer_id = head_rows_id;
                row_params.output_buffer_id = BufferId::LM_HEAD_INPUT_ROWS;
                if (device.is_gpu())
                {
                    row_params.device_row_index_source =
                        HiddenStateRowsSelectStage::DeviceRowIndexSource::WorkspaceBoundDeviceIndices;
                    row_params.workspace_buffer_name = MTPSpecDecodeWorkspaceBuffers::VERIFIER_LOGIT_ROWS;
                }

                graph.addNode("lm_head_rows_select",
                              ComputeStageFactory::createHiddenStateRowsSelect(row_params),
                              device);
                graph.addDependency("lm_head_rows_select", lm_head_dependency);

                lm_head_input = scratch_rows;
                lm_head_dependency = "lm_head_rows_select";
                lm_head_seq_len = row_count;
                lm_head_input_buffer_id = BufferId::LM_HEAD_INPUT_ROWS;
                lm_head_compute_all_positions = true;
                lm_head_use_prefill_row_offset = false;
            }
        }

        LMHeadStage::Params lm_params;
        lm_params.hidden_states = lm_head_input;
        lm_params.lm_head_weight = final_projection.lm_head_weight;
        lm_params.prepared_ref = preparedRefForGraphWeight(final_projection.lm_head_binding, device);
        lm_params.logits = lm_head_output;
        lm_params.seq_len = lm_head_seq_len;
        lm_params.d_model = config_.d_model;
        lm_params.vocab_size = lm_head_vocab_size;
        lm_params.serial_equivalent_partition_width = final_projection.serial_equivalent_partition_width;
        lm_params.bias_tensor = nullptr;
        lm_params.device_id = device;
        lm_params.prepared_store = prepared_weight_store_;
        lm_params.input_buffer_id = lm_head_input_buffer_id;
        lm_params.output_buffer_id = logitsBufferId(use_column_parallel, lm_head_compute_all_positions);
        lm_params.compute_all_positions = lm_head_compute_all_positions;
        lm_params.use_prefill_replay_row_offset = lm_head_use_prefill_row_offset;
        const LMHeadInputLayout lm_layout{
            lm_head_seq_len, lm_head_input_buffer_id,
            lm_head_compute_all_positions, lm_head_use_prefill_row_offset};
        lm_params.force_decode_equivalent_verifier_prefill =
            shouldForceDecodeEquivalentLMHeadVerifierPrefill(
                config_, device, lm_layout, hooks.force_decode_equivalent_verifier_lm_head);
        lm_params.lm_head_shadow_screen_policy = config_.lm_head_shadow_screen_policy;

        graph.addNode("lm_head", ComputeStageFactory::createLMHead(lm_params), device);
        graph.addDependency("lm_head", lm_head_dependency);

        addTerminalLogitsCollectiveToGraph(graph, "lm_head", {
            .collective = final_projection.logits_collective,
            .local_logits = logits_local,
            .full_logits = output_logits,
            .rows = DeviceRowRange::fullyActive(lm_head_compute_all_positions ? lm_head_seq_len : 1),
            .input_id = logitsBufferId(true, lm_head_compute_all_positions),
            .output_id = gatheredLogitsBufferId(lm_head_compute_all_positions),
            .device = device,
            .stage_name = "lm_head_allgather",
        });

        return graph;
    }

} // namespace llaminar2
