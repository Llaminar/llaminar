/**
 * @file QwenGraphBase.cpp
 * @brief Qwen-family graph builder adapters over neutral ParticipantGraphCore.
 *
 * All model-neutral participant graph machinery (template lifecycle, weight
 * resolution, arena binding, collectives, terminal publication, and forward
 * graph shells) lives in `src/v2/models/common/ParticipantGraphCore*.cpp`.
 * This file implements Qwen-specific forward hooks, QFN Track-9 terminal-layer
 * trimming, dense SwiGLU FFN, and shared Qwen attention building blocks.
 */

#include "QwenGraphBase.h"
#include "../qwen4exp/Qwen4ExpBufferId.h"
#include "../qwen4exp/Qwen4ExpConfig.h"
#include "../qwen4exp/Qwen4ExpGraphExtension.h"
#include "../qwen4exp/Qwen4ExpRetainedM1HCFFNPolicy.h"
#include "../../execution/compute_stages/ComputeStageFactory.h"
#include "../../execution/compute_stages/stages/FusedResidualNormStage.h"
#include "../../execution/compute_stages/stages/QKNormStage.h"
#include "../../execution/compute_stages/stages/PooledKVBlockForward.h"
#include "../../execution/local_execution/graph/GraphBuildUtils.h"
#include "../../execution/moe/MoEIntermediateShardStaticGraphAdmission.h"
#include "../../execution/moe/MoERoutedExpertPlacementPlan.h"
#include "../../kernels/IHybridKVCache.h"
#include "../../kernels/common/PagedBodyRecorder.h"
#include "../../memory/BufferId.h"
#include "../../utils/Logger.h"

#include <numeric>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <span>

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Resolve the layer id passed to a KV-cache stage.
         *
         * Plain PP-local ring caches are sized only for the current stage, so
         * they still need compact local ids. Hybrid caches own the FA/GDN layer
         * map internally and need the absolute model layer id; otherwise a
         * second PP-stage offset subtraction can alias different FA layers onto
         * the same compressed cache slot.
         *
         * MTP sidecar caches opt into already-local ids with
         * layer_idx_is_cache_local and intentionally bypass both mappings.
         */
        int kvCacheLayerForGraphStage(const IKVCache *kv_cache,
                                      int layer_idx,
                                      int pp_layer_offset,
                                      bool layer_idx_is_cache_local)
        {
            if (layer_idx_is_cache_local)
            {
                return layer_idx;
            }
            if (dynamic_cast<const IHybridKVCache *>(kv_cache))
            {
                return layer_idx;
            }
            return layer_idx - pp_layer_offset;
        }

    } // namespace

    using namespace graph_utils;

    // =========================================================================
    // Constructors & ParticipantGraphCore Forwarding
    // =========================================================================

    QwenGraphBase::QwenGraphBase(std::shared_ptr<ModelContext> model_ctx,
                                 std::shared_ptr<IMPIContext> mpi_ctx,
                                 const GraphConfig &config)
        : ParticipantGraphCore(std::move(model_ctx), std::move(mpi_ctx), config)
    {
    }

    QwenGraphBase::QwenGraphBase(const GraphConfig &config,
                                 std::shared_ptr<IMPIContext> mpi_ctx)
        : ParticipantGraphCore(config, std::move(mpi_ctx))
    {
    }

    void QwenGraphBase::failMissingGpuExpertGemmEngines(
        DeviceId device,
        int layer_idx,
        const std::string &reason) const
    {
        const std::string message = "[" + architectureName() + "] Missing GPU expert GEMM engines for layer " +
                                    std::to_string(layer_idx) + " on " + device.to_string() + ": " + reason;
        LOG_ERROR(message);
        throw std::runtime_error(message);
    }

    ParticipantForwardHooks QwenGraphBase::makeQwenForwardHooks()
    {
        ParticipantForwardHooks hooks;
        hooks.owner = this;
        hooks.build_attention = [this](
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            IKVCache *kv_cache,
            const int *position_ids,
            DeviceId device,
            const std::vector<int> *sequence_lengths,
            const void *position_ids_device,
            const int32_t *sequence_lengths_device) {
            return buildAttentionGraph(
                layer, buffers, layer_idx, seq_len, batch_size, kv_cache,
                position_ids, device, sequence_lengths, position_ids_device,
                sequence_lengths_device);
        };
        hooks.build_ffn = [this](
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            DeviceId device,
            void *device_state_publication_stream,
            const int32_t *sequence_lengths_device,
            const int32_t *absolute_position_ids_device) {
            return buildFFNGraph(
                layer, buffers, layer_idx, seq_len, batch_size, device,
                device_state_publication_stream, sequence_lengths_device,
                absolute_position_ids_device);
        };
        hooks.embedding_destination = [this](TensorBase *ordinary_trunk) {
            return embeddingDestination(ordinary_trunk);
        };
        hooks.embedding_buffer_id = [this]() {
            return embeddingBufferId();
        };
        hooks.add_embedding_trunk_expansion = [this](
            ComputeGraph &graph, TensorBase *embedding, TensorBase *trunk,
            const std::string &dependency, int rows, DeviceId device) {
            return addEmbeddingTrunkExpansion(graph, embedding, trunk, dependency, rows, device);
        };
        hooks.add_final_norm = [this](
            ComputeGraph &graph, TensorBase *hidden, TensorBase *normalized_out,
            const std::string &prev_node, int total_tokens, DeviceId device,
            BufferId input_buffer_id, const int32_t *sequence_lengths_device) {
            return addFinalNormToGraph(
                graph, hidden, normalized_out, prev_node, total_tokens,
                device, input_buffer_id, sequence_lengths_device);
        };
        hooks.add_terminal_head_input = [this](
            ComputeGraph &graph, const ForwardInput &input,
            const std::string &upstream, DeviceId device) {
            return addTerminalHeadInputToGraph(graph, input, upstream, device);
        };
        if (config_.usesResidualTrunk())
        {
            hooks.add_standalone_lm_head_norm = [this](
                ComputeGraph &graph, TensorBase *hidden_states,
                TensorBase * /*norm_gamma*/, int total_tokens, DeviceId device) {
                TensorBase *head_rows = buffers_.layer_buffers.normalized;
                addBranchHeadRead(graph, hidden_states, head_rows, {}, total_tokens,
                                  device, BufferId::HIDDEN_STATE);
                return std::make_pair(head_rows, BufferId::NORMALIZED);
            };
        }
        hooks.maybe_trim_terminal_layer_prefill = [this](
            ComputeGraph &graph, const ForwardInput &input, int layer,
            const std::string &attn_last, int total_tokens, DeviceId device) {
            return maybeTrimQwen4ExpTerminalLayerPrefill(
                graph, input, layer, attn_last, total_tokens, device);
        };
        hooks.add_model_invocation_prefix = [this](
            ComputeGraph &graph, const ForwardInput &input,
            DeviceId device, ParticipantInvocationShape shape) {
            return addModelInvocationPrefix(graph, input, device, shape);
        };
        hooks.add_model_layer_input = [this](
            ComputeGraph &graph, const ForwardInput &input, int layer,
            DeviceId device, const std::string &dependency,
            ParticipantModelInvocationPrefix &prefix) {
            return addModelLayerInput(graph, input, layer, device, dependency, prefix);
        };
        hooks.post_layer_composition = [this](
            ComputeGraph &graph, const ParticipantLayerComposition &composition) {
            postLayerComposition(graph, composition);
        };
        hooks.post_forward_graph_composition = [this](
            ComputeGraph &graph, const ForwardInput &input, DeviceId device,
            int first_layer, int last_layer_exclusive) {
            postForwardGraphComposition(graph, input, device, first_layer, last_layer_exclusive);
        };
        hooks.maybe_add_embedding_diagnostic_checkpoints = [this](
            ComputeGraph &graph, TensorBase *source, BufferId source_buffer_id,
            const std::string &dependency, int total_tokens, DeviceId device) {
            return maybeAddEmbeddingDiagnosticCheckpoints(
                graph, source, source_buffer_id, dependency, total_tokens, device);
        };
        hooks.maybe_add_final_norm_diagnostic_checkpoint = [this](
            ComputeGraph &graph, const std::string &boundary, TensorBase *source,
            BufferId source_buffer_id, const std::string &dependency,
            int total_tokens, DeviceId device, const int32_t *sequence_lengths_device) {
            return maybeAddFinalNormDiagnosticCheckpoint(
                graph, boundary, source, source_buffer_id, dependency,
                total_tokens, device, sequence_lengths_device);
        };
        return hooks;
    }

    ComputeGraph QwenGraphBase::buildForwardGraph(const ForwardInput &input, ForwardOutput &output)
    {
        return ParticipantGraphCore::buildForwardGraph(input, output, makeQwenForwardHooks());
    }

    ComputeGraph QwenGraphBase::buildLayerGraph(const LayerContext &ctx)
    {
        return ParticipantGraphCore::buildLayerGraph(ctx, makeQwenForwardHooks());
    }

    ComputeGraph QwenGraphBase::buildFullForwardGraph(const ForwardInput &input, ForwardOutput &output)
    {
        return ParticipantGraphCore::buildFullForwardGraph(input, output, makeQwenForwardHooks());
    }

    ComputeGraph QwenGraphBase::buildPartialForwardGraph(
        const ForwardInput &input,
        ForwardOutput &output,
        int first_layer,
        int last_layer,
        bool has_embedding,
        bool has_lm_head)
    {
        return ParticipantGraphCore::buildPartialForwardGraph(
            input, output, first_layer, last_layer, has_embedding, has_lm_head, makeQwenForwardHooks());
    }

    ComputeGraph QwenGraphBase::buildUnifiedPipelineGraph(const ForwardInput &input, ForwardOutput &output)
    {
        return ParticipantGraphCore::buildUnifiedPipelineGraph(input, output, makeQwenForwardHooks());
    }

    ComputeGraph QwenGraphBase::buildForwardGraphFromSchema(const ForwardInput &input, ForwardOutput &output)
    {
        return ParticipantGraphCore::buildForwardGraphFromSchema(input, output, makeQwenForwardHooks());
    }

    ComputeGraph QwenGraphBase::buildEmbeddingGraph(const ForwardInput &input, TensorBase *output_hidden)
    {
        return ParticipantGraphCore::buildEmbeddingGraph(input, output_hidden, makeQwenForwardHooks());
    }

    ComputeGraph QwenGraphBase::buildTransformerLayersGraph(
        TensorBase *input_hidden,
        IKVCache *kv_cache,
        const int *position_ids,
        const void *position_ids_device,
        DeviceId device)
    {
        return ParticipantGraphCore::buildTransformerLayersGraph(
            input_hidden, kv_cache, position_ids, position_ids_device, device);
    }

    ComputeGraph QwenGraphBase::buildLayerGraph(
        int layer_idx,
        TensorBase *input_hidden,
        IKVCache *kv_cache,
        const int *position_ids,
        const void *position_ids_device,
        DeviceId device)
    {
        return ParticipantGraphCore::buildLayerPlaceholderGraph(
            layer_idx, input_hidden, kv_cache, position_ids, position_ids_device, device);
    }

    ComputeGraph QwenGraphBase::buildLMHeadGraph(
        TensorBase *hidden_states,
        TensorBase *output_logits,
        int total_tokens,
        DeviceId device,
        TensorBase *logits_local)
    {
        return ParticipantGraphCore::buildLMHeadGraph(
            hidden_states, output_logits, total_tokens, device, logits_local, makeQwenForwardHooks());
    }

    // =========================================================================
    // Qwen / Qwen4Exp Terminal Norm & Track-9 Terminal-Layer Trim
    // =========================================================================

    std::string QwenGraphBase::addFinalNormToGraph(
        ComputeGraph &graph,
        TensorBase *hidden,
        TensorBase *normalized_out,
        const std::string &prev_node,
        int n_tokens,
        DeviceId device,
        BufferId input_buffer_id,
        const int32_t *sequence_lengths_device)
    {
        if (config_.usesResidualTrunk())
        {
            return addBranchHeadRead(graph, hidden, normalized_out, prev_node,
                                     n_tokens, device, input_buffer_id);
        }
        ParticipantForwardHooks diag_hooks;
        diag_hooks.maybe_add_final_norm_diagnostic_checkpoint = [this](
            ComputeGraph &g, const std::string &boundary, TensorBase *src,
            BufferId src_id, const std::string &dep, int tokens, DeviceId dev,
            const int32_t *seq_lens) {
            return maybeAddFinalNormDiagnosticCheckpoint(
                g, boundary, src, src_id, dep, tokens, dev, seq_lens);
        };
        return ParticipantGraphCore::addFinalNormToGraph(
            graph, hidden, normalized_out, prev_node, n_tokens,
            device, input_buffer_id, sequence_lengths_device, &diag_hooks);
    }

    QwenGraphBase::TerminalHeadInput QwenGraphBase::addTerminalHeadInputToGraph(
        ComputeGraph &graph, const ForwardInput &input, const std::string &upstream, DeviceId device)
    {
        TensorBase *source = (config_.isHybridQ16() && buffers_.layer_buffers.residual)
                                 ? buffers_.layer_buffers.residual
                                 : buffers_.current_hidden;
        const BufferId source_id = source == buffers_.layer_buffers.residual
                                       ? BufferId::RESIDUAL
                                       : BufferId::HIDDEN_STATE;
        TensorBase *const normalized = buffers_.layer_buffers.normalized;
        const int rows = input.batch_size * input.seq_len;
        const auto norm = addFinalNormToGraph(graph, source, normalized, upstream, rows, device,
                                              source_id, input.sequence_lengths_device);
        std::string producer = norm;
        TensorBase *const selected = maybeAddLMHeadRowSelect(graph, norm, normalized, rows,
            input.real_seq_len, input.bucket_seq_len, device, producer,
            input.sequence_lengths_device, input.seq_len);
        return {.rows = selected, .producer = std::move(producer)};
    }

    std::optional<std::string> QwenGraphBase::maybeTrimQwen4ExpTerminalLayerPrefill(
        ComputeGraph &graph,
        const ForwardInput &input,
        int layer,
        const std::string &attn_last,
        int total_tokens,
        DeviceId device)
    {
        const int terminal_layer_idx = config_.n_layers - 1;
        if (layer != terminal_layer_idx || terminal_layer_idx < 0)
            return std::nullopt;

        const auto &qfn_ext = qwen4exp::graphExtensionOrDefault(config_);
        const bool terminal_layer_m1_rocm_qualified =
            device.is_rocm() &&
            input.sequence_lengths_device != nullptr &&
            config_.moe.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
            config_.moe.routed_expert_plan &&
            config_.moe.routed_expert_plan->usesGFX906MI50Kernels() &&
            !hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan) &&
            qfn_ext.config &&
            qfn_ext.config->hasRetainedM1HCFFNSources(terminal_layer_idx) &&
            qfnRetainedM1HCFFNEnabled(true) &&
            !qfn_ext.hc_norm_q8_candidate &&
            !qfn_ext.hc_short_k_read_candidate &&
            !qfn_ext.hc_down_publish_candidate &&
            !qfn_ext.hidden_q8_reuse_candidate;
        const bool terminal_layer_m1_cuda_qualified =
            device.is_cuda() &&
            input.sequence_lengths_device != nullptr &&
            config_.moe.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
            config_.moe.routed_expert_plan &&
            hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan) &&
            !hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan) &&
            qfn_ext.config &&
            !qfn_ext.hc_norm_q8_candidate &&
            !qfn_ext.hc_short_k_read_candidate &&
            !qfn_ext.hc_down_publish_candidate &&
            !qfn_ext.hidden_q8_reuse_candidate;
        const bool can_trim_terminal_layer_prefill =
            static_cast<bool>(qfn_ext.config) &&
            input.execution_phase == ForwardExecutionPhase::Prefill &&
            (input.execution_role == ForwardExecutionRole::MainInference ||
             input.execution_role == ForwardExecutionRole::MTPCondition) &&
            input.seq_len > 1 &&
            input.batch_size == 1 &&
            !config_.compute_all_position_logits &&
            !config_.compute_row_indexed_logits &&
            !config_.live_mtp_request_batch_condition &&
            !config_.mtp.enabled &&
            !input.paged_body &&
            !input.shifted_mtp_prefill.has_value() &&
            !input.mtp_main_terminal_hidden.has_value() &&
            !input.mtp_main_terminal_logits.has_value() &&
            !config_.isHybridQ16() &&
            buffers_.layer_buffers.get(qwen4exp::QFN_HC_NORMALIZED) != nullptr &&
            buffers_.layer_buffers.normalized != nullptr &&
            buffers_.layer_buffers.get(qwen4exp::QFN_HC_READ_LOGITS) != nullptr &&
            (terminal_layer_m1_rocm_qualified || terminal_layer_m1_cuda_qualified);
        if (!can_trim_terminal_layer_prefill)
            return std::nullopt;

        const auto *write_node = graph.getNode(attn_last);
        const auto *write_stage =
            write_node ? dynamic_cast<const Qwen4ExpPrimitiveStage *>(write_node->stage.get()) : nullptr;
        const auto *write_op =
            write_stage ? std::get_if<Qwen4ExpPrimitiveStage::ResidualWrite>(&write_stage->getParams().operation)
                        : nullptr;
        if (!write_op ||
            !write_op->residual.tensor || !write_op->block.tensor ||
            !write_op->gateLogits.tensor || !write_op->output.tensor ||
            write_op->residual.byteOffset != 0 || write_op->block.byteOffset != 0 ||
            write_op->gateLogits.byteOffset != 0 || write_op->output.byteOffset != 0)
        {
            return std::nullopt;
        }

        const auto saved_write_op = *write_op;
        const std::string layer_prefix = "layer" + std::to_string(layer) + "_";
        auto *scratch_trunk = buffers_.layer_buffers.get(qwen4exp::QFN_HC_NORMALIZED);
        auto *scratch_attn = buffers_.layer_buffers.normalized;
        auto *scratch_gates = buffers_.layer_buffers.get(qwen4exp::QFN_HC_READ_LOGITS);
        const int initial_row =
            std::max(0, std::min(total_tokens, input.real_seq_len > 0 ? input.real_seq_len : total_tokens) - 1);

        auto makeLiveRowSelect = [&](TensorBase *src, BufferId src_id,
                                     TensorBase *dst, BufferId dst_id,
                                     int cols) {
            HiddenStateRowSelectStage::Params p;
            p.device_id = device;
            p.input = src;
            p.output = dst;
            p.seq_len = total_tokens;
            p.d_model = cols;
            p.selected_row_idx = initial_row;
            p.input_buffer_id = src_id;
            p.output_buffer_id = dst_id;
            p.selection_policy = HiddenStateRowSelectStage::SelectionPolicy::DeviceResidentRequestLength;
            p.request_sequence_length_device = input.sequence_lengths_device;
            return ComputeStageFactory::createHiddenStateRowSelect(std::move(p));
        };
        auto makeRow0Commit = [&](TensorBase *src, BufferId src_id,
                                  TensorBase *dst, BufferId dst_id,
                                  int cols) {
            HiddenStateRowSelectStage::Params p;
            p.device_id = device;
            p.input = src;
            p.output = dst;
            p.seq_len = 1;
            p.d_model = cols;
            p.selected_row_idx = 0;
            p.input_buffer_id = src_id;
            p.output_buffer_id = dst_id;
            p.selection_policy = HiddenStateRowSelectStage::SelectionPolicy::FixedDeviceRow;
            return ComputeStageFactory::createHiddenStateRowSelect(std::move(p));
        };

        auto *mutable_write_node = graph.getNode(attn_last);
        mutable_write_node->stage =
            makeLiveRowSelect(saved_write_op.residual.tensor, saved_write_op.residual.buffer,
                              scratch_trunk, qwen4exp::QFN_HC_NORMALIZED, config_.residualWidth());

        const std::string hidden_commit = layer_prefix + "trim_hidden_commit";
        const std::string attn_stage = layer_prefix + "trim_attn_stage";
        const std::string attn_commit = layer_prefix + "trim_attn_commit";
        const std::string gates_stage = layer_prefix + "trim_gates_stage";
        const std::string gates_commit = layer_prefix + "trim_gates_commit";
        const std::string trimmed_write = layer_prefix + "hc_attn_write_trimmed";

        graph.addNode(hidden_commit,
                      makeRow0Commit(scratch_trunk, qwen4exp::QFN_HC_NORMALIZED,
                                     saved_write_op.residual.tensor, saved_write_op.residual.buffer,
                                     config_.residualWidth()),
                      device);
        graph.addDependency(hidden_commit, attn_last);

        graph.addNode(attn_stage,
                      makeLiveRowSelect(saved_write_op.block.tensor, saved_write_op.block.buffer,
                                        scratch_attn, BufferId::NORMALIZED, config_.d_model),
                      device);
        graph.addDependency(attn_stage, hidden_commit);

        graph.addNode(attn_commit,
                      makeRow0Commit(scratch_attn, BufferId::NORMALIZED,
                                     saved_write_op.block.tensor, saved_write_op.block.buffer,
                                     config_.d_model),
                      device);
        graph.addDependency(attn_commit, attn_stage);

        graph.addNode(gates_stage,
                      makeLiveRowSelect(saved_write_op.gateLogits.tensor, saved_write_op.gateLogits.buffer,
                                        scratch_gates, qwen4exp::QFN_HC_READ_LOGITS, 4),
                      device);
        graph.addDependency(gates_stage, attn_commit);

        graph.addNode(gates_commit,
                      makeRow0Commit(scratch_gates, qwen4exp::QFN_HC_READ_LOGITS,
                                     saved_write_op.gateLogits.tensor, saved_write_op.gateLogits.buffer, 4),
                      device);
        graph.addDependency(gates_commit, gates_stage);

        graph.addNode(trimmed_write,
                      std::make_unique<Qwen4ExpPrimitiveStage>(Qwen4ExpPrimitiveStage::Params{
                          .device_id = device,
                          .mpi_ctx = mpi_ctx_.get(),
                          .rows = Qwen4ExpStageRows{1, std::nullopt},
                          .operation = saved_write_op}),
                      device);
        graph.addDependency(trimmed_write, gates_commit);
        return trimmed_write;
    }

    // =========================================================================
    // Dense SwiGLU FFN & Shared Qwen Attention Building Blocks
    // =========================================================================

    ComputeGraph QwenGraphBase::buildFFNGraph(
        const LayerWeights &layer,
        ActivationBuffers &buffers,
        int layer_idx,
        int seq_len,
        int batch_size,
        DeviceId device,
        void *device_state_publication_stream,
        const int32_t *sequence_lengths_device,
        const int32_t *absolute_position_ids_device)
    {
        if (device.is_gpu() && !device_state_publication_stream)
        {
            throw std::invalid_argument(
                "[QwenGraphBase::buildFFNGraph] GPU graph construction "
                "requires an explicit non-null device-state publication stream");
        }
        (void)absolute_position_ids_device;
        ComputeGraph graph;
        const std::string prefix = ffnGraphStagePrefix(layer_idx);
        std::string ffn_terminal; // Track the last node for terminalNode()

        // Compute total tokens for GEMM m parameter
        int total_tokens = batch_size * seq_len;
        const bool force_decode_equivalent_ffn_verifier_prefill =
            (device.is_cpu() || device.is_cuda() || device.is_rocm()) &&
            total_tokens > 1 &&
            config_.usesMTPGroupedDecodeEquivalentRows();
        LayerWeightBindings layer_bindings = layerWeightBindingsForGraph(layer_idx);
        const WeightBinding *gate_proj_binding =
            layer.gate_proj_binding ? layer.gate_proj_binding : layer_bindings.gate_proj;
        const WeightBinding *up_proj_binding =
            layer.up_proj_binding ? layer.up_proj_binding : layer_bindings.up_proj;
        const WeightBinding *down_proj_binding =
            layer.down_proj_binding ? layer.down_proj_binding : layer_bindings.down_proj;

        // Stage 1: Pre-FFN RMSNorm (fused with attention residual add)
        // Combines the attention output residual add with FFN normalization.
        // On GPU: single fused kernel. On CPU: sequential ResidualAdd + RMSNorm via KernelFactory.
        {
            FusedResidualNormStage::Params fused_params;
            fused_params.device_id = device;
            fused_params.input = buffers.attn_proj;         // Wo output (to be added)
            fused_params.residual = buffers.current_hidden; // Hidden state (in-place update)
            fused_params.gamma = layer.ffn_norm;            // FFN norm gamma
            fused_params.norm_output = buffers.normalized;
            fused_params.eps = config_.rms_norm_eps;
            fused_params.seq_len = total_tokens;
            fused_params.hidden_dim = config_.d_model;
            fused_params.input_buffer_id = buffers.idFor(BufferId::ATTN_PROJ);
            fused_params.residual_buffer_id = buffers.idFor(BufferId::HIDDEN_STATE);
            fused_params.norm_output_buffer_id = buffers.idFor(BufferId::NORMALIZED);

            graph.addNode(prefix + "ffn_norm",
                          ComputeStageFactory::createFusedResidualNorm(fused_params),
                          device);
            ffn_terminal = prefix + "ffn_norm";
        }

        // Stage 2: Gate and Up projections using FusedGateUpGEMMStage
        const bool has_gate_up = (layer.gate_proj && layer.up_proj);
        if (has_gate_up)
        {
            LOG_DEBUG("[QwenGraphBase] FFN using FusedGateUpGEMMStage");

            int k = config_.d_model;
            int gate_n = static_cast<int>(layer.gate_proj->shape()[0]);
            int up_n = static_cast<int>(layer.up_proj->shape()[0]);

            FusedGateUpGEMMStage::Params gate_up_params;
            gate_up_params.input = buffers.normalized;
            gate_up_params.m = total_tokens; // Use total_tokens = batch_size * seq_len
            gate_up_params.k = k;
            gate_up_params.w_gate = layer.gate_proj;
            gate_up_params.prepared_ref_gate = preparedRefForGraphWeight(gate_proj_binding, device);
            gate_up_params.output_gate = buffers.gate;
            gate_up_params.n_gate = gate_n;
            gate_up_params.w_up = layer.up_proj;
            gate_up_params.prepared_ref_up = preparedRefForGraphWeight(up_proj_binding, device);
            gate_up_params.output_up = buffers.up;
            gate_up_params.n_up = up_n;
            gate_up_params.mpi_ctx = mpi_ctx_.get();
            gate_up_params.device_id = device;
            gate_up_params.prepared_store = prepared_weight_store_;
            gate_up_params.input_buffer_id = buffers.idFor(BufferId::NORMALIZED);
            gate_up_params.output_gate_buffer_id = buffers.idFor(BufferId::GATE_PROJ);
            gate_up_params.output_up_buffer_id = buffers.idFor(BufferId::UP_PROJ);
            gate_up_params.force_decode_equivalent_verifier_prefill =
                force_decode_equivalent_ffn_verifier_prefill;
            gate_up_params.verifier_row_range = projectionVerifierRows(
                device, seq_len, batch_size, sequence_lengths_device);

            graph.addNode(prefix + "gate_up_proj",
                          ComputeStageFactory::createFusedGateUpGEMM(gate_up_params),
                          device);

            graph.addDependency(prefix + "gate_up_proj", prefix + "ffn_norm");
        }

        // Stage 3: SwiGLU activation
        // Always fused into down_proj GEMM: silu(gate)*up + GEMM in single dispatch.
        // On GPU: kernel-level fusion (quantize + SwiGLU + GEMM).
        // On CPU: multiply_tensor_with_fused_swiglu() applies SwiGLU then GEMM.
        const bool swiglu_fusion = true;

        // Stage 4: Down projection
        const bool has_down_proj = (layer.down_proj != nullptr);
        if (has_down_proj)
        {
            int down_n = static_cast<int>(layer.down_proj->shape()[0]);
            int down_k = static_cast<int>(layer.down_proj->shape()[1]);

            GEMMStage::Params down_params{
                .device_id = device,
                .A = buffers.up,
                .B = layer.down_proj,
                .C = buffers.attn_proj,
                .m = total_tokens,
                .n = down_n,
                .k = down_k,
                .alpha = 1.0f,
                .beta = 0.0f,
                .transpose_B = false,
                .gemm_context = GemmContext::FFN,
                .a_buffer_id = buffers.idFor(BufferId::UP_PROJ),
                .gate_buffer_id = buffers.idFor(BufferId::GATE_PROJ),
                .c_buffer_id = buffers.idFor(BufferId::ATTN_PROJ),
                .force_decode_equivalent_verifier_prefill =
                    force_decode_equivalent_ffn_verifier_prefill,
                .verifier_row_range = projectionVerifierRows(
                    device, seq_len, batch_size, sequence_lengths_device),
                .prefill_live_rows = (!force_decode_equivalent_ffn_verifier_prefill && total_tokens > 1)
                    ? prefillCollectiveRows(device, total_tokens) : std::nullopt,
                .prepared_ref = preparedRefForGraphWeight(down_proj_binding, device),
                .prepared_store = prepared_weight_store_};

            // SwiGLU fusion: pass gate buffer to GEMM for fused silu(gate)*up + GEMM
            if (swiglu_fusion)
            {
                down_params.gate_input = buffers.gate;
                down_params.do_swiglu = true;
            }

            graph.addNode(prefix + "down_proj",
                          ComputeStageFactory::createGEMM(down_params),
                          device);
            ffn_terminal = prefix + "down_proj";

            // SwiGLU is always fused into GEMM: down_proj depends directly on gate_up_proj
            if (has_gate_up)
            {
                graph.addDependency(prefix + "down_proj", prefix + "gate_up_proj");
            }

            bool down_is_row_sharded = isRowParallelSharded(layer.down_proj, down_proj_binding);
            bool needs_allreduce = (down_is_row_sharded || config_.ffn_column_parallel);

            if (needs_allreduce && needsTPAllreduce() && denseTPAllreduceEnabledForCurrentGraph())
            {
                size_t allreduce_count = static_cast<size_t>(total_tokens) * down_n;
                LOG_DEBUG("[buildFFNGraph] Adding down_allreduce: ffn_column_parallel="
                          << config_.ffn_column_parallel << " down_is_row_sharded=" << down_is_row_sharded
                          << " count=" << allreduce_count);

                std::string stage_name = prefix + "down_allreduce";
                auto allreduce_stage = createTPAllreduceStage(
                    buffers.attn_proj, allreduce_count, device, layer_idx, /*is_attention=*/false, stage_name,
                    buffers.idFor(BufferId::ATTN_PROJ));

                if (allreduce_stage)
                {
                    graph.addNode(stage_name, std::move(allreduce_stage), device);
                    graph.addDependency(stage_name, prefix + "down_proj");
                    ffn_terminal = stage_name;
                }
            }
        }

        // Stage 5: Residual connection
        // Non-last layers: Skip - fused into next layer's FusedResidualNormStage attn_norm
        // Last layer must keep ffn_residual since final_norm doesn't include residual add
        const bool skip_ffn_residual = (layer_idx < config_.pp_layer_offset + config_.n_layers - 1);
        if (!skip_ffn_residual)
        {
            ResidualAddStage::Params res_params;
            res_params.device_id = device;
            res_params.input = buffers.attn_proj;
            res_params.residual = buffers.current_hidden;
            res_params.output = buffers.current_hidden;
            res_params.num_elements = static_cast<size_t>(total_tokens) * static_cast<size_t>(config_.d_model);
            res_params.input_buffer_id = buffers.idFor(BufferId::ATTN_PROJ);
            res_params.residual_buffer_id = buffers.idFor(BufferId::HIDDEN_STATE);
            res_params.output_buffer_id = buffers.idFor(BufferId::HIDDEN_STATE); // In-place with residual

            graph.addNode(prefix + "ffn_residual",
                          ComputeStageFactory::createResidualAdd(res_params),
                          device);
            ffn_terminal = prefix + "ffn_residual";

            if (has_down_proj)
            {
                bool down_is_row_sharded = isRowParallelSharded(layer.down_proj, down_proj_binding);
                bool needs_allreduce = (down_is_row_sharded || config_.ffn_column_parallel);

                if (needs_allreduce && needsTPAllreduce() && denseTPAllreduceEnabledForCurrentGraph())
                {
                    graph.addDependency(prefix + "ffn_residual", prefix + "down_allreduce");
                }
                else
                {
                    graph.addDependency(prefix + "ffn_residual", prefix + "down_proj");
                }
            }
        }

        graph.setTerminalNode(ffn_terminal);
        return graph;
    }

    std::string QwenGraphBase::ffnGraphStagePrefix(int layer_idx) const
    {
        return "layer" + std::to_string(layer_idx) + "_";
    }

    // =============================================================================

    std::pair<int, int> QwenGraphBase::resolveLocalHeadCounts() const
    {
        if (useReplicatedAttentionStateWeights())
            return {config_.n_heads, config_.n_kv_heads};

        int local_n_heads = config_.qkv_column_parallel
                                ? config_.local_n_heads
                                : config_.n_heads;
        int local_n_kv_heads = config_.qkv_column_parallel
                                   ? config_.local_n_kv_heads
                                   : config_.n_kv_heads;
        if (local_n_heads <= 0)
            local_n_heads = config_.n_heads;
        if (local_n_kv_heads <= 0)
            local_n_kv_heads = config_.n_kv_heads;
        return {local_n_heads, local_n_kv_heads};
    }

    std::optional<ResidualBlockRead> QwenGraphBase::addPreAttentionNorm(
        ComputeGraph &graph,
        const std::string &prefix,
        ActivationBuffers &buffers,
        TensorBase *norm_gamma,
        int total_tokens,
        int layer_idx,
        DeviceId device,
        bool check_hybrid_q16,
        GraphLayerWorkload workload,
        const TensorBase *q8_reader)
    {
        if (workload != GraphLayerWorkload::MainDecoder && workload != GraphLayerWorkload::MTPDepth)
            throw std::invalid_argument("Pre-attention norm requires an explicit main or MTP workload");
        if (config_.usesResidualTrunk())
        {
            if (mtp_kv_cache_only_graph_active_)
            {
                addBranchAttentionReadOnly(graph, prefix, buffers, layer_idx, total_tokens, device);
                return std::nullopt;
            }
            return addBranchBlockRead(graph, prefix, buffers, layer_idx,
                                      total_tokens, device, ResidualBlock::Attention);
        }
        const std::string node_name = prefix + "attn_norm";
        // An inline predictor's physical source can lie beyond every main
        // decoder layer. Its FC already publishes the complete input residual;
        // there is no preceding sidecar FFN delta in ATTN_PROJ to accumulate.
        // Keep that data-flow contract separate from weight/cache ordinals.
        const bool use_fused = workload == GraphLayerWorkload::MainDecoder &&
                               (!check_hybrid_q16 || !config_.isHybridQ16()) &&
                               layer_idx > config_.pp_layer_offset;

        if (use_fused)
        {
            FusedResidualNormStage::Params fused_params;
            fused_params.device_id = device;
            fused_params.input = buffers.attn_proj;
            fused_params.residual = buffers.current_hidden;
            fused_params.gamma = norm_gamma;
            fused_params.norm_output = buffers.normalized;
            fused_params.eps = config_.rms_norm_eps;
            fused_params.publish_q8 = q8_reader != nullptr;
            fused_params.seq_len = total_tokens;
            fused_params.hidden_dim = config_.d_model;
            fused_params.input_buffer_id = buffers.idFor(BufferId::ATTN_PROJ);
            fused_params.residual_buffer_id = buffers.idFor(BufferId::HIDDEN_STATE);
            fused_params.norm_output_buffer_id = buffers.idFor(BufferId::NORMALIZED);

            graph.addNode(node_name,
                          ComputeStageFactory::createFusedResidualNorm(fused_params),
                          device);
        }
        else
        {
            RMSNormStage::Params norm_params;
            norm_params.input = buffers.current_hidden;
            norm_params.output = buffers.normalized;
            norm_params.gamma = norm_gamma;
            norm_params.eps = config_.rms_norm_eps;
            norm_params.seq_len = total_tokens;
            norm_params.device_id = device;
            norm_params.input_buffer_id = buffers.idFor(BufferId::HIDDEN_STATE);
            norm_params.output_buffer_id = buffers.idFor(BufferId::NORMALIZED);

            graph.addNode(node_name,
                          ComputeStageFactory::createRMSNorm(norm_params),
                          device);
        }

        return std::nullopt;
    }

    bool QwenGraphBase::addQKNorms(
        ComputeGraph &graph,
        const std::string &prefix,
        ActivationBuffers &buffers,
        const LayerWeights &layer,
        int local_n_heads,
        int local_n_kv_heads,
        int total_tokens,
        DeviceId device,
        const std::string &q_dependency,
        const std::string &k_dependency)
    {
        if (!layer.q_norm || !layer.k_norm)
            return false;

        LOG_TRACE("[QwenGraphBase] Layer using QK norm");

        graph.addNode(prefix + "q_norm",
                      ComputeStageFactory::createQKNorm({
                          .device_id = device,
                          .input = buffers.Q,
                          .output = buffers.Q,
                          .gamma = layer.q_norm,
                          .n_heads = local_n_heads,
                          .head_dim = config_.head_dim,
                          .eps = config_.rms_norm_eps,
                          .seq_len = total_tokens,
                          .input_buffer_id = buffers.idFor(BufferId::Q_PROJ),
                          .output_buffer_id = buffers.idFor(BufferId::Q_PROJ),
                      }),
                      device);
        graph.addDependency(prefix + "q_norm", q_dependency);

        graph.addNode(prefix + "k_norm",
                      ComputeStageFactory::createQKNorm({
                          .device_id = device,
                          .input = buffers.K,
                          .output = buffers.K,
                          .gamma = layer.k_norm,
                          .n_heads = local_n_kv_heads,
                          .head_dim = config_.head_dim,
                          .eps = config_.rms_norm_eps,
                          .seq_len = total_tokens,
                          .input_buffer_id = buffers.idFor(BufferId::K_PROJ),
                          .output_buffer_id = buffers.idFor(BufferId::K_PROJ),
                      }),
                      device);
        graph.addDependency(prefix + "k_norm", k_dependency);

        return true;
    }

    attention::AttentionExecutionPolicy
    QwenGraphBase::resolveAttentionExecutionPolicy(
        DeviceId device,
        bool cache_backed) const
    {
        if (!device.is_cpu() && !device.is_gpu())
        {
            throw std::invalid_argument(
                "attention execution policy requires a valid CPU, CUDA, or ROCm device");
        }

        /*
         * Native floating rings retain stable row addresses and can publish
         * post-RoPE K once at append time. Re-transforming and linearizing
         * their complete history on every decode token is both unnecessary
         * O(context) work and prevents FlashAttention from consuming the
         * device-owned ring directly. Quantized caches still require their
         * explicit device conversion path because rotating before
         * quantization changes that representation's established arithmetic.
         */
        // Pages have one rule for each codec, whatever the ring of the same precision does.
        const auto *body = forward_input_construction_ ? forward_input_construction_->paged_body : nullptr;
        const bool native_floating_cache =
            config_.kv_cache_precision == KVCachePrecision::AUTO ||
            config_.kv_cache_precision == KVCachePrecision::FP16 ||
            config_.kv_cache_precision == KVCachePrecision::FP32;
        const bool device_transforms_cached_keys = body
            ? paged_attention::isAnchored(body->binding().layers.front().codec)
            : cache_backed && device.is_gpu() && config_.rope_on_read &&
                  !native_floating_cache;
        const bool cpu_tiled_prefill =
            device.is_cpu() &&
            forward_input_construction_ != nullptr &&
            forward_input_construction_->execution_phase == ForwardExecutionPhase::Prefill &&
            (forward_input_construction_->execution_role == ForwardExecutionRole::MainInference ||
             forward_input_construction_->execution_role == ForwardExecutionRole::MTPCondition);
        return {
            .prefill_parallel_axis =
                attention::AttentionPrefillParallelAxis::GeometrySelected,
            .key_cache = {
                .encoding =
                    device_transforms_cached_keys
                        ? attention::AttentionKeyCacheEncoding::
                              PreRotaryDeviceTransform
                        : attention::AttentionKeyCacheEncoding::PostRotary,
                .rope_theta = config_.rope_theta,
                .partial_rotary_factor = config_.partial_rotary_factor,
            },
            .q81_hadamard = {},
            .prefill_arithmetic = cpu_tiled_prefill
                ? attention::AttentionPrefillArithmetic::TiledServingPrefill
                : attention::AttentionPrefillArithmetic::CanonicalFP32,
        };
    }

    std::string QwenGraphBase::addKeyCachePublicationTransforms(
        ComputeGraph &graph,
        const std::string &prefix,
        ActivationBuffers &buffers,
        const LayerWeights &layer,
        int local_n_kv_heads,
        int total_tokens,
        const int *position_ids,
        const void *position_ids_device,
        DeviceId device,
        const attention::AttentionExecutionPolicy &execution_policy,
        const std::string &projection_dependency)
    {
        if (!buffers.K || local_n_kv_heads <= 0 || total_tokens <= 0 ||
            projection_dependency.empty())
        {
            throw std::invalid_argument(
                "K cache-publication transforms require K, positive geometry, and a producer node");
        }

        std::string key_terminal = projection_dependency;
        if (layer.k_norm)
        {
            const std::string norm_node = prefix + "k_norm";
            graph.addNode(norm_node,
                          ComputeStageFactory::createQKNorm({
                              .device_id = device,
                              .input = buffers.K,
                              .output = buffers.K,
                              .gamma = layer.k_norm,
                              .n_heads = local_n_kv_heads,
                              .head_dim = config_.head_dim,
                              .eps = config_.rms_norm_eps,
                              .seq_len = total_tokens,
                              .input_buffer_id = buffers.idFor(BufferId::K_PROJ),
                              .output_buffer_id = buffers.idFor(BufferId::K_PROJ),
                          }),
                          device);
            graph.addDependency(norm_node, key_terminal);
            key_terminal = norm_node;
        }

        if (!execution_policy.key_cache.transformsOnRead())
        {
            const std::string rope_node = prefix + "k_rope";
            const int pos_offset = position_ids ? position_ids[0] : 0;
            const bool force_decode_equivalent_rope_verifier_prefill =
                device.is_cpu() &&
                config_.usesMTPGroupedDecodeEquivalentRows() &&
                total_tokens > 1;
            graph.addNode(rope_node,
                          ComputeStageFactory::createKeyOnlyRoPE({
                              .device_id = device,
                              .K = buffers.K,
                              .n_kv_heads = local_n_kv_heads,
                              .head_dim = config_.head_dim,
                              .pos_offset = pos_offset,
                              .theta_base = config_.rope_theta,
                              .seq_len = total_tokens,
                              .partial_rotary_factor = config_.partial_rotary_factor,
                              .position_ids = position_ids,
                              .position_ids_device = position_ids_device,
                              .force_decode_equivalent_verifier_prefill =
                                  force_decode_equivalent_rope_verifier_prefill,
                              .k_buffer_id = buffers.idFor(BufferId::K_PROJ),
                          }),
                          device);
            graph.addDependency(rope_node, key_terminal);
            key_terminal = rope_node;
        }

        return key_terminal;
    }

    std::string QwenGraphBase::addRoPE(
        ComputeGraph &graph,
        const std::string &prefix,
        ActivationBuffers &buffers,
        int local_n_heads,
        int local_n_kv_heads,
        int total_tokens,
        const int *position_ids,
        const void *position_ids_device,
        DeviceId device,
        const attention::AttentionExecutionPolicy &execution_policy)
    {
        const std::string node_name = prefix + "rope";
        int pos_offset = position_ids ? position_ids[0] : 0;
        const bool force_decode_equivalent_rope_verifier_prefill =
            device.is_cpu() &&
            config_.usesMTPGroupedDecodeEquivalentRows() &&
            total_tokens > 1;

        graph.addNode(node_name,
                      ComputeStageFactory::createRoPE({
                          .device_id = device,
                          .Q = buffers.Q,
                          .K = buffers.K,
                          .n_heads = local_n_heads,
                          .n_kv_heads = local_n_kv_heads,
                          .head_dim = config_.head_dim,
                          .pos_offset = pos_offset,
                          .theta_base = config_.rope_theta,
                          .seq_len = total_tokens,
                          .partial_rotary_factor = config_.partial_rotary_factor,
                          .position_ids = position_ids,
                          .position_ids_device = position_ids_device,
                          .skip_k = execution_policy.key_cache.transformsOnRead(),
                          .force_decode_equivalent_verifier_prefill =
                              force_decode_equivalent_rope_verifier_prefill,
                          .q_buffer_id = buffers.idFor(BufferId::Q_PROJ),
                          .k_buffer_id = buffers.idFor(BufferId::K_PROJ),
                      }),
                      device);

        return node_name;
    }

    std::string QwenGraphBase::addKVCacheAppend(
        ComputeGraph &graph,
        const std::string &prefix,
        ActivationBuffers &buffers,
        int layer_idx,
        int seq_len,
        int batch_size,
        IKVCache *kv_cache,
        const int32_t *request_sequence_lengths_device,
        DeviceId device,
        const attention::AttentionExecutionPolicy &execution_policy,
        const std::string &rope_dependency,
        const std::vector<std::string> &cache_source_dependencies,
        bool layer_idx_is_cache_local,
        int first_seq_idx,
        const Qwen4ExpPredictorProjectionLayout *predictor_layout)
    {
        const bool paged_serving = forward_input_construction_ && forward_input_construction_->paged_body != nullptr;
        if (predictor_layout && (device!=predictor_layout->device() || ((constructsPooledKV() || paged_serving) ?
            predictor_layout->kvHeadStart()!=0 || predictor_layout->kvHeads()!=config_.n_kv_heads :
            !kv_cache || kv_cache->local_n_kv_heads()!=predictor_layout->kvHeads() ||
            kv_cache->kv_head_start()!=predictor_layout->kvHeadStart())))
            throw std::invalid_argument("Predictor append must preserve its authenticated native cache projection/head/device layout");
        int total_tokens = batch_size * seq_len;
        const int kv_stage_layer = kvCacheLayerForGraphStage(
            kv_cache, layer_idx, config_.pp_layer_offset, layer_idx_is_cache_local);

        if (auto *body = forward_input_construction_ ? forward_input_construction_->paged_body : nullptr)
        {
            requirePagedBody(*body, kv_cache, seq_len, batch_size, request_sequence_lengths_device, device);
            graph.addNode(prefix + "kv_append", ComputeStageFactory::createPagedBodyAppend({
                .device_id = device, .body = body, .layer = pooledKVLayer(kv_stage_layer), .K = buffers.K, .V = buffers.V,
                .k_buffer_id = buffers.idFor(BufferId::K_PROJ), .v_buffer_id = buffers.idFor(BufferId::V_PROJ)}), device);
            graph.addDependency(prefix + "kv_append", rope_dependency);
            for (const auto &source : cache_source_dependencies) graph.addDependency(prefix + "kv_append", source);
            return prefix + "kv_append";
        }
        auto *pooled = forward_input_construction_
            ? forward_input_construction_->pooled_kv : nullptr;
        const auto *pooled_group = forward_input_construction_
            ? forward_input_construction_->pooled_kv_group : nullptr;
        const auto *row_counts = forward_input_construction_ ? forward_input_construction_->serving_row_counts : nullptr;
        if (pooled || pooled_group)
        {
            if (!device.is_cpu() || kv_cache || (pooled && pooled_group) ||
                (pooled && batch_size != 1) ||
                (pooled_group && (pooled_group->empty() ||
                    pooled_group->size() != static_cast<std::size_t>(row_counts ? row_counts->size() : batch_size))) ||
                (row_counts && (pooled || batch_size != 1 ||
                    std::accumulate(row_counts->begin(), row_counts->end(), 0) != seq_len)))
                throw std::invalid_argument("Packed KV requires one CPU seat per live request, without a ring cache");

            const std::span<PooledKVBlockForward *const> members = pooled
                ? std::span<PooledKVBlockForward *const>(&pooled, 1)
                : std::span<PooledKVBlockForward *const>(*pooled_group);
            if (!members.front()) throw std::invalid_argument("Packed KV forward has no owner");
            std::string dependency = rope_dependency;
            int next_row = 0;
            for (std::size_t row = 0; row < members.size(); ++row)
            {
                auto *member = members[row];
                const int live_rows = row_counts ? (*row_counts)[row] : seq_len;
                const int first_row = std::exchange(next_row, next_row + live_rows);
                if (!member || member->pool() != members.front()->pool() || member->table() != members.front()->table())
                    throw std::invalid_argument("Packed KV forward members must share one native authority");
                const auto node = pooled ? prefix + "kv_append" : prefix + "kv_append_r" + std::to_string(row);
                graph.addNode(node, ComputeStageFactory::createPooledKVAppend({
                    .device_id = device, .K = buffers.K, .V = buffers.V, .forward = member,
                    .layer_idx = pooledKVLayerFor(*member, kv_stage_layer), .live_rows = live_rows,
                    .row_offset = first_row, .kv_rotation = config_.kv_rotation,
                    .turboquant_ctx = config_.turboquant_ctx,
                    // A KV-only predictor graph has no attention reader of the layer; sparse
                    // attention reads the rows of the completed one.
                    .completes_layer = mtp_kv_cache_only_graph_active_ ||
                        (qwen4exp::config(config_) && member->role() == PagedKVPageRole::Main),
                }), device);
                // The consumer executes once after every member wrote the named layer.
                graph.addDependency(node, dependency);
                dependency = node;
            }
            return dependency;
        }

        if (kv_cache)
        {
            /*
             * Request-prefill lengths and request-condition append widths are
             * different policies even though both are represented by one
             * device INT32 row at the orchestration boundary. During padded
             * prefill, each value is the number of real rows to copy from a
             * fixed bucket and must govern KV append. During a live MTP main
             * condition, the values are absolute post-append logical lengths
             * used by positions, recurrent state, and terminal-row selection;
             * the KV graph itself appends exactly its captured `seq_len` rows.
             * Binding those absolute lengths as append counts makes the
             * capture guard reject every value greater than `seq_len`, turning
             * the condition append into a silent zero-row operation.
             *
             * Grouped verifier ownership is equally explicit. Compact
             * request-batch prefill also enables all-position logits so it can
             * select one terminal row per request; that output policy does not
             * make its cache mutation speculative. Inferring append semantics
             * from `compute_all_position_logits` would append every padded row
             * and corrupt every request shorter than the physical graph width.
             */
            const int32_t *kv_append_lengths_device =
                !predictor_layout && config_.live_mtp_request_batch_condition
                    ? nullptr
                    : request_sequence_lengths_device;
            const bool phase_split_handoff =
                !predictor_layout && needsPhaseSplitPrefillKVCacheHandoff(total_tokens, kv_cache, device);
            ITensor *append_K = buffers.K;
            ITensor *append_V = buffers.V;
            std::optional<BufferId> append_k_buffer_id = buffers.idFor(BufferId::K_PROJ);
            std::optional<BufferId> append_v_buffer_id = buffers.idFor(BufferId::V_PROJ);
            std::string append_dependency = rope_dependency;

            if (phase_split_handoff)
            {
                if (!buffers.K_full_prefill || !buffers.V_full_prefill)
                {
                    LOG_ERROR("[QwenGraphBase] Phase-split prefill KV handoff requires K_full_prefill/V_full_prefill buffers");
                    throw std::runtime_error("phase-split prefill full K/V buffers missing");
                }
                auto *local_tp = dynamic_cast<ILocalTPContext *>(config_.tp_ctx);
                if (!local_tp)
                {
                    LOG_ERROR("[QwenGraphBase] Phase-split prefill KV handoff requires a LocalTP context");
                    throw std::runtime_error("phase-split prefill KV handoff requires LocalTP context");
                }
                if (device.is_cpu() && local_tp->backend() != CollectiveBackendType::HOST)
                    throw std::runtime_error("phase-split CPU prefill KV handoff requires the declared HOST LocalTP domain");
                if (device.is_gpu() && !local_tp->supportsRawAllgatherOnStreamGraphCapture())
                {
                    LOG_ERROR("[QwenGraphBase] Phase-split prefill KV handoff requires graph-capturable raw allgather");
                    throw std::runtime_error("phase-split prefill KV handoff requires graph-capturable raw allgather");
                }

                const int local_kv_dim = config_.local_n_kv_heads * config_.head_dim;
                const int full_kv_dim = config_.n_kv_heads * config_.head_dim;
                if (!buffers.K || !buffers.V ||
                    local_kv_dim <= 0 ||
                    static_cast<int>(buffers.K->cols()) < local_kv_dim ||
                    static_cast<int>(buffers.V->cols()) < local_kv_dim ||
                    static_cast<int>(buffers.K_full_prefill->cols()) < full_kv_dim ||
                    static_cast<int>(buffers.V_full_prefill->cols()) < full_kv_dim)
                {
                    LOG_ERROR("[QwenGraphBase] Invalid phase-split prefill K/V handoff dimensions"
                              << " local_kv_dim=" << local_kv_dim
                              << " full_kv_dim=" << full_kv_dim);
                    throw std::runtime_error("invalid phase-split prefill K/V handoff dimensions");
                }

                const std::string handoff_node = prefix + "tp_kv_state_allgather";
                graph.addNode(handoff_node,
                              ComputeStageFactory::createTPKVCacheStateAllGather({
                                  .device_id = device,
                                  .tp_ctx = local_tp,
                                  .local_K = buffers.K,
                                  .local_V = buffers.V,
                                  .full_K = buffers.K_full_prefill,
                                  .full_V = buffers.V_full_prefill,
                                  .layer_idx = kv_stage_layer,
                                  .tp_device_idx = config_.tp_device_idx,
                                  .tokens = total_tokens,
                                  .local_kv_dim = local_kv_dim,
                                  .full_kv_dim = full_kv_dim,
                                  .local_k_stride = local_kv_dim,
                                  .local_v_stride = local_kv_dim,
                                  .stage_name = handoff_node,
                                  .local_k_buffer_id = buffers.idFor(BufferId::K_PROJ),
                                  .local_v_buffer_id = buffers.idFor(BufferId::V_PROJ),
                                  .full_k_buffer_id = buffers.idFor(BufferId::K_FULL_PREFILL),
                                  .full_v_buffer_id = buffers.idFor(BufferId::V_FULL_PREFILL),
                              }),
                              device);

                if (execution_policy.key_cache.transformsOnRead() &&
                    !cache_source_dependencies.empty())
                {
                    for (const auto &dep : cache_source_dependencies)
                    {
                        if (!dep.empty())
                            graph.addDependency(handoff_node, dep);
                    }
                }
                else
                {
                    /*
                     * Without RoPE-on-read the replicated cache must receive
                     * post-RoPE K. Make the full-row allgather consume the RoPE
                     * output directly. With RoPE-on-read, the branch above
                     * gathers pre-RoPE K while Q RoPE proceeds independently.
                     */
                    graph.addDependency(handoff_node, rope_dependency);
                }

                append_K = buffers.K_full_prefill;
                append_V = buffers.V_full_prefill;
                append_k_buffer_id = buffers.idFor(BufferId::K_FULL_PREFILL);
                append_v_buffer_id = buffers.idFor(BufferId::V_FULL_PREFILL);
                append_dependency = handoff_node;
            }

            graph.addNode(prefix + "kv_append",
                          ComputeStageFactory::createKVCacheAppend({
                              .device_id = device,
                              .K = append_K,
                              .V = append_V,
                              .kv_cache = kv_cache,
                              .layer_idx = kv_stage_layer,
                              .seq_idx = first_seq_idx,
                              .num_tokens = total_tokens,
                              .batch_size = batch_size,
                              .seq_len = seq_len,
                              .append_semantics =
                                  config_.grouped_mtp_verifier
                                      ? KVCacheAppendSemantics::DecodeEquivalentVerifier
                                      : KVCacheAppendSemantics::Standard,
                              .request_sequence_lengths_device =
                                  kv_append_lengths_device,
                              .kv_cache_scale_k = config_.kv_cache_scale_k,
                              .kv_cache_scale_v = config_.kv_cache_scale_v,
                              .head_dim = config_.head_dim,
                              .turboquant_ctx = config_.turboquant_ctx,
                              .kv_rotation = config_.kv_rotation,
                              .k_buffer_id = append_k_buffer_id,
                              .v_buffer_id = append_v_buffer_id,
                          }),
                          device);

            // In rope-on-read mode the RoPE stage skips K mutation, but it still
            // carries the Q/K norm dependencies. Appending directly after QKV GEMM
            // can cache pre-normalized K on Qwen3.5 FA layers.
            graph.addDependency(prefix + "kv_append", append_dependency);
            return prefix + "kv_append";
        }

        return rope_dependency;
    }

    int QwenGraphBase::pooledKVLayerFor(const PooledKVBlockForward &member, int stage_layer) const
    {
        const int layer = member.role() == PagedKVPageRole::Shifted ? stage_layer : pooledKVLayer(stage_layer);
        const auto section = member.kvSection(layer).index;
        if (layer < 0 || section >= member.pageLayout().sections.size())
            throw std::invalid_argument("Pooled " + std::string(toString(member.role())) + " history has no layer " +
                                        std::to_string(layer));
        return static_cast<int>(section);
    }

    void QwenGraphBase::requirePagedBody(const IPagedBodyRecorder &body, const IKVCache *kv_cache, int seq_len, int batch_size,
        const int32_t *sequence_lengths_device, DeviceId device) const
    {
        const auto &b = body.binding();
        if (!device.is_gpu() || kv_cache || forward_input_construction_->pooled_kv || forward_input_construction_->pooled_kv_group)
            throw std::invalid_argument("A serving body on a GPU has the page pool as the only owner of its KV");
        const bool counted_piece = !b.decode && b.piece != nullptr && batch_size == 1 &&
            sequence_lengths_device == reinterpret_cast<const int32_t *>(&b.piece->rows);
        if ((sequence_lengths_device && !counted_piece) || b.rows != seq_len * batch_size || (b.decode ? seq_len != b.width : batch_size != 1))
            throw std::invalid_argument("A serving body has exact rows: the same number of each request, or some of one request");
    }

    bool QwenGraphBase::constructsPooledKV() const noexcept
    {
        return forward_input_construction_ &&
               (forward_input_construction_->pooled_kv || forward_input_construction_->pooled_kv_group);
    }

    int QwenGraphBase::pooledKVLayer(int stage_layer) const
    {
        // A predictor body names only its own layers, counted from zero.
        if (const auto *body = forward_input_construction_ ? forward_input_construction_->paged_body : nullptr; body && body->binding().predictor)
            return stage_layer;
        if (config_.layer_types.empty())
            return stage_layer;
        // The map names the layers of the whole model; a pipeline stage counts from its first one.
        const auto first = config_.layer_types.begin() + config_.pp_layer_offset;
        if (stage_layer < 0 || stage_layer >= config_.layer_types.end() - first || first[stage_layer] != "full_attention")
            throw std::invalid_argument("Pooled KV names layer " + std::to_string(stage_layer) +
                                        ", which is not a full-attention layer of this graph");
        // Same ordering as HybridLayerMap::toKVIndex: attention layers in model order.
        return static_cast<int>(std::count(first, first + stage_layer, "full_attention"));
    }

    std::optional<std::string> QwenGraphBase::addModelAttentionConsumer(
        ComputeGraph &graph, const AttentionConsumerBinding &binding)
    {
        (void)graph;
        (void)binding;
        return std::nullopt;
    }

    std::string QwenGraphBase::addModelAttentionPreparation(
        ComputeGraph &graph,const AttentionConsumerBinding &binding)
    {
        (void)graph;(void)binding;return {};
    }

    std::unique_ptr<QwenGraphBase::ModelInvocationPrefix> QwenGraphBase::addModelInvocationPrefix(
        ComputeGraph&,const ForwardInput&,DeviceId,ModelInvocationShape)
    {
        if(config_.ngram_lookup_schedule!=GraphConfig::NgramLookupSchedule::ConsumerScheduled)
            throw std::invalid_argument("This model does not implement the requested early current lookup candidate");
        return std::make_unique<ModelInvocationPrefix>();
    }

    std::string QwenGraphBase::addModelLayerInput(ComputeGraph &graph,const ForwardInput &input,
        int layer,DeviceId device,const std::string &dependency,ModelInvocationPrefix &prefix)
    {
        (void)graph;(void)input;(void)layer;(void)device;(void)prefix;return dependency;
    }

    FullAttentionLayerIdentity QwenGraphBase::mainAttentionIdentity(int source, const IKVCache *cache) const
    {
        // Hybrid caches retain public global layer coordinates; plain PP caches
        // expose compact local indices. Compression remains entirely cache-owned.
        const auto index = dynamic_cast<const IHybridKVCache *>(cache)
            ? GraphCacheLayerIndex::ModelGlobal : GraphCacheLayerIndex::CacheLocal;
        const int end = config_.total_n_layers > 0 ? config_.total_n_layers
                                                 : config_.pp_layer_offset + config_.n_layers;
        return FullAttentionLayerIdentity::main(
            LayerGraphSourceIdentity::main(source, end, config_.pp_layer_offset, index),
            qwen4exp::config(config_) ? GraphAttentionConsumer::Selected : GraphAttentionConsumer::Dense);
    }

    std::string QwenGraphBase::addKVCacheAndAttention(
        ComputeGraph &graph,
        const std::string &prefix,
        ActivationBuffers &buffers,
        const LayerWeights &consumer_weights,
        const FullAttentionLayerIdentity &identity,
        int seq_len,
        int batch_size,
        int local_n_heads,
        int local_n_kv_heads,
        IKVCache *kv_cache,
        const int *position_ids,
        const void *position_ids_device,
        const int32_t *request_sequence_lengths_device,
        DeviceId device,
        bool has_qkv_proj,
        const attention::AttentionExecutionPolicy &execution_policy,
        const std::string &rope_dependency,
        const std::vector<std::string> &cache_source_dependencies,
        const Qwen4ExpPredictorProjectionLayout *predictor_layout)
    {
        if (isQwen4ExpPredictorPolicy(identity.source().sourcePolicy()) != (predictor_layout!=nullptr))
            throw std::invalid_argument("Shared predictor attention requires its explicit authenticated projection layout");
        (void)position_ids_device;
        int total_tokens = batch_size * seq_len;
        const int layer_idx = identity.source().sourceLayer();
        const int kv_stage_layer = identity.source().cacheLayer();
        const bool phase_split_handoff =
            !predictor_layout && needsPhaseSplitPrefillKVCacheHandoff(total_tokens, kv_cache, device);

        // This handoff precedes every get_k/get_v, gather and dense attention
        // decision. A sparse model therefore consumes persistent native bytes
        // without accidentally admitting a converted full-bank producer.
        if (!buffers.normalized || !buffers.Q || !buffers.attn_output)
            throw std::invalid_argument("Attention consumer handoff requires prepared input, Q and output arena views");
        AttentionConsumerBinding consumer{
            .layerIdentity=identity,.weights=consumer_weights,.prefix=prefix,.device=device,
            .projectionInput={*buffers.normalized,buffers.idFor(BufferId::NORMALIZED)},
            .preparedQuery={*buffers.Q,buffers.idFor(BufferId::Q_PROJ)},
            .output={*buffers.attn_output,buffers.idFor(BufferId::ATTN_OUTPUT)},
            .cache=kv_cache,.modelLayer=layer_idx,.cacheLayer=kv_stage_layer,
            .queryRows=total_tokens,.requests=batch_size,.queryHeads=local_n_heads,
            .kvHeads=phase_split_handoff ? config_.n_kv_heads : local_n_kv_heads,
            .queryHeadStart=local_n_heads==config_.n_heads ? 0 : config_.head_start,
            .kvHeadStart=kv_cache ? kv_cache->kv_head_start() : 0,
            .keyPolicy=execution_policy.key_cache,
            .projectionInputReady=prefix+"attn_norm",.preparedQueryReady=rope_dependency,
            .nativeCacheReady={},.kvRotation=config_.kv_rotation};
        consumer.requireLayerIdentity();
        const auto model_preparation=addModelAttentionPreparation(graph,consumer);
        auto append_dependencies=cache_source_dependencies;
        if(!model_preparation.empty()) append_dependencies.push_back(model_preparation);
        const std::string kv_append_dependency=addKVCacheAppend(
            graph,prefix,buffers,kv_stage_layer,seq_len,batch_size,kv_cache,
            request_sequence_lengths_device,device,execution_policy,rope_dependency,
            append_dependencies,/*layer_idx_is_cache_local=*/true,0,predictor_layout);
        consumer.nativeCacheReady=kv_append_dependency;
        if(!model_preparation.empty())
            graph.addDependency(kv_append_dependency,model_preparation);
        if (auto terminal=addModelAttentionConsumer(graph,consumer))
            return *terminal;
        if (identity.consumer() == GraphAttentionConsumer::Selected)
            throw std::logic_error("Flash Next full-attention layer requires a native selected-index graph consumer");

        if (auto *body = forward_input_construction_ ? forward_input_construction_->paged_body : nullptr)
        {
            // The pages are the only source, for the first row of a request as for any other.
            graph.addNode(prefix + "attention", ComputeStageFactory::createPagedBodyAttention({
                .device_id = device, .body = body, .layer = pooledKVLayer(kv_stage_layer), .Q = buffers.Q, .output = buffers.attn_output,
                .q_buffer_id = buffers.idFor(BufferId::Q_PROJ), .output_buffer_id = buffers.idFor(BufferId::ATTN_OUTPUT)}), device);
            graph.addDependency(prefix + "attention", kv_append_dependency);
            return prefix + "attention";
        }

        // --- Determine K/V source for attention ---
        ITensor *K_for_attn = buffers.K;
        ITensor *V_for_attn = buffers.V;
        int kv_len = total_tokens;
        bool use_gather_stage = false;

        if (kv_cache && !device.is_gpu())
        {
            int cached_tokens = kv_cache->get_cached_tokens(kv_stage_layer, 0);
            if (cached_tokens > 0 && batch_size == 1)
            {
                K_for_attn = kv_cache->get_k(kv_stage_layer, 0);
                V_for_attn = kv_cache->get_v(kv_stage_layer, 0);
                kv_len = cached_tokens;
                LOG_TRACE("[QwenGraphBase] Layer " << layer_idx << " using cached K/V (decode mode)");
            }
            else if (cached_tokens > 0 && batch_size > 1)
            {
                if (buffers.gathered_K && buffers.gathered_V)
                {
                    use_gather_stage = true;
                    K_for_attn = buffers.gathered_K;
                    V_for_attn = buffers.gathered_V;
                    kv_len = cached_tokens;
                    LOG_TRACE("[QwenGraphBase] Layer " << layer_idx << " using gathered K/V (batched decode)");
                }
                else
                {
                    LOG_WARN("[QwenGraphBase] Layer " << layer_idx
                                                      << " batched decode but no gather buffers");
                }
            }
        }
        else if (kv_cache && device.is_gpu())
        {
            /*
             * GPU attention resolves the live cache through its captured
             * device-state read. Keep only a host-known launch horizon here;
             * neither cache metadata nor cache-sized tensor wrappers belong in
             * graph construction. The first position ID is request geometry,
             * not a mirror of the cache's canonical head/count allocation.
             */
            const int request_offset =
                position_ids ? std::max(0, position_ids[0]) : 0;
            kv_len = std::clamp(
                request_offset + seq_len,
                std::max(1, seq_len),
                std::max(1, kv_cache->max_seq_len()));
        }

        // --- KV Cache Gather (batched decode) ---
        if (use_gather_stage)
        {
            graph.addNode(prefix + "kv_gather",
                          ComputeStageFactory::createKVCacheGather({
                              .kv_cache = kv_cache,
                              .layer_idx = kv_stage_layer,
                              .batch_size = batch_size,
                              .out_K = buffers.gathered_K,
                              .out_V = buffers.gathered_V,
                          }),
                          device);
            graph.addDependency(prefix + "kv_gather", prefix + "kv_append");
        }

        // --- Attention Compute ---
        {
            AttentionMode mode = detect_attention_mode(batch_size, seq_len, kv_len);
            LOG_TRACE("[QwenGraphBase] Layer " << layer_idx
                                               << " attention mode: " << attention_mode_name(mode)
                                               << " (batch=" << batch_size << ", seq=" << seq_len << ", kv=" << kv_len << ")");

            AttentionComputeStage::Params attn_params;
            attn_params.device_id = device;
            attn_params.Q = buffers.Q;
            attn_params.K = K_for_attn;
            attn_params.V = V_for_attn;
            attn_params.output = buffers.attn_output;
            attn_params.batch_size = batch_size;
            attn_params.seq_len = seq_len;
            attn_params.kv_len = kv_len;
            attn_params.n_heads = local_n_heads;
            /*
             * Phase-split prefill seeds an unsharded cache so replicated decode
             * can run without a KV collective. Prefill must consume that same
             * post-append cache to remain numerically identical across full and
             * chunked requests. The attention kernel therefore sees global KV
             * geometry while its Q heads remain TP-local; head_start plus
             * gqa_n_rep maps each local Q head to the correct replicated KV head.
             */
            const int attention_n_kv_heads =
                phase_split_handoff ? config_.n_kv_heads : local_n_kv_heads;
            attn_params.n_kv_heads = attention_n_kv_heads;
            attn_params.head_dim = config_.head_dim;
            /*
             * `head_start` maps a participant-local Q head index into the
             * global GQA head space.  A replicated dense graph instead binds
             * the complete Q row `[0, n_heads)` on every participant, so its
             * local index is already the global index and the offset must be
             * zero.  Retaining the primary TP assignment here made identical
             * replicated Q/K/V and shifted-cache bytes select different KV
             * heads on non-zero participants.
             *
             * Resolve this from the emitted tensor geometry rather than from
             * a mode name: any graph that owns all query heads starts at zero;
             * a genuinely sharded prefill continues to use its typed TP
             * assignment below.
             */
            const bool owns_full_query_head_range =
                local_n_heads == config_.n_heads;
            attn_params.head_start =
                owns_full_query_head_range ? 0 : config_.head_start;
            // GQA rep: only when KV heads are replicated (not column-parallel)
            if (attention_n_kv_heads == config_.n_kv_heads &&
                config_.n_kv_heads > 0 &&
                local_n_heads != config_.n_heads)
                attn_params.gqa_n_rep = config_.n_heads / config_.n_kv_heads;
            attn_params.causal = true;
            attn_params.window_size = -1;
            attn_params.attention_mode = mode;
            attn_params.auto_detect_mode = true;
            /*
             * The graph resolves physical parallelism and cached-K encoding
             * once. The exact same value already governed RoPE and cache append,
             * so the attention consumer cannot silently choose different bytes.
             */
            attn_params.execution_policy = execution_policy;
            attn_params.workspace_scores = buffers.workspace_scores;
            attn_params.workspace_context = buffers.workspace_context;
            /*
             * Qwen attention has no external additive mask tensor. CUDA and
             * ROCm FA2 derive causal, sliding-window, and continuation bounds
             * from their device-owned attention geometry. Historically this
             * field aliased GEMM_WORKSPACE even though no stage populated it
             * as a mask; graph replay could consequently interpret recycled
             * GEMM bytes with a new live-KV stride. Leave the optional mask
             * null here. Explicit-mask kernel and stage callers retain their
             * separate API contract.
             */
            auto *pooled = forward_input_construction_ ? forward_input_construction_->pooled_kv : nullptr;
            const auto *pooled_group = forward_input_construction_ ? forward_input_construction_->pooled_kv_group : nullptr;
            if (pooled || pooled_group)
            {
                attn_params.pooled_forwards = pooled ? std::vector<PooledKVBlockForward *>{pooled} : *pooled_group;
                attn_params.pooled_layer = pooledKVLayerFor(*attn_params.pooled_forwards.front(), kv_stage_layer);
                // Staged layer data is the only attention source, including
                // the first prompt chunk; never read transient K/V projections.
                attn_params.K = nullptr;
                attn_params.V = nullptr;
            }
            else
                attn_params.kv_cache = kv_cache;
            attn_params.layer_idx = kv_stage_layer;
            attn_params.active_query_rows_device =
                device.is_gpu() && batch_size == 1
                    ? request_sequence_lengths_device
                    : nullptr;
            /*
             * Cache-backed attention has one source: the post-append native
             * KV cache, on CPU and GPU. This is true for prefill, continuation
             * prefill, serial decode, and grouped verifier rows. Selecting the
             * transient projection buffer for one phase changes both precision
             * and RoPE timing, breaking batch invariance. Backends missing a
             * native or converted grouped cache view fail at that contract
             * boundary; there is no projection-buffer fallback.
             */
            attn_params.position_offset = position_ids ? position_ids[0] : 0;
            attn_params.mpi_ctx = mpi_ctx_.get();
            attn_params.q_buffer_id = buffers.idFor(BufferId::Q_PROJ);
            attn_params.output_buffer_id = buffers.idFor(BufferId::ATTN_OUTPUT);
            // NOTE: workspace_scores/workspace_context are no longer registered in
            // the arena (CPUFlashAttentionKernelT doesn't use them — O(S²) dead
            // buffers removed). Don't set buffer_ids for the contract.
            attn_params.turboquant_ctx = config_.turboquant_ctx;
            attn_params.kv_rotation = config_.kv_rotation;

            graph.addNode(prefix + "attention",
                          ComputeStageFactory::createAttentionCompute(attn_params),
                          device);

            if (use_gather_stage)
                graph.addDependency(prefix + "attention", prefix + "kv_gather");
            else if (kv_cache)
            {
                graph.addDependency(prefix + "attention", kv_append_dependency);
                if (phase_split_handoff)
                    graph.addDependency(prefix + "attention", rope_dependency);
            }
            else if (pooled || pooled_group)
                graph.addDependency(prefix + "attention", kv_append_dependency);
            else
                graph.addDependency(prefix + "attention", rope_dependency);
        }

        return prefix + "attention";
    }

    std::string QwenGraphBase::addWoProjection(
        ComputeGraph &graph,
        const std::string &prefix,
        ActivationBuffers &buffers,
        TensorBase *wo_weight,
        const WeightBinding *wo_binding,
        int total_tokens,
        DeviceId device,
        const std::string &dependency,
        const std::string &wo_node_suffix,
        std::optional<DeviceRowRange> verifier_rows,
        Qwen4ExpProjectionArithmetic arithmetic,
        QuantizedActivationOperandPrecision activation_precision)
    {
        if (!wo_weight)
            return dependency;

        int wo_n = static_cast<int>(wo_weight->shape()[0]);
        int wo_k = static_cast<int>(wo_weight->shape()[1]);
        /*
         * Grouped verifier rows are promoted through the attention output
         * projection as a normal small-M GEMM.  The serial M=1 verifier loop is
         * kept available inside GEMMStage for explicit diagnostics, but the
         * production graph relies on the Phase 9.8 dense verifier proof of
         * byte-identical runtime-M grouped output instead of paying a row-copy
         * loop in every attention block.
         */
        const bool force_decode_equivalent_wo_verifier_prefill =
            (device.is_cpu() || device.is_cuda() || device.is_rocm()) &&
            total_tokens > 1 &&
            (config_.usesMTPGroupedDecodeEquivalentRows() ||
             arithmetic == Qwen4ExpProjectionArithmetic::DecodeEquivalentVerifier ||
             activation_precision == QuantizedActivationOperandPrecision::TwoTermQ8);

        std::string wo_node = prefix + wo_node_suffix;
        graph.addNode(wo_node,
                      ComputeStageFactory::createGEMM({
                          .device_id = device,
                          .A = buffers.attn_output,
                          .B = wo_weight,
                          .C = buffers.attn_proj,
                          .m = total_tokens,
                          .n = wo_n,
                          .k = wo_k,
                          .alpha = 1.0f,
                          .beta = 0.0f,
                          .transpose_B = false,
                          .gemm_context = GemmContext::ATTN,
                          .a_buffer_id = buffers.idFor(BufferId::ATTN_OUTPUT),
                          .c_buffer_id = buffers.idFor(BufferId::ATTN_PROJ),
                          .force_decode_equivalent_verifier_prefill = force_decode_equivalent_wo_verifier_prefill,
                          .verifier_row_range = verifier_rows,
                          .prefill_live_rows = (!verifier_rows && !force_decode_equivalent_wo_verifier_prefill && total_tokens > 1)
                              ? prefillCollectiveRows(device, total_tokens) : std::nullopt,
                          .prepared_ref = preparedRefForGraphWeight(wo_binding, device),
                          .prepared_store = prepared_weight_store_,
                          .quantized_operand_precision = activation_precision,
                      }),
                      device);
        graph.addDependency(wo_node, dependency);
        return wo_node;
    }

    std::string QwenGraphBase::addWoAllreduce(
        ComputeGraph &graph,
        const std::string &prefix,
        ActivationBuffers &buffers,
        TensorBase *wo_weight,
        const WeightBinding *wo_binding,
        int total_tokens,
        int layer_idx,
        DeviceId device,
        const std::string &dependency,
        const std::string &allreduce_node_suffix,
        const Qwen4ExpPredictorProjectionLayout *predictor_layout,
        std::optional<DeviceRowRange> predictor_rows)
    {
        if (!wo_weight ||
            !isRowParallelSharded(wo_weight, wo_binding) ||
            !needsTPAllreduce() ||
            !(predictor_layout ? predictor_layout->attentionNeedsReduction()
                               : attentionTPAllreduceEnabledForCurrentGraph()))
        {
            return dependency;
        }

        if (static_cast<bool>(predictor_layout) != predictor_rows.has_value() ||
            (predictor_rows && (predictor_rows->physicalRows() != total_tokens || predictor_rows->captureIdentity().repeats_per_row!=1)))
            throw std::invalid_argument("Predictor Wo collective requires the same original token-row authority");
        std::optional<NativeAllreduceRequestRows> native_rows;
        if (predictor_rows && predictor_rows->countOwner() && device.is_gpu())
            native_rows.emplace(1,total_tokens,config_.d_model,predictor_rows->countOwner());
        const size_t allreduce_count =
            static_cast<size_t>(total_tokens) *
            static_cast<size_t>(config_.d_model);
        const std::string allreduce_node = prefix + allreduce_node_suffix;
        auto allreduce_stage = createTPAllreduceStage(
            buffers.attn_proj,
            allreduce_count,
            device,
            layer_idx,
            /*is_attention=*/true,
            allreduce_node,
            buffers.idFor(BufferId::ATTN_PROJ), {}, std::nullopt, native_rows,
            predictor_layout ? std::optional{ForwardExecutionPhase::Decode} : std::nullopt);
        if (!allreduce_stage)
            return dependency;

        graph.addNode(allreduce_node, std::move(allreduce_stage), device);
        graph.addDependency(allreduce_node, dependency);
        return allreduce_node;
    }

} // namespace llaminar2
