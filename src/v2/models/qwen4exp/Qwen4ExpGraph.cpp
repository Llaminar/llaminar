/**
 * @file Qwen4ExpGraph.cpp
 * @brief Bind exact Flash Next model operands to reusable participant-local graph builders.
 *
 * Ordinary core blocks retain H-wide projections and explicit TP collectives.
 * Branch mixers retain the 4H residual; lexical table storage is rank-owned.
 * Sparse indexer pools and lexical histories attach to the canonical KV cache
 * so reset, rollback and prefix archive share one lifecycle and frontier.
 */
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/compute_stages/stages/qwen4exp/PooledSparseAttentionStage.h"
#include "execution/compute_stages/stages/qwen4exp/ServingRowHistoryStage.h"
#include "Qwen4ExpGraph.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"
#include "execution/moe/MoEOverlayNoPeerResidency.h"
#include "execution/moe/MoEIntermediateShardStaticGraphAdmission.h"
#include "Qwen4ExpEarlyCurrentInput.h"
#include "execution/qwen4exp/PooledImmutableSourceRootBinding.h"
#include "execution/qwen4exp/PooledImmutableRetainedParticipants.h"
#include "collective/ILocalTPContext.h"
#include "execution/local_execution/graph/ReadAheadParticipantContract.h"
#include "kernels/qwen4exp/PooledImmutableSourcePreparedStorage.h"
#include "Qwen4ExpConfig.h"
#include "Qwen4ExpGraphExtension.h"
#include "Qwen4ExpReplicatedPLECohort.h"
#include "execution/local_execution/orchestrators/Qwen4ExpFixedHeadPipelinePort.h"
#include "../../execution/prefix_cache/PrefixCacheFingerprint.h"
#include "Qwen4ExpBufferLayout.h"
#include "Qwen4ExpTrunkBinding.h"
#include "Qwen4ExpRetainedM1HCFFNPolicy.h"
#include "execution/compute_stages/stages/MoEIntermediateShardPipeline.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "models/qwen4exp/Qwen4ExpSequenceParallelHCPolicy.h"
#include "execution/compute_stages/ComputeStageFactory.h"
#include "execution/compute_stages/stages/HiddenStateRowSelectStage.h"
#include "../../execution/compute_stages/stages/qwen4exp/Qwen4ExpPLEBuilder.h"
#include "../../execution/compute_stages/stages/qwen4exp/Qwen4ExpSparseAttentionBuilder.h"
#include "../../execution/local_execution/graph/GraphResolver.h"
#include "../../execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../loaders/ModelContext.h"
#include "../../kernels/IHybridKVCache.h"
#include "../../backends/ExplicitGPUStream.h"
#include "../../tensors/Tensors.h"
#include "../../transfer/TransferEngine.h"
#include "../../utils/DebugEnv.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCPUMegakernelStages.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCPUGroupedVerifierStages.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCPUPrefillSPHCStage.h"
#include "models/qwen4exp/Qwen4ExpRetainedGDNPreAttentionPolicy.h"
#if defined(HAVE_ROCM) || defined(HAVE_CUDA)
#include "execution/compute_stages/stages/qwen4exp/RetainedGDNPreAttentionStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedQSAAttentionStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedROCmPrefillGDNStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierGDNStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierQSAStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedROCmPrefillQSAStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedPrefillSPHCStage.h"
#endif
#ifdef HAVE_CUDA
#include "execution/compute_stages/stages/qwen4exp/CUDAPagedSparseAttentionStage.h"
#include "execution/compute_stages/stages/qwen4exp/CUDAServingPLEStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAPrefillGDNStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAPrefillQSAStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierGDNStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierQSAStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAMappedGroupedVerifierHCFFNStage.h"
#include "execution/serving/GPUServingRecurrentStateBank.h"
#include "kernels/common/PagedBodyRecorder.h"
#include "kernels/common/SeatStateScope.h"
#endif
#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
    Qwen4ExpGraph::Qwen4ExpGraph(const GraphConfig &config, std::shared_ptr<IMPIContext> mpi)
        : Qwen35MoEGraph(config, std::move(mpi)),
          sparse_attention_arithmetic_(qwen4exp::graphExtensionOrDefault(config_).attention_arithmetic),
          sparse_attention_phase_schedule_(qwen4exp::graphExtensionOrDefault(config_).attention_phase_schedule)
    {
        if (!qwen4exp::config(config_))
            throw std::invalid_argument(
                "Flash Next graph requires an authenticated exact GGUF configuration");
        qwen4exp::validateQwenSparseAttentionArithmetic(sparse_attention_arithmetic_,
                                                        config_.default_device.type);
        if (sparse_attention_arithmetic_ ==
            qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33)
            throw std::invalid_argument(
                "QSA graph requires a base setup program, not a resolved native Decode33 program");
        qwen4exp::validateQwenSparseAttentionPhaseSchedule(sparse_attention_phase_schedule_,
                                                           config_.default_device.type);
        if (sparse_attention_phase_schedule_ ==
                qwen4exp::QwenSparseAttentionPhaseSchedule::Prefill8Decode33 &&
            (sparse_attention_arithmetic_ !=
                 qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals ||
             config_.max_request_count != 1))
            throw std::invalid_argument(
                "QSA prefill8_decode33 requires explicit fp16_tile and the canonical single-request graph family");
    }
void Qwen4ExpGraph::postLayerComposition(ComputeGraph &graph, const LayerComposition &composition)
{
    if(!forward_input_construction_)return;
    const auto &input=*forward_input_construction_;
#ifdef HAVE_CUDA
    if (input.paged_body && composition.device.is_cuda())
    {
        const int total_rows = input.batch_size * input.seq_len;
        const bool piece = input.paged_body->binding().piece != nullptr;
        const bool decode_equiv = !piece || total_rows <= kServingDecodeRows;
        const std::string layer_prefix = "layer" + std::to_string(composition.layer) + "_";
        bool lowered_pre = false;
        if (isGDNLayer(composition.layer))
        {
            lowered_pre = decode_equiv
                ? lowerRetainedCUDAGroupedVerifierGDN(graph, layer_prefix + "gdn_proj", composition.input_boundary)
                : lowerRetainedCUDAPrefillGDN(graph, layer_prefix + "gdn_proj", composition.input_boundary);
        }
        else
        {
            lowered_pre = decode_equiv
                ? lowerRetainedCUDAGroupedVerifierQSA(graph, layer_prefix, composition.input_boundary)
                : lowerRetainedCUDAPrefillQSA(graph, layer_prefix, composition.input_boundary, false, nullptr);
        }
        const bool lowered_post = decode_equiv
            ? lowerCUDARetainedGroupedVerifierHCFFN(graph, composition.attention_terminal)
            : lowerCUDARetainedPrefillHCFFN(graph, composition.attention_terminal);
        if (!lowered_pre || !lowered_post)
        {
            if (input.graph_submission_intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration)
            {
                throw std::logic_error(
                    "Qwen4ExpGraph CUDA paged serving requires persistent megakernel lowering for " +
                    layer_prefix + " on " + composition.device.toString() +
                    " (lowered_pre=" + std::string(lowered_pre ? "true" : "false") +
                    ", lowered_post=" + std::string(lowered_post ? "true" : "false") + ")");
            }
        }
        else
        {
            graph.setExecutableMemoryClass(GPUGraphExecutableClass::BoundedMegakernel);
        }
        return;
    }
#endif
    if (composition.device.is_gpu() &&
        input.execution_phase == ForwardExecutionPhase::Prefill &&
        (input.execution_role == ForwardExecutionRole::MainInference ||
         input.execution_role == ForwardExecutionRole::MTPCondition) &&
        input.seq_len > 1 && input.batch_size == 1)
    {
#ifdef HAVE_ROCM
        if (composition.device.is_rocm())
        {
            const bool reserve_rocm_prefill_coresidency = config_.moe.routed_expert_plan &&
                ((config_.moe.routed_expert_plan->usesExpertOverlayAuthority() &&
                  !MoEOverlayNoPeerResidency::hasNoPeerTopology(*config_.moe.routed_expert_plan) &&
                  !hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan)) ||
                 hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan));
            const std::string layer_prefix = "layer" + std::to_string(composition.layer) + "_";
            const bool trimmed_terminal_m1 =
                composition.layer == config_.n_layers - 1 &&
                composition.attention_terminal == (layer_prefix + "hc_attn_write_trimmed");
            bool terminal_qsa_applied = false;
            const bool lowered_pre = isGDNLayer(composition.layer)
                ? lowerRetainedROCmPrefillGDN(graph, layer_prefix + "gdn_proj",
                                              composition.input_boundary,
                                              reserve_rocm_prefill_coresidency)
                : lowerRetainedROCmPrefillQSA(graph, layer_prefix,
                                              composition.input_boundary,
                                              trimmed_terminal_m1,
                                              &terminal_qsa_applied,
                                              reserve_rocm_prefill_coresidency);
            if (terminal_qsa_applied)
            {
                if (auto *trim_attn_node = graph.getNode(layer_prefix + "trim_attn_stage"))
                {
                    HiddenStateRowSelectStage::Params p;
                    p.device_id = composition.device;
                    p.input = buffers_.layer_buffers.attn_proj;
                    p.output = buffers_.layer_buffers.normalized;
                    p.seq_len = 1;
                    p.d_model = config_.d_model;
                    p.selected_row_idx = 0;
                    p.input_buffer_id = BufferId::ATTN_PROJ;
                    p.output_buffer_id = BufferId::NORMALIZED;
                    p.selection_policy = HiddenStateRowSelectStage::SelectionPolicy::FixedDeviceRow;
                    trim_attn_node->stage = ComputeStageFactory::createHiddenStateRowSelect(std::move(p));
                }
            }
            bool lowered_post = false;
            bool lowered_mapped_post = false;
            if (trimmed_terminal_m1)
            {
                if (lowerROCmMappedRetainedGroupedVerifierHCFFN(graph, composition.attention_terminal))
                {
                    (void)lowerROCmMappedOverlayReturnFoldGate(graph, layer_prefix);
                    lowered_post = true;
                    lowered_mapped_post = true;
                }
                else if (config_.d_model == 2560)
                {
                    lowerRetainedM1HCFFNMainInference(graph, composition.attention_terminal);
                    lowered_post = true;
                }
                else
                {
                    lowered_post = lowerROCmGroupedVerifierHCFFN(graph, composition.attention_terminal);
                }
            }
            else
            {
                lowered_post = lowerROCmRetainedPrefillHCFFN(graph, composition.attention_terminal);
                if (!lowered_post)
                {
                    lowered_post = lowerROCmMappedRetainedPrefillHCFFN(graph, composition.attention_terminal);
                    if (lowered_post)
                    {
                        lowered_mapped_post = true;
                        (void)lowerROCmMappedOverlayReturnFoldGate(graph, layer_prefix);
                    }
                }
            }
            if (!lowered_pre)
                (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.input_boundary);
            if (!lowered_post)
                (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.attention_terminal);
            if (const auto *ord_node = graph.getNode(layer_prefix + "moe_overlay_continuation_routes_ordered_reduce"))
            {
                if (const auto *ord_stage = dynamic_cast<const MoECanonicalRouteReduceStage *>(ord_node->stage.get());
                    ord_stage && ord_stage->params().node_local_shared_expert_output != nullptr)
                {
                    throw std::logic_error(
                        "Qwen4ExpGraph ROCm fused node-local shared-expert reduction was not lowered for " +
                        layer_prefix + " on " + composition.device.toString());
                }
            }
            if (lowered_pre && (lowered_mapped_post || (lowered_post && (!config_.tp_ctx || config_.tp_ctx->degree() == 1))) &&
                !requiresHeterogeneousTicketSegmentation(graph.nativeCaptureEnvelope()))
                graph.setExecutableMemoryClass(GPUGraphExecutableClass::BoundedMegakernel);
            return;
        }
#endif
#ifdef HAVE_CUDA
        if (composition.device.is_cuda())
        {
            const std::string layer_prefix = "layer" + std::to_string(composition.layer) + "_";
            const bool trimmed_terminal_m1 =
                composition.layer == config_.n_layers - 1 &&
                composition.attention_terminal == (layer_prefix + "hc_attn_write_trimmed");
            bool terminal_qsa_applied = false;
            const bool lowered_pre = isGDNLayer(composition.layer)
                ? lowerRetainedCUDAPrefillGDN(graph, layer_prefix + "gdn_proj",
                                              composition.input_boundary)
                : lowerRetainedCUDAPrefillQSA(graph, layer_prefix,
                                              composition.input_boundary,
                                              trimmed_terminal_m1,
                                              &terminal_qsa_applied);
            if (terminal_qsa_applied)
            {
                if (auto *trim_attn_node = graph.getNode(layer_prefix + "trim_attn_stage"))
                {
                    HiddenStateRowSelectStage::Params p;
                    p.device_id = composition.device;
                    p.input = buffers_.layer_buffers.attn_proj;
                    p.output = buffers_.layer_buffers.normalized;
                    p.seq_len = 1;
                    p.d_model = config_.d_model;
                    p.selected_row_idx = 0;
                    p.input_buffer_id = BufferId::ATTN_PROJ;
                    p.output_buffer_id = BufferId::NORMALIZED;
                    p.selection_policy = HiddenStateRowSelectStage::SelectionPolicy::FixedDeviceRow;
                    trim_attn_node->stage = ComputeStageFactory::createHiddenStateRowSelect(std::move(p));
                }
            }
            bool lowered_post = false;
            if (trimmed_terminal_m1)
            {
                lowered_post = lowerCUDARetainedGroupedVerifierHCFFN(graph, composition.attention_terminal);
                if (!lowered_post &&
                    config_.moe.routed_expert_plan &&
                    hasCUDAMappedRetainedM1OverlayTopology(*config_.moe.routed_expert_plan))
                {
                    lowered_post = lowerCUDAMappedGroupedVerifierHCFFN(graph, composition.attention_terminal);
                    if (lowered_post)
                        (void)lowerCUDAMappedOverlayReturnFoldGate(graph, layer_prefix);
                }
            }
            if (!lowered_post)
                lowered_post = lowerCUDARetainedPrefillHCFFN(graph, composition.attention_terminal);
            if (const auto *ord_node = graph.getNode(layer_prefix + "moe_overlay_continuation_routes_ordered_reduce"))
            {
                if (const auto *ord_stage = dynamic_cast<const MoECanonicalRouteReduceStage *>(ord_node->stage.get());
                    ord_stage && ord_stage->params().node_local_shared_expert_output != nullptr)
                {
                    throw std::logic_error(
                        "Qwen4ExpGraph fused node-local shared-expert reduction was not lowered for " +
                        layer_prefix + " on " + composition.device.toString());
                }
            }
            if (const auto *bcast_node = graph.getNode(layer_prefix + "moe_overlay_combined_broadcast"))
            {
                if (const auto *bcast_stage = dynamic_cast<const TPLocalRootedCollectiveStage *>(bcast_node->stage.get());
                    bcast_stage && bcast_stage->params().direct_p2p_overlapped_exchange != nullptr)
                {
                    throw std::logic_error(
                        "Qwen4ExpGraph direct-P2P overlapped combined broadcast was not lowered for " +
                        layer_prefix + " on " + composition.device.toString());
                }
            }
            if (!lowered_pre)
                (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.input_boundary);
            if (!lowered_post)
                (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.attention_terminal);
            if (lowered_pre && lowered_post &&
                ((!config_.tp_ctx || config_.tp_ctx->degree() == 1) ||
                 (config_.moe.routed_expert_plan &&
                  (hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan) ||
                   hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan) ||
                   (!requiresHeterogeneousTicketSegmentation(graph.nativeCaptureEnvelope()) &&
                    hasCUDAMappedRetainedM1OverlayTopology(*config_.moe.routed_expert_plan))))))
                graph.setExecutableMemoryClass(GPUGraphExecutableClass::BoundedMegakernel);
            return;
        }
#endif
        (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.input_boundary);
        (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.attention_terminal);
        return;
    }
    if (composition.device.is_cpu() &&
        input.execution_phase == ForwardExecutionPhase::Decode &&
        input.execution_role == ForwardExecutionRole::GroupedMTPVerifier &&
        input.seq_len >= 2 && input.seq_len <= 16 && input.batch_size == 1 &&
        qfnRetainedCPUMegakernelsEnabled(kGroupedCPUVerifierEqualsSerialRows))
    {
        const std::string layer_prefix = "layer" + std::to_string(composition.layer) + "_";
        const bool lowered_pre = isGDNLayer(composition.layer)
            ? lowerRetainedCPUGroupedVerifierGDN(graph, layer_prefix + "gdn_proj",
                                                 composition.input_boundary, config_.tp_ctx)
            : lowerRetainedCPUGroupedVerifierQSA(graph, layer_prefix,
                                                 composition.input_boundary, config_.tp_ctx);
        const bool lowered_post =
            lowerRetainedCPUGroupedVerifierFFN(graph, layer_prefix,
                                               composition.attention_terminal, config_.tp_ctx);
        if (!lowered_pre)
            (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.input_boundary);
        if (!lowered_post)
            (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.attention_terminal);
        return;
    }
    if (composition.device.is_cpu() &&
        ((input.execution_phase == ForwardExecutionPhase::Prefill &&
          (input.execution_role == ForwardExecutionRole::MainInference ||
           input.execution_role == ForwardExecutionRole::MTPCondition)) ||
         (input.execution_phase == ForwardExecutionPhase::Decode &&
          input.execution_role == ForwardExecutionRole::GroupedMTPVerifier)) &&
        input.seq_len > 1 && input.batch_size == 1)
    {
        (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.input_boundary);
        (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.attention_terminal);
        return;
    }
#ifdef HAVE_ROCM
    if (composition.device.is_rocm() &&
        input.execution_phase == ForwardExecutionPhase::Decode &&
        input.execution_role == ForwardExecutionRole::GroupedMTPVerifier &&
        input.seq_len >= 1 && input.seq_len <= 16 && input.batch_size == 1)
    {
        bool lowered_pre = false;
        if (isGDNLayer(composition.layer))
        {
            lowered_pre = lowerRetainedROCmGroupedVerifierGDN(
                graph,
                "layer" + std::to_string(composition.layer) + "_gdn_proj",
                composition.input_boundary);
        }
        else
        {
            lowered_pre = lowerRetainedROCmGroupedVerifierQSA(
                graph,
                "layer" + std::to_string(composition.layer) + "_",
                composition.input_boundary);
        }
        bool lowered_post = lowerROCmGroupedVerifierHCFFN(graph, composition.attention_terminal);
        bool lowered_mapped_post = false;
        if (!lowered_post)
        {
            lowered_post = lowerROCmMappedRetainedGroupedVerifierHCFFN(graph, composition.attention_terminal);
            if (lowered_post)
            {
                lowered_mapped_post = true;
                (void)lowerROCmMappedOverlayReturnFoldGate(graph, "layer" + std::to_string(composition.layer) + "_");
            }
        }
        if (!lowered_pre)
            (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.input_boundary);
        if (!lowered_post)
            (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.attention_terminal);
        const std::string gv_layer_prefix = "layer" + std::to_string(composition.layer) + "_";
        if (const auto *ord_node = graph.getNode(gv_layer_prefix + "moe_overlay_continuation_routes_ordered_reduce"))
        {
            if (const auto *ord_stage = dynamic_cast<const MoECanonicalRouteReduceStage *>(ord_node->stage.get());
                ord_stage && ord_stage->params().node_local_shared_expert_output != nullptr)
            {
                throw std::logic_error(
                    "Qwen4ExpGraph ROCm fused node-local shared-expert reduction was not lowered for " +
                    gv_layer_prefix + " on " + composition.device.toString());
            }
        }
        if (lowered_pre && (lowered_mapped_post || (lowered_post && (!config_.tp_ctx || config_.tp_ctx->degree() == 1))) &&
            !requiresHeterogeneousTicketSegmentation(graph.nativeCaptureEnvelope()))
            graph.setExecutableMemoryClass(GPUGraphExecutableClass::BoundedMegakernel);
        return;
    }
#endif
#ifdef HAVE_CUDA
    if (composition.device.is_cuda() &&
        input.execution_phase == ForwardExecutionPhase::Decode &&
        input.execution_role == ForwardExecutionRole::GroupedMTPVerifier &&
        input.seq_len >= 1 && input.seq_len <= 16 && input.batch_size == 1)
    {
        const std::string layer_prefix = "layer" + std::to_string(composition.layer) + "_";
        const bool lowered_pre = isGDNLayer(composition.layer)
            ? lowerRetainedCUDAGroupedVerifierGDN(graph, layer_prefix + "gdn_proj",
                                                  composition.input_boundary)
            : lowerRetainedCUDAGroupedVerifierQSA(graph, layer_prefix,
                                                  composition.input_boundary);
        const bool mapped_cuda_overlay = config_.moe.routed_expert_plan &&
            hasCUDAMappedRetainedM1OverlayTopology(*config_.moe.routed_expert_plan);
        bool lowered_post = lowerCUDARetainedGroupedVerifierHCFFN(graph, composition.attention_terminal);
        bool lowered_mapped_post = false;
        if (!lowered_post && mapped_cuda_overlay)
        {
            lowered_post = lowerCUDAMappedGroupedVerifierHCFFN(graph, composition.attention_terminal);
            if (lowered_post)
            {
                lowered_mapped_post = true;
                (void)lowerCUDAMappedOverlayReturnFoldGate(graph, layer_prefix);
            }
        }
        if (const auto *ord_node = graph.getNode(layer_prefix + "moe_overlay_continuation_routes_ordered_reduce"))
        {
            if (const auto *ord_stage = dynamic_cast<const MoECanonicalRouteReduceStage *>(ord_node->stage.get());
                ord_stage && ord_stage->params().node_local_shared_expert_output != nullptr)
            {
                throw std::logic_error(
                    "Qwen4ExpGraph fused node-local shared-expert reduction was not lowered for " +
                    layer_prefix + " on " + composition.device.toString());
            }
        }
        if (const auto *bcast_node = graph.getNode(layer_prefix + "moe_overlay_combined_broadcast"))
        {
            if (const auto *bcast_stage = dynamic_cast<const TPLocalRootedCollectiveStage *>(bcast_node->stage.get());
                bcast_stage && bcast_stage->params().direct_p2p_overlapped_exchange != nullptr)
            {
                throw std::logic_error(
                    "Qwen4ExpGraph direct-P2P overlapped combined broadcast was not lowered for " +
                    layer_prefix + " on " + composition.device.toString());
            }
        }
        if (!lowered_pre)
            (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.input_boundary);
        if (!lowered_post)
            (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, composition.attention_terminal);
        if (lowered_pre && lowered_post &&
            ((!config_.tp_ctx || config_.tp_ctx->degree() == 1) ||
             (config_.moe.routed_expert_plan &&
              (hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan) || lowered_mapped_post))))
            graph.setExecutableMemoryClass(GPUGraphExecutableClass::BoundedMegakernel);
        return;
    }
#endif
    if(input.execution_phase!=ForwardExecutionPhase::Decode ||
       (input.execution_role!=ForwardExecutionRole::MainInference &&
        input.execution_role!=ForwardExecutionRole::MTPCondition) ||
       input.seq_len!=1 || input.batch_size!=1)return;
    const bool qualified_mi50_gdn = config_.moe.routed_expert_plan &&
        config_.moe.routed_expert_plan->usesGFX906MI50Kernels();
    const bool qualified_mi50 = qualified_mi50_gdn &&
        !hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan);
    const bool qualified_domain = qualified_mi50;
    if (composition.device.is_cpu() &&
        usesRetainedCPUMegakernels(
            qfnRetainedCPUMegakernelsEnabled(true),
            composition.device, input.execution_phase, input.execution_role,
            input.seq_len, input.batch_size))
    {
        const std::string layer_prefix = "layer" + std::to_string(composition.layer) + "_";
        if (isGDNLayer(composition.layer))
        {
            lowerRetainedCPUGDN(graph, layer_prefix + "gdn_proj", composition.input_boundary, config_.tp_ctx);
        }
        else
        {
            lowerRetainedCPUQSAAttention(graph, layer_prefix, composition.input_boundary, config_.tp_ctx);
        }
        lowerRetainedCPUFFN(graph, layer_prefix, composition.attention_terminal, config_.tp_ctx);
        return;
    }
#ifdef HAVE_ROCM
    const bool reserve_rocm_coresidency = config_.moe.routed_expert_plan &&
        ((config_.moe.routed_expert_plan->usesExpertOverlayAuthority() &&
          !MoEOverlayNoPeerResidency::hasNoPeerTopology(*config_.moe.routed_expert_plan) &&
          !hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan)) ||
         hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan));
    if (composition.device.is_rocm() && config_.d_model != 2560)
    {
        const std::string layer_prefix = "layer" + std::to_string(composition.layer) + "_";
        if (isGDNLayer(composition.layer))
            (void)lowerRetainedROCmGroupedVerifierGDN(graph, layer_prefix + "gdn_proj", composition.input_boundary);
        else
            (void)lowerRetainedROCmGroupedVerifierQSA(graph, layer_prefix, composition.input_boundary);
    }
    else
    {
        if (isGDNLayer(composition.layer) && usesRetainedGDNPreAttention(
                qfnRetainedGDNPreAttentionEnabled(qualified_mi50_gdn &&
                    qwen4exp::config(config_)->supportsRetainedGDN(composition.layer, debugEnv().gemm.gdn_projection_arithmetic)),
                composition.device, config_.moe.routed_compute_policy, input.execution_phase,
                input.execution_role, input.seq_len, input.batch_size))
        {
            lowerRetainedQwenGDNPreAttention(graph, "layer" + std::to_string(composition.layer) + "_gdn_proj",
                                             composition.input_boundary, reserve_rocm_coresidency);
        }
        if (!isGDNLayer(composition.layer) && usesRetainedROCmQSAAttention(
                qfnRetainedROCmQSAAttentionEnabled(qualified_mi50_gdn),
                composition.device, input.execution_phase, input.execution_role,
                input.seq_len, input.batch_size))
        {
            lowerRetainedROCmQSAAttention(graph, "layer" + std::to_string(composition.layer) + "_",
                                          composition.input_boundary, reserve_rocm_coresidency);
        }
    }
#endif
#ifdef HAVE_CUDA
    if (composition.device.is_cuda() && config_.d_model != 2560)
    {
        const std::string layer_prefix = "layer" + std::to_string(composition.layer) + "_";
        if (isGDNLayer(composition.layer))
            (void)lowerRetainedCUDAGroupedVerifierGDN(graph, layer_prefix + "gdn_proj", composition.input_boundary);
        else
            (void)lowerRetainedCUDAGroupedVerifierQSA(graph, layer_prefix, composition.input_boundary);
    }
    else
    {
        if (composition.device.is_cuda() && isGDNLayer(composition.layer) &&
            usesRetainedCUDAGDN(
                qfnRetainedCUDAGDNEnabled(
                    qwen4exp::config(config_)->supportsRetainedGDN(composition.layer, debugEnv().gemm.gdn_projection_arithmetic)),
                composition.device, input.execution_phase, input.execution_role,
                input.seq_len, input.batch_size))
        {
            lowerRetainedCUDAGDN(graph, "layer" + std::to_string(composition.layer) + "_gdn_proj",
                                 composition.input_boundary);
        }
        if (composition.device.is_cuda() && !isGDNLayer(composition.layer) &&
            usesRetainedCUDAQSAAttention(
                qfnRetainedCUDAQSAAttentionEnabled(true),
                composition.device, input.execution_phase, input.execution_role,
                input.seq_len, input.batch_size))
        {
            lowerRetainedCUDAQSAAttention(graph, "layer" + std::to_string(composition.layer) + "_",
                                          composition.input_boundary);
        }
    }
#endif
    const auto &internalBoundary = composition.attention_terminal;
    const auto *boundary=graph.getNode(internalBoundary);
#ifdef HAVE_CUDA
    if (composition.device.is_cuda())
    {
        const std::string layer_prefix = "layer" + std::to_string(composition.layer) + "_";
        const bool mapped_cuda_overlay = config_.moe.routed_expert_plan &&
            hasCUDAMappedRetainedM1OverlayTopology(*config_.moe.routed_expert_plan);
        const bool full_graph_mapped_overlay = mapped_cuda_overlay;
        bool lowered_post = false;
        bool lowered_mapped_post = false;
        if (full_graph_mapped_overlay)
        {
            lowered_post = lowerCUDAMappedGroupedVerifierHCFFN(graph, internalBoundary);
            if (lowered_post)
            {
                lowered_mapped_post = true;
                (void)lowerCUDAMappedOverlayReturnFoldGate(graph, layer_prefix);
            }
        }
        if (!lowered_post && mapped_cuda_overlay &&
            !config_.live_mtp_request_batch_condition &&
            qfnCUDAMappedRetainedM1HCFFNCandidate())
        {
            lowerCUDAMappedRetainedM1HCFFN(graph, internalBoundary);
            (void)lowerCUDAMappedOverlayReturnFoldGate(graph, layer_prefix);
            return;
        }
        if (!lowered_post)
        {
            lowered_post = lowerCUDARetainedGroupedVerifierHCFFN(graph, internalBoundary);
        }
        if (const auto *ord_node = graph.getNode(layer_prefix + "moe_overlay_continuation_routes_ordered_reduce"))
        {
            if (const auto *ord_stage = dynamic_cast<const MoECanonicalRouteReduceStage *>(ord_node->stage.get());
                ord_stage && ord_stage->params().node_local_shared_expert_output != nullptr)
            {
                throw std::logic_error(
                    "Qwen4ExpGraph fused node-local shared-expert reduction was not lowered for " +
                    layer_prefix + " on " + composition.device.toString());
            }
        }
        if (const auto *bcast_node = graph.getNode(layer_prefix + "moe_overlay_combined_broadcast"))
        {
            if (const auto *bcast_stage = dynamic_cast<const TPLocalRootedCollectiveStage *>(bcast_node->stage.get());
                bcast_stage && bcast_stage->params().direct_p2p_overlapped_exchange != nullptr)
            {
                throw std::logic_error(
                    "Qwen4ExpGraph direct-P2P overlapped combined broadcast was not lowered for " +
                    layer_prefix + " on " + composition.device.toString());
            }
        }
        if (lowered_post &&
            ((!config_.tp_ctx || config_.tp_ctx->degree() == 1) ||
             (config_.moe.routed_expert_plan &&
              (hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan) || lowered_mapped_post))))
            graph.setExecutableMemoryClass(GPUGraphExecutableClass::BoundedMegakernel);
        return;
    }
#endif
#ifdef HAVE_ROCM
    if (composition.device.is_rocm() && config_.moe.routed_expert_plan &&
        hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan))
    {
        const std::string layer_prefix = "layer" + std::to_string(composition.layer) + "_";
        if (lowerROCmMappedRetainedGroupedVerifierHCFFN(graph, internalBoundary))
        {
            (void)lowerROCmMappedOverlayReturnFoldGate(graph, layer_prefix);
            if (const auto *ord_node = graph.getNode(layer_prefix + "moe_overlay_continuation_routes_ordered_reduce"))
            {
                if (const auto *ord_stage = dynamic_cast<const MoECanonicalRouteReduceStage *>(ord_node->stage.get());
                    ord_stage && ord_stage->params().node_local_shared_expert_output != nullptr)
                {
                    throw std::logic_error(
                        "Qwen4ExpGraph ROCm fused node-local shared-expert reduction was not lowered for " +
                        layer_prefix + " on " + composition.device.toString());
                }
            }
            return;
        }
    }
    if (composition.device.is_rocm() && config_.moe.routed_expert_plan &&
        config_.moe.routed_expert_plan->usesExpertOverlayAuthority() &&
        !hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan) &&
        !hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan))
    {
        const std::string layer_prefix = "layer" + std::to_string(composition.layer) + "_";
        if (lowerROCmMappedRetainedGroupedVerifierHCFFN(graph, internalBoundary))
        {
            (void)lowerROCmMappedOverlayReturnFoldGate(graph, layer_prefix);
            return;
        }
    }
#endif
    const auto &qfn_ext = qwen4exp::graphExtensionOrDefault(config_);
    if(config_.d_model == 2560 &&
       useQwen4ExpRetainedM1HCFFN(qfnRetainedM1HCFFNEnabled(qualified_domain &&
        config_.moe.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
        qfn_ext.config->hasRetainedM1HCFFNSources(composition.layer)),
        input.execution_phase,input.execution_role,input.seq_len,input.batch_size)) {
        if(!boundary || !boundary->device.is_rocm())
            throw std::invalid_argument("QFN retained full HC/FFN requires original ROCm layer composition");
        if(qfn_ext.hc_norm_q8_candidate||
           qfn_ext.hc_short_k_read_candidate||qfn_ext.hc_down_publish_candidate||
           qfn_ext.hidden_q8_reuse_candidate)
            throw std::invalid_argument("QFN retained full HC/FFN requires the original staged HC and router declarations");
        lowerRetainedM1HCFFNMainInference(graph,internalBoundary);
        return;
    }
#ifdef HAVE_ROCM
    if (composition.device.is_rocm())
    {
        if (useQwen4ExpRetainedM1HCFFN(
                true, input.execution_phase, input.execution_role, input.seq_len, input.batch_size) &&
            lowerROCmGroupedVerifierHCFFN(graph, internalBoundary))
        {
            (void)Qwen4ExpHyperconnectionBuilder::tryFusePreviousWriteIntoPersistentRead(
                graph, composition.input_boundary);
            if (!config_.tp_ctx || config_.tp_ctx->degree() == 1)
                graph.setExecutableMemoryClass(GPUGraphExecutableClass::BoundedMegakernel);
            return;
        }
        (void)Qwen4ExpHyperconnectionBuilder::tryFusePreviousWriteIntoPersistentRead(
            graph, composition.input_boundary);
        (void)Qwen4ExpHyperconnectionBuilder::tryFusePreviousWriteIntoPersistentRead(
            graph, internalBoundary);
    }
#endif
}
void Qwen4ExpGraph::appendPrefixCacheFingerprintMaterial(PrefixFingerprintMaterial &material) const
{
    Qwen35MoEGraph::appendPrefixCacheFingerprintMaterial(material);
    appendQwen4ExpAttentionBaseFingerprintFields(material.runtime, sparse_attention_arithmetic_);
}
GraphSchema Qwen4ExpGraph::getSchema() const
{
    auto schema=Qwen35MoEGraph::getSchema();schema.name=architectureName();
    applyQwen4ExpBufferLayout(schema,config_);return schema;
}
GraphResolverConfig Qwen4ExpGraph::getResolverConfig(int seq_len) const
{
    auto resolver=Qwen35MoEGraph::getResolverConfig(seq_len);
    applyQwen4ExpBufferGeometry(resolver,config_);return resolver;
}
void Qwen4ExpGraph::setArena(BufferArena *arena)
{
    Qwen35MoEGraph::setArena(arena);
    // Arena declaration precedes ordinary weights and lowest-priority table
    // materialization in both runner factories. It must not acquire a runtime
    // source boundary. addModelLayerInput/retainedStorageBoundary authenticate
    // the exact prepared placement and register its original external roots
    // before actual PLE stages are constructed or captured.
    // Setup queries cache state before the first forward invocation publishes
    // ModelBuffers. Bind from the same declaration inventory used by planning
    // and allocation, including exact PP placement omissions.
    for(const auto &entry:qwen4ExpBufferDeclarations())
    {
        buffers_.layer_buffers.extensions.erase(entry.id);
        if(arena)
            if(auto *view=dynamic_cast<TensorBase *>(arena->getTensor(entry.id)))
                buffers_.layer_buffers.extensions.emplace(entry.id,view);
    }
}
void Qwen4ExpGraph::bindStorageMemoryAuthority(std::shared_ptr<PhysicalMemoryAuthority> authority)
{
    if(!authority) throw std::invalid_argument("Flash Next storage requires the participant's admitted physical-memory authority");
    if(memory_ && memory_!=authority)
        throw std::logic_error("Flash Next cannot replace a bound physical-memory authority");
    memory_=std::move(authority);
}
void Qwen4ExpGraph::bindReadAheadNativeResources(std::shared_ptr<ReadAheadNativeResourceFamily> resources)
{
    if(config_.ngram_lookup_schedule!=GraphConfig::NgramLookupSchedule::EarlyCurrentResidentDecodeGPUCandidate || !resources)
        throw std::invalid_argument("Read-ahead resources require the explicit resident candidate policy");
    if(config_.ngram_read_ahead_resources && config_.ngram_read_ahead_resources!=resources)
        throw std::logic_error("Flash Next cannot replace a bound read-ahead native family");
    config_.ngram_read_ahead_resources=std::move(resources);
}
Qwen4ExpGraph::AuxiliaryContent Qwen4ExpGraph::auxiliaryContent() const
{
    const auto &mixers=qwen4exp::config(config_)->mixers();
    const auto first=config_.pp_layer_offset;
    if(first<0 || config_.n_layers<=0 || std::int64_t(first)+config_.n_layers>std::int64_t(mixers.size()))
        throw std::invalid_argument("Flash Next auxiliary ownership requires an exact admitted model-layer interval");
    const bool sparse=std::any_of(mixers.begin()+first,mixers.begin()+first+config_.n_layers,
        [](auto mixer){return mixer==Qwen4ExpMixer::SparseAttention;});
    const bool ple=ownsPLE();
    return sparse ? (ple?AuxiliaryContent::PLEAndSparse:AuxiliaryContent::SparseOnly) :
        (ple?AuxiliaryContent::PLEOnly:AuxiliaryContent::Absent);
}
void Qwen4ExpGraph::initializeCacheAuxiliaryState(IKVCache &cache,void *publicationStream)
{
    if(auxiliaryContent()!=AuxiliaryContent::Absent) {(void)state(cache,publicationStream);return;}
    // A GDN-only PP participant has no QSA/PLE banks. Its recurrence remains
    // owned by the actual hybrid cache; no dummy extension/checkpoint/event or
    // hidden arena allocation may stand in for the absent model state.
    const auto *hybrid=dynamic_cast<const IHybridKVCache *>(&cache);
    if(!config_.default_device.is_valid() || config_.max_request_count<=0 ||
        config_.max_request_count>cache.request_capacity() || cache.first_layer_index()!=config_.pp_layer_offset ||
        cache.n_layers()!=config_.n_layers || cache.max_seq_len()!=config_.max_seq_len || !hybrid ||
        hybrid->kvLayerCount()!=0 || hybrid->gdnLayerCount()!=config_.n_layers || cache.auxiliaryState())
        throw std::invalid_argument("Flash Next absent auxiliary state requires its exact GDN-only cache interval/request/context owner");
    for(int layer=config_.pp_layer_offset;layer<config_.pp_layer_offset+config_.n_layers;++layer)
        if(!hybrid->isGDNLayer(layer))
            throw std::invalid_argument("Flash Next absent auxiliary scope contains a non-GDN cache layer");
    if(config_.default_device.is_gpu())
    {
        (void)ExplicitGPUStream(publicationStream);
        if(!cache.supportsDeviceResidentSequenceStatePublication())
            throw std::invalid_argument("Flash Next GPU auxiliary absence requires a native device-owned cache frontier");
    }
    else if(publicationStream || cache.supportsDeviceResidentSequenceStatePublication())
        throw std::invalid_argument("Flash Next CPU auxiliary absence requires its host-owned cache and no GPU stream");
}
bool Qwen4ExpGraph::ownsPLE() const
{
    const auto layer=static_cast<int>(qwen4exp::config(config_)->ngrams().decoder_layer);
    return layer>=config_.pp_layer_offset && layer<config_.pp_layer_offset+config_.n_layers;
}
TensorBase &Qwen4ExpGraph::tensor(BufferId role) const
{
    auto *value=buffers_.layer_buffers.get(buffers_.layer_buffers.idFor(role));
    if(!value)throw std::invalid_argument("Flash Next missing admitted role "+std::string(qwen4exp::bufferIdName(role)));
    return *value;
}
Qwen4ExpFloatBinding Qwen4ExpGraph::fp32(BufferId role,std::size_t offset) const
{return {tensor(role),buffers_.layer_buffers.idFor(role),offset};}
Qwen4ExpIntBinding Qwen4ExpGraph::integer(BufferId role,std::size_t offset) const
{return {tensor(role),buffers_.layer_buffers.idFor(role),offset};}
Qwen4ExpPreparedProjection Qwen4ExpGraph::projection(const WeightBinding *weight,DeviceId device) const
{
    if(!weight || !prepared_weight_store_)throw std::invalid_argument("Flash Next projection lacks its frozen prepared source");
    return {*weight,*prepared_weight_store_,device};
}
Qwen4ExpImmutableWeightBinding Qwen4ExpGraph::gain(const WeightBinding *weight) const
{
    if(!weight || !weight->immutable || !weight->tensor)
        throw std::invalid_argument("Flash Next norm/convolution requires its immutable native source");
    return Qwen4ExpImmutableWeightBinding(*weight->tensor);
}
sampling_math::DeviceGenerationForwardFailurePolicy Qwen4ExpGraph::deviceGenerationForwardFailurePolicy() const
{
    using Policy=sampling_math::DeviceGenerationForwardFailurePolicy;
    if (!config_.default_device.is_gpu()) return Policy::ResetAtResponseAdmission;
    if (config_.ngram_table_placement && config_.ngram_table_placement->fixedHeadPipeline())
        return Policy::PreserveUntilRequestReset;
    if (!ownsPLE()) return Policy::ResetAtResponseAdmission;
    if (!config_.ngram_table_placement)
        throw std::logic_error("Native request failure lifetime requires admitted immutable-table placement");
    if (config_.ngram_table_placement->isGPUAdaptive())
        return Policy::PreserveUntilRequestReset;
    return immutableRowLookupUsesNativeDeviceStorage(config_.ngram_table_placement->lookupForConsumer(
        {config_.ngram_table_placement->worldRank(),config_.default_device}))
        ? Policy::PreserveUntilRequestReset : Policy::ResetAtResponseAdmission;
}
std::shared_ptr<IRetainedGraphStorageBoundary> Qwen4ExpGraph::retainedStorageBoundary(DeviceId device)
{
    if(device!=config_.default_device)
        throw std::invalid_argument("Flash Next storage boundary requested for a different participant");
    if(!device.is_gpu() || !ownsPLE()) return {};
    if (!config_.ngram_table_placement)
        throw std::logic_error("Flash Next GPU storage requires its resolved admission placement");
    const auto storage = config_.ngram_table_placement->lookupForConsumer(
        {config_.ngram_table_placement->worldRank(),device});
    if (storage == ImmutableRowLookupExecution::AdaptiveGPUCache)
    {
        if (!model_ctx_ || !config_.ngram_table_placement->isGPUAdaptive())
            throw std::logic_error(
                "Flash Next adaptive lookup requires its exact model-owned mixed placement");
        const auto sourcePlacement = model_ctx_->resolvedImmutableRowTablePlacement();
        if (!sourcePlacement || *sourcePlacement != *config_.ngram_table_placement)
            throw std::logic_error("Adaptive graph and original source have different admitted placements");
        auto boundary = model_ctx_->adaptiveImmutableLookupBoundary(device);
        if (!boundary)
        {
            // Query-only readers retain the same source authority, but never
            // acquire a fake local CPU channel or register foreign source roots.
            const auto participants=model_ctx_->adaptiveImmutableLookupParticipants(device);
            if(!participants || !participants->transport() || !participants->transport()->readerGeometry() || lookup_)
                throw std::logic_error("Flash Next query-only reader lost its original source cohort");
            participants->requireForPolicy(config_);
            const auto& readers=participants->transport()->readers();
            if(std::none_of(readers.begin(),readers.end(),[&](const auto& reader){
                return reader->originalReader().device()==device;
            }))
                throw std::logic_error("Flash Next query-only reader is absent from its original transport");
            return {};
        }
        if (!boundary->isPooled() || boundary->device() != device ||
            (lookup_ && lookup_ != boundary))
            throw std::logic_error(
                "Flash Next adaptive lookup replaced or lost its model-owned source boundary");
        // Register original model-owned external roots only. The shared arena
        // inventory never allocates a second cache, frame or protocol tensor.
        if(arena_){
            const auto original=boundary->pooledStorage();
            qwen4exp::detail::bindOriginalPooledSourceGraphRoots(original->geometry(),
                [&](std::uint32_t){bindPooledNativeRoots(*arena_,*original->owner());},
                [&]{bindPooledNativeRoots(*arena_,*original->coordinator());},
                [&]{bindPooledSourceRoots(*arena_,*boundary);});
        }
        lookup_ = std::move(boundary);
        return lookup_;
    }
    if (immutableRowLookupUsesNativeDeviceStorage(storage))
    {
        if (!model_ctx_ || !model_ctx_->residentImmutableRowTable(device) || lookup_)
            throw std::logic_error("Flash Next resident lookup lost its exact GPU owner or retained a host lane");
        return {};
    }
    if(lookup_) return lookup_;
    if(isGraphCaptureActive())
        throw std::logic_error("Flash Next immutable storage must bind before graph capture");
    if(!model_ctx_ || !memory_ || !model_ctx_->hostImmutableRowProvider())
        throw std::logic_error("Flash Next GPU lookup requires admitted model table and physical-memory authority");
    auto &protocol=tensor(qwen4exp::QFN_NGRAM_LOOKUP_STATE);
    // The storage lane retains its original protocol tensor before ordinary graph
    // scratch materialization. Its declared arena tensor remains the sole
    // physical owner; request admission publishes the actual initial bytes.
    TransferEngine::allocateDeviceStorage(&protocol,device);
    auto protocol_owner=arena_->getSharedTensor(qwen4exp::QFN_NGRAM_LOOKUP_STATE);
    if(!protocol_owner || protocol_owner.get()!=&protocol)
        throw std::logic_error("Flash Next immutable lookup protocol lost its original arena owner");
    const auto rows=tensor(qwen4exp::QFN_PLE_EMBEDDING).rows();
    lookup_=qwen4exp::ImmutableLookupExecutionBoundary::create(
        model_ctx_->hostImmutableRowProvider(),device,std::move(protocol_owner),rows,memory_,
        model_ctx_->borrowRetainedHostService({memory_->worldRank(),device},RetainedHostServiceRole::ImmutableLookupIO,memory_));
    return lookup_;
}
std::optional<Qwen4ExpIntBinding> Qwen4ExpGraph::rowParameters(DeviceId device) const
{
    if(!device.is_gpu()) return {};
    return integer(qwen4exp::QFN_QSA_REPLAY,
        static_cast<std::size_t>(config_.max_request_count)*sizeof(qwen4exp::QwenSparseReplay));
}
int Qwen4ExpGraph::poolCapacity() const
{
    // BufferArena preserves axis zero and flattens trailing axes. A declared
    // [sparse_layers * requests, blocks, 128] bank is therefore [banks, blocks*128].
    const auto &pool=tensor(qwen4exp::QFN_QSA_POOLED_KEYS);
    if(pool.shape().size()!=2 || pool.cols()%qwen4exp::QwenSparseIndexDim!=0 ||
        pool.cols()/qwen4exp::QwenSparseIndexDim>static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::logic_error("Flash Next pooled-key matrix does not preserve its declared block geometry");
    return static_cast<int>(pool.cols()/qwen4exp::QwenSparseIndexDim);
}
Qwen4ExpAuxiliaryState::PLEHistory Qwen4ExpGraph::pleHistory(int sequence) const
{
    const auto layer=static_cast<int>(qwen4exp::config(config_)->ngrams().decoder_layer);
    const std::size_t tokens=static_cast<std::size_t>(sequence)*4*sizeof(std::int32_t);
    const std::size_t tail=9*config_.residualWidth()*sizeof(float),conv=static_cast<std::size_t>(sequence)*2*tail;
    return {layer,layer,sequence,config_.residualWidth(),
        integer(qwen4exp::QFN_PLE_TOKEN_HISTORY,tokens),
        integer(qwen4exp::QFN_PLE_TOKEN_HISTORY,tokens+2*sizeof(std::int32_t)),
        fp32(qwen4exp::QFN_PLE_CONV_HISTORY,conv),fp32(qwen4exp::QFN_PLE_CONV_HISTORY,conv+tail)};
}
std::size_t Qwen4ExpGraph::partialKeysOffset(int sparseIndex,int sequence) const
{
    return (static_cast<std::size_t>(sparseIndex)*config_.max_request_count+static_cast<std::size_t>(sequence))*
        qwen4exp::QwenSparsePool*qwen4exp::QwenSparseIndexDim;
}
std::vector<ServingSeatPiece> Qwen4ExpGraph::servingSeatPieces() const
{
    constexpr std::size_t kPartial=qwen4exp::QwenSparsePool*qwen4exp::QwenSparseIndexDim;
    const auto trunk=static_cast<std::size_t>(config_.residualWidth());
    std::vector<ServingSeatPiece> pieces;
    int sparse=0;
    const auto &qfn_cfg = qwen4exp::config(config_);
    for(int layer=0;layer<config_.n_layers;++layer)
        if(qfn_cfg->mixers().at(layer)==Qwen4ExpMixer::SparseAttention)
            pieces.push_back({tensor(qwen4exp::QFN_QSA_PARTIAL_KEYS).mutable_data()+partialKeysOffset(sparse++,0),kPartial,kPartial});
    pieces.push_back({static_cast<float *>(tensor(qwen4exp::QFN_PLE_TOKEN_HISTORY).raw_mutable_data()),2,4,
        std::bit_cast<float>(static_cast<std::int32_t>(qfn_cfg->ngrams().hash_reset_token))});
    pieces.push_back({tensor(qwen4exp::QFN_PLE_CONV_HISTORY).mutable_data(),9*trunk,18*trunk});
    return pieces;
}
Qwen4ExpAuxiliaryState &Qwen4ExpGraph::state(IKVCache &cache,void *publicationStream)
{
    if(auxiliaryContent()==AuxiliaryContent::Absent)
        throw std::logic_error("Flash Next GDN-only participant has no QSA/PLE auxiliary owner");
    if(auto *installed=cache.auxiliaryState())
    {
        auto *qfn=dynamic_cast<Qwen4ExpAuxiliaryState *>(installed);
        if(!qfn || qfn->device()!=config_.default_device)
            throw std::logic_error("Flash Next cache already owns an incompatible auxiliary state");
        qfn->requireReady(publicationStream);return *qfn;
    }
    const auto &qfn_cfg = qwen4exp::config(config_);
    Qwen4ExpAuxiliaryState::Params params{.cache=cache,.device=config_.default_device,
        .requestCapacity=config_.max_request_count,.eosToken=static_cast<int>(qfn_cfg->ngrams().hash_reset_token)};
    std::size_t sparseIndex=0;
    for(int layer=config_.pp_layer_offset;layer<config_.pp_layer_offset+config_.n_layers;++layer)
    {
        // The hybrid cache public API names global model layers, including PP
        // participants whose interval does not begin at zero. Local/compressed
        // indices are an implementation detail owned by the cache itself.
        const int cacheLayer=layer;
        if(qfn_cfg->mixers().at(layer)==Qwen4ExpMixer::SparseAttention)
        {
            const auto poolBytes=static_cast<std::size_t>(poolCapacity())*qwen4exp::QwenSparseIndexDim*sizeof(float);
            const bool useQ8Screening=qwen4exp::usesQwenSparseQ8Screening(
                config_.default_device.type,static_cast<std::size_t>(poolCapacity()));
            const auto poolQ8Bytes=static_cast<std::size_t>(poolCapacity())*sizeof(qwen4exp::QwenSparsePoolQ8Record);
            for(int sequence=0;sequence<config_.max_request_count;++sequence)
            {
                const auto bank=sparseIndex*config_.max_request_count+sequence;
                std::optional<Qwen4ExpAuxiliaryState::SparseVerifierStorage> verifier;
                const int retainedRows=resolveMTPRetainedTargetQueryRows(config_.mtp);
                // This lane binds the canonical R1 slot. Other request slots
                // remain guarded until request-major model composition is installed.
                if(retainedRows>0 && sequence==0)
                    verifier=Qwen4ExpAuxiliaryState::SparseVerifierStorage{retainedRows,
                        fp32(qwen4exp::QFN_QSA_CANDIDATE_RAW_KEYS,sparseIndex*retainedRows*128*sizeof(float)),
                        integer(qwen4exp::QFN_QSA_CANDIDATE_COPY_BYTES,bank*sizeof(std::uint64_t)),
                        {integer(qwen4exp::QFN_QSA_TRANSACTION_PRIOR,bank*sizeof(qwen4exp::QwenSparseTransactionPrior))},
                        integer(qwen4exp::QFN_QSA_TRANSACTION_PRIOR_TRAFFIC,bank*sizeof(qwen4exp::QwenSparsePriorTraffic))};
                params.sparseLayers.push_back({layer,cacheLayer,sequence,cache.max_seq_len(),
                    fp32(qwen4exp::QFN_QSA_POOLED_KEYS,bank*poolBytes),
                    fp32(qwen4exp::QFN_QSA_PARTIAL_KEYS,partialKeysOffset(static_cast<int>(sparseIndex),sequence)*sizeof(float)),
                    std::move(verifier),
                    useQ8Screening ? std::optional{integer(qwen4exp::QFN_QSA_POOLED_KEYS_Q8,bank*poolQ8Bytes)} : std::nullopt});
            }
            ++sparseIndex;
        }
        if(layer==static_cast<int>(qfn_cfg->ngrams().decoder_layer))
            for(int sequence=0;sequence<config_.max_request_count;++sequence)
            {
                auto history=pleHistory(sequence);
                history.cacheLayer=cacheLayer;
                // The retained quantized projection path is single-request until its
                // counted request-hole ABI is implemented. Dedicated prior banks cannot
                // alias ordinary accepted/next banks or reset/archive payloads.
                if(sequence==0&&retainsMTPGraphCapacity(config_.mtp)) {
                    const int retained=resolveMTPRetainedTargetQueryRows(config_.mtp);
                    history.verifier=Qwen4ExpAuxiliaryState::PLEVerifierStorage{retained,
                        integer(qwen4exp::QFN_PLE_PRIOR_TOKEN_HISTORY),integer(qwen4exp::QFN_PLE_TRANSACTION_LIVE),
                        integer(qwen4exp::QFN_PLE_RETAINED_TOKENS),integer(qwen4exp::QFN_PLE_TRANSACTION_COPY_BYTES),
                        fp32(qwen4exp::QFN_PLE_PRIOR_CONV_HISTORY),fp32(qwen4exp::QFN_PLE_RETAINED_NORMALIZED)};
                }
                params.pleHistories.push_back(std::move(history));
            }
    }
    auto owner=std::make_unique<Qwen4ExpAuxiliaryState>(std::move(params));
    auto *result=owner.get();cache.attachAuxiliaryState(std::move(owner),publicationStream);return *result;
}
Qwen4ExpPLEContext Qwen4ExpGraph::pleContext(const ForwardInput &input,DeviceId device,const std::string &prefix) const
{
    if(config_.grouped_mtp_verifier && &modelForwardInput()!=&input)
        throw std::invalid_argument("PLE verifier context must retain its exact complete forward invocation");
    // The common projection helper also serves ordinary compact CPU inputs and
    // MTP conditions. PLE's retained verifier policy is narrower on every backend:
    // its accepted-state transaction must be the actual grouped decode invocation.
    if(config_.grouped_mtp_verifier &&
        (input.execution_role!=ForwardExecutionRole::GroupedMTPVerifier || input.execution_phase!=ForwardExecutionPhase::Decode))
        throw std::invalid_argument("PLE grouped projections require GroupedMTPVerifier Decode invocation");
    const auto &ngram=qwen4exp::config(config_)->ngrams();
    qwen4exp::NgramHashPolicy hash;
    std::copy(ngram.multipliers.begin(),ngram.multipliers.end(),hash.multipliers.begin());
    std::copy(ngram.head_vocab_sizes.begin(),ngram.head_vocab_sizes.end(),hash.moduli.begin());
    std::copy(ngram.head_offsets.begin(),ngram.head_offsets.end(),hash.offsets.begin());
    hash.eosToken=ngram.hash_reset_token;
    // This is an explicit arithmetic choice, not a padding workaround. Ordinary
    // projections retain their existing policy; verifier key/value GEMMs borrow
    // the same original count as hash/lookup, even for a physical one-row graph.
    return {.device=device,.mpi=mpi_ctx_.get(),.prefix=prefix,.rows=modelExtensionRows(input.seq_len*input.batch_size,device),
        .hidden=config_.d_model,.epsilon=config_.rms_norm_eps,.hash=hash,
        .nativeFormat=ggufToTensorType(ngram.table.type),.nativeRowElements=static_cast<int>(ngram.row_elements),
        .nativeRowBytes=static_cast<std::size_t>(ngram.row_bytes),
        .arithmetic=config_.grouped_mtp_verifier ? Qwen4ExpProjectionArithmetic::DecodeEquivalentVerifier :
            Qwen4ExpProjectionArithmetic::Ordinary,
        .projectionRows=config_.grouped_mtp_verifier ?
            std::optional{singleRequestProjectionQueryRows(input.seq_len,device)} : std::nullopt};
}
std::optional<Qwen4ExpIntBinding> Qwen4ExpGraph::nativePLECountBinding(const ForwardInput &input,
                                                                      const DeviceRowRange &rows) const
{
    if (!rows.countOwner())
        return {};
    if (!arena_ || input.device != config_.default_device || !input.device.is_gpu())
        throw std::logic_error("Native PLE query requires its actual participant arena");
    BufferId role;
    if (input.device_prefill_chunk)
        role = BufferId::PREFILL_CHUNK_GEOMETRY;
    else if (input.execution_phase == ForwardExecutionPhase::Decode &&
             input.execution_role == ForwardExecutionRole::GroupedMTPVerifier)
        role = BufferId::MTP_VERIFIER_REQUEST_LENGTHS;
    else if (input.device_request_query ||
             (input.graph_submission_intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration &&
              input.execution_phase == ForwardExecutionPhase::Prefill))
        role = BufferId::REQUEST_BATCH_GEOMETRY;
    else
        throw std::invalid_argument(
            "Native PLE query has no original request/chunk/verifier count producer");
    const auto owner = arena_->getSharedTensor(role);
    if (!owner || arena_->getTensor(role) != owner.get() || owner->native_type() != TensorType::INT32 ||
        owner->is_view() || owner->transferStorageOwner() != owner.get() ||
        owner->current_device() != input.device || !owner->gpu_data_ptr())
        throw std::invalid_argument("Native PLE count requires its canonical prepared arena root");
    const auto base = reinterpret_cast<std::uintptr_t>(owner->gpu_data_ptr());
    const auto count = reinterpret_cast<std::uintptr_t>(rows.countOwner());
    if (count < base || count - base > owner->size_bytes() ||
        sizeof(std::int32_t) > owner->size_bytes() - (count - base) || (count - base) % alignof(std::int32_t))
        throw std::invalid_argument("Native PLE count is outside its actual producer arena root");
    return Qwen4ExpIntBinding(*owner, role, static_cast<std::size_t>(count - base));
}

Qwen4ExpPLEBuilder::LookupStorage Qwen4ExpGraph::pleLookupStorage(const ForwardInput& input,
    DeviceId device,Qwen4ExpStageRows rows,const Qwen4ExpAuxiliaryState* cached)
{
    if (!model_ctx_ || !config_.ngram_table_placement)
        throw std::logic_error("Flash Next PLE requires its admitted source and concrete placement");
    const auto sourcePlacement=model_ctx_->resolvedImmutableRowTablePlacement();
    if (!sourcePlacement || *sourcePlacement!=*config_.ngram_table_placement)
        throw std::logic_error("Flash Next graph and model source have different admitted ngram placements");
    const auto tier=config_.ngram_table_placement->lookupForConsumer(
        {config_.ngram_table_placement->worldRank(),device});
    return [&]() -> Qwen4ExpPLEBuilder::LookupStorage {
        if(tier==ImmutableRowLookupExecution::FixedHeadShardGPU)
        {
            if(!input.replicated_ple_query || !arena_ || !cached)
                throw std::invalid_argument("Fixed-head PLE requires its actual DGO query producer and arena");
            const auto &owner=*cached;
            const auto *native=rows.liveRows?std::get_if<Qwen4ExpNativeIntInput>(&rows.liveRows->value):nullptr;
            if(rows.liveRows && (!native || native->owner!=device || native->capacity!=1 || !native->data))
                throw std::invalid_argument("Fixed-head PLE has no original native primitive count");
            const auto original=native?DeviceRowRange::deviceCounted(rows.capacity,native->data):DeviceRowRange::fullyActive(rows.capacity);
            if (config_.ngram_table_placement->fixedHeadPipeline()) {
                if (!input.fixed_head_pipeline_port)
                    throw std::invalid_argument("Fixed PLE pipeline lost its original captured consumer port");
                input.fixed_head_pipeline_port->requireQuery(*input.replicated_ple_query, input, original, owner);
                return Qwen4ExpPLEBuilder::FixedPipelineLookupStorage{input.fixed_head_pipeline_port,
                    *input.replicated_ple_query, nativePLECountBinding(input, original)};
            }
            const auto &ple_cohort = qwen4exp::graphExtensionOrDefault(config_).replicated_ple_cohort;
            if (!ple_cohort || input.fixed_head_pipeline_port)
                throw std::invalid_argument("Standalone fixed-head PLE requires its original Rank cohort");
            ple_cohort->requireQuery(*input.replicated_ple_query,input,original,owner);
            auto table=model_ctx_->residentImmutableRowTable(device);
            if(!table)throw std::invalid_argument("Fixed-head PLE exact range owner is not materialized");
            return Qwen4ExpFixedHeadLookupStorage{ple_cohort,*input.replicated_ple_query,std::move(table),
                DeviceGenerationControlBinding::admit(*arena_,device,0),
                integer(qwen4exp::QFN_NGRAM_SHARD_LOCAL_HEADER),integer(qwen4exp::QFN_NGRAM_SHARD_HEADERS),
                integer(qwen4exp::QFN_NGRAM_SHARD_TRANSPORT_ROWS),integer(qwen4exp::QFN_NGRAM_SHARD_LOCAL_NATIVE),
                integer(qwen4exp::QFN_NGRAM_SHARD_GATHERED_NATIVE)};
        }
        if (tier == ImmutableRowLookupExecution::AdaptiveGPUCache)
        {
            (void)retainedStorageBoundary(device);
            const auto original = singleRequestProjectionQueryRows(input.seq_len, device);
            const auto participants=model_ctx_->adaptiveImmutableLookupParticipants(device);
            if(participants && participants->transport()->readerGeometry())
            {
                const auto &ple_cohort = qwen4exp::graphExtensionOrDefault(config_).replicated_ple_cohort;
                if(!ple_cohort || !input.replicated_ple_query || !arena_ || !cached)
                    throw std::logic_error("Shared PLE requires its actual Rank cohort and original query producer");
                ple_cohort->requireQuery(*input.replicated_ple_query,input,original,*cached);
                if(!lookup_)
                    return Qwen4ExpPooledReaderLookupStorage{arena_,participants,
                        DeviceGenerationControlBinding::admit(*arena_,device,0),original,nativePLECountBinding(input,original),
                        model_ctx_->adaptiveImmutableLookupLocalHot(device)};
            }
            if (!lookup_ || !arena_)
                throw std::logic_error(
                    "Adaptive PLE requires its original source boundary and canonical arena");
            std::shared_ptr<const qwen4exp::IPooledImmutableNativeKernels> code;
#ifdef HAVE_CUDA
            if(device.is_cuda())code=qwen4exp::createCUDAPooledImmutableNativeKernels();
#endif
#ifdef HAVE_ROCM
            if(device.is_rocm())code=qwen4exp::createROCmPooledImmutableNativeKernels();
#endif
            if(!code)throw std::invalid_argument("PLE split lookup requires its compiled original native backend");
            return Qwen4ExpPooledLookupStorage{arena_,lookup_,std::move(code),
                DeviceGenerationControlBinding::admit(*arena_,device,0),original,nativePLECountBinding(input,original),participants,
                model_ctx_->adaptiveImmutableLookupLocalHot(device)};
        }
        if (tier==ImmutableRowLookupExecution::ResidentGPU)
        {
            auto table=model_ctx_->residentImmutableRowTable(device);
            if (!device.is_gpu() || !table || !arena_)
                throw std::logic_error("Flash Next resident PLE requires its exact GPU table and canonical arena");
            return ImmutableLookupStage::Storage{ImmutableLookupStage::ResidentGPUStorage{std::move(table),
                DeviceGenerationControlBinding::admit(*arena_,device,0)}};
        }
        if (tier == ImmutableRowLookupExecution::FixedHeadShardCPU)
        {
            auto table = model_ctx_->hostImmutableRowProvider();
            const auto coords = config_.ngram_table_placement->cpuFixedHeadCoordinates();
            const auto expected_range = config_.ngram_table_placement->cpuFixedHeadSourceRange();
            if (!device.is_cpu() || !table || table->wholeStorage() != ImmutableRowStorage::RAM ||
                table->sourceRange() != expected_range)
                throw std::logic_error("Flash Next CPU fixed-head PLE provider differs from its admitted shard range");
            const auto *global_tp = dynamic_cast<const IGlobalTPContext *>(config_.tp_ctx);
            if (!global_tp || global_tp->degree() != coords.total_shards ||
                global_tp->myIndex() != coords.shard_index)
                throw std::logic_error("Flash Next CPU fixed-head PLE requires its exact GlobalTPContext communicator");
            const auto native = integer(qwen4exp::QFN_NGRAM_NATIVE_ROWS);
            return ImmutableLookupStage::Storage{ImmutableLookupStage::CPUStorage{
                std::move(table), native, global_tp,
                coords.first_head, coords.head_count, coords.shard_index, coords.total_shards}};
        }
        auto table=model_ctx_->hostImmutableRowProvider();
        if (!table || (config_.ngram_table_placement->isHostAdaptive()
            ? table->mode()!=HostImmutableRowMode::AdaptiveRAMSSD
            : table->wholeStorage()!=config_.ngram_table_placement->storage()))
            throw std::logic_error("Flash Next hosted PLE provider differs from its admitted actual mode");
        const auto native=integer(qwen4exp::QFN_NGRAM_NATIVE_ROWS);
        if (device.is_cpu()) return ImmutableLookupStage::Storage{ImmutableLookupStage::CPUStorage{std::move(table),native}};
        (void)retainedStorageBoundary(device);
        return ImmutableLookupStage::Storage{ImmutableLookupStage::GPUStorage{lookup_,integer(qwen4exp::QFN_NGRAM_LOOKUP_STATE),native}};
    }();
}

/** @brief Owned only by one generic builder's lexical stack; no model member retains the frame. */
struct Qwen4ExpGraph::EarlyPrefix final : ModelInvocationPrefix {
    std::unique_ptr<Qwen4ExpEarlyLookupFrame> frame;
    std::optional<Qwen4ExpAuxiliaryState::PLEVerifierPrior> prior;
    explicit EarlyPrefix(std::unique_ptr<Qwen4ExpEarlyLookupFrame> value,
        std::optional<Qwen4ExpAuxiliaryState::PLEVerifierPrior> snapshot={})
        :frame(std::move(value)),prior(std::move(snapshot)){}
    std::string terminal() const override { return frame->producer(); }
    void requireConsumed() const override { frame->requireConsumed(); }
};
/** @brief Exact original pooled source/owner/reader frame owned by this one lexical graph build. */
struct Qwen4ExpGraph::PooledPrefix final : ModelInvocationPrefix {
    std::unique_ptr<Qwen4ExpPooledReadAheadFrame> frame;
    std::optional<Qwen4ExpAuxiliaryState::PLEVerifierPrior> prior;
    /**
     * @brief Keep the existing transaction capability with its original lexical frame until late retention.
     * @param value Genuine source/inline/pure-reader demand frame for this graph only.
     * @param snapshot Same original grouped prior, absent for ordinary execution.
     */
    explicit PooledPrefix(std::unique_ptr<Qwen4ExpPooledReadAheadFrame> value,
        std::optional<Qwen4ExpAuxiliaryState::PLEVerifierPrior> snapshot={})
        :frame(std::move(value)),prior(std::move(snapshot)){}
    std::string terminal()const override{return frame->producer();}
    void requireConsumed()const override{frame->requireConsumed();}
};
/** @brief Lexically scoped current-demand resident prefix, independent of hosted protocol frames. */
struct Qwen4ExpGraph::ResidentPrefix final : ModelInvocationPrefix {
    std::unique_ptr<Qwen4ExpResidentReadAheadFrame> frame;
    explicit ResidentPrefix(std::unique_ptr<Qwen4ExpResidentReadAheadFrame> value):frame(std::move(value)){}
    std::string terminal()const override{return frame->frontier();}
    void requireConsumed()const override{frame->requireConsumed();}
};
Qwen4ExpEarlyCurrentHistory resolveQwen4ExpEarlyCurrentHistory(
    const GraphConfig& config, const ForwardInput& input)
{
    if (config.grouped_mtp_verifier &&
        input.execution_role == ForwardExecutionRole::GroupedMTPVerifier &&
        input.execution_phase == ForwardExecutionPhase::Decode)
        return Qwen4ExpEarlyCurrentHistory::VerifierPrior;
    if (!config.grouped_mtp_verifier &&
        input.execution_role == ForwardExecutionRole::MainInference)
        return Qwen4ExpEarlyCurrentHistory::AcceptedState;
    if (!config.grouped_mtp_verifier && config.live_mtp_request_batch_condition &&
        input.execution_role == ForwardExecutionRole::MTPCondition &&
        input.execution_phase == ForwardExecutionPhase::Decode &&
        input.batch_size == 1 && input.seq_len == 1)
        return Qwen4ExpEarlyCurrentHistory::AcceptedState;
    throw std::invalid_argument("Early current lookup requires its original main, scalar condition or grouped verifier invocation policy");
}

std::unique_ptr<QwenGraphBase::ModelInvocationPrefix> Qwen4ExpGraph::addModelInvocationPrefix(
    ComputeGraph& graph,const ForwardInput& input,DeviceId device,ModelInvocationShape shape)
{
    if(input.paged_body)
    {
#ifdef HAVE_CUDA
        if(!ownsPLE())return std::make_unique<ModelInvocationPrefix>();
        if(input.graph_submission_intent==ForwardGraphSubmissionIntent::WorkspaceDeclaration)
        {
            graph.markWorkspaceDeclaration();
            return std::make_unique<ModelInvocationPrefix>();
        }
        // Overlap CUDA serving HostProvider n-gram hash+publish at graph entry with
        // embedding + Layer 0 compute before Layer 1 PLE consumes the host response.
        const auto &qfn_ext = qwen4exp::graphExtensionOrDefault(config_);
        if(shape!=ModelInvocationShape::FullLocal || config_.pipeline_config || !device.is_cuda() ||
           !config_.ngram_table_placement || config_.ngram_table_placement->isGPUAdaptive() ||
           qfn_ext.replicated_ple_cohort ||
           config_.ngram_table_placement->lookupForConsumer(
               {config_.ngram_table_placement->worldRank(),device})!=ImmutableRowLookupExecution::HostProvider ||
           !model_ctx_ || !memory_ || !arena_)
            return std::make_unique<ModelInvocationPrefix>();
        auto *body=input.paged_body;
        auto *bank=dynamic_cast<GPUServingRecurrentStateBank *>(input.gdn_live_state);
        const auto *tokens=static_cast<const std::int32_t *>(input.token_ids_device);
        const int rows=input.batch_size*input.seq_len;
        if(!bank || !tokens || !bank->pleTokenHistoryBank() || body->binding().rows!=rows)
            return std::make_unique<ModelInvocationPrefix>();
        const auto &ngram=qfn_ext.config->ngrams();
        const std::string prefix="layer"+std::to_string(ngram.decoder_layer)+"_ple_";
        qwen4exp::NgramHashPolicy hash_policy;
        std::copy(ngram.multipliers.begin(),ngram.multipliers.end(),hash_policy.multipliers.begin());
        std::copy(ngram.head_vocab_sizes.begin(),ngram.head_vocab_sizes.end(),hash_policy.moduli.begin());
        std::copy(ngram.head_offsets.begin(),ngram.head_offsets.end(),hash_policy.offsets.begin());
        hash_policy.eosToken=ngram.hash_reset_token;
        static_assert(sizeof(int)==sizeof(std::int32_t) && alignof(int)==alignof(std::int32_t));
        const auto *live_rows_ptr=body->binding().piece
            ? reinterpret_cast<const std::int32_t *>(&body->binding().piece->rows)
            : reinterpret_cast<const std::int32_t *>(&body->binding().decode->rows);
        const Qwen4ExpStageRows stage_rows{rows,Qwen4ExpNativeIntInput{device,live_rows_ptr,1u}};
        auto lookup_storage=pleLookupStorage(input,device,stage_rows,nullptr);
        const auto *whole=std::get_if<ImmutableLookupStage::Storage>(&lookup_storage);
        const auto *hosted=whole?std::get_if<ImmutableLookupStage::GPUStorage>(whole):nullptr;
        if(!hosted)return std::make_unique<ModelInvocationPrefix>();
        const auto ids=integer(qwen4exp::QFN_NGRAM_ROW_IDS);
        const auto embedding=fp32(qwen4exp::QFN_PLE_EMBEDDING);
        auto hash_stage=std::make_unique<CUDAServingPLEStage>(CUDAServingPLEStage::Params{
            .device_id=device,.mpi_ctx=mpi_ctx_.get(),.body=body,
            .operation=CUDAServingPLEStage::Hash{tokens,bank->pleTokenHistoryBank(),ids.tensor,ids.buffer,hash_policy}});
        const Qwen4ExpPLEContext ctx{.device=device,.mpi=mpi_ctx_.get(),.prefix=prefix,.rows=stage_rows,
            .hidden=config_.d_model,.epsilon=config_.rms_norm_eps,.hash=hash_policy,
            .nativeFormat=ggufToTensorType(ngram.table.type),.nativeRowElements=static_cast<int>(ngram.row_elements),
            .nativeRowBytes=static_cast<std::size_t>(ngram.row_bytes)};
        return std::make_unique<EarlyPrefix>(Qwen4ExpEarlyLookupFrame::publishWithHashStage(
            graph,ctx,std::move(hash_stage),ids,embedding,*hosted));
#else
        return std::make_unique<ModelInvocationPrefix>();
#endif
    }
    const auto selected=resolveImmutableLookupInvocationSchedule(config_.ngram_lookup_schedule,input.execution_phase);
    if(!ownsPLE())return std::make_unique<ModelInvocationPrefix>();
    // Workspace sizing declares the original consumer geometry without borrowing
    // a live request producer or native ordering family. The graph purpose is
    // permanent: executors and retained capture reject this topology.
    if(input.graph_submission_intent==ForwardGraphSubmissionIntent::WorkspaceDeclaration)
    {
        graph.markWorkspaceDeclaration();
        return std::make_unique<ModelInvocationPrefix>();
    }

    const bool explicitEarlyHosted = config_.ngram_lookup_schedule == GraphConfig::NgramLookupSchedule::EarlyCurrentHostedCandidate;
    if(selected==ImmutableLookupInvocationSchedule::ConsumerScheduled)
    {
        if(config_.ngram_lookup_schedule==GraphConfig::NgramLookupSchedule::EarlyCurrentResidentDecodeGPUCandidate)
        {
            graph.setReadAheadPhasePolicy(input.execution_phase,selected);
            return std::make_unique<ModelInvocationPrefix>();
        }
        // Participant-local GPU HostProvider graphs overlap ngram hash+publish at
        // graph entry with embedding + Layer 0 compute before Layer 1 PLE consumes.
        const bool groupedVerifierEarly =
            config_.grouped_mtp_verifier &&
            input.execution_role == ForwardExecutionRole::GroupedMTPVerifier &&
            input.execution_phase == ForwardExecutionPhase::Decode &&
            input.seq_len > 0;
        const bool eligibleRole =
            groupedVerifierEarly ||
            (!config_.grouped_mtp_verifier && input.execution_role == ForwardExecutionRole::MainInference) ||
            (!config_.grouped_mtp_verifier && config_.live_mtp_request_batch_condition &&
             input.execution_role == ForwardExecutionRole::MTPCondition &&
             input.execution_phase == ForwardExecutionPhase::Decode && input.seq_len == 1);
        const bool eligiblePhase =
            groupedVerifierEarly ||
            (input.execution_phase == ForwardExecutionPhase::Decode && input.seq_len == 1) ||
            (input.execution_phase == ForwardExecutionPhase::Prefill && input.seq_len > 0);
        const auto &qfn_ext = qwen4exp::graphExtensionOrDefault(config_);
        if (shape != ModelInvocationShape::FullLocal || config_.pipeline_config || !device.is_gpu() ||
            input.batch_size != 1 || !eligibleRole || !eligiblePhase ||
            !config_.ngram_table_placement || config_.ngram_table_placement->isGPUAdaptive() ||
            qfn_ext.replicated_ple_cohort ||
            config_.ngram_table_placement->lookupForConsumer(
                {config_.ngram_table_placement->worldRank(), device}) != ImmutableRowLookupExecution::HostProvider ||
            !model_ctx_ || !memory_ || !arena_ ||
            !input.device_state_publication_stream ||
            reinterpret_cast<std::uintptr_t>(input.device_state_publication_stream) <= 2 ||
            !input.token_ids_device || !input.getKVCacheForDevice(device))
        {
            return std::make_unique<ModelInvocationPrefix>();
        }
        const auto prefix = "layer" + std::to_string(qfn_ext.config->ngrams().decoder_layer) + "_ple_";
        const auto context = pleContext(input, device, prefix);
        if (!groupedVerifierEarly && input.execution_phase == ForwardExecutionPhase::Decode && context.rows.liveRows)
            return std::make_unique<ModelInvocationPrefix>();
        auto *cache = input.getKVCacheForDevice(device);
        auto &owner = state(*cache, input.device_state_publication_stream);
        const auto storage = pleLookupStorage(input, device, context.rows, &owner);
        const auto *whole = std::get_if<ImmutableLookupStage::Storage>(&storage);
        const auto *hosted = whole ? std::get_if<ImmutableLookupStage::GPUStorage>(whole) : nullptr;
        if (!hosted)
            return std::make_unique<ModelInvocationPrefix>();
        const Qwen4ExpIntInput tokens = Qwen4ExpNativeIntInput{
            device, static_cast<const std::int32_t *>(input.token_ids_device), static_cast<std::size_t>(input.seq_len)};
        std::optional<Qwen4ExpAuxiliaryState::PLEVerifierPrior> prior;
        std::vector<std::string> hashDeps;
        if (groupedVerifierEarly)
        {
            prior.emplace(owner.appendVerifierPLEPrior(
                graph, prefix, 0, context.rows, tokens, fp32(qwen4exp::QFN_PLE_NORMALIZED), {}));
            hashDeps.push_back(prior->snapshotProducer());
        }
        return std::make_unique<EarlyPrefix>(Qwen4ExpEarlyLookupFrame::publish(
            graph, context, tokens, prior ? prior->tokens() : owner.ple(0).acceptedTokens,
            integer(qwen4exp::QFN_NGRAM_ROW_IDS), fp32(qwen4exp::QFN_PLE_EMBEDDING), *hosted, hashDeps),
            std::move(prior));
    }
    const bool residentCandidate=selected==ImmutableLookupInvocationSchedule::ResidentSideLane;
    if(!residentCandidate && !explicitEarlyHosted)
        throw std::invalid_argument("Unknown typed ngram lookup construction policy");
    const bool verifier = resolveQwen4ExpEarlyCurrentHistory(config_, input) ==
        Qwen4ExpEarlyCurrentHistory::VerifierPrior;
    if(shape!=ModelInvocationShape::FullLocal || config_.pipeline_config || !device.is_gpu() || input.batch_size!=1)
        throw std::invalid_argument("Early current lookup requires its complete single-request local GPU invocation; PP/request batches are unqualified");
    if(!config_.ngram_table_placement)
        throw std::invalid_argument("Early current lookup candidate requires its actual admitted source placement");
    const bool pooledCandidate=!residentCandidate && config_.ngram_table_placement->isGPUAdaptive();
    if ((verifier || input.execution_role == ForwardExecutionRole::MTPCondition) && !pooledCandidate)
        throw std::invalid_argument("MTP current read-ahead requires its original pooled retained transaction");
    const auto &qfn_ext = qwen4exp::graphExtensionOrDefault(config_);
    if(!pooledCandidate && (config_.ngram_table_placement->isGPUAdaptive() || qfn_ext.replicated_ple_cohort))
        throw std::invalid_argument("Resident or whole-source read-ahead cannot adopt pooled/shared ownership");
    const auto tier=config_.ngram_table_placement->lookupForConsumer({config_.ngram_table_placement->worldRank(),device});
    const bool hostedParticipantLocal=!residentCandidate && !pooledCandidate && tier==ImmutableRowLookupExecution::HostProvider;
    if(pooledCandidate && qfn_ext.replicated_ple_cohort){
        const auto* local=dynamic_cast<const ILocalTPContext*>(config_.tp_ctx);
        if(!local || !local->isLocal() || local->degree()<2 || local->devices().size()!=static_cast<std::size_t>(local->degree()) ||
           &qfn_ext.replicated_ple_cohort->context()!=local)
            throw std::invalid_argument("Pooled read-ahead requires the same original addressed native shared reader communicator");
    } else if (!hostedParticipantLocal)
    {
        const ILocalTPContext* local=nullptr;
        if(config_.tp_ctx)
        {
            local=dynamic_cast<const ILocalTPContext*>(config_.tp_ctx);
            if(!local || !local->isLocal() || local->degree()!=1 || local->devices().size()!=1)
                throw std::invalid_argument("Read-ahead requires an authenticated degree-one rank-local continuation domain");
        }
        if(config_.tp_config && config_.tp_config->worldSize()!=1)
            throw std::invalid_argument("Read-ahead sharding declaration must name exactly one original assignment");
        if((config_.tp_ctx || config_.tp_config) && (config_.local_rank!=0 || config_.tp_device_idx!=0))
            throw std::invalid_argument("Read-ahead singleton context retains a nonzero participant coordinate");
        requireReadAheadSingleParticipantShape(device,
            local?std::span<const GlobalDeviceAddress>(local->devices()):std::span<const GlobalDeviceAddress>{},
            config_.tp_config?std::span<const DeviceShardingAssignment>(config_.tp_config->assignments()):std::span<const DeviceShardingAssignment>{},
            {config_.n_heads,config_.n_kv_heads,config_.d_ff,config_.vocab_size});
        if(config_.head_start!=0 || (config_.local_n_heads>0 && config_.local_n_heads!=config_.n_heads) ||
           (config_.local_n_kv_heads>0 && config_.local_n_kv_heads!=config_.n_kv_heads) ||
           (config_.d_ff_local>0 && config_.d_ff_local!=config_.d_ff) ||
           (config_.vocab_local>0 && config_.vocab_local!=config_.vocab_size))
            throw std::invalid_argument("Read-ahead continuation still owns a partial model assignment");
    }
    if(!residentCandidate && !pooledCandidate && immutableRowLookupUsesNativeDeviceStorage(tier))
        throw std::invalid_argument("Early current hosted lookup candidate does not implement resident/fixed-head GPU overlap");
    const auto prefix="layer"+std::to_string(qfn_ext.config->ngrams().decoder_layer)+"_ple_";
    const auto context=pleContext(input,device,prefix);
    if((input.execution_phase==ForwardExecutionPhase::Decode &&
        (verifier ? (input.seq_len<=0 || !context.rows.liveRows || !context.projectionRows) :
                    (input.seq_len!=1 || context.rows.liveRows))) ||
       (input.execution_phase==ForwardExecutionPhase::Prefill && !context.rows.liveRows) ||
       (input.execution_phase!=ForwardExecutionPhase::Decode && input.execution_phase!=ForwardExecutionPhase::Prefill))
        throw std::invalid_argument("Early lookup requires ordinary decode or the original native counted prefill/verifier producer");
    if(!input.device_state_publication_stream || reinterpret_cast<std::uintptr_t>(input.device_state_publication_stream)<=2)
        throw std::invalid_argument("Early lookup requires the original explicit invocation publication stream");
    auto* cache=input.getKVCacheForDevice(device);
    if(!cache || !input.token_ids_device)throw std::invalid_argument("Early lookup requires original current token and accepted-history owners");
    auto& owner=state(*cache,input.device_state_publication_stream);
    const auto storage=pleLookupStorage(input,device,context.rows,&owner);
    const auto* whole=std::get_if<ImmutableLookupStage::Storage>(&storage);
    if(residentCandidate)
    {
        const auto* resident=whole?std::get_if<ImmutableLookupStage::ResidentGPUStorage>(whole):nullptr;
        if(!resident || !config_.ngram_read_ahead_resources)
            throw std::invalid_argument("Resident read-ahead candidate requires its original native table and certified exclusive event family");
        graph.setReadAheadPhasePolicy(input.execution_phase,selected);
        const Qwen4ExpIntInput tokens=Qwen4ExpNativeIntInput{device,static_cast<const std::int32_t*>(input.token_ids_device),static_cast<std::size_t>(input.seq_len)};
        return std::make_unique<ResidentPrefix>(Qwen4ExpResidentReadAheadFrame::publish(graph,context,tokens,
            owner.ple(0).acceptedTokens,integer(qwen4exp::QFN_NGRAM_ROW_IDS),fp32(qwen4exp::QFN_PLE_EMBEDDING),
            *resident,config_.ngram_read_ahead_resources));
    }
    if(pooledCandidate){
        const Qwen4ExpIntInput tokens=Qwen4ExpNativeIntInput{device,static_cast<const std::int32_t*>(input.token_ids_device),static_cast<std::size_t>(input.seq_len)};
        const auto declaration=std::holds_alternative<Qwen4ExpPooledLookupStorage>(storage)
            ?Qwen4ExpPooledLookupDeclaration{std::get<Qwen4ExpPooledLookupStorage>(storage)}
            :std::holds_alternative<Qwen4ExpPooledReaderLookupStorage>(storage)
                ?Qwen4ExpPooledLookupDeclaration{std::get<Qwen4ExpPooledReaderLookupStorage>(storage)}
                :throw std::invalid_argument("Pooled read-ahead lost its actual source or shared-reader declaration");
        std::optional<Qwen4ExpAuxiliaryState::PLEVerifierPrior> prior;
        if(verifier)prior.emplace(owner.appendVerifierPLEPrior(graph,prefix,0,context.rows,tokens,
            fp32(qwen4exp::QFN_PLE_NORMALIZED),{}));
        auto frame=Qwen4ExpPooledReadAheadFrame::publish(graph,context,
            {tokens,prior?prior->tokens():owner.ple(0).acceptedTokens,integer(qwen4exp::QFN_NGRAM_ROW_IDS),
             fp32(qwen4exp::QFN_PLE_EMBEDDING),fp32(qwen4exp::QFN_PLE_KEY),fp32(qwen4exp::QFN_PLE_VALUE),
             fp32(qwen4exp::QFN_PLE_QUERY),fp32(qwen4exp::QFN_PLE_GATED),fp32(qwen4exp::QFN_PLE_NORMALIZED),
             prior?prior->convolution():owner.ple(0).acceptedConvolution,qwen4ExpTrunkBinding(buffers_.layer_buffers)},
            declaration,prior?&*prior:nullptr);
        return std::make_unique<PooledPrefix>(std::move(frame),std::move(prior));
    }
    const auto* hosted=whole?std::get_if<ImmutableLookupStage::GPUStorage>(whole):nullptr;
    if(!hosted)throw std::invalid_argument("Early lookup candidate lost its original hosted GPU source");
    const Qwen4ExpIntInput tokens=Qwen4ExpNativeIntInput{device,static_cast<const std::int32_t*>(input.token_ids_device),static_cast<std::size_t>(input.seq_len)};
    return std::make_unique<EarlyPrefix>(Qwen4ExpEarlyLookupFrame::publish(graph,context,tokens,
        owner.ple(0).acceptedTokens,integer(qwen4exp::QFN_NGRAM_ROW_IDS),fp32(qwen4exp::QFN_PLE_EMBEDDING),*hosted));
}

std::string Qwen4ExpGraph::addModelLayerInput(ComputeGraph &graph,const ForwardInput &input,
    int layer,DeviceId device,const std::string &dependency,ModelInvocationPrefix &invocationPrefix)
{
    const auto &ngram=qwen4exp::config(config_)->ngrams();
    if(layer!=static_cast<int>(ngram.decoder_layer))return dependency;
    if(input.paged_body)
    {
        auto* early=dynamic_cast<EarlyPrefix*>(&invocationPrefix);
        return addGPUServingLayerInput(graph,input,device,dependency,early?early->frame.get():nullptr);
    }
    auto* early=dynamic_cast<EarlyPrefix*>(&invocationPrefix);
    auto* pooledEarly=dynamic_cast<PooledPrefix*>(&invocationPrefix);
    auto* residentEarly=dynamic_cast<ResidentPrefix*>(&invocationPrefix);
    const bool executable=executableForwardSubmissionIntent(input.graph_submission_intent);
    if((executable && config_.ngram_lookup_schedule==GraphConfig::NgramLookupSchedule::EarlyCurrentResidentDecodeGPUCandidate &&
        input.execution_phase==ForwardExecutionPhase::Decode)!=(residentEarly!=nullptr))
        throw std::invalid_argument("PLE consumer lost or forged its selected graph-local resident read-ahead frame");
    if(config_.ngram_lookup_schedule==GraphConfig::NgramLookupSchedule::EarlyCurrentHostedCandidate)
    {
        if(executable!=((early!=nullptr)||(pooledEarly!=nullptr)))
            throw std::invalid_argument("PLE consumer lost or forged its selected graph-local early lookup frame");
    }
    else if(pooledEarly!=nullptr || (!executable && early!=nullptr) ||
            (config_.ngram_lookup_schedule==GraphConfig::NgramLookupSchedule::EarlyCurrentResidentDecodeGPUCandidate && early!=nullptr))
    {
        throw std::invalid_argument("PLE consumer lost or forged its selected graph-local early lookup frame");
    }
    if(!input.servingSeats().empty())return addServingLayerInput(graph,input,device,dependency);
    const std::string prefix="layer"+std::to_string(layer)+"_ple_";
    const auto context=pleContext(input,device,prefix);
    auto *cache=input.getKVCacheForDevice(device);
    if(!cache)throw std::invalid_argument("Flash Next requires canonical KV and recurrent cache ownership");
    auto &owner=state(*cache,input.device_state_publication_stream);
    if(input.batch_size!=1)
        throw std::logic_error("Flash Next PLE quantized projections require a counted request-hole ABI before request batching");
    const auto rows=context.rows;
    const auto *tokens=static_cast<const std::int32_t *>(device.is_gpu()?input.token_ids_device:input.token_ids);
    if(!tokens)throw std::invalid_argument("Flash Next PLE requires exact native token rows on its execution authority");
    const Qwen4ExpIntInput tokenRows=Qwen4ExpNativeIntInput{device,tokens,static_cast<std::size_t>(input.seq_len)};
    const auto &history=owner.ple(0);
    const auto &weights=qwen4exp::layerWeightBindings(layerWeightBindingsForGraph(layer)).ple;
    const auto storage=pleLookupStorage(input,device,rows,&owner);
    const auto normalized=fp32(qwen4exp::QFN_PLE_NORMALIZED);
    std::vector<std::string> dependencies=dependency.empty()?std::vector<std::string>{}:std::vector<std::string>{dependency};
    std::optional<Qwen4ExpAuxiliaryState::PLEVerifierPrior> prior;
    if(config_.grouped_mtp_verifier) {
        if(pooledEarly){
            if(!pooledEarly->prior)throw std::invalid_argument("Grouped pooled consumer lost its original entry snapshot");
            prior.emplace(std::move(*pooledEarly->prior));pooledEarly->prior.reset();
            prior->requireFor(graph,device,rows,prior->tokens(),prior->convolution());
            // The original trunk already descends from snapshot -> Hash ->
            // Publish. Keep its late response join; snapshot is not trunk work.
        }else if(early && early->prior){
            prior.emplace(std::move(*early->prior));early->prior.reset();
            prior->requireFor(graph,device,rows,prior->tokens(),prior->convolution());
        }else{
            prior.emplace(owner.appendVerifierPLEPrior(graph,prefix,0,rows,tokenRows,normalized,dependencies));
            dependencies={prior->snapshotProducer()};
        }
    }
    const auto terminal=Qwen4ExpPLEBuilder::append(graph,
        context,
        {projection(weights.key,device),projection(weights.value,device),gain(weights.key_norm),gain(weights.query_norm),
            gain(weights.convolution_norm),gain(weights.convolution)},
        {tokenRows,prior?prior->tokens():history.acceptedTokens,integer(qwen4exp::QFN_NGRAM_ROW_IDS),
            fp32(qwen4exp::QFN_PLE_EMBEDDING),fp32(qwen4exp::QFN_PLE_KEY),fp32(qwen4exp::QFN_PLE_VALUE),
            fp32(qwen4exp::QFN_PLE_QUERY),fp32(qwen4exp::QFN_PLE_GATED),fp32(qwen4exp::QFN_PLE_NORMALIZED),
            prior?prior->convolution():history.acceptedConvolution,qwen4ExpTrunkBinding(buffers_.layer_buffers)},storage,
        dependencies,early?early->frame.get():nullptr,residentEarly?residentEarly->frame.get():nullptr,
        pooledEarly?pooledEarly->frame.get():nullptr);
    if (device.is_cpu() && input.batch_size == 1 &&
        input.seq_len >= 1 && input.seq_len <= 16)
    {
        (void)lowerRetainedCPUPLEGate(graph, prefix, config_.tp_ctx);
    }
#ifdef HAVE_ROCM
    if (!prior && !residentEarly && device.is_rocm() &&
        input.execution_phase == ForwardExecutionPhase::Prefill &&
        input.seq_len > 1 && input.batch_size == 1)
    {
        const bool reserve_rocm_ple_coresidency = config_.moe.routed_expert_plan &&
            ((config_.moe.routed_expert_plan->usesExpertOverlayAuthority() &&
              !MoEOverlayNoPeerResidency::hasNoPeerTopology(*config_.moe.routed_expert_plan) &&
              !hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan)) ||
             hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan));
#if defined(HAVE_ROCM) || defined(HAVE_CUDA)
        (void)lowerRetainedROCmPrefillPLE(graph, prefix, reserve_rocm_ple_coresidency);
#else
        (void)reserve_rocm_ple_coresidency;
#endif
    }
#endif
    if(prior)
        return owner.appendVerifierPLERetain(graph,prefix,std::move(*prior),tokenRows,normalized,{terminal,prefix+"conv_norm"});
    return owner.appendAcceptedPLECommit(graph,prefix,0,rows,{rows.liveRows,rows.capacity},tokenRows,
        fp32(qwen4exp::QFN_PLE_NORMALIZED),{terminal});
}
std::string Qwen4ExpGraph::addServingLayerInput(ComputeGraph &graph,const ForwardInput &input,DeviceId device,
    const std::string &dependency)
{
    const int layer=static_cast<int>(qwen4exp::config(config_)->ngrams().decoder_layer);
    const std::string prefix="layer"+std::to_string(layer)+"_ple_";
    const auto context=pleContext(input,device,prefix);
    const auto rows=static_cast<std::size_t>(context.rows.capacity);
    const Qwen4ExpNativeIntInput tokens{device,reinterpret_cast<const std::int32_t *>(input.token_ids),rows};
    const auto &weights=qwen4exp::layerWeightBindings(layerWeightBindingsForGraph(layer)).ple;
    const auto normalized=fp32(qwen4exp::QFN_PLE_NORMALIZED);
    std::vector<Qwen4ExpAuxiliaryState::PLEHistory> histories;
    std::vector<Qwen4ExpPLERequestHistory> requests;
    for(const auto *seat:input.servingSeats())
    {
        histories.push_back(pleHistory(seat->slot()));
        requests.push_back({histories.back().acceptedTokens,histories.back().acceptedConvolution});
    }
    auto terminal=Qwen4ExpPLEBuilder::append(graph,context,
        {projection(weights.key,device),projection(weights.value,device),gain(weights.key_norm),gain(weights.query_norm),
            gain(weights.convolution_norm),gain(weights.convolution)},
        {tokens,requests.front().tokens,integer(qwen4exp::QFN_NGRAM_ROW_IDS),
            fp32(qwen4exp::QFN_PLE_EMBEDDING),fp32(qwen4exp::QFN_PLE_KEY),fp32(qwen4exp::QFN_PLE_VALUE),
            fp32(qwen4exp::QFN_PLE_QUERY),fp32(qwen4exp::QFN_PLE_GATED),normalized,
            requests.front().convolution,qwen4ExpTrunkBinding(buffers_.layer_buffers),requests},
        pleLookupStorage(input,device,context.rows,nullptr),
        dependency.empty()?std::vector<std::string>{}:std::vector<std::string>{dependency});
    if(config_.grouped_mtp_verifier)
    {
        const auto at=[](auto binding) { return static_cast<std::byte *>(binding.tensor->raw_mutable_data())+binding.byteOffset; };
        const auto seats=input.servingSeats();
        const auto own=rows/seats.size();
        const auto keep=[&](const char *name,std::size_t request,const void *source,BufferId kept,void *state,std::size_t row_bytes,int history_rows) {
            const auto node=(seats.size()==1?prefix:prefix+"r"+std::to_string(request)+"_")+name;
            const auto first=request*own*row_bytes;
            graph.addNode(node,std::make_unique<ServingRowHistoryStage>(ServingRowHistoryStage::Params{
                .device_id=device,.mpi_ctx=mpi_ctx_.get(),.seat=seats[request],.source=static_cast<const std::byte *>(source)+first,
                .kept=static_cast<std::byte *>(tensor(kept).raw_mutable_data())+first,.history=state,.row_bytes=row_bytes,
                .rows=static_cast<int>(own),.request=static_cast<int>(request),.history_rows=history_rows}),device);
            graph.addDependency(node,terminal);
            terminal=node;
        };
        for(std::size_t i=0;i<seats.size();++i)
        {
            keep("keep_tokens",i,tokens.data,qwen4exp::QFN_PLE_RETAINED_TOKENS,at(histories[i].acceptedTokens),sizeof(std::int32_t),2);
            keep("keep_convolution",i,at(normalized),qwen4exp::QFN_PLE_RETAINED_NORMALIZED,at(histories[i].acceptedConvolution),
                config_.residualWidth()*sizeof(float),9);
        }
        return terminal;
    }
    const auto each=rows/histories.size();
    for(std::size_t i=0;i<histories.size();++i)
    {
        auto own=tokens;
        own.data+=i*each;own.capacity=each;
        const Qwen4ExpStageRows ownRows{static_cast<int>(each),std::nullopt};
        terminal=Qwen4ExpAuxiliaryState::appendPLECommit(graph,histories.size()==1?prefix:prefix+"r"+std::to_string(i)+"_",device,
            histories[i],ownRows,{std::nullopt,ownRows.capacity},own,
            fp32(qwen4exp::QFN_PLE_NORMALIZED,i*each*config_.residualWidth()*sizeof(float)),{terminal});
    }
    return terminal;
}
std::string Qwen4ExpGraph::addServingAttention(ComputeGraph &graph,const AttentionConsumerBinding &binding)
{
    const auto &input=modelForwardInput();
    const auto seats=input.servingSeats();
    const int rows=binding.queryRows/static_cast<int>(seats.size());
    const auto &qfn_cfg = qwen4exp::config(config_);
    const auto &weights=qwen4exp::layerWeightBindings(layerWeightBindingsForGraph(binding.modelLayer)).indexer;
    const auto &mixers=qfn_cfg->mixers();
    const auto sparse=static_cast<int>(std::count(mixers.begin(),mixers.begin()+binding.modelLayer,Qwen4ExpMixer::SparseAttention));
    // While a request sees all its tokens nothing is ranked, and its index queries are not needed.
    const bool ranks=std::any_of(seats.begin(),seats.end(),[&](const auto *seat) {
        return seat->position()+rows>qwen4exp::QwenSparseFirstRankingLogicalRow; });
    std::vector<std::string> ready{binding.preparedQueryReady,binding.nativeCacheReady};
    const auto project=[&](const char *name,const WeightBinding *weight,BufferId output,int width) {
        const auto prepared=projection(weight,binding.device);
        prepared.requireGeometry(width,config_.d_model);
        const auto node=binding.prefix+name;
        graph.addNode(node,ComputeStageFactory::createGEMM({
            .device_id=binding.device,.mpi_ctx=mpi_ctx_.get(),.A=&binding.projectionInput.tensor,.B=prepared.tensor(),.C=&tensor(output),
            .m=binding.queryRows,.n=width,.k=config_.d_model,.alpha=1.0f,.beta=0.0f,.transpose_B=false,
            .a_buffer_id=binding.projectionInput.buffer,.c_buffer_id=output,
            .force_decode_equivalent_verifier_prefill=seats.size()>1 || config_.grouped_mtp_verifier,
            .prepared_ref=prepared.ref(),.prepared_store=&prepared.store()}),binding.device);
        graph.addDependency(node,binding.projectionInputReady);
        ready.push_back(node);
    };
    if(ranks)project("qsa_query_proj",weights.query,qwen4exp::QFN_QSA_QUERY,512);
    project("qsa_key_proj",weights.key,qwen4exp::QFN_QSA_RAW_KEY,128);
    std::vector<PooledSparseAttentionStage::Request> requests;
    for(auto *seat:seats)
        requests.push_back({seat,tensor(qwen4exp::QFN_QSA_PARTIAL_KEYS).mutable_data()+partialKeysOffset(sparse,seat->slot())});
    const auto node=binding.prefix+"attention";
    graph.addNode(node,std::make_unique<PooledSparseAttentionStage>(PooledSparseAttentionStage::Params{
        .device_id=binding.device,.mpi_ctx=mpi_ctx_.get(),.requests=std::move(requests),.rows=binding.queryRows,
        .section=pooledKVLayerFor(*seats.front(),binding.cacheLayer),.token_capacity=config_.max_seq_len,
        .position_capacity=static_cast<int>(qfn_cfg->contextLength()),.query_heads=binding.queryHeads,
        .query=&binding.preparedQuery.tensor,.index_query=ranks?&tensor(qwen4exp::QFN_QSA_QUERY):nullptr,
        .index_keys=&tensor(qwen4exp::QFN_QSA_RAW_KEY),.output=&binding.output.tensor,
        .prepared_query=&tensor(qwen4exp::QFN_QSA_PREPARED_QUERY),.scores=&tensor(qwen4exp::QFN_QSA_SCORES),
        .selected=&tensor(qwen4exp::QFN_QSA_SELECTED),.selected_count=&tensor(qwen4exp::QFN_QSA_SELECTED_COUNT),
        .query_norm=gain(weights.query_norm).tensor,.key_norm=gain(weights.key_norm).tensor,
        .norm_epsilon=config_.rms_norm_eps,.rope_theta=config_.rope_theta,.key_policy=binding.keyPolicy,
        .keeps_partial=!config_.grouped_mtp_verifier,.kv_rotation=binding.kvRotation}),binding.device);
    for(const auto &dependency:ready)graph.addDependency(node,dependency);
    if(!config_.grouped_mtp_verifier)return node;
    constexpr std::size_t kKeyBytes=qwen4exp::QwenSparseIndexDim*sizeof(float);
    const auto candidates=static_cast<std::size_t>(resolveMTPRetainedTargetQueryRows(config_.mtp));
    std::string ready_state=node;
    for(std::size_t i=0;i<seats.size();++i)
    {
        const auto keep=binding.prefix+(seats.size()==1?std::string{}:"r"+std::to_string(i)+"_")+"keep_index_keys";
        const auto first=i*static_cast<std::size_t>(rows)*kKeyBytes;
        graph.addNode(keep,std::make_unique<ServingRowHistoryStage>(ServingRowHistoryStage::Params{
            .device_id=binding.device,.mpi_ctx=mpi_ctx_.get(),.seat=seats[i],
            .source=static_cast<const std::byte *>(tensor(qwen4exp::QFN_QSA_RAW_KEY).raw_data())+first,
            .kept=static_cast<std::byte *>(tensor(qwen4exp::QFN_QSA_CANDIDATE_RAW_KEYS).raw_mutable_data())+
                static_cast<std::size_t>(sparse)*candidates*kKeyBytes+first,
            .history=tensor(qwen4exp::QFN_QSA_PARTIAL_KEYS).mutable_data()+partialKeysOffset(sparse,seats[i]->slot()),
            .row_bytes=kKeyBytes,.rows=rows,.request=static_cast<int>(i),.history_rows=qwen4exp::QwenSparsePool,.groups=true}),binding.device);
        graph.addDependency(keep,ready_state);
        ready_state=keep;
    }
    return ready_state;
}
std::string Qwen4ExpGraph::addGPUServingLayerInput(ComputeGraph &graph,const ForwardInput &input,DeviceId device,
    const std::string &dependency,Qwen4ExpEarlyLookupFrame *early)
{
#ifdef HAVE_CUDA
    auto *body=input.paged_body;
    auto *bank=dynamic_cast<GPUServingRecurrentStateBank *>(input.gdn_live_state);
    const auto *tokens=static_cast<const std::int32_t *>(input.token_ids_device);
    if(!device.is_cuda() || !body || !bank || !tokens || !bank->pleTokenHistoryBank() || !bank->pleConvHistoryBank())
        throw std::invalid_argument("GPU serving PLE requires CUDA, a paged body, device tokens, and per-seat PLE history banks");
    const auto &qfn_cfg = qwen4exp::config(config_);
    const int layer=static_cast<int>(qfn_cfg->ngrams().decoder_layer);
    const std::string prefix="layer"+std::to_string(layer)+"_ple_";
    const auto &ngram=qfn_cfg->ngrams();
    const int rows=input.batch_size*input.seq_len;
    if(body->binding().rows!=rows)
        throw std::invalid_argument("GPU serving PLE row count differs from paged body binding");
    qwen4exp::NgramHashPolicy hash_policy;
    std::copy(ngram.multipliers.begin(),ngram.multipliers.end(),hash_policy.multipliers.begin());
    std::copy(ngram.head_vocab_sizes.begin(),ngram.head_vocab_sizes.end(),hash_policy.moduli.begin());
    std::copy(ngram.head_offsets.begin(),ngram.head_offsets.end(),hash_policy.offsets.begin());
    hash_policy.eosToken=ngram.hash_reset_token;
    static_assert(sizeof(int)==sizeof(std::int32_t) && alignof(int)==alignof(std::int32_t));
    const auto *live_rows_ptr=body->binding().piece
        ? reinterpret_cast<const std::int32_t *>(&body->binding().piece->rows)
        : reinterpret_cast<const std::int32_t *>(&body->binding().decode->rows);
    const Qwen4ExpStageRows stage_rows{rows,Qwen4ExpNativeIntInput{device,live_rows_ptr,1u}};
    const auto &weights=qwen4exp::layerWeightBindings(layerWeightBindingsForGraph(layer)).ple;
    const auto trunk=qwen4ExpTrunkBinding(buffers_.layer_buffers);
    const auto ids=integer(qwen4exp::QFN_NGRAM_ROW_IDS);
    const auto embedding=fp32(qwen4exp::QFN_PLE_EMBEDDING);
    const auto key_buf=fp32(qwen4exp::QFN_PLE_KEY);
    const auto value_buf=fp32(qwen4exp::QFN_PLE_VALUE);
    const auto query_buf=fp32(qwen4exp::QFN_PLE_QUERY);
    const auto gated_buf=fp32(qwen4exp::QFN_PLE_GATED);
    const auto norm_buf=fp32(qwen4exp::QFN_PLE_NORMALIZED);
    const bool piece=body->binding().piece!=nullptr;
    const bool decode_equiv=(!piece || rows<=kServingDecodeRows) && rows>1;

    auto hash_stage=std::make_unique<CUDAServingPLEStage>(CUDAServingPLEStage::Params{
        .device_id=device,.mpi_ctx=mpi_ctx_.get(),.body=body,
        .operation=CUDAServingPLEStage::Hash{tokens,bank->pleTokenHistoryBank(),ids.tensor,ids.buffer,hash_policy}});
    auto lookup_storage=pleLookupStorage(input,device,stage_rows,nullptr);
    auto *whole=std::get_if<ImmutableLookupStage::Storage>(&lookup_storage);
    if(!whole)throw std::invalid_argument("Single-GPU serving PLE supports ResidentGPU or HostProvider ngram storage");
    ImmutableLookupStage::Params lookup_params{
        .device_id=device,.mpi_ctx=mpi_ctx_.get(),.rows=stage_rows,.ids=ids,.output=embedding,
        .format=ggufToTensorType(ngram.table.type),.rowElements=static_cast<int>(ngram.row_elements),
        .rowBytes=static_cast<std::size_t>(ngram.row_bytes),.storage=std::move(*whole)};
    const auto gather_node=prefix+"gather";
    if(early)
    {
        const auto hash_id=hash_stage->graphCaptureVariantSignature();
        const std::vector<std::string> trunk_deps=dependency.empty()?std::vector<std::string>{}:std::vector<std::string>{dependency};
        auto consumed=early->consume(graph,std::move(lookup_params),hash_id,trunk_deps);
        graph.addNode(gather_node,std::move(consumed.stage),device);
        for(const auto &dep:consumed.dependencies)graph.addDependency(gather_node,dep);
    }
    else
    {
        const auto hash_node=prefix+"hash";
        graph.addNode(hash_node,std::move(hash_stage),device);
        if(!dependency.empty())graph.addDependency(hash_node,dependency);
        if(auto *gpu=std::get_if<ImmutableLookupStage::GPUStorage>(&lookup_params.storage))
            graph.setRetainedStorageBoundary(gpu->boundary);
        graph.addNode(gather_node,std::make_unique<ImmutableLookupStage>(std::move(lookup_params)),device);
        graph.addDependency(gather_node,hash_node);
    }

    const auto add_proj=[&](const std::string &name,const WeightBinding *weight,Qwen4ExpFloatBinding out_buf,int width) {
        const auto prepared=projection(weight,device);
        prepared.requireGeometry(width,config_.d_model);
        graph.addNode(name,ComputeStageFactory::createGEMM({
            .device_id=device,.mpi_ctx=mpi_ctx_.get(),.A=embedding.tensor,.B=prepared.tensor(),.C=out_buf.tensor,
            .m=rows,.n=width,.k=config_.d_model,.alpha=1.0f,.beta=0.0f,.transpose_B=false,
            .a_buffer_id=embedding.buffer,.c_buffer_id=out_buf.buffer,
            .force_decode_equivalent_verifier_prefill=decode_equiv,
            .prepared_ref=prepared.ref(),.prepared_store=&prepared.store()}),device);
        graph.addDependency(name,gather_node);
    };
    const auto key_node=prefix+"key",value_node=prefix+"value";
    add_proj(key_node,weights.key,key_buf,4*config_.d_model);
    add_proj(value_node,weights.value,value_buf,config_.d_model);

    using Prim=Qwen4ExpPrimitiveStage;
    const auto add_norm=[&](const std::string &name,Qwen4ExpFloatBinding in_b,const WeightBinding *g,Qwen4ExpFloatBinding out_b,const std::string &dep) {
        graph.addNode(name,std::make_unique<Prim>(Prim::Params{
            .device_id=device,.mpi_ctx=mpi_ctx_.get(),.rows=stage_rows,
            .operation=Prim::BranchRMSNorm{config_.d_model,config_.rms_norm_eps,in_b,gain(g),out_b}}),device);
        if(!dep.empty())graph.addDependency(name,dep);
    };
    const auto key_norm_node=prefix+"key_norm",query_norm_node=prefix+"query_norm",gate_node=prefix+"gate",conv_norm_node=prefix+"conv_norm";
    add_norm(key_norm_node,key_buf,weights.key_norm,key_buf,key_node);
    add_norm(query_norm_node,trunk,weights.query_norm,query_buf,dependency);

    graph.addNode(gate_node,std::make_unique<Prim>(Prim::Params{
        .device_id=device,.mpi_ctx=mpi_ctx_.get(),.rows=stage_rows,
        .operation=Prim::PLEGate{config_.d_model,key_buf,query_buf,value_buf,gated_buf}}),device);
    graph.addDependency(gate_node,key_norm_node);
    graph.addDependency(gate_node,query_norm_node);
    graph.addDependency(gate_node,value_node);

    add_norm(conv_norm_node,gated_buf,weights.convolution_norm,norm_buf,gate_node);

    const auto conv_node=prefix+"convolution";
    graph.addNode(conv_node,std::make_unique<CUDAServingPLEStage>(CUDAServingPLEStage::Params{
        .device_id=device,.mpi_ctx=mpi_ctx_.get(),.body=body,
        .operation=CUDAServingPLEStage::Conv{config_.residualWidth(),norm_buf.tensor,bank->pleConvHistoryBank(),
            gain(weights.convolution).tensor,gated_buf.tensor,trunk.tensor,trunk.tensor,
            norm_buf.buffer,gated_buf.buffer,trunk.buffer,trunk.buffer}}),device);
    graph.addDependency(conv_node,conv_norm_node);

    const bool traced=body->binding().decode && body->binding().width>1;
    const auto history_node=prefix+"history";
    graph.addNode(history_node,std::make_unique<CUDAServingPLEStage>(CUDAServingPLEStage::Params{
        .device_id=device,.mpi_ctx=mpi_ctx_.get(),.body=body,
        .operation=CUDAServingPLEStage::History{config_.residualWidth(),tokens,norm_buf.tensor,norm_buf.buffer,
            bank->pleTokenHistoryBank(),bank->pleConvHistoryBank(),
            traced?bank->pleTokenHistoryTrace():nullptr,traced?bank->pleConvHistoryTrace():nullptr}}),device);
    graph.addDependency(history_node,conv_node);
    return history_node;
#else
    (void)graph;(void)input;(void)device;(void)dependency;
    throw std::runtime_error("GPU serving PLE requires a CUDA build");
#endif
}
std::string Qwen4ExpGraph::addGPUServingAttention(ComputeGraph &graph,const AttentionConsumerBinding &binding)
{
#ifdef HAVE_CUDA
    const auto &input=modelForwardInput();
    auto *body=input.paged_body;
    auto *bank=dynamic_cast<GPUServingRecurrentStateBank *>(input.gdn_live_state);
    if(!binding.device.is_cuda() || !body || !bank)
        throw std::invalid_argument("GPU serving QSA requires CUDA, a paged body, and per-seat state bank");
    const auto &weights=qwen4exp::layerWeightBindings(layerWeightBindingsForGraph(binding.modelLayer)).indexer;
    const auto &mixers=qwen4exp::config(config_)->mixers();
    const auto sparse=static_cast<int>(std::count(mixers.begin(),mixers.begin()+binding.modelLayer,Qwen4ExpMixer::SparseAttention));
    const int paged_layer=pooledKVLayer(binding.cacheLayer);
    const bool piece=body->binding().piece!=nullptr;
    const bool decode_equiv=(!piece || binding.queryRows<=kServingDecodeRows) && binding.queryRows>1;
    std::vector<std::string> ready{binding.preparedQueryReady,binding.nativeCacheReady};
    const auto project=[&](const char *name,const WeightBinding *weight,BufferId output,int width) {
        const auto prepared=projection(weight,binding.device);
        prepared.requireGeometry(width,config_.d_model);
        const auto node=binding.prefix+name;
        graph.addNode(node,ComputeStageFactory::createGEMM({
            .device_id=binding.device,.mpi_ctx=mpi_ctx_.get(),.A=&binding.projectionInput.tensor,.B=prepared.tensor(),.C=&tensor(output),
            .m=binding.queryRows,.n=width,.k=config_.d_model,.alpha=1.0f,.beta=0.0f,.transpose_B=false,
            .a_buffer_id=binding.projectionInput.buffer,.c_buffer_id=output,
            .force_decode_equivalent_verifier_prefill=decode_equiv,
            .prepared_ref=prepared.ref(),.prepared_store=&prepared.store()}),binding.device);
        graph.addDependency(node,binding.projectionInputReady);
        ready.push_back(node);
    };
    project("qsa_query_proj",weights.query,qwen4exp::QFN_QSA_QUERY,512);
    project("qsa_key_proj",weights.key,qwen4exp::QFN_QSA_RAW_KEY,128);

    const bool traced=body->binding().decode && body->binding().width>1;
    const auto node=binding.prefix+"attention";
    graph.addNode(node,std::make_unique<CUDAPagedSparseAttentionStage>(CUDAPagedSparseAttentionStage::Params{
        .device_id=binding.device,.mpi_ctx=mpi_ctx_.get(),.body=body,.layer=paged_layer,
        .block_capacity=static_cast<int>(tensor(qwen4exp::QFN_QSA_SCORES).cols()),
        .Q=&binding.preparedQuery.tensor,.index_query=&tensor(qwen4exp::QFN_QSA_QUERY),
        .raw_keys=&tensor(qwen4exp::QFN_QSA_RAW_KEY),.query_norm=gain(weights.query_norm).tensor,
        .key_norm=gain(weights.key_norm).tensor,.norm_epsilon=config_.rms_norm_eps,.rope_theta=config_.rope_theta,
        .partial_keys_bank=bank->qsaPartialKeysBank(sparse),
        .partial_keys_trace=traced?bank->qsaPartialKeysTrace(sparse):nullptr,
        .prepared_query=&tensor(qwen4exp::QFN_QSA_PREPARED_QUERY),.scores=&tensor(qwen4exp::QFN_QSA_SCORES),
        .selected=&tensor(qwen4exp::QFN_QSA_SELECTED),.selected_count=&tensor(qwen4exp::QFN_QSA_SELECTED_COUNT),
        .output=&binding.output.tensor,
        .q_buffer_id=binding.preparedQuery.buffer,.index_query_buffer_id=qwen4exp::QFN_QSA_QUERY,
        .raw_keys_buffer_id=qwen4exp::QFN_QSA_RAW_KEY,.prepared_query_buffer_id=qwen4exp::QFN_QSA_PREPARED_QUERY,
        .scores_buffer_id=qwen4exp::QFN_QSA_SCORES,.selected_buffer_id=qwen4exp::QFN_QSA_SELECTED,
        .selected_count_buffer_id=qwen4exp::QFN_QSA_SELECTED_COUNT,.output_buffer_id=binding.output.buffer}),binding.device);
    for(const auto &dependency:ready)graph.addDependency(node,dependency);
    return node;
#else
    (void)graph;(void)binding;
    throw std::runtime_error("GPU serving QSA requires a CUDA build");
#endif
}
std::string Qwen4ExpGraph::addModelAttentionPreparation(ComputeGraph &graph,const AttentionConsumerBinding &binding)
{
    binding.requireLayerIdentity();
    if (binding.layerIdentity.consumer() == GraphAttentionConsumer::Dense)
        return {};
    binding.layerIdentity.requireSelectedConsumer();
    const auto &input=modelForwardInput();
    if(input.paged_body || !input.servingSeats().empty())return {}; // The position of a seat is the prefix of its step.
    if(!binding.cache || binding.requests!=1)
        throw std::invalid_argument("Flash Next sparse preparation requires an exact single-request native cache binding");
    (void)state(*binding.cache,input.device_state_publication_stream);
    using Stage=QwenSparseAttentionStage;
    std::variant<Qwen4ExpIntInput,Stage::PrepareReplay::ContiguousPositions> positions=Stage::PrepareReplay::ContiguousPositions{
        input.token_offset!=0?input.token_offset:input.position_offset};
    if(input.position_policy==ForwardPositionPolicy::ExplicitRows)
    {
        const auto *rows=static_cast<const std::int32_t *>(binding.device.is_gpu()?input.position_ids_device:input.position_ids);
        if(!rows)throw std::invalid_argument("Flash Next sparse preparation requires exact native absolute positions");
        positions=Qwen4ExpIntInput(Qwen4ExpNativeIntInput{binding.device,rows,static_cast<std::size_t>(binding.queryRows)});
    }
    const auto name=binding.prefix+"qsa_prepare_replay";
    graph.addNode(name,std::make_unique<Stage>(Stage::Params{
        .device_id=binding.device,.mpi_ctx=mpi_ctx_.get(),.rowCapacity=binding.queryRows,.tokenCapacity=binding.cache->max_seq_len(),
        .replay=integer(qwen4exp::QFN_QSA_REPLAY),.operation=Stage::PrepareReplay{*binding.cache,binding.cacheLayer,0,
            modelExtensionRows(binding.queryRows,binding.device).liveRows,positions,rowParameters(binding.device)}}),binding.device);
    graph.addDependency(name,binding.preparedQueryReady);return name;
}
std::optional<std::string> Qwen4ExpGraph::addModelAttentionConsumer(ComputeGraph &graph,const AttentionConsumerBinding &binding)
{
    binding.requireLayerIdentity();
    if (binding.layerIdentity.consumer() == GraphAttentionConsumer::Dense)
        return {};
    binding.layerIdentity.requireSelectedConsumer();
    const auto &input=modelForwardInput();
    if(input.paged_body)return addGPUServingAttention(graph,binding);
    if(!input.servingSeats().empty())return addServingAttention(graph,binding);
    if(!binding.cache || binding.requests!=1 || input.batch_size!=1)
        throw std::invalid_argument("Flash Next sparse consumer requires the supported canonical single-request lane");
    // Resolve the exact immutable phase program before creating state/prior
    // nodes. A generic multirow Decode outside the retained family must fail
    // cold, rather than reuse the Prefill storage envelope or choose8 silently.
    const int retainedRows=retainsMTPGraphCapacity(config_.mtp) ? resolveMTPRetainedTargetQueryRows(config_.mtp) : 0;
    const auto arithmetic=Qwen4ExpSparseAttentionBuilder::attentionArithmeticForInvocation(
        input.execution_phase,binding.device,binding.queryRows,config_.max_request_count,
        retainedRows,sparse_attention_arithmetic_,sparse_attention_phase_schedule_);
    auto &owner=state(*binding.cache,input.device_state_publication_stream);
    const auto &pool=owner.sparse(binding.modelLayer,0);
    const auto &weights=qwen4exp::layerWeightBindings(layerWeightBindingsForGraph(binding.modelLayer)).indexer;
    const auto ready=binding.prefix+"qsa_prepare_replay";
    auto replay=integer(qwen4exp::QFN_QSA_REPLAY);
    std::string replayReady=ready;
    std::optional<ImmutableVerifierPrior> priorLease;
    std::optional<Qwen4ExpSparseAttentionRetention> retained;
    const bool verifier=config_.grouped_mtp_verifier;
    if(verifier) {
        if(!pool.verifier || binding.queryRows>pool.verifier->rowCapacity)
            throw std::invalid_argument("Flash Next grouped sparse rows exceed admitted retained candidate/prior storage");
        const auto* append=graph.getNode(binding.nativeCacheReady);
        if(!append || !append->stage || append->stage->type()!=ComputeStageType::KV_CACHE_APPEND ||
            append->stage->device()!=binding.device)
            throw std::invalid_argument("Flash Next prior snapshot must precede the actual canonical KV append node");
        if(binding.device.is_cpu() && input.sequence_lengths &&
            (input.sequence_lengths->size()!=1 || input.sequence_lengths->front()!=binding.queryRows))
            throw std::invalid_argument("Flash Next CPU grouped projections require actual full invocation rows, without padded capacity");
        const auto terminalCounters=binding.device.is_gpu() ?
            std::optional{QwenSparseCounterBinding::admit(*arena_,binding.device,0,config_.n_layers,pool.verifier->rowCapacity)} : std::nullopt;
        priorLease.emplace(owner.appendSparseVerifierPrior(graph,binding.prefix,binding.modelLayer,0,
            binding.queryRows,replay,{ready},terminalCounters));
        priorLease->orderBefore(graph,binding.nativeCacheReady);
        replay=pool.verifier->prior.storage;
        replayReady=priorLease->snapshotProducer();
        retained=Qwen4ExpSparseAttentionRetention{pool.verifier->rawKeys,pool.verifier->candidateCopyBytes,
            RequestRowOrigins::fixedStride(0,binding.queryRows),pool.verifier->prior,terminalCounters};
    }
    const auto terminal=Qwen4ExpSparseAttentionBuilder::append(graph,binding,
        {.hidden=config_.d_model,.tokenCapacity=binding.cache->max_seq_len(),
            .blockCapacity=poolCapacity(),
            .positionCapacity=static_cast<int>(qwen4exp::config(config_)->contextLength()),.rotaryDimension=64,
            .epsilon=config_.rms_norm_eps,.projectionArithmetic=verifier ? Qwen4ExpProjectionArithmetic::DecodeEquivalentVerifier :
                Qwen4ExpProjectionArithmetic::Ordinary,
            .projectionRows=verifier ? Qwen4ExpSparseAttentionBuilder::verifierProjectionRows(binding.device,
                modelExtensionRows(binding.queryRows,binding.device)) : std::nullopt,.mpi=mpi_ctx_.get(),
            .rotarySource=qwen4exp::QwenSparseRotarySource::AnalyticTheta,.ropeTheta=config_.rope_theta,
            .publication=verifier ? Qwen4ExpSparsePublication::DeferredVerifierAcceptance : Qwen4ExpSparsePublication::AcceptAllLiveRows,
            .poolSelection=Qwen4ExpSparseAttentionBuilder::poolSelectionForInvocation(
                input.execution_phase,binding.device,binding.queryRows),
            .attentionArithmetic=arithmetic,.executionPhase=input.execution_phase,
            .retainedMtpCandidateRows=retainedRows,
            .queryExecutionProgram=input.sparse_query_execution_program,
            .prefillQueryProof=input.sparse_query_prefill_proof,.submissionIntent=input.graph_submission_intent,
            .gqaGroupSize=config_.n_heads / config_.n_kv_heads},
        {projection(weights.query,binding.device),projection(weights.key,binding.device),gain(weights.query_norm),gain(weights.key_norm),{},{}},
        {replay,fp32(qwen4exp::QFN_QSA_QUERY),fp32(qwen4exp::QFN_QSA_RAW_KEY),
            pool.partialKeys,pool.pooledKeys,fp32(qwen4exp::QFN_QSA_PREPARED_QUERY),fp32(qwen4exp::QFN_QSA_SCORES),
            integer(qwen4exp::QFN_QSA_SELECTED),integer(qwen4exp::QFN_QSA_SELECTED_COUNT),rowParameters(binding.device),
            binding.device.is_gpu()?std::optional{integer(qwen4exp::QFN_QSA_PARTIALS)}:std::nullopt,
            integer(qwen4exp::QFN_QSA_OBSERVATIONS),replayReady,ready,retained,
            pool.pooledKeysQ8,
            pool.pooledKeysQ8 ? std::optional{integer(qwen4exp::QFN_QSA_QUERY_Q8_META)} : std::nullopt});
    if(priorLease)std::move(*priorLease).retainForPublication(graph,binding.prefix+"qsa_retain_candidates");
    return terminal;
}

void Qwen4ExpGraph::postForwardGraphComposition(
    ComputeGraph &graph,
    const ForwardInput &input,
    DeviceId device,
    int first_layer,
    int last_layer_exclusive)
{
    if (device.is_cpu() &&
        input.execution_phase == ForwardExecutionPhase::Prefill &&
        (input.execution_role == ForwardExecutionRole::MainInference ||
         input.execution_role == ForwardExecutionRole::MTPCondition) &&
        input.batch_size == 1 && input.seq_len >= 2 &&
        config_.tp_ctx && config_.tp_ctx->degree() >= 2)
    {
        auto *hidden_state = buffers_.current_hidden;
        auto *hc_write_logits = buffers_.layer_buffers.get(qwen4exp::QFN_HC_WRITE_LOGITS);
        if (hidden_state && hc_write_logits)
        {
            const CPUPrefillSPHCConfig cpu_sp_cfg{
                .device = device,
                .tp_ctx = config_.tp_ctx,
                .participant_index = config_.tp_device_idx,
                .bucket_rows = input.seq_len,
                .batch_size = input.batch_size,
                .hidden = config_.d_model,
                .n_layers = config_.n_layers,
                .first_layer = first_layer,
                .last_layer_exclusive = last_layer_exclusive,
                .ple_layer = ownsPLE() ? static_cast<int>(qwen4exp::config(config_)->ngrams().decoder_layer) : -1,
                .has_live_rows_scalar = (input.sequence_lengths_device != nullptr),
                .hidden_state = hidden_state,
                .hc_write_logits = hc_write_logits,
                .mpi_ctx = mpi_ctx_.get(),
            };
            (void)lowerCPUPrefillSequenceParallelHC(graph, cpu_sp_cfg);
            if (cpu_sp_cfg.ple_layer >= 0)
            {
                (void)lowerCPUPrefillSequenceParallelPLE(
                    graph, "layer" + std::to_string(cpu_sp_cfg.ple_layer) + "_ple_", cpu_sp_cfg);
            }
            const auto sp_mode = qfnSequenceParallelHCMode();
            if (sp_mode != Qwen4ExpSequenceParallelHCMode::Off &&
                (sp_mode != Qwen4ExpSequenceParallelHCMode::Auto ||
                 config_.tp_ctx->hasFastInTeamShmemAllgather()) &&
                input.seq_len >= 64 && !input.sequence_lengths_device)
            {
                auto shared_sp_router_scratch = std::make_shared<MoERoutingStage::SPPrefillRouterScratch>();
                int sp_routers = 0;
                for (const auto &node_name : graph.getExecutionOrder())
                {
                    auto *node = graph.getNode(node_name);
                    if (!node || !node->stage || node->device != device)
                        continue;
                    if (auto *router = dynamic_cast<MoERoutingStage *>(node->stage.get()))
                    {
                        router->enableSequenceParallelCPUPrefill(
                            config_.tp_ctx, config_.tp_device_idx, shared_sp_router_scratch);
                        ++sp_routers;
                    }
                }
                if (sp_routers > 0)
                {
                    LOG_INFO("[Qwen4ExpGraph] Enabled Sequence-Parallel CPU prefill routing on "
                             << sp_routers << " MoERoutingStage(s) (M=" << input.seq_len
                             << ", TP=" << config_.tp_ctx->degree() << ")");
                }
            }
        }
        return;
    }
#if defined(HAVE_ROCM) || defined(HAVE_CUDA)
    if (!device.is_gpu() ||
        input.execution_phase != ForwardExecutionPhase::Prefill ||
        (input.execution_role != ForwardExecutionRole::MainInference &&
         input.execution_role != ForwardExecutionRole::MTPCondition) ||
        input.batch_size != 1 || input.seq_len <= 1)
    {
        return;
    }
    auto *local_tp = dynamic_cast<ILocalTPContext *>(config_.tp_ctx);
    if (!local_tp || local_tp->degree() < 2)
        return;

    auto *hidden_state = buffers_.current_hidden;
    auto *hc_normalized = buffers_.layer_buffers.get(qwen4exp::QFN_HC_NORMALIZED);
    auto *hc_read_logits = buffers_.layer_buffers.get(qwen4exp::QFN_HC_READ_LOGITS);
    auto *hc_write_logits = buffers_.layer_buffers.get(qwen4exp::QFN_HC_WRITE_LOGITS);
    if (!hidden_state || !hc_normalized || !hc_read_logits || !hc_write_logits)
        return;

    const bool reserve_rocm_sp_hc_coresidency = device.is_rocm() && config_.moe.routed_expert_plan &&
        ((config_.moe.routed_expert_plan->usesExpertOverlayAuthority() &&
          !MoEOverlayNoPeerResidency::hasNoPeerTopology(*config_.moe.routed_expert_plan) &&
          !hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan)) ||
         hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan));

    const SequenceParallelPrefillHCConfig sp_cfg{
        .device = device,
        .local_tp = local_tp,
        .participant_index = config_.tp_device_idx,
        .bucket_rows = input.seq_len,
        .batch_size = input.batch_size,
        .hidden = config_.d_model,
        .n_layers = config_.n_layers,
        .first_layer = first_layer,
        .last_layer_exclusive = last_layer_exclusive,
        .ple_layer = ownsPLE() ? static_cast<int>(qwen4exp::config(config_)->ngrams().decoder_layer) : -1,
        .high_bandwidth_p2p = false,
        .reserve_coresidency = reserve_rocm_sp_hc_coresidency,
        .hidden_state = hidden_state,
        .hc_normalized = hc_normalized,
        .hc_read_logits = hc_read_logits,
        .hc_write_logits = hc_write_logits,
        .live_rows_device = input.sequence_lengths_device,
        .mpi_ctx = mpi_ctx_.get(),
    };
    (void)lowerSequenceParallelPrefillHC(graph, sp_cfg);
#else
    (void)graph;
    (void)input;
    (void)device;
    (void)first_layer;
    (void)last_layer_exclusive;
#endif
}
} // namespace llaminar2
