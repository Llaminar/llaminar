/**
 * @file Qwen4ExpPredictorGraph.cpp
 * @brief Declare the R1 Dense0/PerBranch sidecar using shared native graph bodies.
 *
 * Predictor source48, shifted cache0, target globals and existing arena roots are
 * explicit immutable inputs. The source manifest remains loader-owned. This
 * adapter creates neither state storage nor a second controller: it composes
 * shared branch mixing, dense FA, routed FFN and terminal ownership contracts.
 */
#include "Qwen4ExpGraph.h"
#include "Qwen4ExpGraphExtension.h"
#include "Qwen4ExpPredictorPolicy.h"
#include "Qwen4ExpSidecarManifest.h"
#include "../../execution/compute_stages/stages/CPULMHeadShadowScreen.h"
#include "../../execution/compute_stages/stages/MoEIntermediateShardPipeline.h"
#include "../../execution/compute_stages/stages/NativeVocabularyAllGatherStage.h"
#include "../../execution/compute_stages/stages/ShardLocalArgmaxStage.h"
#include "../../execution/moe/MoEIntermediateShardStaticGraphAdmission.h"
#include "../../execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "../../execution/compute_stages/stages/qwen4exp/RetainedCPUMegakernelStages.h"
#include "../../execution/compute_stages/stages/qwen4exp/RetainedCPUMTP0DraftStage.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "Qwen4ExpRetainedGDNPreAttentionPolicy.h"
#ifdef HAVE_CUDA
#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierHCHeadStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierMTPInputMixStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAGroupedVerifierQSAStage.h"
#include "execution/compute_stages/stages/qwen4exp/RetainedCUDAMappedGroupedVerifierHCFFNStage.h"
#endif
#ifdef HAVE_ROCM
#include "collective/ILocalTPContext.h"
#include "collective/PeerPushReduction.h"
#endif
#include "../../execution/compute_stages/stages/qwen4exp/Qwen4ExpPredictorBuilder.h"
#include "../../execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierHCHeadStage.h"
#include "../../execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierMTPInputMixStage.h"
#include "../../execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierQSAStage.h"
#include "../../loaders/ModelContext.h"
#include "../../loaders/IModelLoader.h"
#include "../../memory/BufferArena.h"
#include "../../utils/DebugEnv.h"
#include <limits>
#include "execution/mtp/MTPForwardConstruction.h"
#include "execution/mtp/MTPDraftDietConfig.h"
#include "execution/mtp/MTPDraftShortlistBuilder.h"

namespace llaminar2
{
ComputeGraph Qwen4ExpGraph::buildMTPGraph(int, const MTPDepthWeights &,
    const MTPForwardInput &, MTPForwardOutput &)
{
    throw std::invalid_argument("QFN shared predictor requires frozen native source bindings and an authenticated separate-source manifest");
}

ComputeGraph Qwen4ExpGraph::buildMTPGraph(int depth, const MTPDepthWeightBindings &weights,
    const MTPForwardInput &input, MTPForwardOutput &output)
{
    const auto construction_input = mtpForwardConstructionInput(input);
    ForwardInputConstructionScope construction_scope(*this, construction_input);
    const auto &qfn_cfg = qwen4exp::config(config_);
    if (!qfn_cfg || !model_ctx_ || !model_ctx_->loader() || !arena_ ||
        !prepared_weight_store_ || !retainsMTPGraphCapacity(config_.mtp))
        throw std::invalid_argument("QFN shared predictor requires exact metadata, retained policy, canonical model/prepared authority and admitted arena");
    const auto *manifest = model_ctx_->loader()->predictorManifest();
    const bool has_inline_predictor = !manifest && qfn_cfg->predictorLayers() == 1;
    const bool paged = input.paged_body != nullptr;
    const int total_tokens = input.batch_size * input.seq_len;
    if ((!manifest && !has_inline_predictor) || depth != 0 || !input.device.is_valid() ||
        (!paged && input.batch_size != 1) || (paged && input.batch_size <= 0) ||
        input.first_sequence_index != 0 || input.seq_len <= 0 || total_tokens <= 0 ||
        (!paged && !input.kv_cache_only && input.seq_len != 1) ||
        !input.terminal_hidden || (!input.kv_cache && !input.pooled_kv && !paged) ||
        (input.device.is_gpu() ? !input.position_ids_device : !input.position_ids))
        throw std::invalid_argument("QFN predictor composer requires an authenticated shared or inline source, R1/depth0/cache0, native positions and exact draft or compact shifted-prefill geometry");

    const DeviceId device = input.device;
    const auto rows = Qwen4ExpPredictorRows::admit(1, total_tokens, device,
        input.sequence_lengths, input.sequence_lengths_device);
    // CPU KV/attention consume exact host-owned seq_len. Authenticate it before
    // adding any graph node; a native GPU count is deliberately never read here.
    rows.requireCompactCPUQuery();
    const auto &frozen = mtpBindingsForPolicy(depth, weights);
    const auto source = manifest
        ? LayerGraphSourceIdentity::qwen4ExpSharedPredictor(
              static_cast<int>(qfn_cfg->mainLayers()), manifest->predictorMetadata(),
              frozen.source_layer_index, depth, 0)
        : LayerGraphSourceIdentity::qwen4ExpInlinePredictor(
              static_cast<int>(qfn_cfg->mainLayers()),
              Qwen4ExpPredictorMetadata{qfn_cfg->mainLayers(), Qwen4ExpPredictorAttention::Sparse,
                  Qwen4ExpPredictorHiddenNorm::PerBranch, Qwen4ExpPredictorSource::Inline},
              frozen.source_layer_index, depth, 0);
    const auto identity = manifest
        ? FullAttentionLayerIdentity::qwen4ExpSharedPredictor(source)
        : FullAttentionLayerIdentity::qwen4ExpInlinePredictor(source);
    const int participants = config_.tp_config ? config_.tp_config->worldSize() : 1;
    const auto layout = Qwen4ExpPredictorProjectionLayout::fromFrozen(
        resolveMTPShiftedKVHeadLayout(config_.mtp, config_.dense_tp_enabled, participants),
        config_, frozen, device);
    // Shifted prefill consumes HC reads and K/V only. Recursive draft roots
    // retain their compact admitted capacity and are never borrowed as unused
    // bucket-wide write targets. Draft keeps both strict direct destinations.
    const auto invocation = input.kv_cache_only ? Qwen4ExpPredictorInvocation::ShiftedPrefill
                                               : Qwen4ExpPredictorInvocation::Draft;
    const auto residual = Qwen4ExpPredictorResidualBinding::fromArena(invocation,
        source, frozen, rows, layout, *arena_, config_.residualWidth());
    const auto globals = Qwen4ExpPredictorGlobalBindings::fromFrozen(config_, weight_bindings_,
        decode_replicated_dense_weight_bindings_, *prepared_weight_store_, device, invocation);
    Qwen4ExpPredictorContext context{identity, rows, config_.d_model,
        static_cast<int>(qfn_cfg->hyperConnections().gate_rank), config_.rms_norm_eps,
        device, mpi_ctx_.get(), "mtp0_"};
    auto buffers = Qwen4ExpPredictorBuilder::activationBuffers(*arena_, output, device, input.kv_cache_only);
    for (const auto &[actual, role] : {
            std::pair{output.embedding, BufferId::MTP_EMBEDDING},
            std::pair{output.norm_hidden, BufferId::MTP_NORM_HIDDEN},
            std::pair{output.concat, BufferId::MTP_CONCAT}})
        if (!actual || actual != arena_->getTensor(role))
            throw std::invalid_argument("QFN predictor output descriptors must borrow their exact declared input-mix arena roles");
    if (!input.kv_cache_only && (!output.logits || output.logits != arena_->getTensor(BufferId::MTP_LOGITS)))
        throw std::invalid_argument("QFN predictor terminal logits must preserve their admitted target-head role");

    std::unique_ptr<IComputeStage> reconstruction;
    if (globals.reconstructEmbedding())
    {
        std::optional<NativeAllreduceRequestRows> native_rows;
        if (device.is_gpu() && rows.tokens().countOwner())
            native_rows.emplace(1, total_tokens, config_.d_model, rows.tokens().countOwner());
        reconstruction = createTPAllreduceStage(output.embedding,
            static_cast<size_t>(total_tokens) * config_.d_model, device, source.sourceLayer(), true,
            context.prefix + "embedding_allreduce", BufferId::MTP_EMBEDDING, {}, std::nullopt,
            native_rows, ForwardExecutionPhase::Decode);
        if (!reconstruction)
            throw std::invalid_argument("QFN predictor declared sharded target embedding requires its canonical reconstruction stage");
    }
    ComputeGraph graph;
    applyForwardGraphConstructionIntent(graph, construction_input);
    const auto embedding_ready = Qwen4ExpPredictorBuilder::appendEmbedding(graph, *arena_, context,
        globals, input, *prepared_weight_store_, std::move(reconstruction));
    const auto mixed = Qwen4ExpPredictorBuilder::appendInputMix(graph, *arena_, context, frozen,
        *prepared_weight_store_, { *input.terminal_hidden, input.terminal_hidden_buffer_id }, invocation, embedding_ready, {});
#ifdef HAVE_ROCM
    if (device.is_rocm())
        (void)lowerRetainedROCmGroupedVerifierMTPInputMix(graph, context.prefix, *arena_);
#endif
#ifdef HAVE_CUDA
    if (device.is_cuda())
        (void)lowerRetainedCUDAGroupedVerifierMTPInputMix(graph, context.prefix, *arena_);
#endif
    const auto layer = toLegacyLayerWeights(frozen.fa_block);
    if (input.kv_cache_only)
    {
        // In serving pages the append itself completes the layer: nothing reads it here.
        const MTPKVCacheOnlyScope appends_only(*this, input.pooled_kv != nullptr || paged);
        auto append = buildMTPFAKVCacheAppendGraphForLayer(layer, buffers, identity,
            paged ? input.seq_len : total_tokens, paged ? input.batch_size : 1,
            input.kv_cache, input.position_ids, input.position_ids_device, input.sequence_lengths_device,
            device, source.prefix(), 0, &residual);
        if (append.size() == 0)
            throw std::logic_error("QFN shifted-prefill native K/V fragment is incomplete");
        const auto terminal = append.terminalNode();
        graph.merge(std::move(append), mixed);
        if (device.is_cpu() && input.seq_len >= 1 && input.seq_len <= 16 && qfnRetainedCPUMegakernelsEnabled(true))
        {
            const bool replicated_kv_weights =
                layout.policy() == MTPShiftedKVHeadLayout::FullModelPerParticipant ||
                !config_.dense_tp_enabled || !config_.qkv_column_parallel;
            (void)lowerRetainedCPUMTP0ShiftedKV(
                graph, context.prefix, source.prefix(), embedding_ready, terminal, config_.tp_ctx,
                replicated_kv_weights);
        }
        sealInferenceTransactionGraph(graph, terminal);
        Qwen4ExpPredictorBuilder::declareNativeCaptureWave(graph, context, invocation, terminal);
#ifdef HAVE_CUDA
        if (!paged && device.is_cuda() &&
            ((!config_.tp_ctx || config_.tp_ctx->degree() == 1) ||
             (config_.moe.routed_expert_plan &&
              (hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan) ||
               hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan)))))
            graph.setExecutableMemoryClass(GPUGraphExecutableClass::BoundedFlatHelper);
#endif
        return graph;
    }

    auto attention = buildFAAttentionGraphForLayer(layer, buffers, identity,
        paged ? input.seq_len : total_tokens, paged ? input.batch_size : 1,
        input.kv_cache, input.position_ids, input.position_ids_device, device,
        input.sequence_lengths, input.sequence_lengths_device, source.prefix(), &residual);
    if (attention.size() == 0)
        throw std::logic_error("QFN predictor native dense attention fragment is incomplete");
    const auto attention_ready = attention.terminalNode();
    graph.merge(std::move(attention), mixed);
#ifdef HAVE_ROCM
    if (device.is_rocm())
        (void)lowerRetainedROCmGroupedVerifierDenseFA(graph, source.prefix(), mixed);
#endif
#ifdef HAVE_CUDA
    if (device.is_cuda() && total_tokens >= 1 && total_tokens <= 16)
        (void)lowerRetainedCUDAGroupedVerifierQSA(graph, source.prefix(), "");
#endif
    auto ffn = buildFFNGraphForLayer(layer, buffers, source, total_tokens, 1, device,
        input.device_state_publication_stream, input.sequence_lengths_device,
        static_cast<const int32_t *>(input.position_ids_device), &residual);
    if (ffn.size() == 0)
        throw std::logic_error("QFN predictor native routed FFN fragment is incomplete");
    const auto ffn_ready = ffn.terminalNode();
    graph.merge(std::move(ffn), attention_ready);
#ifdef HAVE_ROCM
    if (device.is_rocm())
    {
        const bool mapped_rocm_overlay = config_.moe.routed_expert_plan &&
            ((config_.moe.routed_expert_plan->usesExpertOverlayAuthority() &&
              !hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan) &&
              !hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan) &&
              !requiresHeterogeneousTicketSegmentation(graph.nativeCaptureEnvelope())) ||
             hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan));
        if (mapped_rocm_overlay)
        {
            if (input.seq_len >= 1 && input.seq_len <= 16)
                (void)lowerROCmMappedRetainedGroupedVerifierHCFFN(graph, attention_ready);
            else if (input.seq_len > 16)
                (void)lowerROCmMappedRetainedPrefillHCFFN(graph, attention_ready);
            (void)lowerROCmMappedOverlayReturnFoldGate(graph, source.prefix());
            if (const auto *ord_node = graph.getNode(source.prefix() + "moe_overlay_continuation_routes_ordered_reduce"))
            {
                if (const auto *ord_stage = dynamic_cast<const MoECanonicalRouteReduceStage *>(ord_node->stage.get());
                    ord_stage &&
                    ord_stage->params().node_local_route_exchange != nullptr &&
                    ord_stage->params().node_local_route_ownership == MoENodeLocalRouteOwnership::ContinuationCohort)
                {
                    throw std::logic_error(
                        "Qwen4ExpPredictorGraph ROCm mapped overlay ReturnFoldGate was not lowered for " +
                        source.prefix() + " on " + device.toString() +
                        " (asymmetric peer prefolded_cohort_rows wire protocol is forbidden)");
                }
            }
        }
        else
        {
            const bool use_retained_m1 = config_.d_model == 2560 && qfnRetainedM1HCFFNEnabled(
                config_.moe.routed_expert_plan &&
                config_.moe.routed_expert_plan->usesGFX906MI50Kernels() &&
                !hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan) &&
                qfn_cfg->hasRetainedM1HCFFNPredictorSources(source.sourceLayer()));
            if (use_retained_m1)
                lowerRetainedM1HCFFNMainInference(graph, attention_ready);
            else
                (void)lowerROCmGroupedVerifierHCFFN(graph, attention_ready);
        }
    }
#endif
#ifdef HAVE_CUDA
    bool lowered_mapped_ffn = false;
    if (device.is_cuda())
    {
        const bool mapped_cuda_overlay = config_.moe.routed_expert_plan &&
            hasCUDAMappedRetainedM1OverlayTopology(*config_.moe.routed_expert_plan);
        if (mapped_cuda_overlay)
        {
            if (total_tokens >= 1 && total_tokens <= 16)
                lowered_mapped_ffn = lowerCUDAMappedGroupedVerifierHCFFN(graph, attention_ready);
            else if (total_tokens > 16)
                lowered_mapped_ffn = lowerCUDARetainedPrefillHCFFN(graph, attention_ready);
            if (lowered_mapped_ffn)
                (void)lowerCUDAMappedOverlayReturnFoldGate(graph, source.prefix());
        }
        else if (total_tokens >= 1 && total_tokens <= 16)
        {
            (void)lowerCUDARetainedGroupedVerifierHCFFN(graph, attention_ready);
        }
        else if (total_tokens > 16)
        {
            (void)lowerCUDARetainedPrefillHCFFN(graph, attention_ready);
        }
        if (const auto *ord_node = graph.getNode(source.prefix() + "moe_overlay_continuation_routes_ordered_reduce"))
        {
            if (const auto *ord_stage = dynamic_cast<const MoECanonicalRouteReduceStage *>(ord_node->stage.get());
                ord_stage && ord_stage->params().node_local_shared_expert_output != nullptr)
            {
                throw std::logic_error(
                    "Qwen4ExpPredictorGraph fused node-local shared-expert reduction was not lowered for " +
                    source.prefix() + " on " + device.toString());
            }
        }
        if (const auto *bcast_node = graph.getNode(source.prefix() + "moe_overlay_combined_broadcast"))
        {
            if (const auto *bcast_stage = dynamic_cast<const TPLocalRootedCollectiveStage *>(bcast_node->stage.get());
                bcast_stage && bcast_stage->params().direct_p2p_overlapped_exchange != nullptr)
            {
                throw std::logic_error(
                    "Qwen4ExpPredictorGraph direct-P2P overlapped combined broadcast was not lowered for " +
                    source.prefix() + " on " + device.toString());
            }
        }
    }
#endif
    const auto head_ready = Qwen4ExpPredictorBuilder::appendHeadRead(graph, *arena_, context,
        frozen, *prepared_weight_store_, ffn_ready);
    bool lowered_cpu_mtp0_draft = false;
    if (device.is_cpu() && input.seq_len == 1 && !input.kv_cache_only &&
        qfnRetainedCPUMegakernelsEnabled(true))
    {
        lowered_cpu_mtp0_draft = lowerRetainedCPUMTP0Draft(
            graph, context.prefix, source.prefix(), embedding_ready, head_ready, config_.tp_ctx);
    }
    if (device.is_cpu() && !lowered_cpu_mtp0_draft)
        (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, ffn_ready);
#ifdef HAVE_ROCM
    if (device.is_rocm())
    {
        if (!lowerRetainedROCmGroupedVerifierHCHead(
                graph, context.prefix + "hc_head_", context.prefix + "final_norm", ffn_ready))
        {
            (void)Qwen4ExpHyperconnectionBuilder::tryLowerAdjacentWriteNorm(graph, ffn_ready);
        }
    }
#endif
#ifdef HAVE_CUDA
    if (device.is_cuda())
    {
        (void)lowerRetainedCUDAGroupedVerifierHCHead(
            graph, context.prefix + "hc_head_", context.prefix + "final_norm", ffn_ready);
    }
#endif
    const bool spans_global = config_.tp_ctx && !config_.tp_ctx->isLocal() && config_.tp_ctx->degree() > 1;
    const auto collective = resolveMTPTerminalLogitsCollective({
        .layout = globals.selection().terminal_layout, .sidecar_produces_logits = true,
        .spans_multiple_global_ranks = spans_global, .native_local_gpu_tp = config_.hasNativeLocalVocabularyGather()});
    if (collective != MTPTerminalLogitsCollective::None &&
        (!output.gathered_logits || output.gathered_logits != arena_->getTensor(BufferId::MTP_LOGITS_GATHERED)))
        throw std::invalid_argument("QFN predictor terminal gather requires its exact admitted target vocabulary role");
    const bool single_gpu_compact_argmax =
        collective == MTPTerminalLogitsCollective::None &&
        (!config_.tp_ctx || config_.tp_ctx->degree() == 1);
    const bool use_compact_shard_argmax =
        (!paged || (!input.kv_cache_only && total_tokens == 1)) &&
        input.compact_shard_argmax &&
        device.is_gpu() &&
        (collective == MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather ||
         single_gpu_compact_argmax) &&
        input.argmax_partial_values_device &&
        input.argmax_partial_indices_device &&
        input.argmax_partial_capacity >= 1;
    const bool use_fused_lm_head_argmax =
        use_compact_shard_argmax && rows.tokens().physicalRows() == 1;
    std::optional<LMHeadStage::FusedShardLocalArgmax> fused_shard_argmax;
    if (use_fused_lm_head_argmax)
    {
        fused_shard_argmax = LMHeadStage::FusedShardLocalArgmax{
            .pairs_output = single_gpu_compact_argmax ? output.logits : output.gathered_logits,
            .vocab_offset = single_gpu_compact_argmax ? 0 : (config_.tp_device_idx * config_.vocab_local),
            .argmax_partial_values_device = input.argmax_partial_values_device,
            .argmax_partial_indices_device = input.argmax_partial_indices_device,
            .argmax_partial_capacity = input.argmax_partial_capacity,
            .pairs_output_buffer_id = single_gpu_compact_argmax ? BufferId::MTP_LOGITS : BufferId::MTP_LOGITS_GATHERED,
            .pack_shard_top2_confidence = device.is_cuda() && !paged,
        };
    }
    const int serial_lm_width = serialEquivalentLMHeadPartitionWidth(
        globals.selection().terminal_layout == MTPTerminalLogitsLayout::VocabularyShardPerParticipant,
        globals.selection().mirrored_head ? FinalHeadPolicy::MirroredMTPFullVocabulary
                                         : FinalHeadPolicy::PrimaryFullVocabulary);
    const bool use_shadow_screen =
        use_fused_lm_head_argmax &&
        !rows.tokens().countOwner() &&
        (single_gpu_compact_argmax || (config_.tp_ctx && config_.tp_ctx->degree() > 1)) &&
        LMHeadStage::isPreparedWeightEligibleForShadowScreen(
            config_.lm_head_shadow_screen_policy,
            prepared_weight_store_,
            globals.head().prepared,
            serial_lm_width,
            nullptr);
    const auto draft_diet = resolveEffectiveMTPDraftDiet(config_.mtp_draft_diet);
    std::string logits_ready;
    bool terminal_allgather_fused = false;
    const int shadow_gather_offset_floats = static_cast<int>(
        NativeVocabularyAllGatherStage::shardArgmaxGatherOffsetFloats(rows.tokens().capacity()));
    bool fuse_rocm_pp_ag = false;
#ifdef HAVE_ROCM
    PeerPushBinding rocm_pp{};
    if (use_shadow_screen && !single_gpu_compact_argmax)
    {
        const auto *local_tp = dynamic_cast<const ILocalTPContext *>(config_.tp_ctx);
        if (device.is_rocm() &&
            local_tp &&
            local_tp->isLocal() &&
            local_tp->degree() == 4 &&
            local_tp->exportPeerPushBinding(config_.tp_device_idx, rocm_pp) &&
            rocm_pp.endpoints != nullptr &&
            rocm_pp.abort != nullptr &&
            rocm_pp.layout.participants == 4 &&
            rocm_pp.layout.blocks >= 1u &&
            rocm_pp.layout.bank_elements >= 2u &&
            rocm_pp.rank == config_.tp_device_idx &&
            shadow_gather_offset_floats >= 2)
        {
            fuse_rocm_pp_ag = true;
        }
    }
#endif
    if (use_shadow_screen && draft_diet.head_mode == MTPDraftHeadMode::ShortlistQ4Shadow)
    {
        auto phase_a = *fused_shard_argmax;
        phase_a.shadow_phase = LMHeadStage::ShadowScreenPhase::DraftShortlistScreenAndSeed;
        phase_a.draft_shortlist_prefix_cols = computeMTPDraftShardPrefixCols(
            phase_a.vocab_offset, globals.headRows(), draft_diet.shortlist_size);
        phase_a.draft_shortlist_min_extra = std::max(0, input.draft_shortlist_min_extra);
#ifdef HAVE_ROCM
        if (fuse_rocm_pp_ag)
        {
            phase_a.rocm_fused_peer_push_allgather = true;
            phase_a.rocm_peer_push_binding = rocm_pp;
            phase_a.rocm_fused_allgather_offset_floats = shadow_gather_offset_floats;
            terminal_allgather_fused = true;
        }
#endif
        logits_ready = Qwen4ExpPredictorBuilder::appendVocabulary(
            graph, *arena_, context, globals, *prepared_weight_store_, serial_lm_width,
            head_ready, phase_a, config_.lm_head_shadow_screen_policy);
    }
    else if (use_shadow_screen && draft_diet.head_mode == MTPDraftHeadMode::UnrefinedQ4Shadow)
    {
        auto phase_a = *fused_shard_argmax;
        phase_a.shadow_phase = LMHeadStage::ShadowScreenPhase::DraftScreenAndSeedUnrefined;
#ifdef HAVE_ROCM
        if (fuse_rocm_pp_ag)
        {
            phase_a.rocm_fused_peer_push_allgather = true;
            phase_a.rocm_peer_push_binding = rocm_pp;
            phase_a.rocm_fused_allgather_offset_floats = shadow_gather_offset_floats;
            terminal_allgather_fused = true;
        }
#endif
        logits_ready = Qwen4ExpPredictorBuilder::appendVocabulary(
            graph, *arena_, context, globals, *prepared_weight_store_, serial_lm_width,
            head_ready, phase_a, config_.lm_head_shadow_screen_policy);
    }
    else if (use_shadow_screen && single_gpu_compact_argmax)
    {
        auto single_phase = *fused_shard_argmax;
        single_phase.shadow_phase = LMHeadStage::ShadowScreenPhase::SingleStageFull;
        logits_ready = Qwen4ExpPredictorBuilder::appendVocabulary(
            graph, *arena_, context, globals, *prepared_weight_store_, serial_lm_width,
            head_ready, single_phase, config_.lm_head_shadow_screen_policy);
    }
    else if (use_shadow_screen)
    {
        const int gather_offset_floats = shadow_gather_offset_floats;
        auto phase_a = *fused_shard_argmax;
        phase_a.shadow_phase = LMHeadStage::ShadowScreenPhase::ScreenAndSeed;
#ifdef HAVE_ROCM
        if (fuse_rocm_pp_ag)
        {
            phase_a.rocm_fused_peer_push_allgather = true;
            phase_a.rocm_peer_push_binding = rocm_pp;
            phase_a.rocm_fused_allgather_offset_floats = gather_offset_floats;
        }
#endif
        phase_a.pack_shard_top2_confidence = false;
        const auto screen_ready = Qwen4ExpPredictorBuilder::appendVocabulary(
            graph, *arena_, context, globals, *prepared_weight_store_, serial_lm_width,
            head_ready, phase_a, config_.lm_head_shadow_screen_policy,
            context.prefix + "lm_head_shadow_screen");
        const auto seed_gathered = fuse_rocm_pp_ag
            ? screen_ready
            : addTerminalLogitsCollectiveToGraph(graph, screen_ready, {
                  .collective = collective, .local_logits = output.logits, .full_logits = output.gathered_logits,
                  .rows = rows.tokens(), .input_id = BufferId::MTP_LOGITS, .output_id = BufferId::MTP_LOGITS_GATHERED,
                  .device = device, .stage_name = context.prefix + "lm_head_shadow_seed_allgather",
                  .compact_shard_argmax = true});
        auto phase_b = *fused_shard_argmax;
        phase_b.shadow_phase = LMHeadStage::ShadowScreenPhase::CompactAndRefine;
        phase_b.shadow_seed_participants = config_.tp_ctx->degree();
        phase_b.shadow_gather_offset_floats = gather_offset_floats;
#ifdef HAVE_ROCM
        if (fuse_rocm_pp_ag)
        {
            phase_b.rocm_fused_peer_push_allgather = true;
            phase_b.rocm_peer_push_binding = rocm_pp;
            phase_b.rocm_fused_allgather_offset_floats = gather_offset_floats;
            terminal_allgather_fused = true;
        }
#endif
        logits_ready = Qwen4ExpPredictorBuilder::appendVocabulary(
            graph, *arena_, context, globals, *prepared_weight_store_, serial_lm_width,
            seed_gathered, phase_b, config_.lm_head_shadow_screen_policy);
    }
    else
    {
        std::optional<LMHeadStage::CPUShadowScreenConfig> cpu_shadow_cfg;
        const char *cpu_shadow_env = DebugEnv::envValue("LLAMINAR_CPU_MTP_LM_HEAD_SHADOW");
        const bool cpu_shadow_enabled = !cpu_shadow_env || !DebugEnv::isFalseyEnvValue(cpu_shadow_env);
        // The shortlist holds the prompt tokens of one request for the whole participant. A server
        // publishes none, and its depth policy and sampling laws read all logits.
        if (device.is_cpu() && !config_.paged_serving_state && input.seq_len == 1 && !rows.tokens().countOwner() &&
            globals.headRows() >= kLMHeadShadowMinVocabShard &&
            globals.head().prepared.has_value() &&
            prepared_weight_store_ &&
            prepared_weight_store_->contains(*globals.head().prepared) &&
            dynamic_cast<cpu::native_quantised::CPUNativeQuantisedGemmKernel *>(
                prepared_weight_store_->gemmKernel(*globals.head().prepared)) != nullptr &&
            cpu_shadow_enabled)
        {
            using ShadowMode = cpu::lm_head_shadow::CPULMHeadShadowMode;
            ShadowMode smode = ShadowMode::ShortlistQ4Shadow;
            int shortlist_size = cpu::lm_head_shadow::kDefaultCPUMTPDraftShortlistSize;
            if (config_.mtp_draft_diet.has_value())
            {
                if (draft_diet.head_mode == MTPDraftHeadMode::ShortlistQ4Shadow)
                {
                    smode = ShadowMode::ShortlistQ4Shadow;
                    shortlist_size = draft_diet.shortlist_size;
                }
                else if (draft_diet.head_mode == MTPDraftHeadMode::UnrefinedQ4Shadow)
                {
                    smode = ShadowMode::UnrefinedQ4Shadow;
                }
                else
                {
                    smode = ShadowMode::ExactCertified;
                }
            }
            const int vocab_offset =
                (collective != MTPTerminalLogitsCollective::None && config_.tp_ctx && config_.tp_ctx->degree() > 1)
                    ? (config_.tp_device_idx * config_.vocab_local)
                    : 0;
            LMHeadStage::CPUShadowScreenConfig cfg{};
            cfg.mode = static_cast<std::uint8_t>(smode);
            cfg.vocab_offset = vocab_offset;
            cfg.full_vocab = config_.vocab_size;
            cfg.refine_top_k = (smode == ShadowMode::ExactCertified) ? 64 : 8;
            if (collective != MTPTerminalLogitsCollective::None && output.gathered_logits &&
                config_.tp_ctx && config_.tp_ctx->degree() > 1)
            {
                cfg.gathered_logits = output.gathered_logits;
                cfg.gathered_logits_buffer_id = BufferId::MTP_LOGITS_GATHERED;
                cfg.tp_ctx = config_.tp_ctx;
                terminal_allgather_fused = true;
            }
            if (smode == ShadowMode::ShortlistQ4Shadow)
            {
                cfg.prefix_cols = computeMTPDraftShardPrefixCols(vocab_offset, globals.headRows(), shortlist_size);
                // Populate static offline special tokens so even before dynamic prompt shortlist
                // publication, EOS/BOS/special tokens are guaranteed screened on every rank.
                std::vector<std::int32_t> special_tokens;
                if (model_ctx_)
                {
                    const auto &gguf = model_ctx_->concreteLoader().getModel();
                    if (const auto it = gguf.metadata.find("tokenizer.ggml.token_type"); it != gguf.metadata.end())
                    {
                        try
                        {
                            const auto types = it->second.asInt64Array();
                            for (size_t id = 0; id < types.size(); ++id)
                            {
                                if (types[id] != 1)
                                    special_tokens.push_back(static_cast<std::int32_t>(id));
                            }
                        }
                        catch (const std::exception &) {}
                    }
                    for (const char *key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.bos_token_id",
                                            "tokenizer.ggml.padding_token_id"})
                    {
                        if (const auto it = gguf.metadata.find(key); it != gguf.metadata.end())
                        {
                            try
                            {
                                const uint64_t v = it->second.asUInt64Checked();
                                if (v < static_cast<uint64_t>(std::numeric_limits<std::int32_t>::max()))
                                    special_tokens.push_back(static_cast<std::int32_t>(v));
                            }
                            catch (const std::exception &) {}
                        }
                    }
                }
                const auto fallback_plan = buildMTPDraftShardShortlist(
                    vocab_offset, globals.headRows(), shortlist_size,
                    special_tokens, {}, kLMHeadDraftShortlistMaxExtraCols);
                cfg.fallback_extra_cols = fallback_plan.extra_local_cols;
            }
            cpu_shadow_cfg = std::move(cfg);
        }
        logits_ready = Qwen4ExpPredictorBuilder::appendVocabulary(
            graph, *arena_, context, globals, *prepared_weight_store_, serial_lm_width,
            head_ready, std::move(fused_shard_argmax), config_.lm_head_shadow_screen_policy,
            {}, std::move(cpu_shadow_cfg));
    }
    std::string terminal_dep = logits_ready;
    if (use_compact_shard_argmax && !use_fused_lm_head_argmax)
    {
        const std::string shard_stage_name = context.prefix + "lm_head_shard_argmax";
        ShardLocalArgmaxStage::Params shard_params;
        shard_params.device_id = device;
        shard_params.local_logits = output.logits;
        shard_params.pairs_output = output.gathered_logits;
        shard_params.rows = rows.tokens();
        shard_params.local_vocabulary = config_.vocab_local;
        shard_params.vocab_offset = config_.tp_device_idx * config_.vocab_local;
        shard_params.argmax_partial_values_device = input.argmax_partial_values_device;
        shard_params.argmax_partial_indices_device = input.argmax_partial_indices_device;
        shard_params.argmax_partial_capacity = input.argmax_partial_capacity;
        shard_params.input_id = BufferId::MTP_LOGITS;
        shard_params.output_id = BufferId::MTP_LOGITS_GATHERED;
        shard_params.stage_name = shard_stage_name;
        graph.addNode(shard_stage_name,
                      std::make_unique<ShardLocalArgmaxStage>(std::move(shard_params)),
                      device);
        graph.addDependency(shard_stage_name, terminal_dep);
        terminal_dep = shard_stage_name;
    }
    const auto terminal = terminal_allgather_fused
        ? terminal_dep
        : addTerminalLogitsCollectiveToGraph(graph, terminal_dep, {
              .collective = collective, .local_logits = output.logits, .full_logits = output.gathered_logits,
              .rows = rows.tokens(), .input_id = BufferId::MTP_LOGITS, .output_id = BufferId::MTP_LOGITS_GATHERED,
              .device = device, .stage_name = context.prefix + "lm_head_allgather",
              .compact_shard_argmax = use_compact_shard_argmax,
              .compact_shard_argmax_top2 = use_fused_lm_head_argmax && device.is_cuda()});
    sealInferenceTransactionGraph(graph, terminal);
    Qwen4ExpPredictorBuilder::declareNativeCaptureWave(graph, context, invocation, terminal);
#ifdef HAVE_CUDA
    if (!paged && device.is_cuda() &&
        ((!config_.tp_ctx || config_.tp_ctx->degree() == 1) ||
         (config_.moe.routed_expert_plan &&
          (hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan) ||
           hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan) ||
           lowered_mapped_ffn))))
        graph.setExecutableMemoryClass(GPUGraphExecutableClass::BoundedFlatHelper);
#endif
    return graph;
}
} // namespace llaminar2
