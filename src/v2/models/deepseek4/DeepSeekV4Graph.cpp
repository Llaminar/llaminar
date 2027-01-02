/**
 * @file DeepSeekV4Graph.cpp
 * @brief Bind DeepSeek-V4 model operands to participant-local graph stages.
 *
 * Attention dataflow for layer l (rows M, all buffers arena-owned):
 *   NORMALIZED = HCRead(trunk)                                      [M, d]
 *   DSV4_QR    = RMS(NORMALIZED . q_a) * q_a_norm                   [M, q_rank]
 *   DSV4_Q     = RoPE_tail(RMS_head(DSV4_QR . q_b))                 [M, H*hd]
 *   K_PROJ     = QAT_fp8(RoPE_tail(RMS(NORMALIZED . kv) * kv_norm)) [M, hd]
 *   ratio>0:  pool <- QAT-packed gated pooling of completed blocks, reading
 *             this chunk's projections from scratch and earlier positions
 *             from the FP32 compressor state; then state <- last 2*ratio rows
 *   ratio==4: indexer q = QAT_fp4(Hadamard(RoPE(qr . idx_q))), weights and its
 *             own compressor (MXFP4 pool) -> top-k compressed blocks
 *   DSV4_ATTN  = inverse-RoPE(sink softmax attention over window + compressed),
 *                window keys from K_PROJ (this chunk) or the packed raw ring
 *   raw ring  <- packed last `window` rows of K_PROJ (after attention)
 *   DSV4_OA    = grouped wo_a(DSV4_ATTN);  ATTN_PROJ = DSV4_OA . wo_b
 *   trunk      = HCWrite(trunk, ATTN_PROJ)
 * The canonical KV cache owns only the sequence frontier (its DeepSeek-V4
 * layers are model_state layers); on GPU the terminal layer advances it once.
 * Ordering: every consumer depends on its producers' node names. Persistent
 * window/state banks are read before they are overwritten (raw_store after
 * attention, comp_store after comp_pool), and wo_b waits for every bank writer
 * so the next layer cannot reuse the chunk scratch they read. A separately
 * admitted CPU verifier instead borrows those committed banks for reading and
 * orders disjoint tentative producers before it returns.
 */
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/serving/CPUServingStateBank.h"
#include "DeepSeekV4Graph.h"
#include "models/deepseek4/DeepSeekV4ServingRows.h"
#include "models/deepseek4/DeepSeekV4ServingSeats.h"
#include "DeepSeekV4Hyperconnection.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4GridVisitBinding.h"
#include "DeepSeekV4PrefillWirePolicy.h"
#include "DeepSeekV4Schema.h"
#include "DeepSeekV4ResidentRoots.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "execution/prefix_cache/PrefixCacheFingerprint.h"
#include "loaders/DeepSeekV4SharedFP8WeightRole.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "DeepSeekV4DSparkCPUTargetCapture.h"
#include "DeepSeekV4DSparkCPUAcceptedState.h"
#include "DeepSeekV4DSparkCommittedContextGraph.h"
#include "DeepSeekV4NextNCPUGraph.h"
#include "DeepSeekV4NextNCUDAGraph.h"
#include "kernels/deepseek4/DeepSeekV4DSparkGenerationDecision.h"
#include "loaders/ModelContext.h"
#include "execution/local_execution/graph/DeviceRequestQueryBinding.h"
#include "DeepSeekV4VerifierAttentionGraph.h"
#include "DeepSeekV4VerifierBankPublicationStage.h"
#include "DeepSeekV4VerifierUndoStage.h"
#include "DeepSeekV4AuxiliaryState.h"
#include "DeepSeekV4Config.h"
#include <span>
#include <vector>
#include "DeepSeekV4ImagePreprocess.h"
#include "DeepSeekV4RouterDeclaration.h"
#include "DeepSeekV4IngressIdentity.h"
#include "../../collective/ILocalTPContext.h"
#include "../../execution/compute_stages/stages/deepseek4/DeepSeekV4CompressedStatePublication.h"
#include "../../execution/compute_stages/stages/deepseek4/DeepSeekV4DecodeOutputLowering.h"
#include "../../execution/compute_stages/stages/deepseek4/DeepSeekV4DecodeIngressLowering.h"
#include "../../execution/compute_stages/stages/deepseek4/DeepSeekV4ROCmLowering.h"
#include "../../execution/compute_stages/stages/deepseek4/DeepSeekV4PostAttentionLowering.h"
#include "../../execution/compute_stages/stages/deepseek4/DeepSeekV4NativeAttentionLowering.h"
#include "DeepSeekV4ResidentAdmission.h"
#include "DeepSeekV4TensorParallelGeometry.h"
#include "DeepSeekV4DenseCUDADomain.h"
#ifdef HAVE_CUDA
#include "kernels/cuda/deepseek4/CUDADeepSeekV4NativeAttention.h"
#include "DeepSeekV4OutputSplitPlan.h"
#include "DeepSeekV4DecodePreSum.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.h"
#endif
#include "../../execution/compute_stages/ComputeStageFactory.h"
#include "../../execution/compute_stages/stages/MoEIntermediateShardPipeline.h"
#include "../../execution/moe/CpuRoutedExpertStorageCache.h"
#include "../../execution/local_execution/graph/GraphResolver.h"
#include "../../execution/prefix_cache/PrefixCacheFingerprint.h"
#include "../../memory/BufferArena.h"
#include "../../backends/ExplicitGPUStream.h"
#include "../../kernels/IHybridKVCache.h"
#include "../../kernels/KernelFactory.h"
#include "../../transfer/TransferEngine.h"
#include "../../tensors/Tensors.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
namespace
{
class DeepSeekV4HashPrefetchStage final : public IComputeStage
{
public:
    DeepSeekV4HashPrefetchStage(
        DeviceId device,
        std::shared_ptr<CpuRoutedExpertStorageCache> cache,
        const int *token_ids,
        int seq_len)
        : IComputeStage(device), cache_(std::move(cache)), token_ids_(token_ids), seq_len_(seq_len)
    {
    }

    bool execute(IDeviceContext * /*ctx*/) override
    {
        if (cache_ && token_ids_ && seq_len_ > 0)
        {
            const std::span<const std::int32_t> tok_span(
                reinterpret_cast<const std::int32_t *>(token_ids_),
                static_cast<std::size_t>(seq_len_));
            if (seq_len_ > 16)
            {
                cache_->setActiveStepTokens(tok_span, CpuRoutedExpertAccessPhase::Prefill);
            }
            cache_->prefetchHashRoutedLayers(tok_span);
        }
        return true;
    }

    CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override
    {
        return device().is_cpu() ? CPURetainedTeamMode::MasterSingle : CPURetainedTeamMode::None;
    }

    ComputeStageType type() const override { return ComputeStageType::DEEPSEEK_V4_ROUTE; }

    std::string name() const override { return "dsv4_hash_expert_prefetch"; }

    bool supportsBackend(ComputeBackendType backend) const override
    {
        return backend == ComputeBackendType::CPU;
    }

protected:
    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo info;
        info.addScalarInt("seq_len", seq_len_);
        return info;
    }

private:
    std::shared_ptr<CpuRoutedExpertStorageCache> cache_;
    const int *token_ids_ = nullptr;
    int seq_len_ = 0;
};
} // namespace
#ifdef HAVE_CUDA
namespace
{
/** @return The chunk's own rows, also where the stages behind the last attention already count fewer. */
std::optional<deepseek4::ExactPrefillIngressRows> chunkRows(const ForwardInput &input, DeviceId device, const std::int32_t *positions)
{
    if (!input.device_prefill_chunk && !input.serving_piece_rows_device) return std::nullopt;
    return deepseek4::ExactPrefillIngressRows::from(&input, device,
        {input.seq_len, NativeIntInput{device, prefillRowsOwner(input), 1}}, positions);
}
}
#endif

MoERoutedModelPolicy DeepSeekV4Graph::makeMoEPolicy()
{
    MoERoutedModelPolicy policy;
    policy.architecture_name = "deepseek4";
    policy.declares_resident_local_whole_experts = [this](DeviceId device) {
        return declaresResidentLocalWholeExperts(device);
    };
    policy.hosted_dispatch_family_topology = [this](DeviceId device) {
        return hostedDispatchFamilyTopology(device);
    };
    policy.hosted_dispatch_topology_for_forward = [this](DeviceId device) {
        return hostedDispatchTopologyForForward(device);
    };
    policy.configure_router = [this](MoERoutingStage::Params &route, int layer_idx, const LayerWeights &layer) {
        deepseek4::bindRouterDeclaration(route, *core_.config().deepseek_v4, layer_idx, layer,
            core_.modelForwardInput(), !deepseek4::graphAdmitsPromptImages(core_.config()));
        const auto recorded = layer_frontiers_.find(layer_idx);
        if (recorded != layer_frontiers_.end() && recorded->second.terminal_row && route.scoring_token_ids)
            route.scoring_token_ids = recorded->second.terminalCount() + 1; // The token moves with its row.
        if (route.device_id.is_cpu() && core_.config().moe.cpu_expert_storage_cache &&
            core_.config().moe.cpu_expert_storage_cache->managesLayer(layer_idx))
        {
            auto &cache = *core_.config().moe.cpu_expert_storage_cache;
            if (core_.config().deepseek_v4->layer(layer_idx).hashRouted && layer.deepseek_v4.hash_table)
            {
                cache.registerHashRoutedLayer(
                    layer_idx,
                    static_cast<const std::int32_t *>(layer.deepseek_v4.hash_table->raw_data()),
                    static_cast<int>(layer.deepseek_v4.hash_table->rows()),
                    route.top_k);
            }
            else if (layer.moe_gate)
            {
                cache.registerScoreRoutedLayer(
                    layer_idx,
                    layer.moe_gate,
                    layer.deepseek_v4.router_bias,
                    route.top_k,
                    /*use_sigmoid=*/true);
            }
        }
    };
    policy.routed_swiglu_activation = [this](int layer_idx) {
        return core_.config().deepseek_v4->layer(layer_idx).routedSwiGLU;
    };
    policy.shared_swiglu_activation = [this](int layer_idx) {
        return core_.config().deepseek_v4->layer(layer_idx).sharedSwiGLU;
    };
    policy.allow_ungated_shared_expert = true;
    policy.supports_compact_endpointless_intermediate_shard = true;
    policy.projection_ownership = [this] { return graphProjectionOwnership(core_.config()); };
    policy.on_mapped_post_producer = [this](int layer_idx, MappedPostProducer role, const std::string &node) {
        auto &layer = layer_frontiers_[layer_idx];
        switch (role)
        {
        case MappedPostProducer::LocalFragments: layer.local_fragments_node = node; break;
        case MappedPostProducer::SharedPartial: layer.shared_partial_node = node; break;
        case MappedPostProducer::OrderedReturn: layer.ordered_return_node = node; break;
        case MappedPostProducer::Combine: layer.combine_node = node; break;
        }
    };
    policy.prefill_return_wire = deepseek4::kPrefillReturnWire;
    policy.add_ffn_residual_block_read = [this](
        ComputeGraph &graph, const std::string &prefix, ActivationBuffers &buffers,
        int layer_idx, int rows, DeviceId device) -> ResidualBlockReadHandle {
        layer_frontiers_[layer_idx].ffn_prefix = prefix;
        auto read = std::make_shared<DeepSeekV4BlockRead>(
            addDeepSeekV4BlockRead(core_, graph, prefix, buffers, layer_idx, rows, device,
                                   DeepSeekV4ResidualBlock::FeedForward));
        std::string terminal = read->terminal();
        return ResidualBlockReadHandle{
            .terminal_node = std::move(terminal),
            .write_block = [this, read = std::move(read)](
                ComputeGraph &g, ActivationBuffers &bufs, const std::string &dependency) mutable {
                return addDeepSeekV4BlockWrite(core_, g, std::move(*read), bufs, dependency);
            },
        };
    };
    policy.on_ffn_sum_node = [this](int layer_idx, const std::string &ffn_sum_node) {
        layer_frontiers_[layer_idx].ffn_sum_node = ffn_sum_node;
    };
    return policy;
}

ParticipantForwardHooks DeepSeekV4Graph::makeForwardHooks()
{
    ParticipantForwardHooks hooks;
    hooks.owner = this;
    hooks.build_attention = [this](
        const LayerWeights &layer, ActivationBuffers &buffers, int layer_idx, int seq_len, int batch_size,
        IKVCache *kv_cache, const int *position_ids, DeviceId device,
        const std::vector<int> *sequence_lengths, const void *position_ids_device,
        const int32_t *sequence_lengths_device) {
        return buildAttentionGraph(layer, buffers, layer_idx, seq_len, batch_size, kv_cache,
            position_ids, device, sequence_lengths, position_ids_device, sequence_lengths_device);
    };
    hooks.build_ffn = [this](
        const LayerWeights &layer, ActivationBuffers &buffers, int layer_idx, int seq_len, int batch_size,
        DeviceId device, void *device_state_publication_stream,
        const int32_t *sequence_lengths_device, const int32_t *absolute_position_ids_device) {
        return buildFFNGraph(layer, buffers, layer_idx, seq_len, batch_size, device,
            device_state_publication_stream, sequence_lengths_device, absolute_position_ids_device);
    };
    hooks.embedding_destination = [this](TensorBase * /*ordinary_trunk*/) {
        auto *tensor = core_.buffers().layer_buffers.get(BufferId::QFN_EMBEDDING_ROWS);
        if (!tensor)
            throw std::invalid_argument("DeepSeek-V4 vocabulary lookup requires QFN_EMBEDDING_ROWS");
        return tensor;
    };
    hooks.embedding_buffer_id = []() { return BufferId::QFN_EMBEDDING_ROWS; };
    hooks.add_embedding_trunk_expansion = [this](
        ComputeGraph &graph, TensorBase *embedding, TensorBase *trunk,
        const std::string &dependency, int rows, DeviceId device) {
        std::optional<PromptEmbeddingBank> prefill_images;
        if (auto bank = promptEmbeddingBank())
        {
            if (core_.modelForwardInput().execution_phase == ForwardExecutionPhase::Prefill)
                prefill_images = std::move(bank);
        }
        std::string terminal = addDeepSeekV4EmbeddingTrunkExpansion(
            core_, graph, embedding, trunk, dependency, rows, device, std::move(prefill_images));
        if (device.is_cpu() && core_.config().moe.cpu_expert_storage_cache &&
            core_.config().moe.cpu_expert_storage_cache->geometry().policy().exactPrefetchEnabled() &&
            core_.modelForwardInput().token_ids != nullptr && rows > 0)
        {
            auto &cache = *core_.config().moe.cpu_expert_storage_cache;
            if (core_.weightBindings().get_layer_weights)
            {
                const int first_layer = core_.config().pp_layer_offset;
                const int end_layer = first_layer + core_.config().n_layers;
                const int top_k = std::max(1, core_.config().moe.top_k);
                for (int l = first_layer; l < end_layer; ++l)
                {
                    if (!cache.managesLayer(l))
                        continue;
                    const auto lw = core_.weightBindings().get_layer_weights(l);
                    if (core_.config().deepseek_v4->layer(l).hashRouted)
                    {
                        if (TensorBase *ht = legacyTensor(lw.deepseek_v4.hash_table))
                        {
                            cache.registerHashRoutedLayer(
                                l,
                                static_cast<const std::int32_t *>(ht->raw_data()),
                                static_cast<int>(ht->rows()),
                                top_k);
                        }
                    }
                    else if (TensorBase *gate = legacyTensor(lw.moe_gate))
                    {
                        cache.registerScoreRoutedLayer(
                            l, gate, legacyTensor(lw.deepseek_v4.router_bias), top_k, /*use_sigmoid=*/true);
                    }
                }
            }
            const std::string prefetch_node = "dsv4_hash_expert_prefetch";
            graph.addNode(
                prefetch_node,
                std::make_unique<DeepSeekV4HashPrefetchStage>(
                    device,
                    core_.config().moe.cpu_expert_storage_cache,
                    core_.modelForwardInput().token_ids,
                    rows),
                device);
            graph.addDependency(prefetch_node, terminal);
            terminal = prefetch_node;
        }
        return terminal;
    };
    hooks.add_final_norm = [this](
        ComputeGraph &graph, TensorBase *hidden, TensorBase *normalized_out,
        const std::string &prev_node, int total_tokens, DeviceId device,
        BufferId input_buffer_id, const int32_t * /*sequence_lengths_device*/) {
        return addDeepSeekV4HeadRead(core_, graph, hidden, normalized_out, prev_node,
                                     total_tokens, device, input_buffer_id);
    };
    hooks.add_terminal_head_input = [this](
        ComputeGraph &graph, const ForwardInput &input, const std::string &upstream, DeviceId device) {
        const int last_layer = core_.config().pp_layer_offset + core_.config().n_layers - 1;
        // Names survive graph composition; handles into the original layer
        // graph do not. Only the actual query reader can release its storage.
        const auto it = layer_frontiers_.find(last_layer);
        const auto last_attn_retire = it == layer_frontiers_.end() ? std::string{} : it->second.attention_node;
        auto head = addDeepSeekV4TerminalHeadInput(core_, graph, input, upstream, device, last_attn_retire);
#ifdef HAVE_CUDA
        if (device.is_cuda() && hasDenseAttentionTP() && executableForwardSubmissionIntent(input.graph_submission_intent))
        {
            // Preserve the typed live-row authority even for a one-row prefill tail.
            const GraphComposer composer(graph);
            if (core_.config().deepseek_v4_verifier)
            {
                if (it == layer_frontiers_.end())
                    throw std::invalid_argument("DeepSeek-V4 verifier head lost its original dense TP layer");
                const auto &fold = it->second.combine_node;
                const auto verifierRows = input.sequence_lengths_device
                    ? DeviceRowRange::deviceCounted(input.seq_len, input.sequence_lengths_device)
                    : DeviceRowRange::fullyActive(input.seq_len);
                deepseek4::lowerTerminalHeadIngress(graph, device, verifierRows,
                    composer.ref(upstream), fold.empty() ? GraphNodeRef{} : composer.ref(fold),
                    composer.ref(kDeepSeekV4HeadNorm),
                    layerTape(last_layer, input.sequence_lengths_device ? &verifierRows : nullptr));
                return head;
            }
            const auto stageRows = core_.modelExtensionRows(input.seq_len, device);
            const auto *positions = static_cast<const std::int32_t *>(input.position_ids_device);
            auto prefill = chunkRows(input, device, positions);
            const auto decode = deepseek4::ExactDecodeRow::from(&input, device, stageRows, positions);
            if (prefill && it != layer_frontiers_.end() && it->second.terminal_row)
                prefill->rows = DeviceRowRange::deviceCounted(prefill->rows.physicalRows(), it->second.terminalCount());
            if ((!prefill && !decode) || it == layer_frontiers_.end())
                throw std::invalid_argument("DeepSeek-V4 terminal head lost its original dense TP layer");
            const auto &combine = it->second.combine_node;
            deepseek4::lowerTerminalHeadIngress(graph, device, prefill ? prefill->rows : DeviceRowRange::fullyActive(1),
                composer.ref(upstream), combine.empty() ? GraphNodeRef{} : composer.ref(combine), composer.ref(kDeepSeekV4HeadNorm),
                prefill ? layerTape(last_layer, &prefill->rows) : std::nullopt);
        }
#endif
        return head;
    };
    hooks.add_standalone_lm_head_norm = [this](
        ComputeGraph &graph, TensorBase *hidden_states, TensorBase * /*norm_gamma*/,
        int total_tokens, DeviceId device) {
        TensorBase *head_rows = core_.buffers().layer_buffers.normalized;
        addDeepSeekV4HeadRead(core_, graph, hidden_states, head_rows, {}, total_tokens,
                              device, BufferId::HIDDEN_STATE);
        return std::make_pair(head_rows, BufferId::NORMALIZED);
    };
    hooks.post_layer_composition = [this](
        ComputeGraph &graph, const ParticipantLayerComposition &composition) {
        postLayerComposition(graph, composition);
    };
    hooks.maybe_add_embedding_diagnostic_checkpoints = [this](
        ComputeGraph &graph, TensorBase *source, BufferId source_buffer_id,
        const std::string &dependency, int total_tokens, DeviceId device) {
        return moe_.maybeAddEmbeddingDiagnosticCheckpoints(
            graph, source, source_buffer_id, dependency, total_tokens, device);
    };
    hooks.maybe_add_final_norm_diagnostic_checkpoint = [this](
        ComputeGraph &graph, const std::string &boundary, TensorBase *source,
        BufferId source_buffer_id, const std::string &dependency,
        int total_tokens, DeviceId device, const int32_t *sequence_lengths_device) {
        return moe_.maybeAddFinalNormDiagnosticCheckpoint(
            graph, boundary, source, source_buffer_id, dependency, total_tokens, device, sequence_lengths_device);
    };
    hooks.force_decode_equivalent_verifier_lm_head =
        core_.config().default_device.is_cuda() && core_.config().deepseek_v4_verifier;
    return hooks;
}

std::optional<MoEOverlayHostedDispatchTopology>
DeepSeekV4Graph::hostedDispatchFamilyTopology(DeviceId device) const
{
    const auto &cfg = core_.config();
    if (!cfg.deepseek_v4 || !device.is_cuda() ||
        !cfg.moe.routed_expert_plan || !cfg.moe.overlay_mpi_ctx)
        return std::nullopt;
    const auto request = deepseek4::OrdinaryResidentRequest::from(cfg.max_request_count, cfg.mtp);
    if (!request) return std::nullopt;
    auto topology = request->hostedTopology(*cfg.moe.routed_expert_plan, cfg.moe.overlay_mpi_ctx->rank(),
        cfg.moe.overlay_mpi_ctx->world_size(),
        debugEnv().moe_expert_overlay.dense_transfer ? MoEExpertTransferMode::DenseFullSequence
                                                     : MoEExpertTransferMode::SparseTokenRows);
    if (topology && topology->source != device) return std::nullopt;
    return topology;
}

std::optional<MoEOverlayHostedDispatchTopology>
DeepSeekV4Graph::hostedDispatchTopologyForForward(DeviceId device) const
{
    const auto &cfg = core_.config();
    if (!cfg.deepseek_v4 || !device.is_cuda() || !core_.activeForwardInputConstruction())
        return std::nullopt;
    const auto request = deepseek4::OrdinaryResidentRequest::from(cfg.max_request_count, cfg.mtp);
    if (!request || !request->admits(core_.modelForwardInput())) return std::nullopt;
    return hostedDispatchFamilyTopology(device);
}

void DeepSeekV4Graph::setModelContext(std::shared_ptr<IModelContext> model_ctx)
{
    if (moe_.hasBoundProjectionArena() && core_.modelContext() != model_ctx)
        throw std::logic_error("Cannot replace the source identity of a bound projection graph");
    core_.setModelContext(std::move(model_ctx));
    moe_.bindProjectionArena();
}

DeepSeekV4Graph::DeepSeekV4Graph(const GraphConfig &config, std::shared_ptr<IMPIContext> mpi)
    : core_(config, std::move(mpi)), moe_(core_, makeMoEPolicy())
{
    if (!core_.config().deepseek_v4)
        throw std::invalid_argument("DeepSeek-V4 graph requires an authenticated deepseek4 GGUF configuration");
    // ROCm runs one resident participant. Sharded attention, hosted experts and
    // drafters still belong to CUDA and are rejected before any graph is built.
    if (core_.config().default_device.is_rocm() && (hasDenseAttentionTP() || core_.config().deepseek_v4_verifier ||
            core_.config().moe.routed_expert_plan))
        throw std::invalid_argument("DeepSeek V4: ROCm implements one resident device only");
    // The original directory has already resolved the arithmetic family.
    // Freeze it on the CUDA owner before any graph or prefix identity is
    // built; host execution keeps its ordinary original-weight arithmetic.
    if (!core_.config().default_device.is_cuda()) core_.mutableConfig().deepseek4_head_mix_arithmetic=PrefillProjectionArithmetic::Ordinary;
    else if (core_.config().deepseek4_head_mix_arithmetic==PrefillProjectionArithmetic::Ordinary)
        throw std::invalid_argument("DeepSeek-V4 CUDA graph lacks its original terminal HC arithmetic family");
    if (const auto &verifier = core_.config().deepseek_v4_verifier)
    {
        if (!(core_.config().default_device.is_cpu() || core_.config().default_device.is_cuda()) || verifier->geometry().device != core_.config().default_device ||
            !core_.config().grouped_mtp_verifier || !core_.config().compute_all_position_logits ||
            core_.config().attention_state_owner != AttentionStateOwner::ModelBanks || core_.config().live_mtp_request_batch_condition ||
            (core_.config().tp_ctx && !(core_.config().default_device.is_cuda() && core_.config().tp_ctx->isLocal() && hasDenseAttentionTP())) ||
            core_.config().pp_layer_offset != 0 || !core_.config().pp_contexts.empty() ||
            core_.config().n_layers != core_.config().deepseek_v4->layers() ||
            verifier->bankLayout().contextLimit() != core_.config().max_seq_len ||
            verifier->bankLayout().rawWindow() != core_.config().deepseek_v4->window())
            throw std::invalid_argument("DeepSeek-V4 verifier requires one whole target or one local CUDA tensor-parallel target with exact grouped logits");
    }
}

#ifdef HAVE_CUDA
namespace {
/** @brief Narrow only a producer-owned physical image, never generic FP32 reductions. */
void bindPackedSum(TPAllreduceStage &sum, const DeviceRowRange &rows)
{
    auto params = sum.params();
    if (!params.live_rows || params.live_rows->rows().captureIdentity() != rows.captureIdentity() ||
        params.precision != "fp32" || params.tensor_buffer_id != BufferId::ATTN_PROJ)
        throw std::invalid_argument("DeepSeek-V4 resident sum lost its original counted projection bank");
    params.live_rows = params.live_rows->packedBF16Sum();
    params.precision = "bf16";
    sum.setParams(params);
}
}
#endif

GraphSchema DeepSeekV4Graph::getSchema() const
{
    DeepSeekV4SchemaFactory factory;
    auto schema = factory.createSchema();
    if (const auto *projection = moe_.projectionArena())
        projection->replaceWholeExpertSchema(schema);
    if (const auto *fragments = moe_.intermediateShardArena())
        fragments->bindSchema(schema);
    applyDeepSeekV4BufferLayout(schema, deepseek4::graphPromptImageLayout(core_.config()),
        coreAttentionActivationLayout(core_.config().attention_state_owner, core_.config().default_device));
    bindDeepSeekV4ResidentRoots(schema, graphProjectionOwnership(core_.config()));
    return schema;
}

/** Authenticate the same projection inventory as getSchema(), including absence of retired roots. */
bool DeepSeekV4Graph::validateCoreActivationRoots(const std::function<bool(BufferId)> &has_root) const
{
    const auto &cfg = core_.config();
    const auto attention = coreAttentionActivationLayout(cfg.attention_state_owner, cfg.default_device);
    return has_root(BufferId::HIDDEN_STATE) && has_root(BufferId::LOGITS) && has_root(BufferId::NORMALIZED) &&
        hasExactCoreAttentionActivationRoots(attention, has_root) && has_root(BufferId::K_PROJ) &&
        has_root(BufferId::V_PROJ) && has_root(BufferId::ATTN_PROJ) &&
        hasExactProjectionRoots(graphProjectionOwnership(cfg), has_root);
}

sampling_math::DeviceGenerationForwardFailurePolicy DeepSeekV4Graph::deviceGenerationForwardFailurePolicy() const
{
    using Policy = sampling_math::DeviceGenerationForwardFailurePolicy;
    return deepseek4::observesDenseGrids(config()) ? Policy::PreserveUntilRequestReset : Policy::ResetAtResponseAdmission;
}

bool DeepSeekV4Graph::hasDenseAttentionTP() const
{
    return core_.config().tp_config && core_.config().tp_config->worldSize() > 1;
}

DeepSeekV4AttentionShard DeepSeekV4Graph::attentionShard(DeviceId device) const
{
    const auto model = DeepSeekV4MemoryGeometry::fromConfig(*core_.config().deepseek_v4);
    if (!hasDenseAttentionTP())
        return DeepSeekV4TensorParallelGeometry::partition(model, 1).shard(0);
    const auto &assignment = core_.config().tp_config->forRank(core_.config().local_rank);
    if (assignment.device != device || assignment.head_count != core_.config().local_n_heads ||
        assignment.kv_head_count != core_.config().local_n_kv_heads)
        throw std::invalid_argument("DeepSeek-V4 graph differs from its retained TP participant");
    const auto partition = DeepSeekV4TensorParallelGeometry::partition(model, core_.config().tp_config->worldSize());
    return partition.shardForAssignment(assignment);
}

GraphResolverConfig DeepSeekV4Graph::getResolverConfig(int seq_len) const
{
    auto resolver = core_.getResolverConfig(seq_len);
    moe_.applyMoEResolverConfig(resolver, seq_len);
    const int first_layer = core_.config().pp_layer_offset;
    const int last_layer = first_layer + core_.config().n_layers - 1;
    const auto model = DeepSeekV4MemoryGeometry::fromConfig(*core_.config().deepseek_v4)
        .slice(first_layer, last_layer)
        .withIndexerStorage(deepseek4::indexerStorage(countedRoutedArithmetic()));
    const int rows = std::max(resolver.seq_len, core_.config().max_activation_rows);
    applyDeepSeekV4BufferGeometry(resolver, model, rows,
        deepSeekV4BankContext(core_.config().paged_serving_state, core_.config().max_seq_len),
        attentionShard(core_.config().default_device));
    applyDeepSeekV4RequestContext(resolver, model, rows, core_.config().max_seq_len);
    // The persistent attention banks are written by participant-local device
    // stages. CPU participants still own ordinary host storage for them.
    for (const auto id : {BufferId::DSV4_RAW_RING, BufferId::DSV4_COMP_POOL, BufferId::DSV4_IDX_POOL,
                          BufferId::DSV4_COMP_RING_KV, BufferId::DSV4_COMP_RING_SCORE,
                          BufferId::DSV4_IDX_RING_KV, BufferId::DSV4_IDX_RING_SCORE})
        resolver.gpu_root_storage.emplace(id, BufferDescriptor::StoragePolicy::DeviceOnly);
    // Image request producers publish directly to the participant bank/map
    // from explicit staging or the rooted device encoder, not host mirrors.
    for (const auto id : {BufferId::DSV4_IMAGE_BANK, BufferId::DSV4_IMAGE_ROW_MAP})
        resolver.gpu_root_storage.emplace(id, BufferDescriptor::StoragePolicy::DeviceOnly);
    // All model-declared scratch is produced by the graph, including embedding output rows.
    for (const auto &entry : deepSeekV4BufferDeclarations())
        if (entry.spec.semantic == BufferSemantic::Scratch)
            resolver.gpu_root_storage.emplace(entry.id, BufferDescriptor::StoragePolicy::DeviceOnly);
    // Inherited attention slots have the same local producers: HC read,
    // raw KV projection, and the attention output projection before TP sum.
    for (const auto id : {BufferId::NORMALIZED, BufferId::K_PROJ, BufferId::ATTN_PROJ})
        resolver.gpu_root_storage.emplace(id, BufferDescriptor::StoragePolicy::DeviceOnly);
    // The local residual trunk is produced by device embedding/HC or the
    // ordered pipeline ingress, never by a host mirror of this GPU root.
    resolver.gpu_root_storage.emplace(BufferId::HIDDEN_STATE, BufferDescriptor::StoragePolicy::DeviceOnly);
    // Terminal row selection writes these compact device operands for the
    // head. Neither the sampler nor HTTP observes their host storage.
    for (const auto id : {BufferId::LM_HEAD_INPUT_ROW, BufferId::LM_HEAD_INPUT_ROWS})
        resolver.gpu_root_storage.emplace(id, BufferDescriptor::StoragePolicy::DeviceOnly);
    // Router selections are device-written inputs to the dispatch packer. The
    // CPU tier receives its own published packet, not these canonical roots.
    for (const auto id : {BufferId::MOE_EXPERT_INDICES, BufferId::MOE_EXPERT_WEIGHTS})
        resolver.gpu_root_storage.emplace(id, BufferDescriptor::StoragePolicy::DeviceOnly);
    // Shared-expert scratch and ordered routed/shared fold outputs belong to
    // the local graph participant, not to the CPU expert transport storage.
    for (const auto id : {BufferId::MOE_GATE_SCRATCH, BufferId::MOE_UP_SCRATCH,
                          BufferId::MOE_COMBINED_OUTPUT, BufferId::MOE_SHARED_EXPERT_OUTPUT})
        resolver.gpu_root_storage.emplace(id, BufferDescriptor::StoragePolicy::DeviceOnly);
    return resolver;
}

void DeepSeekV4Graph::setArena(BufferArena *arena)
{
    if ((std::holds_alternative<CaptureManifest>(cpu_capture_) || cuda_prefill_tape_ ||
         std::holds_alternative<CPUPairedDefinitionRetired>(cpu_capture_)) && arena != core_.arena())
        throw std::invalid_argument("DeepSeek-V4 paired HC tape cannot rebind the admitted arena");
    core_.setArena(arena);
    for (const auto &entry : deepSeekV4BufferDeclarations())
    {
        core_.mutableBuffers().layer_buffers.extensions.erase(entry.id);
        if (arena)
            if (auto *view = dynamic_cast<TensorBase *>(arena->getTensor(entry.id)))
                core_.mutableBuffers().layer_buffers.extensions.emplace(entry.id, view);
    }
}

void DeepSeekV4Graph::sealCPUTargetCapture(CaptureManifest manifest)
{
    if (!std::holds_alternative<std::monostate>(cpu_capture_) || !manifest || !core_.arena() || !core_.arena()->isAllocated() ||
        !core_.config().default_device.is_cpu() || core_.config().tp_ctx || core_.config().pp_layer_offset != 0 || !core_.config().pp_contexts.empty() ||
        !core_.modelContext() || core_.modelContext()->concreteLoader().drafterManifest() != manifest.get() ||
        core_.modelContext()->concreteLoader().predictorMaterialization() != SharedPredictorMaterialization::Active ||
        manifest->hidden() != core_.config().deepseek_v4->hidden() || manifest->targetLayers().back() >= core_.config().deepseek_v4->layers())
        throw std::invalid_argument("DeepSeek-V4 CPU HC tape requires its original admitted active pair before forward construction");
    constexpr auto role = BufferId::DSPARK_CONTEXT_CAPTURE;
    auto *root = dynamic_cast<TensorBase *>(core_.arena()->getTensor(role));
    if (!root || root->transferStorageOwner() != root || root->home_device() != core_.config().default_device ||
        root->native_type() != TensorType::FP32 || root->shape() !=
            std::vector<std::size_t>{static_cast<std::size_t>(manifest->captureRows()), static_cast<std::size_t>(manifest->captureWidth())})
        throw std::invalid_argument("DeepSeek-V4 CPU HC tape lacks its admitted FP32 root");
    core_.mutableBuffers().layer_buffers.extensions.insert_or_assign(role, root);
    cpu_capture_.emplace<CaptureManifest>(std::move(manifest));
}

void DeepSeekV4Graph::sealCPUPairedPrefill(std::shared_ptr<const deepseek4::DeepSeekV4PreparedDrafter> sidecar)
{
    if (!sidecar || !core_.arena() || !core_.arena()->isAllocated() || core_.config().deepseek_v4_verifier ||
        core_.config().default_device != sidecar->device() || core_.config().max_seq_len > sidecar->manifest().contextLimit())
        throw std::invalid_argument("DeepSeek-V4 CPU paired prefill requires its original admitted ordinary target");
    for (const auto &entry : deepseek4::makeCPUPairedContextWorkspace(sidecar->manifest(), sidecar->device()))
    {
        const auto *root = dynamic_cast<const TensorBase *>(core_.arena()->getTensor(entry.id));
        const auto type = entry.descriptor.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32;
        if (!root || root->home_device() != sidecar->device() || root->transferStorageOwner() != root || !root->raw_data() ||
            root->native_type() != type || root->shape() != entry.descriptor.shape)
            throw std::invalid_argument("DeepSeek-V4 CPU paired prefill lacks its exact prepared context root");
    }
    const auto *embedding = core_.weightBindings().embedding_table;
    if (sidecar->manifest().method() == DrafterMethod::LearnedNextN && (!embedding || !embedding->tensor))
        throw std::invalid_argument("DeepSeek-V4 NextN prefill needs the target's token embedding");
    sealCPUTargetCapture(CaptureManifest(sidecar, &sidecar->manifest()));
    cpu_prefill_sidecar_ = std::move(sidecar);
}

GraphArenaStorageEntry DeepSeekV4Graph::declareCUDAPrefillHCTape(
    const deepseek4::DeepSeekV4DrafterManifest &manifest, DeviceId device)
{
    const auto window = static_cast<std::size_t>(manifest.window());
    const auto width = static_cast<std::size_t>(manifest.captureWidth());
    if (!device.is_valid() || !device.is_cuda() || !width || !window ||
        window > std::numeric_limits<std::size_t>::max() / sizeof(float) / width)
        throw std::invalid_argument("DeepSeek-V4 native prefill HC tape needs its original CUDA window and feature width");
    constexpr auto role = BufferId::DSPARK_CONTEXT_CAPTURE;
    return {role, {.name = bufferIdName(role), .role = BufferRole::INOUT, .shape = {window, width},
        .tensor_type = BufferTensorType::FP32, .device = device}};
}

void DeepSeekV4Graph::sealCUDAPrefillHCTape(std::shared_ptr<const deepseek4::DeepSeekV4PreparedDrafter> sidecar)
{
#ifdef HAVE_CUDA
    if (!sidecar || cuda_prefill_tape_ || !std::holds_alternative<std::monostate>(cpu_capture_) || !core_.arena() || !core_.arena()->isAllocated() ||
        !core_.config().deepseek_v4 || !core_.config().default_device.is_cuda() || sidecar->device() != core_.config().default_device ||
        (hasDenseAttentionTP() ? !core_.config().tp_ctx || !core_.config().tp_ctx->isLocal()
                               : core_.config().tp_ctx || core_.config().moe.routed_expert_plan || core_.config().moe.owner_participant_count > 1) ||
        core_.config().pp_layer_offset != 0 || !core_.config().pp_contexts.empty() || core_.config().n_layers != core_.config().deepseek_v4->layers() || !core_.modelContext() ||
        core_.modelContext()->concreteLoader().drafterManifest() != &sidecar->manifest() ||
        core_.modelContext()->concreteLoader().predictorMaterialization() != SharedPredictorMaterialization::Active ||
        sidecar->manifest().hidden() != core_.config().deepseek_v4->hidden() ||
        core_.config().max_seq_len > sidecar->manifest().contextLimit() ||
        sidecar->manifest().targetLayers().back() >= core_.config().n_layers)
        throw std::invalid_argument("DeepSeek-V4 native prefill HC tape needs its original admitted pair before forward construction");
    if (sidecar->manifest().method() == DrafterMethod::LearnedNextN)
    {
        cuda_prefill_tape_ = std::move(sidecar);
        return;
    }
    const auto preparation = core_.modelContext()->nativeContextPreparation();
    const auto decl = declareCUDAPrefillHCTape(sidecar->manifest(), sidecar->device());
    const auto *root = dynamic_cast<const TensorBase *>(core_.arena()->getTensor(decl.id));
    if (!preparation || !core_.arena()->usesPhysicalMemoryAuthority(*preparation->memory()) || !root || root->is_view() ||
        root->transferStorageOwner() != root || root->home_device() != sidecar->device() ||
        root->native_type() != TensorType::FP32 || root->shape() != decl.descriptor.shape ||
        root->size_bytes() != decl.descriptor.sizeBytes())
        throw std::invalid_argument("DeepSeek-V4 native prefill HC tape lacks its original PMA-backed physical arena root");
    TransferEngine::instance().requireGPUActivationRoot(*root, *preparation->memory(), sidecar->device());
    cuda_prefill_tape_ = std::move(sidecar);
#else
    (void)sidecar;
    throw std::invalid_argument("DeepSeek-V4 native prefill HC tape requires the CUDA backend");
#endif
}

bool DeepSeekV4Graph::capturesCUDATape() const noexcept
{
    return cuda_prefill_tape_ && cuda_prefill_tape_->manifest().method() == DrafterMethod::DSparkBlock;
}

void DeepSeekV4Graph::retireCPUPairedPrefill() noexcept
{
    if (!cpu_prefill_sidecar_) return;
    cpu_prefill_sidecar_.reset();
    cpu_capture_.emplace<CPUPairedDefinitionRetired>();
}

void DeepSeekV4Graph::requireOriginalCUDAPrefillTapeInput(const ForwardInput &input) const
{
    if (input.execution_role != ForwardExecutionRole::MainInference || input.device != core_.config().default_device ||
        !input.device_state_publication_stream || !input.kv_cache || !devicePrefillChunkOwnsInput(input))
        throw std::invalid_argument("DeepSeek-V4 native prefill HC tape requires its original counted CUDA ticket");
    const auto request = DeviceRequestQueryBinding::fromArena(*core_.arena(), input.device);
    const auto &chunk = *input.device_prefill_chunk;
    using B = BufferId;
    const auto ingress = [&](B role, int words) {
        const auto tensor = core_.arena()->getSharedTensor(role);
        if (!tensor || tensor->is_view() || tensor->transferStorageOwner() != tensor.get() ||
            tensor->native_type() != TensorType::INT32 || tensor->current_device() != input.device ||
            tensor->size_bytes() / sizeof(std::int32_t) < static_cast<std::size_t>(words) || !tensor->gpu_data_ptr())
            throw std::invalid_argument("DeepSeek-V4 native prefill HC tape lacks the original chunk arena storage");
        return static_cast<const std::int32_t *>(tensor->gpu_data_ptr());
    };
    const auto *const geometry = ingress(B::PREFILL_CHUNK_GEOMETRY, 2);
    if (chunk.backend != getBackendFor(input.device) || chunk.request_token_ids_device != request.tokens() ||
        chunk.request_position_ids_device != request.positions() || chunk.request_total_rows_device != request.lengths() ||
        chunk.request_row_capacity != request.rowCapacity() ||
        chunk.cached_tokens_device != input.kv_cache->deviceSequenceCachedTokenCountPtr() ||
        chunk.chunk_token_ids_device != ingress(B::PREFILL_CHUNK_TOKEN_IDS, chunk.bucket_seq_len) ||
        chunk.chunk_position_ids_device != ingress(B::PREFILL_CHUNK_POSITION_IDS, chunk.bucket_seq_len) ||
        chunk.chunk_real_rows_device != geometry || chunk.chunk_row_stride_device != geometry + 1)
        throw std::invalid_argument("DeepSeek-V4 native prefill HC tape rejects a substituted request, count or cache frontier");
}

std::vector<GraphArenaStorageEntry> DeepSeekV4Graph::declareCUDAExactVerifierActivations(
    const DeepSeekV4Config &model, const deepseek4::DeepSeekV4VerifierWorkspace &pending, int localHeads, int members)
{
    const auto &geometry = pending.geometry();
    const auto device = geometry.device;
    if (!device.is_cuda() || geometry.maxRows <= 0 ||
        geometry.heads != localHeads || localHeads <= 0 || localHeads > model.heads() || geometry.headDim != model.headDim() ||
        pending.bankLayout().layers() != static_cast<std::size_t>(model.layers()) || members < 1 || model.vocab() % members)
        throw std::invalid_argument("DeepSeek-V4 exact CUDA verifier activation quote does not match the target");
    const auto rows = static_cast<std::size_t>(geometry.maxRows);
    std::vector<GraphArenaStorageEntry> roots(pending.entries().begin(), pending.entries().end());
    for (auto [id, columns] : {std::pair{BufferId::MOE_EXPERT_INDICES, model.expertsUsed()},
                             std::pair{BufferId::MOE_EXPERT_WEIGHTS, model.expertsUsed()},
                             std::pair{BufferId::MOE_COMBINED_OUTPUT, model.hidden()},
                             std::pair{BufferId::MOE_SHARED_EXPERT_OUTPUT, model.hidden()}})
        roots.push_back({id, {.name = bufferIdName(id), .role = BufferRole::SCRATCH,
            .shape = {rows, static_cast<std::size_t>(columns)}, .tensor_type = BufferTensorType::FP32, .device = device}});
    roots.push_back({BufferId::ALL_POSITION_LOGITS, {.name = "verifier_logits", .role = BufferRole::OUTPUT,
        .shape = {rows, static_cast<std::size_t>(model.vocab())}, .tensor_type = BufferTensorType::FP32, .device = device}});
    if (members > 1)
        roots.push_back({BufferId::ALL_POSITION_LOGITS_LOCAL, {.name = "verifier_logits_local", .role = BufferRole::SCRATCH,
            .shape = {rows, static_cast<std::size_t>(model.vocab() / members)}, .tensor_type = BufferTensorType::FP32, .device = device}});
    for (auto id : {BufferId::MTP_VERIFIER_INPUT_TOKENS, BufferId::MTP_VERIFIER_POSITION_IDS})
        roots.push_back({id, {.name = bufferIdName(id), .role = BufferRole::INPUT,
            .shape = {1u, rows}, .tensor_type = BufferTensorType::INT32, .device = device}});
    roots.push_back({BufferId::DSPARK_VERIFY_ACCEPTED_COUNTS, {.name = "dspark_accepted_counts", .role = BufferRole::INOUT,
        .shape = {1u, 2u}, .tensor_type = BufferTensorType::INT32, .device = device}});
    constexpr auto receiptWords = (sizeof(deepseek4::DSparkGenerationDecision) + sizeof(std::int32_t) - 1) / sizeof(std::int32_t);
    roots.push_back({BufferId::DSPARK_VERIFY_DECISION_RECEIPT, {.name = "dspark_decision_receipt", .role = BufferRole::INOUT,
        .shape = {1u, receiptWords}, .tensor_type = BufferTensorType::INT32, .device = device}});
    // One partial per admitted row is sufficient for the strided reduction. The
    // exact child supplies its own width; this declaration does not launch work.
    for (auto [id, type] : {std::pair{BufferId::DSPARK_VERIFY_GREEDY_IDS, BufferTensorType::INT32},
                            std::pair{BufferId::DSPARK_VERIFY_GREEDY_VALUES, BufferTensorType::FP32}})
        roots.push_back({id, {.name = bufferIdName(id), .role = BufferRole::SCRATCH,
            .shape = {2u, rows}, .tensor_type = type, .device = device}});
    return roots;
}

std::unique_ptr<DeepSeekV4Graph> DeepSeekV4Graph::makeCUDAExactVerifier(
    BufferArena &arena, std::shared_ptr<const deepseek4::DeepSeekV4VerifierWorkspace> pending)
{
    const auto device = core_.config().default_device;
    if (!device.is_cuda() || !core_.arena() || !core_.modelContext() || !core_.preparedWeightStore() ||
        core_.config().deepseek_v4_verifier || !pending || pending->geometry().device != device ||
        pending->bankLayout().contextLimit() != core_.config().max_seq_len)
        throw std::invalid_argument("DeepSeek-V4 exact CUDA verifier requires its original prepared target and matching layout");
    auto grouped = core_.config();
    grouped.grouped_mtp_verifier = true;
    grouped.compute_all_position_logits = true;
    grouped.deepseek_v4_verifier = std::move(pending);
    grouped.deepseek_v4_serving_rows = nullptr;
    // With the whole head every member reads the complete vocabulary matrix, a gigabyte in BF16, for the same logits. Each member projects the shard that
    // it holds anyway, and the gather puts the rows together: decision and sampling read the same complete logits as before.
    grouped.verifier_head_column_parallel = hasDenseAttentionTP();
    if (grouped.verifier_head_column_parallel)
    {
        const auto *const shard = core_.weightBindings().lm_head;
        const auto *const weights = shard ? shard->tensor : nullptr;
        if (!grouped.lm_head_column_parallel || !grouped.hasNativeLocalVocabularyGather() || !weights ||
            weights->rows() != static_cast<std::size_t>(grouped.vocab_local) || grouped.vocab_local * grouped.tp_ctx->degree() != grouped.vocab_size)
            throw std::invalid_argument("DeepSeek-V4 exact CUDA verifier requires equal vocabulary shards and the native local gather of its members");
    }
    auto builder = std::make_unique<DeepSeekV4Graph>(grouped, core_.mpiContext());
    builder->setModelContext(core_.modelContext());
    builder->setWeightBindings(core_.weightBindings());
    builder->moe_.borrowPlacementRuntime(moe_);
    if (hasDenseAttentionTP())
    {
        // Each member has the whole dense weights beside its shards, and reads the target's own expert placement.
        builder->setDecodeReplicatedDenseWeightBindings(core_.decodeReplicatedDenseWeightBindings());
    }
    builder->setPreparedWeightStore(core_.preparedWeightStore());
    builder->setArena(&arena);
    auto bindings = core_.buffers();
    const auto root = [&](BufferId id) {
        auto *tensor = dynamic_cast<TensorBase *>(arena.getTensor(id));
        if (!tensor || tensor->home_device() != device || tensor->transferStorageOwner() != tensor ||
            tensor->native_type() != TensorType::FP32 || !tensor->gpu_data_ptr())
            throw std::invalid_argument(std::string("DeepSeek-V4 exact CUDA verifier lost its admitted FP32 root ") + bufferIdName(id));
        return tensor;
    };
    bindings.logits = root(BufferId::ALL_POSITION_LOGITS);
    if (grouped.verifier_head_column_parallel) bindings.logits_local = root(BufferId::ALL_POSITION_LOGITS_LOCAL);
    for (auto id : {BufferId::MOE_EXPERT_INDICES, BufferId::MOE_EXPERT_WEIGHTS,
                    BufferId::MOE_COMBINED_OUTPUT, BufferId::MOE_SHARED_EXPERT_OUTPUT})
        bindings.layer_buffers.extensions.insert_or_assign(id, root(id));
    builder->setBuffers(bindings);
    if (cuda_prefill_tape_)
    {
        constexpr auto id = BufferId::DSPARK_CONTEXT_CAPTURE;
        if (arena.getTensor(id) != core_.arena()->getTensor(id))
            throw std::invalid_argument("DeepSeek-V4 verifier must borrow the original target HC tape root");
        builder->sealCUDAPrefillHCTape(cuda_prefill_tape_);
    }
    return builder;
}

const std::int32_t *DeepSeekV4Graph::cudaAcceptedCounts() const
{
    const auto device = core_.config().default_device;
    if (!device.is_cuda() || !core_.arena() || !core_.config().deepseek_v4_verifier)
        throw std::invalid_argument("DeepSeek-V4 accepted CUDA bank leaf requires its exact verifier builder");
    const auto *root = dynamic_cast<const TensorBase *>(core_.arena()->getTensor(BufferId::DSPARK_VERIFY_ACCEPTED_COUNTS));
    if (!root || root->transferStorageOwner() != root || root->home_device() != device ||
        root->current_device() != device || root->native_type() != TensorType::INT32 ||
        root->size_bytes() != 2 * sizeof(std::int32_t) || !root->gpu_data_ptr())
        throw std::invalid_argument("DeepSeek-V4 accepted CUDA bank leaf lost its admitted count root");
    return static_cast<const std::int32_t *>(root->gpu_data_ptr());
}

void DeepSeekV4Graph::enqueueCUDAAcceptedFrontier(IKVCache &cache, void *stream) const
{
    (void)ExplicitGPUStream(stream);
    const auto *counts = cudaAcceptedCounts();
    const auto *state = dynamic_cast<const DeepSeekV4AuxiliaryState *>(cache.auxiliaryState());
    if (!state || &state->cache() != &cache || state->device() != core_.config().default_device ||
        !cache.deviceSequenceCachedTokenCountPtr())
        throw std::invalid_argument("DeepSeek-V4 accepted frontier requires its original CUDA cache");
    if (!cache.advanceRecurrentSequenceState(core_.config().n_layers - 1, 1, counts + 1,
            core_.config().deepseek_v4_verifier->geometry().maxRows, stream))
        throw std::runtime_error("DeepSeek-V4 cache rejected its accepted CUDA frontier");
}

ComputeGraph DeepSeekV4Graph::buildCUDAAcceptedBankLeaf(const IKVCache &cache) const
{
    const auto *counts = cudaAcceptedCounts();
    const auto device = core_.config().default_device;
    const deepseek4::DeepSeekV4VerifierBankReceipt receipt{device, cache.deviceSequenceCachedTokenCountPtr(), counts, counts + 1};
    // Rows that ran as decode rows have written the committed banks already: the edge restores what the uncommitted ones replaced.
    std::unique_ptr<IComputeStage> stage;
    if (verifierDecodeRows())
    {
        if (!verifier_undo_) throw std::logic_error("DeepSeek-V4 accepted bank leaf was built before the verifier family that reports its layers");
        stage = deepseek4::makeDeepSeekV4VerifierUndoStage(*core_.arena(), *core_.config().deepseek_v4_verifier, verifier_undo_, receipt);
    }
    else stage = deepseek4::DeepSeekV4VerifierBankPublicationStage::fromOriginalCache(
        *core_.arena(), *core_.config().deepseek_v4_verifier, cache, receipt);
    ComputeGraph graph;
    const auto name = stage->name();
    graph.addNode(name, std::move(stage), device);
    graph.setTerminalNode(name);
    return graph;
}

std::vector<ComputeGraph> DeepSeekV4Graph::buildCUDAExactVerifierFamily(IKVCache &cache, void *stream)
{
    const auto &layout = core_.config().deepseek_v4_verifier;
    const auto device = core_.config().default_device;
    if (!device.is_cuda() || !layout || !core_.arena() || !stream)
        throw std::invalid_argument("DeepSeek-V4 exact CUDA verifier family requires its admitted builder and stream");
    const auto width = layout->geometry().maxRows;
    const auto inputRoot = [&](BufferId id) {
        auto *root = dynamic_cast<TensorBase *>(core_.arena()->getTensor(id));
        if (!root || root->home_device() != device || root->transferStorageOwner() != root ||
            root->native_type() != TensorType::INT32 ||
            root->size_bytes() != static_cast<std::size_t>(width) * sizeof(std::int32_t) || !root->gpu_data_ptr())
            throw std::invalid_argument(std::string("DeepSeek-V4 exact CUDA verifier lost its admitted row input ") + bufferIdName(id));
        return static_cast<const std::int32_t *>(root->gpu_data_ptr());
    };
    ForwardInput input;
    input.device = device;
    input.batch_size = 1;
    input.execution_phase = ForwardExecutionPhase::Decode;
    input.execution_role = ForwardExecutionRole::GroupedMTPVerifier;
    input.position_policy = ForwardPositionPolicy::ExplicitRows;
    input.kv_cache = &cache;
    input.device_state_publication_stream = stream;
    input.token_ids_device = inputRoot(BufferId::MTP_VERIFIER_INPUT_TOKENS);
    input.position_ids_device = inputRoot(BufferId::MTP_VERIFIER_POSITION_IDS);
    std::vector<ComputeGraph> family;
    family.reserve(width);
    for (int rows = 1; rows <= width; ++rows)
    {
        input.seq_len = rows;
        ForwardOutput output;
        family.push_back(buildForwardGraph(input, output));
    }
    return family;
}

deepseek4::PreAttentionSeats DeepSeekV4Graph::servingSeats(int layer) const
{
    auto geometry = DeepSeekV4MemoryGeometry::fromConfig(*core_.config().deepseek_v4)
        .withIndexerStorage(deepseek4::indexerStorage(countedRoutedArithmetic()));
    if (cuda_prefill_tape_)
    {
        const auto &m = cuda_prefill_tape_->manifest();
        const std::size_t ringBytes = m.method() == DrafterMethod::LearnedNextN
            ? m.contextLayout().ringBytes() : m.contextLayout().stageBytes();
        geometry = geometry.withDrafterRings(static_cast<uint32_t>(m.stages()), ringBytes);
    }
    return deepSeekV4ServingSeats(geometry, *serving_body_, layer);
}

ComputeGraph DeepSeekV4Graph::buildCUDAServingBody(const ForwardInput &input, ForwardOutput &output)
{
    const auto *body = input.paged_body ? &input.paged_body->binding() : nullptr;
    const bool piece = body && body->piece;
    if (const auto &memory = core_.config().deepseek_v4_serving_rows; body && !piece && memory)
    {
        if (!serving_rows_builder_) serving_rows_builder_ = makeCUDAExactVerifier(*core_.arena(), memory->workspace());
        return serving_rows_builder_->buildCUDAServingBody(input, output);
    }
    if (!body || !body->model || body->width < 1 || body->rows != input.batch_size * input.seq_len ||
        (piece ? (input.batch_size != 1 || body->width != 1) : input.seq_len != body->width) || input.kv_cache ||
        input.device_prefill_chunk || (piece ? core_.config().deepseek_v4_verifier != nullptr : (!verifierDecodeRows() && !core_.config().deepseek_v4_verifier)))
        throw std::invalid_argument("DeepSeek-V4 serves a piece of one prompt or tokens of each request, on the state of a session");
    struct Scope
    {
        const PagedBodyBinding *&at;
        Scope(const PagedBodyBinding *&at_, const PagedBodyBinding *body_) : at(at_) { at = body_; }
        ~Scope() { at = nullptr; }
    } scope(serving_body_, body);
    // The rest of the graph sees the rows of a grouped verifier. Only the attention state differs.
    ForwardInput rows = input;
    rows.batch_size = 1;
    rows.seq_len = rows.real_seq_len = body->rows;
    rows.bucket_seq_len = piece ? body->rows : 0;
    if (piece) rows.sequence_lengths_device = rows.serving_piece_rows_device = &body->piece->rows;
    else
    {
        rows.execution_role = ForwardExecutionRole::GroupedMTPVerifier;
        if (body->live_rows) rows.sequence_lengths_device = body->live_rows;
    }
    rows.position_offset = rows.token_offset = 0;
    rows.paged_body = nullptr;
    return buildForwardGraph(rows, output);
}

ComputeGraph DeepSeekV4Graph::buildForwardGraph(const ForwardInput &input, ForwardOutput &output)
{
    if (input.paged_body && input.paged_body->binding().model) return buildCUDAServingBody(input, output);
    if (std::holds_alternative<CPUPairedDefinitionRetired>(cpu_capture_))
        throw std::logic_error("DeepSeek-V4 CPU paired forward definition has retired");
    const bool grouped = input.execution_role == ForwardExecutionRole::GroupedMTPVerifier;
    const auto &verifier = core_.config().deepseek_v4_verifier;
    if (grouped != static_cast<bool>(verifier))
        throw std::invalid_argument("DeepSeek-V4 grouped verifier requires its explicit exact target builder");
    if (verifier &&
        (input.execution_phase != ForwardExecutionPhase::Decode || input.batch_size != 1 ||
         input.seq_len <= 0 || input.seq_len > verifier->geometry().maxRows ||
         (input.bucket_seq_len > 0 && input.bucket_seq_len != input.seq_len) ||
         (input.real_seq_len > 0 && input.real_seq_len != input.seq_len) ||
         input.position_policy != ForwardPositionPolicy::ExplicitRows ||
         input.sequence_lengths ||
         (input.sequence_lengths_device && (!serving_body_ || input.sequence_lengths_device != serving_body_->live_rows)) ||
         input.device != verifier->geometry().device ||
         (input.device.is_cuda() ? (!input.token_ids_device || !input.position_ids_device || !input.device_state_publication_stream || input.token_ids || input.position_ids)
                                 : (!input.token_ids || !input.position_ids || input.device_state_publication_stream)) ||
         !input.kv_cache != static_cast<bool>(serving_body_) || input.rehydrate_prefix_runtime_on_device))
        throw std::invalid_argument("DeepSeek-V4 verifier forward needs exact explicit rows and its original committed cache");
    if (cuda_prefill_tape_ && !serving_body_ && input.execution_phase == ForwardExecutionPhase::Prefill &&
        input.graph_submission_intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration)
        requireOriginalCUDAPrefillTapeInput(input);
    const bool pairedPrefill = cpu_prefill_sidecar_ && input.execution_phase == ForwardExecutionPhase::Prefill;
    if (pairedPrefill &&
        (input.execution_role != ForwardExecutionRole::MainInference || input.batch_size != 1 ||
         input.device != core_.config().default_device || input.seq_len <= 0 || input.seq_len > core_.config().max_seq_len ||
         (input.real_seq_len > 0 && input.real_seq_len != input.seq_len) ||
         (input.bucket_seq_len > 0 && input.bucket_seq_len != input.seq_len) ||
         input.position_policy != ForwardPositionPolicy::ExplicitRows || !input.position_ids || input.position_ids_device ||
         input.sequence_lengths || input.sequence_lengths_device || input.device_state_publication_stream))
        throw std::invalid_argument("DeepSeek-V4 CPU paired prefill requires the original exact, unpadded host position rows");
    if (std::holds_alternative<std::monostate>(cpu_capture_)) cpu_capture_.emplace<UnpairedDefinitionStarted>();
    layer_frontiers_.clear();
    auto graph = core_.buildForwardGraph(input, output, makeForwardHooks());
    if (pairedPrefill)
    {
        // The normal terminal already depends on both selected HC producers.
        // Only the same source position suffix may enter the paired draft ring.
        using B = BufferId;
        const auto root = [&](B role) -> TensorBase & { return dynamic_cast<TensorBase &>(*core_.arena()->getTensor(role)); };
        if (cpu_prefill_sidecar_->manifest().method() == DrafterMethod::LearnedNextN)
        {
            deepseek4::appendNextNCPUPrefillSuffix(graph, cpu_prefill_sidecar_, *core_.arena(),
                *core_.weightBindings().embedding_table->tensor, input.token_ids, input.position_ids, input.seq_len);
            return graph;
        }
        deepseek4::appendDSparkCPUCommittedPrefillSuffix(graph, cpu_prefill_sidecar_, input.seq_len,
            {{root(B::DSPARK_CONTEXT_CAPTURE), B::DSPARK_CONTEXT_CAPTURE},
             {root(B::DSPARK_CONTEXT_PROJECTED), B::DSPARK_CONTEXT_PROJECTED},
             {root(B::DSPARK_CONTEXT_LATENT), B::DSPARK_CONTEXT_LATENT},
             NativeIntInput{input.device, input.position_ids, static_cast<std::size_t>(input.seq_len)},
             {root(B::DSPARK_RING), B::DSPARK_RING}});
    }
    return graph;
}


ComputeGraph DeepSeekV4Graph::buildFullForwardGraph(const ForwardInput &input, ForwardOutput &output)
{
    layer_frontiers_.clear();
    return core_.buildFullForwardGraph(input, output, makeForwardHooks());
}

ComputeGraph DeepSeekV4Graph::buildPartialForwardGraph(
    const ForwardInput &input, ForwardOutput &output,
    int first_layer, int last_layer, bool has_embedding, bool has_lm_head)
{
    layer_frontiers_.clear();
    return core_.buildPartialForwardGraph(
        input, output, first_layer, last_layer, has_embedding, has_lm_head, makeForwardHooks());
}

ComputeGraph DeepSeekV4Graph::buildUnifiedPipelineGraph(const ForwardInput &input, ForwardOutput &output)
{
    layer_frontiers_.clear();
    return core_.buildUnifiedPipelineGraph(input, output, makeForwardHooks());
}

ComputeGraph DeepSeekV4Graph::buildLayerGraph(const LayerContext &ctx)
{
    layer_frontiers_.erase(ctx.layer_idx);
    return core_.buildLayerGraph(ctx, makeForwardHooks());
}

void DeepSeekV4Graph::initializeCacheAuxiliaryState(IKVCache &cache, void *publicationStream)
{
    if (core_.config().deepseek_v4_verifier)
        throw std::logic_error("DeepSeek-V4 verifier borrows the ordinary cache; it cannot attach another state owner");
    const auto *hybrid = dynamic_cast<const IHybridKVCache *>(&cache);
    if (core_.config().attention_state_owner != AttentionStateOwner::ModelBanks || !hybrid ||
        hybrid->kvLayerCount() != 0 || hybrid->gdnLayerCount() != 0 || cache.n_layers() != core_.config().n_layers ||
        cache.first_layer_index() != core_.config().pp_layer_offset || cache.auxiliaryState())
        throw std::invalid_argument("DeepSeek-V4 requires its frontier-only cache of model_state layers");
    const DeviceId device = core_.config().default_device;
    const auto bank = promptEmbeddingBank();
    if (!device.is_gpu())
    {
        if (publicationStream)
            throw std::invalid_argument("DeepSeek-V4 CPU state banks have no GPU publication stream");
        // Host-owned vision map: every position keeps its token embedding
        // until a request admits image rows.
        if (bank)
            std::memset(bank->map->raw_mutable_data(), 0, bank->map->size_bytes());
        attachAuxiliaryState(cache, nullptr);
        return;
    }
    (void)ExplicitGPUStream(publicationStream);
    const auto kernels = llaminar::v2::kernels::KernelFactory::createDeepSeekV4(device);
    if (bank)
        for (TensorBase *root : {bank->rows, bank->map})
        {
            TransferEngine::prepareDeviceOutput(root, device, publicationStream);
            kernels->zeroBank(root->gpu_data_ptr(), root->size_bytes(), publicationStream);
            TransferEngine::publishDeviceWrite(root, device, publicationStream);
        }
    for (const BufferId role : {BufferId::DSV4_RAW_RING, BufferId::DSV4_COMP_RING_KV, BufferId::DSV4_COMP_RING_SCORE,
                                BufferId::DSV4_IDX_RING_KV, BufferId::DSV4_IDX_RING_SCORE})
    {
        auto *bank = core_.buffers().layer_buffers.get(role);
        if (!bank)
            throw std::invalid_argument(std::string("DeepSeek-V4 is missing admitted state bank ") + bufferIdName(role));
        TransferEngine::prepareDeviceOutput(bank, device, publicationStream);
        kernels->zeroBank(bank->gpu_data_ptr(), bank->size_bytes(), publicationStream);
        TransferEngine::publishDeviceWrite(bank, device, publicationStream);
    }
    // Append-only pools need no zeroing (frontiers hide unwritten rows), but
    // prefix restore writes them, so they must exist before attachment.
    for (const BufferId role : {BufferId::DSV4_COMP_POOL, BufferId::DSV4_IDX_POOL})
        if (auto *pool = core_.buffers().layer_buffers.get(role))
            TransferEngine::prepareDeviceOutput(pool, device, publicationStream);
    attachAuxiliaryState(cache, publicationStream);
}

void DeepSeekV4Graph::attachAuxiliaryState(IKVCache &cache, void *publicationStream) const
{
    const auto &m = *core_.config().deepseek_v4;
    const int first_layer = core_.config().pp_layer_offset;
    const int layer_count = core_.config().n_layers;
    const auto storage = deepseek4::indexerStorage(countedRoutedArithmetic());
    const auto layout = deepSeekV4StateLayout(m, 1, core_.config().max_seq_len, storage, first_layer);
    const auto root = [&](BufferId role) -> TensorBase * {
        auto *tensor = core_.buffers().layer_buffers.get(role);
        if (!tensor)
            throw std::invalid_argument(std::string("DeepSeek-V4 is missing admitted state bank ") + bufferIdName(role));
        return tensor;
    };
    using Owner = DeepSeekV4AuxiliaryState;
    const auto bank = [&](BufferId role, std::size_t wordsOrElements) {
        return Owner::Bank{root(role), role, wordsOrElements * sizeof(std::int32_t)};
    };
    // Memory admission derives the same extents from planning geometry
    // through deepSeekV4ArchiveGeometry(DeepSeekV4MemoryGeometry, ...).
    auto geometry = deepSeekV4ArchiveGeometry(m, core_.config().max_seq_len, storage, first_layer, layer_count);
    std::vector<Owner::Layer> layers;
    layers.reserve(static_cast<std::size_t>(layer_count));
    for (int local = 0; local < layer_count; ++local)
    {
        const int global_layer = first_layer + local;
        const int ratio = m.layer(global_layer).ratio;
        Owner::Layer entry;
        entry.layer = global_layer;
        entry.ring = bank(BufferId::DSV4_RAW_RING, layout.rawRingWordOffset(global_layer));
        if (ratio != 0)
        {
            const auto state = layout.compStateElementOffset(m, global_layer);
            entry.compKV = bank(BufferId::DSV4_COMP_RING_KV, state);
            entry.compScore = bank(BufferId::DSV4_COMP_RING_SCORE, state);
            entry.compPool = bank(BufferId::DSV4_COMP_POOL, layout.compPoolWordOffset(m, global_layer));
        }
        if (ratio == 4)
        {
            const auto state = layout.indexerStateElementOffset(m, global_layer);
            entry.idxKV = bank(BufferId::DSV4_IDX_RING_KV, state);
            entry.idxScore = bank(BufferId::DSV4_IDX_RING_SCORE, state);
            entry.idxPool = bank(BufferId::DSV4_IDX_POOL, layout.indexerPoolWordOffset(m, global_layer));
        }
        layers.push_back(entry);
    }
    cache.attachAuxiliaryState(std::make_unique<Owner>(Owner::Params{
        .cache = cache, .device = core_.config().default_device, .geometry = std::move(geometry),
        .layers = std::move(layers)}), publicationStream);
}

std::optional<IGraphBuilder::PromptEmbeddingBank> DeepSeekV4Graph::promptEmbeddingBank() const
{
    if (!deepseek4::graphAdmitsPromptImages(core_.config()))
        return std::nullopt;
    auto *rows = core_.buffers().layer_buffers.get(BufferId::DSV4_IMAGE_BANK);
    auto *map = core_.buffers().layer_buffers.get(BufferId::DSV4_IMAGE_ROW_MAP);
    if (!rows || !map)
        throw std::invalid_argument("DeepSeek-V4 vision checkpoint is missing its admitted image bank or row map");
    PromptEmbeddingBank bank{rows, map, core_.config().d_model, std::nullopt};
    if (!hasDenseAttentionTP())
        return bank;
    // Dense TP: the sealed publication names the original roster. Its first
    // member is the continuation GPU that owns the single tower; every member
    // receives the live rows through the same native LocalTP communicator
    // that carries the text collectives.
    const auto &tp = *core_.config().tp_config;
    auto *local = core_.config().tp_ctx && core_.config().tp_ctx->isLocal() ? static_cast<ILocalTPContext *>(core_.config().tp_ctx) : nullptr;
    if (!local || local->degree() != tp.worldSize() || core_.config().tp_device_idx < 0 ||
        core_.config().tp_device_idx >= tp.worldSize() || tp.forRank(core_.config().tp_device_idx).device != core_.config().default_device ||
        !core_.config().default_device.is_cuda())
        throw std::invalid_argument("DeepSeek-V4 TP prompt-image publication requires its original native CUDA roster");
    bank.peer = PromptEmbeddingPeerRoute{.context = local, .participant = core_.config().tp_device_idx,
        .participants = tp.worldSize(), .root = 0, .root_device = tp.forRank(0).device,
        .device = core_.config().default_device};
    return bank;
}

void DeepSeekV4Graph::appendPrefixCacheFingerprintMaterial(PrefixFingerprintMaterial &material) const
{
    moe_.appendPrefixCacheFingerprintMaterial(material);
    // Only the sealed TP image contract adds a field. Text TP and the
    // singleton are unchanged, so their published archives stay valid. The
    // projector itself is provenance of each image row hash, not of the
    // text-only prefix, so text archives remain shareable across projectors.
    if (hasDenseAttentionTP() && deepseek4::graphAdmitsPromptImages(core_.config()))
        material.topology.push_back({"dsv4.prompt_image_publication", "rooted_broadcast"});
    // The durable prefill-arithmetic identity is resolved from the same family
    // predicates and role rules the selector sites consume (no second table).
    // CPU participants emit nothing (byte-identical material); every CUDA
    // DeepSeek-V4 family carries its member values, so older keys miss.
    // core_.config().default_device is the orchestrator's own device:
    // InferenceRunnerFactory passes one per-participant device both to the
    // graph config (after overlay execution-device resolution) and to the
    // orchestrator's inference state, so the hosted lane's CUDA participant and
    // every TP participant resolve against their own device. The CPU hosted
    // participant is not CUDA and emits nothing.
    // Durable terminal payload identity: the terminal head mix is the op whose
    // arithmetic produces the archived FINAL_NORM/LM_HEAD row (via
    // hc_head_mixes). The graph owner froze the family contract in config
    // (never keyed on any single bucket M); hash it so RAM/SSD terminal
    // hidden/logits archived under a different contract are never restored.
    // Field order does not enter the runtime hash.
    if (core_.config().default_device.is_cuda())
        appendDeepSeekV4HeadMixArithmeticFingerprintField(material.runtime, core_.config().deepseek4_head_mix_arithmetic);
    if (core_.config().default_device.is_cuda() && core_.config().deepseek_v4)
    {
        // S3: the hook only gathers facts; the pure header function composes
        // the values (the same function the device-free tests call).
        const auto roster = deepSeekV4PrefillArithmeticRosterFacts();
        const auto family = core_.config().deepseek_v4_verifier ? deepseek4::CountedRoutedArithmetic::ExactQ8 : countedRoutedArithmetic();
        appendDeepSeekV4HCMixerFingerprintField(material.runtime, deepseek4::prefillHCMixerArithmetic(family));
        if (const auto values = deepseek4::deepSeekV4PrefillArithmeticFieldValues(roster))
            appendDeepSeekV4PrefillArithmeticFingerprintFields(material.runtime,
                (*values)[0], (*values)[1], (*values)[2], deepseek4::deepSeekV4PrefillRouterArithmeticFieldValue(roster),
                deepseek4::resolveSharedArithmetic(core_.config().default_device, "deepseek4", family));
        appendDeepSeekV4PrefillRoutedArithmeticFingerprintField(material.runtime, roster);
#ifdef HAVE_CUDA
        const bool splitIngress = std::any_of(roster.begin(), roster.end(), [](const auto &f) {
            return f.cuda && !f.base_ffn && f.row_authority == deepseek4::DeepSeekV4PrefillRowAuthority::CountedMainPrefill &&
                deepseek4::deepSeekV4SplitIngressSelected(deepseek4::deepSeekV4QueryPrefillPolicy(f.boundary),
                    f.sm_major, f.sm_minor);
        });
        if (splitIngress)
        {
            // Only general layers contribute a new identity field. Preserve
            // the published BF16/FP32 hot member's durable identity.
            deepseek4::IngressSources::appendPrefix(material.runtime, core_.config().deepseek_v4->layers(), [&](int layer) {
                const auto weights = core_.layerWeightBindingsForGraph(layer);
                deepseek4::IngressSources sources;
                visitDeepSeekV4HopperIngressSources(weights.deepseek_v4,core_.config().deepseek_v4->layer(layer).ratio,
                    [&](deepseek4::HopperIngressRole role,const WeightBinding *weight) {
                        if (!weight || !weight->tensor) throw std::invalid_argument("DeepSeek-V4 ingress identity lacks its original role");
                        sources.bind(role, weight->tensor->native_type());
                    });
                return sources;
            });
        }
        // Leave the published exact identity unchanged; never share FP8 prefixes with it.
        deepseek4::appendIndexerArithmeticFingerprint(material.runtime, deepseek4::prefillIndexerArithmetic(family));
        const auto qp = deepseek4::cuda::prefillDecodedKVArithmetic();
        if (qp == deepseek4::DecodedSparseQP::RoundedBF16)
        {
            bool hasCompressed = false;
            const auto &m = *core_.config().deepseek_v4;
            const int first_layer = core_.config().pp_layer_offset;
            const int end_layer = first_layer + core_.config().n_layers;
            for (int layer = first_layer; layer < end_layer && !hasCompressed; ++layer)
            {
                const auto ratio = m.layer(layer).ratio;
                hasCompressed = ratio == 4 || ratio == 128;
            }
            if (const auto sparse = deepseek4::deepSeekV4DecodedSparseQPFieldValue(roster, qp, hasCompressed))
                material.runtime.push_back({"deepseek4_prefill_sparse_arithmetic", *sparse});
        }
#endif
    }
}

deepseek4::CountedRoutedArithmetic DeepSeekV4Graph::countedRoutedArithmetic() const
{
    const auto resolved = core_.config().deepseek_v4_routed_prefill_arithmetic;
    if (deepseek4::requiresGroupedRoutedPrefillWorkspace(resolved) &&
        (!hasDenseAttentionTP() || !core_.config().deepseek_v4 || !core_.config().deepseek_v4->groupedRoutedPrefillEncodings()))
        throw std::logic_error("DeepSeek-V4 grouped routed graph lost its admitted source or native TP owner");
    return resolved;
}

std::optional<deepseek4::IndexerStorage> DeepSeekV4Graph::verifierDecodeRows() const
{
    const auto &config = core_.config();
    if (!config.deepseek_v4_verifier || !config.default_device.is_cuda()) return std::nullopt;
    const bool family = deepseek4::requiresGroupedRoutedPrefillWorkspace(config.deepseek_v4_routed_prefill_arithmetic);
    if (family != config.deepseek_v4_verifier->geometry().decodeRows)
        throw std::logic_error("DeepSeek-V4 verifier memory was admitted for another arithmetic family than the graph runs");
    if (!family) return std::nullopt;
    return deepseek4::indexerStorage(countedRoutedArithmetic());
}

std::vector<deepseek4::DeepSeekV4PrefillFacts>
DeepSeekV4Graph::deepSeekV4PrefillArithmeticRosterFacts() const
{
    std::vector<deepseek4::DeepSeekV4PrefillFacts> roster;
#ifndef HAVE_CUDA
    return roster;
#else
    using deepseek4::PostAttentionBoundary;
    using deepseek4::DeepSeekV4PrefillFacts;
    using deepseek4::DeepSeekV4PrefillRowAuthority;
    const auto device = core_.config().default_device;
    if (!device.is_cuda())
        return roster;
    // Row authority per builder config: a verifier config names the
    // exact-verifier lane (Original members + the native verifier triplet); a
    // main MTP config keeps the counted main-lane family (MTP-ness and
    // verifier-ness are separately hashed by material.mtp). No
    // builder-config field identifies a draft-only config (see the header
    // note); draft lanes share the config-level family and are never claimed
    // counted (7.2 iv residual; 7.9 states NOT DETERMINED + consequence).
    const bool verifier_config = core_.config().deepseek_v4_verifier != nullptr;
    const auto boundary_opt = postAttentionBoundaryFamily(device);
    const bool base_ffn = !boundary_opt.has_value();
    const auto row_authority = verifier_config ? DeepSeekV4PrefillRowAuthority::ExactVerifier
                                               : DeepSeekV4PrefillRowAuthority::CountedMainPrefill;
    const auto fact_for = [&](DeviceId participant) {
        DeepSeekV4PrefillFacts facts;
        facts.cuda = true;
        const auto &hw = cudaHardwareMetadata().at(participant.ordinal);
        facts.sm_major = hw.sm_major;
        facts.sm_minor = hw.sm_minor;
        if (boundary_opt)
            facts.boundary = *boundary_opt;
        facts.base_ffn = base_ffn;
        facts.row_authority = row_authority;
        facts.routed_arithmetic = verifier_config ? deepseek4::CountedRoutedArithmetic::ExactQ8
                                                  : countedRoutedArithmetic();
        if (deepseek4::requiresGroupedRoutedPrefillWorkspace(facts.routed_arithmetic) &&
            !deepseek4::hasGroupedRoutedPost(deepseek4::deepSeekV4CountedRoutedPost(facts)))
            throw std::logic_error("DeepSeek-V4 grouped routed graph disagrees with Hopper TP admission");
        return facts;
    };
    if (!hasDenseAttentionTP())
    {
        roster.push_back(fact_for(device));
        return roster;
    }
    // Ordered roster (dense TP): forRank(0..world-1), symmetric on both
    // participants; the contract below is the ordered arithmetic contract.
    for (int rank = 0; rank < static_cast<int>(core_.config().tp_config->worldSize()); ++rank)
        roster.push_back(fact_for(core_.config().tp_config->forRank(rank).device));
    return roster;
#endif
}

deepseek4::ImageSentinelIds DeepSeekV4Graph::imageSentinelIds() const
{
    if (!deepseek4::graphAdmitsPromptImages(core_.config())) return {};
    return {deepseek4::kImageSentinelBase, deepseek4::kImageSentinelCount};
}

bool DeepSeekV4Graph::headReadsOneRow(int layer, DeviceId device) const
{
#ifdef HAVE_CUDA
    const auto &cfg = core_.config();
    const auto *input = core_.activeForwardInputConstruction();
    // A pipeline stage hands all rows on, a drafter reads the tape or the terminal trunk, and CPU experts have their own row ticket.
    if (!input || !device.is_cuda() || !core_.arena() || cfg.pp_layer_offset || cfg.n_layers != cfg.deepseek_v4->layers() ||
        layer + 1 != cfg.n_layers || !hasDenseAttentionTP() || cfg.compute_all_position_logits || cfg.grouped_mtp_verifier ||
        cfg.live_mtp_request_batch_condition || retainsMTPGraphCapacity(cfg.mtp) || capturesCUDATape() ||
        (cfg.moe.routed_expert_plan && deepseek4::MappedShardDomain::bind(*cfg.moe.routed_expert_plan).has_value()))
        return false;
    return prefillRowsOwner(*input) && input->execution_phase == ForwardExecutionPhase::Prefill && input->batch_size == 1 &&
        input->execution_role == ForwardExecutionRole::MainInference && input->seq_len > 1 && input->bucket_seq_len == input->seq_len &&
        executableForwardSubmissionIntent(input->graph_submission_intent);
#else
    (void)layer; (void)device;
    return false;
#endif
}

std::optional<IntInput> DeepSeekV4Graph::imageTokens(int rows, DeviceId device) const
{
    if (!deepseek4::graphAdmitsPromptImages(core_.config())) return std::nullopt;
    const auto &input = core_.modelForwardInput();
    const auto *tokens = device.is_gpu() ? static_cast<const std::int32_t *>(input.token_ids_device)
                                         : reinterpret_cast<const std::int32_t *>(input.token_ids);
    if (!tokens)
        throw std::invalid_argument("DeepSeek-V4 vision attention requires execution-device token ids");
    return IntInput(NativeIntInput{device, tokens, static_cast<std::size_t>(rows)});
}

DeepSeekV4StateLayout DeepSeekV4Graph::stateLayout() const
{
    const auto &m = *core_.config().deepseek_v4;
    const bool paged = core_.config().paged_serving_state;
    const int context = core_.config().max_seq_len;
    auto layout = deepSeekV4StateLayout(m, 1, deepSeekV4BankContext(paged, context),
        deepseek4::indexerStorage(countedRoutedArithmetic()), core_.config().pp_layer_offset);
    // The admitted score scratch fixes the bounded indexer pass height.
    const auto *scores = core_.buffers().layer_buffers.get(BufferId::DSV4_IDX_SCORES);
    if (!scores)
        throw std::invalid_argument("DeepSeek-V4 graph requires its admitted indexer score scratch");
    const auto blocks = static_cast<std::size_t>((context + 3) / 4);
    if (scores->numel() % blocks != 0)
        throw std::logic_error("DeepSeek-V4 indexer score scratch is not a whole number of pool rows");
    layout.indexerScoreRows = static_cast<int>(scores->numel() / blocks);
    if (paged && core_.config().default_device.is_gpu())
    {
        layout.csaBlocks = static_cast<int>(blocks);
        layout.hcaBlocks = (context + 127) / 128;
    }
    return layout;
}

void DeepSeekV4Graph::bindServingState(ComputeGraph &graph, int layer, const std::string &prefix) const
{
    const auto &input = core_.modelForwardInput();
    if (!input.serving_state)
        throw std::logic_error("A DeepSeek-V4 serving graph needs the state of its requests");
    const auto at = DeepSeekV4MemoryGeometry::fromConfig(*core_.config().deepseek_v4).servingLayer(layer);
    std::vector<DeepSeekV4PrimitiveStage::ServingState> requests;
    for (auto *seat : input.servingSeats())
    {
        const auto region = [&](std::size_t index) { return input.serving_state->region(seat->slot(), at.region + index); };
        auto &request = requests.emplace_back(DeepSeekV4PrimitiveStage::ServingState{.seat = seat, .ring = region(0)});
        if (at.pool >= 0) request.main = {at.pool, region(1), region(2)};
        if (at.indexer >= 0) request.indexer = {at.indexer, region(3), region(4)};
    }
    // The pages take the compressed kv of a layer before its indexer keys.
    if (at.indexer >= 0) graph.addDependency(prefix + "idx_pool", prefix + "comp_pool");
    for (const auto &name : graph.getExecutionOrder())
        if (name.starts_with(prefix))
            if (auto *stage = dynamic_cast<DeepSeekV4PrimitiveStage *>(graph.getNode(name)->stage.get())) stage->bindServing(requests);
}

ComputeGraph DeepSeekV4Graph::buildAttentionGraph(
    const LayerWeights &layer, ActivationBuffers &buffers, int layer_idx, int seq_len, int batch_size,
    IKVCache *kv_cache, const int *position_ids, DeviceId device, const std::vector<int> *sequence_lengths,
    const void *position_ids_device, const int32_t *sequence_lengths_device)
{
    (void)sequence_lengths;
    (void)sequence_lengths_device; // Row counts come from modelExtensionRows (one row authority).
    if (batch_size != 1 && !core_.config().paged_serving_state)
        throw std::invalid_argument("DeepSeek-V4 graphs admit several requests only with paged serving state");
    const auto &m = *core_.config().deepseek_v4;
    const auto &policy = m.layer(layer_idx);
    const int rows = seq_len * batch_size;
    const std::string prefix = "layer" + std::to_string(layer_idx) + "_";
    const auto bindings = core_.layerWeightBindingsForGraph(layer_idx);
    const auto &w = bindings.deepseek_v4;
    const bool tp = hasDenseAttentionTP();
    const auto shard = attentionShard(device);
    bool workspace_declaration = false;
    if (tp)
    {
        if (device.is_cuda())
        {
            const auto request = deepseek4::OrdinaryResidentRequest::from(core_.config().max_request_count, core_.config().mtp);
            const bool verifying = core_.config().deepseek_v4_verifier && core_.activeForwardInputConstruction() &&
                core_.modelForwardInput().execution_role == ForwardExecutionRole::GroupedMTPVerifier;
            if (request && !verifying && core_.activeForwardInputConstruction())
                workspace_declaration = request->declaresWorkspace(core_.modelForwardInput());
            if (!core_.config().tp_ctx || !core_.config().tp_ctx->isLocal() || !core_.config().moe.routed_expert_plan ||
                core_.config().tp_ctx->backend() != CollectiveBackendType::NCCL || core_.config().tp_ctx->degree() != core_.config().tp_config->worldSize() ||
                core_.config().pp_layer_offset != 0 || !core_.config().pp_contexts.empty() || core_.config().n_layers != m.layers() ||
                !request || !core_.activeForwardInputConstruction() || (!workspace_declaration && !verifying && !request->admits(core_.modelForwardInput())))
                throw std::invalid_argument("DeepSeek-V4 sharded attention requires an ordinary full-depth captured CUDA continuation");
            const auto domain = deepseek4::DenseCUDADomain::bind(*core_.config().moe.routed_expert_plan, DeepSeekV4MemoryGeometry::fromConfig(m));
            if (domain.domain().participants.size() != static_cast<std::size_t>(core_.config().tp_config->worldSize()) ||
                !std::equal(domain.domain().participants.begin(), domain.domain().participants.end(), core_.config().tp_config->assignments().begin(),
                    [](const auto &endpoint, const auto &assignment) { return endpoint.toLocalDeviceId() == assignment.device; }))
                throw std::invalid_argument("DeepSeek-V4 dense attention requires the original ExpertOverlay member order");
        }
        else if (device.is_cpu())
        {
            if (!core_.config().tp_ctx || core_.config().tp_ctx->isLocal() || !core_.config().moe.routed_expert_plan ||
                core_.config().tp_ctx->degree() != core_.config().tp_config->worldSize())
                throw std::invalid_argument("DeepSeek-V4 CPU sharded attention requires a global CPU tensor-parallel continuation");
            const auto domain = deepseek4::DenseCPUDomain::bind(*core_.config().moe.routed_expert_plan, DeepSeekV4MemoryGeometry::fromConfig(m));
            if (domain.domain().participants.size() != static_cast<std::size_t>(core_.config().tp_config->worldSize()) ||
                !std::equal(domain.domain().participants.begin(), domain.domain().participants.end(), core_.config().tp_config->assignments().begin(),
                    [](const auto &endpoint, const auto &assignment) { return endpoint.toLocalDeviceId() == assignment.device; }))
                throw std::invalid_argument("DeepSeek-V4 CPU dense attention requires the original ExpertOverlay member order");
        }
        else
        {
            throw std::invalid_argument("DeepSeek-V4 sharded attention requires an ordinary CUDA or global CPU continuation");
        }
    }
    ComputeGraph graph;
    if (workspace_declaration)
        graph.markWorkspaceDeclaration();

    auto read = addDeepSeekV4BlockRead(core_, graph, prefix, buffers, layer_idx, rows, device,
                                       DeepSeekV4ResidualBlock::Attention);
    const std::string normalized = read.terminal();
    const auto stage_rows = core_.modelExtensionRows(rows, device);

    const auto *positions_data = device.is_gpu() ? static_cast<const std::int32_t *>(position_ids_device)
                                                 : reinterpret_cast<const std::int32_t *>(position_ids);
    if (!positions_data)
        throw std::invalid_argument("DeepSeek-V4 attention requires row positions on its execution device");
    const IntInput positions(NativeIntInput{device, positions_data, static_cast<std::size_t>(rows)});

    const auto tensor = [&](BufferId role) -> TensorBase & {
        // Core activation roles are typed fields; DeepSeek-V4 roles are extensions.
        TensorBase *value = role == BufferId::NORMALIZED ? buffers.normalized
                          : role == BufferId::K_PROJ ? buffers.K
                          : role == BufferId::V_PROJ ? buffers.V
                          : role == BufferId::ATTN_PROJ ? buffers.attn_proj
                          : role == BufferId::HIDDEN_STATE ? buffers.current_hidden
                          : buffers.get(buffers.idFor(role));
        if (!value)
            throw std::invalid_argument("DeepSeek-V4 is missing admitted arena buffer " + std::string(bufferIdName(role)));
        return *value;
    };
    const auto f32 = [&](BufferId role, std::size_t element_offset = 0) {
        return FloatBinding{tensor(role), buffers.idFor(role), element_offset * sizeof(float)};
    };
    const auto i32 = [&](BufferId role) { return IntBinding{tensor(role), buffers.idFor(role)}; };
    if (const auto &verifier = core_.config().deepseek_v4_verifier)
    {
        const auto *owned = kv_cache ? dynamic_cast<const DeepSeekV4AuxiliaryState *>(kv_cache->auxiliaryState()) : nullptr;
        const auto *countedOwner = stage_rows.liveRows ? std::get_if<NativeIntInput>(&stage_rows.liveRows->value) : nullptr;
        const bool validCountedServing = serving_body_ && serving_body_->live_rows && countedOwner &&
            countedOwner->owner == device && countedOwner->capacity == 1 && countedOwner->data == serving_body_->live_rows;
        if ((stage_rows.liveRows && !validCountedServing) || !core_.arena() || !core_.preparedWeightStore() || verifier->geometry().device != device ||
            (!serving_body_ && (!owned || owned->device() != device || owned->archiveGeometry().contextTokens != verifier->bankLayout().contextLimit() ||
            owned->archiveGeometry().layers.size() != verifier->bankLayout().layers())))
            throw std::invalid_argument("DeepSeek-V4 verifier lost the original cache, arena or exact-row owner");
        // A serving session has no committed banks: the rows find the state of their requests through their seats.
        const auto original = serving_body_ ? std::optional{DeepSeekV4AuxiliaryState::ReadLayer{.layer = layer_idx, .ring = {}, .compKV = {}, .compScore = {}, .compPool = {},
                .idxKV = {}, .idxScore = {}, .idxPool = {}, .participantLayer = static_cast<std::size_t>(layer_idx - core_.config().pp_layer_offset)}}
            : owned->readLayer(layer_idx);
        if (!original)
            throw std::invalid_argument("DeepSeek-V4 verifier has no original committed layer region");
        const auto id = [&](BufferId role) { return buffers.idFor(role); };
        // The parent publishes these same explicit positions from the
        // pre-transaction frontier before entering any layer.
        const auto decodeRowsStorage = verifierDecodeRows()
            ? verifierDecodeRows()
            : (serving_body_ && device.is_cuda() ? std::optional{deepseek4::indexerStorage(countedRoutedArithmetic())} : std::nullopt);
        const std::int32_t *const liveRows = validCountedServing ? serving_body_->live_rows : nullptr;
        const auto projected = deepseek4::appendDeepSeekV4VerifierAttentionLayer(graph, *core_.arena(), *verifier, m, layer_idx,
            original->participantLayer, *original, w, *core_.preparedWeightStore(), rows, {device, positions_data, 1},
            {device, positions_data, static_cast<std::size_t>(rows)},
            {id(BufferId::NORMALIZED), id(BufferId::DSV4_QR), id(BufferId::DSV4_Q), id(BufferId::K_PROJ),
             id(BufferId::DSV4_IDX_Q), id(BufferId::DSV4_IDX_W), id(BufferId::DSV4_ATTN), id(BufferId::DSV4_OA),
             id(BufferId::ATTN_PROJ)}, normalized, decodeRowsStorage, liveRows);
        auto attended = projected.output;
        if (device.is_cuda())
        {
            layer_frontiers_[layer_idx].verifier = std::make_shared<const deepseek4::DeepSeekV4VerifierAttentionLayerEdges>(projected);
            layer_frontiers_[layer_idx].verifier_participant_layer = original->participantLayer;
        }
        if (tp)
        {
            // Same FP32 rank-order sum as a sharded decode row. The HC write
            // that follows belongs to the post grid, as in ordinary decode.
            auto &recorded = layer_frontiers_[layer_idx];
            attended = prefix + "wo_b_sum";
            GraphComposer composer(graph);
            auto sumStage = core_.createTPAllreduceStage(&tensor(BufferId::ATTN_PROJ),
                static_cast<std::size_t>(rows) * m.hidden(), device, layer_idx, true, attended,
                buffers.idFor(BufferId::ATTN_PROJ), {},
                device.is_cpu() ? std::optional<std::string>{} : std::optional<std::string>{"fp32"},
                std::nullopt, std::nullopt,
                liveRows ? std::optional<NativeCollectiveRows>(
                               NativeCollectiveRows(DeviceRowRange::deviceCounted(rows, liveRows), m.hidden()))
                         : std::nullopt);
            (void)composer.add({.name = attended, .stage = std::move(sumStage),
                .device = device, .data_deps = {composer.ref(projected.output)}});
            recorded.projection_sum_node = attended;
            recorded.q_norm_rope_node = deepseek4::deepSeekV4VerifierProjectionPrefix(original->layer) + "q_rotary";
        }
        const auto terminal = addDeepSeekV4BlockWrite(core_, graph, std::move(read), buffers, attended);
        graph.setTerminalNode(terminal);
        return graph;
    }
    const auto layout = stateLayout();
    const auto gain = [&](const WeightBinding *binding, const char *name) {
        if (!binding || !binding->tensor)
            throw std::invalid_argument(std::string("DeepSeek-V4 layer is missing ") + name);
        return ImmutableWeightBinding(*binding->tensor);
    };
    const auto gemm = [&](const std::string &node, const WeightBinding *weight, BufferId input, BufferId output,
                          const std::string &dependency) {
        if (!weight || !weight->tensor)
            throw std::invalid_argument("DeepSeek-V4 projection " + node + " lacks its frozen weight");
        GEMMStage::Params params{
            .device_id = device,
            .A = &tensor(input),
            .B = weight->tensor,
            .C = &tensor(output),
            .m = rows,
            .n = static_cast<int>(weight->tensor->shape()[0]),
            .k = static_cast<int>(weight->tensor->shape()[1]),
            .a_buffer_id = buffers.idFor(input),
            .c_buffer_id = buffers.idFor(output),
            .force_decode_equivalent_verifier_prefill = core_.config().serving_group_decode,
            .prepared_ref = core_.preparedRefForGraphWeight(weight, device),
            .prepared_store = core_.preparedWeightStore(),
        };
        graph.addNode(node, ComputeStageFactory::createGEMM(params), device);
        graph.addDependency(node, dependency);
        return node;
    };
    using Stage = DeepSeekV4PrimitiveStage;
    const auto prim = [&](const std::string &node, Stage::Operation operation,
                          std::initializer_list<std::string> dependencies) {
        graph.addNode(node, std::make_unique<Stage>(Stage::Params{
            .device_id = device, .mpi_ctx = core_.mpiContext().get(), .rows = stage_rows, .operation = std::move(operation)}),
            device);
        for (const auto &dependency : dependencies) graph.addDependency(node, dependency);
        return node;
    };
    deepseek4::RopePolicy no_rope;
    no_rope.ropeDim = 0;
    const float eps = m.normEps();
    const int hd = m.headDim();

    // ---------------------------------------------------------------- query
    const auto q_a = gemm(prefix + "q_a", w.q_a, BufferId::NORMALIZED, BufferId::DSV4_QR, normalized);
    const auto q_a_norm = prim(prefix + "q_a_norm", Stage::HeadNormRope{1, m.qLoraRank(), true, eps,
        gain(w.q_a_norm, "attn_q_a_norm"), no_rope, false, deepseek4::ActivationQuant::None, std::nullopt,
        f32(BufferId::DSV4_QR)}, {q_a});
    const auto q_b = gemm(prefix + "q_b", w.q_b, BufferId::DSV4_QR, BufferId::DSV4_Q, q_a_norm);
    const auto q_rope = prim(prefix + "q_norm_rope", Stage::HeadNormRope{shard.head_count, hd, true, eps, std::nullopt,
        policy.rope, false, deepseek4::ActivationQuant::None, positions, f32(BufferId::DSV4_Q)}, {q_b});
    auto &frontiers = layer_frontiers_[layer_idx];
    frontiers.terminal_row = nullptr;
    frontiers.q_norm_rope_node = q_rope;

    // ---------------------------------------------------------------- raw kv (QAT FP8 nope + BF16 rope)
    const auto kv = gemm(prefix + "kv", w.kv, BufferId::NORMALIZED, BufferId::K_PROJ, normalized);
    const auto kv_rope = prim(prefix + "kv_norm_rope", Stage::HeadNormRope{1, hd, true, eps,
        gain(w.kv_norm, "attn_kv_a_norm"), policy.rope, false, deepseek4::ActivationQuant::FP8NopeBF16Rope, positions,
        f32(BufferId::K_PROJ)}, {kv});
    std::vector<std::string> attention_dependencies{q_rope, kv_rope};
    std::vector<std::string> bank_writers;
    const auto i32at = [&](BufferId role, std::size_t words) {
        return IntBinding{tensor(role), buffers.idFor(role), words * sizeof(std::int32_t)};
    };

    // ---------------------------------------------------------------- compressor + indexer
    const auto decode_row = deepseek4::ExactDecodeRow::from(
        core_.activeForwardInputConstruction(), device, stage_rows, positions_data);
    const auto carry_policy = deepseek4::compressedStateCarryPolicy(decode_row);
    const int terminal_layer = core_.config().pp_layer_offset + core_.config().n_layers - 1;
    // The programs and the arithmetic of the last layer follow its place alone. A drafter only moves the cache frontier behind its
    // own context; if it also changed this layer's sum, the same prompt would get other logits with a drafter than without.
    // For the same reason it does not follow the cache: a serving session has none, and its window counts the rows itself.
    const bool terminalLayer = (kv_cache || serving_body_) && device.is_gpu() && layer_idx == terminal_layer;
    const bool standaloneFrontier = kv_cache && terminalLayer;
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
    const GraphComposer composer(graph);
    std::optional<deepseek4::DecodeIngressRegion> ingress;
    std::optional<GraphNodeRef> shortlist;
#endif
#ifdef HAVE_CUDA
    auto prefill_rows = deepseek4::ExactPrefillIngressRows::from(
        core_.activeForwardInputConstruction(), device, stage_rows, positions_data);
    if (prefill_rows && serving_body_) prefill_rows->seats = servingSeats(layer_idx);
    using GridControl = deepseek4::cuda::DenseTPPrefillGridControl;
    const bool countedTP = tp && prefill_rows && !workspace_declaration && device.is_cuda();
    const bool splitIngress = countedTP && deepseek4::deepSeekV4SplitIngressSelected(
        deepseek4::PrefillQueryArithmetic::CountedDenseTensorParallel,
        cudaHardwareMetadata().at(device.ordinal).sm_major, cudaHardwareMetadata().at(device.ordinal).sm_minor);
    if (splitIngress && (deepseek4::cuda::prefillDecodedKVArithmetic() != deepseek4::DecodedSparseQP::RoundedBF16 ||
        !w.output_a || !w.output_a->tensor || !w.output_b || !w.output_b->tensor))
        throw std::invalid_argument("DeepSeek-V4 Hopper pre-sum requires the decoded member and both original Wo weights");
    const bool splitWo = splitIngress &&
        deepseek4::usesOutputSplitBank(w.output_a->tensor->native_type(), w.output_b->tensor->native_type(),
                                      deepseek4::DeepSeekV4PrefillMember::CountedHopperSplitOutput);
    const auto ingressFormats = [&] {
        deepseek4::HopperIngressPlan::Formats formats{};
        visitDeepSeekV4HopperIngressSources(w, policy.ratio, [&](deepseek4::HopperIngressRole role, const WeightBinding *weight) {
            if (!weight || !weight->tensor) throw std::invalid_argument("DeepSeek-V4 ingress quote lacks an original role weight");
            formats[static_cast<std::size_t>(role)] = deepseek4::hopperIngressSourceEncoding(weight->tensor->native_type());
        });
        return formats;
    };
    const bool interiorWo = splitWo && !terminalLayer;
    if (countedTP)
    {
        const auto family = countedRoutedArithmetic();
        const bool direct = policy.ratio == 4 &&
            deepseek4::prefillIndexerArithmetic(family) == deepseek4::IndexerArithmetic::HopperDirectQuery;
        const bool hot = splitIngress && deepseek4::HopperIngressPlan::resolve(ingressFormats()).kernel() ==
            deepseek4::HopperIngressKernel::HotBF16;
        const auto image = deepseek4::indexQueryImage(direct, hot);
        const auto sparse = deepseek4::sparseQueryImage(family == deepseek4::CountedRoutedArithmetic::GroupedBF16,
            interiorWo, shard.head_count, hd, layout.kv.ropeDim);
        // A hot split pair can keep two resident CTAs only for the fixed
        // reader geometry. Other exact shapes retain the same arithmetic in
        // the device-linked projection loop with variable-width heads.
        const bool fixed = m.hidden() == 4096 && m.hcMult() == 4 && hd == 512 && layout.kv.ropeDim == 64 &&
            (policy.ratio != 4 || (m.indexerHeads() == 64 && m.indexerHeadDim() == 128 && m.indexerTopK() == 512));
        const auto cut = [&] {
            using Cut = GridControl::WoCut;
            // Original arithmetic is selected by the same hardware policy as
            // the projection binder, never by failure to admit a split image.
            if (!splitIngress) return Cut::JoinedOriginal;
            if (family == deepseek4::CountedRoutedArithmetic::ExactQ8)
            {
                if (!splitWo) return hot ? Cut::JoinedNativeHot : Cut::JoinedNativeGeneral;
                if (!hot) return Cut::JoinedHopperGeneral;
                if (!fixed) return Cut::JoinedHopperVariable;
                return policy.ratio ? Cut::JoinedExactDecoded : Cut::JoinedExactWindow;
            }
            if (!fixed || !hot || (direct && image != deepseek4::IndexQueryImage::SwizzledE4M3))
                throw std::logic_error("DeepSeek-V4 grouped pre-sum disagrees with the admitted projection cohort");
            if (sparse == deepseek4::SparseQueryImage::FloatHeads)
            {
                // The original stripe consumes FP32 heads even on an interior
                // grouped layer. No BF16 sum or rank-major shortlist is bound.
                if (!splitWo) return Cut::JoinedNativeGrouped;
                if (terminalLayer) return policy.ratio ? Cut::JoinedDecoded : Cut::JoinedTerminalWindow;
                return policy.ratio ? Cut::JoinedInteriorDecoded : Cut::JoinedWindow;
            }
            if (direct)
            {
                // The channel belongs to the whole communicator. A failed
                // peer binding later must never change ownership or topology.
                const auto *tpContext = static_cast<ILocalTPContext *>(core_.config().tp_ctx);
                return GridControl::IndexedCohort{m.heads(), m.outputGroups(), tpContext->degree(), rows,
                    layout.csaBlocks, layout.indexerScoreRows, tpContext->hasRankOrderedPeerPush()}.cut();
            }
            return policy.ratio ? Cut::JoinedTransposed : Cut::JoinedTransposedWindow;
        }();
        GridControl::TerminalRow kept;
        if ((cut == GridControl::WoCut::JoinedDecoded || cut == GridControl::WoCut::JoinedTerminalWindow) && headReadsOneRow(layer_idx, device))
        {
            constexpr auto id = BufferId::DSV4_TERMINAL_ROW;
            auto *root = dynamic_cast<TensorBase *>(core_.arena()->getTensor(id));
            if (!root || root->native_type() != TensorType::INT32 || root->numel() != 2u ||
                !core_.arena()->allocateDeviceStorage(id, device) || !root->gpu_data_ptr())
                throw std::invalid_argument("DeepSeek-V4 terminal row requires its admitted arena root");
            frontiers.terminal_row = root;
            kept = {static_cast<std::int32_t *>(root->gpu_data_ptr()), static_cast<const std::int32_t *>(core_.modelForwardInput().token_ids_device)};
        }
        prefill_rows->denseGrid = std::make_shared<GridControl>(device, prefill_rows->rows, prefill_rows->positions,
            policy.ratio == 4, cut, family, image, kept);
    }
    // The trunk policy is cohort-wide. The attention partial is an independent
    // edge: the terminal decoded projection retains its FP32 collective.
    if (prefill_rows)
    {
        prefill_rows->bf16Trunk = tp && !workspace_declaration &&
            countedRoutedArithmetic() == deepseek4::CountedRoutedArithmetic::GroupedBF16;
        prefill_rows->bf16AttentionBlock = interiorWo && prefill_rows->bf16Trunk;
    }
    const bool frontierAfterWo = countedTP || (tp && decode_row);
    // The same boundary policy is used by retained admission and the
    // prefix identity resolver. Decode, verifier and draft never enter here.
    if (prefill_rows)
        prefill_rows->queryArithmetic = deepseek4::deepSeekV4QueryPrefillPolicy(tp
            ? deepseek4::PostAttentionBoundary::LocalIntermediateShard
            : hostedDispatchTopologyForForward(device).has_value() ? deepseek4::PostAttentionBoundary::ColocatedCPU
                                                                   : deepseek4::PostAttentionBoundary::DeviceOnly);
    if (deepseek4::kDeepSeekV4HopperSplitCompiled && workspace_declaration && tp &&
        core_.modelForwardInput().execution_phase == ForwardExecutionPhase::Prefill)
    {
        const auto formats = ingressFormats();
        deepseek4::declareCountedAttentionIngressWorkspace(graph, core_.modelForwardInput(), composer.ref(normalized),
            composer.ref(q_a), composer.ref(q_a_norm), composer.ref(q_b), formats, w.indexer_q_b ? layout.csaBlocks : 0);
    }
    bool lowersIngress = device.is_cuda() && (decode_row || prefill_rows);
#else
    const bool frontierAfterWo = tp && decode_row;
    [[maybe_unused]] bool lowersIngress = false;
#endif
#ifdef HAVE_ROCM
    // One resident ROCm device: the same typed region, bound to its own HIP programs.
    const auto rocm_rows = device.is_rocm() ? deepseek4::requireROCmResidentRows(
        core_.activeForwardInputConstruction(), device, stage_rows, positions_data) : std::nullopt;
    lowersIngress = lowersIngress || rocm_rows;
#endif
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
    if (lowersIngress)
        ingress = deepseek4::DecodeIngressRegion{composer.ref(normalized), composer.ref(q_a), composer.ref(q_a_norm),
            composer.ref(q_b), composer.ref(q_rope), composer.ref(kv), composer.ref(kv_rope), std::nullopt, std::nullopt};
#endif
    const auto compressedBank = [&](const std::string &name, const std::string &kv_dependency,
                                    const std::string &score_dependency, Stage::CompressorPool operation) {
        operation.carry = carry_policy;
        operation.poolInPages = layout.inPages();
        return deepseek4::appendCompressedStatePublication(graph, prefix + name,
            {.device = device, .mpi = core_.mpiContext().get(), .rows = stage_rows, .pool = std::move(operation)},
            kv_dependency, score_dependency);
    };
    std::optional<IntBinding> pool;
    std::optional<IntBinding> selected;
    int pool_rows = 1;
    if (policy.ratio != 0)
    {
        const deepseek4::CompressorGeometry geometry{policy.ratio, hd,
            policy.ratio == 4 ? layout.csaBlocks : layout.hcaBlocks, deepseek4::CompressedStream::Attention,
            policy.rope.ropeDim};
        pool_rows = geometry.poolRows;
        const auto state_offset = layout.compStateElementOffset(m, layer_idx);
        const auto pool_offset = layout.compPoolWordOffset(m, layer_idx);
        const auto c_kv = gemm(prefix + "comp_kv", w.compressor.kv, BufferId::NORMALIZED, BufferId::DSV4_COMP_KV, normalized);
        const auto c_sc = gemm(prefix + "comp_gate", w.compressor.gate, BufferId::NORMALIZED, BufferId::DSV4_COMP_SCORE, normalized);
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
        if (ingress) ingress->compressor = deepseek4::DecodeCompressorRegion{composer.ref(c_kv), composer.ref(c_sc)};
#endif
        const auto ape = gain(w.compressor.ape, "attn_compressor_ape");
        const auto compressed = compressedBank("comp", c_kv, c_sc, {geometry, positions,
            f32(BufferId::DSV4_COMP_KV), f32(BufferId::DSV4_COMP_SCORE), ape,
            f32(BufferId::DSV4_COMP_RING_KV, state_offset), f32(BufferId::DSV4_COMP_RING_SCORE, state_offset),
            gain(w.compressor.norm, "attn_compressor_norm"), eps, policy.rope,
            i32at(BufferId::DSV4_COMP_POOL, pool_offset)});
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
        if (ingress)
            ingress->compressor->publication = deepseek4::CompactStateRegion{
                composer.ref(compressed.pool), composer.ref(compressed.carry)};
#endif
        attention_dependencies.push_back(compressed.pool);
        if (compressed.carry != compressed.pool) bank_writers.push_back(compressed.carry);
        pool = i32at(BufferId::DSV4_COMP_POOL, pool_offset);
        if (policy.ratio == 4)
        {
            const int ihd = m.indexerHeadDim();
            const deepseek4::CompressorGeometry indexer_geometry{4, ihd, layout.csaBlocks,
                deepseek4::CompressedStream::Indexer, 0, layout.indexer.storage};
            const auto istate = layout.indexerStateElementOffset(m, layer_idx);
            const auto ipool = layout.indexerPoolWordOffset(m, layer_idx);
            const auto i_q = gemm(prefix + "idx_q", w.indexer_q_b, BufferId::DSV4_QR, BufferId::DSV4_IDX_Q, q_a_norm);
            const auto i_q_rope = prim(prefix + "idx_q_rope", Stage::HeadNormRope{m.indexerHeads(), ihd, false, eps,
                std::nullopt, policy.rope, false, layout.indexer.fp8() ? deepseek4::ActivationQuant::HadamardE4M3
                                                                      : deepseek4::ActivationQuant::HadamardFP4, positions,
                f32(BufferId::DSV4_IDX_Q)}, {i_q});
            const auto i_w = gemm(prefix + "idx_w", w.indexer_proj, BufferId::NORMALIZED, BufferId::DSV4_IDX_W, normalized);
            const auto i_kv = gemm(prefix + "idx_kv", w.indexer_compressor.kv, BufferId::NORMALIZED, BufferId::DSV4_IDX_KV, normalized);
            const auto i_sc = gemm(prefix + "idx_gate", w.indexer_compressor.gate, BufferId::NORMALIZED, BufferId::DSV4_IDX_SCORE, normalized);
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
            if (ingress) ingress->indexer = deepseek4::DecodeIndexerRegion{
                {composer.ref(i_kv), composer.ref(i_sc)}, composer.ref(i_w), composer.ref(i_q), composer.ref(i_q_rope)};
#endif
            const auto i_ape = gain(w.indexer_compressor.ape, "indexer_compressor_ape");
            const auto indexer = compressedBank("idx", i_kv, i_sc, {indexer_geometry, positions,
                f32(BufferId::DSV4_IDX_KV), f32(BufferId::DSV4_IDX_SCORE), i_ape,
                f32(BufferId::DSV4_IDX_RING_KV, istate), f32(BufferId::DSV4_IDX_RING_SCORE, istate),
                gain(w.indexer_compressor.norm, "indexer_compressor_norm"), eps, policy.rope,
                i32at(BufferId::DSV4_IDX_POOL, ipool)});
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
            if (ingress)
                ingress->indexer->compressor.publication = deepseek4::CompactStateRegion{
                    composer.ref(indexer.pool), composer.ref(indexer.carry)};
#endif
            if (indexer.carry != indexer.pool) bank_writers.push_back(indexer.carry);
            const float weight_scale = 1.0f / std::sqrt(static_cast<float>(ihd) * static_cast<float>(m.indexerHeads()));
            const auto topk = prim(prefix + "idx_topk", Stage::IndexerTopK{m.indexerHeads(), layout.indexer, 4,
                m.indexerTopK(), layout.csaBlocks, layout.indexerScoreRows, weight_scale, positions,
                f32(BufferId::DSV4_IDX_Q), f32(BufferId::DSV4_IDX_W), i32at(BufferId::DSV4_IDX_POOL, ipool), f32(BufferId::DSV4_IDX_SCORES),
                i32(BufferId::DSV4_IDX_SELECTED), core_.config().max_seq_len, layout.inPages()}, {i_q_rope, i_w, indexer.pool});
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
            frontiers.shortlist_node = topk;
            shortlist = composer.ref(topk);
#endif
            attention_dependencies.push_back(topk);
            selected = i32(BufferId::DSV4_IDX_SELECTED);
        }
    }

    // ---------------------------------------------------------------- sparse attention + output
    const auto access = policy.ratio == 0 ? deepseek4::CompressedAccess::None
                      : policy.ratio == 4 ? deepseek4::CompressedAccess::Selected
                                          : deepseek4::CompressedAccess::All;
    const auto raw_ring = i32at(BufferId::DSV4_RAW_RING, layout.rawRingWordOffset(layer_idx));
    std::optional<FloatBinding> split_decode_partial;
    if (device.is_cuda() && core_.activeForwardInputConstruction() &&
        core_.modelForwardInput().execution_phase == ForwardExecutionPhase::Decode &&
        core_.modelForwardInput().execution_role == ForwardExecutionRole::MainInference)
        split_decode_partial = f32(BufferId::DSV4_ATTN_PARTIAL);
    const auto cpu_attn_arithmetic =
        (device.is_cpu() && core_.activeForwardInputConstruction() &&
         core_.modelForwardInput().execution_phase == ForwardExecutionPhase::Prefill &&
         core_.modelForwardInput().execution_role == ForwardExecutionRole::MainInference)
            ? deepseek4::DeepSeekV4AttentionArithmetic::TileBF16WithFP32Totals
            : deepseek4::DeepSeekV4AttentionArithmetic::FixedFP32;
    graph.addNode(prefix + "attention", std::make_unique<Stage>(Stage::Params{
        .device_id = device, .mpi_ctx = core_.mpiContext().get(), .rows = stage_rows,
        .operation = Stage::SparseAttention{shard.head_count, layout.kv, m.window(), policy.ratio, m.indexerTopK(), pool_rows,
            access, 1.0f / std::sqrt(static_cast<float>(hd)), policy.rope, positions, f32(BufferId::DSV4_Q),
            f32(BufferId::K_PROJ), raw_ring, pool, selected, gain(w.sinks, "attn_sinks"), f32(BufferId::DSV4_ATTN),
            split_decode_partial, imageTokens(rows, device), imageSentinelIds(), layout.inPages(), cpu_attn_arithmetic}}),
        device);
    for (const auto &dependency : attention_dependencies) graph.addDependency(prefix + "attention", dependency);
    // The window ring is overwritten only after attention read the previous window.
    frontiers.attention_node = prefix + "attention";
    const auto raw_store = prim(prefix + "raw_store", Stage::RawStore{layout.kv, m.window(), positions,
        f32(BufferId::K_PROJ), raw_ring}, {prefix + "attention"});
    frontiers.raw_store_node = raw_store;
    bank_writers.push_back(raw_store);

    // The cache owns no DeepSeek-V4 payload; the terminal layer publishes the
    // forward's real rows to its device frontier exactly once (GPU). CPU
    // execution keeps positions in the orchestrator's host state.
    if (standaloneFrontier && !frontierAfterWo)
        bank_writers.push_back(prim(prefix + "sequence_frontier", Stage::AdvanceSequenceFrontier{kv_cache, layer_idx,
            positions}, {prefix + "attention"}));

    if (!w.output_a || !w.output_a->tensor)
        throw std::invalid_argument("DeepSeek-V4 layer is missing attn_output_a");
    const auto wo_a = prim(prefix + "wo_a", Stage::GroupedProjection{shard.group_count, m.outputLoraRank(),
        m.heads() * hd / m.outputGroups(), DeepSeekV4NativeWeightBinding(*w.output_a->tensor),
        f32(BufferId::DSV4_ATTN), f32(BufferId::DSV4_OA)}, {prefix + "attention"});
    const auto wo_b = gemm(prefix + "wo_b", w.output_b, BufferId::DSV4_OA, BufferId::ATTN_PROJ, wo_a);
    // Bank writers read this layer's K_PROJ / compressor scratch: the next
    // layer (ordered after this terminal) must not overwrite it earlier.
    for (const auto &writer : bank_writers) graph.addDependency(wo_b, writer);
    if (core_.config().paged_serving_state && device.is_cpu()) bindServingState(graph, layer_idx, prefix);

    // This layer's controller publishes the smaller count before its first grid; all stages from the sum to the head borrow it.
    if (frontiers.terminal_row) core_.narrowPrefillCollectiveRows(frontiers.terminalCount());
    auto attentionResult = wo_b;
    if (tp)
    {
        attentionResult = prefix + "wo_b_sum";
        auto sum = core_.createTPAllreduceStage(&tensor(BufferId::ATTN_PROJ), static_cast<std::size_t>(rows) * m.hidden(),
            device, layer_idx, true, attentionResult, buffers.idFor(BufferId::ATTN_PROJ), {},
            device.is_cpu() ? std::optional<std::string>{} : std::optional<std::string>{"fp32"});
#ifdef HAVE_CUDA
        if (prefill_rows && prefill_rows->bf16AttentionBlock)
        {
            auto &packed = dynamic_cast<TPAllreduceStage &>(*sum);
            bindPackedSum(packed, prefill_rows->rows);
            // The first layer keeps its own collective: the FP32 sum that ends the preceding chunk occupies the receive bank as well, and this
            // collective proves that the peer has read it.
            if (layer_idx > core_.config().pp_layer_offset) (void)packed.declareInlineBank();
        }
#endif
        GraphComposer tpComposer(graph);
        (void)tpComposer.add({.name = attentionResult, .stage = std::move(sum), .device = device,
            .data_deps = {tpComposer.ref(wo_b)}});
        // For fixed TP decode and joined counted prefill the old attention
        // exit is internal. Keep the protocol node outside the body, once,
        // after raw retirement and before the original projection sum.
        if (standaloneFrontier && frontierAfterWo)
        {
            const auto retirement = prim(prefix + "sequence_frontier",
                Stage::AdvanceSequenceFrontier{kv_cache, layer_idx, positions}, {wo_b});
            graph.addDependency(attentionResult, retirement);
        }
    }
    frontiers.wo_a_node = wo_a;
    frontiers.wo_b_node = wo_b;
    frontiers.projection_sum_node = tp ? attentionResult : std::string{};
    const auto terminal = addDeepSeekV4BlockWrite(core_, graph, frontiers.terminal_row
        ? DeepSeekV4BlockRead(read.terminal(), read.prefix(), device, core_.modelExtensionRows(rows, device)) : std::move(read),
        buffers, attentionResult);
#ifdef HAVE_CUDA
    // Workspace-family construction precedes the device row publication.
    // Quote the dedicated stage's bank here without inventing a live owner
    // or lowering an executable stand-in for either Wo projection.
    if (tp && device.is_cuda() && core_.activeForwardInputConstruction() && !core_.config().deepseek_v4_verifier &&
        core_.modelForwardInput().graph_submission_intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration &&
        core_.modelForwardInput().execution_phase == ForwardExecutionPhase::Prefill)
    {
        graph.markWorkspaceDeclaration();
        deepseek4::declareCountedAttentionOutputWorkspace(graph, device, rows, composer.ref(wo_a), composer.ref(wo_b));
    }
    if (workspace_declaration && tp && device.is_cuda() && core_.modelForwardInput().execution_phase == ForwardExecutionPhase::Prefill)
        deepseek4::declareCountedDecodedKVWorkspace(graph, device, composer.ref(prefix + "attention"));
    if (ingress && device.is_cuda())
        deepseek4::lowerAttentionIngress(graph, decode_row ? deepseek4::AttentionIngressRows{*decode_row}
                                                          : deepseek4::AttentionIngressRows{*prefill_rows},
            std::move(*ingress));
    const bool resident_layer = (tp && device.is_cuda()) || hostedDispatchTopologyForForward(device).has_value() || declaresResidentLocalWholeExperts(device);
    if (tp && device.is_cuda() && !workspace_declaration && !decode_row && !prefill_rows)
        throw std::invalid_argument("DeepSeek-V4 dense TP capture requires the original decode or counted prefill owner");
    // A counted local attention region has the original row authority even
    // when the later expert service is a separate MPI ticket. If no resident
    // post owns this complete projection, contract wo_a/wo_b and the raw
    // publication together before the original HC consumer.
    const bool standalone_counted_output = prefill_rows && !resident_layer;
    // Dense TP contracts only after attaching the previous reduced FFN
    // publication. Keep the original roles until that boundary is known.
    if (device.is_cuda() && !tp && (prefill_rows || (decode_row && resident_layer)))
        frontiers.attention_node = deepseek4::lowerNativeAttention(graph,
            decode_row ? deepseek4::AttentionIngressRows{*decode_row} : deepseek4::AttentionIngressRows{*prefill_rows},
            {shortlist, composer.ref(prefix + "attention"), composer.ref(raw_store),
             standalone_counted_output ? deepseek4::NativeAttentionRegion::RawPublication::WithinOutputProjection
                                       : deepseek4::NativeAttentionRegion::RawPublication::WithinAttention}).name();
    if (standalone_counted_output)
        deepseek4::lowerCountedLocalAttentionOutput(graph, *prefill_rows,
            {composer.ref(wo_a), composer.ref(wo_b), {}, composer.ref(terminal), composer.ref(raw_store)});
    else if (device.is_cuda() && decode_row && !resident_layer)
        deepseek4::lowerDecodeOutput(graph, *decode_row, composer.ref(wo_a), composer.ref(wo_b), composer.ref(terminal));
#endif
#ifdef HAVE_ROCM
    if (ingress && device.is_rocm())
    {
        deepseek4::lowerROCmAttentionIngress(graph, *rocm_rows, std::move(*ingress));
        frontiers.attention_node = deepseek4::lowerROCmAttention(graph, *rocm_rows,
            {shortlist, composer.ref(prefix + "attention"), composer.ref(raw_store), composer.ref(wo_a)}).name();
    }
#endif
    graph.setTerminalNode(terminal);
    return graph;
}

bool DeepSeekV4Graph::declaresResidentLocalWholeExpertsFamily(DeviceId device) const
{
    // Family part: config-only conditions, identical to the launch
    // predicate below minus the forward input and the per-forward role gate.
    // Dense TP is excluded through the same authority postAttentionBoundaryFamily
    // uses (the retained TP partition), not only through the communicator, so the
    // two families stay disjoint whichever is bound first.
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
    if (!(device.is_cuda() || device.is_rocm()) || core_.config().moe.routed_expert_plan ||
        core_.config().pp_layer_offset != 0 || !core_.config().pp_contexts.empty() ||
        (core_.config().tp_ctx && core_.config().tp_ctx->degree() != 1) || hasDenseAttentionTP() || core_.config().moe.owner_participant_count > 1 || !core_.config().deepseek_v4 || core_.config().n_layers != core_.config().deepseek_v4->layers())
        return false;
    return deepseek4::OrdinaryResidentRequest::from(core_.config().max_request_count, core_.config().mtp).has_value() ||
        core_.config().deepseek_v4_verifier != nullptr;
#else
    (void)device;
    return false;
#endif
}

bool DeepSeekV4Graph::declaresResidentLocalWholeExperts(DeviceId device) const
{
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
    if (!declaresResidentLocalWholeExpertsFamily(device) || !core_.activeForwardInputConstruction())
        return false;
    if (core_.config().deepseek_v4_verifier)
    {
        const auto &input = core_.modelForwardInput();
        return input.execution_role == ForwardExecutionRole::GroupedMTPVerifier && input.batch_size == 1 &&
            input.seq_len > 0 && input.seq_len <= core_.config().deepseek_v4_verifier->geometry().maxRows;
    }
    const auto request = deepseek4::OrdinaryResidentRequest::from(core_.config().max_request_count, core_.config().mtp);
    return request && request->admits(core_.modelForwardInput());
#else
    (void)device;
    return false;
#endif
}

std::optional<deepseek4::PostAttentionBoundary>
DeepSeekV4Graph::postAttentionBoundaryFamily(DeviceId device) const
{
    // ONE family -> boundary mapping, consumed by the fingerprint
    // resolver AND by postLayerComposition. The three family predicates are
    // mutually exclusive by construction (plan presence separates the
    // resident family from the hosted/dense-TP families; dense TP needs a
    // multi-participant TP domain while the hosted topology names a
    // single-participant continuation); a violated invariant throws instead of
    // silently ordering two authorities.
    const bool hosted = hostedDispatchFamilyTopology(device).has_value();
    const bool resident = declaresResidentLocalWholeExpertsFamily(device);
    const bool tp = hasDenseAttentionTP();
    const int held = (hosted ? 1 : 0) + (resident ? 1 : 0) + (tp ? 1 : 0);
    if (held > 1)
        throw std::logic_error("DeepSeek-V4 prefill family predicates are not mutually exclusive");
    if (hosted)
        return deepseek4::PostAttentionBoundary::ColocatedCPU;
    if (tp)
        return deepseek4::PostAttentionBoundary::LocalIntermediateShard;
    if (resident)
        return deepseek4::PostAttentionBoundary::DeviceOnly;
    return std::nullopt;
}

#ifdef HAVE_CUDA
std::optional<deepseek4::DSparkPrefillHCTapeBinding> DeepSeekV4Graph::layerTape(int layer, const DeviceRowRange *rows) const
{
    if (!capturesCUDATape()) return std::nullopt;
    const auto &manifest = cuda_prefill_tape_->manifest();
    const auto layers = manifest.targetLayers();
    const auto selected = std::ranges::lower_bound(layers, layer);
    if (selected == layers.end() || *selected != layer) return std::nullopt;
    constexpr auto id = BufferId::DSPARK_CONTEXT_CAPTURE;
    auto &root = dynamic_cast<TensorBase &>(*core_.arena()->getTensor(id));
    return deepseek4::DSparkPrefillHCTapeBinding{{root, id}, manifest.window(),
        static_cast<int>(layers.size()), static_cast<int>(selected - layers.begin()),
        rows ? std::optional{rows->captureIdentity()} : std::nullopt};
}
#endif

void DeepSeekV4Graph::postLayerComposition(ComputeGraph &graph, const ParticipantLayerComposition &layer)
{
#ifdef HAVE_ROCM
    if (layer.device.is_rocm())
    {
        const auto &input = core_.modelForwardInput();
        const auto rows = core_.modelExtensionRows(input.seq_len, layer.device);
        const auto *const positions = static_cast<const std::int32_t *>(input.position_ids_device);
        const auto resident = deepseek4::requireROCmResidentRows(&input, layer.device, rows, positions);
        const auto &recorded = layer_frontiers_.at(layer.layer);
        const GraphComposer composer(graph);
        const deepseek4::ROCmPostRegion region{composer.ref(recorded.wo_a_node), composer.ref(recorded.wo_b_node),
            composer.ref(layer.attention_terminal), composer.ref(layer.ffn_terminal)};
        if (resident) deepseek4::lowerROCmPostAttention(graph, *resident, region);
        else deepseek4::declareROCmPostAttention(graph, layer.device, input.seq_len, region);
        return;
    }
#endif
#ifdef HAVE_CUDA
    if (core_.config().deepseek_v4_verifier && layer.device.is_cuda())
    {
        const auto &input = core_.modelForwardInput();
        const GraphComposer composer(graph);
        const auto declared = layer_frontiers_.at(layer.layer).verifier;
        if (!declared) throw std::invalid_argument("DeepSeek-V4 verifier layer lost its declared members");
        const auto &edges = *declared;
        const auto &projection = edges.output;
        // In the family of the decode dataflow the rows are ordinary decode rows. Their persistent memory is one admitted arena root.
        std::optional<deepseek4::VerifierDecodeRows> firstRows;
        std::optional<deepseek4::VerifierPostDecodeRows> secondRows;
        if (verifierDecodeRows() || serving_body_)
        {
            const auto &workspace = *core_.config().deepseek_v4_verifier;
            const auto local = layer_frontiers_.at(layer.layer).verifier_participant_layer;
            const auto replaced = workspace.replacedState(local);
            auto *const root = dynamic_cast<TensorBase *>(core_.arena()->getTensor(replaced.root));
            const bool hopperFlow = verifierDecodeRows().has_value();
            if ((hopperFlow && !hasDenseAttentionTP()) || !root || root->home_device() != layer.device)
                throw std::invalid_argument("DeepSeek-V4 verifier rows as decode rows need their admitted arena root");
            const bool servingUndo = serving_body_ && (serving_body_->width > 1 || serving_body_->row_req_first != nullptr);
            if (!verifier_undo_ && (!serving_body_ || servingUndo)) verifier_undo_ = std::make_shared<deepseek4::VerifierUndoRegistry>(workspace.bankLayout().layers());
            const auto bank = workspace.preBank(), table = workspace.replacedStateTable();
            firstRows = deepseek4::VerifierDecodeRows{local, root, replaced.byteOffset, replaced.bytes, bank.byteOffset, bank.bytes, table.byteOffset, table.bytes,
                (!serving_body_ || servingUndo) ? verifier_undo_ : nullptr};
            firstRows->exactPreSum = !hopperFlow;
            if (serving_body_)
            {
                firstRows->seats = servingSeats(layer.layer);
                firstRows->seatWidth = static_cast<unsigned>(serving_body_->width);
                firstRows->seatCount = serving_body_->model->seats;
                firstRows->reqFirst = serving_body_->row_req_first;
                firstRows->reqWidth = serving_body_->row_req_width;
                firstRows->liveRows = reinterpret_cast<const std::uint32_t *>(serving_body_->live_rows);
            }
            else if (local == 0)
                for (const auto id : {BufferId::DSV4_RAW_RING, BufferId::DSV4_COMP_RING_KV, BufferId::DSV4_COMP_RING_SCORE, BufferId::DSV4_IDX_RING_KV,
                         BufferId::DSV4_IDX_RING_SCORE})
                    if (auto *const tensor = dynamic_cast<TensorBase *>(core_.arena()->getTensor(id))) firstRows->savedRoots.emplace_back(id, tensor);
            if (hopperFlow)
            {
                const auto scratch = workspace.postScratch(), banks = workspace.postBanks();
                secondRows = deepseek4::VerifierPostDecodeRows{root, scratch.byteOffset, scratch.bytes, banks.byteOffset, banks.bytes,
                    serving_body_ ? reinterpret_cast<const std::uint32_t *>(serving_body_->live_rows) : nullptr};
            }
        }
        if (firstRows && !firstRows->exactPreSum && !layer_frontiers_.at(layer.layer).local_fragments_node.size())
        {
            // As in ordinary decode, the two adjacent kernels carry the sums, here with one channel per row. The FFN sum of the last layer feeds the head.
            const auto &recorded = layer_frontiers_.at(layer.layer);
            const auto inlineRows = [&](const std::string &name) {
                auto *stage = dynamic_cast<TPAllreduceStage *>(graph.getNode(name)->stage.get());
                if (!stage) throw std::logic_error("DeepSeek-V4 verifier rows lost their collective stage " + name);
                (void)stage->declareInlineTransport(static_cast<std::size_t>(input.seq_len));
                return stage;
            };
            firstRows->attentionSum = deepseek4::InlineSum::of(inlineRows(recorded.projection_sum_node));
            if (layer.layer != core_.config().pp_layer_offset + core_.config().n_layers - 1) (void)inlineRows(recorded.ffn_sum_node);
        }
        const auto joinFirstHalf = [&] {
            deepseek4::joinDeepSeekV4VerifierFirstHalf(graph, layer.device, input.seq_len, edges, firstRows);
        };
        if (hasDenseAttentionTP())
        {
            const auto &recorded = layer_frontiers_.at(layer.layer);
            const auto &plan = core_.config().moe.routed_expert_plan;
            const bool mapped = plan && deepseek4::MappedShardDomain::bind(*plan).has_value();
            // The complete trunk of a sharded layer exists only after its FFN sum.
            // The next ingress, or the head, folds it and observes it for DSpark.
            if (layer.layer > 0)
            {
                const auto liveRange = input.sequence_lengths_device
                    ? std::optional<DeviceRowRange>(DeviceRowRange::deviceCounted(input.seq_len, input.sequence_lengths_device))
                    : std::nullopt;
                deepseek4::lowerPriorFFNIntoIngress(graph, composer.ref(layer.input_boundary),
                    composer.ref(recorded.q_norm_rope_node),
                    mapped ? composer.ref(layer_frontiers_.at(layer.layer - 1).combine_node) : GraphNodeRef{},
                    layerTape(layer.layer - 1, liveRange ? &*liveRange : nullptr));
            }
            joinFirstHalf();
            deepseek4::PostAttentionFrontier frontiers{
                .attentionWrite = composer.ref(layer.attention_terminal), .ffnWrite = composer.ref(layer.ffn_terminal),
                .projectionSum = composer.ref(recorded.projection_sum_node), .ffnSum = composer.ref(recorded.ffn_sum_node)};
            if (mapped)
                frontiers.mapped = deepseek4::PostAttentionFrontier::Mapped{
                    composer.ref(recorded.local_fragments_node), composer.ref(recorded.shared_partial_node),
                    composer.ref(recorded.ordered_return_node), composer.ref(recorded.combine_node)};
            deepseek4::lowerExactVerifierPostAttention(graph, layer.device, input.seq_len, frontiers, {}, secondRows);
            if (mapped && ownsHeterogeneousTicketBoundary(graph.nativeCaptureEnvelope()))
                lowerCUDATicketCohortReturn(graph, recorded.ffn_prefix,
                    input.sequence_lengths_device
                        ? DeviceRowRange::deviceCounted(input.seq_len, input.sequence_lengths_device)
                        : DeviceRowRange::fullyActive(input.seq_len));
            return;
        }
        joinFirstHalf();
        const auto liveRange = input.sequence_lengths_device
            ? std::optional<DeviceRowRange>(DeviceRowRange::deviceCounted(input.seq_len, input.sequence_lengths_device))
            : std::nullopt;
        deepseek4::lowerExactVerifierPostAttention(graph, layer.device, input.seq_len,
            {{}, composer.ref(projection), composer.ref(layer.attention_terminal), composer.ref(layer.ffn_terminal)},
            layerTape(layer.layer, liveRange ? &*liveRange : nullptr));
        return;
    }
    if (hasDenseAttentionTP() && layer.device.is_cuda())
    {
        const auto &input = core_.modelForwardInput();
        const bool declaration = input.graph_submission_intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration;
        if (declaration && input.execution_phase != ForwardExecutionPhase::Prefill)
        {
            // The resident decode kernels do not exist in this graph, so nothing else names their persistent banks.
            if (layer.device.is_cuda() && input.execution_phase == ForwardExecutionPhase::Decode &&
                input.execution_role == ForwardExecutionRole::MainInference && layer.layer == core_.config().pp_layer_offset)
            {
                const auto &hw = cudaHardwareMetadata().at(layer.device.ordinal);
                deepseek4::declareDecodeFlowWorkspace(graph, input, GraphComposer(graph).ref(layer.ffn_terminal), hw.sm_major, hw.sm_minor);
            }
            return;
        }
        auto &recorded = layer_frontiers_.at(layer.layer);
        const GraphComposer composer(graph);
        const auto &cfg = core_.config();
        const bool mapped = cfg.moe.routed_expert_plan &&
            deepseek4::MappedShardDomain::bind(*cfg.moe.routed_expert_plan).has_value();
        deepseek4::PostAttentionFrontier frontiers{
            .attentionWrite = composer.ref(layer.attention_terminal), .ffnWrite = composer.ref(layer.ffn_terminal),
            .projectionSum = composer.ref(recorded.projection_sum_node), .ffnSum = composer.ref(recorded.ffn_sum_node)};
        if (mapped)
            frontiers.mapped = deepseek4::PostAttentionFrontier::Mapped{
                composer.ref(recorded.local_fragments_node), composer.ref(recorded.shared_partial_node),
                composer.ref(recorded.ordered_return_node), composer.ref(recorded.combine_node)};
        if (declaration)
        {
            deepseek4::declareCountedRoundedPostWorkspace(graph, input, frontiers, countedRoutedArithmetic());
            return;
        }
        const auto rows = core_.modelExtensionRows(input.seq_len, layer.device);
        const auto *const positions = static_cast<const std::int32_t *>(input.position_ids_device);
        auto prefill = chunkRows(input, layer.device, positions);
        if (prefill && serving_body_) prefill->seats = servingSeats(layer.layer);
        const auto decode = deepseek4::ExactDecodeRow::from(&input, layer.device, rows, positions);
        if (!prefill && !decode)
            throw std::invalid_argument("DeepSeek-V4 dense TP post-attention requires its original exact row owner");
        frontiers.visit = deepseek4::GridVisitBinding::admit(cfg, *core_.arena(), layer.device, layer.layer,
            prefill ? deepseek4::GridPhase::Prefill : deepseek4::GridPhase::Decode);
        if (frontiers.visit && recorded.terminal_row) frontiers.visit->keepTerminalRow();
        if (prefill)
        {
            prefill->routedArithmetic = countedRoutedArithmetic();
            prefill->bf16Trunk = prefill->routedArithmetic == deepseek4::CountedRoutedArithmetic::GroupedBF16;
            prefill->terminalTrunk = layer.layer == cfg.pp_layer_offset + cfg.n_layers - 1;
            if (prefill->bf16Trunk)
            {
                const auto sumStage = [&](const std::string &name) {
                    const auto *node = graph.getNode(name);
                    auto *stage = node ? dynamic_cast<TPAllreduceStage *>(node->stage.get()) : nullptr;
                    if (!stage) throw std::logic_error("DeepSeek-V4 BF16 sums lost their collective stage " + name);
                    return stage;
                };
                const auto &attentionRows = sumStage(recorded.projection_sum_node)->params().live_rows;
                prefill->bf16AttentionBlock = attentionRows && attentionRows->payload() == NativeRowPayload::PackedBF16Sum;
                if (!prefill->terminalTrunk)
                {
                    // The next layer's pre-attention kernel adds both halves. The FP32 sum behind the last layer fills the whole bank.
                    auto &packed = *sumStage(recorded.ffn_sum_node);
                    bindPackedSum(packed, prefill->rows);
                    (void)packed.declareInlineBank();
                }
            }
            prefill->denseGrid = deepseek4::requireDensePrefillLayerGrid(graph, composer.ref(recorded.q_norm_rope_node), *prefill);
        }
        if (decode && !mapped)
        {
            // Both one-row sums sit between two resident kernels of this participant. Let those kernels carry them:
            // the producer pushes each finished column and the consumer adds in rank order. A separate transport
            // kernel costs two launch boundaries and starts only after the producer's slowest block. Behind the last
            // layer the terminal head is that consumer.
            const auto inlineSum = [&](const std::string &name) {
                auto *stage = dynamic_cast<TPAllreduceStage *>(graph.getNode(name)->stage.get());
                if (!stage) throw std::logic_error("DeepSeek-V4 decode lost its collective stage " + name);
                (void)stage->declareInlineTransport();
            };
            inlineSum(recorded.projection_sum_node);
            inlineSum(recorded.ffn_sum_node);
        }
        if (layer.layer > core_.config().pp_layer_offset)
            deepseek4::lowerPriorFFNIntoIngress(graph, composer.ref(layer.input_boundary),
                composer.ref(recorded.q_norm_rope_node),
                mapped ? composer.ref(layer_frontiers_.at(layer.layer - 1).combine_node) : GraphNodeRef{},
                prefill ? layerTape(layer.layer - 1, &prefill->rows) : std::nullopt);
        if (prefill)
        {
            // Preserve the original Wo sum as the collective boundary. The local
            // projection retires the raw ring after the last sparse reader.
            const auto raw = composer.ref(recorded.raw_store_node);
            const deepseek4::AttentionProjectionFrontier output{composer.ref(recorded.wo_a_node), composer.ref(recorded.wo_b_node),
                frontiers.projectionSum, frontiers.attentionWrite, raw};
            using Region = deepseek4::NativeAttentionRegion;
            std::optional<GraphNodeRef> index;
            if (cfg.deepseek_v4->layer(layer.layer).ratio == 4) index.emplace(composer.ref(recorded.shortlist_node));
            std::optional<Region::PeerStripe> peer;
            if (prefill->denseGrid->exchangesShortlist())
                peer.emplace(Region::PeerStripe{static_cast<ILocalTPContext *>(cfg.tp_ctx), static_cast<int>(cfg.local_rank)});
            recorded.attention_node = deepseek4::lowerNativeAttention(graph, deepseek4::AttentionIngressRows{*prefill},
                {index, composer.ref(recorded.attention_node), raw,
                    Region::RawPublication::WithinOutputProjection, peer, {}, frontiers.visit, recorded.terminal_row},
                &output, composer.ref(recorded.q_norm_rope_node)).name();
        }
        if (decode)
        {
            const auto raw = composer.ref(recorded.raw_store_node);
            const deepseek4::AttentionProjectionFrontier output{composer.ref(recorded.wo_a_node), composer.ref(recorded.wo_b_node),
                frontiers.projectionSum, frontiers.attentionWrite, raw};
            std::optional<GraphNodeRef> index;
            const auto &m = *cfg.deepseek_v4;
            const int ratio = m.layer(layer.layer).ratio;
            if (ratio == 4) index.emplace(composer.ref(recorded.shortlist_node));
            const auto bindings = core_.layerWeightBindingsForGraph(layer.layer);
            const auto &w = bindings.deepseek_v4;
            const auto encoding = [](const WeightBinding *weight) {
                if (!weight || !weight->tensor)
                    throw std::invalid_argument("DeepSeek-V4 fixed attention lost an original projection");
                return weight->tensor->native_type();
            };
            deepseek4::IngressSources sources;
            visitDeepSeekV4HopperIngressSources(w, ratio, [&](deepseek4::HopperIngressRole role, const WeightBinding *weight) {
                sources.bind(role, encoding(weight));
            });
            const auto &hw = cudaHardwareMetadata().at(layer.device.ordinal);
            const auto layout = deepseek4::decodeAttentionLayout(DeepSeekV4MemoryGeometry::fromConfig(m),
                attentionShard(layer.device), ratio, cfg.max_seq_len, stateLayout(), hw.sm_major, hw.sm_minor, hw.sm_count,
                deepseek4::requiresGroupedRoutedPrefillWorkspace(countedRoutedArithmetic()),
                deepseek4::HopperIngressPlan::resolve(sources.formats()).kernel(), encoding(w.output_a), encoding(w.output_b));
            if (!layout) throw std::invalid_argument("DeepSeek-V4 fixed TP pre-sum lost its shard or score bank");
            const deepseek4::NativeAttentionRegion region{.indexer = index, .sparse = composer.ref(recorded.attention_node),
                .raw = raw, .rawPublication = deepseek4::NativeAttentionRegion::RawPublication::WithinOutputProjection,
                .decodeLayout = layout, .visit = frontiers.visit};
            recorded.attention_node = deepseek4::lowerNativeAttention(graph, deepseek4::AttentionIngressRows{*decode},
                region, &output, composer.ref(recorded.q_norm_rope_node)).name();
        }
        if (prefill && recorded.terminal_row)
            prefill->rows = DeviceRowRange::deviceCounted(prefill->rows.physicalRows(), recorded.terminalCount());
        deepseek4::lowerPackedPostAttention(graph, prefill ? deepseek4::AttentionIngressRows{*prefill}
                                                         : deepseek4::AttentionIngressRows{*decode},
            frontiers, deepseek4::PostAttentionBoundary::LocalIntermediateShard);
        // Validate and contract the original raw fragment producer first. The
        // authority alone imports mapped returns; peers retain their publication.
        if (mapped && ownsHeterogeneousTicketBoundary(graph.nativeCaptureEnvelope()))
            lowerCUDATicketCohortReturn(graph, recorded.ffn_prefix, prefill ? prefill->rows : DeviceRowRange::fullyActive(1));
        else if (mapped && prefill)
        {
            auto *publisher = dynamic_cast<MoECanonicalRouteReduceStage *>(
                graph.getNode(recorded.ordered_return_node)->stage.get());
            if (!publisher) throw std::logic_error("DeepSeek-V4 cohort lost its original peer publisher");
            publisher->bindCohortPublicationRows(prefill->rows);
        }
        return;
    }
    const bool hosted = hostedDispatchTopologyForForward(layer.device).has_value();
    const bool resident = declaresResidentLocalWholeExperts(layer.device);
    if (!hosted && !resident && !capturesCUDATape()) return;
    const auto &input = core_.modelForwardInput();
    std::span<const int> tapeLayers;
    if (capturesCUDATape() && input.execution_phase == ForwardExecutionPhase::Prefill &&
        input.graph_submission_intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration)
        tapeLayers = cuda_prefill_tape_->manifest().targetLayers();
    const auto tapeLayer = std::ranges::lower_bound(tapeLayers, layer.layer);
    const bool hasTape = tapeLayer != tapeLayers.end() && *tapeLayer == layer.layer;
    if (!hosted && !resident)
    {
        if (hasTape) throw std::invalid_argument("DeepSeek-V4 native prefill tape requires the original resident local FFN");
        return;
    }
    if (hosted && !ownsHeterogeneousTicketBoundary(graph.nativeCaptureEnvelope()))
        throw std::logic_error("DeepSeek-V4 admitted hosted layer has no original captured ticket boundary");
    const auto stageRows = core_.modelExtensionRows(input.seq_len, layer.device);
    const auto *const positions = static_cast<const std::int32_t *>(input.position_ids_device);
    const auto decode = deepseek4::ExactDecodeRow::from(&input, layer.device, stageRows, positions);
    auto prefill = deepseek4::ExactPrefillIngressRows::from(&input, layer.device, stageRows, positions);
    if (prefill && serving_body_) prefill->seats = servingSeats(layer.layer);
    if (!decode && !prefill)
        throw std::invalid_argument("DeepSeek-V4 hosted post requires the original ordinary decode or counted prefill row owner");
    std::optional<deepseek4::DSparkPrefillHCTapeBinding> tape;
    if (hasTape)
    {
        constexpr auto root = BufferId::DSPARK_CONTEXT_CAPTURE;
        auto *const tensor = dynamic_cast<TensorBase *>(core_.arena()->getTensor(root));
        if (hosted || !prefill || decode || !tensor)
            throw std::invalid_argument("DeepSeek-V4 native prefill tape lost the original counted local publication edge");
        tape.emplace(deepseek4::DSparkPrefillHCTapeBinding{{*tensor, root}, cuda_prefill_tape_->manifest().window(),
            static_cast<int>(tapeLayers.size()), static_cast<int>(tapeLayer - tapeLayers.begin()), prefill->rows.captureIdentity()});
    }
    const auto &recorded = layer_frontiers_.at(layer.layer);
    const GraphComposer composer(graph);
    deepseek4::lowerPackedPostAttention(graph, decode ? deepseek4::AttentionIngressRows{*decode}
                                                      : deepseek4::AttentionIngressRows{*prefill},
        {composer.ref(recorded.wo_a_node), composer.ref(recorded.wo_b_node),
            composer.ref(layer.attention_terminal), composer.ref(layer.ffn_terminal), {}},
        // The SAME family->boundary mapping the fingerprint resolver
        // uses. Identical on this path: dense TP returned above; here hosted_fwd
        // or resident_fwd holds; hosted_fwd implies the hosted family (forward
        // gates subsume the config-only family predicate) and resident_fwd
        // implies the resident family, whose plan-absence condition excludes the
        // hosted family - exactly one holds, so the value equals the family
        // predicate result the fingerprint consumes.
        postAttentionBoundaryFamily(layer.device).value(), std::move(tape));
#else
    (void)graph;
    (void)layer;
#endif
}
ComputeGraph DeepSeekV4Graph::buildFFNGraph(const LayerWeights &layer, ActivationBuffers &buffers, int layer_idx,
    int seq_len, int batch_size, DeviceId device, void *device_state_publication_stream,
    const std::int32_t *sequence_lengths_device, const std::int32_t *absolute_position_ids_device)
{
    const auto *capture = std::get_if<CaptureManifest>(&cpu_capture_);
    const bool capturesLayer = capture && std::ranges::binary_search((*capture)->targetLayers(), layer_idx);
    if (capturesLayer && (batch_size != 1 || device != core_.config().default_device))
        throw std::invalid_argument("DeepSeek-V4 CPU HC tape requires its original single participant");
    const auto recorded = layer_frontiers_.find(layer_idx);
    if (recorded != layer_frontiers_.end() && recorded->second.terminal_row) sequence_lengths_device = recorded->second.terminalCount();
    auto graph = moe_.buildFFNGraph(layer, buffers, layer_idx, seq_len, batch_size, device,
        device_state_publication_stream, sequence_lengths_device, absolute_position_ids_device);
    if (!capturesLayer) return graph;
    const auto &input = core_.modelForwardInput();
    const auto retention = input.execution_phase == ForwardExecutionPhase::Prefill &&
        input.execution_role == ForwardExecutionRole::MainInference
        ? deepseek4::DSparkCPUCaptureRows::CommittedSuffix : deepseek4::DSparkCPUCaptureRows::FixedRows;
    const auto rows = core_.modelExtensionRows(seq_len, device);
    std::optional<NativeIntInput> liveRows;
    if (rows.liveRows)
    {
        const auto *native = std::get_if<NativeIntInput>(&rows.liveRows->value);
        if (!native || retention != deepseek4::DSparkCPUCaptureRows::CommittedSuffix)
            throw std::invalid_argument("DeepSeek-V4 CPU HC tape cannot infer an independent live row count");
        liveRows = *native;
    }
    auto *tape = buffers.get(BufferId::DSPARK_CONTEXT_CAPTURE);
    if (!buffers.current_hidden || !tape || core_.arena()->getTensor(BufferId::DSPARK_CONTEXT_CAPTURE) != tape)
        throw std::invalid_argument("DeepSeek-V4 CPU HC tape lost its original FFN trunk or arena root");
    (void)deepseek4::appendDSparkCPUTargetHCCapture(graph, layer_idx, **capture, device, seq_len, core_.config().deepseek_v4->hcMult(),
        retention, {*buffers.current_hidden, buffers.idFor(BufferId::HIDDEN_STATE)}, {*tape, BufferId::DSPARK_CONTEXT_CAPTURE},
        liveRows);
    return graph;
}
} // namespace llaminar2
