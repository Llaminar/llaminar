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
#include "DeepSeekV4Graph.h"
#include "models/deepseek4/DeepSeekV4ResidentRoots.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "execution/prefix_cache/PrefixCacheFingerprint.h"
#include "loaders/DeepSeekV4SharedFP8WeightRole.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "DeepSeekV4DSparkCPUTargetCapture.h"
#include "DeepSeekV4DSparkCPUAcceptedState.h"
#include "DeepSeekV4DSparkCommittedContextGraph.h"
#include "DeepSeekV4DSparkCUDACommittedContext.h"
#include "kernels/deepseek4/DeepSeekV4DSparkGenerationDecision.h"
#include "loaders/ModelContext.h"
#include "execution/local_execution/graph/DeviceRequestQueryBinding.h"
#include "DeepSeekV4VerifierAttentionGraph.h"
#include "DeepSeekV4VerifierBankPublicationStage.h"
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
DeepSeekV4Graph::DeepSeekV4Graph(const GraphConfig &config, std::shared_ptr<IMPIContext> mpi)
    : Qwen35MoEGraph(config, std::move(mpi))
{
    if (!config_.deepseek_v4)
        throw std::invalid_argument("DeepSeek-V4 graph requires an authenticated deepseek4 GGUF configuration");
    if (config_.default_device.is_rocm())
        throw std::invalid_argument(deepseek4::kROCmUnimplemented);
    // The original directory has already resolved the arithmetic family.
    // Freeze it on the CUDA owner before any graph or prefix identity is
    // built; host execution keeps its ordinary original-weight arithmetic.
    if (!config_.default_device.is_cuda()) config_.deepseek4_head_mix_arithmetic=PrefillProjectionArithmetic::Ordinary;
    else if (config_.deepseek4_head_mix_arithmetic==PrefillProjectionArithmetic::Ordinary)
        throw std::invalid_argument("DeepSeek-V4 CUDA graph lacks its original terminal HC arithmetic family");
    if (const auto &verifier = config_.deepseek_v4_verifier)
    {
        if (!(config_.default_device.is_cpu() || config_.default_device.is_cuda()) || verifier->geometry().device != config_.default_device ||
            !config_.grouped_mtp_verifier || !config_.compute_all_position_logits ||
            config_.attention_state_owner != AttentionStateOwner::ModelBanks || config_.live_mtp_request_batch_condition ||
            config_.tp_ctx || config_.pp_layer_offset != 0 || !config_.pp_contexts.empty() ||
            config_.n_layers != config_.deepseek_v4->layers() ||
            verifier->bankLayout().contextLimit() != config_.max_seq_len ||
            verifier->bankLayout().rawWindow() != config_.deepseek_v4->window())
            throw std::invalid_argument("DeepSeek-V4 verifier requires one original target and exact grouped logits admission");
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
    auto schema = Qwen35MoEGraph::getSchema();
    schema.name = architectureName();
    applyDeepSeekV4BufferLayout(schema, deepseek4::graphPromptImageLayout(config_),
        coreAttentionActivationLayout(config_.attention_state_owner, config_.default_device));
    bindDeepSeekV4ResidentRoots(schema, graphProjectionOwnership(config_));
    return schema;
}

bool DeepSeekV4Graph::hasDenseAttentionTP() const
{
    return config_.tp_config && config_.tp_config->worldSize() > 1;
}

DeepSeekV4AttentionShard DeepSeekV4Graph::attentionShard(DeviceId device) const
{
    const auto model = DeepSeekV4MemoryGeometry::fromConfig(*config_.deepseek_v4);
    if (!hasDenseAttentionTP())
        return DeepSeekV4TensorParallelGeometry::partition(model, 1).shard(0);
    const auto &assignment = config_.tp_config->forRank(config_.local_rank);
    if (assignment.device != device || assignment.head_count != config_.local_n_heads ||
        assignment.kv_head_count != config_.local_n_kv_heads)
        throw std::invalid_argument("DeepSeek-V4 graph differs from its retained TP participant");
    const auto partition = DeepSeekV4TensorParallelGeometry::partition(model, config_.tp_config->worldSize());
    return partition.shardForAssignment(assignment);
}

GraphResolverConfig DeepSeekV4Graph::getResolverConfig(int seq_len) const
{
    auto resolver = Qwen35MoEGraph::getResolverConfig(seq_len);
    const auto model = DeepSeekV4MemoryGeometry::fromConfig(*config_.deepseek_v4)
        .withIndexerStorage(deepseek4::indexerStorage(countedRoutedArithmetic()));
    const int rows = std::max(resolver.seq_len, config_.max_activation_rows);
    applyDeepSeekV4BufferGeometry(resolver, model, rows, config_.max_seq_len, attentionShard(config_.default_device));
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
         std::holds_alternative<CPUPairedDefinitionRetired>(cpu_capture_)) && arena != arena_)
        throw std::invalid_argument("DeepSeek-V4 paired HC tape cannot rebind the admitted arena");
    Qwen35MoEGraph::setArena(arena);
    for (const auto &entry : deepSeekV4BufferDeclarations())
    {
        buffers_.layer_buffers.extensions.erase(entry.id);
        if (arena)
            if (auto *view = dynamic_cast<TensorBase *>(arena->getTensor(entry.id)))
                buffers_.layer_buffers.extensions.emplace(entry.id, view);
    }
}

void DeepSeekV4Graph::sealCPUTargetCapture(CaptureManifest manifest)
{
    if (!std::holds_alternative<std::monostate>(cpu_capture_) || !manifest || !arena_ || !arena_->isAllocated() ||
        !config_.default_device.is_cpu() || config_.tp_ctx || config_.pp_layer_offset != 0 || !config_.pp_contexts.empty() ||
        !model_ctx_ || model_ctx_->concreteLoader().dsparkManifest() != manifest.get() ||
        model_ctx_->concreteLoader().predictorMaterialization() != SharedPredictorMaterialization::Active ||
        manifest->hidden() != config_.deepseek_v4->hidden() || manifest->targetLayers().back() >= config_.deepseek_v4->layers())
        throw std::invalid_argument("DeepSeek-V4 CPU HC tape requires its original admitted active pair before forward construction");
    constexpr auto role = BufferId::DSPARK_CONTEXT_CAPTURE;
    auto *root = dynamic_cast<TensorBase *>(arena_->getTensor(role));
    if (!root || root->transferStorageOwner() != root || root->home_device() != config_.default_device ||
        root->native_type() != TensorType::FP32 || root->shape() !=
            std::vector<std::size_t>{static_cast<std::size_t>(manifest->window()), static_cast<std::size_t>(manifest->captureWidth())})
        throw std::invalid_argument("DeepSeek-V4 CPU HC tape lacks its admitted FP32 root");
    buffers_.layer_buffers.extensions.insert_or_assign(role, root);
    cpu_capture_.emplace<CaptureManifest>(std::move(manifest));
}

void DeepSeekV4Graph::sealCPUPairedPrefill(std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> sidecar)
{
    if (!sidecar || !arena_ || !arena_->isAllocated() || config_.deepseek_v4_verifier ||
        config_.default_device != sidecar->device() || config_.max_seq_len > sidecar->manifest().contextLimit())
        throw std::invalid_argument("DeepSeek-V4 CPU paired prefill requires its original admitted ordinary target");
    for (const auto &entry : deepseek4::makeDSparkCPUPairedContextWorkspace(sidecar->manifest(), sidecar->device()))
    {
        const auto *root = dynamic_cast<const TensorBase *>(arena_->getTensor(entry.id));
        const auto type = entry.descriptor.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32;
        if (!root || root->home_device() != sidecar->device() || root->transferStorageOwner() != root || !root->raw_data() ||
            root->native_type() != type || root->shape() != entry.descriptor.shape)
            throw std::invalid_argument("DeepSeek-V4 CPU paired prefill lacks its exact prepared context root");
    }
    sealCPUTargetCapture(CaptureManifest(sidecar, &sidecar->manifest()));
    cpu_prefill_sidecar_ = std::move(sidecar);
}

GraphArenaStorageEntry DeepSeekV4Graph::declareCUDAPrefillHCTape(
    const deepseek4::DeepSeekV4DSparkManifest &manifest, DeviceId device)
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

void DeepSeekV4Graph::sealCUDAPrefillHCTape(std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> sidecar)
{
#ifdef HAVE_CUDA
    if (!sidecar || cuda_prefill_tape_ || !std::holds_alternative<std::monostate>(cpu_capture_) || !arena_ || !arena_->isAllocated() ||
        !config_.deepseek_v4 || !config_.default_device.is_cuda() || sidecar->device() != config_.default_device || config_.tp_ctx ||
        config_.pp_layer_offset != 0 || !config_.pp_contexts.empty() || config_.moe.routed_expert_plan ||
        config_.moe.owner_participant_count > 1 || config_.n_layers != config_.deepseek_v4->layers() || !model_ctx_ ||
        model_ctx_->concreteLoader().dsparkManifest() != &sidecar->manifest() ||
        model_ctx_->concreteLoader().predictorMaterialization() != SharedPredictorMaterialization::Active ||
        sidecar->manifest().hidden() != config_.deepseek_v4->hidden() ||
        config_.max_seq_len > sidecar->manifest().contextLimit() ||
        sidecar->manifest().targetLayers().back() >= config_.n_layers)
        throw std::invalid_argument("DeepSeek-V4 native prefill HC tape needs its original admitted singleton pair before forward construction");
    const auto preparation = model_ctx_->nativeContextPreparation();
    const auto decl = declareCUDAPrefillHCTape(sidecar->manifest(), sidecar->device());
    const auto *root = dynamic_cast<const TensorBase *>(arena_->getTensor(decl.id));
    if (!preparation || !arena_->usesPhysicalMemoryAuthority(*preparation->memory()) || !root || root->is_view() ||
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

void DeepSeekV4Graph::sealCUDAPairedPrefill(std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> sidecar)
{
    if (!sidecar || !arena_ || !arena_->isAllocated() || !model_ctx_)
        throw std::invalid_argument("DeepSeek-V4 paired CUDA prefill needs an original admitted model and arena");
    const auto ring = deepseek4::DSparkCUDACommittedContext::declareRing(sidecar->manifest(), sidecar->device());
    const auto source = model_ctx_->nativeContextPreparation();
    const auto *root = dynamic_cast<const TensorBase *>(arena_->getTensor(ring.id));
    if (!source || !root || root->native_type() != TensorType::INT32 || root->shape() != ring.descriptor.shape)
        throw std::invalid_argument("DeepSeek-V4 paired CUDA prefill needs its exact original packed ring root");
    TransferEngine::instance().requireGPUActivationRoot(*root, *source->memory(), sidecar->device());
    sealCUDAPrefillHCTape(std::move(sidecar));
    cuda_prefill_publication_ = CUDAPrefillPublication::JoinedContext;
}

void DeepSeekV4Graph::retireCPUPairedPrefill() noexcept
{
    if (!cpu_prefill_sidecar_) return;
    cpu_prefill_sidecar_.reset();
    cpu_capture_.emplace<CPUPairedDefinitionRetired>();
}

void DeepSeekV4Graph::requireOriginalCUDAPrefillTapeInput(const ForwardInput &input) const
{
    if (input.execution_role != ForwardExecutionRole::MainInference || input.device != config_.default_device ||
        !input.device_state_publication_stream || !input.kv_cache || !devicePrefillChunkOwnsInput(input))
        throw std::invalid_argument("DeepSeek-V4 native prefill HC tape requires its original counted CUDA ticket");
    const auto request = DeviceRequestQueryBinding::fromArena(*arena_, input.device);
    const auto &chunk = *input.device_prefill_chunk;
    using B = BufferId;
    const auto ingress = [&](B role, int words) {
        const auto tensor = arena_->getSharedTensor(role);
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
    const DeepSeekV4Config &model, const deepseek4::DeepSeekV4VerifierWorkspace &pending)
{
    const auto &geometry = pending.geometry();
    const auto device = geometry.device;
    if (!device.is_cuda() || geometry.maxRows <= 0 ||
        geometry.heads != model.heads() || geometry.headDim != model.headDim() ||
        pending.bankLayout().layers() != static_cast<std::size_t>(model.layers()))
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
    BufferArena &arena, std::shared_ptr<const deepseek4::DeepSeekV4VerifierWorkspace> pending) const
{
    const auto device = config_.default_device;
    if (!device.is_cuda() || !arena_ || !model_ctx_ || !prepared_weight_store_ ||
        config_.deepseek_v4_verifier || !pending || pending->geometry().device != device ||
        pending->bankLayout().contextLimit() != config_.max_seq_len)
        throw std::invalid_argument("DeepSeek-V4 exact CUDA verifier requires its original prepared target and matching layout");
    auto grouped = config_;
    grouped.grouped_mtp_verifier = true;
    grouped.compute_all_position_logits = true;
    grouped.deepseek_v4_verifier = std::move(pending);
    auto builder = std::make_unique<DeepSeekV4Graph>(grouped, mpi_ctx_);
    builder->setModelContext(model_ctx_);
    builder->setWeightBindings(weight_bindings_);
    builder->setPreparedWeightStore(prepared_weight_store_);
    builder->setArena(&arena);
    auto bindings = buffers_;
    const auto root = [&](BufferId id) {
        auto *tensor = dynamic_cast<TensorBase *>(arena.getTensor(id));
        if (!tensor || tensor->home_device() != device || tensor->transferStorageOwner() != tensor ||
            tensor->native_type() != TensorType::FP32 || !tensor->gpu_data_ptr())
            throw std::invalid_argument(std::string("DeepSeek-V4 exact CUDA verifier lost its admitted FP32 root ") + bufferIdName(id));
        return tensor;
    };
    bindings.logits = root(BufferId::ALL_POSITION_LOGITS);
    for (auto id : {BufferId::MOE_EXPERT_INDICES, BufferId::MOE_EXPERT_WEIGHTS,
                    BufferId::MOE_COMBINED_OUTPUT, BufferId::MOE_SHARED_EXPERT_OUTPUT})
        bindings.layer_buffers.extensions.insert_or_assign(id, root(id));
    builder->setBuffers(bindings);
    if (cuda_prefill_tape_)
    {
        constexpr auto id = BufferId::DSPARK_CONTEXT_CAPTURE;
        if (arena.getTensor(id) != arena_->getTensor(id))
            throw std::invalid_argument("DeepSeek-V4 verifier must borrow the original target HC tape root");
        builder->sealCUDAPrefillHCTape(cuda_prefill_tape_);
    }
    return builder;
}

const std::int32_t *DeepSeekV4Graph::cudaAcceptedCounts() const
{
    const auto device = config_.default_device;
    if (!device.is_cuda() || !arena_ || !config_.deepseek_v4_verifier)
        throw std::invalid_argument("DeepSeek-V4 accepted CUDA bank leaf requires its exact verifier builder");
    const auto *root = dynamic_cast<const TensorBase *>(arena_->getTensor(BufferId::DSPARK_VERIFY_ACCEPTED_COUNTS));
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
    if (!state || &state->cache() != &cache || state->device() != config_.default_device ||
        !cache.deviceSequenceCachedTokenCountPtr())
        throw std::invalid_argument("DeepSeek-V4 accepted frontier requires its original CUDA cache");
    if (!cache.advanceRecurrentSequenceState(config_.n_layers - 1, 1, counts + 1,
            config_.deepseek_v4_verifier->geometry().maxRows, stream))
        throw std::runtime_error("DeepSeek-V4 cache rejected its accepted CUDA frontier");
}

ComputeGraph DeepSeekV4Graph::buildCUDAAcceptedBankLeaf(const IKVCache &cache) const
{
    const auto *counts = cudaAcceptedCounts();
    const auto device = config_.default_device;
    auto stage = deepseek4::DeepSeekV4VerifierBankPublicationStage::fromOriginalCache(
        *arena_, *config_.deepseek_v4_verifier, cache,
        {device, cache.deviceSequenceCachedTokenCountPtr(), counts, counts + 1});
    ComputeGraph graph;
    const auto name = stage->name();
    graph.addNode(name, std::move(stage), device);
    graph.setTerminalNode(name);
    return graph;
}

std::vector<ComputeGraph> DeepSeekV4Graph::buildCUDAExactVerifierFamily(IKVCache &cache, void *stream)
{
    const auto &layout = config_.deepseek_v4_verifier;
    const auto device = config_.default_device;
    if (!device.is_cuda() || !layout || !arena_ || !stream)
        throw std::invalid_argument("DeepSeek-V4 exact CUDA verifier family requires its admitted builder and stream");
    const auto width = layout->geometry().maxRows;
    const auto inputRoot = [&](BufferId id) {
        auto *root = dynamic_cast<TensorBase *>(arena_->getTensor(id));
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

ComputeGraph DeepSeekV4Graph::buildForwardGraph(const ForwardInput &input, ForwardOutput &output)
{
    if (std::holds_alternative<CPUPairedDefinitionRetired>(cpu_capture_))
        throw std::logic_error("DeepSeek-V4 CPU paired forward definition has retired");
    const bool grouped = input.execution_role == ForwardExecutionRole::GroupedMTPVerifier;
    const auto &verifier = config_.deepseek_v4_verifier;
    if (grouped != static_cast<bool>(verifier))
        throw std::invalid_argument("DeepSeek-V4 grouped verifier requires its explicit exact target builder");
    if (verifier &&
        (input.execution_phase != ForwardExecutionPhase::Decode || input.batch_size != 1 ||
         input.seq_len <= 0 || input.seq_len > verifier->geometry().maxRows ||
         (input.bucket_seq_len > 0 && input.bucket_seq_len != input.seq_len) ||
         (input.real_seq_len > 0 && input.real_seq_len != input.seq_len) ||
         input.position_policy != ForwardPositionPolicy::ExplicitRows ||
         input.sequence_lengths || input.sequence_lengths_device || input.device != verifier->geometry().device ||
         (input.device.is_cuda() ? (!input.token_ids_device || !input.position_ids_device || !input.device_state_publication_stream || input.token_ids || input.position_ids)
                                 : (!input.token_ids || !input.position_ids || input.device_state_publication_stream)) ||
         !input.kv_cache || input.rehydrate_prefix_runtime_on_device))
        throw std::invalid_argument("DeepSeek-V4 verifier forward needs exact explicit rows and its original committed cache");
    if (cuda_prefill_tape_ && input.execution_phase == ForwardExecutionPhase::Prefill &&
        input.graph_submission_intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration)
        requireOriginalCUDAPrefillTapeInput(input);
    const bool pairedPrefill = cpu_prefill_sidecar_ && input.execution_phase == ForwardExecutionPhase::Prefill;
    if (pairedPrefill &&
        (input.execution_role != ForwardExecutionRole::MainInference || input.batch_size != 1 ||
         input.device != config_.default_device || input.seq_len <= 0 || input.seq_len > config_.max_seq_len ||
         (input.real_seq_len > 0 && input.real_seq_len != input.seq_len) ||
         (input.bucket_seq_len > 0 && input.bucket_seq_len != input.seq_len) ||
         input.position_policy != ForwardPositionPolicy::ExplicitRows || !input.position_ids || input.position_ids_device ||
         input.sequence_lengths || input.sequence_lengths_device || input.device_state_publication_stream))
        throw std::invalid_argument("DeepSeek-V4 CPU paired prefill requires the original exact, unpadded host position rows");
    if (std::holds_alternative<std::monostate>(cpu_capture_)) cpu_capture_.emplace<UnpairedDefinitionStarted>();
    auto graph = Qwen35MoEGraph::buildForwardGraph(input, output);
    if (pairedPrefill)
    {
        // The normal terminal already depends on both selected HC producers.
        // Only the same source position suffix may enter the paired draft ring.
        using B = BufferId;
        const auto root = [&](B role) -> TensorBase & { return dynamic_cast<TensorBase &>(*arena_->getTensor(role)); };
        deepseek4::appendDSparkCPUCommittedPrefillSuffix(graph, cpu_prefill_sidecar_, input.seq_len,
            {{root(B::DSPARK_CONTEXT_CAPTURE), B::DSPARK_CONTEXT_CAPTURE},
             {root(B::DSPARK_CONTEXT_PROJECTED), B::DSPARK_CONTEXT_PROJECTED},
             {root(B::DSPARK_CONTEXT_LATENT), B::DSPARK_CONTEXT_LATENT},
             Qwen4ExpNativeIntInput{input.device, input.position_ids, static_cast<std::size_t>(input.seq_len)},
             {root(B::DSPARK_RING), B::DSPARK_RING}});
    }
    if (cuda_prefill_publication_ == CUDAPrefillPublication::JoinedContext &&
        input.execution_phase == ForwardExecutionPhase::Prefill &&
        input.graph_submission_intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration)
        appendCUDAPairedPrefill(graph, input);
    return graph;
}

void DeepSeekV4Graph::appendCUDAPairedPrefill(ComputeGraph &graph, const ForwardInput &input) const
{
    const auto predecessor = graph.terminalNode();
    const auto *edge = graph.getNode(predecessor);
    if (!edge || edge->device != input.device || !input.kv_cache || !input.kv_cache->auxiliaryState() ||
        input.kv_cache->first_layer_index() != 0 || input.kv_cache->n_layers() != config_.n_layers)
        throw std::invalid_argument("DeepSeek-V4 paired CUDA prefill cannot replace its original target/cache authority");
    auto context = deepseek4::DSparkCUDACommittedContext::makeStage(cuda_prefill_tape_, *arena_, input.seq_len);
    const auto contextName = context->name();
    graph.addNode(contextName, std::move(context), input.device);
    graph.addDependency(contextName, predecessor);

    // Every selected HC store precedes the original terminal. The paired
    // context store must complete before the sole cache frontier is visible.
    using B = BufferId;
    using Stage = DeepSeekV4PrimitiveStage;
    const auto bind = [&](B id) { return Qwen4ExpIntInput{Qwen4ExpIntBinding{
        dynamic_cast<TensorBase &>(*arena_->getTensor(id)), id}}; };
    const auto terminal = "layer" + std::to_string(config_.n_layers - 1) + "_sequence_frontier";
    graph.addNode(terminal, std::make_unique<Stage>(Stage::Params{.device_id = input.device,
        .rows = {input.seq_len, bind(B::PREFILL_CHUNK_GEOMETRY)},
        .operation = Stage::AdvanceSequenceFrontier{input.kv_cache, config_.n_layers - 1, bind(B::PREFILL_CHUNK_POSITION_IDS)}}), input.device);
    graph.addDependency(terminal, contextName);
    graph.setTerminalNode(terminal);
}

void DeepSeekV4Graph::initializeCacheAuxiliaryState(IKVCache &cache, void *publicationStream)
{
    if (config_.deepseek_v4_verifier)
        throw std::logic_error("DeepSeek-V4 verifier borrows the ordinary cache; it cannot attach another state owner");
    const auto *hybrid = dynamic_cast<const IHybridKVCache *>(&cache);
    if (config_.attention_state_owner != AttentionStateOwner::ModelBanks || !hybrid ||
        hybrid->kvLayerCount() != 0 || hybrid->gdnLayerCount() != 0 || cache.n_layers() != config_.n_layers ||
        cache.first_layer_index() != config_.pp_layer_offset || cache.auxiliaryState())
        throw std::invalid_argument("DeepSeek-V4 requires its frontier-only cache of model_state layers");
    const DeviceId device = config_.default_device;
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
        auto *bank = buffers_.layer_buffers.get(role);
        if (!bank)
            throw std::invalid_argument(std::string("DeepSeek-V4 is missing admitted state bank ") + bufferIdName(role));
        TransferEngine::prepareDeviceOutput(bank, device, publicationStream);
        kernels->zeroBank(bank->gpu_data_ptr(), bank->size_bytes(), publicationStream);
        TransferEngine::publishDeviceWrite(bank, device, publicationStream);
    }
    // Append-only pools need no zeroing (frontiers hide unwritten rows), but
    // prefix restore writes them, so they must exist before attachment.
    for (const BufferId role : {BufferId::DSV4_COMP_POOL, BufferId::DSV4_IDX_POOL})
        if (auto *pool = buffers_.layer_buffers.get(role))
            TransferEngine::prepareDeviceOutput(pool, device, publicationStream);
    attachAuxiliaryState(cache, publicationStream);
}

void DeepSeekV4Graph::attachAuxiliaryState(IKVCache &cache, void *publicationStream) const
{
    const auto &m = *config_.deepseek_v4;
    const auto storage = deepseek4::indexerStorage(countedRoutedArithmetic());
    const auto layout = deepSeekV4StateLayout(m, 1, config_.max_seq_len, storage);
    const auto root = [&](BufferId role) -> TensorBase * {
        auto *tensor = buffers_.layer_buffers.get(role);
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
    auto geometry = deepSeekV4ArchiveGeometry(m, config_.max_seq_len, storage);
    std::vector<Owner::Layer> layers;
    for (int il = 0; il < m.layers(); ++il)
    {
        const int ratio = m.layer(il).ratio;
        Owner::Layer entry;
        entry.layer = config_.pp_layer_offset + il;
        entry.ring = bank(BufferId::DSV4_RAW_RING, layout.rawRingWordOffset(il));
        if (ratio != 0)
        {
            const auto state = layout.compStateElementOffset(m, il);
            entry.compKV = bank(BufferId::DSV4_COMP_RING_KV, state);
            entry.compScore = bank(BufferId::DSV4_COMP_RING_SCORE, state);
            entry.compPool = bank(BufferId::DSV4_COMP_POOL, layout.compPoolWordOffset(m, il));
        }
        if (ratio == 4)
        {
            const auto state = layout.indexerStateElementOffset(m, il);
            entry.idxKV = bank(BufferId::DSV4_IDX_RING_KV, state);
            entry.idxScore = bank(BufferId::DSV4_IDX_RING_SCORE, state);
            entry.idxPool = bank(BufferId::DSV4_IDX_POOL, layout.indexerPoolWordOffset(m, il));
        }
        layers.push_back(entry);
    }
    cache.attachAuxiliaryState(std::make_unique<Owner>(Owner::Params{
        .cache = cache, .device = config_.default_device, .geometry = std::move(geometry),
        .layers = std::move(layers)}), publicationStream);
}

std::optional<IGraphBuilder::PromptEmbeddingBank> DeepSeekV4Graph::promptEmbeddingBank() const
{
    if (!deepseek4::graphAdmitsPromptImages(config_))
        return std::nullopt;
    auto *rows = buffers_.layer_buffers.get(BufferId::DSV4_IMAGE_BANK);
    auto *map = buffers_.layer_buffers.get(BufferId::DSV4_IMAGE_ROW_MAP);
    if (!rows || !map)
        throw std::invalid_argument("DeepSeek-V4 vision checkpoint is missing its admitted image bank or row map");
    PromptEmbeddingBank bank{rows, map, config_.d_model, std::nullopt};
    if (!hasDenseAttentionTP())
        return bank;
    // Dense TP: the sealed publication names the original roster. Its first
    // member is the continuation GPU that owns the single tower; every member
    // receives the live rows through the same native LocalTP communicator
    // that carries the text collectives.
    const auto &tp = *config_.tp_config;
    auto *local = config_.tp_ctx && config_.tp_ctx->isLocal() ? static_cast<ILocalTPContext *>(config_.tp_ctx) : nullptr;
    if (!local || local->degree() != tp.worldSize() || config_.tp_device_idx < 0 ||
        config_.tp_device_idx >= tp.worldSize() || tp.forRank(config_.tp_device_idx).device != config_.default_device ||
        !config_.default_device.is_cuda())
        throw std::invalid_argument("DeepSeek-V4 TP prompt-image publication requires its original native CUDA roster");
    bank.peer = PromptEmbeddingPeerRoute{.context = local, .participant = config_.tp_device_idx,
        .participants = tp.worldSize(), .root = 0, .root_device = tp.forRank(0).device,
        .device = config_.default_device};
    return bank;
}

void DeepSeekV4Graph::appendPrefixCacheFingerprintMaterial(PrefixFingerprintMaterial &material) const
{
    Qwen35MoEGraph::appendPrefixCacheFingerprintMaterial(material);
    // Only the sealed TP image contract adds a field. Text TP and the
    // singleton are unchanged, so their published archives stay valid. The
    // projector itself is provenance of each image row hash, not of the
    // text-only prefix, so text archives remain shareable across projectors.
    if (hasDenseAttentionTP() && deepseek4::graphAdmitsPromptImages(config_))
        material.topology.push_back({"dsv4.prompt_image_publication", "rooted_broadcast"});
    // The durable prefill-arithmetic identity is resolved from the same family
    // predicates and role rules the selector sites consume (no second table).
    // CPU participants emit nothing (byte-identical material); every CUDA
    // DeepSeek-V4 family carries its member values, so older keys miss.
    // config_.default_device is the orchestrator's own device:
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
    if (config_.default_device.is_cuda())
        appendDeepSeekV4HeadMixArithmeticFingerprintField(material.runtime, config_.deepseek4_head_mix_arithmetic);
    if (config_.default_device.is_cuda() && config_.deepseek_v4)
    {
        // S3: the hook only gathers facts; the pure header function composes
        // the values (the same function the device-free tests call).
        const auto roster = deepSeekV4PrefillArithmeticRosterFacts();
        const auto family = config_.deepseek_v4_verifier ? deepseek4::CountedRoutedArithmetic::ExactQ8 : countedRoutedArithmetic();
        appendDeepSeekV4HCMixerFingerprintField(material.runtime, deepseek4::prefillHCMixerArithmetic(family));
        if (const auto values = deepseek4::deepSeekV4PrefillArithmeticFieldValues(roster))
            appendDeepSeekV4PrefillArithmeticFingerprintFields(material.runtime,
                (*values)[0], (*values)[1], (*values)[2], deepseek4::deepSeekV4PrefillRouterArithmeticFieldValue(roster),
                deepseek4::resolveSharedArithmetic(config_.default_device, "deepseek4", family));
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
            deepseek4::IngressSources::appendPrefix(material.runtime, config_.deepseek_v4->layers(), [&](int layer) {
                const auto weights = layerWeightBindingsForGraph(layer);
                deepseek4::IngressSources sources;
                visitDeepSeekV4HopperIngressSources(weights.deepseek_v4,config_.deepseek_v4->layer(layer).ratio,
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
            const auto &m = *config_.deepseek_v4;
            for (int layer = 0; layer < m.layers() && !hasCompressed; ++layer)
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
    const auto resolved = config_.deepseek_v4_routed_prefill_arithmetic;
    if (deepseek4::requiresGroupedRoutedPrefillWorkspace(resolved) &&
        (config_.deepseek_v4_verifier || !hasDenseAttentionTP() || !config_.deepseek_v4 ||
            !config_.deepseek_v4->groupedRoutedPrefillEncodings()))
        throw std::logic_error("DeepSeek-V4 grouped routed graph lost its admitted source or native TP owner");
    return resolved;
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
    const auto device = config_.default_device;
    if (!device.is_cuda())
        return roster;
    // Row authority per builder config: a verifier config names the
    // exact-verifier lane (Original members + the native verifier triplet); a
    // main MTP config keeps the counted main-lane family (MTP-ness and
    // verifier-ness are separately hashed by material.mtp). No
    // builder-config field identifies a draft-only config (see the header
    // note); draft lanes share the config-level family and are never claimed
    // counted (7.2 iv residual; 7.9 states NOT DETERMINED + consequence).
    const bool verifier_config = config_.deepseek_v4_verifier != nullptr;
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
    for (int rank = 0; rank < static_cast<int>(config_.tp_config->worldSize()); ++rank)
        roster.push_back(fact_for(config_.tp_config->forRank(rank).device));
    return roster;
#endif
}

deepseek4::ImageSentinelIds DeepSeekV4Graph::imageSentinelIds() const
{
    if (!deepseek4::graphAdmitsPromptImages(config_)) return {};
    return {deepseek4::kImageSentinelBase, deepseek4::kImageSentinelCount};
}

std::optional<Qwen4ExpIntInput> DeepSeekV4Graph::imageTokens(int rows, DeviceId device) const
{
    if (!deepseek4::graphAdmitsPromptImages(config_)) return std::nullopt;
    const auto &input = modelForwardInput();
    const auto *tokens = device.is_gpu() ? static_cast<const std::int32_t *>(input.token_ids_device)
                                         : reinterpret_cast<const std::int32_t *>(input.token_ids);
    if (!tokens)
        throw std::invalid_argument("DeepSeek-V4 vision attention requires execution-device token ids");
    return Qwen4ExpIntInput(Qwen4ExpNativeIntInput{device, tokens, static_cast<std::size_t>(rows)});
}

DeepSeekV4StateLayout DeepSeekV4Graph::stateLayout() const
{
    const auto &m = *config_.deepseek_v4;
    auto layout = deepSeekV4StateLayout(m, 1, config_.max_seq_len,
        deepseek4::indexerStorage(countedRoutedArithmetic()));
    // The admitted score scratch fixes the bounded indexer pass height.
    const auto *scores = buffers_.layer_buffers.get(BufferId::DSV4_IDX_SCORES);
    if (!scores)
        throw std::invalid_argument("DeepSeek-V4 graph requires its admitted indexer score scratch");
    if (scores->numel() % static_cast<std::size_t>(layout.csaPoolRows) != 0)
        throw std::logic_error("DeepSeek-V4 indexer score scratch is not a whole number of pool rows");
    layout.indexerScoreRows = static_cast<int>(scores->numel() / static_cast<std::size_t>(layout.csaPoolRows));
    return layout;
}

ComputeGraph DeepSeekV4Graph::buildAttentionGraph(
    const LayerWeights &layer, ActivationBuffers &buffers, int layer_idx, int seq_len, int batch_size,
    IKVCache *kv_cache, const int *position_ids, DeviceId device, const std::vector<int> *sequence_lengths,
    const void *position_ids_device, const int32_t *sequence_lengths_device)
{
    (void)sequence_lengths;
    (void)sequence_lengths_device; // Row counts come from modelExtensionRows (one row authority).
    if (batch_size != 1)
        throw std::invalid_argument("DeepSeek-V4 graphs currently admit exactly one request per graph");
    if (device.is_rocm())
        throw std::invalid_argument(deepseek4::kROCmUnimplemented);
    const auto &m = *config_.deepseek_v4;
    const auto &policy = m.layer(layer_idx);
    const int rows = seq_len * batch_size;
    const std::string prefix = "layer" + std::to_string(layer_idx) + "_";
    const auto bindings = layerWeightBindingsForGraph(layer_idx);
    const auto &w = bindings.deepseek_v4;
    const bool tp = hasDenseAttentionTP();
    const auto shard = attentionShard(device);
    bool workspace_declaration = false;
    if (tp)
    {
        const auto request = deepseek4::OrdinaryResidentRequest::from(config_.max_request_count, config_.mtp);
        if (request && forward_input_construction_)
            workspace_declaration = request->declaresWorkspace(modelForwardInput());
        if (!device.is_cuda() || !config_.tp_ctx || !config_.tp_ctx->isLocal() || !config_.moe.routed_expert_plan ||
            config_.tp_ctx->backend() != CollectiveBackendType::NCCL || config_.tp_ctx->degree() != config_.tp_config->worldSize() ||
            config_.pp_layer_offset != 0 || !config_.pp_contexts.empty() || config_.n_layers != m.layers() ||
            !request || !forward_input_construction_ || (!workspace_declaration && !request->admits(modelForwardInput())))
            throw std::invalid_argument("DeepSeek-V4 sharded attention requires an ordinary full-depth captured CUDA continuation");
        const auto domain = deepseek4::DenseCUDADomain::bind(*config_.moe.routed_expert_plan, DeepSeekV4MemoryGeometry::fromConfig(m));
        if (domain.domain().participants.size() != static_cast<std::size_t>(config_.tp_config->worldSize()) ||
            !std::equal(domain.domain().participants.begin(), domain.domain().participants.end(), config_.tp_config->assignments().begin(),
                [](const auto &endpoint, const auto &assignment) { return endpoint.toLocalDeviceId() == assignment.device; }))
            throw std::invalid_argument("DeepSeek-V4 dense attention requires the original ExpertOverlay member order");
    }
    ComputeGraph graph;
    if (workspace_declaration)
        graph.markWorkspaceDeclaration();

    auto read = addPreAttentionNorm(graph, prefix, buffers, layer.attn_norm, rows, layer_idx, device);
    if (!read)
        throw std::logic_error("DeepSeek-V4 attention requires a residual-trunk read");
    const std::string normalized = read->terminal();
    const auto stage_rows = modelExtensionRows(rows, device);

    const auto *positions_data = device.is_gpu() ? static_cast<const std::int32_t *>(position_ids_device)
                                                 : reinterpret_cast<const std::int32_t *>(position_ids);
    if (!positions_data)
        throw std::invalid_argument("DeepSeek-V4 attention requires row positions on its execution device");
    const Qwen4ExpIntInput positions(Qwen4ExpNativeIntInput{device, positions_data, static_cast<std::size_t>(rows)});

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
        return Qwen4ExpFloatBinding{tensor(role), buffers.idFor(role), element_offset * sizeof(float)};
    };
    const auto i32 = [&](BufferId role) { return Qwen4ExpIntBinding{tensor(role), buffers.idFor(role)}; };
    if (const auto &verifier = config_.deepseek_v4_verifier)
    {
        const auto *owned = kv_cache ? dynamic_cast<const DeepSeekV4AuxiliaryState *>(kv_cache->auxiliaryState()) : nullptr;
        if (stage_rows.liveRows || !arena_ || !prepared_weight_store_ || !owned || owned->device() != device ||
            verifier->geometry().device != device || owned->archiveGeometry().contextTokens != verifier->bankLayout().contextLimit() ||
            owned->archiveGeometry().layers.size() != verifier->bankLayout().layers())
            throw std::invalid_argument("DeepSeek-V4 verifier lost the original cache, arena or exact-row owner");
        const auto original = owned->readLayer(layer_idx);
        if (!original)
            throw std::invalid_argument("DeepSeek-V4 verifier has no original committed layer region");
        const auto id = [&](BufferId role) { return buffers.idFor(role); };
        // The parent publishes these same explicit positions from the
        // pre-transaction frontier before entering any layer.
        const auto projected = deepseek4::appendDeepSeekV4VerifierAttentionLayer(graph, *arena_, *verifier, m, layer_idx,
            original->participantLayer, *original, w, *prepared_weight_store_, rows, {device, positions_data, 1},
            {device, positions_data, static_cast<std::size_t>(rows)},
            {id(BufferId::NORMALIZED), id(BufferId::DSV4_QR), id(BufferId::DSV4_Q), id(BufferId::K_PROJ),
             id(BufferId::DSV4_IDX_Q), id(BufferId::DSV4_IDX_W), id(BufferId::DSV4_ATTN), id(BufferId::DSV4_OA),
             id(BufferId::ATTN_PROJ)}, normalized);
        const auto terminal = addBranchBlockWrite(graph, std::move(*read), buffers, projected.output);
        graph.setTerminalNode(terminal);
        return graph;
    }
    const auto layout = stateLayout();
    const auto gain = [&](const WeightBinding *binding, const char *name) {
        if (!binding || !binding->tensor)
            throw std::invalid_argument(std::string("DeepSeek-V4 layer is missing ") + name);
        return Qwen4ExpImmutableWeightBinding(*binding->tensor);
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
            .prepared_ref = preparedRefForGraphWeight(weight, device),
            .prepared_store = prepared_weight_store_,
        };
        graph.addNode(node, ComputeStageFactory::createGEMM(params), device);
        graph.addDependency(node, dependency);
        return node;
    };
    using Stage = DeepSeekV4PrimitiveStage;
    const auto prim = [&](const std::string &node, Stage::Operation operation,
                          std::initializer_list<std::string> dependencies) {
        graph.addNode(node, std::make_unique<Stage>(Stage::Params{
            .device_id = device, .mpi_ctx = mpi_ctx_.get(), .rows = stage_rows, .operation = std::move(operation)}),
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

    // ---------------------------------------------------------------- raw kv (QAT FP8 nope + BF16 rope)
    const auto kv = gemm(prefix + "kv", w.kv, BufferId::NORMALIZED, BufferId::K_PROJ, normalized);
    const auto kv_rope = prim(prefix + "kv_norm_rope", Stage::HeadNormRope{1, hd, true, eps,
        gain(w.kv_norm, "attn_kv_a_norm"), policy.rope, false, deepseek4::ActivationQuant::FP8NopeBF16Rope, positions,
        f32(BufferId::K_PROJ)}, {kv});
    std::vector<std::string> attention_dependencies{q_rope, kv_rope};
    std::vector<std::string> bank_writers;
    const auto i32at = [&](BufferId role, std::size_t words) {
        return Qwen4ExpIntBinding{tensor(role), buffers.idFor(role), words * sizeof(std::int32_t)};
    };

    // ---------------------------------------------------------------- compressor + indexer
    const auto decode_row = deepseek4::ExactDecodeRow::from(
        forward_input_construction_, device, stage_rows, positions_data);
    const auto carry_policy = deepseek4::compressedStateCarryPolicy(decode_row);
    const int terminal_layer = config_.pp_layer_offset + config_.n_layers - 1;
    const bool pairedFrontier = cuda_prefill_publication_ == CUDAPrefillPublication::JoinedContext &&
        forward_input_construction_ && modelForwardInput().execution_phase == ForwardExecutionPhase::Prefill &&
        modelForwardInput().graph_submission_intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration;
    const bool standaloneFrontier = kv_cache && device.is_gpu() && layer_idx == terminal_layer && !pairedFrontier;
#ifdef HAVE_CUDA
    const GraphComposer composer(graph);
    auto prefill_rows = deepseek4::ExactPrefillIngressRows::from(
        forward_input_construction_, device, stage_rows, positions_data);
    using GridControl = deepseek4::cuda::DenseTPPrefillGridControl;
    const bool fusedWo = tp && prefill_rows && !workspace_declaration && !standaloneFrontier &&
        rows >= static_cast<int>(deepseek4::kSplitOutputRows / 2) && deepseek4::kDeepSeekV4HopperSplitCompiled &&
        deepseek4::cuda::prefillDecodedKVArithmetic() == deepseek4::DecodedSparseQP::RoundedBF16 &&
        (policy.ratio == 0 || policy.ratio == 4 || policy.ratio == 128) && device.is_cuda() &&
        cudaHardwareMetadata().at(device.ordinal).sm_major == 9 && cudaHardwareMetadata().at(device.ordinal).sm_minor == 0 &&
        w.output_a && w.output_a->tensor && w.output_b && w.output_b->tensor &&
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
    if (tp && prefill_rows)
    {
        const auto family = countedRoutedArithmetic();
        const bool direct = policy.ratio == 4 &&
            deepseek4::prefillIndexerArithmetic(family) == deepseek4::IndexerArithmetic::HopperDirectQuery;
        const auto image = deepseek4::indexQueryImage(direct, direct &&
            deepseek4::HopperIngressPlan::resolve(ingressFormats()).kernel() == deepseek4::HopperIngressKernel::HotBF16);
        const auto sparse = deepseek4::sparseQueryImage(family == deepseek4::CountedRoutedArithmetic::GroupedBF16,
            fusedWo && policy.ratio != 0, shard.head_count, hd, layout.kv.ropeDim);
        const auto cut = !fusedWo ? GridControl::WoCut::ProjectionNode :
            sparse == deepseek4::SparseQueryImage::TransposedBF16 ? GridControl::WoCut::FusedTransposed :
            GridControl::WoCut::FusedSparse;
        prefill_rows->denseGrid = std::make_shared<GridControl>(device, prefill_rows->rows, prefill_rows->positions,
            policy.ratio == 4, cut, family, image);
    }
    // The trunk policy is cohort-wide. Only the first ingress and terminal post cross its FP32 boundary.
    if (prefill_rows)
        prefill_rows->bf16Trunk = tp && !workspace_declaration &&
            countedRoutedArithmetic() == deepseek4::CountedRoutedArithmetic::GroupedBF16;
    // The same boundary policy is used by retained admission and the
    // prefix identity resolver. Decode, verifier and draft never enter here.
    if (prefill_rows)
        prefill_rows->queryArithmetic = deepseek4::deepSeekV4QueryPrefillPolicy(tp
            ? deepseek4::PostAttentionBoundary::LocalIntermediateShard
            : hostedDispatchTopologyForForward(device).has_value() ? deepseek4::PostAttentionBoundary::ColocatedCPU
                                                                   : deepseek4::PostAttentionBoundary::DeviceOnly);
    if (deepseek4::kDeepSeekV4HopperSplitCompiled && workspace_declaration && tp &&
        modelForwardInput().execution_phase == ForwardExecutionPhase::Prefill)
    {
        const auto formats = ingressFormats();
        deepseek4::declareCountedAttentionIngressWorkspace(graph, modelForwardInput(), composer.ref(normalized),
            composer.ref(q_a), composer.ref(q_a_norm), composer.ref(q_b), formats);
    }
    std::optional<deepseek4::DecodeIngressRegion> ingress;
    std::optional<GraphNodeRef> shortlist;
    if (decode_row || prefill_rows)
        ingress = deepseek4::DecodeIngressRegion{composer.ref(normalized), composer.ref(q_a), composer.ref(q_a_norm),
            composer.ref(q_b), composer.ref(q_rope), composer.ref(kv), composer.ref(kv_rope), std::nullopt, std::nullopt};
#endif
    const auto compressedBank = [&](const std::string &name, const std::string &kv_dependency,
                                    const std::string &score_dependency, Stage::CompressorPool operation) {
        operation.carry = carry_policy;
        return deepseek4::appendCompressedStatePublication(graph, prefix + name,
            {.device = device, .mpi = mpi_ctx_.get(), .rows = stage_rows, .pool = std::move(operation)},
            kv_dependency, score_dependency);
    };
    std::optional<Qwen4ExpIntBinding> pool;
    std::optional<Qwen4ExpIntBinding> selected;
    int pool_rows = 1;
    if (policy.ratio != 0)
    {
        const deepseek4::CompressorGeometry geometry{policy.ratio, hd,
            policy.ratio == 4 ? layout.csaPoolRows : layout.hcaPoolRows, deepseek4::CompressedStream::Attention,
            policy.rope.ropeDim};
        pool_rows = geometry.poolRows;
        const auto state_offset = layout.compStateElementOffset(m, layer_idx);
        const auto pool_offset = layout.compPoolWordOffset(m, layer_idx);
        const auto c_kv = gemm(prefix + "comp_kv", w.compressor.kv, BufferId::NORMALIZED, BufferId::DSV4_COMP_KV, normalized);
        const auto c_sc = gemm(prefix + "comp_gate", w.compressor.gate, BufferId::NORMALIZED, BufferId::DSV4_COMP_SCORE, normalized);
#ifdef HAVE_CUDA
        if (ingress) ingress->compressor = deepseek4::DecodeCompressorRegion{composer.ref(c_kv), composer.ref(c_sc)};
#endif
        const auto ape = gain(w.compressor.ape, "attn_compressor_ape");
        const auto compressed = compressedBank("comp", c_kv, c_sc, {geometry, positions,
            f32(BufferId::DSV4_COMP_KV), f32(BufferId::DSV4_COMP_SCORE), ape,
            f32(BufferId::DSV4_COMP_RING_KV, state_offset), f32(BufferId::DSV4_COMP_RING_SCORE, state_offset),
            gain(w.compressor.norm, "attn_compressor_norm"), eps, policy.rope,
            i32at(BufferId::DSV4_COMP_POOL, pool_offset)});
#ifdef HAVE_CUDA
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
            const deepseek4::CompressorGeometry indexer_geometry{4, ihd, layout.csaPoolRows,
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
#ifdef HAVE_CUDA
            if (ingress) ingress->indexer = deepseek4::DecodeIndexerRegion{
                {composer.ref(i_kv), composer.ref(i_sc)}, composer.ref(i_w), composer.ref(i_q), composer.ref(i_q_rope)};
#endif
            const auto i_ape = gain(w.indexer_compressor.ape, "indexer_compressor_ape");
            const auto indexer = compressedBank("idx", i_kv, i_sc, {indexer_geometry, positions,
                f32(BufferId::DSV4_IDX_KV), f32(BufferId::DSV4_IDX_SCORE), i_ape,
                f32(BufferId::DSV4_IDX_RING_KV, istate), f32(BufferId::DSV4_IDX_RING_SCORE, istate),
                gain(w.indexer_compressor.norm, "indexer_compressor_norm"), eps, policy.rope,
                i32at(BufferId::DSV4_IDX_POOL, ipool)});
#ifdef HAVE_CUDA
            if (ingress)
                ingress->indexer->compressor.publication = deepseek4::CompactStateRegion{
                    composer.ref(indexer.pool), composer.ref(indexer.carry)};
#endif
            if (indexer.carry != indexer.pool) bank_writers.push_back(indexer.carry);
            const float weight_scale = 1.0f / std::sqrt(static_cast<float>(ihd) * static_cast<float>(m.indexerHeads()));
            std::optional<Qwen4ExpFloatBinding> scores;
            if (device.is_gpu()) scores = f32(BufferId::DSV4_IDX_SCORES);
            const auto topk = prim(prefix + "idx_topk", Stage::IndexerTopK{m.indexerHeads(), layout.indexer, 4,
                m.indexerTopK(), layout.csaPoolRows, layout.indexerScoreRows, weight_scale, positions,
                f32(BufferId::DSV4_IDX_Q), f32(BufferId::DSV4_IDX_W), i32at(BufferId::DSV4_IDX_POOL, ipool), scores,
                i32(BufferId::DSV4_IDX_SELECTED), config_.max_seq_len}, {i_q_rope, i_w, indexer.pool});
#ifdef HAVE_CUDA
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
    std::optional<Qwen4ExpFloatBinding> split_decode_partial;
    if (device.is_cuda() && forward_input_construction_ &&
        modelForwardInput().execution_phase == ForwardExecutionPhase::Decode &&
        modelForwardInput().execution_role == ForwardExecutionRole::MainInference)
        split_decode_partial = f32(BufferId::DSV4_ATTN_PARTIAL);
    graph.addNode(prefix + "attention", std::make_unique<Stage>(Stage::Params{
        .device_id = device, .mpi_ctx = mpi_ctx_.get(), .rows = stage_rows,
        .operation = Stage::SparseAttention{shard.head_count, layout.kv, m.window(), policy.ratio, m.indexerTopK(), pool_rows,
            access, 1.0f / std::sqrt(static_cast<float>(hd)), policy.rope, positions, f32(BufferId::DSV4_Q),
            f32(BufferId::K_PROJ), raw_ring, pool, selected, gain(w.sinks, "attn_sinks"), f32(BufferId::DSV4_ATTN),
            split_decode_partial, imageTokens(rows, device), imageSentinelIds()}}),
        device);
    for (const auto &dependency : attention_dependencies) graph.addDependency(prefix + "attention", dependency);
    // The window ring is overwritten only after attention read the previous window.
    const auto raw_store = prim(prefix + "raw_store", Stage::RawStore{layout.kv, m.window(), positions,
        f32(BufferId::K_PROJ), raw_ring}, {prefix + "attention"});
    bank_writers.push_back(raw_store);

    // The cache owns no DeepSeek-V4 payload; the terminal layer publishes the
    // forward's real rows to its device frontier exactly once (GPU). CPU
    // execution keeps positions in the orchestrator's host state.
    if (standaloneFrontier && !(tp && decode_row))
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

    auto attentionResult = wo_b;
    if (tp)
    {
        attentionResult = prefix + "wo_b_sum";
        auto sum = createTPAllreduceStage(&tensor(BufferId::ATTN_PROJ), static_cast<std::size_t>(rows) * m.hidden(),
            device, layer_idx, true, attentionResult, buffers.idFor(BufferId::ATTN_PROJ), {}, "fp32");
#ifdef HAVE_CUDA
        if (fusedWo && prefill_rows && prefill_rows->bf16Trunk)
            bindPackedSum(dynamic_cast<TPAllreduceStage &>(*sum), prefill_rows->rows);
#endif
        GraphComposer tpComposer(graph);
        (void)tpComposer.add({.name = attentionResult, .stage = std::move(sum), .device = device,
            .data_deps = {tpComposer.ref(wo_b)}});
        // The frontier is a cache publication, not a local arithmetic role. In
        // fixed TP decode the previous attention exit is inside the new body;
        // publish once at its exit, still before the explicit collective.
        if (standaloneFrontier && decode_row)
        {
            const auto retirement = prim(prefix + "sequence_frontier",
                Stage::AdvanceSequenceFrontier{kv_cache, layer_idx, positions}, {wo_b});
            graph.addDependency(attentionResult, retirement);
        }
    }
    const auto terminal = addBranchBlockWrite(graph, std::move(*read), buffers, attentionResult);
#ifdef HAVE_CUDA
    // Workspace-family construction precedes the device row publication.
    // Quote the dedicated stage's bank here without inventing a live owner
    // or lowering an executable stand-in for either Wo projection.
    if (tp && device.is_cuda() && forward_input_construction_ && !config_.deepseek_v4_verifier &&
        modelForwardInput().graph_submission_intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration &&
        modelForwardInput().execution_phase == ForwardExecutionPhase::Prefill)
    {
        graph.markWorkspaceDeclaration();
        deepseek4::declareCountedAttentionOutputWorkspace(graph, device, rows, composer.ref(wo_a), composer.ref(wo_b));
    }
    if (workspace_declaration && tp && modelForwardInput().execution_phase == ForwardExecutionPhase::Prefill)
        deepseek4::declareCountedDecodedKVWorkspace(graph, device, composer.ref(prefix + "attention"));
    if (ingress)
        deepseek4::lowerAttentionIngress(graph, decode_row ? deepseek4::AttentionIngressRows{*decode_row}
                                                          : deepseek4::AttentionIngressRows{*prefill_rows},
            std::move(*ingress));
    const bool resident_layer = tp || hostedDispatchTopologyForForward(device).has_value() || declaresResidentLocalWholeExperts(device);
    if (tp && !workspace_declaration && !decode_row && !prefill_rows)
        throw std::invalid_argument("DeepSeek-V4 dense TP capture requires the original decode or counted prefill owner");
    // A counted local attention region has the original row authority even
    // when the later expert service is a separate MPI ticket. If no resident
    // post owns this complete projection, contract wo_a/wo_b and the raw
    // publication together before the original HC consumer.
    const bool standalone_counted_output = prefill_rows && !resident_layer;
    std::optional<deepseek4::AttentionProjectionFrontier> tpProjection;
    if (tp && !workspace_declaration)
        tpProjection.emplace(deepseek4::AttentionProjectionFrontier{composer.ref(wo_a), composer.ref(wo_b),
            composer.ref(attentionResult), composer.ref(terminal), composer.ref(raw_store)});
    // The local TP fixed row contracts after the prior reduced FFN publication
    // is attached. Until then retain its declared inputs and both sum edges.
    if (prefill_rows || (decode_row && resident_layer && !tp))
        deepseek4::lowerNativeAttention(graph, decode_row ? deepseek4::AttentionIngressRows{*decode_row}
                                                          : deepseek4::AttentionIngressRows{*prefill_rows},
            {shortlist, composer.ref(prefix + "attention"), composer.ref(raw_store),
             (tp || standalone_counted_output) ? deepseek4::NativeAttentionRegion::RawPublication::WithinOutputProjection
                                               : deepseek4::NativeAttentionRegion::RawPublication::WithinAttention,
             fusedWo && shortlist && prefill_rows->denseGrid->sparseImage() == deepseek4::SparseQueryImage::TransposedBF16 &&
             rows >= 8 * config_.tp_ctx->degree() && layout.indexer.fp8() && layout.csaPoolRows > 512 && layout.indexerScoreRows >= 8
               ? std::optional{deepseek4::NativeAttentionRegion::Stripe{static_cast<ILocalTPContext *>(config_.tp_ctx),
                     static_cast<int>(config_.local_rank),i32(BufferId::DSV4_ROUTE_IDS)}} : std::nullopt},
            fusedWo ? &tpProjection.value() : nullptr);
    // A non-executable declaration contributes the staging/collective geometry
    // before device row owners exist. It can never submit the primitive nodes.
    if (tpProjection && !fusedWo && !decode_row)
        deepseek4::lowerAttentionProjectionPartial(graph, decode_row ? deepseek4::AttentionIngressRows{*decode_row}
                                                                     : deepseek4::AttentionIngressRows{*prefill_rows}, *tpProjection);
    else if (standalone_counted_output)
        deepseek4::lowerCountedLocalAttentionOutput(graph, *prefill_rows,
            {composer.ref(wo_a), composer.ref(wo_b), {}, composer.ref(terminal), composer.ref(raw_store)});
    else if (decode_row && !resident_layer)
        deepseek4::lowerDecodeOutput(graph, *decode_row, composer.ref(wo_a), composer.ref(wo_b), composer.ref(terminal));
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
#ifdef HAVE_CUDA
    if (!device.is_cuda() || config_.moe.routed_expert_plan ||
        config_.pp_layer_offset != 0 || !config_.pp_contexts.empty() ||
        (config_.tp_ctx && config_.tp_ctx->degree() != 1) || hasDenseAttentionTP() || config_.moe.owner_participant_count > 1 || !config_.deepseek_v4 || config_.n_layers != config_.deepseek_v4->layers())
        return false;
    return deepseek4::OrdinaryResidentRequest::from(config_.max_request_count, config_.mtp).has_value() ||
        config_.deepseek_v4_verifier != nullptr;
#else
    (void)device;
    return false;
#endif
}

bool DeepSeekV4Graph::declaresResidentLocalWholeExperts(DeviceId device) const
{
#ifdef HAVE_CUDA
    if (!declaresResidentLocalWholeExpertsFamily(device) || !forward_input_construction_)
        return false;
    if (config_.deepseek_v4_verifier)
    {
        const auto &input = modelForwardInput();
        return input.execution_role == ForwardExecutionRole::GroupedMTPVerifier && input.batch_size == 1 &&
            input.seq_len > 0 && input.seq_len <= config_.deepseek_v4_verifier->geometry().maxRows;
    }
    const auto request = deepseek4::OrdinaryResidentRequest::from(config_.max_request_count, config_.mtp);
    return request && request->admits(modelForwardInput());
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

void DeepSeekV4Graph::postLayerComposition(ComputeGraph &graph, const LayerComposition &layer)
{
#ifdef HAVE_CUDA
    if (config_.deepseek_v4_verifier && layer.device.is_cuda())
    {
        const auto &input = modelForwardInput();
        const GraphComposer composer(graph);
        const auto projection = deepseek4::deepSeekV4VerifierProjectionPrefix(layer.layer) + "wo_b";
        std::optional<deepseek4::DSparkPrefillHCTapeBinding> tape;
        if (cuda_prefill_tape_)
        {
            const auto &manifest = cuda_prefill_tape_->manifest();
            const auto layers = manifest.targetLayers();
            const auto selected = std::ranges::lower_bound(layers, layer.layer);
            if (selected != layers.end() && *selected == layer.layer)
            {
                constexpr auto id = BufferId::DSPARK_CONTEXT_CAPTURE;
                auto &root = dynamic_cast<TensorBase &>(*arena_->getTensor(id));
                tape.emplace(deepseek4::DSparkPrefillHCTapeBinding{{root, id}, manifest.window(),
                    static_cast<int>(layers.size()), static_cast<int>(selected - layers.begin()), std::nullopt});
            }
        }
        deepseek4::lowerExactVerifierPostAttention(graph, layer.device, input.seq_len,
            {{}, composer.ref(projection), composer.ref(layer.attention_terminal), composer.ref(layer.ffn_terminal)}, std::move(tape));
        return;
    }
    if (hasDenseAttentionTP())
    {
        const auto &input = modelForwardInput();
        const bool declaration = input.graph_submission_intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration;
        if (declaration && input.execution_phase != ForwardExecutionPhase::Prefill) return;
        const auto prefix = "layer" + std::to_string(layer.layer) + "_";
        const GraphComposer composer(graph);
        const bool mapped = config_.moe.routed_expert_plan &&
            deepseek4::MappedShardDomain::bind(*config_.moe.routed_expert_plan).has_value();
        deepseek4::PostAttentionFrontier frontiers{
            .attentionWrite = composer.ref(layer.attention_terminal), .ffnWrite = composer.ref(layer.ffn_terminal),
            .projectionSum = composer.ref(prefix + "wo_b_sum"),
            .ffnSum = composer.ref(prefix + (mapped ? "shared_expert_allreduce" : "local_ffn/ffn_sum"))};
        if (mapped)
            frontiers.mapped = deepseek4::PostAttentionFrontier::Mapped{
                composer.ref(prefix + "mapped_routed/local_fragment_compute"), composer.ref(prefix + "shared_expert_ffn"),
                composer.ref(prefix + "moe_overlay_continuation_routes_ordered_reduce"), composer.ref(prefix + "moe_combine")};
        if (declaration)
        {
            deepseek4::declareCountedRoundedPostWorkspace(graph, input, frontiers, countedRoutedArithmetic());
            return;
        }
        const auto rows = modelExtensionRows(input.seq_len, layer.device);
        const auto *const positions = static_cast<const std::int32_t *>(input.position_ids_device);
        auto prefill = deepseek4::ExactPrefillIngressRows::from(&input, layer.device, rows, positions);
        const auto decode = deepseek4::ExactDecodeRow::from(&input, layer.device, rows, positions);
        if (!prefill && !decode)
            throw std::invalid_argument("DeepSeek-V4 dense TP post-attention requires its original exact row owner");
        if (prefill)
        {
            prefill->routedArithmetic = countedRoutedArithmetic();
            prefill->bf16Trunk = prefill->routedArithmetic == deepseek4::CountedRoutedArithmetic::GroupedBF16;
            prefill->terminalTrunk = layer.layer == config_.pp_layer_offset + config_.n_layers - 1;
            if (prefill->bf16Trunk)
            {
                const auto sumStage = [&](const std::string &name) {
                    const auto *node = graph.getNode(name);
                    auto *stage = node ? dynamic_cast<TPAllreduceStage *>(node->stage.get()) : nullptr;
                    if (!stage) throw std::logic_error("DeepSeek-V4 BF16 sums lost their collective stage " + name);
                    return stage;
                };
                const auto &attentionRows = sumStage(prefix + "wo_b_sum")->params().live_rows;
                prefill->bf16AttentionBlock = attentionRows && attentionRows->payload() == NativeRowPayload::PackedBF16Sum;
                if (!prefill->terminalTrunk) bindPackedSum(*sumStage(prefix + "local_ffn/ffn_sum"), prefill->rows);
            }
            prefill->denseGrid = deepseek4::requireDensePrefillLayerGrid(graph, composer.ref(prefix + "q_norm_rope"), *prefill);
        }
        if (layer.layer > config_.pp_layer_offset)
            deepseek4::lowerPriorFFNIntoIngress(graph, composer.ref(layer.input_boundary),
                composer.ref(prefix + "q_norm_rope"));
        if (decode)
        {
            const auto raw = composer.ref(prefix + "raw_store");
            const deepseek4::AttentionProjectionFrontier output{composer.ref(prefix + "wo_a"), composer.ref(prefix + "wo_b"),
                frontiers.projectionSum, frontiers.attentionWrite, raw};
            std::optional<GraphNodeRef> index;
            const auto &m = *config_.deepseek_v4;
            const int ratio = m.layer(layer.layer).ratio;
            if (ratio == 4) index.emplace(composer.ref(prefix + "idx_topk"));
            const deepseek4::NativeAttentionRegion region{index, composer.ref(prefix + "attention"), raw,
                deepseek4::NativeAttentionRegion::RawPublication::WithinOutputProjection};
            const auto bindings = layerWeightBindingsForGraph(layer.layer);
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
                attentionShard(layer.device), ratio, config_.max_seq_len, stateLayout(), hw.sm_major, hw.sm_minor,
                deepseek4::HopperIngressPlan::resolve(sources.formats()).kernel(), encoding(w.output_a), encoding(w.output_b));
            const deepseek4::AttentionIngressRows fixed{*decode};
            if (layout == deepseek4::DecodeAttentionLayout::HopperPreSum)
                deepseek4::lowerNativeAttention(graph, fixed, region, &output, composer.ref(prefix + "q_norm_rope"));
            else
            {
                deepseek4::lowerNativeAttention(graph, fixed, region);
                deepseek4::lowerAttentionProjectionPartial(graph, fixed, output);
            }
        }
        deepseek4::lowerPackedPostAttention(graph, prefill ? deepseek4::AttentionIngressRows{*prefill}
                                                         : deepseek4::AttentionIngressRows{*decode},
            frontiers, deepseek4::PostAttentionBoundary::LocalIntermediateShard);
        // Validate and contract the original raw fragment producer first. The
        // authority alone imports mapped returns; peers retain their publication.
        if (mapped && ownsHeterogeneousTicketBoundary(graph.nativeCaptureEnvelope()))
            lowerCUDATicketCohortReturn(graph, prefix);
        return;
    }
    const bool hosted = hostedDispatchTopologyForForward(layer.device).has_value();
    const bool resident = declaresResidentLocalWholeExperts(layer.device);
    if (!hosted && !resident && !cuda_prefill_tape_) return;
    const auto &input = modelForwardInput();
    std::span<const int> tapeLayers;
    if (cuda_prefill_tape_ && input.execution_phase == ForwardExecutionPhase::Prefill &&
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
    const auto stageRows = modelExtensionRows(input.seq_len, layer.device);
    const auto *const positions = static_cast<const std::int32_t *>(input.position_ids_device);
    const auto decode = deepseek4::ExactDecodeRow::from(&input, layer.device, stageRows, positions);
    const auto prefill = deepseek4::ExactPrefillIngressRows::from(&input, layer.device, stageRows, positions);
    if (!decode && !prefill)
        throw std::invalid_argument("DeepSeek-V4 hosted post requires the original ordinary decode or counted prefill row owner");
    std::optional<deepseek4::DSparkPrefillHCTapeBinding> tape;
    if (hasTape)
    {
        constexpr auto root = BufferId::DSPARK_CONTEXT_CAPTURE;
        auto *const tensor = dynamic_cast<TensorBase *>(arena_->getTensor(root));
        if (hosted || !prefill || decode || !tensor)
            throw std::invalid_argument("DeepSeek-V4 native prefill tape lost the original counted local publication edge");
        tape.emplace(deepseek4::DSparkPrefillHCTapeBinding{{*tensor, root}, cuda_prefill_tape_->manifest().window(),
            static_cast<int>(tapeLayers.size()), static_cast<int>(tapeLayer - tapeLayers.begin()), prefill->rows.captureIdentity()});
    }
    const auto prefix = "layer" + std::to_string(layer.layer) + "_";
    const GraphComposer composer(graph);
    deepseek4::lowerPackedPostAttention(graph, decode ? deepseek4::AttentionIngressRows{*decode}
                                                      : deepseek4::AttentionIngressRows{*prefill},
        {composer.ref(prefix + "wo_a"), composer.ref(prefix + "wo_b"),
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
    if (capturesLayer && (batch_size != 1 || device != config_.default_device))
        throw std::invalid_argument("DeepSeek-V4 CPU HC tape requires its original single participant");
    auto graph = Qwen35MoEGraph::buildFFNGraph(layer, buffers, layer_idx, seq_len, batch_size, device,
        device_state_publication_stream, sequence_lengths_device, absolute_position_ids_device);
    if (!capturesLayer) return graph;
    const auto &input = modelForwardInput();
    const auto retention = input.execution_phase == ForwardExecutionPhase::Prefill &&
        input.execution_role == ForwardExecutionRole::MainInference
        ? deepseek4::DSparkCPUCaptureRows::CommittedSuffix : deepseek4::DSparkCPUCaptureRows::FixedRows;
    const auto rows = modelExtensionRows(seq_len, device);
    std::optional<Qwen4ExpNativeIntInput> liveRows;
    if (rows.liveRows)
    {
        const auto *native = std::get_if<Qwen4ExpNativeIntInput>(&rows.liveRows->value);
        if (!native || retention != deepseek4::DSparkCPUCaptureRows::CommittedSuffix)
            throw std::invalid_argument("DeepSeek-V4 CPU HC tape cannot infer an independent live row count");
        liveRows = *native;
    }
    auto *tape = buffers.get(BufferId::DSPARK_CONTEXT_CAPTURE);
    if (!buffers.current_hidden || !tape || arena_->getTensor(BufferId::DSPARK_CONTEXT_CAPTURE) != tape)
        throw std::invalid_argument("DeepSeek-V4 CPU HC tape lost its original FFN trunk or arena root");
    (void)deepseek4::appendDSparkCPUTargetHCCapture(graph, layer_idx, **capture, device, seq_len, config_.deepseek_v4->hcMult(),
        retention, {*buffers.current_hidden, buffers.idFor(BufferId::HIDDEN_STATE)}, {*tape, BufferId::DSPARK_CONTEXT_CAPTURE},
        liveRows);
    return graph;
}
} // namespace llaminar2
