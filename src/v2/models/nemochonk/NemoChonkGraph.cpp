/**
 * @file NemoChonkGraph.cpp
 * @brief Declarative persistent cooperative megakernel graph composition for NemoChonk.
 */
#include "NemoChonkGraph.h"
#include "NemoChonkAuxiliaryState.h"
#include "NemoChonkBufferLayout.h"
#include "NemoChonkConfig.h"
#include "NemoChonkGraphExtension.h"
#include "NemoChonkSchema.h"
#include "NemoChonkSidecarManifest.h"
#include "NemoChonkStageResidency.h"
#include "../../backends/BackendManager.h"
#include "../../backends/ExplicitGPUStream.h"
#include "../../kernels/IKVCache.h"
#include "../../kernels/cpu/gemm/CPUNativeQuantisedGemmKernel.h"
#include "../../transfer/TransferEngine.h"
#include "../../execution/compute_stages/ComputeStageFactory.h"
#include "../../execution/compute_stages/stages/CPULMHeadShadowScreen.h"
#include "../../execution/compute_stages/stages/LMHeadStage.h"
#include "../../execution/compute_stages/stages/NativeVocabularyAllGatherStage.h"
#include "../../execution/compute_stages/stages/ShardLocalArgmaxStage.h"
#include "../../execution/compute_stages/stages/PooledKVBlockForward.h"
#include "../../execution/compute_stages/stages/nemochonk/NemoChonkMegakernelStages.h"
#include "../../execution/moe/CpuRoutedExpertStorageCache.h"
#include "../../execution/mtp/MTPForwardConstruction.h"
#include "../../execution/serving/CPUServingStateBank.h"
#include "../../loaders/IModelLoader.h"
#include "../../loaders/ModelContext.h"
#include "../../loaders/PreparedWeightStore.h"
#include "../../loaders/WeightManager.h"
#include "../../tensors/NativeQuantisedFormatInfo.h"
#include "../../utils/DebugEnv.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace llaminar2
{
    NemoChonkGraph::NemoChonkGraph(const GraphConfig &config, std::shared_ptr<IMPIContext> mpi)
        : core_(config, std::move(mpi))
    {
    }

    GraphSchema NemoChonkGraph::getSchema() const
    {
        NemoChonkSchemaFactory factory;
        GraphSchema schema = factory.createSchema();
        applyNemoChonkBufferLayout(schema);
        return schema;
    }

    GraphResolverConfig NemoChonkGraph::getResolverConfig(int seq_len) const
    {
        GraphResolverConfig resolver = core_.getResolverConfig(seq_len);
        const int max_rows = std::max(seq_len, std::max(1, core_.config().max_activation_rows));
        applyNemoChonkBufferGeometry(resolver, core_.config(), max_rows);
        return resolver;
    }

    ParticipantForwardHooks NemoChonkGraph::makeForwardHooks()
    {
        ParticipantForwardHooks hooks;
        hooks.owner = this;
        hooks.build_custom_trunk_and_final_norm = [this](
            ComputeGraph &graph, const ForwardInput &input, TensorBase *embed_output,
            const std::string &prev_node, int total_tokens, DeviceId device) {
            return buildMegakernelTrunkAndFinalNorm(
                graph, input, embed_output, prev_node, total_tokens, device);
        };
        return hooks;
    }

    ComputeGraph NemoChonkGraph::buildForwardGraph(const ForwardInput &input, ForwardOutput &output)
    {
        return core_.buildForwardGraph(input, output, makeForwardHooks());
    }

    ComputeGraph NemoChonkGraph::buildFullForwardGraph(const ForwardInput &input, ForwardOutput &output)
    {
        return core_.buildFullForwardGraph(input, output, makeForwardHooks());
    }

    ComputeGraph NemoChonkGraph::buildPartialForwardGraph(
        const ForwardInput &input, ForwardOutput &output,
        int first_layer, int last_layer, bool has_embedding, bool has_lm_head)
    {
        return core_.buildPartialForwardGraph(
            input, output, first_layer, last_layer, has_embedding, has_lm_head, makeForwardHooks());
    }

    ComputeGraph NemoChonkGraph::buildUnifiedPipelineGraph(const ForwardInput &input, ForwardOutput &output)
    {
        return core_.buildUnifiedPipelineGraph(input, output, makeForwardHooks());
    }

    ComputeGraph NemoChonkGraph::buildLayerGraph(const LayerContext & /*ctx*/)
    {
        throw std::logic_error(
            "NemoChonkGraph uses persistent cooperative per-layer megakernels exclusively; legacy fragmented buildLayerGraph is forbidden");
    }

    ComputeGraph NemoChonkGraph::buildFFNGraph(
        const LayerWeights & /*layer*/, ActivationBuffers & /*buffers*/,
        int /*layer_idx*/, int /*seq_len*/, int /*batch_size*/, DeviceId /*device*/,
        void * /*device_state_publication_stream*/,
        const int32_t * /*sequence_lengths_device*/,
        const int32_t * /*absolute_position_ids_device*/)
    {
        throw std::logic_error(
            "NemoChonkGraph uses persistent cooperative per-layer megakernels exclusively; legacy fragmented buildFFNGraph is forbidden");
    }

    bool NemoChonkGraph::validateCoreActivationRoots(
        const std::function<bool(BufferId)> &has_root) const
    {
        return has_root(BufferId::HIDDEN_STATE) &&
               has_root(BufferId::LOGITS) &&
               has_root(BufferId::NORMALIZED) &&
               has_root(nemochonk::NEMOCHONK_STREAMS) &&
               has_root(nemochonk::NEMOCHONK_SHORTCUT) &&
               has_root(nemochonk::NEMOCHONK_MIXER_OUT) &&
               has_root(nemochonk::NEMOCHONK_MOE_FUSED_AR) &&
               has_root(nemochonk::NEMOCHONK_MEGAKERNEL_SCRATCH) &&
               has_root(nemochonk::NEMOCHONK_GDP_CONV_STATE) &&
               has_root(nemochonk::NEMOCHONK_GDP_RECURRENCE_STATE) &&
               has_root(nemochonk::NEMOCHONK_MQA_K_CACHE) &&
               has_root(nemochonk::NEMOCHONK_MQA_V_CACHE) &&
               has_root(nemochonk::NEMOCHONK_IDX_K_CACHE);
    }

    bool NemoChonkGraph::validateMTPSidecarBuffers(
        bool kv_cache_only,
        const std::function<bool(BufferId)> &has_root) const
    {
        const bool has_common =
            has_root(BufferId::MTP_EMBEDDING) &&
            has_root(BufferId::MTP_PROJECTED) &&
            has_root(nemochonk::NEMOCHONK_MIXER_OUT) &&
            has_root(nemochonk::NEMOCHONK_MEGAKERNEL_SCRATCH) &&
            has_root(nemochonk::NEMOCHONK_MQA_K_CACHE) &&
            has_root(nemochonk::NEMOCHONK_MQA_V_CACHE) &&
            has_root(nemochonk::NEMOCHONK_IDX_K_CACHE);
        if (!has_common)
            return false;
        if (kv_cache_only)
            return true;
        return has_root(BufferId::MTP_HIDDEN) &&
               has_root(BufferId::MTP_LOGITS) &&
               has_root(nemochonk::NEMOCHONK_MOE_FUSED_AR);
    }

    NemoChonkStageResidency &NemoChonkGraph::stageResidency(DeviceId device)
    {
        // One participant-local binder: stages never allocate or upload, so all
        // residency/conversion happens here at graph construction before capture.
        if (!stage_residency_ || stage_residency_->device() != device)
            stage_residency_ = std::make_shared<NemoChonkStageResidency>(device);
        return *stage_residency_;
    }

    void NemoChonkGraph::initializeCacheAuxiliaryState(IKVCache &cache, void *publicationStream)
    {
        const auto &nc_cfg = nemochonk::config(core_.config());
        if (!nc_cfg)
            throw std::invalid_argument("NemoChonkGraph::initializeCacheAuxiliaryState requires nemochonk::config");
        if (!core_.arena())
            throw std::invalid_argument("NemoChonkGraph::initializeCacheAuxiliaryState requires bound BufferArena");
        if (cache.auxiliaryState())
            return;

        auto requireBuf = [&](BufferId id) -> TensorBase * {
            auto sp = core_.arena()->getSharedTensor(id);
            TensorBase *t = sp ? sp.get() : dynamic_cast<TensorBase *>(core_.arena()->getTensor(id));
            if (!t)
                throw std::invalid_argument("NemoChonk auxiliary state missing admitted arena buffer: " +
                                            std::string(nemochonk::bufferIdName(id)));
            return t;
        };

        TensorBase *gdp_conv = requireBuf(nemochonk::NEMOCHONK_GDP_CONV_STATE);
        TensorBase *gdp_rec = requireBuf(nemochonk::NEMOCHONK_GDP_RECURRENCE_STATE);
        TensorBase *mqa_k = requireBuf(nemochonk::NEMOCHONK_MQA_K_CACHE);
        TensorBase *mqa_v = requireBuf(nemochonk::NEMOCHONK_MQA_V_CACHE);
        TensorBase *idx_k = requireBuf(nemochonk::NEMOCHONK_IDX_K_CACHE);

        const DeviceId device = core_.config().default_device;
        if (device.is_gpu())
        {
            (void)ExplicitGPUStream(publicationStream);
            auto *backend = getBackendFor(device);
            if (!backend)
                throw std::runtime_error("NemoChonk auxiliary state initialization backend unavailable");
            const int ordinal = device.gpu_ordinal();
            for (TensorBase *t : {gdp_conv, gdp_rec})
            {
                TransferEngine::prepareDeviceOutput(t, device, publicationStream);
                if (!backend->memset(t->gpu_data_ptr(), 0, t->size_bytes(), ordinal, publicationStream))
                    throw std::runtime_error("NemoChonk auxiliary state failed to zero GDP state bank");
                TransferEngine::publishDeviceWrite(t, device, publicationStream);
            }
            for (TensorBase *t : {mqa_k, mqa_v, idx_k})
                TransferEngine::prepareDeviceOutput(t, device, publicationStream);
        }
        else
        {
            if (publicationStream)
                throw std::invalid_argument("CPU NemoChonk auxiliary state has no GPU publication stream");
            std::memset(gdp_conv->raw_mutable_data(), 0, gdp_conv->size_bytes());
            std::memset(gdp_rec->raw_mutable_data(), 0, gdp_rec->size_bytes());
        }

        const auto &cfg = *nc_cfg;
        std::vector<NemoChonkAuxiliaryState::MQALayerSlot> mqa_layers;
        int mqa_ordinal = 0;
        const int first_layer = core_.config().pp_layer_offset;
        for (int local_l = 0; local_l < core_.config().n_layers; ++local_l)
        {
            const int layer = first_layer + local_l;
            if (!cfg.isGDPLayer(static_cast<uint32_t>(layer)))
                mqa_layers.push_back({layer, mqa_ordinal++});
        }

        cache.attachAuxiliaryState(
            std::make_unique<NemoChonkAuxiliaryState>(NemoChonkAuxiliaryState::Params{
                .cache = cache,
                .device = device,
                .max_seq_len = core_.config().max_seq_len,
                .mqa_head_dim = static_cast<int>(cfg.mqa().head_dim),
                .idx_head_dim = static_cast<int>(cfg.mqa().indexer_dim),
                .gdp_conv_state = gdp_conv,
                .gdp_rec_state = gdp_rec,
                .mqa_k_cache = mqa_k,
                .mqa_v_cache = mqa_v,
                .idx_k_cache = idx_k,
                .mqa_layers = std::move(mqa_layers),
            }),
            publicationStream);
    }

    PreparedWeightRef NemoChonkGraph::findPreparedRef(const std::string &name, DeviceId device) const
    {
        if (!core_.preparedWeightStore() || !core_.weightBindings().original_frozen_source)
            return {};
        const auto &frozen = *core_.weightBindings().original_frozen_source;
        for (const auto &b : frozen.bindings())
        {
            if (b.identity.canonical_name == name &&
                ((b.prepared && b.prepared->device == device) ||
                 (b.residency.resident_device && *b.residency.resident_device == device) ||
                 b.residency.home_device == device))
            {
                if (auto ref = core_.preparedRefForGraphWeight(&b, device); ref.has_value())
                    return *ref;
            }
        }
        return {};
    }

    ComputeGraph NemoChonkGraph::buildAttentionGraph(
        const LayerWeights & /*layer*/,
        ActivationBuffers & /*buffers*/,
        int /*layer_idx*/,
        int /*seq_len*/,
        int /*batch_size*/,
        IKVCache * /*kv_cache*/,
        const int * /*position_ids*/,
        DeviceId /*device*/,
        const std::vector<int> * /*sequence_lengths*/,
        const void * /*position_ids_device*/,
        const int32_t * /*sequence_lengths_device*/)
    {
        throw std::logic_error(
            "NemoChonkGraph uses persistent cooperative per-layer megakernels exclusively; legacy fragmented buildAttentionGraph is forbidden");
    }

    std::optional<std::string> NemoChonkGraph::buildMegakernelTrunkAndFinalNorm(
        ComputeGraph &graph,
        const ForwardInput &input,
        TensorBase *embed_output,
        const std::string &initial_prev_node,
        int total_tokens,
        DeviceId device)
    {
        const auto &nc_cfg = nemochonk::config(core_.config());
        if (!nc_cfg)
            throw std::invalid_argument("NemoChonkGraph requires authenticated nemochonk::config");
        if (!core_.arena())
            throw std::invalid_argument("NemoChonkGraph requires bound BufferArena");

        const auto &cfg = *nc_cfg;
        const int H = static_cast<int>(cfg.activations().compute);
        const int D_latent = static_cast<int>(cfg.moe().latent_dim);
        const int tp_size = std::max(1, core_.config().tp_ctx ? core_.config().tp_ctx->degree() : 1);
        const int gdp_h_local = static_cast<int>(cfg.gdp().num_heads) / tp_size;
        const int mqa_q_local = static_cast<int>(cfg.mqa().query_heads) / tp_size;

        auto requireBuf = [&](BufferId id) -> TensorBase * {
            auto sp = core_.arena()->getSharedTensor(id);
            TensorBase *t = sp ? sp.get() : dynamic_cast<TensorBase *>(core_.arena()->getTensor(id));
            if (!t)
                throw std::runtime_error("NemoChonkGraph missing required arena buffer: " +
                                         std::string(nemochonk::bufferIdName(id)));
            return t;
        };
        auto optBuf = [&](BufferId id) -> TensorBase * {
            auto sp = core_.arena()->getSharedTensor(id);
            return sp ? sp.get() : dynamic_cast<TensorBase *>(core_.arena()->getTensor(id));
        };

        TensorBase *streams_buf = requireBuf(nemochonk::NEMOCHONK_STREAMS);
        TensorBase *shortcut_buf = requireBuf(nemochonk::NEMOCHONK_SHORTCUT);
        TensorBase *mixer_out_buf = requireBuf(nemochonk::NEMOCHONK_MIXER_OUT);
        TensorBase *ffn_ar_buf = requireBuf(nemochonk::NEMOCHONK_MOE_FUSED_AR);
        TensorBase *scratch_buf = requireBuf(nemochonk::NEMOCHONK_MEGAKERNEL_SCRATCH);
        TensorBase *gdp_conv_state = requireBuf(nemochonk::NEMOCHONK_GDP_CONV_STATE);
        TensorBase *gdp_ssm_state = requireBuf(nemochonk::NEMOCHONK_GDP_RECURRENCE_STATE);
        TensorBase *gdp_conv_snap = optBuf(nemochonk::NEMOCHONK_GDP_CONV_SNAPSHOT);
        TensorBase *gdp_ssm_snap = optBuf(nemochonk::NEMOCHONK_GDP_STATE_SNAPSHOT);
        TensorBase *mqa_k_cache = requireBuf(nemochonk::NEMOCHONK_MQA_K_CACHE);
        TensorBase *mqa_v_cache = requireBuf(nemochonk::NEMOCHONK_MQA_V_CACHE);
        TensorBase *idx_k_cache = requireBuf(nemochonk::NEMOCHONK_IDX_K_CACHE);

        // Build O(1) lookup table over frozen per-device weight bindings so every
        // NemoChonk-specific tensor (HC, GDP, MQA/DSA indexer, MoE latent/router)
        // resolves directly from the canonical frozen source on `device`.
        std::unordered_map<std::string, const WeightBinding *> frozen_by_name;
        if (core_.weightBindings().original_frozen_source)
        {
            const auto &all = core_.weightBindings().original_frozen_source->bindings();
            frozen_by_name.reserve(all.size());
            for (const auto &b : all)
            {
                if ((b.prepared && b.prepared->device == device) ||
                    (b.residency.resident_device && *b.residency.resident_device == device) ||
                    b.residency.home_device == device)
                {
                    frozen_by_name[b.identity.canonical_name] = &b;
                }
            }
        }
        auto findBinding = [&](const std::string &wname) -> const WeightBinding * {
            auto it = frozen_by_name.find(wname);
            return it != frozen_by_name.end() ? it->second : nullptr;
        };
        auto findTensor = [&](const std::string &wname, TensorBase *fallback = nullptr) -> TensorBase * {
            if (const auto *b = findBinding(wname))
                return b->tensor;
            return fallback;
        };
        auto makeMat = [&](TensorBase *fallback, const std::string &wname, int rows, int cols) -> NemoChonkMatrixRef {
            NemoChonkMatrixRef ref;
            if (const auto *b = findBinding(wname))
            {
                ref.tensor = b->tensor;
                if (auto pref = core_.preparedRefForGraphWeight(b, device); pref.has_value())
                    ref.prepared_ref = *pref;
            }
            else
            {
                ref.tensor = fallback;
                ref.prepared_ref = findPreparedRef(wname, device);
            }
            ref.rows = rows;
            ref.cols = cols;
            return ref;
        };

        // Never query kv_cache->sequenceState() on GPU: ROCm/CUDA stream capture forbids
        // synchronous device readbacks, and GPU megakernels read past_len on-device via past_len_dev.
        const int past_len = (input.position_ids && total_tokens > 0)
                                 ? std::max(0, input.position_ids[0])
                                 : ((!device.is_gpu() && input.kv_cache)
                                        ? static_cast<int>(input.kv_cache->sequenceState(core_.config().pp_layer_offset, 0).cached_tokens)
                                        : 0);
        // A decode graph is used again for the next token, whose position the CPU stages must see.
        const std::int32_t *live_position = device.is_cpu() ? input.position_ids : nullptr;
        // Only prefill bucket / grouped MTP verifier graphs carry live row count in
        // sequence_lengths_device; M=1 decode carries total cached sequence length there.
        // On CPU, dynamic stage hooks (updateDynamicParams / updateDynamicPositionIds /
        // updatePrefillReplayParams) own exact per-replay past_len and row counts.
        const std::int32_t *live_rows_dev =
            (device.is_gpu() && total_tokens > 1 &&
             (input.execution_phase == ForwardExecutionPhase::Prefill ||
              input.execution_role == ForwardExecutionRole::GroupedMTPVerifier))
                ? input.sequence_lengths_device
                : nullptr;
        const int *seq_cached_ptr =
            (device.is_gpu() && input.kv_cache) ? input.kv_cache->deviceSequenceCachedTokenCountPtr(0) : nullptr;
        const std::int32_t *past_len_dev =
            live_position ? live_position
            : (device.is_gpu()
                ? (seq_cached_ptr
                       ? seq_cached_ptr
                       : (input.position_ids_device
                              ? static_cast<const std::int32_t *>(input.position_ids_device)
                              : nullptr))
                : nullptr);
        const bool is_mtp_verifier = (input.execution_role == ForwardExecutionRole::GroupedMTPVerifier);
        // The requests of a serving step follow each other with equally many rows.
        const auto seats = input.servingSeats();
        if (!seats.empty() && (!device.is_cpu() || !input.serving_state || input.kv_cache || tp_size != 1 ||
                               total_tokens % static_cast<int>(seats.size()) != 0))
            throw std::invalid_argument("NemoChonk serving pages need one CPU participant, its seat state and equal rows");
        int *seq_cached_mut = nullptr;
        int *seq_ring_head_mut = nullptr;
        if (!is_mtp_verifier && device.is_gpu() && input.kv_cache && seq_cached_ptr)
        {
            const int kv_first = input.kv_cache->first_layer_index();
            const int kv_count = input.kv_cache->n_layers();
            for (int l = kv_first; l < kv_first + kv_count; ++l)
            {
                if (input.kv_cache->deviceCachedTokenCountPtr(l, 0) == seq_cached_ptr)
                {
                    seq_cached_mut = input.kv_cache->mutableDeviceCachedTokenCountPtr(l, 0);
                    seq_ring_head_mut = input.kv_cache->mutableDeviceRingHeadPtr(l, 0);
                    break;
                }
            }
        }
        auto weight_mgr = core_.modelContext() ? core_.modelContext()->concreteWeightManager() : nullptr;

        std::string prev_node = initial_prev_node;
        NemoChonkPrevEpilogueParams pending_epilogue{};
        pending_epilogue.kind = nemochonk::PrevEpilogueKind::InitWideResFromEmbed;
        pending_epilogue.prev_ar_buf = embed_output;
        pending_epilogue.prev_ar_buf_id = BufferId::HIDDEN_STATE;

        int gdp_ordinal = 0;
        int mqa_ordinal = 0;
        const int first_layer = core_.config().pp_layer_offset;
        const int layer_count = core_.config().n_layers;
        const auto cpu_storage_cache =
            !device.is_gpu() ? core_.config().moe.cpu_expert_storage_cache : nullptr;
        const CpuRoutedExpertAccessPhase cpu_access_phase =
            is_mtp_verifier
                ? CpuRoutedExpertAccessPhase::Verifier
                : (input.execution_phase == ForwardExecutionPhase::Prefill
                       ? CpuRoutedExpertAccessPhase::Prefill
                       : CpuRoutedExpertAccessPhase::Decode);

        // Precompute the next SSD-managed MoE layer for each layer (handling non-contiguous mixer-only layers).
        std::vector<int> next_ssd_moe_layer(static_cast<std::size_t>(layer_count), -1);
        if (cpu_storage_cache)
        {
            int next_l = -1;
            for (int local_l = layer_count - 1; local_l >= 0; --local_l)
            {
                const int layer = first_layer + local_l;
                next_ssd_moe_layer[static_cast<std::size_t>(local_l)] = next_l;
                if (cfg.isMoELayer(static_cast<uint32_t>(layer)) &&
                    cpu_storage_cache->managesLayer(layer))
                {
                    next_l = layer;
                }
            }
        }

        for (int local_l = 0; local_l < layer_count; ++local_l)
        {
            const int layer = first_layer + local_l;
            const uint32_t ul = static_cast<uint32_t>(layer);
            const LayerWeights lw = core_.layerWeightsForGraph(local_l);
            const auto &nc = nemochonk::layerWeights(lw);
            const std::string lp = "blk." + std::to_string(layer) + ".";
            const bool is_gdp = cfg.isGDPLayer(ul);
            const bool is_moe = cfg.isMoELayer(ul);
            const bool has_ffn = cfg.hasFFN(ul);
            const bool layer_cpu_ssd_moe =
                is_moe && cpu_storage_cache && cpu_storage_cache->managesLayer(layer);
            std::shared_ptr<cpu::nemochonk::CPUShortcutRouteHandoff> shortcut_handoff;
            NemoChonkCPUShortcutPrefetchParams shortcut_prefetch_params{};
            if (layer_cpu_ssd_moe)
            {
                TensorBase *router_tensor = findTensor(lp + "ffn_gate_inp.weight", nc.ffn.router);
                TensorBase *router_bias_tensor = findTensor(lp + "exp_probs_b.bias", nc.ffn.router_bias);
                if (router_tensor)
                {
                    cpu_storage_cache->registerScoreRoutedLayer(
                        layer,
                        router_tensor,
                        router_bias_tensor,
                        static_cast<int>(cfg.moe().top_k),
                        /*use_sigmoid=*/true);
                }
                shortcut_handoff = std::make_shared<cpu::nemochonk::CPUShortcutRouteHandoff>();
                shortcut_prefetch_params.storage_cache = cpu_storage_cache;
                shortcut_prefetch_params.handoff = shortcut_handoff;
                shortcut_prefetch_params.access_phase = cpu_access_phase;
                shortcut_prefetch_params.router_w = makeMat(
                    nc.ffn.router, lp + "ffn_gate_inp.weight",
                    static_cast<int>(cfg.moe().expert_count), H);
                shortcut_prefetch_params.router_bias = router_bias_tensor;
                shortcut_prefetch_params.num_experts = static_cast<int>(cfg.moe().expert_count);
                shortcut_prefetch_params.top_k = static_cast<int>(cfg.moe().top_k);
                shortcut_prefetch_params.expert_scale = cfg.moe().weights_scale;
                shortcut_prefetch_params.expert_norm = cfg.moe().weights_norm;
                shortcut_prefetch_params.router_bias_on_logits = cfg.moe().router_bias_on_logits;
            }

            // 1. Mixer megakernel (GDP or MQA+DSA) with fused previous-layer epilogue
            const std::string mixer_node = "nemochonk_L" + std::to_string(layer) +
                                           (is_gdp ? "_gdp" : "_mqa_dsa");
            if (is_gdp)
            {
                NemoChonkGDPMegakernelStage::Params p;
                p.layer_idx = layer;
                p.gdp_layer_ordinal = gdp_ordinal++;
                p.device = device;
                p.prepared_store = core_.preparedWeightStore();
                p.prev_epilogue = pending_epilogue;
                p.streams = streams_buf;
                p.shortcut_out = shortcut_buf;
                p.mixer_out = mixer_out_buf;
                p.scratch = scratch_buf;
                p.hc_attn_read = findTensor(lp + "hc_attn_read.weight", nc.hc_attn.read);
                p.attn_norm_w = findTensor(lp + "attn_norm.weight", nc.attn_norm);
                p.hc_moe_read = findTensor(lp + "hc_moe_read.weight", nc.ffn.hc_moe_read);
                p.ffn_pre_exp_norm_w = findTensor(lp + "ffn_pre_exp_norm.weight", nc.ffn.ffn_pre_exp_norm);
                p.has_moe_shortcut = is_moe;

                const int q_dim = gdp_h_local * static_cast<int>(cfg.gdp().key_head_dim);
                const int v_dim = gdp_h_local * static_cast<int>(cfg.gdp().value_head_dim);
                p.wq = makeMat(nc.gdp.wq, lp + "attn_q.weight", q_dim, H);
                for (int s = 0; s < 3; ++s)
                {
                    p.wk[s] = makeMat(nc.gdp.wk[s], lp + "gdp_k" + std::to_string(s) + ".weight", q_dim, H);
                    p.wv[s] = makeMat(nc.gdp.wv[s], lp + "gdp_v" + std::to_string(s) + ".weight", v_dim, H);
                    p.ssm_beta[s] = makeMat(nc.gdp.ssm_beta[s], lp + "gdp_beta" + std::to_string(s) + ".weight", gdp_h_local, H);
                    p.conv_k_w[s] = findTensor(lp + "gdp_conv_k" + std::to_string(s) + ".weight", nc.gdp.conv_k[s]);
                    p.conv_v_w[s] = findTensor(lp + "gdp_conv_v" + std::to_string(s) + ".weight", nc.gdp.conv_v[s]);
                }
                p.wg = makeMat(nc.gdp.wg, lp + "attn_gate.weight", v_dim, H);
                p.ssm_alpha = makeMat(nc.gdp.ssm_alpha, lp + "ssm_alpha.weight", gdp_h_local, H);
                p.wo = makeMat(nc.gdp.wo, lp + "attn_output.weight", H, v_dim);
                p.conv_q_w = findTensor(lp + "gdp_conv_q.weight", nc.gdp.conv_q);
                p.ssm_a = findTensor(lp + "ssm_a.weight", nc.gdp.ssm_a);
                p.ssm_dt_bias = findTensor(lp + "ssm_dt.bias", nc.gdp.ssm_dt_bias);
                p.ssm_norm_w = findTensor(lp + "ssm_norm.weight", nc.gdp.ssm_norm);
                p.conv_state = gdp_conv_state;
                p.ssm_state = gdp_ssm_state;
                const int rows_per_request = seats.empty() ? 0 : total_tokens / static_cast<int>(seats.size());
                for (std::size_t request = 0; request < seats.size(); ++request)
                    p.requests.push_back({.first_row = static_cast<int>(request) * rows_per_request, .rows = rows_per_request,
                        .conv_state = input.serving_state->region(seats[request]->slot(), 2 * static_cast<std::size_t>(p.gdp_layer_ordinal)),
                        .ssm_state = input.serving_state->region(seats[request]->slot(), 2 * static_cast<std::size_t>(p.gdp_layer_ordinal) + 1)});
                p.conv_snapshot = gdp_conv_snap;
                p.ssm_snapshot = gdp_ssm_snap;
                p.snapshot_slots = nemoChonkGDPSnapshotSlots(core_.config().mtp);
                p.save_mtp_snapshot = is_mtp_verifier && total_tokens <= p.snapshot_slots && gdp_conv_snap && gdp_ssm_snap;
                p.d_model = H;
                p.h_local = gdp_h_local;
                p.d_k = static_cast<int>(cfg.gdp().key_head_dim);
                p.d_v = static_cast<int>(cfg.gdp().value_head_dim);
                p.batch_size = std::max(1, input.batch_size);
                p.max_rows = total_tokens;
                p.device_live_rows = live_rows_dev;
                p.rms_eps = cfg.rmsNormEps();
                p.decay_min = cfg.gdp().decay_min;
                p.verifier_serial_mode = is_mtp_verifier;
                p.cpu_shortcut_prefetch = shortcut_prefetch_params;

                stageResidency(device).prepare(p);

                graph.addNode(mixer_node, std::make_unique<NemoChonkGDPMegakernelStage>(std::move(p)), device);
            }
            else
            {
                NemoChonkMQADSAMegakernelStage::Params p;
                p.layer_idx = layer;
                p.seats = seats;
                p.section = 2 * mqa_ordinal;
                p.mqa_layer_ordinal = mqa_ordinal++;
                p.device = device;
                p.prepared_store = core_.preparedWeightStore();
                p.prev_epilogue = pending_epilogue;
                p.streams = streams_buf;
                p.shortcut_out = shortcut_buf;
                p.mixer_out = mixer_out_buf;
                p.scratch = scratch_buf;
                p.hc_attn_read = findTensor(lp + "hc_attn_read.weight", nc.hc_attn.read);
                p.attn_norm_w = findTensor(lp + "attn_norm.weight", nc.attn_norm);
                p.hc_moe_read = findTensor(lp + "hc_moe_read.weight", nc.ffn.hc_moe_read);
                p.ffn_pre_exp_norm_w = findTensor(lp + "ffn_pre_exp_norm.weight", nc.ffn.ffn_pre_exp_norm);
                p.has_moe_shortcut = is_moe;
                p.is_mtp_plain_residual = false;

                const int hd = static_cast<int>(cfg.mqa().head_dim);
                const int q_dim = mqa_q_local * hd;
                p.wq = makeMat(nc.mqa.wq, lp + "attn_q.weight", q_dim, H);
                p.wk = makeMat(nc.mqa.wk, lp + "attn_k.weight", hd, H);
                p.wv = makeMat(nc.mqa.wv, lp + "attn_v.weight", hd, H);
                p.wo = makeMat(nc.mqa.wo, lp + "attn_output.weight", H, q_dim);
                p.idx_q_norm_w = findTensor(lp + "indexer.q_norm.weight", nc.mqa.idx_q_norm_w);
                p.idx_q_norm_b = findTensor(lp + "indexer.q_norm.bias", nc.mqa.idx_q_norm_b);
                p.idx_k_norm_w = findTensor(lp + "indexer.k_norm.weight", nc.mqa.idx_k_norm_w);
                p.idx_k_norm_b = findTensor(lp + "indexer.k_norm.bias", nc.mqa.idx_k_norm_b);
                p.idx_q_b = makeMat(nc.mqa.idx_q_b, lp + "indexer.attn_q_b.weight",
                                    static_cast<int>(cfg.mqa().indexer_heads * cfg.mqa().indexer_dim), H);
                p.idx_k = makeMat(nc.mqa.idx_k, lp + "indexer.attn_k.weight",
                                  static_cast<int>(cfg.mqa().indexer_dim), H);
                p.idx_proj = makeMat(nc.mqa.idx_proj, lp + "indexer.proj.weight",
                                     static_cast<int>(cfg.mqa().indexer_heads), H);
                p.kv_k_cache = mqa_k_cache;
                p.kv_v_cache = mqa_v_cache;
                p.idx_k_cache = idx_k_cache;
                p.d_model = H;
                p.local_q_heads = mqa_q_local;
                p.head_dim = hd;
                p.idx_heads = static_cast<int>(cfg.mqa().indexer_heads);
                p.idx_dim = static_cast<int>(cfg.mqa().indexer_dim);
                p.idx_top_k = static_cast<int>(cfg.mqa().indexer_top_k);
                p.max_seq_len = core_.config().max_seq_len;
                p.batch_size = std::max(1, input.batch_size);
                p.max_rows = total_tokens;
                p.past_len = past_len;
                p.device_live_rows = live_rows_dev;
                p.device_past_len = past_len_dev;
                p.rms_eps = cfg.rmsNormEps();
                p.ln_eps = cfg.mqa().layer_norm_eps;
                p.verifier_serial_mode = is_mtp_verifier;
                p.cpu_shortcut_prefetch = shortcut_prefetch_params;

                stageResidency(device).prepare(p);

                graph.addNode(mixer_node, std::make_unique<NemoChonkMQADSAMegakernelStage>(std::move(p)), device);
            }
            graph.addDependency(mixer_node, prev_node);
            prev_node = mixer_node;

            // 2. Mixer PeerPush AllReduce (when TP > 1)
            if (core_.needsTPAllreduce())
            {
                const std::string ar_node = "nemochonk_L" + std::to_string(layer) + "_mixer_ar";
                std::optional<NativeAllreduceRequestRows> ar_rows;
                if (device.is_gpu() && live_rows_dev)
                    ar_rows.emplace(1, total_tokens, H, live_rows_dev);
                auto ar_stage = core_.createTPAllreduceStage(
                    mixer_out_buf, static_cast<std::size_t>(total_tokens) * H,
                    device, layer, /*is_attention=*/true, ar_node, nemochonk::NEMOCHONK_MIXER_OUT,
                    {}, std::nullopt, ar_rows, input.execution_phase);
                if (ar_stage)
                {
                    graph.addNode(ar_node, std::move(ar_stage), device);
                    graph.addDependency(ar_node, prev_node);
                    prev_node = ar_node;
                }
            }

            // 3. FFN / Latent Shortcut MoE megakernel (or fold mixer-only write into next layer!)
            if (!has_ffn)
            {
                pending_epilogue = {};
                pending_epilogue.kind = nemochonk::PrevEpilogueKind::PlainWideResWrite;
                pending_epilogue.prev_ar_buf = mixer_out_buf;
                pending_epilogue.prev_ar_buf_id = nemochonk::NEMOCHONK_MIXER_OUT;
                pending_epilogue.hc_mix = findTensor(lp + "hc_attn_mix.weight", nc.hc_attn.mix);
                pending_epilogue.hc_write = findTensor(lp + "hc_attn_write.weight", nc.hc_attn.write);
                continue;
            }

            TensorBase *ffn_out_tensor = is_moe ? ffn_ar_buf : mixer_out_buf;
            const BufferId ffn_out_id = is_moe ? nemochonk::NEMOCHONK_MOE_FUSED_AR : nemochonk::NEMOCHONK_MIXER_OUT;
            const std::string ffn_node = "nemochonk_L" + std::to_string(layer) + (is_moe ? "_moe" : "_dense_ffn");
            NemoChonkFFNMoEMegakernelStage::Params fp;
            fp.layer_idx = layer;
            fp.device = device;
            fp.prepared_store = core_.preparedWeightStore();
            fp.streams = streams_buf;
            fp.attn_out = mixer_out_buf;
            fp.shortcut_in = shortcut_buf;
            fp.output_buf = ffn_out_tensor;
            fp.output_buf_id = ffn_out_id;
            fp.scratch = scratch_buf;
            fp.hc_attn_mix = findTensor(lp + "hc_attn_mix.weight", nc.hc_attn.mix);
            fp.hc_attn_write = findTensor(lp + "hc_attn_write.weight", nc.hc_attn.write);
            fp.hc_ffn_read = findTensor(lp + "hc_ffn_read.weight", nc.hc_ffn.read);
            fp.ffn_norm_w = findTensor(lp + "ffn_norm.weight", nc.ffn.ffn_norm);
            fp.is_mtp_plain_residual = false;
            fp.is_moe = is_moe;
            fp.d_model = H;
            fp.d_latent = D_latent;
            fp.num_experts = static_cast<int>(cfg.moe().expert_count);
            fp.top_k = static_cast<int>(cfg.moe().top_k);
            fp.expert_intermediate = static_cast<int>(cfg.moe().expert_intermediate);
            fp.batch_size = std::max(1, input.batch_size);
            fp.max_rows = total_tokens;
            fp.device_live_rows = live_rows_dev;
            fp.rms_eps = cfg.rmsNormEps();
            fp.relu_clamp = cfg.moe().relu_clamp;
            fp.expert_scale = cfg.moe().weights_scale;
            fp.expert_norm = cfg.moe().weights_norm;
            fp.router_bias_on_logits = cfg.moe().router_bias_on_logits;
            fp.verifier_serial_mode = is_mtp_verifier;

            if (!is_moe)
            {
                const int f_local = static_cast<int>(cfg.moe().dense_intermediate) / tp_size;
                fp.dense_up = makeMat(nc.ffn.dense_up, lp + "ffn_up.weight", f_local, H);
                fp.dense_down = makeMat(nc.ffn.dense_down, lp + "ffn_down.weight", H, f_local);
            }
            else
            {
                const int f_sh_local = static_cast<int>(cfg.moe().expert_intermediate) / tp_size;
                fp.shared_up = makeMat(nc.ffn.shared_up, lp + "ffn_up_shexp.weight", f_sh_local, H);
                fp.shared_down = makeMat(nc.ffn.shared_down, lp + "ffn_down_shexp.weight", H, f_sh_local);
                fp.router_w = makeMat(nc.ffn.router, lp + "ffn_gate_inp.weight", fp.num_experts, H);
                fp.router_bias = findTensor(lp + "exp_probs_b.bias", nc.ffn.router_bias);
                fp.latent_down = makeMat(nc.ffn.latent_down, lp + "ffn_latent_down.weight", D_latent, H);
                if (layer_cpu_ssd_moe)
                {
                    fp.cpu_expert_storage_cache = cpu_storage_cache;
                    fp.cpu_shortcut_handoff = shortcut_handoff;
                    fp.next_moe_layer_idx = next_ssd_moe_layer[static_cast<std::size_t>(local_l)];
                    fp.cpu_access_phase = cpu_access_phase;
                }
                else
                {
                    fp.routed_up_exps.resize(fp.num_experts);
                    fp.routed_down_exps.resize(fp.num_experts);
                    const auto *exp_reg = weight_mgr ? &weight_mgr->expertGemmRegistry() : nullptr;
                    for (int e = 0; e < fp.num_experts; ++e)
                    {
                        if (exp_reg)
                        {
                            fp.routed_up_exps[e].direct_engine =
                                exp_reg->getEngine(device, layer, e, ExpertGemmRegistry::WeightRole::UP);
                            fp.routed_down_exps[e].direct_engine =
                                exp_reg->getEngine(device, layer, e, ExpertGemmRegistry::WeightRole::DOWN);
                        }
                        if (!fp.routed_up_exps[e].direct_engine)
                        {
                            const std::string up_slot = "moe_L" + std::to_string(layer) + "_up_e" + std::to_string(e);
                            fp.routed_up_exps[e].prepared_ref = findPreparedRef(up_slot, device);
                        }
                        if (!fp.routed_down_exps[e].direct_engine)
                        {
                            const std::string dn_slot = "moe_L" + std::to_string(layer) + "_down_e" + std::to_string(e);
                            fp.routed_down_exps[e].prepared_ref = findPreparedRef(dn_slot, device);
                        }
                    }
                }
            }

            stageResidency(device).prepare(fp);

            graph.addNode(ffn_node, std::make_unique<NemoChonkFFNMoEMegakernelStage>(std::move(fp)), device);
            graph.addDependency(ffn_node, prev_node);
            prev_node = ffn_node;

            // 4. Single Fused FFN PeerPush AllReduce ([M, H] for DenseFFN or [M, H + 768] for MoE!)
            if (core_.needsTPAllreduce())
            {
                const std::string ar_node = "nemochonk_L" + std::to_string(layer) + "_ffn_ar";
                const int ar_cols = is_moe ? (H + D_latent) : H;
                const std::size_t ar_elems = static_cast<std::size_t>(total_tokens) * static_cast<std::size_t>(ar_cols);
                std::optional<NativeAllreduceRequestRows> ar_rows;
                if (device.is_gpu() && live_rows_dev)
                    ar_rows.emplace(1, total_tokens, ar_cols, live_rows_dev);
                auto ar_stage = core_.createTPAllreduceStage(
                    ffn_out_tensor, ar_elems, device, layer, /*is_attention=*/false, ar_node, ffn_out_id,
                    {}, std::nullopt, ar_rows, input.execution_phase);
                if (ar_stage)
                {
                    graph.addNode(ar_node, std::move(ar_stage), device);
                    graph.addDependency(ar_node, prev_node);
                    prev_node = ar_node;
                }
            }

            // 5. Defer wide-res write (+ MoE routed_norm -> latent_up) into next layer's prologue!
            pending_epilogue = {};
            pending_epilogue.prev_ar_buf = ffn_out_tensor;
            pending_epilogue.prev_ar_buf_id = ffn_out_id;
            pending_epilogue.hc_mix = findTensor(lp + "hc_ffn_mix.weight", nc.hc_ffn.mix);
            pending_epilogue.hc_write = findTensor(lp + "hc_ffn_write.weight", nc.hc_ffn.write);
            pending_epilogue.rms_eps = cfg.rmsNormEps();
            if (is_moe)
            {
                pending_epilogue.kind = nemochonk::PrevEpilogueKind::MoELatentUpWideResWrite;
                pending_epilogue.routed_norm_w = findTensor(lp + "ffn_routed_norm.weight", nc.ffn.routed_norm);
                pending_epilogue.latent_up = makeMat(nc.ffn.latent_up, lp + "ffn_latent_up.weight", H, D_latent);
            }
            else
            {
                pending_epilogue.kind = nemochonk::PrevEpilogueKind::PlainWideResWrite;
            }
        }

        // 6. Trunk Final Readout megakernel: applies L39 epilogue + hc_head_read + output_norm -> core_.buffers().layer_buffers.normalized
        const std::string final_node = "nemochonk_trunk_final_readout";
        NemoChonkHeadMTPMegakernelStage::Params hp;
        hp.stage_name = final_node;
        hp.device = device;
        hp.prepared_store = core_.preparedWeightStore();
        hp.mode = nemochonk::HeadMTPMegakernelInvocation::Mode::TrunkFinalReadout;
        hp.prev_epilogue = pending_epilogue;
        hp.streams = streams_buf;
        hp.output = core_.buffers().layer_buffers.normalized;
        hp.output_buffer_id = BufferId::NORMALIZED;
        hp.pre_norm_hidden_out = optBuf(BufferId::HIDDEN_STATE);
        hp.pre_norm_hidden_buffer_id = BufferId::HIDDEN_STATE;
        hp.scratch = scratch_buf;
        hp.hc_head_read = findTensor("hc_head_read.weight", nemochonk::hcHeadRead(core_.weights()));
        hp.norm_w = core_.modelFinalNorm();
        hp.d_model = H;
        hp.d_latent = D_latent;
        hp.batch_size = std::max(1, input.batch_size);
        hp.max_rows = total_tokens;
        hp.device_live_rows = live_rows_dev;
        hp.device_cached_tokens_mut = seq_cached_mut;
        hp.device_ring_head_mut = seq_ring_head_mut;
        hp.cpu_kv_cache = !device.is_gpu() ? input.kv_cache : nullptr;
        hp.max_ctx = core_.config().max_seq_len;
        hp.rms_eps = cfg.rmsNormEps();

        stageResidency(device).prepare(hp);

        graph.addNode(final_node, std::make_unique<NemoChonkHeadMTPMegakernelStage>(std::move(hp)), device);
        graph.addDependency(final_node, prev_node);
        return final_node;
    }

    ComputeGraph NemoChonkGraph::buildMTPGraph(
        int depth,
        const MTPDepthWeightBindings &weights,
        const MTPForwardInput &input,
        MTPForwardOutput &output)
    {
        const auto &nc_cfg = nemochonk::config(core_.config());
        if (!nc_cfg)
            throw std::invalid_argument("NemoChonkGraph::buildMTPGraph requires authenticated nemochonk::config");
        if (!core_.arena())
            throw std::invalid_argument("NemoChonkGraph::buildMTPGraph requires bound BufferArena");
        if (depth != 0 || input.batch_size <= 0 || input.seq_len <= 0 || (!input.kv_cache_only && input.seq_len != 1))
            throw std::invalid_argument("NemoChonkGraph::buildMTPGraph requires depth=0, positive shape, and seq_len=1 for draft");

        const DeviceId device = input.device.is_valid() ? input.device : core_.config().default_device;
        auto construction_input = mtpForwardConstructionInput(input);
        construction_input.device = device;
        ParticipantGraphCore::ForwardInputConstructionScope construction_scope(core_, construction_input);
        ComputeGraph graph;
        applyForwardGraphConstructionIntent(graph, construction_input);

        const auto &cfg = *nc_cfg;
        const int total_tokens = input.batch_size * input.seq_len;
        const int H = static_cast<int>(cfg.activations().compute);
        const int D_latent = static_cast<int>(cfg.moe().latent_dim);
        const int tp_size = std::max(1, core_.config().tp_ctx ? core_.config().tp_ctx->degree() : 1);
        const int mqa_q_local = static_cast<int>(cfg.mqa().query_heads) / tp_size;
        const int source_layer = weights.source_layer_index >= 0
                                     ? weights.source_layer_index
                                     : static_cast<int>(cfg.mainLayers());
        const std::string prefix = "mtp" + std::to_string(depth) + "_";
        const std::string lp = "blk." + std::to_string(source_layer) + ".";

        auto requireBuf = [&](BufferId id) -> TensorBase * {
            auto sp = core_.arena()->getSharedTensor(id);
            TensorBase *t = sp ? sp.get() : dynamic_cast<TensorBase *>(core_.arena()->getTensor(id));
            if (!t)
                throw std::runtime_error("NemoChonkGraph::buildMTPGraph missing arena buffer: " +
                                         std::string(nemochonk::bufferIdName(id)));
            return t;
        };

        TensorBase *shortcut_buf = requireBuf(nemochonk::NEMOCHONK_SHORTCUT);
        TensorBase *mixer_out_buf = requireBuf(nemochonk::NEMOCHONK_MIXER_OUT);
        TensorBase *ffn_ar_buf = requireBuf(nemochonk::NEMOCHONK_MOE_FUSED_AR);
        TensorBase *scratch_buf = requireBuf(nemochonk::NEMOCHONK_MEGAKERNEL_SCRATCH);
        TensorBase *mqa_k_cache = requireBuf(nemochonk::NEMOCHONK_MQA_K_CACHE);
        TensorBase *mqa_v_cache = requireBuf(nemochonk::NEMOCHONK_MQA_V_CACHE);
        TensorBase *idx_k_cache = requireBuf(nemochonk::NEMOCHONK_IDX_K_CACHE);

        // Compute the blk.40 MQA KV slot ordinal (immediately after all trunk MQA layers).
        int mqa_mtp_ordinal = 0;
        const int first_layer = core_.config().pp_layer_offset;
        const int end_layer = std::min<int>(first_layer + core_.config().n_layers, static_cast<int>(cfg.mainLayers()));
        for (int l = first_layer; l < end_layer; ++l)
        {
            if (!cfg.isGDPLayer(static_cast<uint32_t>(l)))
                ++mqa_mtp_ordinal;
        }

        std::unordered_map<std::string, const WeightBinding *> frozen_by_name;
        if (core_.weightBindings().original_frozen_source)
        {
            const auto &all = core_.weightBindings().original_frozen_source->bindings();
            frozen_by_name.reserve(all.size());
            for (const auto &b : all)
            {
                if ((b.prepared && b.prepared->device == device) ||
                    (b.residency.resident_device && *b.residency.resident_device == device) ||
                    b.residency.home_device == device)
                {
                    frozen_by_name[b.identity.canonical_name] = &b;
                }
            }
        }
        auto findBinding = [&](const std::string &wname) -> const WeightBinding * {
            auto it = frozen_by_name.find(wname);
            return it != frozen_by_name.end() ? it->second : nullptr;
        };
        auto findTensor = [&](const std::string &wname, const WeightBinding *fallback = nullptr) -> TensorBase * {
            if (const auto *b = findBinding(wname))
                return b->tensor;
            return fallback ? fallback->tensor : nullptr;
        };
        auto makeMat = [&](const WeightBinding *fallback, const std::string &wname, int rows, int cols) -> NemoChonkMatrixRef {
            NemoChonkMatrixRef ref;
            const WeightBinding *b = findBinding(wname);
            if (!b)
                b = fallback;
            if (b)
            {
                ref.tensor = b->tensor;
                if (auto pref = core_.preparedRefForGraphWeight(b, device); pref.has_value())
                    ref.prepared_ref = *pref;
            }
            if (ref.prepared_ref.kind == PreparedWeightKind::None)
                ref.prepared_ref = findPreparedRef(wname, device);
            ref.rows = rows;
            ref.cols = cols;
            return ref;
        };

        const std::int32_t *live_rows_dev =
            (input.kv_cache_only && input.sequence_lengths_device && device.is_gpu())
                ? input.sequence_lengths_device
                : nullptr;
        const int past_len = (input.position_ids && total_tokens > 0)
                                 ? std::max(0, input.position_ids[0])
                                 : ((!device.is_gpu() && input.kv_cache)
                                        ? static_cast<int>(input.kv_cache->sequenceState(0, 0).cached_tokens)
                                        : 0);
        const std::int32_t *past_len_dev =
            device.is_gpu()
                ? (input.position_ids_device
                       ? static_cast<const std::int32_t *>(input.position_ids_device)
                       : (input.kv_cache ? input.kv_cache->deviceSequenceCachedTokenCountPtr(0) : nullptr))
                : input.position_ids; // The graph is used again for the next draft.
        int *mtp_kv_cached_mut = nullptr;
        int *mtp_kv_ring_head_mut = nullptr;
        if (device.is_gpu() && input.kv_cache)
        {
            const int *seq_cached_ptr = input.kv_cache->deviceSequenceCachedTokenCountPtr(0);
            const int kv_first = input.kv_cache->first_layer_index();
            const int kv_count = input.kv_cache->n_layers();
            for (int l = kv_first; l < kv_first + kv_count; ++l)
            {
                if (!seq_cached_ptr || input.kv_cache->deviceCachedTokenCountPtr(l, 0) == seq_cached_ptr)
                {
                    mtp_kv_cached_mut = input.kv_cache->mutableDeviceCachedTokenCountPtr(l, 0);
                    mtp_kv_ring_head_mut = input.kv_cache->mutableDeviceRingHeadPtr(l, 0);
                    break;
                }
            }
        }

        // 1. Token embedding (borrowing trunk token_embd.weight)
        graph.addNode(prefix + "embedding",
                      ComputeStageFactory::createEmbedding({
                          .device_id = device,
                          .mpi_ctx = core_.mpiContext().get(),
                          .embed_table = core_.modelEmbeddingTable(),
                          .token_ids = input.draft_token_ids,
                          .token_ids_device = input.draft_token_ids_device,
                          .output = output.embedding,
                          .num_tokens = total_tokens,
                          .d_model = H,
                          .vocab_size = core_.config().vocab_size,
                          .vocab_offset = core_.embeddingVocabOffsetForCurrentGraph(device),
                          .local_vocab_size = core_.modelEmbeddingTable() ? static_cast<int>(core_.modelEmbeddingTable()->rows()) : 0,
                          .output_buffer_id = BufferId::MTP_EMBEDDING,
                          .prepared_ref = core_.preparedRefForGraphWeight(core_.modelEmbeddingBinding(), device),
                          .prepared_store = core_.preparedWeightStore(),
                      }),
                      device);
        std::string prev_node = prefix + "embedding";
        if (core_.usesVocabParallelEmbeddingForCurrentGraph() && core_.needsTPAllreduce())
        {
            std::optional<NativeAllreduceRequestRows> emb_ar_rows;
            if (device.is_gpu() && live_rows_dev)
                emb_ar_rows.emplace(input.batch_size, input.seq_len, static_cast<std::size_t>(H), live_rows_dev);
            auto ar = core_.createTPAllreduceStage(
                output.embedding,
                static_cast<std::size_t>(total_tokens) * static_cast<std::size_t>(H),
                device, -1, /*is_attention=*/false, prefix + "embedding_allreduce",
                BufferId::MTP_EMBEDDING, {}, std::nullopt, emb_ar_rows,
                input.kv_cache_only ? ForwardExecutionPhase::Prefill : ForwardExecutionPhase::Decode);
            if (ar)
            {
                graph.addNode(prefix + "embedding_allreduce", std::move(ar), device);
                graph.addDependency(prefix + "embedding_allreduce", prev_node);
                prev_node = prefix + "embedding_allreduce";
            }
        }

        // 2. MTPInputMix megakernel: RMSNorm(embd, enorm) || RMSNorm(terminal_hidden, hnorm) -> eh_proj -> output.projected
        {
            const std::string mix_node = prefix + "input_mix";
            NemoChonkHeadMTPMegakernelStage::Params mp;
            mp.stage_name = mix_node;
            mp.device = device;
            mp.prepared_store = core_.preparedWeightStore();
            mp.mode = nemochonk::HeadMTPMegakernelInvocation::Mode::MTPInputMix;
            mp.embd_in = output.embedding;
            mp.embd_buffer_id = BufferId::MTP_EMBEDDING;
            mp.hidden_in = input.terminal_hidden;
            mp.hidden_in_buffer_id = input.terminal_hidden_buffer_id;
            mp.output = output.projected;
            mp.output_buffer_id = BufferId::MTP_PROJECTED;
            mp.scratch = scratch_buf;
            mp.norm_w = findTensor(lp + "nextn.enorm.weight", weights.pre_fc_norm_embedding);
            mp.hnorm_w = findTensor(lp + "nextn.hnorm.weight", weights.pre_fc_norm_hidden);
            mp.eh_proj = makeMat(weights.fc, lp + "nextn.eh_proj.weight", H, 2 * H);
            mp.d_model = H;
            mp.d_latent = D_latent;
            mp.batch_size = std::max(1, input.batch_size);
            mp.max_rows = total_tokens;
            mp.device_live_rows = live_rows_dev;
            mp.rms_eps = cfg.rmsNormEps();
            stageResidency(device).prepare(mp);
            graph.addNode(mix_node, std::make_unique<NemoChonkHeadMTPMegakernelStage>(std::move(mp)), device);
            graph.addDependency(mix_node, prev_node);
            prev_node = mix_node;
        }

        // 3. blk.40 NoPE Sparse MQA + DSA megakernel (plain residual, slot mqa_mtp_ordinal)
        TensorBase *pre_exp_norm_w = findTensor(lp + "ffn_pre_exp_norm.weight", nullptr);
        const bool has_pre_exp_norm = (pre_exp_norm_w != nullptr);
        const auto cpu_storage_cache =
            !device.is_gpu() ? core_.config().moe.cpu_expert_storage_cache : nullptr;
        const bool layer_cpu_ssd_moe =
            !input.kv_cache_only && cpu_storage_cache && cpu_storage_cache->managesLayer(source_layer);
        std::shared_ptr<cpu::nemochonk::CPUShortcutRouteHandoff> shortcut_handoff;
        NemoChonkCPUShortcutPrefetchParams shortcut_prefetch_params{};
        if (layer_cpu_ssd_moe)
        {
            TensorBase *router_tensor = findTensor(lp + "ffn_gate_inp.weight", weights.fa_block.moe_gate);
            TensorBase *router_bias_tensor = findTensor(lp + "exp_probs_b.bias", nullptr);
            if (router_tensor)
            {
                cpu_storage_cache->registerScoreRoutedLayer(
                    source_layer,
                    router_tensor,
                    router_bias_tensor,
                    static_cast<int>(cfg.moe().top_k),
                    /*use_sigmoid=*/true);
            }
            if (has_pre_exp_norm)
            {
                shortcut_handoff = std::make_shared<cpu::nemochonk::CPUShortcutRouteHandoff>();
                shortcut_prefetch_params.storage_cache = cpu_storage_cache;
                shortcut_prefetch_params.handoff = shortcut_handoff;
                shortcut_prefetch_params.access_phase = CpuRoutedExpertAccessPhase::Decode;
                shortcut_prefetch_params.router_w = makeMat(
                    weights.fa_block.moe_gate, lp + "ffn_gate_inp.weight",
                    static_cast<int>(cfg.moe().expert_count), H);
                shortcut_prefetch_params.router_bias = router_bias_tensor;
                shortcut_prefetch_params.num_experts = static_cast<int>(cfg.moe().expert_count);
                shortcut_prefetch_params.top_k = static_cast<int>(cfg.moe().top_k);
                shortcut_prefetch_params.expert_scale = cfg.moe().weights_scale;
                shortcut_prefetch_params.expert_norm = cfg.moe().weights_norm;
                shortcut_prefetch_params.router_bias_on_logits = cfg.moe().router_bias_on_logits;
            }
        }
        {
            NemoChonkMQADSAMegakernelStage::Params p;
            p.layer_idx = source_layer;
            // Pages of its own hold the predictor alone.
            if (input.pooled_kv) p.seats = {input.pooled_kv};
            else if (input.pooled_kv_group) p.seats = *input.pooled_kv_group;
            p.mqa_layer_ordinal = mqa_mtp_ordinal;
            p.device = device;
            p.prepared_store = core_.preparedWeightStore();
            p.streams = output.projected;
            p.streams_buffer_id = BufferId::MTP_PROJECTED;
            p.shortcut_out = has_pre_exp_norm ? shortcut_buf : nullptr;
            p.mixer_out = mixer_out_buf;
            p.scratch = scratch_buf;
            p.attn_norm_w = findTensor(lp + "attn_norm.weight", weights.fa_block.attn_norm);
            p.ffn_pre_exp_norm_w = pre_exp_norm_w;
            p.has_moe_shortcut = has_pre_exp_norm && !input.kv_cache_only;
            p.is_mtp_plain_residual = true;
            p.kv_cache_only = input.kv_cache_only;

            const int hd = static_cast<int>(cfg.mqa().head_dim);
            const int q_dim = mqa_q_local * hd;
            p.wq = makeMat(weights.fa_block.wq, lp + "attn_q.weight", q_dim, H);
            p.wk = makeMat(weights.fa_block.wk, lp + "attn_k.weight", hd, H);
            p.wv = makeMat(weights.fa_block.wv, lp + "attn_v.weight", hd, H);
            p.wo = makeMat(weights.fa_block.wo, lp + "attn_output.weight", H, q_dim);
            p.idx_q_norm_w = findTensor(lp + "indexer.q_norm.weight", nullptr);
            p.idx_q_norm_b = findTensor(lp + "indexer.q_norm.bias", nullptr);
            p.idx_k_norm_w = findTensor(lp + "indexer.k_norm.weight", nullptr);
            p.idx_k_norm_b = findTensor(lp + "indexer.k_norm.bias", nullptr);
            p.idx_q_b = makeMat(nullptr, lp + "indexer.attn_q_b.weight",
                                static_cast<int>(cfg.mqa().indexer_heads * cfg.mqa().indexer_dim), H);
            p.idx_k = makeMat(nullptr, lp + "indexer.attn_k.weight",
                              static_cast<int>(cfg.mqa().indexer_dim), H);
            p.idx_proj = makeMat(nullptr, lp + "indexer.proj.weight",
                                 static_cast<int>(cfg.mqa().indexer_heads), H);
            p.kv_k_cache = mqa_k_cache;
            p.kv_v_cache = mqa_v_cache;
            p.idx_k_cache = idx_k_cache;
            p.d_model = H;
            p.local_q_heads = mqa_q_local;
            p.head_dim = hd;
            p.idx_heads = static_cast<int>(cfg.mqa().indexer_heads);
            p.idx_dim = static_cast<int>(cfg.mqa().indexer_dim);
            p.idx_top_k = static_cast<int>(cfg.mqa().indexer_top_k);
            p.max_seq_len = core_.config().max_seq_len;
            p.batch_size = std::max(1, input.batch_size);
            p.max_rows = total_tokens;
            p.past_len = past_len;
            p.device_live_rows = live_rows_dev;
            p.device_past_len = past_len_dev;
            p.device_cached_tokens_mut = mtp_kv_cached_mut;
            p.device_ring_head_mut = mtp_kv_ring_head_mut;
            p.cpu_kv_cache = !device.is_gpu() ? input.kv_cache : nullptr;
            p.rms_eps = cfg.rmsNormEps();
            p.ln_eps = cfg.mqa().layer_norm_eps;
            p.cpu_shortcut_prefetch = shortcut_prefetch_params;

            const std::string mqa_node = prefix + "mqa_dsa";
            stageResidency(device).prepare(p);
            graph.addNode(mqa_node, std::make_unique<NemoChonkMQADSAMegakernelStage>(std::move(p)), device);
            graph.addDependency(mqa_node, prev_node);
            prev_node = mqa_node;
        }

        if (input.kv_cache_only)
        {
            core_.sealInferenceTransactionGraph(graph, prev_node);
            return graph;
        }

        // 4. blk.40 Mixer PeerPush AllReduce
        if (core_.needsTPAllreduce())
        {
            const std::string ar_node = prefix + "mixer_ar";
            auto ar_stage = core_.createTPAllreduceStage(
                mixer_out_buf, static_cast<std::size_t>(total_tokens) * static_cast<std::size_t>(H),
                device, source_layer, /*is_attention=*/true, ar_node, nemochonk::NEMOCHONK_MIXER_OUT,
                {}, std::nullopt, std::nullopt, ForwardExecutionPhase::Decode);
            if (ar_stage)
            {
                graph.addNode(ar_node, std::move(ar_stage), device);
                graph.addDependency(ar_node, prev_node);
                prev_node = ar_node;
            }
        }

        // 5. blk.40 Latent Shortcut MoE megakernel (plain residual on output.projected)
        {
            auto weight_mgr = core_.modelContext() ? core_.modelContext()->concreteWeightManager() : nullptr;
            NemoChonkFFNMoEMegakernelStage::Params fp;
            fp.layer_idx = source_layer;
            fp.device = device;
            fp.prepared_store = core_.preparedWeightStore();
            fp.streams = output.projected;
            fp.streams_buffer_id = BufferId::MTP_PROJECTED;
            fp.attn_out = mixer_out_buf;
            fp.shortcut_in = has_pre_exp_norm ? shortcut_buf : nullptr;
            fp.output_buf = ffn_ar_buf;
            fp.output_buf_id = nemochonk::NEMOCHONK_MOE_FUSED_AR;
            fp.scratch = scratch_buf;
            fp.ffn_norm_w = findTensor(lp + "ffn_norm.weight", weights.fa_block.ffn_norm);
            fp.is_mtp_plain_residual = true;
            fp.is_moe = true;
            fp.d_model = H;
            fp.d_latent = D_latent;
            fp.num_experts = static_cast<int>(cfg.moe().expert_count);
            fp.top_k = static_cast<int>(cfg.moe().top_k);
            fp.expert_intermediate = static_cast<int>(cfg.moe().expert_intermediate);
            fp.batch_size = std::max(1, input.batch_size);
            fp.max_rows = total_tokens;
            fp.rms_eps = cfg.rmsNormEps();
            fp.relu_clamp = cfg.moe().relu_clamp;
            fp.expert_scale = cfg.moe().weights_scale;
            fp.expert_norm = cfg.moe().weights_norm;
            fp.router_bias_on_logits = cfg.moe().router_bias_on_logits;

            const int f_sh_local = static_cast<int>(cfg.moe().expert_intermediate) / tp_size;
            fp.shared_up = makeMat(weights.fa_block.shared_expert_up, lp + "ffn_up_shexp.weight", f_sh_local, H);
            fp.shared_down = makeMat(weights.fa_block.shared_expert_down, lp + "ffn_down_shexp.weight", H, f_sh_local);
            fp.router_w = makeMat(weights.fa_block.moe_gate, lp + "ffn_gate_inp.weight", fp.num_experts, H);
            fp.router_bias = findTensor(lp + "exp_probs_b.bias", nullptr);
            fp.latent_down = makeMat(nullptr, lp + "ffn_latent_down.weight", D_latent, H);
            if (layer_cpu_ssd_moe)
            {
                fp.cpu_expert_storage_cache = cpu_storage_cache;
                fp.cpu_shortcut_handoff = shortcut_handoff;
                fp.next_moe_layer_idx = -1;
                fp.cpu_access_phase = CpuRoutedExpertAccessPhase::Decode;
            }
            else
            {
                fp.routed_up_exps.resize(fp.num_experts);
                fp.routed_down_exps.resize(fp.num_experts);
                const auto *exp_reg = weight_mgr ? &weight_mgr->expertGemmRegistry() : nullptr;
                for (int e = 0; e < fp.num_experts; ++e)
                {
                    if (exp_reg)
                    {
                        fp.routed_up_exps[e].direct_engine =
                            exp_reg->getEngine(device, source_layer, e, ExpertGemmRegistry::WeightRole::UP);
                        fp.routed_down_exps[e].direct_engine =
                            exp_reg->getEngine(device, source_layer, e, ExpertGemmRegistry::WeightRole::DOWN);
                    }
                    if (!fp.routed_up_exps[e].direct_engine)
                        fp.routed_up_exps[e].prepared_ref = findPreparedRef("moe_L" + std::to_string(source_layer) + "_up_e" + std::to_string(e), device);
                    if (!fp.routed_down_exps[e].direct_engine)
                        fp.routed_down_exps[e].prepared_ref = findPreparedRef("moe_L" + std::to_string(source_layer) + "_down_e" + std::to_string(e), device);
                }
            }

            const std::string ffn_node = prefix + "moe";
            stageResidency(device).prepare(fp);
            graph.addNode(ffn_node, std::make_unique<NemoChonkFFNMoEMegakernelStage>(std::move(fp)), device);
            graph.addDependency(ffn_node, prev_node);
            prev_node = ffn_node;
        }

        // 6. blk.40 Fused MoE PeerPush AllReduce ([M, H + D_latent])
        if (core_.needsTPAllreduce())
        {
            const std::string ar_node = prefix + "ffn_ar";
            const std::size_t ar_elems = static_cast<std::size_t>(total_tokens) * static_cast<std::size_t>(H + D_latent);
            auto ar_stage = core_.createTPAllreduceStage(
                ffn_ar_buf, ar_elems, device, source_layer, /*is_attention=*/false,
                ar_node, nemochonk::NEMOCHONK_MOE_FUSED_AR,
                {}, std::nullopt, std::nullopt, ForwardExecutionPhase::Decode);
            if (ar_stage)
            {
                graph.addNode(ar_node, std::move(ar_stage), device);
                graph.addDependency(ar_node, prev_node);
                prev_node = ar_node;
            }
        }

        // 7. blk.40 Final Readout megakernel: residual += shared + latent_up(routed_norm(routed)) -> shared_head_norm -> output.hidden
        {
            const std::string readout_node = prefix + "final_readout";
            NemoChonkHeadMTPMegakernelStage::Params hp;
            hp.stage_name = readout_node;
            hp.device = device;
            hp.prepared_store = core_.preparedWeightStore();
            hp.mode = nemochonk::HeadMTPMegakernelInvocation::Mode::MTPFinalReadout;
            hp.prev_epilogue.kind = nemochonk::PrevEpilogueKind::MTPPlainResidualMoELatentUp;
            hp.prev_epilogue.prev_ar_buf = ffn_ar_buf;
            hp.prev_epilogue.prev_ar_buf_id = nemochonk::NEMOCHONK_MOE_FUSED_AR;
            hp.prev_epilogue.routed_norm_w = findTensor(lp + "ffn_routed_norm.weight", nullptr);
            hp.prev_epilogue.latent_up = makeMat(nullptr, lp + "ffn_latent_up.weight", H, D_latent);
            hp.prev_epilogue.rms_eps = cfg.rmsNormEps();
            hp.streams = output.projected;
            hp.streams_buffer_id = BufferId::MTP_PROJECTED;
            hp.output = output.hidden;
            hp.output_buffer_id = BufferId::MTP_HIDDEN;
            hp.scratch = scratch_buf;
            hp.norm_w = findTensor(lp + "nextn.shared_head_norm.weight", weights.final_norm);
            hp.d_model = H;
            hp.d_latent = D_latent;
            hp.batch_size = std::max(1, input.batch_size);
            hp.max_rows = total_tokens;
            hp.rms_eps = cfg.rmsNormEps();
            stageResidency(device).prepare(hp);
            graph.addNode(readout_node, std::make_unique<NemoChonkHeadMTPMegakernelStage>(std::move(hp)), device);
            graph.addDependency(readout_node, prev_node);
            prev_node = readout_node;
        }

        // 8. Shared LM Head + terminal logits collective (with compact shard argmax when enabled)
        const bool mirror_mtp_lm_head = core_.mirroredMTPHeadConfigured();
        ParticipantGraphCore::MirroredMTPHeadScope mirrored_head_scope(core_, mirror_mtp_lm_head);
        const ParticipantGraphCore::FinalProjectionPolicy mtp_final_projection = core_.resolveFinalProjectionPolicy({
            .norm_source = ParticipantGraphCore::FinalNormSource::MTPSidecarNorm,
            .mtp_norm = findTensor(lp + "nextn.shared_head_norm.weight", weights.final_norm),
            .full_vocab_output = output.logits,
            .column_parallel_output = output.logits,
            .total_tokens = total_tokens,
            .force_full_vocabulary_head = mirror_mtp_lm_head,
            .compute_all_positions = true,
        });
        const bool spans_multiple_global_ranks =
            (core_.config().tp_ctx != nullptr && !core_.config().tp_ctx->isLocal() && core_.config().tp_ctx->degree() > 1) ||
            (core_.config().tp_ctx == nullptr && core_.mpiContext() != nullptr && core_.mpiContext()->world_size() > 1);
        const auto mtp_logits_collective = resolveMTPTerminalLogitsCollective({
            .layout = core_.config().mtpTerminalLogitsLayout(),
            .sidecar_produces_logits = true,
            .spans_multiple_global_ranks = spans_multiple_global_ranks,
            .native_local_gpu_tp = core_.config().hasNativeLocalVocabularyGather(),
        });
        const bool use_compact_shard_argmax =
            input.compact_shard_argmax &&
            device.is_gpu() &&
            mtp_logits_collective == MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather &&
            input.argmax_partial_values_device &&
            input.argmax_partial_indices_device &&
            input.argmax_partial_capacity >= 1;
        const bool use_fused_lm_head_argmax = use_compact_shard_argmax && total_tokens == 1;
        std::optional<LMHeadStage::FusedShardLocalArgmax> fused_shard_argmax;
        if (use_fused_lm_head_argmax)
        {
            fused_shard_argmax = LMHeadStage::FusedShardLocalArgmax{
                .pairs_output = output.gathered_logits,
                .vocab_offset = core_.config().tp_device_idx * core_.config().vocab_local,
                .argmax_partial_values_device = input.argmax_partial_values_device,
                .argmax_partial_indices_device = input.argmax_partial_indices_device,
                .argmax_partial_capacity = input.argmax_partial_capacity,
                .pairs_output_buffer_id = BufferId::MTP_LOGITS_GATHERED,
                .pack_shard_top2_confidence = device.is_cuda(),
            };
        }

        const auto lm_prepared_ref = core_.preparedRefForGraphWeight(mtp_final_projection.lm_head_binding, device);
        const bool use_shadow_screen =
            use_fused_lm_head_argmax &&
            core_.config().tp_ctx && core_.config().tp_ctx->degree() > 1 &&
            LMHeadStage::isPreparedWeightEligibleForShadowScreen(
                core_.config().lm_head_shadow_screen_policy,
                core_.preparedWeightStore(),
                lm_prepared_ref,
                mtp_final_projection.serial_equivalent_partition_width,
                nullptr);

        std::optional<LMHeadStage::CPUShadowScreenConfig> cpu_shadow_cfg;
        bool cpu_terminal_allgather_fused = false;
        const char *cpu_shadow_env = DebugEnv::envValue("LLAMINAR_CPU_MTP_LM_HEAD_SHADOW");
        const bool cpu_shadow_enabled = !cpu_shadow_env || !DebugEnv::isFalseyEnvValue(cpu_shadow_env);
        if (!device.is_gpu() &&
            !core_.config().paged_serving_state &&
            input.cpu_greedy_shadow_argmax &&
            cpu_shadow_enabled &&
            total_tokens == 1 &&
            !live_rows_dev &&
            output.hidden != nullptr && output.hidden->native_type() == TensorType::FP32 &&
            output.logits != nullptr && output.logits->native_type() == TensorType::FP32 &&
            mtp_final_projection.serial_equivalent_partition_width == 0 &&
            mtp_final_projection.lm_head_vocab_size >= 4096 &&
            mtp_final_projection.lm_head_weight != nullptr &&
            core_.preparedWeightStore() != nullptr &&
            lm_prepared_ref.has_value() &&
            core_.preparedWeightStore()->contains(*lm_prepared_ref) &&
            native_quantised_formats::forQuantType(
                tensorTypeName(mtp_final_projection.lm_head_weight->native_type())) != nullptr)
        {
            auto *native_lm_kernel = dynamic_cast<cpu::native_quantised::CPUNativeQuantisedGemmKernel *>(
                core_.preparedWeightStore()->gemmKernel(*lm_prepared_ref));
            const auto shadow_slab =
                native_lm_kernel
                    ? cpu::lm_head_shadow::getOrBuildCPULMHeadShadowSlab(native_lm_kernel->packedWeights())
                    : nullptr;
            if (shadow_slab && shadow_slab->valid())
            {
                const bool use_col_tp =
                    mtp_logits_collective != MTPTerminalLogitsCollective::None &&
                    core_.config().tp_ctx != nullptr &&
                    core_.config().tp_ctx->degree() > 1;
                LMHeadStage::CPUShadowScreenConfig scfg{};
                scfg.mode = static_cast<std::uint8_t>(cpu::lm_head_shadow::CPULMHeadShadowMode::ExactCertified);
                scfg.vocab_offset = use_col_tp ? (core_.config().tp_device_idx * core_.config().vocab_local) : 0;
                scfg.full_vocab = core_.config().vocab_size;
                scfg.refine_top_k = 64;
                scfg.compact_producer_tag = cpu::lm_head_shadow::CPULMHeadShadowCompactResult::kProducerMTP0;
                if (use_col_tp && output.gathered_logits)
                {
                    scfg.gathered_logits = output.gathered_logits;
                    scfg.gathered_logits_buffer_id = BufferId::MTP_LOGITS_GATHERED;
                    scfg.tp_ctx = core_.config().tp_ctx;
                    cpu_terminal_allgather_fused = true;
                }
                cpu_shadow_cfg = std::move(scfg);
            }
        }

        auto makeLMParams = [&](std::optional<LMHeadStage::FusedShardLocalArgmax> fused_cfg) {
            return LMHeadStage::Params{
                .device_id = device,
                .hidden_states = output.hidden,
                .lm_head_weight = mtp_final_projection.lm_head_weight,
                .logits = output.logits,
                .seq_len = total_tokens,
                .d_model = H,
                .vocab_size = mtp_final_projection.lm_head_vocab_size,
                .serial_equivalent_partition_width =
                    mtp_final_projection.serial_equivalent_partition_width,
                .use_prefill_replay_row_offset = false,
                .compute_all_positions = true,
                .fused_shard_local_argmax = std::move(fused_cfg),
                .cpu_shadow_screen = cpu_shadow_cfg,
                .lm_head_shadow_screen_policy = core_.config().lm_head_shadow_screen_policy,
                .input_buffer_id = BufferId::MTP_HIDDEN,
                .output_buffer_id = BufferId::MTP_LOGITS,
                .prepared_ref = lm_prepared_ref,
                .prepared_store = core_.preparedWeightStore(),
            };
        };

        std::string terminal_dep;
        if (use_shadow_screen)
        {
            const auto rows = DeviceRowRange::fullyActive(total_tokens);
            const int gather_offset_floats = static_cast<int>(
                NativeVocabularyAllGatherStage::shardArgmaxGatherOffsetFloats(rows.capacity()));
            auto phase_a = *fused_shard_argmax;
            phase_a.shadow_phase = LMHeadStage::ShadowScreenPhase::ScreenAndSeed;
            phase_a.pack_shard_top2_confidence = false;
            graph.addNode(prefix + "lm_head_shadow_screen",
                          ComputeStageFactory::createLMHead(makeLMParams(std::move(phase_a))),
                          device);
            graph.addDependency(prefix + "lm_head_shadow_screen", prev_node);
            const std::string seed_gathered = core_.addTerminalLogitsCollectiveToGraph(
                graph, prefix + "lm_head_shadow_screen", {
                    .collective = mtp_logits_collective,
                    .local_logits = output.logits,
                    .full_logits = output.gathered_logits,
                    .rows = rows,
                    .input_id = BufferId::MTP_LOGITS,
                    .output_id = BufferId::MTP_LOGITS_GATHERED,
                    .device = device,
                    .stage_name = prefix + "lm_head_shadow_seed_allgather",
                    .compact_shard_argmax = true,
                });
            auto phase_b = *fused_shard_argmax;
            phase_b.shadow_phase = LMHeadStage::ShadowScreenPhase::CompactAndRefine;
            phase_b.shadow_seed_participants = core_.config().tp_ctx->degree();
            phase_b.shadow_gather_offset_floats = gather_offset_floats;
            graph.addNode(prefix + "lm_head",
                          ComputeStageFactory::createLMHead(makeLMParams(std::move(phase_b))),
                          device);
            graph.addDependency(prefix + "lm_head", seed_gathered);
            terminal_dep = prefix + "lm_head";
        }
        else
        {
            graph.addNode(prefix + "lm_head",
                          ComputeStageFactory::createLMHead(makeLMParams(std::move(fused_shard_argmax))),
                          device);
            graph.addDependency(prefix + "lm_head", prev_node);
            terminal_dep = prefix + "lm_head";
        }

        if (use_compact_shard_argmax && !use_fused_lm_head_argmax)
        {
            const std::string shard_stage_name = prefix + "lm_head_shard_argmax";
            ShardLocalArgmaxStage::Params shard_params;
            shard_params.device_id = device;
            shard_params.local_logits = output.logits;
            shard_params.pairs_output = output.gathered_logits;
            shard_params.rows = DeviceRowRange::fullyActive(total_tokens);
            shard_params.local_vocabulary = core_.config().vocab_local;
            shard_params.vocab_offset = core_.config().tp_device_idx * core_.config().vocab_local;
            shard_params.argmax_partial_values_device = input.argmax_partial_values_device;
            shard_params.argmax_partial_indices_device = input.argmax_partial_indices_device;
            shard_params.argmax_partial_capacity = input.argmax_partial_capacity;
            shard_params.input_id = BufferId::MTP_LOGITS;
            shard_params.output_id = BufferId::MTP_LOGITS_GATHERED;
            shard_params.stage_name = shard_stage_name;
            graph.addNode(shard_stage_name, std::make_unique<ShardLocalArgmaxStage>(std::move(shard_params)), device);
            graph.addDependency(shard_stage_name, terminal_dep);
            terminal_dep = shard_stage_name;
        }

        const std::string terminal_node = cpu_terminal_allgather_fused
            ? terminal_dep
            : core_.addTerminalLogitsCollectiveToGraph(graph, terminal_dep, {
                .collective = mtp_logits_collective,
                .local_logits = output.logits,
                .full_logits = output.gathered_logits,
                .rows = DeviceRowRange::fullyActive(total_tokens),
                .input_id = BufferId::MTP_LOGITS,
                .output_id = BufferId::MTP_LOGITS_GATHERED,
                .device = device,
                .stage_name = prefix + "lm_head_allgather",
                .compact_shard_argmax = use_compact_shard_argmax,
                .compact_shard_argmax_top2 = use_fused_lm_head_argmax && device.is_cuda(),
            });
        core_.sealInferenceTransactionGraph(graph, terminal_node);
        return graph;
    }

} // namespace llaminar2
