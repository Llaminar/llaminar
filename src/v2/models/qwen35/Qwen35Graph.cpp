/**
 * @file Qwen35Graph.cpp
 * @brief Declarative Qwen 3.5-family forward and recursive MTP graph wiring.
 *
 * This builder binds model-owned buffers and weights into participant-local
 * compute graphs.  It declares dependencies, sharding-aware collectives, MTP
 * input ownership, and transaction terminal nodes; orchestration remains in
 * the runner/executor layers.  Diagnostic metadata identifies existing graph
 * values only and must not introduce alternate arithmetic or lifecycle paths.
 *
 * Query-local QFN K/V matrices bind original-output arithmetic from immutable
 * prepared source slices. Q arithmetic and separately retained families remain
 * independent; unsupported source ownership fails before graph publication.
 */

#include "Qwen35Graph.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"
#include "execution/mtp/MTPForwardConstruction.h"
#include "execution/compute_stages/stages/GDNSpeculativeWorkspaceContract.h"
#include "execution/compute_stages/stages/GDNLiveStateWorkspaceContract.h"
#include "kernels/gdn/GDNPreparedQK.h"
#include "kernels/common/PagedBodyRecorder.h"
#include "../../config/GDNHeadAssignment.h"
#include "Qwen35Schema.h"
#include "../qwen4exp/Qwen4ExpProjectionWorkspace.h"
#include "../../collective/ILocalTPContext.h"
#include "../../execution/compute_stages/ComputeStages.h"
#include "../../execution/local_execution/graph/GraphBuildUtils.h"
#include "../../kernels/HybridKVCacheConfig.h"
#include "../../kernels/IHybridKVCache.h"
#include "../../kernels/KernelFactory.h"
#include "../../loaders/PreparedWeightStore.h"
#include "../../tensors/TensorKernels.h"
#include "../../utils/Assertions.h"
#include "../../utils/Logger.h"

#include "../qwen4exp/Qwen4ExpConfig.h"
#include "../qwen4exp/Qwen4ExpGraphExtension.h"
#include <algorithm>
#include <iterator>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

namespace llaminar2
{
    using KernelFactory = llaminar::v2::kernels::KernelFactory;

    namespace
    {
        int embeddingVocabOffsetForDevice(const GraphConfig &config, DeviceId device)
        {
            if (!config.tp_config)
                return 0;

            if (const auto *assignment = config.getAssignment())
            {
                if (assignment->device == device)
                    return assignment->vocab_start;
            }

            for (const auto &assignment : config.tp_config->assignments())
            {
                if (assignment.device == device)
                    return assignment.vocab_start;
            }
            return 0;
        }
    }

    // =========================================================================
    // Constructors
    // =========================================================================

    Qwen35Graph::Qwen35Graph(
        std::shared_ptr<ModelContext> model_ctx,
        std::shared_ptr<IMPIContext> mpi_ctx,
        const GraphConfig &config)
        : QwenGraphBase(std::move(model_ctx), std::move(mpi_ctx), config)
    {
    }

    Qwen35Graph::ScopedMTPGraphContext::ScopedMTPGraphContext(
        Qwen35Graph &graph,
        int depth_idx) noexcept
        : graph_(graph),
          previous_active_(graph.mtp_graph_context_active_),
          previous_depth_idx_(graph.mtp_graph_depth_idx_),
          previous_prefill_rows_(graph.prefill_collective_rows_)
    {
        graph_.mtp_graph_context_active_ = true;
        graph_.mtp_graph_depth_idx_ = depth_idx;
        graph_.prefill_collective_rows_.reset();
    }

    Qwen35Graph::ScopedMTPGraphContext::~ScopedMTPGraphContext()
    {
        graph_.mtp_graph_context_active_ = previous_active_;
        graph_.mtp_graph_depth_idx_ = previous_depth_idx_;
        graph_.prefill_collective_rows_ = previous_prefill_rows_;
    }

    std::string Qwen35Graph::ffnGraphStagePrefix(int layer_idx) const
    {
        if (mtpGraphContextActive())
        {
            return "MTP" +
                   std::to_string(std::max(0, mtpGraphDepthIndex())) +
                   "_";
        }
        return QwenGraphBase::ffnGraphStagePrefix(layer_idx);
    }

    Qwen35Graph::Qwen35Graph(
        const GraphConfig &config,
        std::shared_ptr<IMPIContext> mpi_ctx)
        : QwenGraphBase(config, std::move(mpi_ctx))
    {
    }

    // =========================================================================
    // GDN Layer Type Detection
    // =========================================================================

    bool Qwen35Graph::isGDNLayer(int layer_idx) const
    {
        if (layer_idx < 0 || layer_idx >= static_cast<int>(config_.layer_types.size()))
            return false;
        return config_.layer_types[layer_idx] == "gdn";
    }

    // =========================================================================
    // Schema
    // =========================================================================

    GraphSchema Qwen35Graph::getSchema() const
    {
        Qwen35SchemaFactory factory;
        GraphSchema schema = factory.createSchema();
        completeHybridSchema(schema);
        return schema;
    }

    void Qwen35Graph::completeHybridSchema(GraphSchema &schema) const
    {
        if (config_.default_device.is_rocm() &&
            gdn::ScalarPreparedQKLayout::supportsNativeGeometry(
                config_.gdn.state_size, config_.gdn.conv_kernel_size))
            schema.layer_buffers.push_back({"gdn_prepared_qk",{"1","gdn_prepared_qk_columns"},
                "fp32",BufferSemantic::Scratch,"",0,"Scalar normalized/scaled Q/K activation"});

        // Populate layer_template_names from config_.layer_types
        if (!config_.layer_types.empty())
        {
            if (config_.pp_layer_offset < 0 || config_.n_layers < 0 ||
                std::size_t(config_.pp_layer_offset) > config_.layer_types.size() ||
                std::size_t(config_.n_layers) >
                    config_.layer_types.size() - std::size_t(config_.pp_layer_offset))
                throw std::invalid_argument("Hybrid schema lacks its complete global layer interval");
            schema.layer_template_names.resize(config_.n_layers);
            for (int i = 0; i < config_.n_layers; ++i)
                schema.layer_template_names[i] = config_.layer_types[
                    std::size_t(config_.pp_layer_offset) + i];
        }

    }

    // =========================================================================
    // setArena — wire GDN-specific buffers after base Qwen2 wiring
    // =========================================================================

    void Qwen35Graph::setArena(BufferArena *arena)
    {
        QwenGraphBase::setArena(arena);
        // GDN extension buffers are automatically discovered by
        // initializeInferenceStateFromArena() via forEachRegistered().
        // No manual wiring needed — the schema + resolver config register
        // them, and the auto-discovery pipeline handles propagation.
    }

    bool Qwen35Graph::gdnLiveStateAllGatherAvailable(int total_tokens, DeviceId device) const
    {
        (void)total_tokens;
        if (!device.is_gpu() ||
            !config_.dense_tp_enabled ||
            !config_.dense_tp_decode_replicated ||
            !config_.qkv_column_parallel ||
            !hasDecodeReplicatedDenseWeightSource() ||
            !config_.tp_ctx ||
            !config_.tp_ctx->isLocal())
        {
            return false;
        }

        const auto *local_tp = static_cast<const ILocalTPContext *>(config_.tp_ctx);
        if (local_tp->degree() <= 1)
            return false;
        const auto backend = local_tp->backend();
        if (backend != CollectiveBackendType::NCCL &&
            backend != CollectiveBackendType::RCCL)
        {
            return false;
        }
        const int degree = local_tp->degree();
        const int n_k_heads_full = config_.gdn.group_count > 0
                                       ? config_.gdn.group_count
                                       : config_.n_heads;
        const int n_v_heads_full = config_.gdn.time_step_rank > 0
                                       ? config_.gdn.time_step_rank
                                       : n_k_heads_full;
        if (n_v_heads_full <= 0 ||
            n_k_heads_full <= 0 ||
            config_.gdn.state_size <= 0 ||
            config_.gdn.conv_kernel_size <= 1)
        {
            return false;
        }

        const GDNLinkedLiveStateGeometry geometry{
            .global_key_heads = n_k_heads_full,
            .global_value_heads = n_v_heads_full,
            .key_width = config_.gdn.state_size,
            .value_width = config_.gdn.state_size,
            .conv_history_length = config_.gdn.conv_kernel_size - 1,
        };
        return geometry.resolve(
                   GDNLinkedLiveStateKind::ConvHistory,
                   degree).has_value() &&
               geometry.resolve(
                   GDNLinkedLiveStateKind::Recurrence,
                   degree).has_value();
    }

    // =========================================================================
    // Resolver Config — extends Qwen2 with GDN-specific formulas + mappings
    // =========================================================================

    GraphResolverConfig Qwen35Graph::getResolverConfig(int seq_len) const
    {
        // Start with Qwen2's resolver config (covers standard dimensions)
        GraphResolverConfig config = QwenGraphBase::getResolverConfig(seq_len);

        // Add GDN-specific shape formulas (used by Qwen35Schema buffer specs)
        // Use TP-aware local dimensions: scale GDN head counts by the same ratio
        // as the FA attention path (local_n_heads / n_heads).
        const int n_k_heads_full = config_.gdn.group_count > 0
                                       ? config_.gdn.group_count
                                       : config_.n_heads;
        const int n_v_heads_full = config_.gdn.time_step_rank > 0
                                       ? config_.gdn.time_step_rank
                                       : n_k_heads_full;
        int n_k_heads_local = n_k_heads_full;
        int n_v_heads_local = n_v_heads_full;
        const int resolver_local_n_heads = config.local_n_heads > 0
                                               ? config.local_n_heads
                                               : config_.local_n_heads;
        // A phase-split arena must accommodate a complete replicated decode
        // graph on every participant.  Its full-width GDN buffers therefore
        // have no TP offset, even though the prefill graph still owns only the
        // participant's sharded weights and head interval.
        if (config_.qkv_column_parallel &&
            !config_.dense_tp_decode_replicated &&
            resolver_local_n_heads > 0 && config_.n_heads > 0)
        {
            const GDNHeadAssignment assignment =
                GDNHeadAssignment::fromPartition(
                    n_k_heads_full,
                    n_v_heads_full,
                    config_.head_start,
                    resolver_local_n_heads,
                    config_.n_heads);
            n_k_heads_local = assignment.localKeyHeads();
            n_v_heads_local = assignment.localValueHeads();
        }
        const int d_k = config_.gdn.state_size;
        const int key_dim = n_k_heads_local * d_k;
        const int gdn_inner = config_.gdn.inner_size > 0
                                  ? (config_.gdn.inner_size * n_v_heads_local / n_v_heads_full)
                                  : n_v_heads_local * config_.gdn.state_size;
        config.custom_formulas["gdn_inner_size"] =
            static_cast<size_t>(gdn_inner);
        config.custom_formulas["gdn_qkv_dim"] =
            static_cast<size_t>(2 * key_dim + gdn_inner);
        if (config_.default_device.is_rocm() &&
            gdn::ScalarPreparedQKLayout::supportsNativeGeometry(
                config_.gdn.state_size, config_.gdn.conv_kernel_size))
        {
            const int query_heads = config_.qkv_column_parallel &&
                !config_.dense_tp_decode_replicated && resolver_local_n_heads > 0
                    ? resolver_local_n_heads : config_.n_heads;
            config.custom_formulas["gdn_prepared_qk_columns"] =
                gdn::ScalarPreparedQKLayout::fromHeadPartition(n_k_heads_full,
                    n_v_heads_full, d_k, query_heads, config_.n_heads).elements;
        }
        config.custom_formulas["gdn_time_step_rank"] =
            static_cast<size_t>(n_v_heads_local);

        // FA-specific: Q projection outputs query + sigmoid gate (2× normal Q dim)
        // Use local head count for TP
        const int local_n_heads_fa = (config_.qkv_column_parallel && resolver_local_n_heads > 0)
                                         ? resolver_local_n_heads
                                         : config_.n_heads;
        config.custom_formulas["fa_q_full_dim"] =
            static_cast<size_t>(local_n_heads_fa * config_.head_dim * 2);

        /*
         * MTP can retain a complete participant-local predictor while the main
         * forward graph stays tensor parallel. QwenGraphBase publishes that
         * typed sidecar width independently of local_qkv_dim; derive the two
         * Qwen3.5-only FA capacities from the same authority.
         */
        const size_t mtp_q_dim = config.custom_formulas.at("mtp_q_dim");
        config.custom_formulas["mtp_fa_q_full_dim"] = 2 * mtp_q_dim;

        // attn_output must be wide enough for BOTH FA (local_qkv_dim) and GDN (gdn_inner_size).
        // GDN layers write n_v_heads * d_v elements per row; FA layers write local_n_heads * head_dim.
        // GatedRMSNorm and GEMV stride are derived from this buffer's column count,
        // so it MUST match the actual data width written by each layer type.
        const size_t local_qkv_dim = static_cast<size_t>(config.local_n_heads * config.head_dim);
        config.custom_formulas["attn_output_dim"] =
            std::max(local_qkv_dim, static_cast<size_t>(gdn_inner));
        config.custom_formulas["mtp_attn_output_dim"] =
            std::max(
                mtp_q_dim,
                config.custom_formulas["attn_output_dim"]);

        // Add GDN buffer name → BufferId mappings
        config.buffer_name_to_id["gdn_qkv"] = BufferId::GDN_QKV;
        config.buffer_name_to_id["gdn_prepared_qk"] = BufferId::GDN_PREPARED_QK;
        config.buffer_name_to_id["gdn_recurrence_in"] = BufferId::GDN_RECURRENCE_IN;
        config.buffer_name_to_id["gdn_z"] = BufferId::GDN_Z;
        config.buffer_name_to_id["gdn_alpha"] = BufferId::GDN_ALPHA;
        config.buffer_name_to_id["gdn_beta"] = BufferId::GDN_BETA;
        config.buffer_name_to_id["fa_gate"] = BufferId::FA_GATE;
        config.buffer_name_to_id["fa_q_raw"] = BufferId::FA_Q_RAW;

        LOG_DEBUG("[Qwen35Graph::getResolverConfig] GDN formulas (TP-local): "
                  << "gdn_inner_size=" << gdn_inner
                  << ", gdn_qkv_dim=" << (2 * key_dim + gdn_inner)
                  << ", n_k_heads=" << n_k_heads_local << "/" << n_k_heads_full
                  << ", n_v_heads=" << n_v_heads_local << "/" << n_v_heads_full);

        return config;
    }

    // =========================================================================
    // Full Forward Graph — inherited from QwenGraphBase.
    // QwenGraphBase::buildFullForwardGraph() calls buildAttentionGraph()
    // virtually, which dispatches to GDN or FA via Qwen35Graph override.
    // No need to override here.
    // =========================================================================

    // buildLayerGraph() — inherited from QwenGraphBase.
    // The base implementation calls buildAttentionGraph() (virtual dispatch)
    // and buildFFNGraph(), so GDN dispatch is automatic.

    ComputeGraph Qwen35Graph::buildMTPGraph(
        int depth_idx,
        const MTPDepthWeightBindings &bindings,
        const MTPForwardInput &input,
        MTPForwardOutput &output)
    {
        return buildMTPGraph(depth_idx, toLegacyMTPDepthWeights(mtpBindingsForPolicy(depth_idx, bindings)), input, output);
    }

    const MTPDepthWeightBindings &Qwen35Graph::mtpBindingsForPolicy(
        int depth_idx, const MTPDepthWeightBindings &bindings) const
    {
        const MTPDepthWeightBindings *effective_bindings = &bindings;
        if (config_.mtpUsesReplicatedDenseSidecarBinding())
        {
            /*
             * Both retained live sidecars and the graph-integrated shifted
             * prefill transaction enter through this typed overload.  Their
             * caller may be building the primary TP graph and therefore pass
             * that graph's compact MTP binding.  A replicated predictor must
             * never reinterpret that shard as a full K/V or dense matrix: it
             * selects the auxiliary full binding here, before any legacy
             * tensor view or prepared-reference lookup is formed.
             *
             * Selecting by declared depth rather than vector position keeps
             * dynamic-depth reuse explicit and rejects an incomplete frozen
             * auxiliary weight set at graph construction.
             */
            const auto &replicated_depths =
                decode_replicated_dense_weight_bindings_.mtp.depths;
            const auto match = std::find_if(
                replicated_depths.begin(),
                replicated_depths.end(),
                [depth_idx](const MTPDepthWeightBindings &candidate)
                {
                    return candidate.depth_index == depth_idx;
                });
            if (match == replicated_depths.end())
            {
                throw std::runtime_error(
                    "[Qwen35Graph] Replicated MTP sidecar depth " +
                    std::to_string(depth_idx) +
                    " has no auxiliary full-width weight binding");
            }
            if (std::find_if(
                    std::next(match),
                    replicated_depths.end(),
                    [depth_idx](const MTPDepthWeightBindings &candidate)
                    {
                        return candidate.depth_index == depth_idx;
                    }) != replicated_depths.end())
            {
                throw std::runtime_error(
                    "[Qwen35Graph] Replicated MTP sidecar depth " +
                    std::to_string(depth_idx) +
                    " has duplicate auxiliary weight bindings");
            }
            effective_bindings = &*match;
        }

        return *effective_bindings;
    }

    ComputeGraph Qwen35Graph::buildMTPGraph(
        int depth_idx,
        const MTPDepthWeights &weights,
        const MTPForwardInput &input,
        MTPForwardOutput &output)
    {
        const DeviceId device = input.device.is_valid() ? input.device : config_.default_device;
        auto construction_input = mtpForwardConstructionInput(input);
        // Preserve this builder's original declared-device resolution in the
        // borrowed scope; no consumer may see an invalid device after selection.
        construction_input.device = device;
        ForwardInputConstructionScope construction_scope(*this, construction_input);
        ScopedMTPGraphContext mtp_graph_context(*this, depth_idx);
        ComputeGraph graph;
        applyForwardGraphConstructionIntent(graph, construction_input);
        const std::string prefix = "mtp" + std::to_string(depth_idx) + "_";

        auto missing = [&](const char *name, const void *ptr)
        {
            if (ptr)
                return false;
            LOG_ERROR("[Qwen35Graph::buildMTPGraph] Missing " << name);
            return true;
        };

        if (input.batch_size <= 0 ||
            input.seq_len <= 0 ||
            input.batch_size > std::numeric_limits<int>::max() / input.seq_len ||
            (!input.kv_cache_only && input.seq_len != 1))
        {
            LOG_ERROR("[Qwen35Graph::buildMTPGraph] MTP sidecar graphs require a positive, representable shape, "
                      "and normal execution with seq_len=1; KV-only prefill accepts request-batched padded geometry");
            return graph;
        }
        const int total_tokens = input.batch_size * input.seq_len;

        /*
         * MTP sidecars verify decode rows. When LocalTP uses either replicated
         * decode weights or the narrower replicated-predictor policy, every
         * reused attention/FFN sub-builder must resolve prepared refs from that
         * same view; otherwise a stage can pair a replicated tensor pointer
         * with a TP-local prepared GEMM engine. The selected MTPDepthWeights
         * already come from selectMTPDecodeWeightSet(); this scope keeps the
         * binding/ref lookups and collective topology aligned with those tensors.
         */
        DecodeReplicatedDenseScope decode_dense_scope(
            *this,
            total_tokens,
            config_.mtpUsesReplicatedDenseSidecarBinding());

        const bool kv_cache_only = input.kv_cache_only;
        MTPKVCacheOnlyScope kv_cache_only_scope(*this, kv_cache_only);
        const bool phase_split_mtp_kv_handoff =
            kv_cache_only && needsPhaseSplitPrefillKVCacheHandoff(total_tokens, input.kv_cache, device);
        const bool mtp_moe =
            weights.fa_block.moe_gate ||
            weights.fa_block.moe_gate_exps ||
            weights.fa_block.moe_up_exps ||
            weights.fa_block.moe_down_exps;
        /*
         * Routed MTP experts are registry-owned either through ExpertOverlay
         * or, on a CPU endpoint, because CPU model population commits every
         * routed expert (including the nextn predictor layer) as exact
         * per-expert prepared projections and binds no 3-D parent. The CPU
         * local-expert stage then authenticates that registry bank and fails
         * hard on any missing projection. A partial raw parent set is never
         * registry ownership and is rejected below.
         */
        const bool cpu_registry_owned_mtp_experts =
            device.is_cpu() && prepared_weight_store_ &&
            !weights.fa_block.moe_gate_exps && !weights.fa_block.moe_up_exps &&
            !weights.fa_block.moe_down_exps;
        const bool registry_owned_mtp_experts =
            cpu_registry_owned_mtp_experts ||
            (config_.moe.routed_expert_plan &&
             config_.moe.routed_expert_plan->usesExpertOverlayAuthority());
        const bool mirror_mtp_lm_head =
            !kv_cache_only &&
            mirroredMTPHeadConfigured();
        MirroredMTPHeadScope mirrored_head_scope(*this, mirror_mtp_lm_head);
        const FinalProjectionPolicy mtp_final_projection =
            kv_cache_only
                ? FinalProjectionPolicy{}
                : resolveFinalProjectionPolicy({
                      .norm_source = FinalNormSource::MTPSidecarNorm,
                      .mtp_norm = weights.final_norm,
                      .full_vocab_output = output.logits,
                      .column_parallel_output = output.logits,
                      .total_tokens = total_tokens,
                      .force_full_vocabulary_head = mirror_mtp_lm_head,
                      .compute_all_positions = true,
                  });
        const bool spans_multiple_global_ranks =
            (config_.tp_ctx != nullptr &&
             !config_.tp_ctx->isLocal() &&
             config_.tp_ctx->degree() > 1) ||
            (config_.tp_ctx == nullptr &&
             mpi_ctx_ != nullptr &&
             mpi_ctx_->world_size() > 1);
        const auto mtp_logits_collective =
            resolveMTPTerminalLogitsCollective({
                .layout = config_.mtpTerminalLogitsLayout(),
                .sidecar_produces_logits = !kv_cache_only,
                .spans_multiple_global_ranks = spans_multiple_global_ranks,
                .native_local_gpu_tp = config_.hasNativeLocalVocabularyGather(),
            });
        const bool gather_mtp_logits = mtp_logits_collective != MTPTerminalLogitsCollective::None;

        if (missing("embedding table", modelEmbeddingTable()) ||
            (!kv_cache_only &&
             missing("lm head", mtp_final_projection.lm_head_weight)) ||
            (!input.draft_token_ids && !input.draft_token_ids_device &&
             missing("draft_token_ids", input.draft_token_ids)) ||
            missing("terminal_hidden", input.terminal_hidden) ||
            // A pooled serving seat is the shifted history's owner instead of a
            // ring cache; the packed route declares its workspaces before any
            // seat exists, with no cache owner.
            (kv_cache_only && !input.pooled_kv && !input.paged_body &&
             input.graph_submission_intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration &&
             missing("kv_cache", input.kv_cache)) ||
            missing("mtp.fc", weights.fc) ||
            missing("mtp.pre_fc_norm_hidden", weights.pre_fc_norm_hidden) ||
            missing("mtp.pre_fc_norm_embedding", weights.pre_fc_norm_embedding) ||
            (!kv_cache_only && missing("mtp.final_norm", mtp_final_projection.norm_gamma)) ||
            missing("output.embedding", output.embedding) ||
            missing("output.norm_hidden", output.norm_hidden) ||
            missing("output.norm_embedding", output.norm_embedding) ||
            missing("output.concat", output.concat) ||
            missing("output.projected", output.projected) ||
            (!kv_cache_only && missing("output.hidden", output.hidden)) ||
            (!kv_cache_only && missing("output.logits", output.logits)) ||
            (gather_mtp_logits &&
             missing("output.gathered_logits", output.gathered_logits)) ||
            (!kv_cache_only && missing("output.q", output.q)) ||
            missing("output.k", output.k) ||
            missing("output.v", output.v) ||
            (phase_split_mtp_kv_handoff && missing("output.k_full_prefill", output.k_full_prefill)) ||
            (phase_split_mtp_kv_handoff && missing("output.v_full_prefill", output.v_full_prefill)) ||
            (!kv_cache_only && missing("output.q_raw", output.q_raw)) ||
            (!kv_cache_only && missing("output.q_gate", output.q_gate)) ||
            (!kv_cache_only && missing("output.attn_output", output.attn_output)) ||
            (!kv_cache_only && missing("output.attn_proj", output.attn_proj)) ||
            (!kv_cache_only && missing("output.gate", output.gate)) ||
            (!kv_cache_only && missing("output.up", output.up)))
        {
            return graph;
        }

        if (mtp_moe && !kv_cache_only)
        {
            if (missing("mtp.moe_gate", weights.fa_block.moe_gate) ||
                (!registry_owned_mtp_experts &&
                 missing("mtp.moe_gate_exps", weights.fa_block.moe_gate_exps)) ||
                (!registry_owned_mtp_experts &&
                 missing("mtp.moe_up_exps", weights.fa_block.moe_up_exps)) ||
                (!registry_owned_mtp_experts &&
                 missing("mtp.moe_down_exps", weights.fa_block.moe_down_exps)))
            {
                return graph;
            }

            if (!output.moe)
                throw std::invalid_argument("MoE MTP graph requires its policy-selected activation binding");
            output.moe->require(config_.moe.routed_compute_policy, total_tokens);

            /*
             * ExpertOverlay deliberately removes raw 3-D routed parents from
             * a reusable graph binding. The model-owned ExpertGemmRegistry is
             * the sole prepared-weight authority after terminal sealing, and
             * Qwen35MoEGraph validates the exact layer placement while lowering
             * its registry-only local-expert stages. Requiring source pointers
             * here would force a second GGUF materialization merely to provide
             * non-owning graph markers, defeating both lifecycle ownership and
             * process-campaign reuse. The router and shared-expert tensors stay
             * ordinary immutable graph bindings and remain mandatory above.
             */
        }

        graph.addNode(prefix + "embedding",
                      ComputeStageFactory::createEmbedding({
                          .device_id = device,
                          .mpi_ctx = mpi_ctx_.get(),
                          .embed_table = modelEmbeddingTable(),
                          .token_ids = input.draft_token_ids,
                          .token_ids_device = input.draft_token_ids_device,
                          .output = output.embedding,
                          .num_tokens = total_tokens,
                          .d_model = config_.d_model,
                          .vocab_size = config_.vocab_size,
                          .vocab_offset = embeddingVocabOffsetForCurrentGraph(device),
                          .local_vocab_size = modelEmbeddingTable() ? static_cast<int>(modelEmbeddingTable()->rows()) : 0,
                          .output_buffer_id = BufferId::MTP_EMBEDDING,
                          .prepared_ref = preparedRefForGraphWeight(modelEmbeddingBinding(), device),
                          .prepared_store = prepared_weight_store_,
                      }),
                      device);
        const bool embedding_is_sharded = usesVocabParallelEmbeddingForCurrentGraph();
        std::string embedding_terminal = prefix + "embedding";
        if (embedding_is_sharded && needsTPAllreduce())
        {
            auto allreduce_stage = createTPAllreduceStage(
                output.embedding,
                static_cast<size_t>(total_tokens) * static_cast<size_t>(config_.d_model),
                device,
                -1,
                /*is_attention=*/false,
                prefix + "embedding_allreduce",
                BufferId::MTP_EMBEDDING,
                {},
                std::nullopt,
                input.kv_cache_only && input.sequence_lengths_device && device.is_gpu()
                    ? std::make_optional<NativeAllreduceRequestRows>(input.batch_size,
                        input.seq_len, static_cast<size_t>(config_.d_model), input.sequence_lengths_device)
                    : std::nullopt);
            if (allreduce_stage)
            {
                graph.addNode(prefix + "embedding_allreduce", std::move(allreduce_stage), device);
                graph.addDependency(prefix + "embedding_allreduce", prefix + "embedding");
                embedding_terminal = prefix + "embedding_allreduce";
            }
        }

        graph.addNode(prefix + "norm_hidden",
                      ComputeStageFactory::createRMSNorm({
                          .device_id = device,
                          .input = input.terminal_hidden,
                          .output = output.norm_hidden,
                          .gamma = weights.pre_fc_norm_hidden,
                          .eps = config_.rms_norm_eps,
                          .subtract_one = config_.rms_norm_subtract_one,
                          .seq_len = total_tokens,
                          .input_buffer_id = input.terminal_hidden_buffer_id,
                          .output_buffer_id = BufferId::MTP_NORM_HIDDEN,
                          .diagnostic_input_publication =
                              RMSNormStage::DiagnosticInputPublication::
                                  MTPTerminalHidden,
                      }),
                      device);

        graph.addNode(prefix + "norm_embedding",
                      ComputeStageFactory::createRMSNorm({
                          .device_id = device,
                          .input = output.embedding,
                          .output = output.norm_embedding,
                          .gamma = weights.pre_fc_norm_embedding,
                          .eps = config_.rms_norm_eps,
                          .subtract_one = config_.rms_norm_subtract_one,
                          .seq_len = total_tokens,
                          .input_buffer_id = BufferId::MTP_EMBEDDING,
                          .output_buffer_id = BufferId::MTP_NORM_EMBEDDING,
                      }),
                      device);
        graph.addDependency(prefix + "norm_embedding", embedding_terminal);

        graph.addNode(prefix + "concat",
                      ComputeStageFactory::createMTPConcat({
                          .device_id = device,
                          .hidden = output.norm_hidden,
                          .embedding = output.norm_embedding,
                          .output = output.concat,
                          .num_tokens = total_tokens,
                          .hidden_dim = config_.d_model,
                          .hidden_buffer_id = BufferId::MTP_NORM_HIDDEN,
                          .embedding_buffer_id = BufferId::MTP_NORM_EMBEDDING,
                          .output_buffer_id = BufferId::MTP_CONCAT,
                      }),
                      device);
        graph.addDependency(prefix + "concat", prefix + "norm_hidden");
        graph.addDependency(prefix + "concat", prefix + "norm_embedding");

        graph.addNode(prefix + "fc",
                      ComputeStageFactory::createGEMM({
                          .device_id = device,
                          .A = output.concat,
                          .B = weights.fc,
                          .C = output.projected,
                          .m = total_tokens,
                          .n = static_cast<int>(weights.fc->shape()[0]),
                          .k = static_cast<int>(weights.fc->shape()[1]),
                          .alpha = 1.0f,
                          .beta = 0.0f,
                          .transpose_B = false,
                          .gemm_context = GemmContext::NONE,
                          .a_buffer_id = BufferId::MTP_CONCAT,
                          .c_buffer_id = BufferId::MTP_PROJECTED,
                          .force_decode_equivalent_verifier_prefill =
                              total_tokens > 1 &&
                              config_.usesMTPGroupedDecodeEquivalentRows(),
                          .prepared_ref = preparedRefForGraphWeight(weights.fc_binding, device),
                          .prepared_store = prepared_weight_store_,
                      }),
                      device);
        graph.addDependency(prefix + "fc", prefix + "concat");

        ActivationBuffers mtp_buffers;
        mtp_buffers.current_hidden = output.projected;
        mtp_buffers.normalized = output.norm_hidden;
        mtp_buffers.K = output.k;
        mtp_buffers.V = output.v;
        mtp_buffers.K_full_prefill = output.k_full_prefill;
        mtp_buffers.V_full_prefill = output.v_full_prefill;
        mtp_buffers.attn_output = output.attn_output;
        mtp_buffers.attn_proj = output.attn_proj;
        mtp_buffers.gate = output.gate;
        mtp_buffers.up = output.up;
        mtp_buffers.ffn_output = output.ffn_output;
        mtp_buffers.binding_ids = {
            {BufferId::HIDDEN_STATE, BufferId::MTP_PROJECTED},
            {BufferId::NORMALIZED, BufferId::MTP_NORM_HIDDEN},
            {BufferId::K_PROJ, BufferId::MTP_K_PROJ},
            {BufferId::V_PROJ, BufferId::MTP_V_PROJ},
            {BufferId::K_FULL_PREFILL, BufferId::MTP_K_FULL_PREFILL},
            {BufferId::V_FULL_PREFILL, BufferId::MTP_V_FULL_PREFILL},
            {BufferId::ATTN_OUTPUT, BufferId::MTP_ATTN_OUTPUT},
            {BufferId::ATTN_PROJ, BufferId::MTP_ATTN_PROJ},
            {BufferId::GATE_PROJ, BufferId::MTP_GATE_PROJ},
            {BufferId::UP_PROJ, BufferId::MTP_UP_PROJ},
            {BufferId::FFN_OUTPUT, BufferId::MTP_FFN_OUTPUT},
        };
        if (!kv_cache_only)
        {
            mtp_buffers.Q = output.q;
            mtp_buffers.extensions[BufferId::MTP_FA_Q_RAW] = output.q_raw;
            mtp_buffers.extensions[BufferId::MTP_FA_GATE] = output.q_gate;
            mtp_buffers.binding_ids.emplace(BufferId::Q_PROJ, BufferId::MTP_Q_PROJ);
            mtp_buffers.binding_ids.emplace(BufferId::FA_Q_RAW, BufferId::MTP_FA_Q_RAW);
            mtp_buffers.binding_ids.emplace(BufferId::FA_GATE, BufferId::MTP_FA_GATE);
        }
        if (mtp_moe && !kv_cache_only)
        {
            // Main and sidecar work are ordered users of the same admitted
            // routed arena. Preserve its selected layout, not a second list
            // of whole-expert-specific MTP fields.
            for (const auto &[id, tensor] : output.moe->entries())
                mtp_buffers.extensions.emplace(id, tensor);
        }

        if (kv_cache_only)
        {
            const std::string sidecar_stage_prefix =
                "MTP" + std::to_string(depth_idx) + "_";
            const int inline_source=weights.source_layer_index>=0
                ? weights.source_layer_index : std::max(0,config_.n_layers-1);
            const auto inline_identity=FullAttentionLayerIdentity::inlinePredictor(
                LayerGraphSourceIdentity::inlinePredictor(inline_source,depth_idx));
            ComputeGraph kv_append=buildMTPFAKVCacheAppendGraphForLayer(
                weights.fa_block,mtp_buffers,inline_identity,input.seq_len,input.batch_size,
                input.kv_cache,input.position_ids,input.position_ids_device,input.sequence_lengths_device,
                device,sidecar_stage_prefix,input.first_sequence_index,nullptr);
            if (kv_append.size() == 0)
                return ComputeGraph{};

            const std::string kv_terminal = kv_append.terminalNode();
            graph.merge(std::move(kv_append), prefix + "fc");
            sealInferenceTransactionGraph(graph, kv_terminal);
            return graph;
        }

        const std::string sidecar_stage_prefix =
            "MTP" + std::to_string(depth_idx) + "_";
        const int inline_source = weights.source_layer_index >= 0
            ? weights.source_layer_index : std::max(0, config_.n_layers - 1);
        const auto inline_attention = FullAttentionLayerIdentity::inlinePredictor(
            LayerGraphSourceIdentity::inlinePredictor(inline_source, depth_idx));
        ComputeGraph attention = buildFAAttentionGraphForLayer(
            weights.fa_block, mtp_buffers, inline_attention, input.seq_len, input.batch_size,
            input.kv_cache, input.position_ids, input.position_ids_device, device,
            input.sequence_lengths, /*sequence_lengths_device=*/nullptr,
            sidecar_stage_prefix, /*predictor=*/nullptr);
        if (attention.size() == 0)
            return ComputeGraph{};

        const std::string attention_terminal = attention.terminalNode();
        graph.merge(std::move(attention), prefix + "fc");

        // NextN/MTP sidecars are represented as graph fragments, but their
        // FFN/MoE stages still need the source layer identity for prepared
        // shared-expert refs, expert registries, runtime-table routing, and
        // snapshot naming. Attention keeps its MTP-local KV layer above.
        const int ffn_layer_idx = weights.source_layer_index >= 0
                                      ? weights.source_layer_index
                                      : std::max(0, config_.n_layers - 1);
        ComputeGraph ffn = buildFFNGraph(
            weights.fa_block,
            mtp_buffers,
            ffn_layer_idx,
            input.seq_len,
            input.batch_size,
            device,
            input.device_state_publication_stream,
            /*sequence_lengths_device=*/nullptr,
            static_cast<const int32_t *>(
                input.position_ids_device));
        if (ffn.size() == 0)
            return ComputeGraph{};

        const std::string ffn_terminal = ffn.terminalNode();
        graph.merge(std::move(ffn), attention_terminal);

        graph.addNode(prefix + "final_norm",
                      ComputeStageFactory::createRMSNorm({
                          .device_id = device,
                          .input = output.projected,
                          .output = output.hidden,
                          .gamma = mtp_final_projection.norm_gamma,
                          .eps = config_.rms_norm_eps,
                          .subtract_one = config_.rms_norm_subtract_one,
                          .seq_len = total_tokens,
                          .input_buffer_id = BufferId::MTP_PROJECTED,
                          .output_buffer_id = BufferId::MTP_HIDDEN,
                      }),
                      device);
        graph.addDependency(prefix + "final_norm", ffn_terminal);

        const bool force_decode_equivalent_lm_head_verifier_prefill =
            (device.is_cpu() || device.is_cuda() || device.is_rocm()) &&
            total_tokens > 1 &&
            config_.usesMTPGroupedDecodeEquivalentRows();

        graph.addNode(prefix + "lm_head",
                      ComputeStageFactory::createLMHead({
                          .device_id = device,
                          .hidden_states = output.hidden,
                          .lm_head_weight = mtp_final_projection.lm_head_weight,
                          .logits = output.logits,
                          .seq_len = total_tokens,
                          .d_model = config_.d_model,
                          .vocab_size = mtp_final_projection.lm_head_vocab_size,
                          .serial_equivalent_partition_width =
                              mtp_final_projection.serial_equivalent_partition_width,
                          .use_prefill_replay_row_offset = false,
                          .compute_all_positions = true,
                          /*
                           * MTP verifier logits are compared row-by-row against
                           * ordinary serial decode.  The generic all-position
                           * GEMM path is allowed to choose a reduction order
                           * that is mathematically close but not identical to
                           * the rowwise decode GEMV path, which is exactly the
                           * kind of drift ROCm LocalTP surfaced at the LM head.
                           * Keep the graph on the economical grouped small-M
                           * verifier implementation that the backend kernel
                           * suites prove serial-row-equivalent.
                           */
                          .force_decode_equivalent_verifier_prefill =
                              force_decode_equivalent_lm_head_verifier_prefill,
                          .input_buffer_id = BufferId::MTP_HIDDEN,
                          .output_buffer_id = BufferId::MTP_LOGITS,
                          .prepared_ref = preparedRefForGraphWeight(
                              mtp_final_projection.lm_head_binding,
                              device),
                          .prepared_store = prepared_weight_store_,
                      }),
                      device);
        graph.addDependency(prefix + "lm_head", prefix + "final_norm");

        const std::string terminal_node = addTerminalLogitsCollectiveToGraph(graph, prefix + "lm_head", {
            .collective = mtp_logits_collective,
            .local_logits = output.logits,
            .full_logits = output.gathered_logits,
            .rows = DeviceRowRange::fullyActive(total_tokens),
            .input_id = BufferId::MTP_LOGITS,
            .output_id = BufferId::MTP_LOGITS_GATHERED,
            .device = device,
            .stage_name = prefix + "lm_head_allgather",
        });
        sealInferenceTransactionGraph(graph, terminal_node);

        return graph;
    }

    // =========================================================================
    // Attention Graph Dispatch
    // =========================================================================

    ComputeGraph Qwen35Graph::buildAttentionGraph(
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
        const int32_t *sequence_lengths_device)
    {
        DecodeReplicatedDenseScope decode_dense_scope(*this, seq_len * batch_size);
        if (isGDNLayer(layer_idx))
        {
            (void)position_ids_device;
            return buildGDNAttentionGraph(layer, buffers, layer_idx,
                                          seq_len, batch_size, kv_cache, device,
                                          sequence_lengths,
                                          sequence_lengths_device);
        }
        else
        {
            // Full attention layers — custom Qwen3.5 FA path with Q gate split
            return buildFAAttentionGraph(
                layer, buffers, layer_idx, seq_len, batch_size,
                kv_cache, position_ids, position_ids_device, device,
                sequence_lengths, sequence_lengths_device);
        }
    }

    // =========================================================================
    // GDN Attention Sub-Graph
    // =========================================================================

    std::string Qwen35Graph::maybeAddGDNDiagnosticCheckpoint(
        ComputeGraph &graph,
        const std::string &boundary,
        const ITensor *source,
        BufferId source_buffer_id,
        const std::string &dependency,
        int layer_idx,
        int total_tokens,
        int feature_dim,
        DeviceId device,
        const int32_t *sequence_lengths_device)
    {
        (void)graph;
        (void)boundary;
        (void)source;
        (void)source_buffer_id;
        (void)layer_idx;
        (void)total_tokens;
        (void)feature_dim;
        (void)device;
        (void)sequence_lengths_device;
        return dependency;
    }

    std::string Qwen35Graph::gdnWorkspaceRoleNamespace() const
    {
        /*
         * `compute_all_position_logits` is deliberately absent: it is an output
         * policy shared by ordinary MTP prompt prefill and grouped verification,
         * not an execution owner. DeviceGraphOrchestrator scopes the two typed
         * role flags below around exactly one graph build, so mutable workspace
         * identity follows semantic ownership rather than tensor shape or
         * requested outputs.
         */
        if (config_.grouped_mtp_verifier)
            return "grouped_mtp_verifier";
        if (config_.live_mtp_request_batch_condition)
            return "live_mtp_request_batch";
        return {};
    }

    std::optional<DeviceRowRange> Qwen35Graph::gdnQKVProjectionRows(
        TensorBase *weight, const WeightBinding *binding, int source_layer, int seq_len,
        int batch_size, DeviceId device, const int32_t *lengths) const
    {
        const auto &qfn_ext = qwen4exp::graphExtensionOrDefault(config_);
        if (!qfn_ext.config || qfn_ext.gdn_qkv_activation == QuantizedActivationOperandPrecision::SingleQ8)
            return std::nullopt;
        const auto precision = Qwen4ExpProjectionWorkspace::gdnQKVPrecision(
            qfn_ext.gdn_qkv_activation, true, binding ? binding->identity.role : WeightRole::Other,
            binding ? binding->identity.canonical_name : std::string_view{}, qfn_ext.config.get());
        if (precision != QuantizedActivationOperandPrecision::TwoTermQ8 || !binding || !binding->immutable ||
            !weight || binding->tensor != weight ||
            binding->identity.layer != source_layer ||
            binding->identity.canonical_name != "blk." + std::to_string(source_layer) + ".attn_qkv.weight" ||
            binding->floating_operand_precision != FloatingActivationOperandPrecision::Native)
            throw std::invalid_argument("QFN GDN-QKV TwoTermQ8 requires its immutable original main GDN native quantized binding");
        (void)requireQ8ResidualSourceFormat(tensorTypeName(weight->native_type()),seq_len,
            static_cast<int>(weight->rows()),static_cast<int>(weight->cols()));
        Qwen4ExpProjectionWorkspace::validateGDNQKVInvocation(precision, true, binding->identity.role,
            binding->identity.canonical_name, qfn_ext.config.get(), batch_size, binding->slice);
        if (weight->shape().size() != 2 || weight->shape()[0] != binding->slice.source_rows ||
            weight->shape()[1] != binding->slice.source_cols)
            throw std::invalid_argument("QFN GDN-QKV TwoTermQ8 must retain the whole original mixed-QKV matrix");
        const auto prepared = preparedRefForGraphWeight(binding, device);
        const auto stored = prepared_weight_store_ && prepared
            ? prepared_weight_store_->binding(*prepared) : std::nullopt;
        if (!stored || !stored->immutable || stored->tensor != weight || stored->binding_id != binding->binding_id ||
            !(stored->identity == binding->identity) || stored->identity.canonical_name != binding->identity.canonical_name ||
            stored->identity.role != WeightRole::FusedQKV || stored->identity.layer != source_layer ||
            stored->floating_operand_precision != FloatingActivationOperandPrecision::Native)
            throw std::invalid_argument("QFN GDN-QKV TwoTermQ8 requires its exact prepared source/store/device binding");
        const auto &saved = stored->slice;
        const bool whole_record = !saved.source_rows && !saved.source_cols && !saved.row_start && !saved.row_count &&
            !saved.col_start && !saved.col_count && !saved.expert_start && !saved.expert_count &&
            saved.expert_ids.empty() && !saved.inner_is_presliced;
        if (!whole_record)
            Qwen4ExpProjectionWorkspace::validateGDNQKVInvocation(precision, true, stored->identity.role,
                stored->identity.canonical_name, qfn_ext.config.get(), batch_size, saved);
        if (device.is_gpu() && modelForwardInput().sequence_lengths_device != lengths)
            throw std::invalid_argument("QFN GDN-QKV formal count differs from the original forward query owner");
        const auto rows = singleRequestProjectionQueryRows(seq_len, device);
        const auto common = projectionVerifierRows(device, seq_len, batch_size, lengths);
        if (common && common->captureIdentity() != rows.captureIdentity())
            throw std::invalid_argument("QFN GDN-QKV query rows disagree with the common original verifier authority");
        return rows;
    }

    std::optional<DeviceRowRange> Qwen35Graph::gdnOutputProjectionRows(
        TensorBase *weight, const WeightBinding *binding, int seq_len, int batch_size,
        DeviceId device, const int32_t *lengths) const
    {
        const auto baseline = projectionVerifierRows(device, seq_len, batch_size, lengths);
        const auto &qfn_ext = qwen4exp::graphExtensionOrDefault(config_);
        if (!qfn_ext.config ||
            qfn_ext.gdn_output_activation == QuantizedActivationOperandPrecision::SingleQ8)
            return baseline;
        const auto precision = Qwen4ExpProjectionWorkspace::gdnOutputPrecision(
            qfn_ext.gdn_output_activation, true,
            binding ? binding->identity.role : WeightRole::Other,
            binding ? binding->identity.canonical_name : std::string_view{});
        if (precision != QuantizedActivationOperandPrecision::TwoTermQ8 || !binding ||
            !binding->immutable || binding->tensor != weight || !weight)
            throw std::invalid_argument("QFN GDN-output TwoTermQ8 requires its immutable original native quantized source binding");
        (void)requireQ8ResidualSourceFormat(tensorTypeName(weight->native_type()),seq_len,
            static_cast<int>(weight->rows()),static_cast<int>(weight->cols()));
        Qwen4ExpProjectionWorkspace::validateGDNOutputInvocation(precision, true,
            binding->identity.role, binding->identity.canonical_name, batch_size, binding->slice);
        if (weight->shape().size() != 2 || weight->shape()[0] != binding->slice.source_rows ||
            weight->shape()[1] != binding->slice.source_cols ||
            weight->shape()[0] != static_cast<std::size_t>(config_.d_model) ||
            weight->shape()[1] != static_cast<std::size_t>(config_.gdn.inner_size))
            throw std::invalid_argument("QFN GDN-output TwoTermQ8 binding does not retain its complete original matrix shape");
        if (!prepared_weight_store_ || !preparedRefForGraphWeight(binding, device))
            throw std::invalid_argument("QFN GDN-output TwoTermQ8 requires its exact existing prepared-store source on the projection device");
        // Source/prepared validation above remains specific to this operation.
        // Query ownership is shared with HC so ordinary/grouped/scalar and CPU
        // contracts cannot drift into two independent row-resolution policies.
        if (device.is_gpu() && modelForwardInput().sequence_lengths_device != lengths)
            throw std::invalid_argument("QFN GDN-output TwoTermQ8 formal count differs from its original forward input");
        return singleRequestProjectionQueryRows(seq_len, device);
    }

    std::string Qwen35Graph::addGDNOutputProjection(ComputeGraph &graph,
        const std::string &prefix, ActivationBuffers &buffers, TensorBase *weight,
        const WeightBinding *binding, int seq_len, int batch_size, DeviceId device,
        const int32_t *lengths, const std::string &dependency,
        std::optional<GEMMStage::GatedNormPublication> gated_norm)
    {
        if(forward_input_construction_)applyForwardGraphConstructionIntent(graph,*forward_input_construction_);
        const auto &qfn_ext = qwen4exp::graphExtensionOrDefault(config_);
        const auto rows = gdnOutputProjectionRows(weight, binding, seq_len, batch_size, device, lengths);
        const auto precision = Qwen4ExpProjectionWorkspace::gdnOutputPrecision(
            qfn_ext.gdn_output_activation, qfn_ext.config != nullptr,
            binding ? binding->identity.role : WeightRole::Other,
            binding ? binding->identity.canonical_name : std::string_view{});
        if(gated_norm) {
            if(rows||precision!=QuantizedActivationOperandPrecision::SingleQ8||!weight)
                throw std::invalid_argument("Gated-norm composite requires its explicit ordinary SingleQ8 projection");
            const int total_m = seq_len * batch_size;
            std::optional<DeviceRowRange> prefill_rows;
            if (device.is_gpu() && total_m > 1 && batch_size == 1)
                prefill_rows = prefillCollectiveRows(device, total_m);
            const std::string node=prefix+"gdn_out_proj";
            graph.addNode(node,ComputeStageFactory::createGEMM({
                .device_id=device,.A=buffers.attn_output,.B=weight,.C=buffers.attn_proj,
                .gated_norm=std::move(gated_norm),.m=total_m,
                .n=static_cast<int>(weight->shape()[0]),.k=static_cast<int>(weight->shape()[1]),
                .alpha=1.f,.beta=0.f,.transpose_B=false,.gemm_context=GemmContext::ATTN,
                .a_buffer_id=buffers.idFor(BufferId::ATTN_OUTPUT),
                .c_buffer_id=buffers.idFor(BufferId::ATTN_PROJ),
                .prefill_live_rows=prefill_rows,
                .prepared_ref=preparedRefForGraphWeight(binding,device),.prepared_store=prepared_weight_store_,
                .quantized_operand_precision=precision}),device);
            graph.addDependency(node,dependency);return node;
        }
        return addWoProjection(graph, prefix, buffers, weight, binding,
            seq_len * batch_size, device, dependency, "gdn_out_proj", rows,
            Qwen4ExpProjectionArithmetic::Ordinary, precision);
    }

    std::optional<DeviceRowRange> Qwen35Graph::faOutputProjectionRows(
        TensorBase *weight, const WeightBinding *binding, int source_layer, int seq_len,
        int batch_size, DeviceId device, const int32_t *lengths) const
    {
        const auto baseline = projectionVerifierRows(device, seq_len, batch_size, lengths);
        const auto &qfn_ext = qwen4exp::graphExtensionOrDefault(config_);
        if (!qfn_ext.config ||
            qfn_ext.fa_output_activation == QuantizedActivationOperandPrecision::SingleQ8)
            return baseline;
        const int main_layers = static_cast<int>(qfn_ext.config->mainLayers());
        const auto precision = Qwen4ExpProjectionWorkspace::faOutputPrecision(
            qfn_ext.fa_output_activation, true,
            binding ? binding->identity.role : WeightRole::Other,
            binding ? binding->identity.canonical_name : std::string_view{}, main_layers);
        if (precision != QuantizedActivationOperandPrecision::TwoTermQ8 || !binding ||
            !binding->immutable || binding->tensor != weight || !weight ||
            source_layer < 0 || source_layer >= main_layers ||
            binding->identity.layer != source_layer ||
            binding->identity.canonical_name != "blk." + std::to_string(source_layer) + ".attn_output.weight")
            throw std::invalid_argument("QFN FA-output TwoTermQ8 requires its immutable original main native quantized source binding");
        (void)requireQ8ResidualSourceFormat(tensorTypeName(weight->native_type()),seq_len,
            static_cast<int>(weight->rows()),static_cast<int>(weight->cols()));
        Qwen4ExpProjectionWorkspace::validateFAOutputInvocation(precision, true,
            binding->identity.role, binding->identity.canonical_name, main_layers, batch_size, binding->slice);
        const auto original_k = static_cast<std::size_t>(config_.n_heads) * static_cast<std::size_t>(config_.head_dim);
        if (weight->shape().size() != 2 || weight->shape()[0] != binding->slice.source_rows ||
            weight->shape()[1] != binding->slice.source_cols ||
            weight->shape()[0] != static_cast<std::size_t>(config_.d_model) || weight->shape()[1] != original_k)
            throw std::invalid_argument("QFN FA-output TwoTermQ8 requires the complete original global-query output matrix");
        const auto prepared = preparedRefForGraphWeight(binding, device);
        const auto stored = prepared_weight_store_ && prepared
            ? prepared_weight_store_->binding(*prepared) : std::nullopt;
        if (!stored || !stored->immutable || stored->tensor != weight ||
            stored->identity.model_id != binding->identity.model_id ||
            stored->identity.canonical_name != binding->identity.canonical_name ||
            stored->identity.role != binding->identity.role || stored->identity.layer != source_layer)
            throw std::invalid_argument("QFN FA-output TwoTermQ8 requires its exact existing prepared source on the projection device");
        // An all-zero store slice is the existing canonical whole-source record.
        // Other stored intervals must independently authenticate complete source ownership.
        const auto &saved = stored->slice;
        const bool whole_record = !saved.source_rows && !saved.source_cols && !saved.row_start &&
            !saved.row_count && !saved.col_start && !saved.col_count && !saved.expert_start &&
            !saved.expert_count && saved.expert_ids.empty() && !saved.inner_is_presliced;
        if (!whole_record)
            Qwen4ExpProjectionWorkspace::validateFAOutputInvocation(precision, true,
                stored->identity.role, stored->identity.canonical_name, main_layers, batch_size, saved);
        if (device.is_gpu() && modelForwardInput().sequence_lengths_device != lengths)
            throw std::invalid_argument("QFN FA-output TwoTermQ8 formal count differs from its original forward input");
        return singleRequestProjectionQueryRows(seq_len, device);
    }

    std::string Qwen35Graph::addFAOutputProjection(ComputeGraph &graph,
        const std::string &prefix, ActivationBuffers &buffers, TensorBase *weight,
        const WeightBinding *binding, int source_layer, int seq_len, int batch_size,
        DeviceId device, const int32_t *lengths, const std::string &dependency)
    {
        if (forward_input_construction_)
            applyForwardGraphConstructionIntent(graph, *forward_input_construction_);
        const auto &qfn_ext = qwen4exp::graphExtensionOrDefault(config_);
        const auto rows = faOutputProjectionRows(weight, binding, source_layer, seq_len,
            batch_size, device, lengths);
        const auto precision = Qwen4ExpProjectionWorkspace::faOutputPrecision(
            qfn_ext.fa_output_activation, qfn_ext.config != nullptr,
            binding ? binding->identity.role : WeightRole::Other,
            binding ? binding->identity.canonical_name : std::string_view{},
            qfn_ext.config ? static_cast<int>(qfn_ext.config->mainLayers()) : 0);
        return addWoProjection(graph, prefix, buffers, weight, binding,
            seq_len * batch_size, device, dependency, "wo_proj", rows,
            Qwen4ExpProjectionArithmetic::Ordinary, precision);
    }

    ComputeGraph Qwen35Graph::buildGDNAttentionGraph(
        const LayerWeights &layer,
        ActivationBuffers &buffers,
        int layer_idx,
        int seq_len,
        int batch_size,
        IKVCache *kv_cache,
        DeviceId device,
        const std::vector<int> *sequence_lengths,
        const int32_t *sequence_lengths_device)
    {
        ComputeGraph graph;
        std::string prefix = "layer" + std::to_string(layer_idx) + "_";
        const std::string workspace_namespace = gdnWorkspaceRoleNamespace();
        int total_tokens = batch_size * seq_len;
        // The seats of a verifier, whose rows follow each other in one row of the batch.
        const auto *row_counts = forward_input_construction_ ? forward_input_construction_->serving_row_counts : nullptr;
        const int requests = row_counts ? static_cast<int>(row_counts->size()) : batch_size;
        const bool live_state_allgather_available =
            gdnLiveStateAllGatherAvailable(total_tokens, device);
        /*
         * All-position logits are also used by compact request-batch prefill.
         * Rollback slots belong only to a true grouped verifier transaction;
         * allocating them for main prefill both misstates ownership and retains
         * one large append-only bank per GDN layer in captured GPU workspaces.
         */
        const bool verifier_state_capture_supported =
            config_.grouped_mtp_verifier &&
            retainsMTPGraphCapacity(config_.mtp) &&
            (device.is_cpu() || device.is_cuda() || device.is_rocm());
        /*
         * LocalTP dense decode normally runs from replicated GDN weights and a
         * full mirrored GDN live-state bank after the prefill handoff.  The MTP
         * all-position verifier has the same numerical contract as ordinary
         * serial decode: every verifier row must see the same GDN math, the same
         * output-projection reduction order, and the same post-row state shape.
         *
         * Earlier builds forced verifier rows back through the TP-local GDN path
         * so an explicit local-to-full handoff stage could publish accepted
         * state.  That made publication possible, but it also made the verifier
         * compare a row-parallel `ssm_out` partial-sum/allreduce against serial
         * decode's replicated full projection.  Those two paths are not
         * bitwise-equivalent because they reduce the dot product in different
         * FP32 orders.  Once the mirrored live-state handoff is available, keep
         * verifier rows on the mirrored dense GDN path instead: the short-conv
         * and recurrence stages capture full post-row state directly, so
         * accepted-state publication can restore the same full bank that serial
         * decode would have produced without a tiny verifier allreduce.
         */
        const bool keep_gdn_state_tp_local =
            useDecodeReplicatedDenseWeights() &&
            config_.dense_tp_decode_replicated &&
            config_.qkv_column_parallel &&
            weight_bindings_.get_layer_weights != nullptr &&
            !live_state_allgather_available;

        LayerWeightBindings layer_bindings = keep_gdn_state_tp_local
                                                 ? weight_bindings_.get_layer_weights(layer_idx)
                                                 : layerWeightBindingsForGraph(layer_idx);
        LayerWeights tp_local_layer;
        const LayerWeights *gdn_layer = &layer;
        const bool saved_replicated_attention_state_graph_active =
            replicated_attention_state_graph_active_;
        if (keep_gdn_state_tp_local)
        {
            tp_local_layer = toLegacyLayerWeights(layer_bindings);
            gdn_layer = &tp_local_layer;
            replicated_attention_state_graph_active_ = false;
            LOG_DEBUG("[Qwen35Graph] Keeping GDN layer " << layer_idx
                                                        << " TP-local during replicated dense decode "
                                                           "until GDN live-state allgather is available");
        }

        // Resolve the complete selected source/query contract before constructing
        // any GDN nodes. Stage6 repeats this metadata-only check at its own
        // composition boundary; neither pass dereferences a native live count.
        (void)gdnOutputProjectionRows(gdn_layer->ssm_out, layer_bindings.ssm_out,
            seq_len, batch_size, device, sequence_lengths_device);
        const auto qkv_projection_rows = gdnQKVProjectionRows(gdn_layer->attn_qkv, layer_bindings.attn_qkv,
            layer_idx, seq_len, batch_size, device, sequence_lengths_device);

        // Live recurrent state has one owner per forward: the serving
        // recurrent bank beside the paged KV pool, or the hybrid ring cache.
        // Both lend it through IGDNLiveStateSource, so the stages below are
        // identical for either owner.
        IGDNLiveStateSource *const bank =
            forward_input_construction_ ? forward_input_construction_->gdn_live_state : nullptr;
        if (bank && kv_cache)
            throw std::invalid_argument("GDN recurrent state has two owners: a serving bank and a KV cache");
        IGDNLiveStateSource *hybrid_cache = bank ? bank : dynamic_cast<IHybridKVCache *>(kv_cache);
        LLAMINAR_ASSERT(hybrid_cache != nullptr,
                        "GDN layers require recurrent state from a hybrid KV cache or a serving bank");
        auto *gdn_state = hybrid_cache->getGDNState(layer_idx);
        LLAMINAR_ASSERTF(gdn_state != nullptr,
                         "No GDN state found for layer " << layer_idx);
        // CPU continuous-batching rows: each row advances its own seat's
        // persistent recurrent/conv state. One row binds that seat's state
        // directly; several rows bind per-row seat tables for the batched call.
        HybridGDNLayerState *live_state = gdn_state;
        const std::vector<float *> *serving_row_recurrence = nullptr;
        const std::vector<float *> *serving_row_conv = nullptr;
        // A workspace declaration describes the graph before any seat exists.
        const std::uint32_t *body_seats = nullptr;
        bool body_drafts = false; // It is open which rows count.
        if (bank && device.is_gpu())
        {
            // A captured body finds the seats of its rows on the device.
            const auto *body = forward_input_construction_->paged_body;
            const bool counted_piece = body && !body->binding().decode && body->binding().piece != nullptr &&
                batch_size == 1 && sequence_lengths_device == reinterpret_cast<const int32_t *>(&body->binding().piece->rows);
            if (!body || (sequence_lengths_device && !counted_piece) || body->binding().rows != total_tokens)
                throw std::invalid_argument("A recurrent bank on a GPU serves exact rows of a serving body");
            body_seats = body->binding().seats;
            body_drafts = body->binding().decode && body->binding().width > 1;
        }
        else if (bank && forward_input_construction_->graph_submission_intent !=
                ForwardGraphSubmissionIntent::WorkspaceDeclaration)
        {
            const auto *seats = forward_input_construction_->gdn_live_seats;
            if (!seats || seats->size() != static_cast<std::size_t>(requests))
                throw std::invalid_argument("A serving recurrent bank needs one seat per request");
            if (requests == 1)
            {
                live_state = bank->getGDNSequenceState(layer_idx, seats->front());
                LLAMINAR_ASSERTF(live_state != nullptr, "No GDN state for serving seat " << seats->front());
            }
            else
            {
                auto &recurrence = serving_row_recurrence_states_[layer_idx];
                auto &conv = serving_row_conv_states_[layer_idx];
                recurrence.clear();
                conv.clear();
                for (const int seat : *seats)
                {
                    auto *seat_state = bank->getGDNSequenceState(layer_idx, seat);
                    LLAMINAR_ASSERTF(seat_state != nullptr, "No GDN state for serving seat " << seat);
                    recurrence.push_back(seat_state->recurrence_state.data());
                    conv.push_back(seat_state->conv_state.data());
                }
                serving_row_recurrence = &recurrence;
                serving_row_conv = &conv;
            }
        }

        const bool scalar_rocm_qk_pair=device.is_rocm() && batch_size==1 && seq_len==1 &&
            !config_.grouped_mtp_verifier &&
            gdn::ScalarPreparedQKLayout::supportsNativeGeometry(
                config_.gdn.state_size, config_.gdn.conv_kernel_size);
        if(scalar_rocm_qk_pair&&!gdn_state->rec_kernel)
            throw std::invalid_argument("Scalar GDN Q/K binding requires its retained recurrence owner");

        // Full (global) head counts from model config
        const int n_k_heads_full = config_.gdn.group_count > 0
                                       ? config_.gdn.group_count
                                       : config_.n_heads;
        const int n_v_heads_full = config_.gdn.time_step_rank > 0
                                       ? config_.gdn.time_step_rank
                                       : n_k_heads_full;
        const int d_model = config_.d_model;
        const int d_v = config_.gdn.state_size;
        const int d_k = d_v; // Qwen3.5 GDN: d_k == d_v == state_size

        // TP-aware local dimensions: derive from actual (possibly sharded) weight shapes.
        // When column-parallel TP is active, weights are already sharded by WeightManager
        // so shape[0] reflects the local output dimension for this rank.
        int qkv_dim, value_dim, n_k_heads, n_v_heads;
        if (gdn_layer->attn_qkv)
        {
            // Derive from actual weight shape (works for both sharded and full)
            qkv_dim = static_cast<int>(gdn_layer->attn_qkv->shape()[0]);
            value_dim = gdn_layer->attn_gate
                            ? static_cast<int>(gdn_layer->attn_gate->shape()[0])
                            : (config_.gdn.inner_size > 0
                                   ? config_.gdn.inner_size
                                   : n_v_heads_full * d_v);
            // Compute local head counts from local dimensions
            // qkv_dim = 2 * n_k_heads * d_k + value_dim, so:
            n_k_heads = (qkv_dim - value_dim) / (2 * d_k);
            n_v_heads = value_dim / d_v;
        }
        else
        {
            // Fallback to config (no weight tensor available yet)
            n_k_heads = n_k_heads_full;
            n_v_heads = n_v_heads_full;
            const int key_dim = n_k_heads * d_k;
            value_dim = config_.gdn.inner_size > 0
                            ? config_.gdn.inner_size
                            : n_v_heads * d_v;
            qkv_dim = 2 * key_dim + value_dim;
        }

        LOG_TRACE("[Qwen35Graph] Building GDN attention for layer " << layer_idx
                                                                    << ": total_tokens=" << total_tokens
                                                                    << " n_k_heads=" << n_k_heads << " (full=" << n_k_heads_full << ")"
                                                                    << " n_v_heads=" << n_v_heads << " (full=" << n_v_heads_full << ")"
                                                                    << " d_k=" << d_k << " d_v=" << d_v
                                                                    << " qkv_dim=" << qkv_dim << " value_dim=" << value_dim);
        /*
         * resolveMTPMaxTargetQueryRows() already returns the flattened capacity
         * across `max_request_batch`. Multiplying by this graph's live batch size
         * again makes request-batched captures reserve batch^2 rollback rows.
         * Besides wasting VRAM, an earlier scalar graph leaves the smaller
         * capture-address bank alive, so append-only workspace growth retains
         * both allocations and can exhaust an otherwise healthy GPU.
         */
        // A serving verifier on CPU keeps the states after every row of its requests.
        const int verifier_state_capture_rows =
            !verifier_state_capture_supported ? 0
            : device.is_cpu() ? requests * (resolveMTPMaximumDraftDepth(config_.mtp) + 1)
                              : resolveMTPMaxTargetQueryRows(config_.mtp);
        const bool force_decode_equivalent_gdn_verifier_prefill =
            config_.usesMTPGroupedDecodeEquivalentRows() &&
            (device.is_cpu() || device.is_cuda() || device.is_rocm()) &&
            total_tokens > 1;
        const int full_key_dim = n_k_heads_full * d_k;
        const int full_value_dim = config_.gdn.inner_size > 0
                                       ? config_.gdn.inner_size
                                       : n_v_heads_full * d_v;
        const int full_qkv_dim = 2 * full_key_dim + full_value_dim;
        const int conv_history_len = std::max(0, config_.gdn.conv_kernel_size - 1);
        const int local_conv_state_floats = qkv_dim * conv_history_len;
        const int full_conv_state_floats = full_qkv_dim * conv_history_len;
        const int local_recurrence_state_floats = n_v_heads * d_k * d_v;
        const int full_recurrence_state_floats = n_v_heads_full * d_k * d_v;
        const GDNLinkedLiveStateGeometry linked_state_geometry{
            .global_key_heads = n_k_heads_full,
            .global_value_heads = n_v_heads_full,
            .key_width = d_k,
            .value_width = d_v,
            .conv_history_length = conv_history_len,
            .recurrence_layout = gdn_state->recurrence_layout,
        };
        const int live_state_degree =
            config_.tp_ctx && config_.tp_ctx->isLocal()
                ? static_cast<ILocalTPContext *>(config_.tp_ctx)->degree()
                : 0;
        const auto linked_conv_shape = linked_state_geometry.resolve(
            GDNLinkedLiveStateKind::ConvHistory,
            live_state_degree);
        const auto linked_recurrence_shape = linked_state_geometry.resolve(
            GDNLinkedLiveStateKind::Recurrence,
            live_state_degree);
        const bool gdn_state_is_linked_local =
            linked_conv_shape && linked_recurrence_shape &&
            local_conv_state_floats == linked_conv_shape->local_state_floats &&
            local_recurrence_state_floats ==
                linked_recurrence_shape->local_state_floats;
        const bool gdn_state_already_full =
            local_conv_state_floats == full_conv_state_floats &&
            local_recurrence_state_floats == full_recurrence_state_floats;
        // The enclosing canonical phase scope selects local prefill versus
        // replicated decode weights before these state dimensions are resolved.
        // A terminal Prefill M=1 still writes local state and owes publication;
        // its complete bank must be current before decode or prefix export.
        const auto producer_layout = gdn_state_is_linked_local
            ? gdn_live_state_workspace::ProducerLayout::LinkedParticipant
            : gdn_state_already_full
                ? gdn_live_state_workspace::ProducerLayout::FullReplica
                : gdn_live_state_workspace::ProducerLayout::Unavailable;
        const bool gdn_live_state_handoff_candidate = live_state_allgather_available &&
            total_tokens > 0 && gdn_live_state_workspace::requiresPublication(
                static_cast<std::size_t>(total_tokens), producer_layout);

        // =====================================================================
        // Stage 1: Pre-attention RMSNorm
        // =====================================================================
        // GDN layers don't check HybridQ16 (always use fused when not first layer)
        auto residual_read = addPreAttentionNorm(graph, prefix, buffers, gdn_layer->attn_norm,
                            total_tokens, layer_idx, device, /*check_hybrid_q16=*/false, GraphLayerWorkload::MainDecoder,
                            prefillPublishesQ8(device, total_tokens, batch_size, config_.d_model, buffers.normalized,
                                gdn_layer->attn_qkv) ? gdn_layer->attn_qkv : nullptr);
        const std::string gdn_attention_norm_ready =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "gdn_attention_norm",
                buffers.normalized,
                BufferId::NORMALIZED,
                prefix + "attn_norm",
                layer_idx,
                total_tokens,
                d_model,
                device,
                sequence_lengths_device);

        // =====================================================================
        // Stage 2: GDN 4-way Projection
        // =====================================================================
        GDNProjectionStage::Params proj_params;
        proj_params.device_id = device;
        proj_params.prepared_store = prepared_weight_store_;
        proj_params.input = buffers.normalized;
        proj_params.m = total_tokens;
        proj_params.k = d_model;

        proj_params.w_qkv = gdn_layer->attn_qkv;
        proj_params.prepared_ref_qkv = preparedRefForGraphWeight(layer_bindings.attn_qkv, device);
        proj_params.output_qkv = buffers.get(BufferId::GDN_QKV);
        proj_params.n_qkv = qkv_dim;

        proj_params.w_z = gdn_layer->attn_gate; // Z projection = attn_gate.weight (in_proj_z in HF)
        proj_params.prepared_ref_z = preparedRefForGraphWeight(layer_bindings.attn_gate, device);
        proj_params.output_z = buffers.get(BufferId::GDN_Z);
        proj_params.n_z = value_dim; // Z gate operates on value_dim (n_v_heads * d_v)

        proj_params.w_a = gdn_layer->ssm_alpha;
        proj_params.prepared_ref_a = preparedRefForGraphWeight(layer_bindings.ssm_alpha, device);
        proj_params.output_a = buffers.get(BufferId::GDN_ALPHA);
        proj_params.n_a = n_v_heads; // Alpha is per-value-head

        proj_params.w_b = gdn_layer->ssm_beta;
        proj_params.prepared_ref_b = preparedRefForGraphWeight(layer_bindings.ssm_beta, device);
        proj_params.output_b = buffers.get(BufferId::GDN_BETA);
        proj_params.n_b = n_v_heads; // Beta is per-value-head
        proj_params.force_decode_equivalent_verifier_prefill =
            force_decode_equivalent_gdn_verifier_prefill;
        proj_params.verifier_row_range = projectionVerifierRows(
            device, seq_len, batch_size, sequence_lengths_device);
        if (!force_decode_equivalent_gdn_verifier_prefill && total_tokens > 1)
            proj_params.prefill_live_rows = prefillCollectiveRows(device, total_tokens);

        const auto &qfn_ext = qwen4exp::graphExtensionOrDefault(config_);
        proj_params.qkv_operand_precision = Qwen4ExpProjectionWorkspace::gdnQKVPrecision(
            qfn_ext.gdn_qkv_activation, qfn_ext.config != nullptr,
            layer_bindings.attn_qkv ? layer_bindings.attn_qkv->identity.role : WeightRole::Other,
            layer_bindings.attn_qkv ? layer_bindings.attn_qkv->identity.canonical_name : std::string_view{},
            qfn_ext.config.get());
        proj_params.qkv_row_range = qkv_projection_rows;

        proj_params.input_buffer_id = BufferId::NORMALIZED;
        proj_params.output_qkv_buffer_id = BufferId::GDN_QKV;
        proj_params.output_z_buffer_id = BufferId::GDN_Z;
        proj_params.output_a_buffer_id = BufferId::GDN_ALPHA;
        proj_params.output_b_buffer_id = BufferId::GDN_BETA;

        graph.addNode(prefix + "gdn_proj",
                      ComputeStageFactory::createGDNProjection(proj_params),
                      device);
        graph.addDependency(prefix + "gdn_proj", gdn_attention_norm_ready);
        std::string gdn_projection_ready =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "gdn_projection",
                buffers.get(BufferId::GDN_QKV),
                BufferId::GDN_QKV,
                prefix + "gdn_proj",
                layer_idx,
                total_tokens,
                qkv_dim,
                device,
                sequence_lengths_device);
        /*
         * The recurrence consumes alpha and beta in addition to the merged QKV
         * projection, while gated normalization consumes Z later in the same
         * subgraph. Retain all four projection products when diagnostics are
         * enabled so a recurrence mismatch cannot be misattributed to its
         * kernel merely because the QKV branch happened to remain identical.
         *
         * Each checkpoint is chained through `gdn_projection_ready`. Besides
         * making the diagnostic order obvious, this prevents a later layer from
         * reusing these arena buffers before every terminal row has been copied
         * into its graph-owned device checkpoint.
         */
        gdn_projection_ready =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "gdn_z",
                buffers.get(BufferId::GDN_Z),
                BufferId::GDN_Z,
                gdn_projection_ready,
                layer_idx,
                total_tokens,
                value_dim,
                device,
                sequence_lengths_device);
        gdn_projection_ready =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "gdn_alpha",
                buffers.get(BufferId::GDN_ALPHA),
                BufferId::GDN_ALPHA,
                gdn_projection_ready,
                layer_idx,
                total_tokens,
                n_v_heads,
                device,
                sequence_lengths_device);
        gdn_projection_ready =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "gdn_beta",
                buffers.get(BufferId::GDN_BETA),
                BufferId::GDN_BETA,
                gdn_projection_ready,
                layer_idx,
                total_tokens,
                n_v_heads,
                device,
                sequence_lengths_device);

        // =====================================================================
        // Stage 3: Short Conv1d + SiLU on QKV
        // =====================================================================
        // Scalar ValueMajor ROCm is one explicit native program. Grouped,
        // multi-row prefill, CPU/CUDA and KeyMajor retain their raw contracts;
        // a failed prepared producer/consumer never retries another program.
        GDNQKInputContract qk_contract=GDNRawQKInput{};
        if(scalar_rocm_qk_pair&&
            gdn_state->rec_kernel->recurrenceStateLayout()==GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
        {
            auto *bank=buffers.get(BufferId::GDN_PREPARED_QK);
            if(!bank)throw std::invalid_argument("Prepared scalar GDN graph lacks its admitted arena activation");
            qk_contract=GDNPreparedQKBinding{bank,
                n_k_heads,n_v_heads,d_k,d_v,true};
        }
        // Resident MTP condition passes the absolute target-cache length in
        // `sequence_lengths_device` for attention and pipeline handoff; a
        // scalar M=1 condition step always owns exactly one GDN row.
        const int32_t *const gdn_live_lengths_device =
            (config_.live_mtp_request_batch_condition && total_tokens == 1)
                ? nullptr
                : sequence_lengths_device;
        ShortConv1dStage::Params conv_params;
        conv_params.device_id = device;
        conv_params.input = buffers.get(BufferId::GDN_QKV);
        conv_params.output = buffers.get(BufferId::GDN_RECURRENCE_IN);
        conv_params.weight = gdn_layer->ssm_conv1d;
        conv_params.bias = nullptr; // Conv bias from ssm_dt.bias if available
        // CPU kernels own live state in the cache vector. GPU kernels own stable
        // device banks and must never adopt a host pointer as live state.
        conv_params.conv_state = device.is_cpu()
                                     ? live_state->conv_state.data()
                                     : nullptr;
        conv_params.seq_len = total_tokens;
        conv_params.request_count = requests;
        conv_params.request_seq_len = seq_len;
        conv_params.request_seq_lens_host = row_counts ? row_counts : sequence_lengths;
        conv_params.requests_without_stride = row_counts != nullptr;
        conv_params.request_seq_lens_device = gdn_live_lengths_device;
        conv_params.channels = qkv_dim;
        conv_params.kernel_size = config_.gdn.conv_kernel_size;
        conv_params.layer_idx = layer_idx;
        conv_params.workspace_namespace = workspace_namespace;
        conv_params.verifier_state_capture_rows = verifier_state_capture_rows;
        if(force_decode_equivalent_gdn_verifier_prefill && batch_size==1 && config_.moe.routed_expert_plan)
            conv_params.verifier_kernel_policy=config_.moe.routed_expert_plan->local_gpu_expert_kernel_policy;
        conv_params.speculative_state_slot_rows = verifier_state_capture_rows;

        // Use kernel instance from hybrid cache (lifetime tied to cache)
        conv_params.kernel = gdn_state->conv_kernel.get();
        conv_params.serving_row_states = serving_row_conv;
        conv_params.serving_seats = body_seats;
        conv_params.serving_drafts = body_drafts;

        conv_params.qk_contract=qk_contract;
        conv_params.input_buffer_id = BufferId::GDN_QKV;
        conv_params.output_buffer_id = BufferId::GDN_RECURRENCE_IN;

        graph.addNode(prefix + "short_conv",
                      ComputeStageFactory::createShortConv1d(conv_params),
                      device);
        graph.addDependency(prefix + "short_conv", gdn_projection_ready);
        const std::string short_conv_ready =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "short_conv",
                buffers.get(BufferId::GDN_RECURRENCE_IN),
                BufferId::GDN_RECURRENCE_IN,
                prefix + "short_conv",
                layer_idx,
                total_tokens,
                qkv_dim,
                device,
                sequence_lengths_device);

        // =====================================================================
        // Stage 4: GDN Recurrence (delta rule linear attention)
        // =====================================================================
        // Q, K, V are interleaved in gdn_recurrence_in after conv:
        // [seq_len, 2*n_k_heads*d_k + n_v_heads*d_v]
        // The recurrence stage splits Q, K, V internally and repeat_interleaves
        // Q/K from n_k_heads to n_v_heads when they differ.
        GDNRecurrenceStage::Params rec_params;
        rec_params.device_id = device;
        rec_params.layer_idx = layer_idx;
        rec_params.workspace_namespace = workspace_namespace;
        rec_params.Q = buffers.get(BufferId::GDN_RECURRENCE_IN); // Split by kernel.
        rec_params.K = buffers.get(BufferId::GDN_RECURRENCE_IN); // Same tensor, kernel offset.
        rec_params.V = buffers.get(BufferId::GDN_RECURRENCE_IN); // Same tensor, kernel offset.
        rec_params.alpha = buffers.get(BufferId::GDN_ALPHA);
        rec_params.beta = buffers.get(BufferId::GDN_BETA);
        rec_params.A_log = gdn_layer->ssm_a; // Learnable log-space gate
        rec_params.dt_bias = gdn_layer->ssm_dt_bias;
        rec_params.output = buffers.attn_output;
        rec_params.recurrence_state = device.is_cpu()
                                          ? live_state->recurrence_state.data()
                                          : nullptr;
        rec_params.seq_len = total_tokens;
        rec_params.request_count = requests;
        rec_params.request_seq_len = seq_len;
        rec_params.request_seq_lens_host = row_counts ? row_counts : sequence_lengths;
        rec_params.requests_without_stride = row_counts != nullptr;
        rec_params.request_seq_lens_device = gdn_live_lengths_device;
        rec_params.n_heads = n_v_heads;   // Recurrence runs with value head count
        rec_params.n_k_heads = n_k_heads; // Key head count for QKV split
        rec_params.d_k = d_k;
        rec_params.d_v = d_v;
        rec_params.chunk_size = 64;
        rec_params.use_qk_l2norm = true;
        rec_params.verifier_state_capture_rows = verifier_state_capture_rows;
        rec_params.verifier_kernel_policy=conv_params.verifier_kernel_policy;
        rec_params.speculative_state_slot_rows = verifier_state_capture_rows;
        if (verifier_state_capture_supported && device.is_gpu())
        {
            rec_params.gpu_retained_workspace = gdn_workspace::selectGPUVerifierWorkspace(
                total_tokens, batch_size, n_v_heads, d_k, d_v);
        }


        /* Every backend packs V repeats beside the local Q/K interval in
         * dependency-closed order. The recurrence's local modular relation is
         * therefore exact with offset zero; a global offset would select a
         * different local key and corrupt every non-zero participant. */
        rec_params.global_v_head_offset = 0;

        rec_params.output_buffer_id = BufferId::ATTN_OUTPUT;
        rec_params.qk_contract=qk_contract;
        rec_params.qkv_buffer_id = BufferId::GDN_RECURRENCE_IN;
        rec_params.alpha_buffer_id = BufferId::GDN_ALPHA;
        rec_params.beta_buffer_id = BufferId::GDN_BETA;

        // Use kernel instance from hybrid cache (lifetime tied to cache)
        rec_params.kernel = gdn_state->rec_kernel.get();
        rec_params.serving_row_states = serving_row_recurrence;
        rec_params.serving_seats = body_seats;
        rec_params.serving_drafts = body_drafts;
        rec_params.sequence_state_cache = kv_cache;

        graph.addNode(prefix + "gdn_recurrence",
                      ComputeStageFactory::createGDNRecurrence(rec_params),
                      device);
        graph.addDependency(prefix + "gdn_recurrence", short_conv_ready);

        std::string gdn_state_ready_node = prefix + "gdn_recurrence";
        // For Qwen4Exp (`qwen4exp::config(config_) != nullptr`), place `gdn_live_state_allgather`
        // immediately after `local_projection_ready` (before `gdn_wo_allreduce`) so the
        // participant-local `gdn_proj -> short_conv -> gdn_recurrence -> [gated_norm] -> gdn_out_proj`
        // chain stays closed for persistent prefill GDN megakernel lowering on both ROCm and CUDA.
        const bool defer_gdn_live_state_allgather =
            gdn_live_state_handoff_candidate && (qfn_ext.config != nullptr);
        if (gdn_live_state_handoff_candidate && !defer_gdn_live_state_allgather)
        {
            GDNLiveStateAllGatherStage::Params state_gather_params;
            state_gather_params.device_id = device;
            state_gather_params.tp_ctx = static_cast<ILocalTPContext *>(config_.tp_ctx);
            state_gather_params.conv_kernel = gdn_state->conv_kernel.get();
            state_gather_params.recurrence_kernel = gdn_state->rec_kernel.get();
            state_gather_params.layer_idx = layer_idx;
            state_gather_params.tp_device_idx = config_.tp_device_idx;
            state_gather_params.geometry = linked_state_geometry;
            state_gather_params.stage_name = prefix + "gdn_live_state_allgather";

            graph.addNode(prefix + "gdn_live_state_allgather",
                          ComputeStageFactory::createGDNLiveStateAllGather(state_gather_params),
                          device);
            graph.addDependency(prefix + "gdn_live_state_allgather", prefix + "gdn_recurrence");
            gdn_state_ready_node = prefix + "gdn_live_state_allgather";
        }

        /*
         * GPU prefill recurrence preprocesses Q/K and alpha/beta in place.
         * Capturing only their raw projection values before recurrence cannot
         * distinguish an upstream input mismatch from repeated or stale
         * preprocessing during graph capture.  Diagnostic graphs therefore
         * retain the terminal row of the exact transformed inputs after the
         * recurrence has consumed them.  Chaining through the live-state
         * handoff also prevents arena reuse before these tiny device copies.
         */
        gdn_state_ready_node =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "gdn_preprocessed_qkv",
                buffers.get(BufferId::GDN_RECURRENCE_IN),
                BufferId::GDN_RECURRENCE_IN,
                gdn_state_ready_node,
                layer_idx,
                total_tokens,
                qkv_dim,
                device,
                sequence_lengths_device);
        gdn_state_ready_node =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "gdn_preprocessed_alpha",
                buffers.get(BufferId::GDN_ALPHA),
                BufferId::GDN_ALPHA,
                gdn_state_ready_node,
                layer_idx,
                total_tokens,
                n_v_heads,
                device,
                sequence_lengths_device);
        gdn_state_ready_node =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "gdn_preprocessed_beta",
                buffers.get(BufferId::GDN_BETA),
                BufferId::GDN_BETA,
                gdn_state_ready_node,
                layer_idx,
                total_tokens,
                n_v_heads,
                device,
                sequence_lengths_device);

        gdn_state_ready_node =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "gdn_recurrence",
                buffers.attn_output,
                BufferId::ATTN_OUTPUT,
                gdn_state_ready_node,
                layer_idx,
                total_tokens,
                value_dim,
                device,
                sequence_lengths_device);

        // =====================================================================
        // Stage 5: Model-declared gated RMSNorm and prepared output projection
        // =====================================================================
        GatedRMSNormStage::Params gnorm_params;
        gnorm_params.device_id = device;
        gnorm_params.input = buffers.attn_output;
        gnorm_params.gate = buffers.get(BufferId::GDN_Z);
        gnorm_params.output = buffers.attn_output; // In-place
        gnorm_params.gamma = gdn_layer->ssm_norm;
        gnorm_params.eps = config_.rms_norm_eps;
        gnorm_params.subtract_one = config_.rms_norm_subtract_one;
        gnorm_params.seq_len = total_tokens;
        gnorm_params.feature_dim = value_dim;
        gnorm_params.norm_dim = d_v;   // Per-head normalization over d_v (128)
                                       // PyTorch reshapes to [B*T, n_heads, d_v] before norm
        gnorm_params.gate_activation = qfn_ext.config
            ? GatedNormActivation::Sigmoid : GatedNormActivation::SiLU;
        gnorm_params.input_buffer_id = BufferId::ATTN_OUTPUT;
        gnorm_params.gate_buffer_id = BufferId::GDN_Z;
        gnorm_params.output_buffer_id = BufferId::ATTN_OUTPUT;
        gnorm_params.publish_q8 = d_v % 32 == 0 &&
            prefillPublishesQ8(device, total_tokens, batch_size, value_dim, buffers.attn_output, gdn_layer->ssm_out);

        // Select one complete program from immutable geometry/operand policy.
        // Grouped/count-owned/floating/other backends retain their original
        // separate producer and consumer; a selected composite never retries.
        if(!gdn_layer->ssm_norm)throw std::invalid_argument("GDN normalization requires its original gain owner");
        const GatedRMSNormProjectionParameters normalization{d_v,
            static_cast<int>(std::min<size_t>(gdn_layer->ssm_norm->numel(),d_v)),
            gnorm_params.eps,gnorm_params.subtract_one,gnorm_params.gate_activation};
        const auto projection_rows=gdnOutputProjectionRows(gdn_layer->ssm_out,layer_bindings.ssm_out,
            seq_len,batch_size,device,sequence_lengths_device);
        const auto precision=Qwen4ExpProjectionWorkspace::gdnOutputPrecision(
            qfn_ext.gdn_output_activation,qfn_ext.config!=nullptr,
            layer_bindings.ssm_out?layer_bindings.ssm_out->identity.role:WeightRole::Other,
            layer_bindings.ssm_out?layer_bindings.ssm_out->identity.canonical_name:std::string_view{});
        const bool fused_normalization=device.is_rocm()&&!projection_rows&&batch_size==1&&
            !buffers.attn_output->isMapped()&&!buffers.attn_proj->isMapped()&&
            gatedNormSingleQ8BatchedGeometry(total_tokens,value_dim,normalization)&&
            precision==QuantizedActivationOperandPrecision::SingleQ8&&gdn_layer->ssm_out&&
            gdn_layer->ssm_out->shape().size()==2&&gdn_layer->ssm_out->shape()[1]==static_cast<size_t>(value_dim)&&
            native_quantised_formats::forQuantType(tensorTypeName(gdn_layer->ssm_out->native_type()));
        std::optional<GEMMStage::GatedNormPublication> norm_publication;
        std::string gated_norm_ready=gdn_state_ready_node;
        if(fused_normalization)
            norm_publication=GEMMStage::GatedNormPublication{gnorm_params.gate,gnorm_params.gamma,
                buffers.idFor(BufferId::GDN_Z),normalization};
        else {
            graph.addNode(prefix+"gated_norm",ComputeStageFactory::createGatedRMSNorm(gnorm_params),device);
            graph.addDependency(prefix+"gated_norm",gdn_state_ready_node);
            gated_norm_ready=maybeAddGDNDiagnosticCheckpoint(graph,"gdn_gated_norm",buffers.attn_output,
                BufferId::ATTN_OUTPUT,prefix+"gated_norm",layer_idx,total_tokens,value_dim,device,sequence_lengths_device);
        }
        const std::string local_projection_node=addGDNOutputProjection(graph,prefix,buffers,
            gdn_layer->ssm_out,layer_bindings.ssm_out,seq_len,batch_size,device,sequence_lengths_device,
            gated_norm_ready,std::move(norm_publication));
        // Projection reads the retained normalized FP32 tensor without writing
        // it. Observe the same norm bytes after the composite, before reuse;
        // no internal pre-projection intervention or extra copy is introduced.
        const std::string local_projection_observed=fused_normalization
            ?maybeAddGDNDiagnosticCheckpoint(graph,"gdn_gated_norm",buffers.attn_output,BufferId::ATTN_OUTPUT,
                local_projection_node,layer_idx,total_tokens,value_dim,device,sequence_lengths_device)
            :local_projection_node;
        const std::string local_projection_ready =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "gdn_local_output_projection",
                buffers.attn_proj,
                BufferId::ATTN_PROJ,
                local_projection_observed,
                layer_idx,
                total_tokens,
                config_.d_model,
                device,
                sequence_lengths_device);
        std::string pre_allreduce_ready = local_projection_ready;
        if (defer_gdn_live_state_allgather)
        {
            GDNLiveStateAllGatherStage::Params state_gather_params;
            state_gather_params.device_id = device;
            state_gather_params.tp_ctx = static_cast<ILocalTPContext *>(config_.tp_ctx);
            state_gather_params.conv_kernel = gdn_state->conv_kernel.get();
            state_gather_params.recurrence_kernel = gdn_state->rec_kernel.get();
            state_gather_params.layer_idx = layer_idx;
            state_gather_params.tp_device_idx = config_.tp_device_idx;
            state_gather_params.geometry = linked_state_geometry;
            state_gather_params.stage_name = prefix + "gdn_live_state_allgather";

            graph.addNode(prefix + "gdn_live_state_allgather",
                          ComputeStageFactory::createGDNLiveStateAllGather(state_gather_params),
                          device);
            graph.addDependency(prefix + "gdn_live_state_allgather", local_projection_ready);
            pre_allreduce_ready = prefix + "gdn_live_state_allgather";
        }
        std::string terminal_node = addWoAllreduce(
            graph, prefix, buffers, gdn_layer->ssm_out, layer_bindings.ssm_out,
            total_tokens, layer_idx, device,
            pre_allreduce_ready,
            "gdn_wo_allreduce");
        terminal_node =
            maybeAddGDNDiagnosticCheckpoint(
                graph,
                "gdn_output_projection",
                buffers.attn_proj,
                BufferId::ATTN_PROJ,
                terminal_node,
                layer_idx,
                total_tokens,
                config_.d_model,
                device,
                sequence_lengths_device);
        replicated_attention_state_graph_active_ =
            saved_replicated_attention_state_graph_active;

        if (residual_read)
            terminal_node = addBranchBlockWrite(graph, std::move(*residual_read), buffers, terminal_node);

        // NOTE: GDN layers do NOT apply a sigmoid output gate after out_proj.
        // The Z projection is consumed by the model-declared gated normalization.
        // Only FA layers use a sigmoid output gate (embedded in Q projection).

        // NOTE: No explicit ResidualAdd here. The FFN's FusedResidualNormStage
        // (from buildFFNGraph) fuses the attention residual add with FFN norm:
        //   HIDDEN_STATE = HIDDEN_STATE + ATTN_PROJ, then RMSNorm(HIDDEN_STATE)
        // This matches the QwenStandardGraph convention for FA layers.

        graph.setTerminalNode(terminal_node);

        LOG_TRACE("[Qwen35Graph] GDN attention graph for layer " << layer_idx
                                                                 << " has " << graph.size() << " nodes");

        return graph;
    }

    // =========================================================================
    // FA (Full Attention) Sub-Graph — Qwen 3.5 specific
    // =========================================================================
    //
    // Key differences from QwenStandardGraph::buildAttentionGraph:
    //   1. Q GEMM outputs [seq, n_heads * head_dim * 2] to fa_q_raw buffer
    //   2. QGateSplitStage deinterleaves into Q [seq, n_heads*head_dim] + fa_gate
    //   3. QK norms, partial RoPE (config_.partial_rotary_factor), KV cache, attention — same as Qwen2
    //   4. AttentionOutputGateStage: attn_output *= sigmoid(fa_gate)  BEFORE Wo
    //   5. Wo GEMM on gated attention output
    // =========================================================================

    ComputeGraph Qwen35Graph::buildMTPFAKVCacheAppendGraphForLayer(
        const LayerWeights &layer, ActivationBuffers &buffers,
        const FullAttentionLayerIdentity &identity, int seq_len, int batch_size,
        IKVCache *kv_cache, const int *position_ids, const void *position_ids_device,
        const int32_t *sequence_lengths_device, DeviceId device,
        const std::string &stage_prefix_override, int first_seq_idx,
        const Qwen4ExpPredictorResidualBinding *predictor)
    {
        const int layer_idx=identity.source().sourceLayer();
        if (seq_len<=0 || batch_size<=0 || batch_size>std::numeric_limits<int>::max()/seq_len)
            throw std::invalid_argument("KV-only graph requires positive representable query rows");
        if (isQwen4ExpPredictorPolicy(identity.source().sourcePolicy())!=(predictor!=nullptr))
            throw std::invalid_argument("Shared QFN KV-only identity requires explicit frozen HC/count construction");
        if (predictor) {
            predictor->requireInvocation(Qwen4ExpPredictorInvocation::ShiftedPrefill);
            Qwen4ExpPredictorResidualBinding::requireFrozenSource(identity.source(),predictor->weights());
            predictor->requireLayerSource(layer);
            predictor->rows().requireCompactCPUQuery();
            // The serving seat of the predictor's history is one participant with all heads.
            const bool paged_serving = forward_input_construction_ && forward_input_construction_->paged_body != nullptr;
            if ((constructsPooledKV() || paged_serving) ? predictor->layout().kvHeadStart()!=0 :
                !kv_cache || kv_cache->local_n_kv_heads()!=predictor->layout().kvHeads() ||
                kv_cache->kv_head_start()!=predictor->layout().kvHeadStart())
                throw std::invalid_argument("Dense0 predictor cache must own its exact admitted local KV heads and global origin");
            if (identity.consumer()!=GraphAttentionConsumer::Dense || (!paged_serving && batch_size!=1) || first_seq_idx!=0 ||
                predictor->rows().device()!=device || predictor->rows().tokens().physicalRows()!=batch_size*seq_len ||
                (device.is_gpu() && predictor->rows().tokens().countOwner()!=sequence_lengths_device))
                throw std::invalid_argument("Dense0 KV-only requires exact original rows/count and cache0/slot0");
        }
        ComputeGraph graph;
        if (!kv_cache && !constructsPooledKV() && !forward_input_construction_->paged_body &&
            modelForwardInput().graph_submission_intent != ForwardGraphSubmissionIntent::WorkspaceDeclaration)
        {
            LOG_ERROR("[Qwen35Graph::buildMTPFAKVCacheAppendGraph] KV-only graph requires a KV cache or a pooled seat");
            return graph;
        }

        std::string prefix = stage_prefix_override.empty()
                                 ? identity.source().prefix()
                                 : stage_prefix_override;
        const int total_tokens = batch_size * seq_len;
        LayerWeightBindings layer_bindings = predictor ? predictor->weights().fa_block
                                                       : layerWeightBindingsForGraph(layer_idx);
        const WeightBinding *wk_binding = layer.wk_binding ? layer.wk_binding : layer_bindings.wk;
        const WeightBinding *wv_binding = layer.wv_binding ? layer.wv_binding : layer_bindings.wv;

        if (predictor)
            addBranchAttentionReadOnly(graph,prefix,buffers,layer_idx,total_tokens,device,predictor);
        else
            addPreAttentionNorm(graph,prefix,buffers,layer.attn_norm,total_tokens,layer_idx,device,
                /*check_hybrid_q16=*/true,identity.source().workload());

        if (!buffers.normalized || !buffers.K || !buffers.V ||
            !layer.wk || !layer.wv)
        {
            LOG_ERROR("[Qwen35Graph::buildMTPFAKVCacheAppendGraph] Missing K/V projection state");
            return ComputeGraph{};
        }

        const int k = config_.d_model;
        const int k_n = static_cast<int>(layer.wk->shape()[0]);
        const int v_n = static_cast<int>(layer.wv->shape()[0]);
        // Large shifted-prefill buckets (total_tokens > 16) populate the
        // predictor KV cache via ordinary fast fused K/V prefill GEMM with
        // device-counted live rows, while small (<= 16) predictor rows retain
        // exact decode-equivalent small-M GEMV.
        const bool predictor_decode_equivalent_kv =
            predictor != nullptr && total_tokens <= 16;
        const bool force_decode_equivalent_kv_prefill =
            (device.is_cpu() || device.is_cuda() || device.is_rocm()) &&
            total_tokens > 1 &&
            (predictor_decode_equivalent_kv ||
             (!predictor && config_.usesMTPGroupedDecodeEquivalentRows()));
        std::optional<DeviceRowRange> kv_prefill_live_rows;
        if (predictor && !force_decode_equivalent_kv_prefill &&
            device.is_gpu() && total_tokens > 1 &&
            predictor->rows().tokens().countOwner() != nullptr)
        {
            kv_prefill_live_rows = predictor->rows().tokens();
        }

        const std::string kv_projection = prefix + "kv_proj";
        graph.addNode(kv_projection,
                      ComputeStageFactory::createFusedKVGEMM({
                          .device_id = device,
                          .input = buffers.normalized,
                          .m = total_tokens,
                          .k = k,
                          .wk = layer.wk,
                          .output_k = buffers.K,
                          .n_k = k_n,
                          .bias_k = layer.k_bias,
                          .wv = layer.wv,
                          .output_v = buffers.V,
                          .n_v = v_n,
                          .bias_v = layer.v_bias,
                          .input_buffer_id = buffers.idFor(BufferId::NORMALIZED),
                          .output_k_buffer_id = buffers.idFor(BufferId::K_PROJ),
                          .output_v_buffer_id = buffers.idFor(BufferId::V_PROJ),
                          .force_decode_equivalent_verifier_prefill =
                              force_decode_equivalent_kv_prefill,
                          .verifier_row_range =
                              predictor_decode_equivalent_kv
                                  ? std::optional{predictor->rows().tokens()}
                                  : std::nullopt,
                          .prefill_live_rows = kv_prefill_live_rows,
                          .prepared_ref_k = preparedRefForGraphWeight(wk_binding, device),
                          .prepared_ref_v = preparedRefForGraphWeight(wv_binding, device),
                          .prepared_store = prepared_weight_store_,
                      }),
                      device);
        graph.addDependency(kv_projection, prefix + "attn_norm");

        const int local_n_kv_heads = predictor ? predictor->layout().kvHeads() : resolveLocalHeadCounts().second;
        const attention::AttentionExecutionPolicy attention_policy =
            resolveAttentionExecutionPolicy(device, kv_cache != nullptr);
        const std::string key_terminal = addKeyCachePublicationTransforms(
            graph,
            prefix,
            buffers,
            layer,
            local_n_kv_heads,
            total_tokens,
            position_ids,
            position_ids_device,
            device,
            attention_policy,
            kv_projection);

        const std::string kv_append = addKVCacheAppend(
            graph,
            prefix,
            buffers,
            identity.source().cacheLayer(),
            seq_len,
            batch_size,
            kv_cache,
            sequence_lengths_device,
            device,
            attention_policy,
            key_terminal,
            {key_terminal},
            /*layer_idx_is_cache_local=*/true,
            first_seq_idx,
            predictor ? &predictor->layout() : nullptr);
        graph.setTerminalNode(kv_append);
        return graph;
    }

    ComputeGraph Qwen35Graph::buildFAAttentionGraph(
        const LayerWeights &layer,
        ActivationBuffers &buffers,
        int layer_idx,
        int seq_len,
        int batch_size,
        IKVCache *kv_cache,
        const int *position_ids,
        const void *position_ids_device,
        DeviceId device,
        const std::vector<int> *sequence_lengths,
        const int32_t *sequence_lengths_device,
        const std::string &stage_prefix_override,
        bool layer_idx_is_cache_local)
    {
        if (layer_idx_is_cache_local)
            throw std::invalid_argument("Cache-local predictor FA requires an explicit physical source/cache identity");
        return buildFAAttentionGraphForLayer(layer, buffers,
            mainAttentionIdentity(layer_idx, kv_cache), seq_len, batch_size, kv_cache,
            position_ids, position_ids_device, device, sequence_lengths,
            sequence_lengths_device, stage_prefix_override, nullptr);
    }

    ComputeGraph Qwen35Graph::buildFAAttentionGraphForLayer(
        const LayerWeights &layer, ActivationBuffers &buffers,
        const FullAttentionLayerIdentity &identity, int seq_len, int batch_size,
        IKVCache *kv_cache, const int *position_ids, const void *position_ids_device,
        DeviceId device, const std::vector<int> *sequence_lengths,
        const int32_t *sequence_lengths_device, const std::string &stage_prefix_override,
        const Qwen4ExpPredictorResidualBinding *predictor)
    {
        const int layer_idx = identity.source().sourceLayer();
        const bool declared_query=config_.tp_source_declaration &&
            config_.tp_source_declaration->coverage()==KVHeadCoveragePolicy::QueryInterval;
        const bool bound_query=config_.tp_config &&
            config_.tp_config->kvHeadCoveragePolicy()==KVHeadCoveragePolicy::QueryInterval;
        if(declared_query!=bound_query)
            throw std::invalid_argument("QFN query-local KV graph declaration and physical assignment disagree");
        if (seq_len <= 0 || batch_size <= 0 || batch_size > std::numeric_limits<int>::max() / seq_len)
            throw std::invalid_argument("FA graph requires positive representable query geometry");
        if (isQwen4ExpPredictorPolicy(identity.source().sourcePolicy()) != (predictor != nullptr))
            throw std::invalid_argument("Shared QFN FA identity requires its explicit frozen residual construction");
        if (predictor) {
            predictor->requireInvocation(Qwen4ExpPredictorInvocation::Draft);
            Qwen4ExpPredictorResidualBinding::requireFrozenSource(identity.source(), predictor->weights());
            predictor->requireLayerSource(layer);
            predictor->rows().requireCompactCPUQuery();
            // The serving seat of the predictor's history is one participant with all heads.
            const bool paged_serving = forward_input_construction_ && forward_input_construction_->paged_body != nullptr;
            if ((constructsPooledKV() || paged_serving) ? predictor->layout().kvHeadStart()!=0 :
                !kv_cache || kv_cache->local_n_kv_heads()!=predictor->layout().kvHeads() ||
                kv_cache->kv_head_start()!=predictor->layout().kvHeadStart())
                throw std::invalid_argument("Dense0 predictor cache must own its exact admitted local KV heads and global origin");
            if (identity.consumer() != GraphAttentionConsumer::Dense || (!paged_serving && batch_size != 1) ||
                predictor->rows().tokens().physicalRows() != batch_size * seq_len || predictor->rows().device() != device ||
                (predictor->rows().tokens().countOwner() != sequence_lengths_device && device.is_gpu()))
                throw std::invalid_argument("Dense0 FA must retain the exact original rows/count/device and dense cache0 reader");
        }
        ComputeGraph graph;
        std::string prefix = stage_prefix_override.empty()
                                 ? identity.source().prefix()
                                 : stage_prefix_override;
        int total_tokens = batch_size * seq_len;
        LayerWeightBindings layer_bindings = predictor ? predictor->weights().fa_block
                                                       : layerWeightBindingsForGraph(layer_idx);
        const WeightBinding *wq_binding = layer.wq_binding ? layer.wq_binding : layer_bindings.wq;
        const WeightBinding *wk_binding = layer.wk_binding ? layer.wk_binding : layer_bindings.wk;
        const WeightBinding *wv_binding = layer.wv_binding ? layer.wv_binding : layer_bindings.wv;
        const WeightBinding *wo_binding = layer.wo_binding ? layer.wo_binding : layer_bindings.wo;
        // Reject unsupported explicit source/query ownership before any FA node.
        if (!predictor)
            (void)faOutputProjectionRows(layer.wo, wo_binding, layer_idx, seq_len,
                batch_size, device, sequence_lengths_device);

        LOG_TRACE("[Qwen35Graph::buildFAAttentionGraph] layer=" << layer_idx
                                                                << " seq_len=" << seq_len << " batch_size=" << batch_size
                                                                << " total_tokens=" << total_tokens);

        // =================================================================
        // Stage 1: Pre-attention RMSNorm (same as Qwen2)
        // =================================================================
        auto residual_read = predictor
            ? std::optional<ResidualBlockRead>{addBranchBlockRead(
                graph, prefix, buffers, layer_idx, total_tokens, device, ResidualBlock::Attention, predictor)}
            : addPreAttentionNorm(graph, prefix, buffers, layer.attn_norm, total_tokens, layer_idx, device,
                /*check_hybrid_q16=*/true, identity.source().workload(),
                layer.wk && layer.wv && identity.source().workload() == GraphLayerWorkload::MainDecoder &&
                    prefillPublishesQ8(device, total_tokens, batch_size, config_.d_model, buffers.normalized, layer.wq)
                    ? layer.wq : nullptr);

        // =================================================================
        // Stage 2: Q/K/V projections — Q outputs to fa_q_raw (2× width)
        // =================================================================
        const bool has_qkv_proj = (layer.wq && layer.wk && layer.wv);

        // Retrieve extension buffers for FA gate path
        TensorBase *fa_q_raw = buffers.get(buffers.idFor(BufferId::FA_Q_RAW));
        TensorBase *fa_gate = buffers.get(buffers.idFor(BufferId::FA_GATE));

        if (!fa_q_raw || !fa_gate)
        {
            LOG_ERROR("[Qwen35Graph::buildFAAttentionGraph] Missing FA extension buffers "
                      "(fa_q_raw="
                      << fa_q_raw << ", fa_gate=" << fa_gate << ")");
            return graph;
        }

        if (has_qkv_proj)
        {
            int k = config_.d_model;
            int q_n = static_cast<int>(layer.wq->shape()[0]); // n_heads * head_dim * 2 = 4096
            int k_n = static_cast<int>(layer.wk->shape()[0]);
            int v_n = static_cast<int>(layer.wv->shape()[0]);
            const bool force_decode_equivalent_qkv_verifier_prefill =
                (device.is_cpu() || device.is_cuda() || device.is_rocm()) &&
                total_tokens > 1 &&
                (predictor || config_.usesMTPGroupedDecodeEquivalentRows());

            LOG_TRACE("[Qwen35Graph FA] Layer " << layer_idx << " QKV dims: q_n=" << q_n
                                                << " k_n=" << k_n << " v_n=" << v_n);

            // The immutable prepared binding, not local width or degree,
            // authenticates original K/V output arithmetic independently of Q.
            std::optional<OriginalOutputSlice> original_k,original_v;
            const auto &qfn_cfg = qwen4exp::config(config_);
            if(config_.tp_config && config_.tp_config->kvHeadCoveragePolicy()==KVHeadCoveragePolicy::QueryInterval)
            {
                if(!config_.tp_source_declaration || !qfn_cfg || predictor ||
                    retainsMTPGraphCapacity(config_.mtp) || !device.is_gpu() ||
                    layer_idx<0 || layer_idx>=int(qfn_cfg->mainLayers()) ||
                    qfn_cfg->mixers().at(std::size_t(layer_idx))!=Qwen4ExpMixer::SparseAttention ||
                    !prepared_weight_store_)
                    throw std::invalid_argument("query-local KV projection lacks its ordinary native main source declaration");
                const auto &assignment=config_.tp_config->forRank(config_.local_rank);
                const auto kr=preparedRefForGraphWeight(wk_binding,device),vr=preparedRefForGraphWeight(wv_binding,device);
                if(!kr || !vr)throw std::invalid_argument("query-local KV projection lacks its published prepared sources");
                original_k=prepared_weight_store_->originalOutputSlice(*kr,*layer.wk);
                original_v=prepared_weight_store_->originalOutputSlice(*vr,*layer.wv);
                for(const auto *slice:{&*original_k,&*original_v})
                    if(slice->device()!=device || slice->policyColumns()!=config_.n_kv_heads*config_.head_dim ||
                        slice->firstColumn()!=assignment.kv_head_start*config_.head_dim ||
                        slice->physicalColumns()!=assignment.kv_head_count*config_.head_dim ||
                        slice->reductionColumns()!=k)
                        throw std::invalid_argument("query-local KV arithmetic source differs from canonical original assignment");
            }
            else if(config_.tp_config && retainsMTPGraphCapacity(config_.mtp) &&
                qfn_cfg && !predictor && device.is_gpu() &&
                layer_idx>=0 && layer_idx<int(qfn_cfg->mainLayers()) &&
                qfn_cfg->mixers().at(std::size_t(layer_idx))==Qwen4ExpMixer::SparseAttention &&
                prepared_weight_store_)
            {
                const auto &assignment=config_.tp_config->forRank(config_.local_rank);
                const auto *nk=IINT8Unpackable::fromTensor(layer.wk);
                const auto *nv=IINT8Unpackable::fromTensor(layer.wv);
                if(assignment.kv_head_count<config_.n_kv_heads &&
                    nk && nk->vnniFormatInfo() && nv && nv->vnniFormatInfo())
                {
                    const auto kr=preparedRefForGraphWeight(wk_binding,device);
                    const auto vr=preparedRefForGraphWeight(wv_binding,device);
                    if(kr && vr)
                    {
                        const auto sk=prepared_weight_store_->originalOutputSlice(*kr,*layer.wk);
                        const auto sv=prepared_weight_store_->originalOutputSlice(*vr,*layer.wv);
                        if(sk.policyColumns()==config_.n_kv_heads*config_.head_dim &&
                           sv.policyColumns()==config_.n_kv_heads*config_.head_dim &&
                           sk.physicalColumns()==assignment.kv_head_count*config_.head_dim &&
                           sv.physicalColumns()==assignment.kv_head_count*config_.head_dim &&
                           sk.reductionColumns()==k && sv.reductionColumns()==k)
                        {
                            original_k=sk;
                            original_v=sv;
                        }
                    }
                }
            }
            // Q GEMM writes to fa_q_raw (oversized: n_heads * head_dim * 2)
            graph.addNode(prefix + "qkv_proj",
                          ComputeStageFactory::createFusedQKVGEMM({
                              .device_id = device,
                              .input = buffers.normalized,
                              .m = total_tokens,
                              .k = k,
                              .wq = layer.wq,
                              .output_q = fa_q_raw,
                              .n_q = q_n,
                              .bias_q = layer.q_bias,
                              .wk = layer.wk,
                              .output_k = buffers.K,
                              .n_k = k_n,
                              .bias_k = layer.k_bias,
                              .wv = layer.wv,
                              .output_v = buffers.V,
                              .n_v = v_n,
                              .bias_v = layer.v_bias,
                              .input_buffer_id = buffers.idFor(BufferId::NORMALIZED),
                              .output_q_buffer_id = buffers.idFor(BufferId::FA_Q_RAW),
                              .output_k_buffer_id = buffers.idFor(BufferId::K_PROJ),
                              .output_v_buffer_id = buffers.idFor(BufferId::V_PROJ),
                              .force_decode_equivalent_verifier_prefill = force_decode_equivalent_qkv_verifier_prefill,
                              .verifier_row_range = predictor ? std::optional{predictor->rows().tokens()} : projectionVerifierRows(
                                  device, seq_len, batch_size, sequence_lengths_device),
                              .prefill_live_rows = (!predictor && !force_decode_equivalent_qkv_verifier_prefill && total_tokens > 1)
                                  ? prefillCollectiveRows(device, total_tokens) : std::nullopt,
                              .prepared_ref_q = preparedRefForGraphWeight(wq_binding, device),
                              .prepared_ref_k = preparedRefForGraphWeight(wk_binding, device),
                              .prepared_ref_v = preparedRefForGraphWeight(wv_binding, device),
                              .prepared_store = prepared_weight_store_,
                              .original_output_slice_k = original_k,
                              .original_output_slice_v = original_v,
                          }),
                          device);
            graph.addDependency(prefix + "qkv_proj", prefix + "attn_norm");
        }

        // =================================================================
        // Stage 2.5: QGateSplit — deinterleave fa_q_raw → Q + fa_gate
        // =================================================================
        auto [local_n_heads, local_n_kv_heads] = predictor
            ? std::pair{predictor->layout().queryHeads(),predictor->layout().kvHeads()}
            : resolveLocalHeadCounts();
        // A serving body on a GPU splits, normalizes and rotates in one kernel. Its rows have their positions on the device.
        const bool one_kernel = forward_input_construction_ && forward_input_construction_->paged_body && device.is_cuda() &&
            position_ids_device && layer.q_norm && layer.k_norm && has_qkv_proj;
        if (!one_kernel)
        {
            graph.addNode(prefix + "q_gate_split",
                          ComputeStageFactory::createQGateSplit({
                              .device_id = device,
                              .input = fa_q_raw,
                              .output_q = buffers.Q,
                              .output_gate = fa_gate,
                              .seq_len = total_tokens,
                              .n_heads = local_n_heads,
                              .head_dim = config_.head_dim,
                              .input_buffer_id = buffers.idFor(BufferId::FA_Q_RAW),
                              .output_q_buffer_id = buffers.idFor(BufferId::Q_PROJ),
                              .output_gate_buffer_id = buffers.idFor(BufferId::FA_GATE),
                          }),
                          device);

            if (has_qkv_proj)
                graph.addDependency(prefix + "q_gate_split", prefix + "qkv_proj");
        }

        // =================================================================
        // Stage 2.75: Per-head QK RMSNorm
        // =================================================================
        const bool has_qk_norms = !one_kernel && addQKNorms(
            graph, prefix, buffers, layer,
            local_n_heads, local_n_kv_heads, total_tokens, device,
            prefix + "q_gate_split",
            has_qkv_proj ? prefix + "qkv_proj" : prefix + "attn_norm");
        const attention::AttentionExecutionPolicy attention_policy =
            resolveAttentionExecutionPolicy(device, kv_cache != nullptr);
        std::vector<std::string> cache_source_dependencies;
        if (one_kernel)
            cache_source_dependencies.push_back(prefix + "rope");
        else if (has_qk_norms)
        {
            cache_source_dependencies.push_back(prefix + "q_norm");
            cache_source_dependencies.push_back(prefix + "k_norm");
        }
        else
        {
            cache_source_dependencies.push_back(prefix + "q_gate_split");
            if (has_qkv_proj)
                cache_source_dependencies.push_back(prefix + "qkv_proj");
        }

        // =================================================================
        // Stage 3: RoPE on Q and K
        // =================================================================
        std::string rope_node;
        if (one_kernel)
        {
            rope_node = prefix + "rope";
            graph.addNode(rope_node,
                          ComputeStageFactory::createRoPE({
                              .device_id = device,
                              .Q = buffers.Q,
                              .K = buffers.K,
                              .n_heads = local_n_heads,
                              .n_kv_heads = local_n_kv_heads,
                              .head_dim = config_.head_dim,
                              .theta_base = config_.rope_theta,
                              .seq_len = total_tokens,
                              .partial_rotary_factor = config_.partial_rotary_factor,
                              .position_ids_device = position_ids_device,
                              .attention_input = RoPEStage::Params::AttentionInput{
                                  .merged = fa_q_raw, .gate = fa_gate, .q_gamma = layer.q_norm, .k_gamma = layer.k_norm, .eps = config_.rms_norm_eps,
                                  .merged_buffer_id = buffers.idFor(BufferId::FA_Q_RAW), .gate_buffer_id = buffers.idFor(BufferId::FA_GATE)},
                              .skip_k = attention_policy.key_cache.transformsOnRead(),
                              .q_buffer_id = buffers.idFor(BufferId::Q_PROJ),
                              .k_buffer_id = buffers.idFor(BufferId::K_PROJ),
                          }),
                          device);
            graph.addDependency(rope_node, prefix + "qkv_proj");
        }
        else
            rope_node = addRoPE(
                graph, prefix, buffers,
                local_n_heads, local_n_kv_heads, total_tokens,
                position_ids, position_ids_device, device, attention_policy);

        // The one kernel depends on the projection alone, see above.
        if (one_kernel)
            LOG_TRACE("[Qwen35Graph] The input of attention is one kernel");
        else if (has_qk_norms)
        {
            graph.addDependency(rope_node, prefix + "q_norm");
            graph.addDependency(rope_node, prefix + "k_norm");
        }
        else
        {
            graph.addDependency(rope_node, prefix + "q_gate_split");
            if (has_qkv_proj)
                graph.addDependency(rope_node, prefix + "qkv_proj");
        }

        // =================================================================
        // Stage 4: KV cache + attention compute
        // =================================================================
        std::string attn_node = addKVCacheAndAttention(
            graph, prefix, buffers, layer, identity,
            seq_len, batch_size, local_n_heads, local_n_kv_heads,
            kv_cache, position_ids, position_ids_device,
            sequence_lengths_device,
            device, has_qkv_proj, attention_policy, rope_node,
            cache_source_dependencies, predictor ? &predictor->layout() : nullptr);

        // =================================================================
        // Stage 4.5: Sigmoid output gate — attn_output *= sigmoid(fa_gate)
        // =================================================================
        {
            graph.addNode(prefix + "attn_output_gate",
                          ComputeStageFactory::createAttentionOutputGate({
                              .device_id = device,
                              .input = buffers.attn_output,
                              .gate = fa_gate,
                              .output = buffers.attn_output,
                              .seq_len = total_tokens,
                              // Retained decode/GDN capacity can exceed this
                              // graph's actual participant-local FA width.
                              .feature_dim = local_n_heads * config_.head_dim,
                              .publish_q8 = !predictor && identity.source().workload() == GraphLayerWorkload::MainDecoder &&
                                  prefillPublishesQ8(device, total_tokens, batch_size, local_n_heads * config_.head_dim,
                                      buffers.attn_output, layer.wo),
                              .input_buffer_id = buffers.idFor(BufferId::ATTN_OUTPUT),
                              .gate_buffer_id = buffers.idFor(BufferId::FA_GATE),
                              .output_buffer_id = buffers.idFor(BufferId::ATTN_OUTPUT),
                          }),
                          device);
            graph.addDependency(prefix + "attn_output_gate", attn_node);
            graph.addDependency(prefix + "attn_output_gate", one_kernel ? rope_node : prefix + "q_gate_split");
        }

        // =================================================================
        // Stage 5: publish the local Wo partial, then reconstruct TP output.
        // =================================================================
        // Predictor Dense0 retains its own explicit residual/query arithmetic.
        // Main FA consumes only its original source and the canonical live query.
        const std::string wo_projection = predictor
            ? addWoProjection(graph, prefix, buffers, layer.wo, wo_binding,
                total_tokens, device, prefix + "attn_output_gate", "wo_proj",
                std::optional{predictor->rows().tokens()}, Qwen4ExpProjectionArithmetic::DecodeEquivalentVerifier)
            : addFAOutputProjection(graph, prefix, buffers, layer.wo, wo_binding,
                layer_idx, seq_len, batch_size, device, sequence_lengths_device,
                prefix + "attn_output_gate");
        std::string terminal = addWoAllreduce(
            graph, prefix, buffers, layer.wo, wo_binding,
            total_tokens, layer_idx, device, wo_projection, "wo_allreduce",
            predictor ? &predictor->layout() : nullptr,
            predictor ? std::optional{predictor->rows().tokens()} : std::nullopt);

        if (residual_read)
            terminal = addBranchBlockWrite(graph, std::move(*residual_read), buffers, terminal,
                predictor ? &predictor->attentionOutput() : nullptr);

        graph.setTerminalNode(terminal);

        LOG_TRACE("[Qwen35Graph] FA attention graph for layer " << layer_idx
                                                                << " has " << graph.size() << " nodes");

        return graph;
    }

} // namespace llaminar2
