/**
 * @file ParticipantGraphCore.cpp
 * @brief Core participant graph-builder services: lifecycle, weights, scopes, arena, and resolver.
 */

#include "ParticipantGraphCore.h"
#include "../TerminalInputWeights.h"
#include "../../config/PipelineConfig.h"
#include "../../execution/config/RuntimeConfig.h"
#include "../../execution/mtp/MTPTerminalGatherGeometry.h"
#include "../../kernels/IHybridKVCache.h"
#include "../../kernels/common/PagedBodyRecorder.h"
#include "../../loaders/PreparedWeightStore.h"
#include "../../memory/BufferId.h"
#include "../../tensors/NativeQuantisedFormatInfo.h"
#include "../../tensors/Tensors.h"
#include "../../utils/Logger.h"
#include "../../utils/MPIContext.h"
#include "../../utils/PerfStatsCollector.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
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

        LayerWeightBindings mergeReplicatedAttentionBindings(
            LayerWeightBindings base,
            const LayerWeightBindings &replicated)
        {
            auto pick = [](const WeightBinding *override_binding,
                           const WeightBinding *base_binding)
            {
                return override_binding ? override_binding : base_binding;
            };

            base.wq = pick(replicated.wq, base.wq);
            base.wk = pick(replicated.wk, base.wk);
            base.wv = pick(replicated.wv, base.wv);
            base.wo = pick(replicated.wo, base.wo);
            base.q_bias = pick(replicated.q_bias, base.q_bias);
            base.k_bias = pick(replicated.k_bias, base.k_bias);
            base.v_bias = pick(replicated.v_bias, base.v_bias);
            base.attn_qkv = pick(replicated.attn_qkv, base.attn_qkv);
            base.attn_gate = pick(replicated.attn_gate, base.attn_gate);
            base.ssm_alpha = pick(replicated.ssm_alpha, base.ssm_alpha);
            base.ssm_beta = pick(replicated.ssm_beta, base.ssm_beta);
            base.ssm_conv1d = pick(replicated.ssm_conv1d, base.ssm_conv1d);
            base.ssm_dt_bias = pick(replicated.ssm_dt_bias, base.ssm_dt_bias);
            base.ssm_a = pick(replicated.ssm_a, base.ssm_a);
            base.ssm_norm = pick(replicated.ssm_norm, base.ssm_norm);
            base.ssm_out = pick(replicated.ssm_out, base.ssm_out);
            return base;
        }

        LayerWeightBindings mergeDenseDecodeBindings(
            LayerWeightBindings base,
            const LayerWeightBindings &decode_dense)
        {
            auto pick = [](const WeightBinding *override_binding,
                           const WeightBinding *base_binding)
            {
                return override_binding ? override_binding : base_binding;
            };

            base.wq = pick(decode_dense.wq, base.wq);
            base.wk = pick(decode_dense.wk, base.wk);
            base.wv = pick(decode_dense.wv, base.wv);
            base.wo = pick(decode_dense.wo, base.wo);
            base.q_bias = pick(decode_dense.q_bias, base.q_bias);
            base.k_bias = pick(decode_dense.k_bias, base.k_bias);
            base.v_bias = pick(decode_dense.v_bias, base.v_bias);
            base.attn_qkv = pick(decode_dense.attn_qkv, base.attn_qkv);
            base.attn_gate = pick(decode_dense.attn_gate, base.attn_gate);
            base.ssm_alpha = pick(decode_dense.ssm_alpha, base.ssm_alpha);
            base.ssm_beta = pick(decode_dense.ssm_beta, base.ssm_beta);
            base.ssm_conv1d = pick(decode_dense.ssm_conv1d, base.ssm_conv1d);
            base.ssm_dt_bias = pick(decode_dense.ssm_dt_bias, base.ssm_dt_bias);
            base.ssm_a = pick(decode_dense.ssm_a, base.ssm_a);
            base.ssm_norm = pick(decode_dense.ssm_norm, base.ssm_norm);
            base.ssm_out = pick(decode_dense.ssm_out, base.ssm_out);
            base.gate_proj = pick(decode_dense.gate_proj, base.gate_proj);
            base.up_proj = pick(decode_dense.up_proj, base.up_proj);
            base.down_proj = pick(decode_dense.down_proj, base.down_proj);
            base.moe_gate = pick(decode_dense.moe_gate, base.moe_gate);
            base.moe_gate_exps = pick(decode_dense.moe_gate_exps, base.moe_gate_exps);
            base.moe_up_exps = pick(decode_dense.moe_up_exps, base.moe_up_exps);
            base.moe_down_exps = pick(decode_dense.moe_down_exps, base.moe_down_exps);
            base.shared_expert_gate = pick(decode_dense.shared_expert_gate, base.shared_expert_gate);
            base.shared_expert_up = pick(decode_dense.shared_expert_up, base.shared_expert_up);
            base.shared_expert_down = pick(decode_dense.shared_expert_down, base.shared_expert_down);
            base.shared_expert_gate_inp = pick(decode_dense.shared_expert_gate_inp, base.shared_expert_gate_inp);
            return base;
        }
    } // namespace

    // =========================================================================
    // Constructors & Template Lifecycle
    // =========================================================================

    ParticipantGraphCore::ParticipantGraphCore(std::shared_ptr<ModelContext> model_ctx,
                                               std::shared_ptr<IMPIContext> mpi_ctx,
                                               const GraphConfig &config)
        : config_(config),
          model_ctx_(std::move(model_ctx)),
          mpi_ctx_(std::move(mpi_ctx))
    {
        LOG_DEBUG("[ParticipantGraphCore] Initializing (full): n_layers=" << config_.n_layers
                                                                          << " d_model=" << config_.d_model
                                                                          << " vocab_size=" << config_.vocab_size
                                                                          << " d_ff=" << config_.d_ff
                                                                          << " ffn_column_parallel=" << config_.ffn_column_parallel
                                                                          << " n_heads=" << config_.n_heads
                                                                          << " n_kv_heads=" << config_.n_kv_heads
                                                                          << " precision=" << activationPrecisionToString(config_.activation_precision));
    }

    ParticipantGraphCore::ParticipantGraphCore(const GraphConfig &config,
                                               std::shared_ptr<IMPIContext> mpi_ctx)
        : config_(config),
          model_ctx_(nullptr),
          mpi_ctx_(std::move(mpi_ctx))
    {
        LOG_DEBUG("[ParticipantGraphCore] Initializing (layer-only): d_model=" << config_.d_model
                                                                               << " d_ff=" << config_.d_ff
                                                                               << " ffn_column_parallel=" << config_.ffn_column_parallel
                                                                               << " n_heads=" << config_.n_heads
                                                                               << " n_kv_heads=" << config_.n_kv_heads
                                                                               << " mpi_ctx=" << (mpi_ctx_ ? "valid" : "nullptr")
                                                                               << " world_size=" << (mpi_ctx_ ? mpi_ctx_->world_size() : -1)
                                                                               << " default_device=" << config_.default_device.to_string());
    }

    void ParticipantGraphCore::setModelContext(std::shared_ptr<IModelContext> model_ctx)
    {
        requireUnpreparedForwardSource("setModelContext");
        model_ctx_ = std::dynamic_pointer_cast<ModelContext>(std::move(model_ctx));
        if (!model_ctx_)
        {
            LOG_DEBUG("[ParticipantGraphCore] setModelContext ignored non-ModelContext instance");
        }
    }

    void ParticipantGraphCore::requireUnpreparedForwardSource(const char *operation) const
    {
        forward_graph_template_.requireUnprepared(operation);
    }

    const ParticipantGraphCore::ForwardGraphRecipe *
    ParticipantGraphCore::preparedForwardRecipe() const noexcept
    {
        return forward_graph_template_.prepared() ? &forward_graph_template_.recipe() : nullptr;
    }

    void ParticipantGraphCore::prepareForwardGraphTemplate(DeviceId device)
    {
        if (device == DeviceId::invalid() || device != config_.default_device)
            throw std::invalid_argument("Forward graph template requires its original valid participant");
        if (config_.n_layers < 0 || (config_.n_layers > 0 && !hasLayerWeightSource()))
            throw std::invalid_argument("Forward graph template requires its original layer weight source");
        const auto before = forward_graph_template_.preparations();
        const auto &recipe = forward_graph_template_.prepare([&]
                                                             { return ForwardGraphRecipe{
                                                                   device,
                                                                   &weight_bindings_,
                                                                   &decode_replicated_dense_weight_bindings_,
                                                                   &weights_}; });
        if (recipe.device != device)
            throw std::invalid_argument("Forward graph template requires its original participant");
        if (forward_graph_template_.preparations() != before)
            PerfStatsCollector::addCounter("forward_graph", "immutable_template_preparations", 1.0,
                                           "template", device.to_string());
    }

    PreparedGraphTemplateStats ParticipantGraphCore::forwardGraphTemplateStats() const
    {
        return {.preparations = forward_graph_template_.preparations(),
                .specialization_attempts = forward_graph_template_.specializationAttempts()};
    }

    void ParticipantGraphCore::beginForwardGraphSpecialization(DeviceId device)
    {
        prepareForwardGraphTemplate(device);
        (void)forward_graph_template_.beginSpecialization();
        PerfStatsCollector::addCounter("forward_graph", "immutable_template_specializations", 1.0,
                                       "graph", device.to_string(),
                                       {{"grouped_verifier", config_.grouped_mtp_verifier ? "true" : "false"},
                                        {"all_position_logits", config_.compute_all_position_logits ? "true" : "false"}});
    }

    // =========================================================================
    // Weight & Policy Resolution
    // =========================================================================

    bool ParticipantGraphCore::hasLayerWeightSource() const
    {
        return weight_bindings_.get_layer_weights != nullptr || weights_.get_layer_weights != nullptr;
    }

    bool ParticipantGraphCore::hasDecodeReplicatedDenseWeightSource() const
    {
        return decode_replicated_dense_weight_bindings_.get_layer_weights != nullptr;
    }

    std::string ParticipantGraphCore::describeDecodeReplicatedDenseBindingState() const
    {
        auto state = [](const void *ptr)
        { return ptr ? "present" : "missing"; };
        return std::string("layers=") +
               (decode_replicated_dense_weight_bindings_.get_layer_weights ? "present" : "missing") +
               " embedding=" + state(decode_replicated_dense_weight_bindings_.embedding_table) +
               " final_norm=" + state(decode_replicated_dense_weight_bindings_.final_norm) +
               " lm_head=" + state(decode_replicated_dense_weight_bindings_.lm_head) +
               " hc_norm=" + state(decode_replicated_dense_weight_bindings_.hyper_connection_head.norm) +
               " hc_down=" + state(decode_replicated_dense_weight_bindings_.hyper_connection_head.down) +
               " hc_up=" + state(decode_replicated_dense_weight_bindings_.hyper_connection_head.up);
    }

    bool ParticipantGraphCore::useDecodeReplicatedDenseWeights() const
    {
        return decode_replicated_dense_graph_active_ &&
               hasDecodeReplicatedDenseWeightSource();
    }

    bool ParticipantGraphCore::useReplicatedMTPSidecarDenseWeights() const
    {
        return mtp_replicated_dense_graph_active_ &&
               hasDecodeReplicatedDenseWeightSource();
    }

    bool ParticipantGraphCore::hasDecodeMirroredEmbeddingWeightSource() const
    {
        return decode_replicated_dense_weight_bindings_.embedding_table != nullptr;
    }

    bool ParticipantGraphCore::useDecodeMirroredEmbeddingWeights() const
    {
        return decode_mirrored_embedding_graph_active_ &&
               hasDecodeMirroredEmbeddingWeightSource();
    }

    bool ParticipantGraphCore::hasMirroredMTPHeadWeightSource() const
    {
        return hasRequiredTerminalInputWeights(config_, decode_replicated_dense_weight_bindings_) &&
               legacyTensor(decode_replicated_dense_weight_bindings_.lm_head) != nullptr;
    }

    const HyperConnectionWeights<const WeightBinding *> &
    ParticipantGraphCore::modelHyperConnectionHeadBindings() const
    {
        const auto &selected = useDecodeReplicatedDenseWeights() || useMirroredMTPHeadWeights()
                                   ? decode_replicated_dense_weight_bindings_
                                   : weight_bindings_;
        if (!hasRequiredTerminalInputWeights(config_, selected))
            throw std::runtime_error(
                "[ParticipantGraphCore] Selected terminal mixer requires complete model-owned norm/down/up bindings");
        return selected.hyper_connection_head;
    }

    bool ParticipantGraphCore::mirroredMTPHeadConfigured() const
    {
        return config_.mtpUsesMirroredTerminalHeadBinding();
    }

    bool ParticipantGraphCore::mirroredMTPHeadActiveForProjectedRows(int total_tokens) const
    {
        const int projected_rows =
            config_.compute_row_indexed_logits
                ? config_.row_indexed_logits_row_count
                : (config_.compute_all_position_logits ||
                   config_.live_mtp_request_batch_condition)
                      ? total_tokens
                      : 1;
        return mirroredMTPHeadConfigured() &&
               projected_rows > 0;
    }

    bool ParticipantGraphCore::useMirroredMTPHeadWeights() const
    {
        return mtp_mirrored_lm_head_graph_active_;
    }

    bool ParticipantGraphCore::useFullVocabEmbeddingForCurrentGraph() const
    {
        return useDecodeReplicatedDenseWeights() ||
               useDecodeMirroredEmbeddingWeights();
    }

    bool ParticipantGraphCore::usesVocabParallelEmbeddingForCurrentGraph() const
    {
        TensorBase *embedding = modelEmbeddingTable();
        return embedding && static_cast<int>(embedding->rows()) < config_.vocab_size;
    }

    int ParticipantGraphCore::embeddingVocabOffsetForCurrentGraph(DeviceId device) const
    {
        return usesVocabParallelEmbeddingForCurrentGraph()
                   ? embeddingVocabOffsetForDevice(config_, device)
                   : 0;
    }

    bool ParticipantGraphCore::useReplicatedAttentionStateWeights() const
    {
        return replicated_attention_state_graph_active_ &&
               hasDecodeReplicatedDenseWeightSource();
    }

    ParticipantGraphCore::FinalProjectionPolicy
    ParticipantGraphCore::resolveFinalProjectionPolicy(
        const FinalProjectionPolicyRequest &request) const
    {
        FinalProjectionPolicy policy{
            .norm_source = request.norm_source,
            .head_policy = FinalHeadPolicy::PrimaryFullVocabulary,
            .norm_gamma = nullptr,
            .lm_head_weight = nullptr,
            .lm_head_binding = nullptr,
            .lm_head_output = nullptr,
            .lm_head_vocab_size = 0,
            .serial_equivalent_partition_width = 0,
            .column_parallel = false,
            .logits_collective = MTPTerminalLogitsCollective::None,
        };

        switch (request.norm_source)
        {
        case FinalNormSource::ModelOutputNorm:
            if (!config_.usesResidualTrunk())
                policy.norm_gamma = modelFinalNorm();
            break;
        case FinalNormSource::MTPSidecarNorm:
            policy.norm_gamma = request.mtp_norm;
            break;
        }

        policy.column_parallel =
            !request.force_full_vocabulary_head &&
            useColumnParallelLMHeadForGraph(request.column_parallel_output);
        policy.lm_head_output =
            policy.column_parallel
                ? request.column_parallel_output
                : request.full_vocab_output;
        policy.lm_head_vocab_size =
            policy.column_parallel ? config_.vocab_local : config_.vocab_size;
        policy.logits_collective = terminalLogitsCollective(policy.column_parallel);
        policy.serial_equivalent_partition_width =
            serialEquivalentLMHeadPartitionWidth(policy.column_parallel);

        if (policy.column_parallel)
            policy.head_policy = FinalHeadPolicy::PrimaryColumnParallel;
        else if (useMirroredMTPHeadWeights())
            policy.head_policy = FinalHeadPolicy::MirroredMTPFullVocabulary;
        else if (useDecodeReplicatedDenseWeights())
            policy.head_policy = FinalHeadPolicy::DecodeReplicatedFullVocabulary;
        else
            policy.head_policy = FinalHeadPolicy::PrimaryFullVocabulary;

        policy.lm_head_weight = modelLMHeadForGraph(policy.column_parallel);
        policy.lm_head_binding = modelLMHeadBindingForGraph(policy.column_parallel);
        return policy;
    }

    int ParticipantGraphCore::serialEquivalentLMHeadPartitionWidth(
        bool column_parallel) const
    {
        return serialEquivalentLMHeadPartitionWidth(
            column_parallel,
            useMirroredMTPHeadWeights()
                ? FinalHeadPolicy::MirroredMTPFullVocabulary
                : FinalHeadPolicy::PrimaryFullVocabulary);
    }

    int ParticipantGraphCore::serialEquivalentLMHeadPartitionWidth(
        bool column_parallel, FinalHeadPolicy head_policy) const
    {
        if (column_parallel || head_policy != FinalHeadPolicy::MirroredMTPFullVocabulary)
            return 0;

        if (config_.vocab_local <= 0 || config_.vocab_size <= 0 ||
            config_.vocab_local > config_.vocab_size)
        {
            throw std::logic_error(
                "[ParticipantGraphCore] Mirrored MTP LM head requires a positive serial vocabulary partition");
        }

        int canonical_partition_width = config_.vocab_local;
        if (config_.tp_config)
        {
            if (config_.tp_config->totalVocab() != config_.vocab_size)
            {
                throw std::logic_error(
                    "[ParticipantGraphCore] Mirrored MTP LM-head TP assignments do not cover the configured vocabulary");
            }

            const auto *const local_assignment = config_.getAssignment();
            if (!local_assignment ||
                local_assignment->vocab_count != config_.vocab_local)
            {
                throw std::logic_error(
                    "[ParticipantGraphCore] Mirrored MTP LM-head local vocabulary width disagrees with its typed TP assignment");
            }

            canonical_partition_width = 0;
            for (const auto &assignment : config_.tp_config->assignments())
            {
                if (assignment.vocab_count <= 0)
                {
                    throw std::logic_error(
                        "[ParticipantGraphCore] Mirrored MTP LM-head TP assignment contains an empty vocabulary shard");
                }
                canonical_partition_width =
                    std::max(canonical_partition_width, assignment.vocab_count);
            }
        }

        return canonical_partition_width == config_.vocab_size
                   ? 0
                   : canonical_partition_width;
    }

    bool ParticipantGraphCore::denseDecodeReplicatedActiveForTokens(int total_tokens) const
    {
        const int max_decode_like_rows = retainsMTPGraphCapacity(config_.mtp)
                                             ? std::max(1, resolveMTPMaxTargetQueryRows(config_.mtp))
                                             : 1;
        const bool decode_like =
            config_.dense_tp_enabled &&
            config_.dense_tp_decode_replicated &&
            forwardPhaseAllowsDecodeTopology() &&
            total_tokens > 0 &&
            total_tokens <= max_decode_like_rows;
        if (!decode_like)
            return false;
        if (!hasDecodeReplicatedDenseWeightSource())
        {
            throw std::runtime_error(
                "[ParticipantGraphCore] Replicated dense decode is configured but its layer weight bindings are missing: " +
                describeDecodeReplicatedDenseBindingState());
        }
        return true;
    }

    bool ParticipantGraphCore::denseDecodeMirroredEmbeddingActiveForTokens(int total_tokens) const
    {
        const int max_decode_like_rows = retainsMTPGraphCapacity(config_.mtp)
                                             ? std::max(1, resolveMTPMaxTargetQueryRows(config_.mtp))
                                             : 1;
        return config_.dense_tp_enabled &&
               config_.dense_tp_decode_mirrored_embedding &&
               forwardPhaseAllowsDecodeTopology() &&
               total_tokens > 0 &&
               total_tokens <= max_decode_like_rows &&
               hasDecodeMirroredEmbeddingWeightSource();
    }

    bool ParticipantGraphCore::replicatedAttentionStateActiveForTokens(int total_tokens) const
    {
        const int max_decode_like_rows = retainsMTPGraphCapacity(config_.mtp)
                                             ? std::max(1, resolveMTPMaxTargetQueryRows(config_.mtp))
                                             : 1;
        const bool decode_like =
            config_.dense_tp_enabled &&
            config_.dense_tp_decode_replicated &&
            forwardPhaseAllowsDecodeTopology() &&
            total_tokens > 0 &&
            total_tokens <= max_decode_like_rows;
        if (!decode_like)
            return false;
        if (!hasDecodeReplicatedDenseWeightSource())
        {
            throw std::runtime_error(
                "[ParticipantGraphCore] Replicated attention-state decode is configured but dense decode layer bindings are missing: " +
                describeDecodeReplicatedDenseBindingState());
        }
        return true;
    }

    bool ParticipantGraphCore::forwardPhaseAllowsDecodeTopology() const noexcept
    {
        return !forward_execution_phase_.has_value() ||
               *forward_execution_phase_ == ForwardExecutionPhase::Decode;
    }

    bool ParticipantGraphCore::denseTPAllreduceEnabledForCurrentGraph() const
    {
        return !useDecodeReplicatedDenseWeights() &&
               !useReplicatedMTPSidecarDenseWeights();
    }

    bool ParticipantGraphCore::attentionTPAllreduceEnabledForCurrentGraph() const
    {
        return !useReplicatedAttentionStateWeights() &&
               !useReplicatedMTPSidecarDenseWeights();
    }

    bool ParticipantGraphCore::useColumnParallelLMHeadForGraph(
        TensorBase *logits_local) const
    {
        if (!config_.lm_head_column_parallel || logits_local == nullptr)
            return false;
        if (config_.verifier_head_column_parallel)
            return true;
        if (useMirroredMTPHeadWeights())
            return false;
        return !useDecodeReplicatedDenseWeights();
    }

    bool ParticipantGraphCore::needsPhaseSplitPrefillKVCacheHandoff(
        int total_tokens,
        IKVCache *kv_cache,
        DeviceId device) const
    {
        if (!kv_cache || (!device.is_gpu() && !device.is_cpu()))
            return false;
        if (!config_.dense_tp_enabled ||
            !config_.dense_tp_decode_replicated ||
            !hasDecodeReplicatedDenseWeightSource() ||
            !config_.qkv_column_parallel)
        {
            return false;
        }
        if (mtp_kv_cache_only_graph_active_ &&
            useReplicatedMTPSidecarDenseWeights())
        {
            return false;
        }
        if (!mtp_kv_cache_only_graph_active_ &&
            (useReplicatedAttentionStateWeights() || useDecodeReplicatedDenseWeights()))
            return false;
        if (total_tokens <= 0)
            return false;
        if (config_.n_kv_heads <= 0 ||
            config_.head_dim <= 0 ||
            config_.local_n_kv_heads <= 0 ||
            config_.local_n_kv_heads >= config_.n_kv_heads)
        {
            return false;
        }
        return !kv_cache->is_sharded();
    }

    // =========================================================================
    // Construction-Only RAII Scopes
    // =========================================================================

    ParticipantGraphCore::DecodeReplicatedDenseScope::DecodeReplicatedDenseScope(
        ParticipantGraphCore &owner,
        int total_tokens,
        bool force_replicated_dense)
        : owner_(owner),
          previous_(owner.decode_replicated_dense_graph_active_),
          previous_mtp_dense_(owner.mtp_replicated_dense_graph_active_),
          previous_attention_(owner.replicated_attention_state_graph_active_),
          previous_embedding_(owner.decode_mirrored_embedding_graph_active_),
          previous_mtp_head_(owner.mtp_mirrored_lm_head_graph_active_)
    {
        if (force_replicated_dense &&
            !owner_.hasDecodeReplicatedDenseWeightSource())
        {
            throw std::runtime_error(
                "[ParticipantGraphCore] Replicated MTP sidecar is configured but its dense/shared weight bindings are missing: " +
                owner_.describeDecodeReplicatedDenseBindingState());
        }

        owner_.decode_replicated_dense_graph_active_ =
            owner_.denseDecodeReplicatedActiveForTokens(total_tokens);
        owner_.mtp_replicated_dense_graph_active_ = force_replicated_dense;
        owner_.decode_mirrored_embedding_graph_active_ =
            owner_.denseDecodeMirroredEmbeddingActiveForTokens(total_tokens);
        owner_.replicated_attention_state_graph_active_ =
            force_replicated_dense ||
            owner_.replicatedAttentionStateActiveForTokens(total_tokens);
        owner_.mtp_mirrored_lm_head_graph_active_ =
            owner_.mirroredMTPHeadActiveForProjectedRows(total_tokens);
    }

    ParticipantGraphCore::DecodeReplicatedDenseScope::~DecodeReplicatedDenseScope()
    {
        owner_.decode_replicated_dense_graph_active_ = previous_;
        owner_.mtp_replicated_dense_graph_active_ = previous_mtp_dense_;
        owner_.replicated_attention_state_graph_active_ = previous_attention_;
        owner_.decode_mirrored_embedding_graph_active_ = previous_embedding_;
        owner_.mtp_mirrored_lm_head_graph_active_ = previous_mtp_head_;
    }

    ParticipantGraphCore::ForwardExecutionPhaseScope::ForwardExecutionPhaseScope(
        ParticipantGraphCore &owner,
        ForwardExecutionPhase phase)
        : owner_(owner),
          previous_(owner.forward_execution_phase_)
    {
        owner_.forward_execution_phase_ = phase;
    }

    ParticipantGraphCore::ForwardExecutionPhaseScope::~ForwardExecutionPhaseScope()
    {
        owner_.forward_execution_phase_ = previous_;
    }

    ParticipantGraphCore::PrefillCollectiveRowsScope::PrefillCollectiveRowsScope(
        ParticipantGraphCore &owner, const ForwardInput &input)
        : owner_(owner), previous_(owner.prefill_collective_rows_)
    {
        std::optional<DeviceRowRange> rows;
        if (input.device_prefill_chunk || input.serving_piece_rows_device)
        {
            const auto *const owner = prefillRowsOwner(input);
            if (!owner)
                throw std::invalid_argument("Native prefill collective has no authenticated chunk materializer");
            rows = DeviceRowRange::deviceCounted(input.seq_len, owner);
        }
        owner_.prefill_collective_rows_ = rows;
    }

    ParticipantGraphCore::PrefillCollectiveRowsScope::~PrefillCollectiveRowsScope()
    {
        owner_.prefill_collective_rows_ = previous_;
    }

    std::optional<DeviceRowRange> ParticipantGraphCore::prefillCollectiveRows(DeviceId device, int rows) const
    {
        if (!device.is_gpu() || !prefill_collective_rows_)
            return std::nullopt;
        if (prefill_collective_rows_->capacity() != rows)
            throw std::logic_error("Native prefill collective changed its materializer-owned row capacity");
        return prefill_collective_rows_;
    }

    bool ParticipantGraphCore::prefillPublishesQ8(DeviceId device, int rows, int batch_size, int width,
                                                  const TensorBase *activation, const TensorBase *next_weights) const
    {
        // The rows of one prompt, or one row of each of several serving requests. The rows of an MTP verifier have a
        // device count, which the producers do not read.
        const bool complete_rows = config_.servingDecodeRows() || (batch_size == 1 && !config_.usesMTPGroupedDecodeEquivalentRows());
        return device.is_cuda() && rows > 1 && complete_rows && width > 0 && width % 32 == 0 && !config_.usesResidualTrunk() &&
               activation && activation->native_type() == TensorType::FP32 && next_weights &&
               native_quantised_formats::forQuantType(tensorTypeName(next_weights->native_type())) != nullptr;
    }

    void ParticipantGraphCore::narrowPrefillCollectiveRows(const std::int32_t *count)
    {
        if (!count || !prefill_collective_rows_)
            throw std::logic_error("Narrowed prefill rows require a materialized chunk and a device count");
        prefill_collective_rows_ = DeviceRowRange::deviceCounted(prefill_collective_rows_->capacity(), count);
    }

    ParticipantGraphCore::MirroredMTPHeadScope::MirroredMTPHeadScope(
        ParticipantGraphCore &owner,
        bool active)
        : owner_(owner),
          previous_(owner.mtp_mirrored_lm_head_graph_active_)
    {
        owner_.mtp_mirrored_lm_head_graph_active_ = active;
    }

    ParticipantGraphCore::MirroredMTPHeadScope::~MirroredMTPHeadScope()
    {
        owner_.mtp_mirrored_lm_head_graph_active_ = previous_;
    }

    ParticipantGraphCore::MTPKVCacheOnlyScope::MTPKVCacheOnlyScope(
        ParticipantGraphCore &owner,
        bool active)
        : owner_(owner),
          previous_(owner.mtp_kv_cache_only_graph_active_)
    {
        owner_.mtp_kv_cache_only_graph_active_ = active;
    }

    ParticipantGraphCore::MTPKVCacheOnlyScope::~MTPKVCacheOnlyScope()
    {
        owner_.mtp_kv_cache_only_graph_active_ = previous_;
    }

    // =========================================================================
    // Row Authority Helpers
    // =========================================================================

    const ForwardInput &ParticipantGraphCore::modelForwardInput() const
    {
        if (!forward_input_construction_)
            throw std::logic_error("Model graph extension requires an active ForwardInput construction scope");
        return *forward_input_construction_;
    }

    StageRows ParticipantGraphCore::modelExtensionRows(int capacity, DeviceId device) const
    {
        StageRows rows{capacity, std::nullopt};
        if (!forward_input_construction_)
            return rows;
        const auto &input = *forward_input_construction_;
        // A serving step has no padding: it is one exact prompt chunk, or one row per request.
        const bool serving = !input.servingSeats().empty() || input.paged_body != nullptr;
        if (input.batch_size != 1 && !serving)
            throw std::invalid_argument("Model extension requires explicit per-request row views for a padded request batch");
        if (capacity != input.seq_len * input.batch_size)
            throw std::invalid_argument("Model primitive rows do not match their complete forward invocation");
        if (serving)
        {
            if (device.is_gpu() && input.paged_body && input.paged_body->binding().piece && input.sequence_lengths_device)
                rows.liveRows = NativeIntInput{device, input.sequence_lengths_device, 1};
            return rows;
        }
        const int32_t *count = nullptr;
        if (device.is_gpu())
        {
            if (auto prefix = prefillCollectiveRows(device, capacity))
                count = prefix->countOwner();
            else if (!config_.live_mtp_request_batch_condition &&
                     (input.execution_phase == ForwardExecutionPhase::Prefill || config_.grouped_mtp_verifier))
                count = input.sequence_lengths_device;
        }
        else if (input.sequence_lengths)
        {
            if (input.sequence_lengths->size() != 1)
                throw std::invalid_argument("Model CPU row count must name the exact request slot");
            count = input.sequence_lengths->data();
        }
        if (count)
            rows.liveRows = NativeIntInput{device, count, 1};
        return rows;
    }

    DeviceRowRange ParticipantGraphCore::singleRequestProjectionQueryRows(int capacity, DeviceId device) const
    {
        const auto &input = modelForwardInput();
        // Every row of a serving step is live except a counted prompt piece whose live row count is device-resident.
        if (!input.servingSeats().empty() || input.paged_body != nullptr)
        {
            const int rows = modelExtensionRows(input.seq_len * input.batch_size, device).capacity;
            if (device.is_gpu() && input.paged_body && input.paged_body->binding().piece && input.sequence_lengths_device)
                return DeviceRowRange::deviceCounted(rows, input.sequence_lengths_device);
            return DeviceRowRange::fullyActive(rows);
        }
        if (capacity <= 0 || input.seq_len != capacity || input.batch_size != 1 || input.device != device ||
            (input.execution_phase != ForwardExecutionPhase::Prefill && input.execution_phase != ForwardExecutionPhase::Decode) ||
            (input.execution_role != ForwardExecutionRole::MainInference &&
             input.execution_role != ForwardExecutionRole::GroupedMTPVerifier &&
             input.execution_role != ForwardExecutionRole::MTPCondition))
            throw std::invalid_argument("Counted projection requires its exact single-request forward query geometry and role");
        const auto primitives = modelExtensionRows(capacity, device);
        const NativeIntInput *native = primitives.liveRows
                                           ? std::get_if<NativeIntInput>(&primitives.liveRows->value)
                                           : nullptr;
        if (primitives.liveRows && (!native || native->owner != device || !native->data || native->capacity != 1))
            throw std::invalid_argument("Counted projection lost its original primitive query-count authority");
        if (input.graph_submission_intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration)
            return native ? DeviceRowRange::deviceCounted(capacity, native->data) : DeviceRowRange::fullyActive(capacity);
        if (!executableForwardSubmissionIntent(input.graph_submission_intent))
            throw std::invalid_argument("Counted projection has an unknown construction intent");
        if (input.device_request_query)
        {
            requireDeviceRequestQueryOwnsInput(input);
            if (!native || native->data != input.device_request_query->lengths())
                throw std::invalid_argument("Counted projection lost the original request query count");
            return DeviceRowRange::deviceCounted(capacity, native->data);
        }
        if (auto query = prefillCollectiveRows(device, capacity))
        {
            if (input.execution_phase != ForwardExecutionPhase::Prefill ||
                input.execution_role != ForwardExecutionRole::MainInference ||
                !native || query->countOwner() != native->data ||
                query->countOwner() != prefillRowsOwner(input))
                throw std::invalid_argument("Counted projection has a foreign native prefill query authority");
            return *query;
        }
        if (input.device_prefill_chunk || input.serving_piece_rows_device)
            throw std::invalid_argument("Counted projection is missing its authenticated native prefill scope");
        if (device.is_cpu())
        {
            if (input.sequence_lengths_device ||
                (input.real_seq_len != 0 && input.real_seq_len != capacity) ||
                (input.bucket_seq_len != 0 && input.bucket_seq_len != capacity) ||
                (input.sequence_lengths && (input.sequence_lengths->size() != 1 || (*input.sequence_lengths)[0] != capacity)))
                throw std::invalid_argument("Counted CPU projection requires exact compact host query rows");
            return native ? DeviceRowRange::deviceCounted(capacity, native->data) : DeviceRowRange::fullyActive(capacity);
        }
        if (device.is_gpu() && input.execution_phase == ForwardExecutionPhase::Decode &&
            input.execution_role == ForwardExecutionRole::GroupedMTPVerifier)
        {
            if (!config_.grouped_mtp_verifier || !config_.usesMTPGroupedDecodeEquivalentRows() ||
                !native || native->data != input.sequence_lengths_device)
                throw std::invalid_argument("Counted projection requires its frozen grouped verifier and original query count");
            return DeviceRowRange::deviceCounted(capacity, native->data);
        }
        if (device.is_gpu() && input.execution_phase == ForwardExecutionPhase::Decode && capacity == 1 &&
            (input.execution_role == ForwardExecutionRole::MainInference || input.execution_role == ForwardExecutionRole::MTPCondition) && !native)
            return DeviceRowRange::fullyActive(1);
        throw std::invalid_argument("Counted projection has no authenticated ordinary query or grouped verifier authority");
    }

    std::optional<DeviceRowRange> ParticipantGraphCore::projectionVerifierRows(
        DeviceId device, int seq_len, int batch_size, const int32_t *lengths) const
    {
        if (!device.is_gpu() || seq_len <= 1 || batch_size != 1 || !lengths ||
            !config_.usesMTPGroupedDecodeEquivalentRows())
            return std::nullopt;
        return DeviceRowRange::deviceCounted(seq_len, lengths);
    }

    // =========================================================================
    // Layer / Model Weight Lookup
    // =========================================================================

    LayerWeightBindings ParticipantGraphCore::layerWeightBindingsForGraph(int layer_idx) const
    {
        const auto *recipe = preparedForwardRecipe();
        const auto &primary = recipe ? *recipe->primary : weight_bindings_;
        const auto &replicated = recipe ? *recipe->replicated_dense : decode_replicated_dense_weight_bindings_;
        LayerWeightBindings bindings;
        if (primary.get_layer_weights)
            bindings = primary.get_layer_weights(layer_idx);

        if (useReplicatedAttentionStateWeights() &&
            replicated.get_layer_weights)
        {
            bindings = mergeReplicatedAttentionBindings(
                bindings,
                replicated.get_layer_weights(layer_idx));
        }

        if ((useDecodeReplicatedDenseWeights() ||
             useReplicatedMTPSidecarDenseWeights()) &&
            replicated.get_layer_weights)
        {
            bindings = mergeDenseDecodeBindings(
                bindings,
                replicated.get_layer_weights(layer_idx));
        }

        return bindings;
    }

    LayerWeights ParticipantGraphCore::layerWeightsForGraph(int layer_idx) const
    {
        const auto *recipe = preparedForwardRecipe();
        const auto &primary = recipe ? *recipe->primary : weight_bindings_;
        const auto &legacy = recipe ? *recipe->legacy : weights_;
        if (primary.get_layer_weights)
            return toLegacyLayerWeights(layerWeightBindingsForGraph(layer_idx));
        if (legacy.get_layer_weights)
            return legacy.get_layer_weights(layer_idx);
        return {};
    }

    TensorBase *ParticipantGraphCore::modelEmbeddingTable() const
    {
        if (useFullVocabEmbeddingForCurrentGraph())
        {
            TensorBase *decode_bound = legacyTensor(decode_replicated_dense_weight_bindings_.embedding_table);
            if (decode_bound)
                return decode_bound;
            throw std::runtime_error(
                "[ParticipantGraphCore] Full-vocab decode embedding was requested but no replicated embedding binding is available");
        }
        TensorBase *bound = legacyTensor(weight_bindings_.embedding_table);
        return bound ? bound : weights_.embedding_table;
    }

    TensorBase *ParticipantGraphCore::modelFinalNorm() const
    {
        if (useDecodeReplicatedDenseWeights() || useMirroredMTPHeadWeights())
        {
            if (!decode_replicated_dense_weight_bindings_.final_norm)
            {
                throw std::runtime_error(
                    useMirroredMTPHeadWeights()
                        ? "[ParticipantGraphCore] Mirrored MTP head was requested but no replicated final_norm binding is available"
                        : "[ParticipantGraphCore] Replicated dense decode was requested but no replicated final_norm binding is available");
            }
            TensorBase *decode_bound =
                legacyTensor(decode_replicated_dense_weight_bindings_.final_norm);
            if (decode_bound)
                return decode_bound;
            throw std::runtime_error(
                useMirroredMTPHeadWeights()
                    ? "[ParticipantGraphCore] Mirrored MTP head final_norm binding has no tensor"
                    : "[ParticipantGraphCore] Replicated dense decode final_norm binding has no tensor");
        }
        TensorBase *bound = legacyTensor(weight_bindings_.final_norm);
        return bound ? bound : weights_.final_norm;
    }

    TensorBase *ParticipantGraphCore::modelLMHead() const
    {
        if (useDecodeReplicatedDenseWeights() || useMirroredMTPHeadWeights())
        {
            if (useMirroredMTPHeadWeights() && !hasMirroredMTPHeadWeightSource())
            {
                throw std::runtime_error(
                    "[ParticipantGraphCore] Mirrored MTP head was requested but replicated model terminal input/lm_head bindings are missing: " +
                    describeDecodeReplicatedDenseBindingState());
            }
            TensorBase *decode_bound = legacyTensor(decode_replicated_dense_weight_bindings_.lm_head);
            if (decode_bound)
                return decode_bound;
            throw std::runtime_error(
                "[ParticipantGraphCore] Replicated dense decode was requested but no replicated LM head binding is available");
        }
        TensorBase *bound = legacyTensor(weight_bindings_.lm_head);
        return bound ? bound : weights_.lm_head;
    }

    TensorBase *ParticipantGraphCore::modelLMHeadForGraph(bool column_parallel) const
    {
        if (column_parallel)
        {
            TensorBase *bound = legacyTensor(weight_bindings_.lm_head);
            if (bound)
                return bound;
            return weights_.lm_head;
        }
        return modelLMHead();
    }

    const WeightBinding *ParticipantGraphCore::modelEmbeddingBinding() const
    {
        if (useFullVocabEmbeddingForCurrentGraph())
        {
            if (!decode_replicated_dense_weight_bindings_.embedding_table)
                throw std::runtime_error(
                    "[ParticipantGraphCore] Full-vocab decode embedding was requested but no replicated embedding binding is available");
            return decode_replicated_dense_weight_bindings_.embedding_table;
        }
        return weight_bindings_.embedding_table;
    }

    const WeightBinding *ParticipantGraphCore::modelFinalNormBinding() const
    {
        if (useDecodeReplicatedDenseWeights() || useMirroredMTPHeadWeights())
        {
            if (!decode_replicated_dense_weight_bindings_.final_norm)
                throw std::runtime_error(
                    useMirroredMTPHeadWeights()
                        ? "[ParticipantGraphCore] Mirrored MTP head was requested but no replicated final_norm binding is available"
                        : "[ParticipantGraphCore] Replicated dense decode was requested but no replicated final_norm binding is available");
            return decode_replicated_dense_weight_bindings_.final_norm;
        }
        return weight_bindings_.final_norm;
    }

    const WeightBinding *ParticipantGraphCore::modelLMHeadBinding() const
    {
        if (useDecodeReplicatedDenseWeights() || useMirroredMTPHeadWeights())
        {
            if (!decode_replicated_dense_weight_bindings_.lm_head)
                throw std::runtime_error(
                    useMirroredMTPHeadWeights()
                        ? "[ParticipantGraphCore] Mirrored MTP head was requested but no replicated LM head binding is available"
                        : "[ParticipantGraphCore] Replicated dense decode was requested but no replicated LM head binding is available");
            return decode_replicated_dense_weight_bindings_.lm_head;
        }
        return weight_bindings_.lm_head;
    }

    const WeightBinding *ParticipantGraphCore::modelLMHeadBindingForGraph(
        bool column_parallel) const
    {
        if (column_parallel)
            return weight_bindings_.lm_head;
        return modelLMHeadBinding();
    }

    std::optional<PreparedWeightRef> ParticipantGraphCore::preparedRefForGraphWeight(
        const WeightBinding *binding,
        DeviceId device) const
    {
        if (binding && prepared_weight_store_)
        {
            PreparedWeightKind expected_kind = PreparedWeightKind::None;
            if (binding->identity.role == WeightRole::Embedding)
                expected_kind = PreparedWeightKind::PreparedEmbedding;
            else if (device.is_cuda())
                expected_kind = PreparedWeightKind::CudaInt8PackedGemm;
            else if (device.is_rocm())
                expected_kind = PreparedWeightKind::RocmInt8PackedGemm;
            else if (device.is_cpu())
                expected_kind = PreparedWeightKind::CpuPackedGemm;

            auto ref = prepared_weight_store_->preparedRefForBinding(
                binding->binding_id,
                device,
                expected_kind);
            if (ref.has_value())
                return ref;
        }
        return std::nullopt;
    }

    bool ParticipantGraphCore::hasActiveExpertMask(const std::vector<bool> &expert_mask) const
    {
        return std::any_of(expert_mask.begin(), expert_mask.end(), [](bool active)
                           { return active; });
    }

    std::string ParticipantGraphCore::describeMissingExpertGemmEngine(
        int num_experts,
        const std::vector<bool> &expert_mask,
        const std::vector<ITensorGemm *> &gate_gemm,
        const std::vector<ITensorGemm *> &up_gemm,
        const std::vector<ITensorGemm *> &down_gemm) const
    {
        for (int expert = 0; expert < num_experts; ++expert)
        {
            if (!expert_mask.empty())
            {
                if (expert >= static_cast<int>(expert_mask.size()))
                    return "expert=" + std::to_string(expert) + " role=mask";
                if (!expert_mask[expert])
                    continue;
            }

            if (expert >= static_cast<int>(gate_gemm.size()) || gate_gemm[expert] == nullptr)
                return "expert=" + std::to_string(expert) + " role=gate";
            if (expert >= static_cast<int>(up_gemm.size()) || up_gemm[expert] == nullptr)
                return "expert=" + std::to_string(expert) + " role=up";
            if (expert >= static_cast<int>(down_gemm.size()) || down_gemm[expert] == nullptr)
                return "expert=" + std::to_string(expert) + " role=down";
        }
        return "unknown missing expert engine";
    }

    void ParticipantGraphCore::failMissingGpuExpertGemmEngines(
        DeviceId device,
        int layer_idx,
        const std::string &reason) const
    {
        const std::string message = "[ParticipantGraphCore] Missing GPU expert GEMM engines for layer " +
                                    std::to_string(layer_idx) + " on " + device.to_string() + ": " + reason;
        LOG_ERROR(message);
        throw std::runtime_error(message);
    }

    // =========================================================================
    // Arena Binding, Position IDs, TensorContext & Resolver Config
    // =========================================================================

    void ParticipantGraphCore::setArena(BufferArena *arena)
    {
        arena_ = arena;

        if (!arena_)
            return;

        auto toBase = [](ITensor *t) -> TensorBase *
        { return t ? dynamic_cast<TensorBase *>(t) : nullptr; };

        auto &lb = buffers_.layer_buffers;
        lb.residual = toBase(arena_->getTensor(BufferId::RESIDUAL));
        lb.normalized = toBase(arena_->getTensor(BufferId::NORMALIZED));
        lb.Q = toBase(arena_->getTensor(BufferId::Q_PROJ));
        lb.K = toBase(arena_->getTensor(BufferId::K_PROJ));
        lb.V = toBase(arena_->getTensor(BufferId::V_PROJ));
        lb.K_full_prefill = toBase(arena_->getTensor(BufferId::K_FULL_PREFILL));
        lb.V_full_prefill = toBase(arena_->getTensor(BufferId::V_FULL_PREFILL));
        lb.attn_output = toBase(arena_->getTensor(BufferId::ATTN_OUTPUT));
        lb.attn_proj = toBase(arena_->getTensor(BufferId::ATTN_PROJ));
        lb.workspace_scores = toBase(arena_->getTensor(BufferId::ATTN_SCORES_WORKSPACE));
        lb.workspace_context = toBase(arena_->getTensor(BufferId::ATTN_CONTEXT_WORKSPACE));
        lb.gate = toBase(arena_->getTensor(BufferId::GATE_PROJ));
        lb.up = toBase(arena_->getTensor(BufferId::UP_PROJ));
        lb.ffn_output = toBase(arena_->getTensor(BufferId::FFN_OUTPUT));

        lb.Q_rope = toBase(arena_->getTensor(BufferId::Q_ROPE));
        lb.K_rope = toBase(arena_->getTensor(BufferId::K_ROPE));
        lb.V_dequant = toBase(arena_->getTensor(BufferId::V_DEQUANT));

        buffers_.current_hidden = toBase(arena_->getTensor(BufferId::HIDDEN_STATE));
        buffers_.logits = toBase(arena_->getTensor(BufferId::LOGITS));
        buffers_.logits_local = toBase(arena_->getTensor(BufferId::LOGITS_LOCAL));

        lb.current_hidden = buffers_.current_hidden;
        if (auto *scratch_row = toBase(arena_->getTensor(BufferId::LM_HEAD_INPUT_ROW)))
            lb.extensions[BufferId::LM_HEAD_INPUT_ROW] = scratch_row;
        if (auto *scratch_rows = toBase(arena_->getTensor(BufferId::LM_HEAD_INPUT_ROWS)))
            lb.extensions[BufferId::LM_HEAD_INPUT_ROWS] = scratch_rows;

        LOG_DEBUG("[ParticipantGraphCore] Arena bound: "
                  << "residual=" << lb.residual
                  << " Q=" << lb.Q
                  << " gate=" << lb.gate
                  << " current_hidden=" << buffers_.current_hidden
                  << " logits=" << buffers_.logits);
    }

    std::vector<int> ParticipantGraphCore::buildPositionIds(int seq_len, int batch_size, int offset)
    {
        std::vector<int> pos_ids(batch_size * seq_len);
        for (int b = 0; b < batch_size; ++b)
        {
            for (int s = 0; s < seq_len; ++s)
                pos_ids[b * seq_len + s] = offset + s;
        }
        return pos_ids;
    }

    TensorContext ParticipantGraphCore::buildTensorContext() const
    {
        TensorContext tensors;

        tensors.buffers["hidden"] = buffers_.current_hidden;
        tensors.buffers["normalized"] = buffers_.layer_buffers.normalized;
        tensors.buffers["Q"] = buffers_.layer_buffers.Q;
        tensors.buffers["K"] = buffers_.layer_buffers.K;
        tensors.buffers["V"] = buffers_.layer_buffers.V;
        tensors.buffers["attn_output"] = buffers_.layer_buffers.attn_output;
        tensors.buffers["attn_proj"] = buffers_.layer_buffers.attn_proj;
        tensors.buffers["gate"] = buffers_.layer_buffers.gate;
        tensors.buffers["up"] = buffers_.layer_buffers.up;
        tensors.buffers["logits"] = buffers_.logits;
        tensors.buffers["logits_local"] = buffers_.logits_local;

        tensors.model_weights["embedding_table"] = modelEmbeddingTable();
        tensors.model_weights["final_norm"] = config_.usesResidualTrunk() ? nullptr : modelFinalNorm();
        tensors.model_weights["lm_head"] = modelLMHead();
        tensors.model_weight_bindings["embedding_table"] = modelEmbeddingBinding();
        tensors.model_weight_bindings["final_norm"] = config_.usesResidualTrunk() ? nullptr : modelFinalNormBinding();
        tensors.model_weight_bindings["lm_head"] = modelLMHeadBinding();

        tensors.get_layer_weight = [this](int layer_idx, const std::string &name) -> TensorBase *
        {
            if (!hasLayerWeightSource())
                return nullptr;

            LayerWeights layer = layerWeightsForGraph(layer_idx);
            if (name == "wq") return layer.wq;
            if (name == "wk") return layer.wk;
            if (name == "wv") return layer.wv;
            if (name == "wo") return layer.wo;
            if (name == "attn_norm") return layer.attn_norm;
            if (name == "q_bias") return layer.q_bias;
            if (name == "k_bias") return layer.k_bias;
            if (name == "v_bias") return layer.v_bias;
            if (name == "q_norm") return layer.q_norm;
            if (name == "k_norm") return layer.k_norm;
            if (name == "attn_qkv") return layer.attn_qkv;
            if (name == "attn_gate") return layer.attn_gate;
            if (name == "ssm_alpha") return layer.ssm_alpha;
            if (name == "ssm_beta") return layer.ssm_beta;
            if (name == "ssm_conv1d") return layer.ssm_conv1d;
            if (name == "ssm_dt_bias") return layer.ssm_dt_bias;
            if (name == "ssm_a") return layer.ssm_a;
            if (name == "ssm_norm") return layer.ssm_norm;
            if (name == "ssm_out") return layer.ssm_out;
            if (name == "gate_proj") return layer.gate_proj;
            if (name == "up_proj") return layer.up_proj;
            if (name == "down_proj") return layer.down_proj;
            if (name == "ffn_norm") return layer.ffn_norm;
            if (name == "moe_gate") return layer.moe_gate;
            if (name == "moe_gate_exps") return layer.moe_gate_exps;
            if (name == "moe_up_exps") return layer.moe_up_exps;
            if (name == "moe_down_exps") return layer.moe_down_exps;
            if (name == "shared_expert_gate") return layer.shared_expert_gate;
            if (name == "shared_expert_up") return layer.shared_expert_up;
            if (name == "shared_expert_down") return layer.shared_expert_down;
            if (name == "shared_expert_gate_inp") return layer.shared_expert_gate_inp;

            LOG_WARN("[TensorContext] Unknown layer weight: " << name);
            return nullptr;
        };
        tensors.get_layer_weight_binding = [this](int layer_idx, const std::string &name) -> const WeightBinding *
        {
            LayerWeightBindings layer = layerWeightBindingsForGraph(layer_idx);
            if (name == "wq") return layer.wq;
            if (name == "wk") return layer.wk;
            if (name == "wv") return layer.wv;
            if (name == "wo") return layer.wo;
            if (name == "attn_norm") return layer.attn_norm;
            if (name == "q_bias") return layer.q_bias;
            if (name == "k_bias") return layer.k_bias;
            if (name == "v_bias") return layer.v_bias;
            if (name == "q_norm") return layer.q_norm;
            if (name == "k_norm") return layer.k_norm;
            if (name == "attn_qkv") return layer.attn_qkv;
            if (name == "attn_gate") return layer.attn_gate;
            if (name == "ssm_alpha") return layer.ssm_alpha;
            if (name == "ssm_beta") return layer.ssm_beta;
            if (name == "ssm_conv1d") return layer.ssm_conv1d;
            if (name == "ssm_dt_bias") return layer.ssm_dt_bias;
            if (name == "ssm_a") return layer.ssm_a;
            if (name == "ssm_norm") return layer.ssm_norm;
            if (name == "ssm_out") return layer.ssm_out;
            if (name == "gate_proj") return layer.gate_proj;
            if (name == "up_proj") return layer.up_proj;
            if (name == "down_proj") return layer.down_proj;
            if (name == "ffn_norm") return layer.ffn_norm;
            if (name == "moe_gate") return layer.moe_gate;
            if (name == "moe_gate_exps") return layer.moe_gate_exps;
            if (name == "moe_up_exps") return layer.moe_up_exps;
            if (name == "moe_down_exps") return layer.moe_down_exps;
            if (name == "shared_expert_gate") return layer.shared_expert_gate;
            if (name == "shared_expert_up") return layer.shared_expert_up;
            if (name == "shared_expert_down") return layer.shared_expert_down;
            if (name == "shared_expert_gate_inp") return layer.shared_expert_gate_inp;
            return nullptr;
        };

        return tensors;
    }

    GraphResolverConfig ParticipantGraphCore::getResolverConfig(int seq_len) const
    {
        GraphResolverConfig config;

        if (mpi_ctx_)
        {
            config.world_size = mpi_ctx_->world_size();
            config.rank = mpi_ctx_->rank();
            config.mpi_ctx = mpi_ctx_.get();
        }

        config.seq_len = seq_len;
        config.batch_size = 1;
        config.default_device = config_.default_device;

        config.n_layers = config_.n_layers;
        config.d_model = config_.d_model;
        config.n_heads = config_.n_heads;
        config.n_kv_heads = config_.n_kv_heads;
        config.head_dim = config_.head_dim;
        config.d_ff = config_.d_ff;
        config.vocab_size = config_.vocab_size;
        config.rms_norm_eps = config_.rms_norm_eps;
        config.rope_theta = config_.rope_theta;

        config.kv_cache_scale_k = config_.kv_cache_scale_k;
        config.kv_cache_scale_v = config_.kv_cache_scale_v;

        const bool reserve_full_dense_decode_buffers = config_.dense_tp_decode_replicated;
        const bool reserve_full_mtp_head_buffers = mirroredMTPHeadConfigured();

        config.local_n_heads = config_.qkv_column_parallel && !reserve_full_dense_decode_buffers
                                   ? config_.local_n_heads
                                   : config_.n_heads;
        config.local_n_kv_heads = config_.qkv_column_parallel && !reserve_full_dense_decode_buffers
                                      ? config_.local_n_kv_heads
                                      : config_.n_kv_heads;

        if (config.local_n_heads <= 0)
            config.local_n_heads = config_.n_heads;
        if (config.local_n_kv_heads <= 0)
            config.local_n_kv_heads = config_.n_kv_heads;

        config.local_d_ff = config_.ffn_column_parallel && !reserve_full_dense_decode_buffers
                                ? config_.d_ff_local
                                : config_.d_ff;
        if (config.local_d_ff <= 0)
            config.local_d_ff = config_.d_ff;

        config.local_vocab = config_.lm_head_column_parallel && !reserve_full_dense_decode_buffers
                                 ? config_.vocab_local
                                 : config_.vocab_size;
        if (config.local_vocab <= 0)
            config.local_vocab = config_.vocab_size;

        const int mtp_storage_target_rows = std::max(1, resolveMTPRetainedTargetQueryRows(config_.mtp));
        config.custom_formulas["mtp_target_query_rows"] =
            static_cast<size_t>(mtp_storage_target_rows);
        config.custom_formulas["terminal_logit_row_capacity"] = static_cast<size_t>(
            std::max(std::max(1, config_.max_request_count), mtp_storage_target_rows));
        config.custom_formulas["mtp_kv_prefill_rows"] =
            static_cast<size_t>(std::max(
                std::max(1, seq_len),
                mtp_storage_target_rows));

        const bool reserve_full_mtp_sidecar_buffers =
            config_.mtpUsesReplicatedDenseSidecarBinding();
        const int mtp_n_heads =
            reserve_full_mtp_sidecar_buffers
                ? config_.n_heads
                : config.local_n_heads;
        const int mtp_n_kv_heads =
            reserve_full_mtp_sidecar_buffers
                ? config_.n_kv_heads
                : config.local_n_kv_heads;
        const int mtp_d_ff =
            reserve_full_mtp_sidecar_buffers
                ? config_.d_ff
                : config.local_d_ff;
        config.custom_formulas["mtp_q_dim"] =
            static_cast<size_t>(mtp_n_heads) *
            static_cast<size_t>(config_.head_dim);
        config.custom_formulas["mtp_kv_dim"] =
            static_cast<size_t>(mtp_n_kv_heads) *
            static_cast<size_t>(config_.head_dim);
        config.custom_formulas["mtp_d_ff"] =
            static_cast<size_t>(mtp_d_ff);
        config.custom_formulas["mtp_vocab"] =
            static_cast<size_t>(reserve_full_mtp_head_buffers
                                    ? config_.vocab_size
                                    : config.local_vocab);

        const auto mtp_gather = MTPTerminalGatherGeometry::resolve(
            config_.mtpTerminalLogitsLayout(),
            static_cast<size_t>(mtp_storage_target_rows),
            static_cast<size_t>(config_.vocab_size));
        config.custom_formulas["mtp_gather_rows"] = mtp_gather.rows();
        config.custom_formulas["mtp_gather_vocab"] = mtp_gather.columns();

        LOG_DEBUG("[ParticipantGraphCore::getResolverConfig] Created config: "
                  << "seq_len=" << config.seq_len << ", "
                  << "local_n_heads=" << config.local_n_heads << " (n_heads=" << config_.n_heads << "), "
                  << "local_n_kv_heads=" << config.local_n_kv_heads << " (n_kv_heads=" << config_.n_kv_heads << "), "
                  << "local_d_ff=" << config.local_d_ff << " (d_ff=" << config_.d_ff << "), "
                  << "local_vocab=" << config.local_vocab << " (vocab_size=" << config_.vocab_size << ")");

        return config;
    }

} // namespace llaminar2
