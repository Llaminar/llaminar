/**
 * @file QwenGraphBase.cpp
 * @brief Implementation of shared Qwen-family graph builder infrastructure
 * @author David Sanftenberg
 * @date January 2026
 *
 * This file implements QwenGraphBase, the common base class for all
 * Qwen-family graph builders (Qwen2, Qwen3, Qwen3.5).
 * Contains shared infrastructure: forward graph construction, FFN,
 * embedding, LM head, TP/PP support, arena management.
 * Arena MTP target rows follow retained admission independently of execution policy.
 * Immutable source views are prepared once; every family retains fresh stages.
 * Enabled GPU setup diagnostics aggregate host graph-construction categories;
 * CPU inference construction is deliberately excluded from clock sampling.
 */

#include "QwenGraphBase.h"
#include "../TerminalInputWeights.h"
#include "../deepseek4/DeepSeekV4Config.h"
#include "../deepseek4/DeepSeekV4BufferLayout.h"
#include "../../execution/prefix_cache/ResidualRowGeometry.h"
#include "../../utils/Logger.h"
#include "../../utils/PerfStatsCollector.h"
#include "../../utils/DebugEnv.h"
#include "../../tensors/TensorSlice.h"
#include "../../tensors/Tensors.h"
#include "../../utils/MPIContext.h"
#include "../../utils/MPIStrategy.h"
#include "../../execution/local_execution/graph/GraphBuildUtils.h"
#include "../../execution/config/RuntimeConfig.h"
#include "../../loaders/PreparedWeightStore.h"
#include "../../collective/ILocalTPContext.h"
#include "../../collective/ITPContext.h"
#include "../../collective/ILocalPPContext.h"
#include "../../collective/ITPContext.h"
#include "../../collective/BackendRouter.h"
#include "../../execution/compute_stages/stages/TPAllreduceStage.h"
#include "../../execution/compute_stages/stages/NativeVocabularyAllGatherStage.h"
#include "../../execution/compute_stages/stages/ShardLocalArgmaxStage.h"
#include "../../execution/compute_stages/stages/LocalPPTransferStage.h"
#include "../../execution/compute_stages/stages/FusedResidualNormStage.h"
#include "../../execution/compute_stages/stages/QKNormStage.h"
#include "../../execution/moe/MoERebalanceController.h"
#include "../../execution/moe/MoERoutedExpertPlacementPlan.h"
#include "../../execution/moe/MoEIntermediateShardStaticGraphAdmission.h"
#include "../qwen4exp/Qwen4ExpConfig.h"
#include "../qwen4exp/Qwen4ExpRetainedM1HCFFNPolicy.h"
#include "../../execution/mtp/MTPSpecDecodeMetadata.h"
#include "../../execution/mtp/MTPTerminalGatherGeometry.h"
#include "../../kernels/IHybridKVCache.h"
#include "../../config/PipelineConfig.h"
#include "../../memory/BufferId.h" // Phase 2: contract BufferIds
#include <algorithm>
#include <chrono>
#include <chrono>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Accumulate cold GPU graph-construction host costs without stage logging.
         *
         * GPU graph construction is setup-only. CPU graphs can be rebuilt during
         * inference, so they deliberately never sample these clocks. Layer costs
         * are disjoint; remainder includes embedding, terminal wiring and other
         * host work. Nested manifest timings emitted by the FFN builder overlap
         * FFN time and must not be added to this summary.
         */
        class ColdForwardBuildTiming final
        {
            using Clock = std::chrono::steady_clock; ///< Host setup clock only.
        public:
            /** @brief Begin optional setup attribution.
             * @param device Original graph participant; CPU timing is disabled.
             */
            explicit ColdForwardBuildTiming(DeviceId device)
                : enabled_(device.is_gpu() && PerfStatsCollector::isDomainEnabled("forward_graph")), device_(device)
            { if (enabled_) started_ = Clock::now(); }

            /** @brief Start one host-only layer construction category.
             * @return Timer origin, or a default value when disabled.
             */
            auto begin() const { return enabled_ ? Clock::now() : Clock::time_point{}; }

            /** @brief Accumulate one disjoint category without allocation.
             * @param category Binding, attention, FFN or merge slot (0..3).
             * @param started Origin returned by begin().
             */
            void end(unsigned category, Clock::time_point started)
            {
                if (enabled_) {
                    elapsed_[category] += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-started).count();
                    ++samples_[category];
                }
            }

            /** @brief Emit one successful graph summary and bounded PerfStats categories.
             * @param nodes Actual constructed graph node count.
             */
            void finish(std::size_t nodes) const
            {
                if (!enabled_) return;
                const auto total = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-started_).count();
                const auto remainder = total-elapsed_[0]-elapsed_[1]-elapsed_[2]-elapsed_[3];
                const auto device = device_.to_string();
                constexpr const char *names[]{"layer_binding", "attention", "ffn", "merge", "remainder"};
                for (unsigned i=0;i<5;++i) {
                    PerfStatsCollector::recordTimingNs("forward_graph", "cold_graph_build_host", i<4 ? elapsed_[i] : remainder,
                        "setup", device, {{"phase", names[i]}});
                    if (i<4)
                        PerfStatsCollector::addCounter("forward_graph", "cold_graph_build_samples", samples_[i],
                            "setup", device, {{"phase", names[i]}});
                }
                LOG_INFO("[ColdForwardGraphBuild] complete device=" << device
                    << " nodes=" << nodes << " total_ms=" << total/1.0e6
                    << " binding_ms=" << elapsed_[0]/1.0e6 << " attention_ms=" << elapsed_[1]/1.0e6
                    << " ffn_ms=" << elapsed_[2]/1.0e6 << " merge_ms=" << elapsed_[3]/1.0e6
                    << " remainder_ms=" << remainder/1.0e6 << " layer_samples=" << samples_[0]
                    << " attention_samples=" << samples_[1] << " ffn_samples=" << samples_[2]
                    << " merge_samples=" << samples_[3]);
            }
        private:
            bool enabled_; ///< Existing enabled PerfStats path, restricted to GPU setup.
            DeviceId device_; ///< Exact original participant identity.
            Clock::time_point started_{}; ///< Whole graph setup origin.
            std::int64_t elapsed_[4]{}; ///< Disjoint scalar category totals.
            std::uint64_t samples_[4]{}; ///< Actual category invocation counts.
        };

        int embeddingVocabOffsetForDevice(const GraphConfig &config, DeviceId device)
        {
            if (!config.tp_config)
                return 0;

            // NodeTP uses one MPI rank per CPU socket, but DeviceId::cpu()
            // is a singleton.  Matching by device would always find rank 0's
            // assignment, so prefer the current rank's assignment when it owns
            // the requested device.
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

        BufferId logitsBufferId(bool column_parallel, bool all_positions)
        {
            if (all_positions)
            {
                return column_parallel ? BufferId::ALL_POSITION_LOGITS_LOCAL
                                       : BufferId::ALL_POSITION_LOGITS;
            }
            return column_parallel ? BufferId::LOGITS_LOCAL : BufferId::LOGITS;
        }

        BufferId gatheredLogitsBufferId(bool all_positions)
        {
            return all_positions ? BufferId::ALL_POSITION_LOGITS : BufferId::LOGITS;
        }

        /**
         * @brief Validate position ownership and select optional host rows.
         *
         * Graph builders must preserve the position representation declared by
         * ForwardInput. They may not manufacture host rows for a contiguous GPU
         * range: doing so records an asynchronous H2D copy whose mutable source
         * can race the next chunk. ExplicitRows accepts either host rows or
         * device-resident rows; ContiguousOffset accepts only a single request
         * represented by the scalar position_offset.
         *
         * @param input Forward invocation whose position contract is validated.
         * @param graph_name Graph path used to make fatal diagnostics actionable.
         * @return Host position rows, or null for device rows/contiguous offsets.
         * @throws std::runtime_error when the declared contract is inconsistent.
         */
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

        /**
         * @brief Describes the LM-head input shape and buffer contract.
         *
         * Normal decode/prefill passes the whole normalized activation tensor to
         * LMHeadStage and lets that stage read only the final row. Full
         * all-position verification projects every normalized row. The vLLM-style
         * compact verifier path is the middle ground: row-select first packs the
         * verifier rows into LM_HEAD_INPUT_ROWS, then LMHeadStage projects every
         * row of that compact scratch tensor.
         */
        struct LMHeadInputLayout
        {
            int seq_len = 1;
            BufferId input_buffer_id = BufferId::NORMALIZED;
            bool compute_all_positions = false;
            bool use_prefill_replay_row_offset = true;
            std::optional<DeviceRowRange> verifier_rows; ///< Only identity row layouts borrow the source count.
        };

        /**
         * @brief Resolve LMHeadStage shape/contract fields from the selected input tensor.
         *
         * Keeping this logic in one helper prevents the single-device, PP, and
         * schema-built graph paths from drifting as we add verifier modes.
         */
        LMHeadInputLayout describeLMHeadInputLayout(
            const GraphConfig &config,
            const ActivationBuffers &buffers,
            TensorBase *lm_head_input,
            int total_tokens,
            std::optional<DeviceRowRange> verifier_rows)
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
                // Compact rows already start at row 0, so replay row offsets
                // would be wrong and are intentionally disabled here.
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
                    config.live_mtp_request_batch_condition;
                /*
                 * A full-identity verifier bypasses the compact row-copy stage,
                 * but its normalized activation still begins at physical row
                 * zero. It must therefore retain the verifier's no-offset
                 * semantics rather than inheriting bucketed-prefill replay
                 * offsets merely because both use NORMALIZED.
                 */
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

        /**
         * @brief Decide whether compact verifier LM-head rows need decode-equivalent grouping.
         *
         * MTP verifier rows are publishable live-model state, so their LM-head
         * projection must be byte-identical to running each row through the
         * backend's normal M=1 decode projection.  Plain small-M GEMM may choose
         * a different reduction order and drift by a few ULPs, which is enough to
         * break the verifier contract.  The LMHeadStage decode-equivalent route
         * keeps the grouped API while selecting backend policies proven against
         * serial decode for the compact verifier window.
         */
        bool shouldForceDecodeEquivalentLMHeadVerifierPrefill(
            const GraphConfig &config,
            DeviceId device,
            const LMHeadInputLayout &layout)
        {
            return (device.is_cpu() || device.is_cuda() || device.is_rocm()) &&
                   layout.compute_all_positions &&
                   layout.seq_len > 1 &&
                   // DSpark's admitted exact target owns this arithmetic even
                   // when it borrows an ordinary target with MTP disabled.
                   (config.usesMTPGroupedDecodeEquivalentRows() ||
                    (device.is_cuda() && config.deepseek_v4_verifier));
        }

        /**
         * @brief Resolve and validate compact verifier source rows.
         *
         * The request-batched MTP verifier publishes a logical row plan that
         * may skip over non-target rows in a flattened verifier sequence. Older
         * single-request paths did not need to publish a plan because compact
         * rows were always the leading rows. Keeping that default here lets
         * existing tests and exact-shape graphs continue to behave the same,
         * while non-empty plans fail loudly if they do not match the graph
         * shape or the verifier activation tensor.
         */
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
                    LOG_ERROR("[QwenGraphBase] " << context
                                                 << " row plan length "
                                                 << selected_rows.size()
                                                 << " does not match row_count="
                                                 << row_count);
                    throw std::runtime_error("row-indexed all-position logits row plan length mismatch");
                }
            }

            for (int row : selected_rows)
            {
                if (row < 0 || row >= total_tokens)
                {
                    LOG_ERROR("[QwenGraphBase] " << context
                                                 << " row plan selected row "
                                                 << row
                                                 << " outside verifier token range 0.."
                                                 << (total_tokens - 1));
                    throw std::runtime_error("row-indexed all-position logits row plan out of range");
                }
            }
            return selected_rows;
        }

        /**
         * @brief Test whether row-indexed logits already form the dense input.
         *
         * The empty row list has the established meaning `[0, row_count)`.
         * An explicit list is a dense identity cover only when it has one entry
         * for every physical activation row and each entry names that same row.
         * Malformed explicit lists deliberately return false so the ordinary
         * resolver emits its detailed fatal validation error.
         *
         * @param config Graph policy carrying an optional explicit row list.
         * @param row_count Number of compact logits requested by the verifier.
         * @param total_tokens Number of physical rows in the activation tensor.
         * @return True when LM head can consume the activation without copying.
         */
        bool rowIndexedLogitsCoverFullPhysicalInput(
            const GraphConfig &config,
            int row_count,
            int total_tokens)
        {
            if (row_count <= 0 || row_count != total_tokens)
                return false;

            if (config.row_indexed_logits_selected_rows.empty())
                return true;
            if (static_cast<int>(
                    config.row_indexed_logits_selected_rows.size()) !=
                total_tokens)
            {
                return false;
            }

            for (int row = 0; row < total_tokens; ++row)
            {
                if (config.row_indexed_logits_selected_rows[
                        static_cast<size_t>(row)] != row)
                {
                    return false;
                }
            }
            return true;
        }
    }

    // Import graph_utils for cleaner code
    using namespace graph_utils;

    // =============================================================================
    // Constructors
    // =============================================================================

    QwenGraphBase::QwenGraphBase(std::shared_ptr<ModelContext> model_ctx,
                                 std::shared_ptr<IMPIContext> mpi_ctx,
                                 const GraphConfig &config)
        : config_(config),
          model_ctx_(std::move(model_ctx)),
          mpi_ctx_(std::move(mpi_ctx))
    {
        LOG_DEBUG("[QwenGraphBase] Initializing (full): n_layers=" << config_.n_layers
                                                                   << " d_model=" << config_.d_model
                                                                   << " vocab_size=" << config_.vocab_size
                                                                   << " d_ff=" << config_.d_ff
                                                                   << " ffn_column_parallel=" << config_.ffn_column_parallel
                                                                   << " n_heads=" << config_.n_heads
                                                                   << " n_kv_heads=" << config_.n_kv_heads);

        LOG_DEBUG("[QwenGraphBase] Initialized (full) with " << config_.n_layers
                                                             << " layers, precision="
                                                             << activationPrecisionToString(config_.activation_precision));
    }

    QwenGraphBase::QwenGraphBase(const GraphConfig &config,
                                 std::shared_ptr<IMPIContext> mpi_ctx)
        : config_(config),
          model_ctx_(nullptr),
          mpi_ctx_(std::move(mpi_ctx))
    {
        LOG_DEBUG("[QwenGraphBase] Initializing (layer-only): d_model=" << config_.d_model
                                                                        << " d_ff=" << config_.d_ff
                                                                        << " ffn_column_parallel=" << config_.ffn_column_parallel
                                                                        << " n_heads=" << config_.n_heads
                                                                        << " n_kv_heads=" << config_.n_kv_heads
                                                                        << " mpi_ctx=" << (mpi_ctx_ ? "valid" : "nullptr")
                                                                        << " world_size=" << (mpi_ctx_ ? mpi_ctx_->world_size() : -1)
                                                                        << " default_device=" << config_.default_device.to_string());

        LOG_DEBUG("[QwenGraphBase] Initialized (layer-only)");
    }

    void QwenGraphBase::setModelContext(std::shared_ptr<IModelContext> model_ctx)
    {
        requireUnpreparedForwardSource("setModelContext");
        model_ctx_ = std::dynamic_pointer_cast<ModelContext>(std::move(model_ctx));
        if (!model_ctx_)
        {
            LOG_DEBUG("[QwenGraphBase] setModelContext ignored non-ModelContext instance");
        }
    }

    void QwenGraphBase::requireUnpreparedForwardSource(const char *operation) const
    {
        forward_graph_template_.requireUnprepared(operation);
    }

    const QwenGraphBase::ForwardGraphRecipe *QwenGraphBase::preparedForwardRecipe() const noexcept
    {
        return forward_graph_template_.prepared() ? &forward_graph_template_.recipe() : nullptr;
    }

    void QwenGraphBase::prepareForwardGraphTemplate(DeviceId device)
    {
        // Validate before recipe publication: a rejected cold participant or
        // absent source must leave ordinary setup setters available.
        if (device == DeviceId::invalid() || device != config_.default_device)
            throw std::invalid_argument("Qwen forward template requires its original valid participant");
        if (config_.n_layers < 0 || (config_.n_layers > 0 && !hasLayerWeightSource()))
            throw std::invalid_argument("Qwen forward template requires its original layer weight source");
        const auto before = forward_graph_template_.preparations();
        const auto &recipe = forward_graph_template_.prepare([&] {
            return ForwardGraphRecipe{device, &weight_bindings_,
                &decode_replicated_dense_weight_bindings_, &weights_};
        });
        if (recipe.device != device)
            throw std::invalid_argument("Qwen forward template requires its original participant");
        if (forward_graph_template_.preparations() != before)
            PerfStatsCollector::addCounter("forward_graph", "immutable_template_preparations", 1.0,
                "template", device.to_string());
    }

    PreparedGraphTemplateStats QwenGraphBase::forwardGraphTemplateStats() const
    {
        return {.preparations = forward_graph_template_.preparations(),
            .specialization_attempts = forward_graph_template_.specializationAttempts()};
    }

    void QwenGraphBase::beginForwardGraphSpecialization(DeviceId device)
    {
        prepareForwardGraphTemplate(device);
        (void)forward_graph_template_.beginSpecialization();
        PerfStatsCollector::addCounter("forward_graph", "immutable_template_specializations", 1.0,
            "graph", device.to_string(),
            {{"grouped_verifier", config_.grouped_mtp_verifier ? "true" : "false"},
             {"all_position_logits", config_.compute_all_position_logits ? "true" : "false"}});
    }

    bool QwenGraphBase::hasLayerWeightSource() const
    {
        return weight_bindings_.get_layer_weights != nullptr || weights_.get_layer_weights != nullptr;
    }

    bool QwenGraphBase::hasDecodeReplicatedDenseWeightSource() const
    {
        return decode_replicated_dense_weight_bindings_.get_layer_weights != nullptr;
    }

    std::string QwenGraphBase::describeDecodeReplicatedDenseBindingState() const
    {
        auto state = [](const void *ptr)
        {
            return ptr ? "present" : "missing";
        };
        return std::string("layers=") +
               (decode_replicated_dense_weight_bindings_.get_layer_weights ? "present" : "missing") +
               " embedding=" + state(decode_replicated_dense_weight_bindings_.embedding_table) +
               " final_norm=" + state(decode_replicated_dense_weight_bindings_.final_norm) +
               " lm_head=" + state(decode_replicated_dense_weight_bindings_.lm_head) +
               " hc_norm=" + state(decode_replicated_dense_weight_bindings_.hyper_connection_head.norm) +
               " hc_down=" + state(decode_replicated_dense_weight_bindings_.hyper_connection_head.down) +
               " hc_up=" + state(decode_replicated_dense_weight_bindings_.hyper_connection_head.up);
    }

    bool QwenGraphBase::useDecodeReplicatedDenseWeights() const
    {
        return decode_replicated_dense_graph_active_ &&
               hasDecodeReplicatedDenseWeightSource();
    }

    bool QwenGraphBase::useReplicatedMTPSidecarDenseWeights() const
    {
        return mtp_replicated_dense_graph_active_ &&
               hasDecodeReplicatedDenseWeightSource();
    }

    bool QwenGraphBase::hasDecodeMirroredEmbeddingWeightSource() const
    {
        return decode_replicated_dense_weight_bindings_.embedding_table != nullptr;
    }

    bool QwenGraphBase::useDecodeMirroredEmbeddingWeights() const
    {
        return decode_mirrored_embedding_graph_active_ &&
               hasDecodeMirroredEmbeddingWeightSource();
    }

    bool QwenGraphBase::hasMirroredMTPHeadWeightSource() const
    {
        return hasRequiredTerminalInputWeights(config_, decode_replicated_dense_weight_bindings_) &&
               legacyTensor(decode_replicated_dense_weight_bindings_.lm_head) != nullptr;
    }

    const HyperConnectionWeights<const WeightBinding *> &
    QwenGraphBase::modelHyperConnectionHeadBindings() const
    {
        const auto &selected = useDecodeReplicatedDenseWeights() || useMirroredMTPHeadWeights()
                                   ? decode_replicated_dense_weight_bindings_
                                   : weight_bindings_;
        if (!hasRequiredTerminalInputWeights(config_, selected))
            throw std::runtime_error(
                "[QwenGraphBase] Selected terminal mixer requires complete model-owned norm/down/up bindings");
        return selected.hyper_connection_head;
    }

    bool QwenGraphBase::mirroredMTPHeadConfigured() const
    {
        /*
         * Terminal-head ownership is a graph-layout policy, not a switch that
         * may change when speculative execution is enabled.  Serial decode is
         * the arithmetic oracle for grouped MTP, so both lanes must bind the
         * same full-vocabulary weight and sampling surface.  Tying mirroring to
         * mtp.enabled made the oracle column-sharded while the verifier was
         * mirrored, leaving stochastic parity dependent on two different
         * reduction and sampling implementations.
         */
        return config_.mtpUsesMirroredTerminalHeadBinding();
    }

    bool QwenGraphBase::mirroredMTPHeadActiveForProjectedRows(int total_tokens) const
    {
        /*
         * Ordinary prefill can contain thousands of transformer rows while its
         * LM head projects only the final row. Request-batched prefill projects
         * one compact terminal row per request, and an all-position verifier
         * projects its explicit target rows. The mirrored-head decision follows
         * that terminal projection geometry, never the transformer activation
         * size. Otherwise a long prefill leaves the scalar MTP first-target
         * sample on a sharded head even though every participant already owns
         * the replicated weight.
         */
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

    bool QwenGraphBase::useMirroredMTPHeadWeights() const
    {
        return mtp_mirrored_lm_head_graph_active_;
    }

    bool QwenGraphBase::useFullVocabEmbeddingForCurrentGraph() const
    {
        return useDecodeReplicatedDenseWeights() ||
               useDecodeMirroredEmbeddingWeights();
    }

    bool QwenGraphBase::usesVocabParallelEmbeddingForCurrentGraph() const
    {
        TensorBase *embedding = modelEmbeddingTable();
        return embedding && static_cast<int>(embedding->rows()) < config_.vocab_size;
    }

    int QwenGraphBase::embeddingVocabOffsetForCurrentGraph(DeviceId device) const
    {
        return usesVocabParallelEmbeddingForCurrentGraph()
                   ? embeddingVocabOffsetForDevice(config_, device)
                   : 0;
    }

    bool QwenGraphBase::useReplicatedAttentionStateWeights() const
    {
        return replicated_attention_state_graph_active_ &&
               hasDecodeReplicatedDenseWeightSource();
    }

    QwenGraphBase::FinalProjectionPolicy QwenGraphBase::resolveFinalProjectionPolicy(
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
            // The QFN terminal mixer validates and binds its complete norm/down/up
            // chain in addBranchHeadRead; it never consumes an ordinary RMS gain.
            if (!config_.usesResidualTrunk())
                policy.norm_gamma = modelFinalNorm();
            break;
        case FinalNormSource::MTPSidecarNorm:
            policy.norm_gamma = request.mtp_norm;
            break;
        }

        /*
         * Keep the layout decision declarative and local to the policy resolver.
         * Callers state whether a full-vocabulary head is required; this method
         * chooses the tensor, binding, vocab width, and follow-up allgather
         * contract as one coherent package.
         */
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
        {
            policy.head_policy = FinalHeadPolicy::PrimaryColumnParallel;
        }
        else if (useMirroredMTPHeadWeights())
        {
            policy.head_policy = FinalHeadPolicy::MirroredMTPFullVocabulary;
        }
        else if (useDecodeReplicatedDenseWeights())
        {
            policy.head_policy = FinalHeadPolicy::DecodeReplicatedFullVocabulary;
        }
        else
        {
            policy.head_policy = FinalHeadPolicy::PrimaryFullVocabulary;
        }

        policy.lm_head_weight = modelLMHeadForGraph(policy.column_parallel);
        policy.lm_head_binding = modelLMHeadBindingForGraph(policy.column_parallel);
        return policy;
    }

    int QwenGraphBase::serialEquivalentLMHeadPartitionWidth(
        bool column_parallel) const
    {
        return serialEquivalentLMHeadPartitionWidth(column_parallel,
            useMirroredMTPHeadWeights() ? FinalHeadPolicy::MirroredMTPFullVocabulary : FinalHeadPolicy::PrimaryFullVocabulary);
    }

    int QwenGraphBase::serialEquivalentLMHeadPartitionWidth(
        bool column_parallel, FinalHeadPolicy head_policy) const
    {
        if (column_parallel || head_policy != FinalHeadPolicy::MirroredMTPFullVocabulary)
            return 0;

        if (config_.vocab_local <= 0 || config_.vocab_size <= 0 ||
            config_.vocab_local > config_.vocab_size)
        {
            throw std::logic_error(
                "[QwenGraphBase] Mirrored MTP LM head requires a positive serial vocabulary partition");
        }

        int canonical_partition_width = config_.vocab_local;
        if (config_.tp_config)
        {
            if (config_.tp_config->totalVocab() != config_.vocab_size)
            {
                throw std::logic_error(
                    "[QwenGraphBase] Mirrored MTP LM-head TP assignments do not cover the configured vocabulary");
            }

            const auto *const local_assignment = config_.getAssignment();
            if (!local_assignment ||
                local_assignment->vocab_count != config_.vocab_local)
            {
                throw std::logic_error(
                    "[QwenGraphBase] Mirrored MTP LM-head local vocabulary width disagrees with its typed TP assignment");
            }

            canonical_partition_width = 0;
            for (const auto &assignment : config_.tp_config->assignments())
            {
                if (assignment.vocab_count <= 0)
                {
                    throw std::logic_error(
                        "[QwenGraphBase] Mirrored MTP LM-head TP assignment contains an empty vocabulary shard");
                }
                canonical_partition_width =
                    std::max(canonical_partition_width, assignment.vocab_count);
            }
        }

        /*
         * Equal TP division is not required. The largest assignment is the
         * canonical serial launch policy and any smaller assignment is a tail
         * shard. Every mirrored participant therefore uses one reduction tree
         * even when the vocabulary leaves a remainder at this TP degree.
         */
        return canonical_partition_width == config_.vocab_size
                   ? 0
                   : canonical_partition_width;
    }

    bool QwenGraphBase::denseDecodeReplicatedActiveForTokens(int total_tokens) const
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
                "[QwenGraphBase] Replicated dense decode is configured but its layer weight bindings are missing: " +
                describeDecodeReplicatedDenseBindingState());
        }
        return true;
    }

    bool QwenGraphBase::denseDecodeMirroredEmbeddingActiveForTokens(int total_tokens) const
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

    bool QwenGraphBase::replicatedAttentionStateActiveForTokens(int total_tokens) const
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
                "[QwenGraphBase] Replicated attention-state decode is configured but dense decode layer bindings are missing: " +
                describeDecodeReplicatedDenseBindingState());
        }
        return true;
    }

    bool QwenGraphBase::forwardPhaseAllowsDecodeTopology() const noexcept
    {
        return !forward_execution_phase_.has_value() ||
               *forward_execution_phase_ ==
                   ForwardExecutionPhase::Decode;
    }

    bool QwenGraphBase::denseTPAllreduceEnabledForCurrentGraph() const
    {
        return !useDecodeReplicatedDenseWeights() &&
               !useReplicatedMTPSidecarDenseWeights();
    }

    bool QwenGraphBase::attentionTPAllreduceEnabledForCurrentGraph() const
    {
        return !useReplicatedAttentionStateWeights() &&
               !useReplicatedMTPSidecarDenseWeights();
    }

    bool QwenGraphBase::useColumnParallelLMHeadForGraph(
        TensorBase *logits_local) const
    {
        if (!config_.lm_head_column_parallel || logits_local == nullptr)
            return false;

        /*
         * MTP can explicitly mirror the terminal LM head on every TP
         * participant.  In that mode MTP verifier/sidecar graphs produce the
         * same full-vocab rows as serial decode, and advertising a local shard
         * would reintroduce the tiny verifier logits collective this mode is
         * designed to remove.
         */
        if (useMirroredMTPHeadWeights())
            return false;

        /*
         * Full dense-decode replication includes the terminal projection and
         * therefore cannot bind the primary vocabulary shard.  The narrower
         * replicated MTP predictor deliberately does not: its dense/shared
         * collective policy is orthogonal to terminal-head ownership.  Using
         * denseTPAllreduceEnabledForCurrentGraph() here previously made those
         * two policies alias and silently projected a sharded head as if it
         * were full vocabulary.
         */
        return !useDecodeReplicatedDenseWeights();
    }

    MTPTerminalLogitsCollective QwenGraphBase::terminalLogitsCollective(
        bool column_parallel) const
    {
        return resolveMTPTerminalLogitsCollective({
            .layout = column_parallel ? MTPTerminalLogitsLayout::VocabularyShardPerParticipant
                                     : MTPTerminalLogitsLayout::FullVocabularyPerParticipant,
            .sidecar_produces_logits = true,
            .spans_multiple_global_ranks = mpi_ctx_ && mpi_ctx_->world_size() > 1,
            .native_local_gpu_tp = config_.hasNativeLocalVocabularyGather(),
        });
    }

    std::string QwenGraphBase::addTerminalLogitsCollectiveToGraph(ComputeGraph &graph,
        const std::string &dependency_node, const TerminalLogitsCollectiveRequest &request) const
    {
        switch (request.collective)
        {
        case MTPTerminalLogitsCollective::None:
            return dependency_node;
        case MTPTerminalLogitsCollective::GlobalVocabularyAllGather:
        {
            AllGatherStage::Params params;
            params.local_input = request.local_logits;
            params.full_output = request.full_logits;
            params.mpi_ctx = mpi_ctx_.get();
            if (request.device.is_cpu() && config_.tp_ctx && config_.tp_ctx->degree() > 1)
                params.tp_ctx = config_.tp_ctx;
            params.actual_seq_len = request.rows.capacity();
            params.domain = nullptr;
            params.input_buffer_id = request.input_id;
            params.output_buffer_id = request.output_id;
            graph.addNode(request.stage_name, ComputeStageFactory::createAllGather(params), request.device);
            break;
        }
        case MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather:
        {
            auto *tp = dynamic_cast<ILocalTPContext *>(config_.tp_ctx);
            if (!tp)
                throw std::invalid_argument("Native terminal vocabulary gather requires its declared local context");
            if (const auto *assignment = config_.getAssignment(); assignment &&
                (assignment->vocab_count != config_.vocab_local ||
                 assignment->vocab_start != config_.tp_device_idx * config_.vocab_local))
                throw std::invalid_argument("Native terminal vocabulary gather requires equal communicator-ordered shards");
            NativeVocabularyAllGatherStage::Params params;
            params.device_id = request.device;
            params.tp_ctx = tp;
            params.local_logits = request.local_logits;
            params.full_logits = request.full_logits;
            params.rows = request.rows;
            params.local_vocabulary = config_.vocab_local;
            params.vocabulary = config_.vocab_size;
            params.participant = config_.tp_device_idx;
            params.input_id = request.input_id;
            params.output_id = request.output_id;
            params.payload_mode = request.compact_shard_argmax
                ? (request.compact_shard_argmax_top2
                       ? NativeVocabularyAllGatherStage::PayloadMode::ShardArgmaxTop2Quads
                       : NativeVocabularyAllGatherStage::PayloadMode::ShardArgmaxPairs)
                : NativeVocabularyAllGatherStage::PayloadMode::FullVocabulary;
            params.stage_name = request.stage_name;
            graph.addNode(request.stage_name, std::make_unique<NativeVocabularyAllGatherStage>(params), request.device);
            break;
        }
        }
        graph.addDependency(request.stage_name, dependency_node);
        return request.stage_name;
    }

    TensorBase *QwenGraphBase::graphLMHeadOutput(
        bool column_parallel) const
    {
        if (terminalLogitsCollective(column_parallel) != MTPTerminalLogitsCollective::None)
            return buffers_.logits;
        return column_parallel ? buffers_.logits_local : buffers_.logits;
    }

    bool QwenGraphBase::needsPhaseSplitPrefillKVCacheHandoff(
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
        /*
         * A replicated MTP sidecar already projects every KV head into a
         * full-width row on each participant.  The phase-split handoff exists
         * only for a TP-local projection feeding a replicated decode cache.
         * Sending a full sidecar row through that handoff would compact only
         * `local_n_kv_heads`, all-gather those prefixes, and publish a row whose
         * second half is another participant's copy of the first half.  Apart
         * from corrupting shifted-prefill history, this also introduces a
         * needless collective into the retained sidecar graph.
         *
         * Query the active typed sidecar policy rather than inferring layout
         * from tensor capacity: an arena may reserve full-width buffers for
         * several graph families, but only this graph scope establishes which
         * bytes the projection owns.
         */
        if (mtp_kv_cache_only_graph_active_ &&
            useReplicatedMTPSidecarDenseWeights())
        {
            return false;
        }
        if (!mtp_kv_cache_only_graph_active_ &&
            (useReplicatedAttentionStateWeights() || useDecodeReplicatedDenseWeights()))
            return false;
        // Explicit one-row Prefill is still sharded. Decode's replicated
        // projection was excluded above by its actual typed graph scope.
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

    QwenGraphBase::DecodeReplicatedDenseScope::DecodeReplicatedDenseScope(
        QwenGraphBase &owner,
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
                "[QwenGraphBase] Replicated MTP sidecar is configured but its dense/shared weight bindings are missing: " +
                owner_.describeDecodeReplicatedDenseBindingState());
        }

        /*
         * A replicated MTP predictor is a graph-family ownership decision, not
         * an M-based heuristic. The caller has already selected a frozen full
         * sidecar weight set, so both dense and attention-state bindings must
         * enter the same scope and their TP allreduces must disappear together.
         */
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

    QwenGraphBase::DecodeReplicatedDenseScope::~DecodeReplicatedDenseScope()
    {
        owner_.decode_replicated_dense_graph_active_ = previous_;
        owner_.mtp_replicated_dense_graph_active_ = previous_mtp_dense_;
        owner_.replicated_attention_state_graph_active_ = previous_attention_;
        owner_.decode_mirrored_embedding_graph_active_ = previous_embedding_;
        owner_.mtp_mirrored_lm_head_graph_active_ = previous_mtp_head_;
    }

    QwenGraphBase::ForwardExecutionPhaseScope::ForwardExecutionPhaseScope(
        QwenGraphBase &owner,
        ForwardExecutionPhase phase)
        : owner_(owner),
          previous_(owner.forward_execution_phase_)
    {
        owner_.forward_execution_phase_ = phase;
    }

    QwenGraphBase::ForwardExecutionPhaseScope::~ForwardExecutionPhaseScope()
    {
        owner_.forward_execution_phase_ = previous_;
    }

    QwenGraphBase::PrefillCollectiveRowsScope::PrefillCollectiveRowsScope(
        QwenGraphBase &owner, const ForwardInput &input)
        : owner_(owner), previous_(owner.prefill_collective_rows_)
    {
        std::optional<DeviceRowRange> rows;
        if (input.device_prefill_chunk)
        {
            if (!devicePrefillChunkOwnsInput(input))
                throw std::invalid_argument("Native prefill collective has no authenticated chunk materializer");
            rows = DeviceRowRange::deviceCounted(input.seq_len,
                input.device_prefill_chunk->chunk_real_rows_device);
        }
        owner_.prefill_collective_rows_ = rows;
    }

    QwenGraphBase::PrefillCollectiveRowsScope::~PrefillCollectiveRowsScope()
    {
        owner_.prefill_collective_rows_ = previous_;
    }

    std::optional<DeviceRowRange> QwenGraphBase::prefillCollectiveRows(DeviceId device, int rows) const
    {
        // A shifted sidecar has its own append lengths. Never inherit the
        // main graph's query geometry merely because construction is nested.
        if (!device.is_gpu() || !prefill_collective_rows_)
            return std::nullopt;
        if (prefill_collective_rows_->capacity() != rows)
            throw std::logic_error("Native prefill collective changed its materializer-owned row capacity");
        return prefill_collective_rows_;
    }

    QwenGraphBase::MirroredMTPHeadScope::MirroredMTPHeadScope(
        QwenGraphBase &owner,
        bool active)
        : owner_(owner),
          previous_(owner.mtp_mirrored_lm_head_graph_active_)
    {
        owner_.mtp_mirrored_lm_head_graph_active_ = active;
    }

    QwenGraphBase::MirroredMTPHeadScope::~MirroredMTPHeadScope()
    {
        owner_.mtp_mirrored_lm_head_graph_active_ = previous_;
    }

    QwenGraphBase::MTPKVCacheOnlyScope::MTPKVCacheOnlyScope(
        QwenGraphBase &owner,
        bool active)
        : owner_(owner),
          previous_(owner.mtp_kv_cache_only_graph_active_)
    {
        owner_.mtp_kv_cache_only_graph_active_ = active;
    }

    QwenGraphBase::MTPKVCacheOnlyScope::~MTPKVCacheOnlyScope()
    {
        owner_.mtp_kv_cache_only_graph_active_ = previous_;
    }

    namespace
    {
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
    }

    LayerWeightBindings QwenGraphBase::layerWeightBindingsForGraph(int layer_idx) const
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

    LayerWeights QwenGraphBase::layerWeightsForGraph(int layer_idx) const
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

    TensorBase *QwenGraphBase::modelEmbeddingTable() const
    {
        if (useFullVocabEmbeddingForCurrentGraph())
        {
            TensorBase *decode_bound = legacyTensor(decode_replicated_dense_weight_bindings_.embedding_table);
            if (decode_bound)
                return decode_bound;
            throw std::runtime_error(
                "[QwenGraphBase] Full-vocab decode embedding was requested but no replicated embedding binding is available");
        }
        TensorBase *bound = legacyTensor(weight_bindings_.embedding_table);
        return bound ? bound : weights_.embedding_table;
    }

    TensorBase *QwenGraphBase::modelFinalNorm() const
    {
        if (useDecodeReplicatedDenseWeights() || useMirroredMTPHeadWeights())
        {
            /*
             * A mirrored MTP verifier head must consume the same final
             * normalization vector on every participant before the replicated
             * full-vocabulary projection.  Pairing a replicated LM head with a
             * TP-local final_norm lets otherwise identical mirrored children
             * produce different draft distributions, which breaks stochastic
             * MTP's single-token decode equivalence contract.
             */
            if (!decode_replicated_dense_weight_bindings_.final_norm)
            {
                throw std::runtime_error(
                    useMirroredMTPHeadWeights()
                        ? "[QwenGraphBase] Mirrored MTP head was requested but no replicated final_norm binding is available"
                        : "[QwenGraphBase] Replicated dense decode was requested but no replicated final_norm binding is available");
            }
            TensorBase *decode_bound =
                legacyTensor(decode_replicated_dense_weight_bindings_.final_norm);
            if (decode_bound)
                return decode_bound;
            throw std::runtime_error(
                useMirroredMTPHeadWeights()
                    ? "[QwenGraphBase] Mirrored MTP head final_norm binding has no tensor"
                    : "[QwenGraphBase] Replicated dense decode final_norm binding has no tensor");
        }
        TensorBase *bound = legacyTensor(weight_bindings_.final_norm);
        return bound ? bound : weights_.final_norm;
    }

    TensorBase *QwenGraphBase::modelLMHead() const
    {
        if (useDecodeReplicatedDenseWeights() || useMirroredMTPHeadWeights())
        {
            if (useMirroredMTPHeadWeights() && !hasMirroredMTPHeadWeightSource())
            {
                throw std::runtime_error(
                    "[QwenGraphBase] Mirrored MTP head was requested but replicated model terminal input/lm_head bindings are missing: " +
                    describeDecodeReplicatedDenseBindingState());
            }
            TensorBase *decode_bound = legacyTensor(decode_replicated_dense_weight_bindings_.lm_head);
            if (decode_bound)
                return decode_bound;
            throw std::runtime_error(
                "[QwenGraphBase] Replicated dense decode was requested but no replicated LM head binding is available");
        }
        TensorBase *bound = legacyTensor(weight_bindings_.lm_head);
        return bound ? bound : weights_.lm_head;
    }

    TensorBase *QwenGraphBase::modelLMHeadForGraph(bool column_parallel) const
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

    const WeightBinding *QwenGraphBase::modelEmbeddingBinding() const
    {
        if (useFullVocabEmbeddingForCurrentGraph())
        {
            if (!decode_replicated_dense_weight_bindings_.embedding_table)
                throw std::runtime_error(
                    "[QwenGraphBase] Full-vocab decode embedding was requested but no replicated embedding binding is available");
            return decode_replicated_dense_weight_bindings_.embedding_table;
        }
        return weight_bindings_.embedding_table;
    }

    const WeightBinding *QwenGraphBase::modelFinalNormBinding() const
    {
        if (useDecodeReplicatedDenseWeights() || useMirroredMTPHeadWeights())
        {
            if (!decode_replicated_dense_weight_bindings_.final_norm)
                throw std::runtime_error(
                    useMirroredMTPHeadWeights()
                        ? "[QwenGraphBase] Mirrored MTP head was requested but no replicated final_norm binding is available"
                        : "[QwenGraphBase] Replicated dense decode was requested but no replicated final_norm binding is available");
            return decode_replicated_dense_weight_bindings_.final_norm;
        }
        return weight_bindings_.final_norm;
    }

    const WeightBinding *QwenGraphBase::modelLMHeadBinding() const
    {
        if (useDecodeReplicatedDenseWeights() || useMirroredMTPHeadWeights())
        {
            if (!decode_replicated_dense_weight_bindings_.lm_head)
                throw std::runtime_error(
                    useMirroredMTPHeadWeights()
                        ? "[QwenGraphBase] Mirrored MTP head was requested but no replicated LM head binding is available"
                        : "[QwenGraphBase] Replicated dense decode was requested but no replicated LM head binding is available");
            return decode_replicated_dense_weight_bindings_.lm_head;
        }
        return weight_bindings_.lm_head;
    }

    const WeightBinding *QwenGraphBase::modelLMHeadBindingForGraph(
        bool column_parallel) const
    {
        if (column_parallel)
            return weight_bindings_.lm_head;
        return modelLMHeadBinding();
    }

    std::optional<PreparedWeightRef> QwenGraphBase::preparedRefForGraphWeight(
        const WeightBinding *binding,
        DeviceId device) const
    {
        // Model GEMM stages must be wired from store-owned frozen WeightBinding
        // ids.  A binding may still carry an old PreparedWeightRef from an
        // earlier loader/materialization pass, but graph stages resolve refs
        // through PreparedWeightStore at execution time. Returning a ref that
        // the store cannot resolve creates a graph that validates cleanly at
        // construction and then fails on the first replay. Treat the store as
        // the sole source of truth for graph-executable prepared weights.
        if (binding && prepared_weight_store_)
        {
            PreparedWeightKind expected_kind = PreparedWeightKind::None;
            if (binding->identity.role == WeightRole::Embedding)
            {
                expected_kind = PreparedWeightKind::PreparedEmbedding;
            }
            else if (device.is_cuda())
            {
                expected_kind = PreparedWeightKind::CudaInt8PackedGemm;
            }
            else if (device.is_rocm())
            {
                expected_kind = PreparedWeightKind::RocmInt8PackedGemm;
            }
            else if (device.is_cpu())
            {
                expected_kind = PreparedWeightKind::CpuPackedGemm;
            }

            auto ref = prepared_weight_store_->preparedRefForBinding(
                binding->binding_id,
                device,
                expected_kind);
            if (ref.has_value())
                return ref;
        }
        return std::nullopt;
    }

    bool QwenGraphBase::hasActiveExpertMask(const std::vector<bool> &expert_mask) const
    {
        return std::any_of(expert_mask.begin(), expert_mask.end(), [](bool active)
                           { return active; });
    }

    std::string QwenGraphBase::describeMissingExpertGemmEngine(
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

    // =============================================================================
    // Arena-Aware Buffer Resolution
    // =============================================================================

    void QwenGraphBase::setArena(BufferArena *arena)
    {
        arena_ = arena;

        if (!arena_)
            return;

        // Populate buffers_ from arena so all graph-building code can continue
        // using buffers_.* paths without change.  This replaces the orchestrator's
        // bindArenaToManagedBuffers() shim.
        auto toBase = [](ITensor *t) -> TensorBase *
        {
            return t ? dynamic_cast<TensorBase *>(t) : nullptr;
        };

        // Layer activation buffers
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

        // Hybrid mode buffers
        lb.Q_rope = toBase(arena_->getTensor(BufferId::Q_ROPE));
        lb.K_rope = toBase(arena_->getTensor(BufferId::K_ROPE));
        lb.V_dequant = toBase(arena_->getTensor(BufferId::V_DEQUANT));

        // Model-level buffers
        buffers_.current_hidden = toBase(arena_->getTensor(BufferId::HIDDEN_STATE));
        buffers_.logits = toBase(arena_->getTensor(BufferId::LOGITS));
        buffers_.logits_local = toBase(arena_->getTensor(BufferId::LOGITS_LOCAL));

        // Ensure current_hidden alias in layer_buffers (expected by some stages)
        lb.current_hidden = buffers_.current_hidden;
        if (auto *scratch_row = toBase(arena_->getTensor(BufferId::LM_HEAD_INPUT_ROW)))
            lb.extensions[BufferId::LM_HEAD_INPUT_ROW] = scratch_row;
        if (auto *scratch_rows = toBase(arena_->getTensor(BufferId::LM_HEAD_INPUT_ROWS)))
            lb.extensions[BufferId::LM_HEAD_INPUT_ROWS] = scratch_rows;

        LOG_DEBUG("[QwenGraphBase] Arena bound: "
                  << "residual=" << lb.residual
                  << " Q=" << lb.Q
                  << " gate=" << lb.gate
                  << " current_hidden=" << buffers_.current_hidden
                  << " logits=" << buffers_.logits);
    }

    const ModelBuffers &QwenGraphBase::buffers() const
    {
        return buffers_;
    }

    HiddenStateRowsSelectStage::DeviceRowIndexSource
    QwenGraphBase::resolveLMHeadDeviceRowIndexSource(
        bool has_request_sequence_lengths) const
    {
        return has_request_sequence_lengths &&
                       config_.row_indexed_logits_selected_rows.empty()
                   ? HiddenStateRowsSelectStage::DeviceRowIndexSource::
                         RequestTerminalLengths
                   : HiddenStateRowsSelectStage::DeviceRowIndexSource::
                         WorkspaceBoundDeviceIndices;
    }

    TensorBase *QwenGraphBase::maybeAddLMHeadRowSelect(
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
            if (rowIndexedLogitsCoverFullPhysicalInput(
                    config_,
                    row_count,
                    total_tokens))
            {
                /*
                 * The verifier requests the complete physical activation in
                 * native order. Feed it directly to LM head: a row-copy stage
                 * and its device index publication would be pure overhead.
                 */
                return final_norm_output;
            }
            TensorBase *scratch_rows = buffers_.layer_buffers.get(BufferId::LM_HEAD_INPUT_ROWS);
            if (!scratch_rows)
            {
                LOG_ERROR("[QwenGraphBase] Row-indexed all-position logits require lm_head_input_rows scratch buffer");
                throw std::runtime_error("row-indexed all-position logits scratch buffer missing");
            }
            const int scratch_row_capacity =
                scratch_rows ? static_cast<int>(scratch_rows->rows()) : 0;
            if (row_count <= 0 ||
                row_count > total_tokens ||
                row_count > scratch_row_capacity)
            {
                LOG_ERROR("[QwenGraphBase] Row-indexed all-position logits require "
                          << "1..min(scratch_rows,total_tokens) rows, got "
                          << row_count << " for total_tokens=" << total_tokens
                          << " scratch_rows=" << scratch_row_capacity);
                throw std::runtime_error("invalid row-indexed all-position logits row count");
            }

            std::vector<int> selected_rows = resolveRowIndexedLogitRows(
                config_,
                row_count,
                total_tokens,
                "LM-head row-select");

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
                    resolveLMHeadDeviceRowIndexSource(
                        request_sequence_lengths_device != nullptr);
                if (!has_explicit_verifier_rows &&
                    row_params.device_row_index_source ==
                        HiddenStateRowsSelectStage::DeviceRowIndexSource::
                            RequestTerminalLengths)
                {
                    /*
                     * Request-batched prefill owns real lengths in the arena.
                     * The row-select kernel derives terminal rows from that
                     * device array, so compact logits cannot accidentally read
                     * stale verifier metadata from an earlier transaction.
                     */
                    row_params.request_sequence_lengths_device =
                        request_sequence_lengths_device;
                    row_params.request_row_stride = request_row_stride;
                }
                else
                {
                    /*
                     * A grouped verifier carries one explicit source index per
                     * compact logit row. The request-length arena remains live
                     * during this forward, but it describes request terminals,
                     * not verifier query rows. Explicit verifier metadata must
                     * therefore take precedence whenever a row plan is present.
                     */
                    row_params.workspace_buffer_name =
                        MTPSpecDecodeWorkspaceBuffers::VERIFIER_LOGIT_ROWS;
                }
            }

            graph.addNode("lm_head_rows_select",
                          ComputeStageFactory::createHiddenStateRowsSelect(row_params),
                          device);
            graph.addDependency("lm_head_rows_select", dependency_node);
            dependency_out = "lm_head_rows_select";
            return scratch_rows;
        }

        // Only bucketed prefill needs a dynamic row-select. Normal exact-shape
        // prefill and decode preserve the existing LMHeadStage offset behavior.
        const bool bucketed_prefill = bucket_seq_len > 0 && bucket_seq_len == total_tokens && total_tokens > 1;
        if (!bucketed_prefill)
            return final_norm_output;

        TensorBase *scratch_row = buffers_.layer_buffers.get(BufferId::LM_HEAD_INPUT_ROW);
        if (!scratch_row)
        {
            LOG_ERROR("[QwenGraphBase] Bucketed prefill LM head requires lm_head_input_row scratch buffer");
            throw std::runtime_error("Bucketed prefill LM head row-select scratch buffer missing");
        }

        // CPU replay owns its selected row directly. GPU replay derives the
        // row from the request-admission length array already consumed by the
        // rest of the captured prefill graph; no pinned host scalar may become
        // a second, independently mutable owner of the same logical length.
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
                HiddenStateRowSelectStage::SelectionPolicy::
                    DeviceResidentRequestLength;
            row_params.request_sequence_length_device =
                request_sequence_lengths_device;
        }
        else
        {
            row_params.selection_policy =
                HiddenStateRowSelectStage::SelectionPolicy::
                    DynamicDeviceScalar;
        }

        graph.addNode("lm_head_row_select",
                      ComputeStageFactory::createHiddenStateRowSelect(row_params),
                      device);
        graph.addDependency("lm_head_row_select", dependency_node);
        dependency_out = "lm_head_row_select";
        return scratch_row;
    }

    QwenGraphBase::TerminalHeadInput QwenGraphBase::addTerminalHeadInputToGraph(
        ComputeGraph &graph, const ForwardInput &input, const std::string &upstream, DeviceId device)
    {
        // Hybrid Q16's live residual is the source; the terminal view is FP32
        // and must retain the actual producer even when row selection aliases it.
        TensorBase *source = (config_.isHybridQ16() && buffers_.layer_buffers.residual)
            ? buffers_.layer_buffers.residual : buffers_.current_hidden;
        const BufferId source_id = source == buffers_.layer_buffers.residual
            ? BufferId::RESIDUAL : BufferId::HIDDEN_STATE;
        TensorBase *const normalized = buffers_.layer_buffers.normalized;
        const int rows = input.batch_size * input.seq_len;
        if (config_.deepseek_v4 && device.is_cuda() && input.batch_size == 1 &&
            input.execution_phase == ForwardExecutionPhase::Prefill &&
            !config_.compute_all_position_logits && !config_.grouped_mtp_verifier &&
            !config_.live_mtp_request_batch_condition && rows > 1 && input.bucket_seq_len == rows)
        {
            // Every attention reader has retired at the final trunk producer.
            // Reinterpret only the leading contiguous words of the retired Q
            // scratch, not the live residual trunk or normalized output.
            // When native lowering contracts attention with its raw publication,
            // the region keeps the raw-store terminal's name; that node then owns
            // the final attention read.
            const auto last_prefix = "layer" + std::to_string(config_.pp_layer_offset + config_.n_layers - 1) + "_";
            const auto last_attention = graph.getNode(last_prefix + "attention") ? last_prefix + "attention"
                                                                                 : last_prefix + "raw_store";
            if (!graph.getNode(last_attention) || !graph.hasPath(last_attention, upstream))
                throw std::invalid_argument("DeepSeek-V4 terminal trunk borrow requires the final attention reader to retire before the trunk producer");
            using Borrow = DeepSeekV4TerminalTrunkBorrow;
            auto *const trunk_row = buffers_.layer_buffers.get(Borrow::owner);
            auto *const head_row = buffers_.layer_buffers.get(BufferId::LM_HEAD_INPUT_ROW);
            const auto trunk_width = Borrow::words(config_.deepseek_v4->hcMult(), config_.d_model);
            if (!trunk_row || !head_row || !input.sequence_lengths_device)
                throw std::invalid_argument("DeepSeek-V4 terminal HC requires retired query scratch, a compact head row and device request length");
            if (!Borrow::fits(trunk_width, trunk_row->rows(), trunk_row->cols()))
                throw std::invalid_argument("DeepSeek-V4 terminal trunk exceeds retired query scratch");
            HiddenStateRowSelectStage::Params selection;
            selection.input = source;
            selection.output = trunk_row;
            selection.seq_len = rows;
            selection.d_model = trunk_width;
            selection.selected_row_idx = 0;
            selection.device_id = device;
            selection.input_buffer_id = source_id;
            selection.output_buffer_id = Borrow::owner;
            selection.output_layout = HiddenStateRowSelectStage::Params::OutputLayout::BorrowedWordPrefix;
            selection.selection_policy = HiddenStateRowSelectStage::SelectionPolicy::DeviceResidentRequestLength;
            selection.request_sequence_length_device = input.sequence_lengths_device;
            graph.addNode("hc_head_trunk_select", ComputeStageFactory::createHiddenStateRowSelect(selection), device);
            graph.addDependency("hc_head_trunk_select", upstream);
            auto producer = addDeepSeekV4HeadRead(graph, trunk_row, head_row, "hc_head_trunk_select", 1,
                device, Borrow::owner, TerminalTrunkRows::SelectedRow);
            return {.rows = head_row, .producer = std::move(producer)};
        }
        const auto norm = addFinalNormToGraph(graph, source, normalized, upstream, rows, device,
                                              source_id, input.sequence_lengths_device);
        std::string producer = norm;
        TensorBase *const selected = maybeAddLMHeadRowSelect(graph, norm, normalized, rows,
            input.real_seq_len, input.bucket_seq_len, device, producer,
            input.sequence_lengths_device, input.seq_len);
        return {.rows = selected, .producer = std::move(producer)};
    }

    // =============================================================================
    // GraphConfig Helper Methods
    // =============================================================================

    bool GraphConfig::requiresEagerWorkspaceFamilyManifest() const noexcept
    {
        const bool phase_split_dense_graphs =
            dense_tp_enabled &&
            (dense_tp_decode_replicated ||
             dense_tp_decode_mirrored_embedding);
        const bool tiered_overlay_graphs =
            moe.routed_expert_plan &&
            moe.routed_expert_plan->usesExpertOverlayAuthority();
        return retainsMTPGraphCapacity(mtp) || phase_split_dense_graphs ||
               tiered_overlay_graphs || (ordinary_terminal_projection.hasExplicitRows() &&
                   lm_head_column_parallel && mtp.terminal_head_policy == MTPTerminalHeadPolicy::VocabularySharded &&
                   hasNativeLocalVocabularyGather());
    }

    bool GraphConfig::hasUnifiedPP() const
    {
        return pipeline_config != nullptr && pipeline_config->hasPP();
    }

    DeviceId GraphConfig::getDeviceForLayer(int layer_idx) const
    {
        if (pipeline_config)
        {
            return pipeline_config->getDeviceForLayer(layer_idx);
        }
        return default_device;
    }

    // =============================================================================
    // IGraphBuilder Interface Implementation
    // =============================================================================

    ComputeGraph QwenGraphBase::buildForwardGraph(
        const ForwardInput &input,
        ForwardOutput &output)
    {
        const int total_tokens = input.batch_size * input.seq_len;
        ForwardExecutionPhaseScope execution_phase_scope(
            *this,
            input.execution_phase);
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);

        /*
         * Preserve the complete declarative input contract while entering the
         * Qwen builder.  ForwardInput is already the graph system's shared
         * value type, so a field-by-field adapter is both unnecessary and
         * unsafe: adding a field such as position_policy can otherwise leave
         * Qwen on that field's default while the execution engine requested a
         * different policy.  Whole-value copying makes future input-policy
         * additions structurally impossible to omit at this boundary.
         */
        ForwardInput qwen_input = input;

        // Adapt generic ForwardOutput to ForwardOutput
        ForwardOutput qwen_output;
        qwen_output.logits = output.logits;
        qwen_output.hidden = output.hidden;

        /*
         * Prefix runtime rehydration changes graph topology: every MoE layer
         * prepends one captured payload-transfer transaction. Keep that policy
         * in a scoped graph-build value so derived declarative FFN builders can
         * attach the transaction without consulting mutable host runtime state.
         */
        const bool previous_rehydration_scope =
            prefix_runtime_rehydration_graph_active_;
        prefix_runtime_rehydration_graph_active_ =
            qwen_input.rehydrate_prefix_runtime_on_device;
        ComputeGraph graph;
        try
        {
            graph = buildFullForwardGraph(qwen_input, qwen_output);
            prefix_runtime_rehydration_graph_active_ =
                previous_rehydration_scope;
        }
        catch (...)
        {
            prefix_runtime_rehydration_graph_active_ =
                previous_rehydration_scope;
            throw;
        }

        // Copy back output pointers (in case they were set by the builder)
        output.logits = qwen_output.logits;
        output.hidden = qwen_output.hidden;

        return graph;
    }

    ComputeGraph QwenGraphBase::buildLayerGraph(const LayerContext &ctx)
    {
        DecodeReplicatedDenseScope decode_dense_scope(*this, ctx.seq_len * ctx.batch_size);

        // Validate layer index against total model layers (supports absolute PP indices)
        int max_layers = config_.total_n_layers > 0 ? config_.total_n_layers : config_.n_layers;
        if (ctx.layer_idx < 0 || ctx.layer_idx >= max_layers)
        {
            LOG_ERROR("[QwenGraphBase::buildLayerGraph] Invalid layer index: " << ctx.layer_idx);
            return ComputeGraph{};
        }

        // Get layer weights
        if (!hasLayerWeightSource())
        {
            LOG_ERROR("[QwenGraphBase::buildLayerGraph] Layer weight accessor not set");
            return ComputeGraph{};
        }

        LayerWeights layer_weights = layerWeightsForGraph(ctx.layer_idx);

        // Build attention graph
        ComputeGraph attn_graph = buildAttentionGraph(
            layer_weights, buffers_.layer_buffers, ctx.layer_idx, ctx.seq_len,
            ctx.batch_size, ctx.kv_cache, ctx.position_ids, ctx.device,
            ctx.sequence_lengths, ctx.position_ids_device,
            ctx.sequence_lengths_device);

        // Build FFN graph
        ComputeGraph ffn_graph = buildFFNGraph(
            layer_weights, buffers_.layer_buffers, ctx.layer_idx, ctx.seq_len,
            ctx.batch_size, ctx.device,
            ctx.device_state_publication_stream,
            ctx.sequence_lengths_device,
            static_cast<const int32_t *>(ctx.position_ids_device));

        // Merge: attention -> FFN
        std::string attn_last = attn_graph.terminalNode();
        const std::string ffn_last = ffn_graph.terminalNode().empty() ? attn_last : ffn_graph.terminalNode();
        attn_graph.merge(std::move(ffn_graph), attn_last);
        // Keep the original attention completion as a role, not the public
        // terminal of a now-composed layer. Lowerers preserve the FFN identity.
        attn_graph.setTerminalNode(ffn_last);
        postLayerComposition(attn_graph, {ctx.layer_idx, ctx.device, {}, attn_last, ffn_last});

        return attn_graph;
    }

    // =============================================================================
    // Model-Level Graph Building
    // =============================================================================

    std::string QwenGraphBase::addMTPVerifierOutcomeToGraph(
        ComputeGraph &graph,
        const std::string &dependency_node,
        TensorBase *logits,
        int verifier_row_count,
        DeviceId device) const
    {
        const MTPVerifierOutcomeGraphMode mode =
            config_.mtp_verifier_outcome_graph_mode;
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
            throw std::runtime_error(
                "Graph-owned MTP verifier outcomes are GPU-only");
        }
        if (mode != MTPVerifierOutcomeGraphMode::Greedy)
        {
            throw std::runtime_error(
                "Requested MTP verifier outcome graph mode is not implemented");
        }
        if (!logits || verifier_row_count <= 0 ||
            verifier_row_count != config_.row_indexed_logits_row_count ||
            !config_.mtp_verifier_outcome_graph_binding.validForGreedy())
        {
            throw std::runtime_error(
                "Greedy MTP verifier outcome graph has malformed geometry or "
                "persistent device bindings");
        }

        if (config_.mtp_verifier_outcome_ownership !=
            MTPVerifierOutcomeOwnershipPolicy::ParticipantLocal)
        {
            throw std::runtime_error(
                "Graph-owned MTP verifier outcomes require an explicit "
                "participant-local ownership policy");
        }

        const bool multi_participant_tp =
            config_.tp_ctx && config_.tp_ctx->degree() > 1;
        const auto *producer = graph.getNode(dependency_node);
        const auto *native_gather = producer
            ? dynamic_cast<const NativeVocabularyAllGatherStage *>(producer->stage.get()) : nullptr;
        // A policy bit alone cannot certify complete logits. Require the
        // actual explicit gather producer to publish this exact tensor owner.
        const bool participant_full_vocabulary = config_.mtpParticipantOwnsFullVocabulary() ||
            (native_gather && native_gather->params().full_logits == logits &&
                native_gather->params().vocabulary == config_.vocab_size);
        if (multi_participant_tp && !participant_full_vocabulary)
        {
            throw std::runtime_error(
                "Participant-local MTP outcomes require a complete verifier "
                "head on every TP participant");
        }

        MTPVerifierOutcomeStage::Params params{
            .device_id = device,
            .logits = logits,
            .mode = mode,
            .binding = config_.mtp_verifier_outcome_graph_binding,
            .verifier_row_count = verifier_row_count,
            .vocab_size = config_.vocab_size,
            .ownership_policy = config_.mtp_verifier_outcome_ownership,
            .participant_full_vocabulary =
                participant_full_vocabulary,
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

    void QwenGraphBase::sealInferenceTransactionGraph(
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
        if (!requiresHeterogeneousTicketSegmentation(
                graph.nativeCaptureEnvelope()))
        {
            return;
        }

        /*
         * Authority and follower suffixes may start at different local nodes
         * after CPU work, but both finish this same logical transaction. The
         * terminal disposition names the final captured unit without creating
         * an empty successor segment.
         */
        graph.setHeterogeneousTicketUnitContract(
            terminal_node,
            GraphHeterogeneousTicketUnitContract{
                .identity = "heterogeneous_ticket_transaction_terminal",
                .disposition =
                    GraphHeterogeneousTicketUnitDisposition::
                        TransactionTerminal,
            });
    }

    std::string QwenGraphBase::maybeAddShiftedMTPPrefillTransaction(
        ComputeGraph &graph,
        const ForwardInput &input,
        const std::string &dependency_node,
        DeviceId device)
    {
        if (!input.shifted_mtp_prefill.has_value())
            return dependency_node;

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
            input.state_transaction ==
                ForwardStateTransaction::RestoredPrefixMTPDecodeBridge &&
            input.batch_size == 1 && input.seq_len == 1;
        if (!device.is_gpu() ||
            (input.execution_role != ForwardExecutionRole::MainInference &&
             !(restored_prefix_decode_bridge &&
               input.execution_role ==
                   ForwardExecutionRole::MTPCondition)) ||
            (!main_prefill && !restored_prefix_decode_bridge) ||
            total_tokens <= 0 ||
            !binding.validForRequestCount(input.batch_size) ||
            config_.mtp_shifted_prefill_hidden_publication !=
                MTPShiftedPrefillHiddenPublicationPolicy::
                    GraphIntegratedKVTransaction)
        {
            throw std::runtime_error(
                "Qwen GPU shifted MTP transaction requires a complete typed main-prefill or restored-prefix decode binding");
        }
        if (weight_bindings_.mtp.empty() ||
            weight_bindings_.mtp.depths.empty())
        {
            throw std::runtime_error(
                "Qwen GPU shifted MTP prefill requires depth-zero MTP weight bindings");
        }
        if (!buffers_.current_hidden || !binding.terminal_hidden_archive)
            throw std::invalid_argument("Shifted MTP residual packing requires source and terminal archive owners");
        const ResidualRowGeometry residual_rows(config_.residualWidth());
        (void)residual_rows.bytesForRows(buffers_.current_hidden->shape(), total_tokens);
        (void)residual_rows.bytesForRows(binding.terminal_hidden_archive->shape(), input.batch_size);
        const auto compute_shape = buffers_.layer_buffers.normalized
            ? std::span<const std::size_t>(buffers_.layer_buffers.normalized->shape()) : std::span<const std::size_t>{};
        const auto wide_shape = binding.output.norm_hidden
            ? std::span<const std::size_t>(binding.output.norm_hidden->shape()) : std::span<const std::size_t>{};
        const auto scratch = residual_rows.scratchSource(config_.d_model, compute_shape, wide_shape, total_tokens);
        const bool wide = scratch == ResidualRowGeometry::ScratchSource::ResidualRows;
        TensorBase *packed_hidden = wide ? binding.output.norm_hidden : buffers_.layer_buffers.normalized;
        const BufferId packed_hidden_id = wide ? BufferId::MTP_NORM_HIDDEN : BufferId::NORMALIZED;

        const std::string prepare_node =
            "mtp_shifted_prefill_prepare_and_archive";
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
                HiddenStateRowsSelectStage::DeviceRowIndexSource::
                    ShiftedPrefillTransaction,
            .request_sequence_lengths_device =
                binding.request_segment_lengths_device,
            .request_row_stride_source =
                HiddenStateRowsSelectStage::RequestRowStrideSource::
                    ExternalDeviceScalar,
            .request_row_stride_device =
                binding.request_row_stride_device,
            .input_token_ids_device =
                binding.request_token_ids_device,
            .input_position_ids_device =
                binding.request_position_ids_device,
            .shifted_token_ids_output_device =
                binding.shifted_token_ids_device,
            .shifted_position_ids_output_device =
                binding.shifted_position_ids_device,
            .shifted_cache_origin = config_.mtpShiftedCacheOrigin(),
            .shifted_append_lengths_output_device =
                binding.append_lengths_device,
            .terminal_hidden_archive =
                binding.terminal_hidden_archive,
            .main_cached_tokens_by_request =
                binding.main_cached_tokens_device,
            .shifted_cached_tokens_by_request =
                binding.shifted_cached_tokens_device,
            .request_count = input.batch_size,
            .terminal_hidden_archive_buffer_id =
                BufferId::PREFIX_TERMINAL_HIDDEN,
        };
        graph.addNode(
            prepare_node,
            ComputeStageFactory::createHiddenStateRowsSelect(
                std::move(prepare_params)),
            device);
        graph.addDependency(prepare_node, dependency_node);

        MTPForwardInput mtp_input{
            .draft_token_ids = nullptr,
            .draft_token_ids_device =
                binding.shifted_token_ids_device,
            .terminal_hidden = packed_hidden,
            .kv_cache = binding.kv_cache,
            .position_ids = nullptr,
            .position_ids_device =
                binding.shifted_position_ids_device,
            .sequence_lengths = nullptr,
            .sequence_lengths_device = binding.append_lengths_device,
            .batch_size = input.batch_size,
            .seq_len = input.seq_len,
            .first_sequence_index = 0,
            .device_state_publication_stream =
                input.device_state_publication_stream,
            .device = device,
            .terminal_hidden_buffer_id = packed_hidden_id,
            .kv_cache_only = true,
            .graph_submission_intent = input.graph_submission_intent,
        };
        MTPForwardOutput mtp_output = binding.output;
        ComputeGraph mtp_kv_graph = buildMTPGraph(
            /*depth_idx=*/0,
            weight_bindings_.mtp.depths.front(),
            mtp_input,
            mtp_output);
        if (mtp_kv_graph.size() == 0 ||
            mtp_kv_graph.terminalNode().empty())
        {
            throw std::runtime_error(
                "Qwen GPU shifted MTP prefill produced an empty depth-zero KV graph");
        }
        const std::string transaction_terminal =
            mtp_kv_graph.terminalNode();
        graph.merge(std::move(mtp_kv_graph), prepare_node);
        graph.setTerminalNode(transaction_terminal);
        return transaction_terminal;
    }

    std::string QwenGraphBase::maybeAddMTPMainTerminalHiddenPublication(
        ComputeGraph &graph,
        const ForwardInput &input,
        const std::string &dependency_node,
        DeviceId device)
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
            buffers_.current_hidden->rows() <
                static_cast<size_t>(total_tokens) ||
            binding.terminal_hidden_archive->native_type() !=
                TensorType::FP32 ||
            binding.terminal_hidden_archive->rows() <
                static_cast<size_t>(binding.request_count) ||
            binding.terminal_hidden_archive->cols() <
                static_cast<size_t>(config_.residualWidth()))
        {
            throw std::runtime_error(
                "Qwen MTP main decode requires a complete graph-integrated "
                "terminal-hidden publication binding");
        }

        std::vector<int> selected_rows(
            static_cast<size_t>(binding.request_count));
        std::iota(
            selected_rows.begin(),
            selected_rows.end(),
            binding.source_row_start);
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
                    ? HiddenStateRowsSelectStage::DeviceRowIndexSource::
                          FixedContiguousRange
                    : HiddenStateRowsSelectStage::DeviceRowIndexSource::
                          StageOwnedIndices,
            .fixed_contiguous_row_start = binding.source_row_start,
        };
        constexpr const char *publication_node =
            "mtp_main_terminal_hidden_publish";
        graph.addNode(
            publication_node,
            ComputeStageFactory::createHiddenStateRowsSelect(
                std::move(params)),
            device);
        graph.addDependency(publication_node, dependency_node);
        graph.setTerminalNode(publication_node);
        return publication_node;
    }

    TensorBase *QwenGraphBase::canonicalMainLogitsDestination(
        const ForwardInput &input, bool column_parallel) const
    {
        auto *source = graphLMHeadOutput(column_parallel);
        if (!input.mtp_main_terminal_logits)
            return source;
        return source == buffers_.logits_local
            ? input.mtp_main_terminal_logits->local
            : input.mtp_main_terminal_logits->full;
    }

    std::string QwenGraphBase::maybeAddMTPMainTerminalLogitsPublication(
        ComputeGraph &graph, const ForwardInput &input,
        const std::string &dependency_node, DeviceId device,
        bool column_parallel, bool all_positions)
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
        // The canonical vocabulary bank is request zero, as in the CPU
        // accepted-state publisher. Batched consumers keep the original bank.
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

    ComputeGraph QwenGraphBase::buildFullForwardGraph(
        const ForwardInput &input,
        ForwardOutput &output)
    {
        ColdForwardBuildTiming setup_timing(config_.default_device);
        ForwardInputConstructionScope model_input_scope(*this,input);
        const int total_tokens = input.batch_size * input.seq_len;
        PrefillCollectiveRowsScope collective_rows_scope(*this, input);
        ForwardExecutionPhaseScope execution_phase_scope(
            *this,
            input.execution_phase);
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);

        LOG_DEBUG("[QwenGraphBase] Building full forward graph: "
                  << "batch_size=" << input.batch_size
                  << ", seq_len=" << input.seq_len);

        if (!modelEmbeddingTable() || (!config_.usesResidualTrunk() && !modelFinalNorm()) || !modelLMHead())
        {
            LOG_ERROR("[QwenGraphBase] Weights not set! Call setWeights() first.");
            throw std::runtime_error("QwenStandardGraph weights not initialized");
        }

        if (!buffers_.current_hidden || !buffers_.logits)
        {
            LOG_ERROR("[QwenGraphBase] Buffers not set! Call setBuffers() first.");
            throw std::runtime_error("QwenStandardGraph buffers not initialized");
        }

        beginForwardGraphSpecialization(config_.default_device);

        DeviceId device = config_.default_device;

        ComputeGraph graph;
        auto invocation_prefix=addModelInvocationPrefix(graph,input,config_.default_device,ModelInvocationShape::FullLocal);

        // -------------------------------------------------------------------------
        // Stage 1: Embedding Lookup
        // -------------------------------------------------------------------------
        // For HybridQ16 mode: output to Q16_1 residual buffer (the residual stream)
        // For other modes: output to FP32 current_hidden
        TensorBase *embed_output = (buffers_.layer_buffers.residual && config_.isHybridQ16())
                                       ? buffers_.layer_buffers.residual
                                       : buffers_.current_hidden;

        embed_output = embeddingDestination(embed_output);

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
        embed_params.output_buffer_id = embeddingBufferId();
        embed_params.mpi_ctx = mpi_ctx_.get();
        embed_params.prepared_ref = preparedRefForGraphWeight(modelEmbeddingBinding(), config_.default_device);
        embed_params.prepared_store = prepared_weight_store_;

        graph.addNode("embedding",
                      ComputeStageFactory::createEmbedding(embed_params),
                      device);
        if(!invocation_prefix->terminal().empty())graph.addDependency("embedding",invocation_prefix->terminal());

        // -------------------------------------------------------------------------
        // Stage 1b: Embedding AllReduce (vocab-parallel embedding sharding)
        // -------------------------------------------------------------------------
        // When embedding is column-parallel sharded, each device holds
        // vocab_size/tp_degree rows. Tokens outside the local range produce zeros.
        // AllReduce(sum) combines the partial results.
        const bool embedding_is_sharded = usesVocabParallelEmbeddingForCurrentGraph();
        bool embedding_allreduce_added = false;
        if (embedding_is_sharded && needsTPAllreduce())
        {
            size_t allreduce_count = static_cast<size_t>(total_tokens) * config_.d_model;
            auto allreduce_stage = createTPAllreduceStage(
                embed_output, allreduce_count, device, -1,
                /*is_attention=*/false, "embedding_allreduce",
                embeddingBufferId());
            if (allreduce_stage)
            {
                graph.addNode("embedding_allreduce", std::move(allreduce_stage), device);
                graph.addDependency("embedding_allreduce", "embedding");
                embedding_allreduce_added = true;
            }
        }

        // -------------------------------------------------------------------------
        // Stage 2: Transformer Layers (complete graphs, not placeholders)
        // -------------------------------------------------------------------------
        std::string prev_node = embedding_allreduce_added
                                    ? "embedding_allreduce"
                                    : "embedding";
        prev_node = maybeAddEmbeddingDiagnosticCheckpoints(
            graph,
            embed_output,
            embeddingBufferId(),
            prev_node,
            total_tokens,
            device);

        bool terminal_layer_trimmed = false;
        TensorBase *lm_head_input = buffers_.layer_buffers.normalized;
        std::string lm_head_dependency;
        if (auto custom_trunk_terminal = buildCustomMegakernelTrunkAndFinalNorm(
                graph, input, embed_output, prev_node, total_tokens, device))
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
        prev_node = addEmbeddingTrunkExpansion(graph, embed_output,
            buffers_.current_hidden, prev_node, total_tokens, device);

        const int *position_ids =
            validatedHostPositionRows(input, "Qwen standard forward graph");

        // Check if we have layer weight accessor
        if (!hasLayerWeightSource())
        {
            LOG_ERROR("[QwenGraphBase] Layer weight accessor not set!");
            throw std::runtime_error("QwenStandardGraph layer weight accessor not initialized");
        }

        // Track 9: When ordinary single-request QFN prefill discards all non-terminal
        // token logits AND blk.48 MTP shifted prefill does not consume Layer-last rows
        // 0..seq_len-2, trim the terminal layer's HC attention write, FFN/MoE, HC FFN
        // write, Terminal HC read, and FinalRMSNorm to ONLY the final live token row.
        // CRITICAL GUARD: never trim when compute_all_position_logits, row-indexed
        // logits, MTP, or any terminal-hidden consumer is active.
        const int terminal_layer_idx = config_.n_layers - 1;
        const bool terminal_layer_m1_rocm_qualified =
            device.is_rocm() &&
            input.sequence_lengths_device != nullptr &&
            config_.moe.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
            config_.moe.routed_expert_plan &&
            config_.moe.routed_expert_plan->usesGFX906MI50Kernels() &&
            !hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan) &&
            config_.flash_next &&
            config_.flash_next->hasRetainedM1HCFFNSources(terminal_layer_idx) &&
            qfnRetainedM1HCFFNEnabled(true) &&
            !config_.qfn_hc_norm_q8_candidate &&
            !config_.qfn_hc_short_k_read_candidate &&
            !config_.qfn_hc_down_publish_candidate &&
            !config_.qfn_hidden_q8_reuse_candidate;
        const bool terminal_layer_m1_cuda_qualified =
            device.is_cuda() &&
            input.sequence_lengths_device != nullptr &&
            config_.moe.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
            config_.moe.routed_expert_plan &&
            hasStationaryTensorShardTopology(*config_.moe.routed_expert_plan) &&
            !hasMappedGPUCPUIntermediateShardTopology(*config_.moe.routed_expert_plan) &&
            config_.flash_next &&
            !config_.qfn_hc_norm_q8_candidate &&
            !config_.qfn_hc_short_k_read_candidate &&
            !config_.qfn_hc_down_publish_candidate &&
            !config_.qfn_hidden_q8_reuse_candidate;
        const bool can_trim_terminal_layer_prefill =
            terminal_layer_idx >= 0 &&
            static_cast<bool>(config_.flash_next) &&
            input.execution_phase == ForwardExecutionPhase::Prefill &&
            (input.execution_role == ForwardExecutionRole::MainInference ||
             input.execution_role == ForwardExecutionRole::MTPCondition) &&
            input.seq_len > 1 &&
            input.batch_size == 1 &&
            !config_.compute_all_position_logits &&
            !config_.compute_row_indexed_logits &&
            !config_.live_mtp_request_batch_condition &&
            !config_.mtp.enabled &&
            !input.shifted_mtp_prefill.has_value() &&
            !input.mtp_main_terminal_hidden.has_value() &&
            !input.mtp_main_terminal_logits.has_value() &&
            !config_.isHybridQ16() &&
            buffers_.layer_buffers.get(BufferId::QFN_HC_NORMALIZED) != nullptr &&
            buffers_.layer_buffers.normalized != nullptr &&
            buffers_.layer_buffers.get(BufferId::QFN_HC_READ_LOGITS) != nullptr &&
            (terminal_layer_m1_rocm_qualified || terminal_layer_m1_cuda_qualified);

        // Build complete graphs for each layer
        for (int layer = 0; layer < config_.n_layers; ++layer)
        {
            prev_node=addModelLayerInput(graph,input,layer,device,prev_node,*invocation_prefix);
            // Get layer weights
            auto category_started = setup_timing.begin();
            LayerWeights layer_weights = layerWeightsForGraph(layer);
            setup_timing.end(0, category_started);
            category_started = setup_timing.begin();

            // Build attention graph for this layer
            // Pass sequence_lengths for proper batch-aware attention masking
            ComputeGraph attn_graph = buildAttentionGraph(
                layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                input.batch_size, input.kv_cache, position_ids, device,
                input.sequence_lengths, input.position_ids_device,
                input.sequence_lengths_device);

            setup_timing.end(1, category_started);
            category_started = setup_timing.begin();

            // Get the terminal node of attention sub-graph
            std::string attn_last = attn_graph.terminalNode();
            if (attn_last.empty())
                attn_last = prev_node;

            // Merge attention graph, connecting to previous node
            graph.merge(std::move(attn_graph), prev_node);

            setup_timing.end(3, category_started);
            category_started = setup_timing.begin();

            std::string ffn_boundary = attn_last;
            bool trimmed_this_layer = false;
            if (can_trim_terminal_layer_prefill && layer == terminal_layer_idx)
            {
                const auto *write_node = graph.getNode(attn_last);
                const auto *write_stage =
                    write_node ? dynamic_cast<const Qwen4ExpPrimitiveStage *>(write_node->stage.get()) : nullptr;
                const auto *write_op =
                    write_stage ? std::get_if<Qwen4ExpPrimitiveStage::ResidualWrite>(&write_stage->getParams().operation)
                                : nullptr;
                if (write_op &&
                    write_op->residual.tensor && write_op->block.tensor &&
                    write_op->gateLogits.tensor && write_op->output.tensor &&
                    write_op->residual.byteOffset == 0 && write_op->block.byteOffset == 0 &&
                    write_op->gateLogits.byteOffset == 0 && write_op->output.byteOffset == 0)
                {
                    const auto saved_write_op = *write_op;
                    const std::string layer_prefix = "layer" + std::to_string(layer) + "_";
                    auto *scratch_trunk = buffers_.layer_buffers.get(BufferId::QFN_HC_NORMALIZED);
                    auto *scratch_attn = buffers_.layer_buffers.normalized;
                    auto *scratch_gates = buffers_.layer_buffers.get(BufferId::QFN_HC_READ_LOGITS);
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
                        p.selection_policy =
                            HiddenStateRowSelectStage::SelectionPolicy::DeviceResidentRequestLength;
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

                    // Replace the 512-row terminal hc_attn_write stage in place (preserving its
                    // exact node name and upstream edges from attn_allreduce & hc_attn_inject
                    // so RetainedROCmPrefillQSA still exports hc_attn_inject cleanly).
                    auto *mutable_write_node = graph.getNode(attn_last);
                    mutable_write_node->stage =
                        makeLiveRowSelect(saved_write_op.residual.tensor, saved_write_op.residual.buffer,
                                          scratch_trunk, BufferId::QFN_HC_NORMALIZED, config_.residualWidth());

                    const std::string hidden_commit = layer_prefix + "trim_hidden_commit";
                    const std::string attn_stage = layer_prefix + "trim_attn_stage";
                    const std::string attn_commit = layer_prefix + "trim_attn_commit";
                    const std::string gates_stage = layer_prefix + "trim_gates_stage";
                    const std::string gates_commit = layer_prefix + "trim_gates_commit";
                    const std::string trimmed_write = layer_prefix + "hc_attn_write_trimmed";

                    graph.addNode(hidden_commit,
                                  makeRow0Commit(scratch_trunk, BufferId::QFN_HC_NORMALIZED,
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
                                                    scratch_gates, BufferId::QFN_HC_READ_LOGITS, 4),
                                  device);
                    graph.addDependency(gates_stage, attn_commit);

                    graph.addNode(gates_commit,
                                  makeRow0Commit(scratch_gates, BufferId::QFN_HC_READ_LOGITS,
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

                    ffn_boundary = trimmed_write;
                    trimmed_this_layer = true;
                    terminal_layer_trimmed = true;
                }
            }

            // Build FFN graph for this layer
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
                ffn_graph = buildFFNGraph(
                    layer_weights, buffers_.layer_buffers, layer, /*seq_len=*/1,
                    /*batch_size=*/1, device,
                    input.device_state_publication_stream,
                    /*sequence_lengths_device=*/nullptr,
                    /*position_ids_device=*/nullptr);
            }
            else
            {
                ffn_graph = buildFFNGraph(
                    layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                    input.batch_size, device,
                    input.device_state_publication_stream,
                    input.sequence_lengths_device,
                    static_cast<const int32_t *>(input.position_ids_device));
            }

            setup_timing.end(2, category_started);
            category_started = setup_timing.begin();

            // Get the terminal node of FFN sub-graph
            std::string ffn_last = ffn_graph.terminalNode();
            if (ffn_last.empty())
                ffn_last = ffn_boundary;

            // Merge FFN graph, connecting to attention terminal (or trimmed 1-row write)
            graph.merge(std::move(ffn_graph), ffn_boundary);
            postLayerComposition(graph, {layer, device, prev_node, ffn_boundary, ffn_last});

            // Use the determined FFN terminal as the prev node for next layer
            prev_node = ffn_last;
            setup_timing.end(3, category_started);
        }

        // A trimmed terminal layer already reduced its FFN to the one live row.
        // Normalize only that row; every other terminal uses the shared helper.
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
                /*sequence_lengths_device=*/nullptr);
            lm_head_input = buffers_.layer_buffers.normalized;
            lm_head_dependency = prev_node;
        }
        else
        {
            auto head = addTerminalHeadInputToGraph(graph, input, prev_node, device);
            lm_head_input = head.rows;
            lm_head_dependency = std::move(head.producer);
        }
        } // end else (standard Qwen trunk + final norm)

        // -------------------------------------------------------------------------
        // Stage 4: LM Head (with optional Column-Parallel + AllGather)
        // -------------------------------------------------------------------------
        // When lm_head_column_parallel is enabled:
        // - LM head weight is sharded by vocab: [vocab_local, d_model]
        // - LM head outputs to buffers_.logits_local: [seq_len, vocab_local]
        // - AllGather collects to buffers_.logits: [seq_len, vocab_size]
        // -------------------------------------------------------------------------
        bool use_column_parallel =
            useColumnParallelLMHeadForGraph(buffers_.logits_local);

        // Determine output buffer and vocab size for LM head stage
        TensorBase *lm_head_output = use_column_parallel ? buffers_.logits_local : buffers_.logits;
        int lm_head_vocab_size = use_column_parallel ? config_.vocab_local : config_.vocab_size;

        LOG_DEBUG("[QwenGraphBase] LM head in buildFullForwardGraph: use_column_parallel="
                  << use_column_parallel << " lm_head_vocab_size=" << lm_head_vocab_size);

        const LMHeadInputLayout lm_layout = terminal_layer_trimmed
            ? LMHeadInputLayout{
                .seq_len = 1,
                .input_buffer_id = BufferId::NORMALIZED,
                .compute_all_positions = false,
                .use_prefill_replay_row_offset = false,
                .verifier_rows = std::nullopt,
              }
            : describeLMHeadInputLayout(config_, buffers_.layer_buffers, lm_head_input, total_tokens,
                projectionVerifierRows(device, input.seq_len, input.batch_size, input.sequence_lengths_device));

        LMHeadStage::Params lm_params;
        // Feed LM head from final RMSNorm, bucket one-row scratch, or compact
        // verifier rows. The layout helper keeps the row count and BufferId
        // contract synchronized.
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
        lm_params.bias_tensor = nullptr; // Qwen2 has no LM head bias
        lm_params.device_id = config_.default_device;
        lm_params.prepared_store = prepared_weight_store_;
        lm_params.input_buffer_id = lm_layout.input_buffer_id;
        lm_params.output_buffer_id = logitsBufferId(
            use_column_parallel,
            lm_layout.compute_all_positions);
        lm_params.use_prefill_replay_row_offset = lm_layout.use_prefill_replay_row_offset;
        lm_params.verifier_row_range = lm_layout.verifier_rows;
        lm_params.compute_all_positions = lm_layout.compute_all_positions;
        lm_params.force_decode_equivalent_verifier_prefill =
            shouldForceDecodeEquivalentLMHeadVerifierPrefill(
                config_,
                device,
                lm_layout);

        // Phase 5: Compact shard-local argmax + 8B/row AllGather for greedy MTP verifier or ordinary M=1
        const auto lm_terminal_collective = terminalLogitsCollective(use_column_parallel);
        const auto lm_gather_rows = lm_layout.compute_all_positions
            ? lm_layout.verifier_rows.value_or(DeviceRowRange::fullyActive(lm_layout.seq_len))
            : DeviceRowRange::fullyActive(1);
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
        const bool use_ordinary_shard_argmax =
            device.is_gpu() &&
            lm_terminal_collective == MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather &&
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
                .vocab_offset = config_.tp_device_idx * config_.vocab_local,
                .argmax_partial_values_device = binding.argmax_partial_values_device,
                .argmax_partial_indices_device = binding.argmax_partial_indices_device,
                .argmax_partial_capacity = binding.argmax_partial_capacity,
                .pairs_output_buffer_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
            };
        }

        const bool use_ordinary_shadow_screen =
            use_fused_ordinary_lm_head_argmax &&
            (!lm_layout.verifier_rows.has_value() || !lm_layout.verifier_rows->countOwner()) &&
            config_.tp_ctx && config_.tp_ctx->degree() > 1 &&
            LMHeadStage::isPreparedWeightEligibleForShadowScreen(
                config_.lm_head_shadow_screen_policy,
                prepared_weight_store_,
                lm_params.prepared_ref,
                lm_params.serial_equivalent_partition_width,
                lm_params.bias_tensor);
        if (use_ordinary_shadow_screen)
        {
            auto screen_params = lm_params;
            screen_params.fused_shard_local_argmax->shadow_phase =
                LMHeadStage::ShadowScreenPhase::ScreenAndSeed;
            graph.addNode("lm_head_shadow_screen",
                          ComputeStageFactory::createLMHead(screen_params),
                          device);
            graph.addDependency("lm_head_shadow_screen", lm_head_dependency);
            const std::string seed_gathered = addTerminalLogitsCollectiveToGraph(graph, "lm_head_shadow_screen", {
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
            lm_params.fused_shard_local_argmax->shadow_gather_offset_floats = static_cast<int>(
                NativeVocabularyAllGatherStage::shardArgmaxGatherOffsetFloats(lm_gather_rows.capacity()));
            graph.addNode("lm_head",
                          ComputeStageFactory::createLMHead(lm_params),
                          device);
            graph.addDependency("lm_head", seed_gathered);
        }
        else
        {
            graph.addNode("lm_head",
                          ComputeStageFactory::createLMHead(lm_params),
                          device);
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

        prev_node = addMTPVerifierOutcomeToGraph(
            graph,
            prev_node,
            graphLMHeadOutput(use_column_parallel),
            lm_layout.seq_len,
            device);

        prev_node = maybeAddShiftedMTPPrefillTransaction(
            graph,
            input,
            prev_node,
            device);
        prev_node = maybeAddMTPMainTerminalHiddenPublication(
            graph,
            input,
            prev_node,
            device);
        prev_node = maybeAddMTPMainTerminalLogitsPublication(graph, input, prev_node,
            device, use_column_parallel, lm_layout.compute_all_positions);
        postForwardGraphComposition(graph, input, device, 0, config_.n_layers);
        sealInferenceTransactionGraph(graph, prev_node);

        // Preserve original graph semantic output for immediate scalar/batch sampling.
        output.logits = graphLMHeadOutput(use_column_parallel);

        LOG_DEBUG("[QwenGraphBase] Built full forward graph with "
                  << graph.size() << " nodes");

        invocation_prefix->requireConsumed();
        setup_timing.finish(graph.size());
        return graph;
    }

    // =========================================================================
    // Partial Forward Graph Building (Pipeline Parallelism)
    // =========================================================================

    ComputeGraph QwenGraphBase::buildPartialForwardGraph(
        const ForwardInput &input,
        ForwardOutput &output,
        int first_layer,
        int last_layer,
        bool has_embedding,
        bool has_lm_head)
    {
        ForwardInputConstructionScope model_input_scope(*this,input);
        PrefillCollectiveRowsScope collective_rows_scope(*this,input);
        ForwardExecutionPhaseScope execution_phase_scope(*this,input.execution_phase);
        const int total_tokens = input.batch_size * input.seq_len;
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);

        LOG_DEBUG("[QwenGraphBase] Building partial forward graph: "
                  << "batch_size=" << input.batch_size
                  << ", seq_len=" << input.seq_len
                  << ", layers=[" << first_layer << ", " << last_layer << ")"
                  << ", has_embedding=" << has_embedding
                  << ", has_lm_head=" << has_lm_head);

        // Validate layer range against total model layers (not local PP stage count)
        int max_layers = config_.total_n_layers > 0 ? config_.total_n_layers : config_.n_layers;
        if (first_layer < 0 || last_layer > max_layers || first_layer >= last_layer)
        {
            LOG_ERROR("[QwenGraphBase] Invalid layer range: [" << first_layer << ", " << last_layer
                                                               << ") for model with " << max_layers << " total layers");
            throw std::invalid_argument("Invalid layer range for partial forward graph");
        }

        // Validate required weights based on configuration
        if (has_embedding && !modelEmbeddingTable())
        {
            LOG_ERROR("[QwenGraphBase] Embedding weights required but not set");
            throw std::runtime_error("QwenStandardGraph embedding weights not initialized");
        }
        if (has_lm_head && ((!config_.usesResidualTrunk() && !modelFinalNorm()) || !modelLMHead()))
        {
            LOG_ERROR("[QwenGraphBase] LM head weights required but not set");
            throw std::runtime_error("QwenStandardGraph LM head weights not initialized");
        }
        if (!hasLayerWeightSource())
        {
            LOG_ERROR("[QwenGraphBase] Layer weight accessor not set");
            throw std::runtime_error("QwenStandardGraph layer weight accessor not initialized");
        }

        // Validate buffers
        if (has_embedding && !buffers_.current_hidden && !buffers_.layer_buffers.residual)
        {
            LOG_ERROR("[QwenGraphBase] Hidden buffer required for embedding output");
            throw std::runtime_error("QwenStandardGraph hidden buffer not initialized");
        }
        if (has_lm_head && !buffers_.logits)
        {
            LOG_ERROR("[QwenGraphBase] Logits buffer required for LM head output");
            throw std::runtime_error("QwenStandardGraph logits buffer not initialized");
        }

        DeviceId device = config_.default_device;

        ComputeGraph graph;
        auto invocation_prefix=addModelInvocationPrefix(graph,input,config_.default_device,ModelInvocationShape::Partial);
        std::string prev_node;

        // -------------------------------------------------------------------------
        // Stage 1: Embedding Lookup (optional - only for first PP stage)
        // -------------------------------------------------------------------------
        if (has_embedding)
        {
            // For HybridQ16 mode: output to Q16_1 residual buffer (the residual stream)
            // For other modes: output to FP32 current_hidden
            TensorBase *embed_output = (buffers_.layer_buffers.residual && config_.isHybridQ16())
                                           ? buffers_.layer_buffers.residual
                                           : buffers_.current_hidden;

            embed_output = embeddingDestination(embed_output);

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
            embed_params.output_buffer_id = embeddingBufferId();
            embed_params.mpi_ctx = mpi_ctx_.get();
            embed_params.prepared_ref = preparedRefForGraphWeight(modelEmbeddingBinding(), config_.default_device);
            embed_params.prepared_store = prepared_weight_store_;

            graph.addNode("embedding",
                          ComputeStageFactory::createEmbedding(embed_params),
                          device);
            if(!invocation_prefix->terminal().empty())graph.addDependency("embedding",invocation_prefix->terminal());
            prev_node = "embedding";

            // Stage 1b: Embedding AllReduce (vocab-parallel embedding sharding)
            // When embedding is column-parallel sharded, each device holds
            // vocab_size/tp_degree rows. Tokens outside the local range produce zeros.
            // AllReduce(sum) combines the partial results.
            const bool embedding_is_sharded = usesVocabParallelEmbeddingForCurrentGraph();
            if (embedding_is_sharded && needsTPAllreduce())
            {
                size_t allreduce_count = static_cast<size_t>(total_tokens) * config_.d_model;
                auto allreduce_stage = createTPAllreduceStage(
                    embed_output, allreduce_count, device, -1,
                    /*is_attention=*/false, "embedding_allreduce",
                    embeddingBufferId());
                if (allreduce_stage)
                {
                    graph.addNode("embedding_allreduce", std::move(allreduce_stage), device);
                    graph.addDependency("embedding_allreduce", "embedding");
                    prev_node = "embedding_allreduce";
                }
            }
            prev_node = addEmbeddingTrunkExpansion(graph, embed_output,
                buffers_.current_hidden, prev_node, total_tokens, device);
        }
        else if (input.external_hidden_state)
        {
            // -----------------------------------------------------------------
            // PP middle/final stage: the execution engine has already handed the
            // external activation to this graph's working buffer through
            // TransferEngine. Graph construction only declares the layer DAG;
            // it must never materialize or move tensor contents itself.
            // -----------------------------------------------------------------
            TensorBase *working_buffer = (buffers_.layer_buffers.residual && config_.isHybridQ16())
                                             ? buffers_.layer_buffers.residual
                                             : buffers_.current_hidden;

            if (input.external_hidden_state != working_buffer)
            {
                LOG_TRACE(
                    "[QwenGraphBase] PP external activation was prepared in the "
                    "graph working buffer before declarative graph construction");
            }
            else
            {
                LOG_DEBUG("[QwenGraphBase] PP middle stage: external hidden state IS working buffer, no copy needed");
            }
            // No prev_node set - first layer will have no dependencies
        }
        else if (!has_embedding)
        {
            LOG_ERROR("[QwenGraphBase] PP stage without embedding requires external_hidden_state input");
            throw std::runtime_error("PP stage without embedding requires external_hidden_state");
        }

        beginForwardGraphSpecialization(config_.default_device);

        // -------------------------------------------------------------------------
        // Stage 2: Transformer Layers (subset for this PP stage)
        // -------------------------------------------------------------------------
        const int *position_ids =
            validatedHostPositionRows(input, "Qwen partial pipeline forward graph");

        // Build graphs for assigned layer range [first_layer, last_layer)
        for (int layer = first_layer; layer < last_layer; ++layer)
        {
            prev_node=addModelLayerInput(graph,input,layer,device,prev_node,*invocation_prefix);
            // Get layer weights
            LayerWeights layer_weights = layerWeightsForGraph(layer);

            // Build attention graph for this layer
            ComputeGraph attn_graph = buildAttentionGraph(
                layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                input.batch_size, input.kv_cache, position_ids, device,
                input.sequence_lengths, input.position_ids_device,
                input.sequence_lengths_device);

            // Get the terminal node of attention sub-graph
            std::string attn_last = attn_graph.terminalNode();
            if (attn_last.empty())
                attn_last = prev_node;

            // Merge attention graph, connecting to previous node
            if (!prev_node.empty())
            {
                graph.merge(std::move(attn_graph), prev_node);
            }
            else
            {
                // First layer without embedding: merge directly
                // The attention graph root nodes have no dependencies initially
                for (const auto &root : attn_graph.getRootNodes())
                {
                    // Move all nodes from attn_graph to main graph
                }
                graph.merge(std::move(attn_graph), "");
            }

            // Build FFN graph for this layer
            ComputeGraph ffn_graph = buildFFNGraph(
                layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                input.batch_size, device,
                input.device_state_publication_stream,
                input.sequence_lengths_device,
                static_cast<const int32_t *>(input.position_ids_device));

            // Get the terminal node of FFN sub-graph
            std::string ffn_last = ffn_graph.terminalNode();
            if (ffn_last.empty())
                ffn_last = attn_last;

            // Merge FFN graph, connecting to attention terminal
            graph.merge(std::move(ffn_graph), attn_last);
            postLayerComposition(graph, {layer, device, prev_node, attn_last, ffn_last});

            // Use the determined FFN terminal as the prev node for next layer
            prev_node = ffn_last;
        }

        // -------------------------------------------------------------------------
        // Stage 3: Final RMSNorm + LM Head (optional - only for final PP stage)
        // -------------------------------------------------------------------------
        if (has_lm_head)
        {
            const auto [lm_head_input, lm_head_dependency] = addTerminalHeadInputToGraph(graph, input, prev_node, device);

            // LM Head (with optional Column-Parallel + AllGather)
            bool use_column_parallel =
                useColumnParallelLMHeadForGraph(buffers_.logits_local);

            TensorBase *lm_head_output = use_column_parallel ? buffers_.logits_local : buffers_.logits;
            int lm_head_vocab_size = use_column_parallel ? config_.vocab_local : config_.vocab_size;

            LOG_DEBUG("[QwenGraphBase] LM head in buildPartialForwardGraph: use_column_parallel="
                      << use_column_parallel << " lm_head_vocab_size=" << lm_head_vocab_size);

            const LMHeadInputLayout lm_layout =
                describeLMHeadInputLayout(config_, buffers_.layer_buffers, lm_head_input, total_tokens,
                    projectionVerifierRows(device, input.seq_len, input.batch_size, input.sequence_lengths_device));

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
            lm_params.output_buffer_id = logitsBufferId(
                use_column_parallel,
                lm_layout.compute_all_positions);
            lm_params.use_prefill_replay_row_offset = lm_layout.use_prefill_replay_row_offset;
            lm_params.verifier_row_range = lm_layout.verifier_rows;
            lm_params.compute_all_positions = lm_layout.compute_all_positions;
            lm_params.force_decode_equivalent_verifier_prefill =
                shouldForceDecodeEquivalentLMHeadVerifierPrefill(
                    config_,
                    device,
                    lm_layout);

            // Compact shard-local argmax + 8B/row AllGather for greedy MTP verifier or ordinary M=1
            const auto lm_terminal_collective = terminalLogitsCollective(use_column_parallel);
            const auto lm_gather_rows = lm_layout.compute_all_positions
                ? lm_layout.verifier_rows.value_or(DeviceRowRange::fullyActive(lm_layout.seq_len))
                : DeviceRowRange::fullyActive(1);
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
            const bool use_ordinary_shard_argmax =
                device.is_gpu() &&
                lm_terminal_collective == MTPTerminalLogitsCollective::NativeLocalVocabularyAllGather &&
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
                    .vocab_offset = config_.tp_device_idx * config_.vocab_local,
                    .argmax_partial_values_device = binding.argmax_partial_values_device,
                    .argmax_partial_indices_device = binding.argmax_partial_indices_device,
                    .argmax_partial_capacity = binding.argmax_partial_capacity,
                    .pairs_output_buffer_id = gatheredLogitsBufferId(lm_layout.compute_all_positions),
                };
            }

            const bool use_ordinary_shadow_screen =
                use_fused_ordinary_lm_head_argmax &&
                (!lm_layout.verifier_rows.has_value() || !lm_layout.verifier_rows->countOwner()) &&
                config_.tp_ctx && config_.tp_ctx->degree() > 1 &&
                LMHeadStage::isPreparedWeightEligibleForShadowScreen(
                    config_.lm_head_shadow_screen_policy,
                    prepared_weight_store_,
                    lm_params.prepared_ref,
                    lm_params.serial_equivalent_partition_width,
                    lm_params.bias_tensor);
            if (use_ordinary_shadow_screen)
            {
                auto screen_params = lm_params;
                screen_params.fused_shard_local_argmax->shadow_phase =
                    LMHeadStage::ShadowScreenPhase::ScreenAndSeed;
                graph.addNode("lm_head_shadow_screen",
                              ComputeStageFactory::createLMHead(screen_params),
                              device);
                graph.addDependency("lm_head_shadow_screen", lm_head_dependency);
                const std::string seed_gathered = addTerminalLogitsCollectiveToGraph(graph, "lm_head_shadow_screen", {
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
                lm_params.fused_shard_local_argmax->shadow_gather_offset_floats = static_cast<int>(
                    NativeVocabularyAllGatherStage::shardArgmaxGatherOffsetFloats(lm_gather_rows.capacity()));
                graph.addNode("lm_head",
                              ComputeStageFactory::createLMHead(lm_params),
                              device);
                graph.addDependency("lm_head", seed_gathered);
            }
            else
            {
                graph.addNode("lm_head",
                              ComputeStageFactory::createLMHead(lm_params),
                              device);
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

            prev_node = addMTPVerifierOutcomeToGraph(
                graph,
                prev_node,
                graphLMHeadOutput(use_column_parallel),
                lm_layout.seq_len,
                device);

            prev_node = maybeAddShiftedMTPPrefillTransaction(
                graph,
                input,
                prev_node,
                device);
            prev_node = maybeAddMTPMainTerminalHiddenPublication(
                graph,
                input,
                prev_node,
                device);
            prev_node = maybeAddMTPMainTerminalLogitsPublication(graph, input, prev_node,
                device, use_column_parallel, lm_layout.compute_all_positions);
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
            // Non-final PP stage: output hidden states directly
            // The residual buffer contains the hidden states after the last layer
            output.hidden = (config_.isHybridQ16() && buffers_.layer_buffers.residual)
                                ? buffers_.layer_buffers.residual
                                : buffers_.current_hidden;
            output.logits = nullptr;
        }

        LOG_DEBUG("[QwenGraphBase] Built partial forward graph with "
                  << graph.size() << " nodes for layers [" << first_layer << ", " << last_layer << ")");

        postForwardGraphComposition(graph, input, device, first_layer, last_layer);
        if (has_lm_head)
        {
            sealInferenceTransactionGraph(graph, prev_node);
        }
        invocation_prefix->requireConsumed();
        return graph;
    }

    // =========================================================================
    // Unified Pipeline Graph Building (PP + TP Composition)
    // =========================================================================

    ComputeGraph QwenGraphBase::buildUnifiedPipelineGraph(
        const ForwardInput &input,
        ForwardOutput &output)
    {
        ForwardInputConstructionScope model_input_scope(*this,input);
        // =====================================================================
        // 1. Validate prerequisites
        // =====================================================================
        if (!config_.pipeline_config)
        {
            LOG_ERROR("[QwenGraphBase] buildUnifiedPipelineGraph called without pipeline_config");
            throw std::runtime_error("pipeline_config required for unified PP graph");
        }

        std::string validation_error;
        if (!config_.pipeline_config->validate(&validation_error))
        {
            LOG_ERROR("[QwenGraphBase] Invalid pipeline_config: " << validation_error);
            throw std::runtime_error("Invalid pipeline_config: " + validation_error);
        }

        LOG_DEBUG("[QwenGraphBase] Building unified pipeline graph: "
                  << config_.pipeline_config->numStages() << " PP stages, "
                  << "batch_size=" << input.batch_size
                  << ", seq_len=" << input.seq_len);

        // Validate weights
        if (!hasLayerWeightSource())
        {
            LOG_ERROR("[QwenGraphBase] Layer weight accessor not set");
            throw std::runtime_error("QwenStandardGraph layer weight accessor not initialized");
        }

        // =====================================================================
        // 2. Prepare execution context
        // =====================================================================
        ComputeGraph graph;
        auto invocation_prefix=addModelInvocationPrefix(graph,input,config_.default_device,ModelInvocationShape::UnifiedPipeline);
        std::string prev_node;
        int total_tokens = input.batch_size * input.seq_len;

        const int *position_ids =
            validatedHostPositionRows(input, "Qwen unified pipeline forward graph");

        // =====================================================================
        // 3. Iterate over PP stages
        // =====================================================================
        for (const auto &pp_stage : config_.pipeline_config->pp_stages)
        {
            LOG_DEBUG("[QwenGraphBase] Building PP stage " << pp_stage.stage_id
                                                           << " (" << pp_stage.domain_name << "): layers ["
                                                           << pp_stage.first_layer << ", " << pp_stage.last_layer << ")"
                                                           << " has_embedding=" << pp_stage.has_embedding
                                                           << " has_lm_head=" << pp_stage.has_lm_head);

            // -----------------------------------------------------------------
            // 3a. Get domain config for this stage
            // -----------------------------------------------------------------
            const TPDomainConfig *domain = config_.pipeline_config->getDomainForStage(pp_stage.stage_id);
            if (!domain)
            {
                LOG_ERROR("[QwenGraphBase] Domain not found for stage " << pp_stage.stage_id
                                                                        << " (domain_name=" << pp_stage.domain_name << ")");
                throw std::runtime_error("Domain not found for PP stage " +
                                         std::to_string(pp_stage.stage_id));
            }

            // Get device and TP context for this stage
            DeviceId stage_device = domain->primaryDevice();
            ITPContext *stage_tp_ctx = nullptr;
            auto tp_it = config_.domain_tp_contexts.find(pp_stage.domain_name);
            if (tp_it != config_.domain_tp_contexts.end())
            {
                stage_tp_ctx = tp_it->second;
            }

            LOG_DEBUG("[QwenGraphBase] Stage " << pp_stage.stage_id
                                               << " device=" << stage_device.to_string()
                                               << " has_tp_ctx=" << (stage_tp_ctx != nullptr));

            // -----------------------------------------------------------------
            // 3b. Build embedding if this is the first stage
            // -----------------------------------------------------------------
            if (pp_stage.has_embedding)
            {
                if (!modelEmbeddingTable())
                {
                    LOG_ERROR("[QwenGraphBase] Embedding weights required but not set");
                    throw std::runtime_error("Embedding weights not initialized for unified PP graph");
                }

                // For HybridQ16 mode: output to Q16_1 residual buffer
                // For other modes: output to FP32 current_hidden
                TensorBase *embed_output = buffers_.layer_buffers.residual &&
                                                   config_.isHybridQ16()
                                               ? buffers_.layer_buffers.residual
                                               : buffers_.current_hidden;

                embed_output = embeddingDestination(embed_output);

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

                graph.addNode("embedding",
                              ComputeStageFactory::createEmbedding(embed_params),
                              stage_device);
                prev_node = "embedding";

                if (usesVocabParallelEmbeddingForCurrentGraph() && needsTPAllreduce())
                {
                    const size_t allreduce_count = static_cast<size_t>(total_tokens) * config_.d_model;
                    auto allreduce_stage = createTPAllreduceStage(
                        embed_output,
                        allreduce_count,
                        stage_device,
                        -1,
                        /*is_attention=*/false,
                        "embedding_allreduce",
                        embeddingBufferId());
                    if (allreduce_stage)
                    {
                        graph.addNode("embedding_allreduce", std::move(allreduce_stage), stage_device);
                        graph.addDependency("embedding_allreduce", "embedding");
                        prev_node = "embedding_allreduce";
                    }
                }

                prev_node = addEmbeddingTrunkExpansion(graph, embed_output,
                    buffers_.current_hidden, prev_node, total_tokens, stage_device);

                LOG_DEBUG("[QwenGraphBase] Added embedding stage on device " << stage_device.to_string());
            }

            // -----------------------------------------------------------------
            // 3c. Build layers for this PP stage
            // -----------------------------------------------------------------
            // RAII guard for config overrides — ensures exception-safe restoration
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
                prev_node=addModelLayerInput(graph,input,layer,stage_device,prev_node,*invocation_prefix);
                // Get layer weights
                LayerWeights layer_weights = layerWeightsForGraph(layer);

                // Get KV cache for this stage's device (PP-aware)
                IKVCache *layer_kv_cache = input.getKVCacheForDevice(stage_device);

                // Build attention graph with stage_device
                ComputeGraph attn_graph = buildAttentionGraph(
                    layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                    input.batch_size, layer_kv_cache, position_ids, stage_device,
                    input.sequence_lengths, input.position_ids_device,
                    input.sequence_lengths_device);

                // Get the terminal node of attention sub-graph
                std::string attn_last = attn_graph.terminalNode();
                if (attn_last.empty())
                    attn_last = prev_node;

                // Merge attention graph
                if (!prev_node.empty())
                {
                    graph.merge(std::move(attn_graph), prev_node);
                }
                else
                {
                    graph.merge(std::move(attn_graph), "");
                }

                // Build FFN graph
                ComputeGraph ffn_graph = buildFFNGraph(
                    layer_weights, buffers_.layer_buffers, layer, input.seq_len,
                    input.batch_size,
                    stage_device,
                    input.device_state_publication_stream,
                    input.sequence_lengths_device,
                    static_cast<const int32_t *>(
                        input.position_ids_device));

                // Get the terminal node of FFN sub-graph
                std::string ffn_last = ffn_graph.terminalNode();
                if (ffn_last.empty())
                    ffn_last = attn_last;

                // Merge FFN graph
                graph.merge(std::move(ffn_graph), attn_last);
                postLayerComposition(graph, {layer, stage_device, prev_node, attn_last, ffn_last});

                prev_node = ffn_last;
            }

            // ConfigGuard restores config_ automatically at scope exit

            // -----------------------------------------------------------------
            // 3d. Insert PP transfer stage if not the last PP stage
            // -----------------------------------------------------------------
            int next_stage_id = pp_stage.stage_id + 1;
            if (next_stage_id < config_.pipeline_config->numStages())
            {
                // Get PP context for this transfer
                auto pp_key = std::make_pair(pp_stage.stage_id, next_stage_id);
                ILocalPPContext *pp_ctx = nullptr;
                auto pp_it = config_.pp_contexts.find(pp_key);
                if (pp_it != config_.pp_contexts.end())
                {
                    pp_ctx = pp_it->second;
                }

                if (!pp_ctx)
                {
                    LOG_ERROR("[QwenGraphBase] PP context not found for transfer "
                              << pp_stage.stage_id << " -> " << next_stage_id);
                    throw std::runtime_error("PP context not found for stage transfer " +
                                             std::to_string(pp_stage.stage_id) + " -> " +
                                             std::to_string(next_stage_id));
                }

                // Get the hidden state buffer for transfer
                TensorBase *hidden_state = (config_.isHybridQ16() && buffers_.layer_buffers.residual)
                                               ? buffers_.layer_buffers.residual
                                               : buffers_.current_hidden;

                // Create LocalPPTransferStage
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

                std::string transfer_name = transfer_params.stage_name;

                graph.addNode(transfer_name,
                              std::make_unique<LocalPPTransferStage>(transfer_params),
                              stage_device); // Transfer stage starts on source device
                graph.addDependency(transfer_name, prev_node);

                prev_node = transfer_name;

                LOG_DEBUG("[QwenGraphBase] Added PP transfer: " << transfer_name
                                                                << " (source device=" << stage_device.to_string() << ")");
            }

            // -----------------------------------------------------------------
            // 3e. Build LM head if this is the last stage
            // -----------------------------------------------------------------
            if (pp_stage.has_lm_head)
            {
                if ((!config_.usesResidualTrunk() && !modelFinalNorm()) || !modelLMHead())
                {
                    LOG_ERROR("[QwenGraphBase] LM head weights required but not set");
                    throw std::runtime_error("LM head weights not initialized for unified PP graph");
                }

                const auto [lm_head_input, lm_head_dependency] = addTerminalHeadInputToGraph(
                    graph, input, prev_node, stage_device);

                // LM Head
                bool use_column_parallel = useColumnParallelLMHeadForGraph(buffers_.logits_local);
                TensorBase *lm_head_output = use_column_parallel ? buffers_.logits_local : buffers_.logits;
                int lm_head_vocab_size = use_column_parallel ? config_.vocab_local : config_.vocab_size;

                LOG_DEBUG("[QwenGraphBase] LM head in unified PP: use_column_parallel="
                          << use_column_parallel << " vocab_size=" << lm_head_vocab_size);

                const LMHeadInputLayout lm_layout =
                    describeLMHeadInputLayout(config_, buffers_.layer_buffers, lm_head_input, total_tokens,
                        projectionVerifierRows(stage_device, input.seq_len, input.batch_size, input.sequence_lengths_device));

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
                lm_params.output_buffer_id = logitsBufferId(
                    use_column_parallel,
                    lm_layout.compute_all_positions);
                lm_params.use_prefill_replay_row_offset = lm_layout.use_prefill_replay_row_offset;
                lm_params.verifier_row_range = lm_layout.verifier_rows;
                lm_params.compute_all_positions = lm_layout.compute_all_positions;
                lm_params.force_decode_equivalent_verifier_prefill =
                    shouldForceDecodeEquivalentLMHeadVerifierPrefill(
                        config_,
                        stage_device,
                        lm_layout);
                lm_params.lm_head_shadow_screen_policy = config_.lm_head_shadow_screen_policy;

                graph.addNode("lm_head",
                              ComputeStageFactory::createLMHead(lm_params),
                              stage_device);
                graph.addDependency("lm_head", lm_head_dependency);
                prev_node = "lm_head";

                // AllGather stage for column-parallel LM head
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
                    graph,
                    prev_node,
                    graphLMHeadOutput(use_column_parallel),
                    lm_layout.seq_len,
                    stage_device);

                prev_node = maybeAddShiftedMTPPrefillTransaction(
                    graph,
                    input,
                    prev_node,
                    stage_device);
                prev_node = maybeAddMTPMainTerminalHiddenPublication(
                    graph,
                    input,
                    prev_node,
                    stage_device);
                prev_node = maybeAddMTPMainTerminalLogitsPublication(graph, input, prev_node,
                    stage_device, use_column_parallel, lm_layout.compute_all_positions);
                output.logits = graphLMHeadOutput(use_column_parallel);
                sealInferenceTransactionGraph(graph, prev_node);

                LOG_DEBUG("[QwenGraphBase] Added LM head stage on device " << stage_device.to_string());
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

        LOG_DEBUG("[QwenGraphBase] Built unified pipeline graph with " << graph.size()
                                                                       << " nodes across " << config_.pipeline_config->numStages() << " PP stages");

        invocation_prefix->requireConsumed();
        return graph;
    }

    // =========================================================================
    // Schema-Based Graph Building (Phase 4d)
    // =========================================================================

    ComputeGraph QwenGraphBase::buildForwardGraphFromSchema(
        const ForwardInput &input,
        ForwardOutput &output)
    {
        const int total_tokens = input.batch_size * input.seq_len;
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);

        LOG_DEBUG("[QwenGraphBase] Building forward graph from schema: "
                  << "batch_size=" << input.batch_size
                  << ", seq_len=" << input.seq_len);

        // =====================================================================
        // Step 1: Create the declarative schema (via virtual dispatch)
        // =====================================================================
        GraphSchema schema = getSchema();

        // =====================================================================
        // Step 2: Build runtime configuration
        // =====================================================================
        GraphResolverConfig config = getResolverConfig(input.seq_len);
        config.batch_size = input.batch_size;

        // KV cache topology is declarative. The admitted request range owns
        // the graph-planning cursor; GPU cache contents remain device-owned and
        // must never be observed while constructing a graph.
        config.has_kv_cache = (input.kv_cache != nullptr);
        if (config.has_kv_cache)
        {
            config.cached_tokens = std::max(
                0,
                input.token_offset != 0
                    ? input.token_offset
                    : input.position_offset);
        }

        // Execution policy from debugEnv
        config.exec_policy = ExecutionPolicyFlags::fromDebugEnv();

        // =====================================================================
        // Step 3: Build TensorContext for name → tensor resolution
        // =====================================================================
        TensorContext tensors = buildTensorContext();

        // =====================================================================
        // Step 4: Resolve schema to concrete graph spec
        // =====================================================================
        GraphResolver resolver;
        ResolvedGraphSpec resolved = resolver.resolve(schema, config, tensors);

        LOG_DEBUG("[QwenGraphBase] Schema resolved: " << resolved.stages.size() << " stages"
                                                      << " (emitted=" << resolved.stats.stages_emitted
                                                      << ", skipped=" << resolved.stats.stages_skipped
                                                      << ", allreduce=" << resolved.stats.allreduce_inserted
                                                      << ", allgather=" << resolved.stats.allgather_inserted << ")");

        // =====================================================================
        // Step 5: Build the ComputeGraph
        // =====================================================================
        ComputeGraph graph = GraphBuilder::build(resolved);

        // Set output
        output.logits = graphLMHeadOutput(
            useColumnParallelLMHeadForGraph(buffers_.logits_local));

        LOG_DEBUG("[QwenGraphBase] Built schema-based forward graph with "
                  << graph.size() << " nodes");

        return graph;
    }

    ComputeGraph QwenGraphBase::buildEmbeddingGraph(
        const ForwardInput &input,
        TensorBase *output_hidden)
    {
        const int total_tokens = input.batch_size * input.seq_len;
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);

        LOG_DEBUG("[QwenGraphBase] Building embedding graph for "
                  << total_tokens << " tokens");

        ComputeGraph graph;
        TensorBase *embedding = embeddingDestination(output_hidden);
        std::string terminal = "embedding";

        EmbeddingStage::Params params;
        params.embed_table = modelEmbeddingTable();
        params.token_ids = input.token_ids;
        params.token_ids_device = input.token_ids_device;
        params.output = embedding;
        params.output_buffer_id = embeddingBufferId();
        params.num_tokens = total_tokens;
        params.d_model = config_.d_model;
        params.vocab_size = config_.vocab_size;
        params.vocab_offset = embeddingVocabOffsetForCurrentGraph(config_.default_device);
        params.local_vocab_size = modelEmbeddingTable() ? static_cast<int>(modelEmbeddingTable()->rows()) : 0;
        params.device_id = config_.default_device;
        params.prepared_ref = preparedRefForGraphWeight(modelEmbeddingBinding(), config_.default_device);
        params.prepared_store = prepared_weight_store_;

        graph.addNode("embedding",
                      ComputeStageFactory::createEmbedding(params),
                      config_.default_device);

        if (usesVocabParallelEmbeddingForCurrentGraph() && needsTPAllreduce())
        {
            const size_t allreduce_count = static_cast<size_t>(total_tokens) * config_.d_model;
            auto allreduce_stage = createTPAllreduceStage(
                embedding,
                allreduce_count,
                config_.default_device,
                -1,
                /*is_attention=*/false,
                "embedding_allreduce",
                embeddingBufferId());
            if (allreduce_stage)
            {
                graph.addNode("embedding_allreduce", std::move(allreduce_stage), config_.default_device);
                graph.addDependency("embedding_allreduce", "embedding");
                terminal = "embedding_allreduce";
            }
        }

        terminal = addEmbeddingTrunkExpansion(graph, embedding, output_hidden,
            terminal, total_tokens, config_.default_device);
        graph.setTerminalNode(terminal);
        return graph;
    }

    ComputeGraph QwenGraphBase::buildTransformerLayersGraph(
        TensorBase *input_hidden,
        IKVCache *kv_cache,
        const int *position_ids,
        const void *position_ids_device,
        DeviceId device)
    {
        (void)position_ids_device;
        LOG_DEBUG("[QwenGraphBase] Building transformer layers graph: "
                  << config_.n_layers << " layers");

        ComputeGraph graph;
        std::string prev_node;

        // Build placeholder nodes for layer sequencing
        for (int layer = 0; layer < config_.n_layers; ++layer)
        {
            std::string layer_name = "layer_" + std::to_string(layer);

            // Add node with nullptr stage - placeholder for sequencing
            graph.addNode(layer_name, nullptr, device);

            if (!prev_node.empty())
            {
                graph.addDependency(layer_name, prev_node);
            }

            prev_node = layer_name;
        }

        return graph;
    }

    ComputeGraph QwenGraphBase::buildLayerGraph(
        int layer_idx,
        TensorBase *input_hidden,
        IKVCache *kv_cache,
        const int *position_ids,
        const void *position_ids_device,
        DeviceId device)
    {
        (void)position_ids_device;
        LOG_DEBUG("[QwenGraphBase] Building layer " << layer_idx << " graph");

        ComputeGraph graph;
        graph.addNode("layer_" + std::to_string(layer_idx), nullptr, device);

        return graph;
    }

    ComputeGraph QwenGraphBase::buildLMHeadGraph(
        TensorBase *hidden_states,
        TensorBase *output_logits,
        int total_tokens,
        DeviceId device,
        TensorBase *logits_local)
    {
        DecodeReplicatedDenseScope decode_dense_scope(*this, total_tokens);

        LOG_DEBUG("[QwenGraphBase] Building LM head graph for " << total_tokens << " tokens"
                                                                << " lm_head_column_parallel=" << config_.lm_head_column_parallel
                                                                << " vocab_local=" << config_.vocab_local);

        ComputeGraph graph;
        const FinalProjectionPolicy final_projection =
            resolveFinalProjectionPolicy({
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
        if (config_.usesResidualTrunk())
        {
            head_rows = buffers_.layer_buffers.normalized;
            head_rows_id = BufferId::NORMALIZED;
            addBranchHeadRead(graph, hidden_states, head_rows, {}, total_tokens,
                              device, BufferId::HIDDEN_STATE);
        }
        else
        {
            // Final RMSNorm
            RMSNormStage::Params norm_params;
            norm_params.input = hidden_states;
            norm_params.output = hidden_states; // In-place norm
            norm_params.gamma = final_projection.norm_gamma;
            norm_params.eps = config_.rms_norm_eps;
            norm_params.seq_len = total_tokens;
            norm_params.device_id = device;

            graph.addNode("final_norm",
                          ComputeStageFactory::createRMSNorm(norm_params),
                          device);
        }

        // =================================================================
        // LM Head Projection - Column-Parallel or Full
        // =================================================================
        // When lm_head_column_parallel is enabled:
        // - LM head weight is sharded by vocab: [vocab_local, d_model]
        // - LM head outputs to logits_local: [seq_len, vocab_local]
        // - AllGather collects to output_logits: [seq_len, vocab_size]
        // =================================================================

        // Determine output buffer and vocab size for LM head stage
        const bool use_column_parallel = final_projection.column_parallel;
        TensorBase *lm_head_output = final_projection.lm_head_output;
        int lm_head_vocab_size = final_projection.lm_head_vocab_size;

        LOG_DEBUG("[QwenGraphBase] LM head: use_column_parallel=" << use_column_parallel
                                                                  << " lm_head_vocab_size=" << lm_head_vocab_size
                                                                  << " lm_head_output=" << lm_head_output);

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
            if (rowIndexedLogitsCoverFullPhysicalInput(
                    config_,
                    row_count,
                    total_tokens))
            {
                /*
                 * Standalone verifier LM-head graphs obey the same layout
                 * contract as full model graphs. The existing dense defaults
                 * below already project every row from HIDDEN_STATE.
                 */
                lm_head_seq_len = total_tokens;
                lm_head_compute_all_positions = true;
                lm_head_use_prefill_row_offset = false;
            }
            else
            {
                TensorBase *scratch_rows =
                    buffers_.layer_buffers.get(BufferId::LM_HEAD_INPUT_ROWS);
                if (!scratch_rows)
                {
                    LOG_ERROR("[QwenGraphBase] Standalone row-indexed verifier requires lm_head_input_rows scratch buffer");
                    throw std::runtime_error("standalone row-indexed verifier scratch buffer missing");
                }
                const int scratch_row_capacity =
                    scratch_rows ? static_cast<int>(scratch_rows->rows()) : 0;
                if (row_count <= 0 ||
                    row_count > total_tokens ||
                    row_count > scratch_row_capacity)
                {
                    LOG_ERROR("[QwenGraphBase] Standalone LM-head graph row-indexed verifier requires "
                              << "1..min(scratch_rows,total_tokens) rows, got "
                              << row_count << " for total_tokens=" << total_tokens
                              << " scratch_rows=" << scratch_row_capacity);
                    throw std::runtime_error("invalid standalone row-indexed all-position logits row count");
                }

                std::vector<int> selected_rows = resolveRowIndexedLogitRows(
                    config_,
                    row_count,
                    total_tokens,
                    "standalone LM-head row-select");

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
                        HiddenStateRowsSelectStage::DeviceRowIndexSource::
                            WorkspaceBoundDeviceIndices;
                    row_params.workspace_buffer_name =
                        MTPSpecDecodeWorkspaceBuffers::VERIFIER_LOGIT_ROWS;
                }

                graph.addNode(
                    "lm_head_rows_select",
                    ComputeStageFactory::createHiddenStateRowsSelect(row_params),
                    device);
                graph.addDependency(
                    "lm_head_rows_select",
                    lm_head_dependency);

                /*
                 * Compact verifier rows are a new dense matrix. The LM head
                 * projects every compact row starting at row zero.
                 */
                lm_head_input = scratch_rows;
                lm_head_dependency = "lm_head_rows_select";
                lm_head_seq_len = row_count;
                lm_head_input_buffer_id = BufferId::LM_HEAD_INPUT_ROWS;
                lm_head_compute_all_positions = true;
                lm_head_use_prefill_row_offset = false;
            }
        }

        // LM Head projection
        LMHeadStage::Params lm_params;
        lm_params.hidden_states = lm_head_input;
        lm_params.lm_head_weight = final_projection.lm_head_weight;
        lm_params.prepared_ref = preparedRefForGraphWeight(
            final_projection.lm_head_binding, device);
        lm_params.logits = lm_head_output;
        lm_params.seq_len = lm_head_seq_len;
        lm_params.d_model = config_.d_model;
        lm_params.vocab_size = lm_head_vocab_size;
        lm_params.serial_equivalent_partition_width =
            final_projection.serial_equivalent_partition_width;
        lm_params.bias_tensor = nullptr;
        lm_params.device_id = device;
        lm_params.prepared_store = prepared_weight_store_;
        lm_params.input_buffer_id = lm_head_input_buffer_id;
        lm_params.output_buffer_id = logitsBufferId(
            use_column_parallel,
            lm_head_compute_all_positions);
        lm_params.compute_all_positions = lm_head_compute_all_positions;
        lm_params.use_prefill_replay_row_offset = lm_head_use_prefill_row_offset;
        const LMHeadInputLayout lm_layout{
            lm_head_seq_len,
            lm_head_input_buffer_id,
            lm_head_compute_all_positions,
            lm_head_use_prefill_row_offset};
        lm_params.force_decode_equivalent_verifier_prefill =
            shouldForceDecodeEquivalentLMHeadVerifierPrefill(
                config_,
                device,
                lm_layout);
        lm_params.lm_head_shadow_screen_policy = config_.lm_head_shadow_screen_policy;

        graph.addNode("lm_head",
                      ComputeStageFactory::createLMHead(lm_params),
                      device);
        graph.addDependency("lm_head", lm_head_dependency);

        // =================================================================
        // AllGather stage for column-parallel LM head
        // =================================================================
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

    // =============================================================================
    // buildAttentionGraph is pure virtual - implemented by QwenStandardGraph, Qwen35Graph
    // =============================================================================

    std::optional<DeviceRowRange> QwenGraphBase::projectionVerifierRows(
        DeviceId device, int seq_len, int batch_size, const int32_t *lengths) const
    {
        // A serial transaction publishes its one committed projection row.
        // Its sequence counter can still describe the prompt or a retained
        // verifier batch, so it is not the authority for that publication.
        // Only grouped verifier graphs borrow the device-owned live prefix.
        // CPU owns its actual row count on the host. Ragged multi-request
        // matrices cannot borrow lengths[0] as a whole-matrix prefix count.
        if (!device.is_gpu() || seq_len <= 1 || batch_size != 1 || !lengths ||
            !config_.usesMTPGroupedDecodeEquivalentRows())
            return std::nullopt;
        return DeviceRowRange::deviceCounted(seq_len, lengths);
    }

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
    // Helper Methods
    // =============================================================================

    std::vector<int> QwenGraphBase::buildPositionIds(int seq_len, int batch_size, int offset)
    {
        std::vector<int> pos_ids(batch_size * seq_len);

        for (int b = 0; b < batch_size; ++b)
        {
            for (int s = 0; s < seq_len; ++s)
            {
                pos_ids[b * seq_len + s] = offset + s;
            }
        }

        return pos_ids;
    }

    // getSchema() is pure virtual - implemented by QwenStandardGraph, Qwen35Graph

    TensorContext QwenGraphBase::buildTensorContext() const
    {
        TensorContext tensors;

        // Activation buffers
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

        // Model-level weights
        tensors.model_weights["embedding_table"] = modelEmbeddingTable();
        tensors.model_weights["final_norm"] = config_.usesResidualTrunk() ? nullptr : modelFinalNorm();
        tensors.model_weights["lm_head"] = modelLMHead();
        tensors.model_weight_bindings["embedding_table"] = modelEmbeddingBinding();
        tensors.model_weight_bindings["final_norm"] = config_.usesResidualTrunk() ? nullptr : modelFinalNormBinding();
        tensors.model_weight_bindings["lm_head"] = modelLMHeadBinding();

        // Layer weight accessor
        tensors.get_layer_weight = [this](int layer_idx, const std::string &name) -> TensorBase *
        {
            if (!hasLayerWeightSource())
                return nullptr;

            LayerWeights layer = layerWeightsForGraph(layer_idx);

            if (name == "wq")
                return layer.wq;
            if (name == "wk")
                return layer.wk;
            if (name == "wv")
                return layer.wv;
            if (name == "wo")
                return layer.wo;
            if (name == "attn_norm")
                return layer.attn_norm;
            if (name == "q_bias")
                return layer.q_bias;
            if (name == "k_bias")
                return layer.k_bias;
            if (name == "v_bias")
                return layer.v_bias;
            if (name == "q_norm")
                return layer.q_norm;
            if (name == "k_norm")
                return layer.k_norm;
            if (name == "attn_qkv")
                return layer.attn_qkv;
            if (name == "attn_gate")
                return layer.attn_gate;
            if (name == "ssm_alpha")
                return layer.ssm_alpha;
            if (name == "ssm_beta")
                return layer.ssm_beta;
            if (name == "ssm_conv1d")
                return layer.ssm_conv1d;
            if (name == "ssm_dt_bias")
                return layer.ssm_dt_bias;
            if (name == "ssm_a")
                return layer.ssm_a;
            if (name == "ssm_norm")
                return layer.ssm_norm;
            if (name == "ssm_out")
                return layer.ssm_out;
            if (name == "gate_proj")
                return layer.gate_proj;
            if (name == "up_proj")
                return layer.up_proj;
            if (name == "down_proj")
                return layer.down_proj;
            if (name == "ffn_norm")
                return layer.ffn_norm;
            if (name == "moe_gate")
                return layer.moe_gate;
            if (name == "moe_gate_exps")
                return layer.moe_gate_exps;
            if (name == "moe_up_exps")
                return layer.moe_up_exps;
            if (name == "moe_down_exps")
                return layer.moe_down_exps;
            if (name == "shared_expert_gate")
                return layer.shared_expert_gate;
            if (name == "shared_expert_up")
                return layer.shared_expert_up;
            if (name == "shared_expert_down")
                return layer.shared_expert_down;
            if (name == "shared_expert_gate_inp")
                return layer.shared_expert_gate_inp;

            LOG_WARN("[TensorContext] Unknown layer weight: " << name);
            return nullptr;
        };
        tensors.get_layer_weight_binding = [this](int layer_idx, const std::string &name) -> const WeightBinding *
        {
            LayerWeightBindings layer = layerWeightBindingsForGraph(layer_idx);

            if (name == "wq")
                return layer.wq;
            if (name == "wk")
                return layer.wk;
            if (name == "wv")
                return layer.wv;
            if (name == "wo")
                return layer.wo;
            if (name == "attn_norm")
                return layer.attn_norm;
            if (name == "q_bias")
                return layer.q_bias;
            if (name == "k_bias")
                return layer.k_bias;
            if (name == "v_bias")
                return layer.v_bias;
            if (name == "q_norm")
                return layer.q_norm;
            if (name == "k_norm")
                return layer.k_norm;
            if (name == "attn_qkv")
                return layer.attn_qkv;
            if (name == "attn_gate")
                return layer.attn_gate;
            if (name == "ssm_alpha")
                return layer.ssm_alpha;
            if (name == "ssm_beta")
                return layer.ssm_beta;
            if (name == "ssm_conv1d")
                return layer.ssm_conv1d;
            if (name == "ssm_dt_bias")
                return layer.ssm_dt_bias;
            if (name == "ssm_a")
                return layer.ssm_a;
            if (name == "ssm_norm")
                return layer.ssm_norm;
            if (name == "ssm_out")
                return layer.ssm_out;
            if (name == "gate_proj")
                return layer.gate_proj;
            if (name == "up_proj")
                return layer.up_proj;
            if (name == "down_proj")
                return layer.down_proj;
            if (name == "ffn_norm")
                return layer.ffn_norm;
            if (name == "moe_gate")
                return layer.moe_gate;
            if (name == "moe_gate_exps")
                return layer.moe_gate_exps;
            if (name == "moe_up_exps")
                return layer.moe_up_exps;
            if (name == "moe_down_exps")
                return layer.moe_down_exps;
            if (name == "shared_expert_gate")
                return layer.shared_expert_gate;
            if (name == "shared_expert_up")
                return layer.shared_expert_up;
            if (name == "shared_expert_down")
                return layer.shared_expert_down;
            if (name == "shared_expert_gate_inp")
                return layer.shared_expert_gate_inp;
            return nullptr;
        };

        return tensors;
    }

    GraphResolverConfig QwenGraphBase::getResolverConfig(int seq_len) const
    {
        GraphResolverConfig config;

        // MPI context
        if (mpi_ctx_)
        {
            config.world_size = mpi_ctx_->world_size();
            config.rank = mpi_ctx_->rank();
            config.mpi_ctx = mpi_ctx_.get();
        }

        // Sequence configuration
        config.seq_len = seq_len;
        config.batch_size = 1;

        // Device configuration
        config.default_device = config_.default_device;

        // Model architecture
        config.n_layers = config_.n_layers;
        config.d_model = config_.d_model;
        config.n_heads = config_.n_heads;
        config.n_kv_heads = config_.n_kv_heads;
        config.head_dim = config_.head_dim;
        config.d_ff = config_.d_ff;
        config.vocab_size = config_.vocab_size;
        config.rms_norm_eps = config_.rms_norm_eps;
        config.rope_theta = config_.rope_theta;

        // Phase 5.4: VNNI-safe Q16 KV cache scale
        config.kv_cache_scale_k = config_.kv_cache_scale_k;
        config.kv_cache_scale_v = config_.kv_cache_scale_v;

        // TP-adjusted local dimensions
        // Use local head counts when QKV is column-parallel
        const bool reserve_full_dense_decode_buffers = config_.dense_tp_decode_replicated;
        const bool reserve_full_mtp_head_buffers =
            mirroredMTPHeadConfigured();

        config.local_n_heads = config_.qkv_column_parallel && !reserve_full_dense_decode_buffers
                                   ? config_.local_n_heads
                                   : config_.n_heads;
        config.local_n_kv_heads = config_.qkv_column_parallel && !reserve_full_dense_decode_buffers
                                      ? config_.local_n_kv_heads
                                      : config_.n_kv_heads;

        // Validate (safety check for uninitialized config)
        if (config.local_n_heads <= 0)
            config.local_n_heads = config_.n_heads;
        if (config.local_n_kv_heads <= 0)
            config.local_n_kv_heads = config_.n_kv_heads;

        // Use local FFN dimension when FFN is column-parallel
        config.local_d_ff = config_.ffn_column_parallel && !reserve_full_dense_decode_buffers
                                ? config_.d_ff_local
                                : config_.d_ff;
        if (config.local_d_ff <= 0)
            config.local_d_ff = config_.d_ff;

        // Use local vocab when LM head is column-parallel
        config.local_vocab = config_.lm_head_column_parallel && !reserve_full_dense_decode_buffers
                                 ? config_.vocab_local
                                 : config_.vocab_size;
        if (config.local_vocab <= 0)
            config.local_vocab = config_.vocab_size;

        // Arena storage follows admitted retained capacity. Disabled execution
        // with no retained family owns only the schema's single-row placeholder;
        // its configured execution-depth policy cannot create live MTP capacity.
        const int mtp_storage_target_rows = std::max(1, resolveMTPRetainedTargetQueryRows(config_.mtp));
        config.custom_formulas["mtp_target_query_rows"] =
            static_cast<size_t>(mtp_storage_target_rows);
        // Ordinary request-batched prefill selects one terminal row per
        // admitted request even with no speculative graph family. Share this
        // compact input bank with verifier selection without enlarging MTP
        // projection/state scratch or deriving capacity from execution depth.
        config.custom_formulas["terminal_logit_row_capacity"] = static_cast<size_t>(
            std::max(std::max(1, config_.max_request_count), mtp_storage_target_rows));
        /*
         * Grouped verification remains bounded by configured speculative depth,
         * while graph-integrated shifted prefill performs one KV-only MTP pass
         * across the complete captured prompt bucket. The shared MTP projection
         * scratch must cover the larger of those two graph families.
         */
        config.custom_formulas["mtp_kv_prefill_rows"] =
            static_cast<size_t>(std::max(
                std::max(1, seq_len),
                mtp_storage_target_rows));

        /*
         * Main prefill remains TP-sharded when only the compact MTP predictor
         * is replicated. Its sidecar graph nevertheless binds complete Q/K/V
         * and dense-FFN weights on every participant. Keep that graph family's
         * arena geometry independent of the main graph's local dimensions;
         * otherwise the first full-width projection overwrites a TP-local MTP
         * buffer before graph capture can publish its diagnostic snapshot.
         */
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
        /*
         * Condition and verifier graphs bind the complete distribution for
         * local as well as cross-rank vocabulary shards. Storage must not be
         * inferred from whether the sidecar owns a GlobalTP collective: local
         * TP has a different collective owner, but the same output geometry.
         * This retained union also survives requests that temporarily disable
         * MTP. Admission consumes this exact geometry through the shared BOM.
         */
        const auto mtp_gather = MTPTerminalGatherGeometry::resolve(
            config_.mtpTerminalLogitsLayout(),
            static_cast<size_t>(mtp_storage_target_rows),
            static_cast<size_t>(config_.vocab_size));
        config.custom_formulas["mtp_gather_rows"] = mtp_gather.rows();
        config.custom_formulas["mtp_gather_vocab"] = mtp_gather.columns();

        LOG_DEBUG("[QwenGraphBase::getResolverConfig] Created config: "
                  << "seq_len=" << config.seq_len << ", "
                  << "local_n_heads=" << config.local_n_heads << " (n_heads=" << config.n_heads << "), "
                  << "local_n_kv_heads=" << config.local_n_kv_heads << " (n_kv_heads=" << config.n_kv_heads << "), "
                  << "local_d_ff=" << config.local_d_ff << " (d_ff=" << config.d_ff << "), "
                  << "local_vocab=" << config.local_vocab << " (vocab_size=" << config.vocab_size << ")");

        return config;
    }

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
            return addBranchHeadRead(graph, hidden, normalized_out, prev_node,
                                     n_tokens, device, input_buffer_id);
        RMSNormStage::Params norm_params;
        norm_params.input = hidden;
        norm_params.output = normalized_out;
        norm_params.gamma = modelFinalNorm();
        norm_params.eps = config_.rms_norm_eps;
        norm_params.seq_len = n_tokens;
        norm_params.device_id = device;
        /*
         * The buffer contract must describe the arena slot that backs the
         * tensor pointer above. Hybrid Qwen3.6 routes its live residual stream
         * through RESIDUAL for final norm; advertising HIDDEN_STATE here lets
         * the executor cohere the wrong buffer and can leave GPU final-norm
         * inputs stale after decode/prefix state handoff.
         */
        norm_params.input_buffer_id = input_buffer_id;
        norm_params.output_buffer_id = BufferId::NORMALIZED;

        const std::string norm_dependency =
            maybeAddFinalNormDiagnosticCheckpoint(
                graph,
                "final_norm_input",
                hidden,
                input_buffer_id,
                prev_node,
                n_tokens,
                device,
                sequence_lengths_device);
        graph.addNode("final_norm",
                      ComputeStageFactory::createRMSNorm(norm_params),
                      device);

        if (!norm_dependency.empty())
        {
            graph.addDependency("final_norm", norm_dependency);
        }
        return maybeAddFinalNormDiagnosticCheckpoint(
            graph,
            "final_norm_output",
            normalized_out,
            BufferId::NORMALIZED,
            "final_norm",
            n_tokens,
            device,
            sequence_lengths_device);
    }

    const TPDomain *QwenGraphBase::getDomainForLayer(int layer_idx, bool is_attention) const
    {
        if (!config_.multi_domain_tp_config)
        {
            return nullptr; // No domain config - use legacy MPI path
        }
        return config_.multi_domain_tp_config->domainForLayer(layer_idx, is_attention);
    }

    // =========================================================================
    // TP Allreduce Helpers
    // =========================================================================

    bool QwenGraphBase::needsTPAllreduce() const
    {
        if (!config_.dense_tp_enabled)
        {
            return false;
        }

        // Unified check: any TP context with degree > 1 (LOCAL or GLOBAL)
        if (config_.tp_ctx && config_.tp_ctx->degree() > 1)
        {
            return true;
        }
        // Legacy fallback: GLOBAL TP without tp_ctx (direct MPI path)
        if (mpi_ctx_ && mpi_ctx_->world_size() > 1)
        {
            return true;
        }
        return false;
    }

    QwenGraphBase::TPAllreducePlan QwenGraphBase::resolveTPAllreducePlan(
        const TensorBase *buffer,
        size_t count,
        DeviceId device,
        const std::optional<std::string> &precision_override,
        std::optional<ForwardExecutionPhase> phase_override) const
    {
        TPAllreducePlan plan{
            .arithmetic_policy =
                TPAllreduceArithmeticPolicy::NativeCollective,
            .transport_precision = precision_override.value_or(
                config_.getAllreducePrecision()),
        };

        /*
         * Prefill has a throughput contract, while every decode row has the
         * serial-row equivalence contract.  Do not consult mtp.enabled here:
         * speculative execution is required to be observationally equivalent
         * to the exact same M1 graph with speculation disabled.
         */
        if (phase_override && *phase_override != ForwardExecutionPhase::Prefill && *phase_override != ForwardExecutionPhase::Decode)
            throw std::invalid_argument("TP arithmetic requires an explicit supported forward phase");
        const bool decode = phase_override ? *phase_override == ForwardExecutionPhase::Decode
                                           : forwardPhaseAllowsDecodeTopology();
        if (!decode)
            return plan;

        if (!config_.tp_ctx || !config_.tp_ctx->isLocal() ||
            config_.tp_ctx->degree() <= 2)
        {
            return plan;
        }

        const auto backend = config_.tp_ctx->backend();
        const bool native_gpu_transport =
            backend == CollectiveBackendType::NCCL ||
            backend == CollectiveBackendType::RCCL;
        if (!device.is_gpu() || !native_gpu_transport)
        {
            throw std::logic_error(
                "[QwenGraphBase] Decode TP degree greater than two requires "
                "a canonical rank-order implementation for its declared "
                "device/backend topology");
        }

        const size_t row_elements = buffer ? buffer->cols() : 0u;
        if (!buffer || buffer->native_type() != TensorType::FP32 ||
            row_elements == 0u || count == 0u ||
            count % row_elements != 0u)
        {
            throw std::logic_error(
                "[QwenGraphBase] Canonical decode TP reduction requires a "
                "non-empty integral FP32 row matrix");
        }

        plan.arithmetic_policy =
            TPAllreduceArithmeticPolicy::CanonicalRankOrder;
        plan.transport_precision = "fp32";
        return plan;
    }

    std::unique_ptr<IComputeStage> QwenGraphBase::createTPAllreduceStage(
        TensorBase *buffer,
        size_t count,
        DeviceId device,
        int layer_idx,
        bool is_attention,
        const std::string &stage_name,
        std::optional<BufferId> tensor_buffer_id,
        std::vector<TPAllreduceSidebandWorkspaceBinding> sideband_workspace_bindings,
        std::optional<std::string> precision_override,
        std::optional<NativeAllreduceRequestRows> request_rows,
        std::optional<ForwardExecutionPhase> phase_override) const
    {
        if (request_rows && (!config_.tp_ctx || !config_.tp_ctx->isLocal() ||
            (config_.tp_ctx->backend() != CollectiveBackendType::NCCL &&
             config_.tp_ctx->backend() != CollectiveBackendType::RCCL)))
            throw std::invalid_argument("Request-row TP sums require the declared native LocalTP implementation");
        // Unified path: use polymorphic ITPContext for both LOCAL and GLOBAL TP
        if (config_.tp_ctx && config_.tp_ctx->degree() > 1)
        {
            LOG_TRACE("[QwenGraphBase] Creating TPAllreduceStage: degree="
                      << config_.tp_ctx->degree()
                      << " device_idx=" << config_.tp_device_idx
                      << " count=" << count
                      << " backend=" << static_cast<int>(config_.tp_ctx->backend())
                      << " local=" << config_.tp_ctx->isLocal()
                      << " stage_name=" << stage_name);

            TPAllreduceStage::Params params;
            params.device_id = device;
            params.tp_ctx = config_.tp_ctx; // ITPContext* — polymorphic for LOCAL and GLOBAL
            params.tensor = buffer;
            params.count = count;
            params.stage_name = stage_name;
            const TPAllreducePlan arithmetic_plan =
                resolveTPAllreducePlan(
                    buffer,
                    count,
                    device,
                    precision_override,
                    phase_override);
            params.arithmetic_policy = arithmetic_plan.arithmetic_policy;
            params.precision = arithmetic_plan.transport_precision;
            params.tensor_buffer_id = tensor_buffer_id;
            params.sideband_device_index = config_.tp_device_idx;
            params.sideband_workspace_bindings = std::move(sideband_workspace_bindings);
            params.request_rows = std::move(request_rows);

            // Only a homogeneous native domain can consume this device-owned
            // prefix directly. The matrix stride remains fixed in the arena;
            // the materializer, not the host, controls its useful wire extent.
            const auto backend = config_.tp_ctx->backend();
            if (!phase_override && config_.tp_ctx->isLocal() &&
                (backend == CollectiveBackendType::NCCL || backend == CollectiveBackendType::RCCL) &&
                buffer && buffer->cols() > 0 && count % buffer->cols() == 0)
            {
                const auto rows = prefillCollectiveRows(device, static_cast<int>(count / buffer->cols()));
                if (rows && !params.request_rows) params.live_rows.emplace(*rows, buffer->cols());
            }

            return std::make_unique<TPAllreduceStage>(params);
        }

        // Legacy fallback: GLOBAL TP without tp_ctx wired (direct MPI path)
        if (mpi_ctx_ && mpi_ctx_->world_size() > 1)
        {
            LOG_DEBUG("[QwenGraphBase] Creating AllreduceStage (legacy MPI): world_size="
                      << mpi_ctx_->world_size()
                      << " rank=" << mpi_ctx_->rank()
                      << " count=" << count);

            AllreduceStage::Params params;
            params.device_id = device;
            params.mpi_ctx = mpi_ctx_.get();
            params.buffer = buffer;
            params.count = count;
            params.collective_ctx = nullptr;
            params.domain = getDomainForLayer(layer_idx, is_attention);

            return ComputeStageFactory::createAllreduce(params);
        }

        // No TP active - should not reach here (caller should check needsTPAllreduce())
        LOG_WARN("[QwenGraphBase] createTPAllreduceStage called but no TP active");
        return nullptr;
    }

    std::unique_ptr<IComputeStage>
    QwenGraphBase::createDisjointOwnerSlotAllreduceStage(
        TensorBase *buffer,
        size_t count,
        DeviceId device,
        const std::string &stage_name,
        std::optional<BufferId> tensor_buffer_id,
        std::vector<TPAllreduceSidebandWorkspaceBinding>
            sideband_workspace_bindings) const
    {
        if (!config_.tp_ctx || !config_.tp_ctx->isLocal() ||
            config_.tp_ctx->degree() <= 1)
        {
            throw std::logic_error(
                "[QwenGraphBase] Disjoint-owner slot allreduce requires an "
                "active LocalTP domain");
        }

        const auto backend = config_.tp_ctx->backend();
        if (!device.is_gpu() ||
            (backend != CollectiveBackendType::NCCL &&
             backend != CollectiveBackendType::RCCL))
        {
            throw std::logic_error(
                "[QwenGraphBase] Disjoint-owner slot allreduce requires a "
                "native GPU collective backend");
        }
        if (!buffer || buffer->native_type() != TensorType::FP32 ||
            count == 0u || count > buffer->numel())
        {
            throw std::logic_error(
                "[QwenGraphBase] Disjoint-owner slot allreduce requires a "
                "non-empty in-bounds FP32 element prefix");
        }

        TPAllreduceStage::Params params;
        params.device_id = device;
        params.tp_ctx = config_.tp_ctx;
        params.tensor = buffer;
        params.count = count;
        params.stage_name = stage_name;
        params.precision = "fp32";
        params.arithmetic_policy =
            TPAllreduceArithmeticPolicy::NativeCollective;
        params.tensor_buffer_id = tensor_buffer_id;
        params.sideband_device_index = config_.tp_device_idx;
        params.sideband_workspace_bindings =
            std::move(sideband_workspace_bindings);
        return std::make_unique<TPAllreduceStage>(std::move(params));
    }

    // =========================================================================
    // Shared Attention Building Blocks
    // =========================================================================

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
        GraphLayerWorkload workload)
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
        const bool native_floating_cache =
            config_.kv_cache_precision == KVCachePrecision::AUTO ||
            config_.kv_cache_precision == KVCachePrecision::FP16 ||
            config_.kv_cache_precision == KVCachePrecision::FP32;
        const bool device_transforms_cached_keys =
            cache_backed && device.is_gpu() && config_.rope_on_read &&
            !native_floating_cache;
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
        if (predictor_layout && (!kv_cache || kv_cache->local_n_kv_heads()!=predictor_layout->kvHeads() ||
            kv_cache->kv_head_start()!=predictor_layout->kvHeadStart() || device!=predictor_layout->device()))
            throw std::invalid_argument("Predictor append must preserve its authenticated native cache projection/head/device layout");
        int total_tokens = batch_size * seq_len;
        const int kv_stage_layer = kvCacheLayerForGraphStage(
            kv_cache, layer_idx, config_.pp_layer_offset, layer_idx_is_cache_local);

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

    const ForwardInput &QwenGraphBase::modelForwardInput() const
    {
        if(!forward_input_construction_)
            throw std::logic_error("Model extension requires a complete scoped ForwardInput during graph construction");
        return *forward_input_construction_;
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
            config_.flash_next ? GraphAttentionConsumer::Selected : GraphAttentionConsumer::Dense);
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
        if ((identity.source().sourcePolicy()==GraphLayerSourcePolicy::Qwen4ExpSharedPredictor) != (predictor_layout!=nullptr))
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
