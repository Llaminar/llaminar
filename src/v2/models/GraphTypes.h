/**
 * @file GraphTypes.h
 * @brief Model-agnostic types for graph configuration, weights, and activation buffers
 *
 * These types are used by all model architectures (Qwen2, Qwen3, Llama, etc.)
 * and contain no model-specific fields. They were originally defined as Qwen2*
 * types but are generic to any transformer model.
 *
 * Includes:
 * - GraphConfig: Architecture + execution configuration
 * - LayerWeights: Per-layer weight pointers for attention + FFN
 * - ModelWeights: Model-level weight pointers + per-layer accessor
 * - ActivationBuffers: Per-layer activation/scratch buffers
 * - ModelBuffers: Model-level buffers (hidden state, logits, layer buffers)
 *
 * @author David Sanftenberg
 * @date January 2026
 *
 * A source-derived TP declaration accompanies the exact retained assignment.
 * It names original consumer identity, never a second assignment or byte ledger.
 * CPU serial storage declarations survive admission and runtime projection.
 */

#pragma once
#include "AttentionStateOwner.h"
#include "../execution/mtp/MTPDraftDietConfig.h"
#include "../execution/mtp/MTPShiftedCacheOrigin.h"
#include "../execution/mtp/MTPSidecarCaptureLayout.h"
#include "../execution/local_execution/graph/ForwardGraphSubmissionIntent.h"

#include "../execution/local_execution/graph/DeviceGraphExecutor.h"
#include "../execution/config/ExecutionPolicy.h"
#include "../execution/compute_stages/stages/PrefillProjectionArithmetic.h"
#include "../execution/config/RuntimeConfig.h"
#include "../execution/mtp/MTPRequestTerminalPublicationGraph.h"
#include "../execution/mtp/MTPVerifierOutcomeGraph.h"
#include "../execution/moe/MoEOverlayAuthorityExecution.h"
#include "../execution/moe/MoEActivationBindings.h"
#include "../execution/moe/MoEOverlayNodeLocalRouteTransport.h"
#include "../backends/DeviceId.h"
#include "../memory/BufferId.h"
#include "../config/TensorParallelConfig.h"
#include "../config/TensorParallelAssignmentDeclaration.h"
#include "../config/TPDomain.h"
#include "../collective/ITPContext.h"
#include "../loaders/WeightPlan.h"
#include "../utils/DebugEnv.h"
#include "../utils/ToolCallTypes.h"
#include "qwen4exp/Qwen4ExpWeights.h"
#include "deepseek4/DeepSeekV4Weights.h"
#include "deepseek41/DeepSeekV41Weights.h"
#include "nemochonk/NemoChonkWeights.h"
#include "../execution/serving/ModelServingState.h"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <functional>
#include <exception>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llaminar2
{
    class RetainedHostServiceDeclarations;


    // Forward declarations
    class TensorBase;
    class ReadAheadNativeResourceFamily;
    class Qwen4ExpConfig;
    class DeepSeekV4Config;
    class DeepSeekV41Config;
    namespace deepseek4 { class DeepSeekV4VerifierWorkspace; class DeepSeekV4ServingRows; }
    class NemoChonkConfig;
    class ResolvedImmutableRowTablePlacement;
    class IKVCache;
    class PooledKVBlockForward;
    class IMPIContext;
    class IGlobalTPContext;
    class ITPContext;
    class ILocalTPContext;
    class ILocalPPContext;
    class TurboQuantContext;
    class ActivationRotation;
    class DecodeExpertHistogram;
    class MoEOverlayResidencyAuthority;
    class MoEOverlayParticipantResidencyRegistry;
    struct MoERoutedExpertPlacementPlan;
    struct MoEExpertOverlayExecutionPlan;
    class MoEExpertOverlayRuntimePlan;
    class MoEOverlayNodeLocalRouteExchange;
    class MoEOverlayRankBatchTransportRegistry;
    class MoEOverlayActivationBatchInventory;
    class MoEOverlayNodeLocalDeviceControllerFabric;
    struct PipelineConfig;

    /**
     * @enum MoEDurableResidencyAuthorityKind
     * @brief Sole authority permitted to publish durable routed-expert placement.
     *
     * ExpertOverlay owns every multi-participant routed-expert placement,
     * including a one-domain, one-tier topology. Current-batch LLEP is
     * intentionally absent: it is a request-local child transaction pinned to
     * one ExpertOverlay epoch and never owns durable state.
     */
    enum class MoEDurableResidencyAuthorityKind : uint8_t
    {
        None = 0,         ///< No durable placement writer is installed.
        ExpertOverlayRCU, ///< One arbitrary-tier RCU authority owns placement.
    };

    // =========================================================================
    // Configuration
    // =========================================================================

    /**
     * @brief Model-agnostic graph configuration
     *
     * Combines architecture parameters with execution settings.
     * Used by all transformer model architectures.
     */
    struct GraphConfig
    {
        /// Exact frozen CPU endpoint/worker root declarations retained with admission.
        std::vector<std::shared_ptr<const CPUSerialExpertStorageAdmission>> cpu_serial_expert_storage;
        // Model architecture
        int n_layers = 0;       ///< Number of transformer layers (local count for PP stages)
        int total_n_layers = 0; ///< Total model layers (for absolute-index validation in PP)
        int d_model = 0;        ///< Model hidden dimension
        int n_heads = 0;        ///< Number of attention heads
        int n_kv_heads = 0;     ///< Number of KV heads (GQA)
        int head_dim = 0;       ///< Dimension per head
        int d_ff = 0;           ///< FFN intermediate dimension
        int vocab_size = 0;     ///< Vocabulary size

        /// Exact Flash Next metadata contract. Null denotes the ordinary single residual stream.
        std::shared_ptr<const Qwen4ExpConfig> flash_next;

        /// Exact DeepSeek-V4 metadata contract (Sinkhorn hyper-connections, compressed sparse
        /// attention, sqrt-softplus routing). Mutually exclusive with flash_next.
        std::shared_ptr<const DeepSeekV4Config> deepseek_v4;
        /// Exact participant-local DSpark tentative bank contract; null for ordinary target execution.
        std::shared_ptr<const deepseek4::DeepSeekV4VerifierWorkspace> deepseek_v4_verifier;
        /** Memory for the decode bodies of a serving session on GPUs. The graph builds them with a builder of its own. */
        std::shared_ptr<const deepseek4::DeepSeekV4ServingRows> deepseek_v4_serving_rows;

        /// Exact DeepSeek-V4.1 metadata contract (shared compressed KV, single-pass hyper-connections, Engram).
        std::shared_ptr<const DeepSeekV41Config> deepseek_v41;

        /// Exact NemoChonk metadata contract. Null for non-NemoChonk models.
        std::shared_ptr<const NemoChonkConfig> nemochonk;
        /// Serving requests keep their attention state in pages and seats; the arena has no bank for it.
        bool paged_serving_state = false;
        /** @return What a serving request keeps, for models that do not keep K and V in a selectable codec. */
        std::optional<ModelServingState> servingState() const;
        /** @return What a serving request keeps beside K and V, for models with sparse attention. */
        std::optional<SparseServingState> sparseServingState() const;

        /// Frozen family-level ordinary prefill arithmetic contract of the
        /// DeepSeek-V4 terminal head-mix projection ("hc_head_mixes"). The
        /// graph builder that owns the operator resolves this once per family
        /// (CUDA prefill uses the M-invariant fixed-order body; every other
        /// family keeps shape-selected ordinary arithmetic). Prefix-cache
        /// identity hashes it so RAM/SSD payloads (terminal hidden and
        /// terminal logits) can never be restored across a changed head-mix
        /// arithmetic contract. Never keyed on whichever chunk ran last: the
        /// family contract is independent of the M of any individual bucket.
        PrefillProjectionArithmetic deepseek4_head_mix_arithmetic =
            PrefillProjectionArithmetic::Ordinary;

        /** @return Whether the residual stream is a widened multi-branch trunk. */
        [[nodiscard]] bool usesResidualTrunk() const noexcept { return flash_next || deepseek_v4 || deepseek_v41; }

        /// Owner of every layer's attention state (ModelCapabilities::attention_state). ModelBanks
        /// builds a frontier-only canonical cache of `model_state` layers.
        AttentionStateOwner attention_state_owner = AttentionStateOwner::KVCache;

        /// Exact admitted attention program; graph construction must not re-read DebugEnv.
        qwen4exp::QwenSparseAttentionArithmetic attention_arithmetic =
            qwen4exp::QwenSparseAttentionArithmetic::FixedFP32; ///< Same admitted arithmetic
                                                                ///< consumed by execution.
        qwen4exp::QwenSparseAttentionPhaseSchedule attention_phase_schedule = qwen4exp::QwenSparseAttentionPhaseSchedule::Uniform;
        /**
         * @brief Copy this actual device's already-admitted QSA pair, without resolving defaults.
         * @param participants Immutable projection derived from the successful device_inputs.
         * @throws std::invalid_argument For a foreign model, missing or conflicting participant.
         * @details Both assignments occur only after lookup validates the complete source policy.
         */
        void bindAdmittedQwenSparseAttentionProgram(
            const std::shared_ptr<
                const std::vector<qwen4exp::QwenSparseAttentionParticipantProgram>> &participants)
        {
            if (!flash_next)
                throw std::invalid_argument(
                    "QSA admission binding requires registered Flash Next metadata");
            if (pp_layer_offset < 0 || n_layers <= 0 ||
                static_cast<size_t>(pp_layer_offset) > layer_types.size() ||
                static_cast<size_t>(n_layers) >
                    layer_types.size() - static_cast<size_t>(pp_layer_offset))
                throw std::invalid_argument("QSA factory has an invalid declared layer interval");
            const auto first = layer_types.begin() + pp_layer_offset;
            if (std::none_of(first,
                             first + n_layers,
                             [](const auto &kind) { return kind == "full_attention"; }))
                return; // No QSA consumer exists in this stage; no policy lookup or native work
                        // occurs.
            const auto program = qwen4exp::admittedQwenSparseAttentionPolicy(
                participants, default_device, pp_layer_offset, pp_layer_offset + n_layers - 1);
            if (program.arithmetic != qwen4exp::QwenSparseAttentionArithmetic::FixedFP32 &&
                (resolveKVCacheStoragePrecision(kv_cache_precision, default_device.is_cpu()) !=
                     ActivationPrecision::FP16 ||
                 head_dim != 256 || partial_rotary_factor != 0.25f))
                throw std::invalid_argument(
                    "QSA graph geometry disagrees with its admitted FP16 program");
            if (program.schedule == qwen4exp::QwenSparseAttentionPhaseSchedule::Prefill8Decode33 &&
                max_request_count != 1)
                throw std::invalid_argument(
                    "QSA graph requests disagree with its admitted split program");
            attention_arithmetic = program.arithmetic;
            attention_phase_schedule = program.schedule;
        }

        /// Frozen HC-up activation arithmetic; ordinary models never consume it.
        QuantizedActivationOperandPrecision qfn_hc_up_activation = kDefaultQwen4ExpHCUpActivation;
        bool qfn_resident_ffn_candidate=false; ///< Frozen opt-in exact participant-local resident FFN transaction.
        bool qfn_hidden_q8_reuse_candidate=false; ///< Explicit original fully-active M1 router/routed/shared Q8 publication.
        bool qfn_hc_down_publish_candidate=false; ///< Original down-reducer HC publication, no new numerical program.
        bool qfn_hc_down_lookahead_candidate=false; ///< Diagnostic original HC publication producer load schedule, defaultoff.
        bool qfn_hc_norm_q8_candidate=false; ///< Frozen ordinary M1 original branch-norm/SingleQ8 publication candidate.
        bool qfn_hc_short_k_read_candidate=false; ///< Frozen opt-in exact producer-grid HC up/read on ordinary GPU M1.
        bool qfn_gate_up_completion_candidate=false; ///< Explicit original ROCm ordinary-main M1 producer/fold completion.
        bool qfn_down_completion_candidate=false; ///< Explicit original ROCm ordinary-main M1 down/weighted-route/slot completion.
        /// Frozen QFN GDN-output activation arithmetic; independent of HC and alpha/beta.
        QuantizedActivationOperandPrecision qfn_gdn_output_activation = QuantizedActivationOperandPrecision::SingleQ8;
        /// Frozen main-only QFN FA-output correction; predictor, HC and GDN remain independent.
        QuantizedActivationOperandPrecision qfn_fa_output_activation = QuantizedActivationOperandPrecision::SingleQ8;
        /// Frozen original-main GDN QKV correction; independent of Z, alpha/beta and output projection.
        QuantizedActivationOperandPrecision qfn_gdn_qkv_activation = QuantizedActivationOperandPrecision::SingleQ8;

        /** @return Residual/PP transport width, independently of block compute width. */
        [[nodiscard]] int residualWidth() const;
        /** @return Vocabulary projection input width after the terminal model mixer. */
        [[nodiscard]] int terminalHeadWidth() const;

        /// Pipeline Parallelism layer offset for KV cache indexing.
        /// When building graphs for PP stage [first_layer, last_layer), this offset
        /// is subtracted from the global layer index to get the local KV cache index.
        /// E.g., for PP stage 1 with layers [12, 24), pp_layer_offset=12, so layer 12
        /// maps to KV cache layer 0.
        int pp_layer_offset = 0;

        // FFN sharding (for tensor parallelism)
        int d_ff_local = 0; ///< Local FFN dim per rank
        bool ffn_column_parallel = false;

        // =================================================================
        // LM Head TP Parameters (Phase 5: Column-Parallel LM Head)
        // =================================================================
        /// Local vocab size per rank (vocab_size / world_size)
        int vocab_local = 0;

        /// Enable column-parallel LM head projection (weights sharded by vocab)
        bool lm_head_column_parallel = false;
        /**
         * @brief A grouped verifier projects its own vocabulary shard and gathers the rest, although its other dense weights are whole.
         *
         * Set by the model that builds the verifier, together with a local logits bank. Requires the native local gather.
         */
        bool verifier_head_column_parallel = false;

        // =================================================================
        // Attention TP Parameters (Phase 3: Column-Parallel QKV)
        // =================================================================
        /// First query head for this rank (0-indexed, default 0 = no sharding)
        int head_start = 0;

        /// Number of query heads for this rank (default -1 = use full n_heads)
        int local_n_heads = -1;

        /// Number of KV heads for this rank (default -1 = use full n_kv_heads)
        /// For GQA: may equal local_n_heads / gqa_ratio
        int local_n_kv_heads = -1;

        /// Enable column-parallel QKV projection (weights sharded by head)
        bool qkv_column_parallel = false;

        /// True when the dense/base graph is tensor-parallel sharded.
        ///
        /// Graph-native MoE overlays can still use a LocalTP context as an
        /// expert-participant domain while keeping dense weights replicated.
        /// In that mode this flag is false, tp_ctx remains populated for the
        /// routed-expert reduction, and dense stages must not emit TP
        /// allreduces or use sharded dimensions.
        bool dense_tp_enabled = true;

        /// When true, dense/non-expert decode graphs use replicated full dense
        /// weights even if prefill uses dense tensor parallelism.
        ///
        /// This is the "prefill TP, decode replicated" mode for MoE overlays:
        /// large prefill reductions stay tensor-parallel, while single-token
        /// decode avoids the dense embedding/attention/LM-head collectives.
        /// Routed expert reductions remain controlled by the MoE overlay plan.
        bool dense_tp_decode_replicated = false;

        /// When true, decode keeps dense TP except the vocab embedding table is
        /// mirrored to avoid one tiny d_model allreduce per decode token.
        bool dense_tp_decode_mirrored_embedding = false;

        /// Explicit semantic policy for dense/shared always-on work.
        ///
        /// Shared experts intentionally follow this dense policy: they are
        /// named "expert", but execution-wise they are always-on FFN work.
        DenseParallelPolicy dense_parallel_policy = DenseParallelPolicy::TensorParallel;

        // Precision and execution
        float rms_norm_eps = 1e-6f;
        float rope_theta = 10000.0f;
        ActivationPrecision activation_precision = ActivationPrecision::FP32;
        deepseek4::CountedRoutedArithmetic deepseek_v4_routed_prefill_arithmetic = deepseek4::kDefaultCountedRoutedArithmetic;

        // =================================================================
        // Q16 KV Cache VNNI Safety (Phase 5.4)
        // =================================================================
        /// Fixed scale for Q16 KV cache quantization.
        /// K and V use separate scales because their activation ranges differ:
        /// K has large outliers from RoPE (especially low-frequency dims), while
        /// V values are typically much smaller. Separate scales avoid wasting
        /// INT16 precision range on V.
        /// See VNNISafetyConstants.h for VNNI overflow limits.
        float kv_cache_scale_k = 256.0f; ///< K scale (FP32 range ±scale_k). Covers post-RoPE K max
        float kv_cache_scale_v = 32.0f;  ///< V scale (FP32 range ±scale_v). V activations are small

        /// Explicit KV cache precision mode (AUTO preserves legacy behavior).
        KVCachePrecision kv_cache_precision = KVCachePrecision::AUTO;

        /// Prefix-state cache feature gates and storage limits.
        PrefixCacheRuntimeConfig prefix_cache;
        /** @brief Internal unpromoted graph policy; no runtime auto-selection or CLI advertisement. */
        using NgramLookupSchedule=ImmutableLookupSchedule;
        /** ResidentDecode is explicit phase policy: ordinary resident prefill
         * remains consumer-scheduled; only complete ordinary decode parents use
         * the admitted side lane. Unsupported decode roles fail before mutation.
         */
        NgramLookupSchedule ngram_lookup_schedule=NgramLookupSchedule::ConsumerScheduled;
        /** Original certified exclusive lane, shared only by serialized variants on one parent stream.
         * Candidate construction requires this source-minted owner; no automatic stream allocation occurs.
         */
        std::shared_ptr<ReadAheadNativeResourceFamily> ngram_read_ahead_resources;
        ImmutableRowTablePolicy ngram_table_policy; ///< Rank-owned native PLE storage policy.
        /** Concrete PMA-selected table placement. Owning PLE graphs reject an unresolved policy. */
        std::shared_ptr<const ResolvedImmutableRowTablePlacement> ngram_table_placement;
        /** Rank-local immutable pre-quota declarations only; never a live owner or wire pointer. */
        std::shared_ptr<const RetainedHostServiceDeclarations> retained_host_services;
        std::shared_ptr<const class Qwen4ExpReplicatedPLECohort> ngram_replicated_ple_cohort; ///< Actual Rank-owned fixed-head producer composition; no live state.
        /** Track 70 PMA-admitted M=1 greedy LMHead shadow screen policy. */
        LMHeadShadowScreenPolicy lm_head_shadow_screen_policy = LMHeadShadowScreenPolicy::Standard1Pass;

        /// Multi-token prediction feature gates and verification mode.
        MTPRuntimeConfig mtp;
        /// Optional Track 77 Diet MTP Drafting policy (decoupled from RuntimeConfig.h).
        std::optional<MTPDraftDietConfig> mtp_draft_diet;

        /**
         * @brief Resolve the participant-local MTP terminal-logits ownership.
         * @return Typed full-vocabulary or vocabulary-shard layout.
         * @throws std::logic_error if frontend automatic intent was not compiled.
         *
         * This is the sole model-graph authority for interpreting
         * `mtp.terminal_head_policy` together with
         * `lm_head_column_parallel`. Runtime code must query this method rather
         * than rebuilding the two-axis decision ad hoc.
         */
        [[nodiscard]] MTPTerminalLogitsLayout mtpTerminalLogitsLayout() const
        {
            return resolveMTPTerminalLogitsLayout(
                lm_head_column_parallel,
                mtp.terminal_head_policy);
        }

        /**
         * @brief Return whether each participant owns complete MTP logits.
         * @return True when no terminal vocabulary collective is required.
         * @throws std::logic_error if frontend automatic intent was not compiled.
         */
        [[nodiscard]] bool mtpParticipantOwnsFullVocabulary() const
        {
            return mtpTerminalLogitsLayout() ==
                   MTPTerminalLogitsLayout::FullVocabularyPerParticipant;
        }

        /**
         * @brief Classify an explicit native local vocabulary publication edge.
         * @return True for one admitted native local GPU TP domain, independent of MTP capacity.
         *
         * Projection ownership remains sharded. This predicate describes the
         * complete graph-boundary publication after its explicit collective,
         * allowing ordinary and MTP samplers to consume the admitted full output
         * bank. A fixed ordinary row uses the same explicit publication stage
         * without a predictor, verifier count or retained MTP workspace.
         */
        [[nodiscard]] bool hasNativeLocalVocabularyGather() const noexcept
        {
            return default_device.is_gpu() && tp_ctx && tp_ctx->isLocal() && tp_ctx->degree() > 1 &&
                (tp_ctx->backend() == CollectiveBackendType::NCCL || tp_ctx->backend() == CollectiveBackendType::RCCL);
        }

        /** @brief Resolve the physical sidecar's explicit native full-logit publication.
         * @return True only when a vocabulary-sharded predictor completes a local GPU gather.
         * @throws std::logic_error For unresolved terminal-head intent. */
        [[nodiscard]] bool mtpPublishesNativeGatheredVocabulary() const
        {
            return mtpParticipantLogitsAreVocabularySharded() && hasNativeLocalVocabularyGather();
        }

        /**
         * @brief Return whether MTP replaces a sharded primary head with a mirror.
         * @return True when this participant must bind the replicated terminal
         *         norm and full-vocabulary LM-head weight set.
         * @throws std::logic_error if frontend automatic intent was not compiled.
         *
         * Single-device graphs also own full-vocabulary logits, but they use
         * the primary model weights and therefore return false here. This
         * distinction keeps weight planning separate from output ownership.
         */
        [[nodiscard]] bool mtpUsesMirroredTerminalHeadBinding() const
        {
            const bool mirrored = mtpTerminalHeadIsMirrored(mtp.terminal_head_policy);
            return lm_head_column_parallel && mirrored;
        }

        /** @return Mandatory origin from exact model identity; callers cannot select another QFN convention. */
        [[nodiscard]] MTPShiftedCacheOrigin mtpShiftedCacheOrigin() const noexcept
        { return flash_next ? MTPShiftedCacheOrigin::VisibleZeroHiddenTokenZero : MTPShiftedCacheOrigin::SuccessorPairsOnly; }

        /**
         * @brief Return whether TP participants bind a complete MTP predictor block.
         * @return True only when a retained MTP graph family explicitly owns
         *         replicated dense/shared sidecar weights.
         *
         * This predicate requires a resolved multi-participant TP assignment;
         * `dense_tp_enabled` alone is only a capability bit during early graph
         * construction. It does not cover routed experts. Their residency and
         * sparse execution remain authoritative in the ExpertOverlay plan even
         * when the compact predictor block is replicated.
         */
        [[nodiscard]] bool mtpUsesReplicatedDenseSidecarBinding() const
        {
            const int participant_count =
                tp_config ? tp_config->worldSize() : 1;
            return resolveMTPShiftedKVHeadLayout(
                       mtp,
                       dense_tp_enabled,
                       participant_count) ==
                   MTPShiftedKVHeadLayout::FullModelPerParticipant;
        }

        /**
         * @brief Return whether each participant writes a vocabulary shard.
         * @return True only for an explicitly vocabulary-sharded MTP head on a
         *         column-parallel primary LM-head topology.
         */
        [[nodiscard]] bool mtpParticipantLogitsAreVocabularySharded() const noexcept
        {
            return mtpTerminalLogitsLayout() ==
                   MTPTerminalLogitsLayout::VocabularyShardPerParticipant;
        }

        /**
         * @brief Whether startup must publish the complete forward graph family.
         *
         * A GPU workspace address becomes part of the executable ABI once a
         * graph captures it, while an executable CPU stage likewise retains
         * its bound workspace address. Any configuration that can select more
         * than one forward topology must therefore materialize every topology
         * before the first request executes. MTP contributes grouped verifier
         * and sidecar graphs. The two phase-split dense policies contribute a
         * prefill topology backed by sharded weights and a compact decode
         * topology backed by mirrored or fully replicated weights. Dynamic MoE
         * residency adds an asynchronous maintenance graph plus decode-only
         * ready-wave application buffers, so it independently requires the
         * same complete family declaration. A tiered ExpertOverlay also owns
         * process-local immutable prepared banks whose initial epoch must be
         * published before asynchronous maintenance starts; eagerly building
         * its graph family is what resolves and validates those exact engine
         * identities on every participant rank.
         *
         * Keeping this predicate on the declarative graph configuration prevents
         * factory call sites from accidentally treating MTP as the only source of
         * shape-dependent GPU graph families. In particular, serial-reference
         * runners used by MTP parity tests disable MTP while retaining replicated
         * dense decode, and still require the same eager family publication.
         *
         * @return true when graph-family workspace planning must run eagerly.
         */
        [[nodiscard]] bool requiresEagerWorkspaceFamilyManifest() const noexcept;

        /// Runtime-only decode verifier mode: compute LM-head logits for every
        /// input row instead of the selected final row.
        bool compute_all_position_logits = false;

        /** Immutable setup demand; runtime output selection cannot enlarge this envelope. */
        OrdinaryTerminalProjectionCapacity ordinary_terminal_projection;

        /**
         * @brief Runtime-only grouped MTP verifier graph policy.
         *
         * All-position logits are also required by main-model MTP prefill, so
         * that output policy cannot identify verifier ownership. This explicit
         * flag lets declarative graph builders omit state-publication and
         * diagnostic stages that belong only to condition-producing main
         * forwards.
         */
        bool grouped_mtp_verifier = false;

        /**
         * @brief Graph-owned compact verifier outcome policy for this build.
         *
         * `grouped_mtp_verifier` identifies semantic ownership of recurrent
         * capture slots.  This independent enum identifies the terminal
         * sampling/reduction topology.  Keeping both explicit prevents a
         * stochastic verifier from reusing a cached greedy graph merely because
         * both request all-position logits.
         */
        MTPVerifierOutcomeGraphMode mtp_verifier_outcome_graph_mode =
            MTPVerifierOutcomeGraphMode::Disabled;

        /**
         * @brief Declarative ownership of terminal verifier outcome reduction.
         *
         * Architecture config builders set this independently of runtime MTP
         * enablement.  Runtime graph construction may select a sampling mode,
         * but it may not invent an ownership topology or silently add a rank
         * collective.
         */
        MTPVerifierOutcomeOwnershipPolicy mtp_verifier_outcome_ownership =
            MTPVerifierOutcomeOwnershipPolicy::Unspecified;

        /**
         * @brief Declarative ownership of request-terminal hidden publication.
         *
         * Architecture builders choose this independently of prompt geometry.
         * The graph/runtime system lowers it into a complete prebuilt graph
         * family and may not add a prompt-specific runtime graph as a repair.
         */
        MTPRequestTerminalHiddenPublicationPolicy
            mtp_request_terminal_hidden_publication =
                MTPRequestTerminalHiddenPublicationPolicy::Unspecified;

        /**
         * @brief Declarative ownership of shifted-prefill hidden-row progress.
         *
         * Model graph definitions choose the semantic owner. Reusable graph
         * machinery lowers that policy into backend stages and event edges;
         * orchestrator call sites must not manufacture host row cursors.
         */
        MTPShiftedPrefillHiddenPublicationPolicy
            mtp_shifted_prefill_hidden_publication =
                MTPShiftedPrefillHiddenPublicationPolicy::Unspecified;

        /**
         * @brief Stable arena addresses used by the terminal outcome stage.
         *
         * The orchestrator installs these bindings once during arena
         * initialization.  Graph builders copy only the addresses into stage
         * parameters; request values are refreshed on device before replay.
         */
        MTPVerifierOutcomeGraphBinding mtp_verifier_outcome_graph_binding;

        /**
         * @brief Runtime-only live request-batch condition transaction.
         *
         * A request-batched MTP step first advances one ordinary main-model row
         * per request, samples those target rows, and only then starts sidecar
         * drafting. This mode tells graph builders that every input row is a
         * live decode condition whose terminal logits must be projected. It is
         * deliberately distinct from `compute_all_position_logits`: GDN,
         * short-conv, and KV stages update request-owned live state rather than
         * writing speculative verifier capture slots.
         */
        bool live_mtp_request_batch_condition = false;

        /**
         * @brief Runtime-only: the graph holds one decode row of each of several serving requests.
         *
         * Every row projects logits. A request must get the bytes it gets alone,
         * whatever other requests are in the graph.
         */
        bool serving_group_decode = false;

        /**
         * @brief Runtime-only: the graph is a short piece of one prompt, at most kServingDecodeRows rows.
         *
         * It runs on the kernels for several decode rows. Those of a long prompt have fixed costs that a few rows
         * never earn back, and with these a row has the bytes of a decode. Only its last row projects logits.
         */
        bool serving_prompt_piece = false;

        /**
         * @brief Every row of every forward has the bytes that a decode of that row alone gives.
         *
         * A model declares it when it rounds stored state so coarsely that one differing bit upstream becomes a
         * visible error. Its chunk split and its decode then use the kernels whose rows are independent. This is
         * arithmetic, not MTP verifier work: the rows keep the phase of their forward. The routed FFN service
         * selects such kernels on the CPU only.
         */
        bool row_exact_arithmetic = false;

        /** @return Whether each row of this serving graph is computed like a decoded one. */
        bool servingDecodeRows() const noexcept { return serving_group_decode || serving_prompt_piece; }

        /**
         * @brief Whether small-M stages must use grouped serial-row-equivalent math.
         *
         * Speculative verifier rows, the live grouped condition forward and a
         * grouped serving decode must be byte-identical to serial M=1 decode. This
         * common predicate keeps kernel policy symmetric without conflating
         * their recurrent-state ownership semantics.
         */
        bool usesMTPGroupedDecodeEquivalentRows() const
        {
            /*
             * Graph construction follows retained capacity, not the request's
             * current execution switch.  A capacity-only model context must
             * declare the exact grouped verifier and live-condition kernels
             * that an enabled lease will later capture; the runtime still
             * consults `mtp.enabled` before launching either transaction.
             */
            return servingDecodeRows() || row_exact_arithmetic ||
                   (retainsMTPGraphCapacity(mtp) &&
                    (compute_all_position_logits ||
                     live_mtp_request_batch_condition));
        }

        /// Runtime-only verifier optimization: pack selected hidden rows into a
        /// compact scratch before LM head instead of projecting every row in
        /// the verifier activation tensor. Valid only when
        /// compute_all_position_logits is enabled.
        bool compute_row_indexed_logits = false;
        int row_indexed_logits_row_count = 0;
        /// Optional explicit source rows for compact verifier logits.
        ///
        /// Empty preserves the legacy leading-row contract (`0..row_count-1`).
        /// When populated, the graph validates that the vector length matches
        /// `row_indexed_logits_row_count` and selects these rows before the LM
        /// head. This lets request-batched speculative verification publish a
        /// stable row plan without changing the verifier forward sequence.
        std::vector<int> row_indexed_logits_selected_rows;

        /// TurboQuant context for TQ4 KV cache quantization.
        /// Holds rotation matrix. Not owned by GraphConfig.
        const TurboQuantContext *turboquant_ctx = nullptr;

        /// Block-diagonal orthogonal rotation applied to K/V before Q16_1
        /// quantization to reduce activation kurtosis. When non-null, Q is also
        /// rotated before the attention dot product and the output is inverse-
        /// rotated after the weighted-V accumulation. Not owned by GraphConfig.
        const ActivationRotation *kv_rotation = nullptr;

        /// GPU RoPE-on-read preference. CUDA/ROCm may store pre-RoPE K and apply
        /// the positional transform in their captured device cache-read path.
        /// CPU graph policy deliberately publishes post-RoPE native cache bytes
        /// so Q8/Q16/TurboQuant attention never materializes a conversion shadow.
        /// Cacheless graphs also rotate projected K before attention.
        bool rope_on_read = false;

        // Execution settings
        DeviceId default_device = DeviceId::cpu(); ///< Default device for execution
        bool enable_profiling = false;
        bool enable_validation = false;

        // =================================================================
        // Tool Calling Configuration
        // =================================================================
        /// Tool call output format for this model. Determines how raw model
        /// output text is parsed into structured tool_calls objects.
        /// Default: HERMES_2_PRO (covers Qwen 2.5, Qwen 3, Hermes, etc.)
        /// Set to NONE to disable tool call detection.
        ToolCallFormat tool_call_format = ToolCallFormat::HERMES_2_PRO;

        /// Use graph-managed buffer allocation with aliasing optimization.
        /// When true, the graph builder uses DeviceGraphBufferManager to allocate
        /// activation buffers with automatic aliasing of non-overlapping SCRATCH buffers.
        bool use_graph_buffer_management = true;

        /// Maximum sequence length for buffer allocation (when use_graph_buffer_management=true)
        int max_seq_len = 4096;

        /**
         * @brief Maximum flattened token rows retained by one captured graph family.
         *
         * This is the post-admission graph envelope: it includes the maximum
         * concurrently admitted batch and is therefore allowed to differ from
         * @ref max_seq_len, which remains the full KV-context horizon.  A
         * positive value is published by the production memory planner and
         * must bound every graph-stable model scratch allocation.  Zero is
         * reserved for direct graph-builder construction, where the builder
         * derives a conservative envelope from its explicit build request.
         */
        int max_activation_rows = 0;

        /**
         * @brief Maximum logical requests represented by one retained graph transaction.
         *
         * This is independent of flattened activation rows: MTP contributes
         * several physical verifier rows per request. Distributed retained graph
         * identities must hash the logical request capacity exactly, so graph
         * builders may not infer it by dividing an activation envelope.
         */
        int max_request_count = 1;

        /// Execution policy controlling which operations run
        ExecutionPolicy execution_policy = ExecutionPolicy::allEnabled();

        /// Base DeviceGraphExecutor configuration
        GraphExecutorConfig executor_config = GraphExecutorConfig{};

        /// Fused attention backend selection
        /// - JIT: AVX-512 VNNI optimized (default)
        /// - REFERENCE: Pure C++ implementation for testing
        /// - TILED: Cache-blocked implementation
        /// - Q16_INTEGER: Pure Q16 integer-domain kernel (experimental, requires HybridQ16)
        FusedAttentionBackend fused_attention_backend = FusedAttentionBackend::JIT;

        // =================================================================
        // Heterogeneous Tensor Parallelism (Phase 1c: Proportional TP)
        // =================================================================
        /// Optional TensorParallelConfig for proportional head/FFN/vocab assignment.
        /// When set, overrides equal-split head/KV/FFN computation.
        /// Use for heterogeneous GPU setups (e.g., NVIDIA 73% + AMD 27%).
        std::shared_ptr<TensorParallelConfig> tp_config = nullptr;
        /** Original source/retained-family intent; QueryInterval must match the actual bound assignment. */
        std::optional<TensorParallelAssignmentDeclaration> tp_source_declaration;

        /// Local rank index (used with tp_config to look up assignment)
        int local_rank = 0;

        // =================================================================
        // Multi-Domain Tensor Parallelism (Phase 4.3: Heterogeneous TP)
        // =================================================================
        /// Optional MultiDomainTPConfig for domain-based collective routing.
        /// When set, collective operations (AllreduceStage, AllGatherStage) will
        /// use the domain communicator instead of the global MPI communicator.
        /// This enables heterogeneous TP with separate GPU and CPU domains.
        MultiDomainTPConfig *multi_domain_tp_config = nullptr;

        // =================================================================
        // Tensor Parallelism Context (Polymorphic — LOCAL or GLOBAL)
        // =================================================================
        /// Polymorphic ITPContext for tensor parallelism collective operations.
        /// Set to either an ILocalTPContext* (intra-rank multi-device: NCCL/RCCL/HOST)
        /// or an IGlobalTPContext* (cross-rank: MPI/UPI).
        ///
        /// Graph builders use this via TPAllreduceStage for all TP modes.
        /// Code needing LOCAL TP-specific features (device lists)
        /// should check tp_ctx->isLocal() and static_cast<ILocalTPContext*>.
        ///
        /// In a nested PP+TP topology like:
        ///   PipelineParallel(LocalTP(cuda:0..3), GlobalTP(cpu:0, cpu:1))
        /// each PP stage's GraphConfig has its own tp_ctx for that stage's TP domain.
        ITPContext *tp_ctx = nullptr;

        /// Device index within the TP context (0 to degree-1).
        /// For LOCAL TP: which device within the local TP group.
        /// For GLOBAL TP: which MPI rank within the TP domain.
        /// Each device runs a separate graph instance with sharded weights.
        int tp_device_idx = 0;

        // =================================================================
        // Unified Pipeline Parallel Configuration (Phase 2)
        // =================================================================
        /// Pipeline configuration for PP + TP composition.
        /// When set, graph building uses multi-stage PP-aware logic.
        std::shared_ptr<PipelineConfig> pipeline_config = nullptr;

        /// PP contexts for inter-stage activation transfers.
        /// Key: {from_stage_id, to_stage_id}
        /// Created by the orchestrator and passed to the graph builder.
        std::map<std::pair<int, int>, ILocalPPContext *> pp_contexts;

        /// TP contexts for each domain (one per domain name).
        /// Each domain may have internal tensor parallelism.
        /// Created by the orchestrator and passed to the graph builder.
        std::map<std::string, ITPContext *> domain_tp_contexts;

        /// Helper: Check if unified PP mode is enabled
        bool hasUnifiedPP() const;

        /// Helper: Get the device for a specific layer in unified PP mode
        DeviceId getDeviceForLayer(int layer_idx) const;

        /**
         * @brief Helper to get DeviceShardingAssignment for current rank
         * @return Pointer to assignment, or nullptr if tp_config is not set
         */
        const DeviceShardingAssignment *getAssignment() const
        {
            if (!tp_config)
                return nullptr;
            return &tp_config->forRank(local_rank);
        }

        // =================================================================
        // Global TP Allreduce Precision
        // =================================================================

        /// Optional native GPU TP sum precision. Empty/auto/schema/default uses
        /// the global FP16 policy; no model layer can install a hidden override.
        std::string tp_allreduce_precision_override;

        /**
         * @brief Resolve native GPU TP sum precision for every dense or MoE layer.
         * @return Explicit diagnostic environment selection, then CLI selection,
         *         or the sole global FP16 default.
         *
         * Layer number, attention kind and expert ownership do not select
         * arithmetic. Graph-declared lossless operations carry their own typed
         * arithmetic contract separately from this native-sum default.
         */
        [[nodiscard]] std::string getAllreducePrecision() const
        {
            const auto &env = debugEnv();
            if (env.presence.has("LLAMINAR_ALLREDUCE_PRECISION"))
            {
                auto normalized = normalizeAllreducePrecisionOverride(env.allreduce_precision);
                if (!normalized.empty())
                    return normalized;
            }
            auto override_precision =
                normalizeAllreducePrecisionOverride(tp_allreduce_precision_override);
            if (!override_precision.empty())
                return override_precision;
            return kDefaultAllreducePrecision;
        }

        /**
         * @brief Normalize public precision names and global-default aliases.
         * @param value CLI, plan or diagnostic precision selection.
         * @return Canonical precision or an empty string for the global default.
         */
        static std::string normalizeAllreducePrecisionOverride(std::string value)
        {
            std::transform(value.begin(), value.end(), value.begin(),
                           [](unsigned char c)
                           {
                               return static_cast<char>(std::tolower(c));
            });
            if (value == "auto" || value == "schema" || value == "default" || value == "off")
                return "";
            if (value == "f32")
                return "fp32";
            if (value == "f16")
                return "fp16";
            return value;
        }

        /// Returns true when activation precision is HybridQ16.
        /// Replaces repeated InferenceMode(activation_precision).isHybridQ16() calls.
        bool isHybridQ16() const
        {
            return activation_precision == ActivationPrecision::HybridQ16;
        }

        // =================================================================
        // MoE Configuration
        // =================================================================

        struct MoEConfig
        {
            int num_experts = 0;              ///< Total expert count (e.g. 256 for Qwen3.5)
            int top_k = 0;                    ///< Experts activated per token (e.g. 8)
            int intermediate_size = 0;        ///< Per-expert FFN intermediate dim
            bool norm_topk_prob = false;      ///< Normalize top-k routing weights
            bool has_shared_expert = false;   ///< Has always-active shared expert
            int shared_intermediate_size = 0; ///< Shared expert FFN intermediate dim
            bool shared_expert_gate = false;  ///< Has sigmoid gating on shared expert

            /// Physical distribution of each routed expert's weights and GEMMs.
            RoutedExpertComputePolicy routed_compute_policy =
                RoutedExpertComputePolicy::Apportioned;

            /// Phase-specific scheduling over complete routed-expert residents.
            RoutedExpertPhasePolicy routed_phase_policy =
                RoutedExpertPhasePolicy::Uniform;

            /// M=1 decode and grouped-verifier row assignment policy.
            RoutedExpertAssignmentPolicy routed_decode_assignment_policy =
                RoutedExpertAssignmentPolicy::StaticOwner;

            /// Ordinary prefill row assignment policy.
            RoutedExpertAssignmentPolicy routed_prefill_assignment_policy =
                RoutedExpertAssignmentPolicy::StaticOwner;

            /// Explicit, non-combinatorial view of all MoE execution axes.
            MoEExecutionPolicy execution_policy = makeMoEExecutionPolicy(
                DenseParallelPolicy::TensorParallel,
                RoutedExpertComputePolicy::Apportioned);

            /// Model-independent ordering used for immutable whole-expert owners.
            RoutedExpertOwnerOrder owner_order = RoutedExpertOwnerOrder::Ordinal;

            /// Participant coordinates used to derive a per-layer owner mask.
            int owner_participant_index = 0;
            int owner_participant_count = 1;

            /// Static contiguous expert-id range owned by this TP participant.
            /// This cached representation is valid only for Ordinal ordering;
            /// count < 0 means callers must use the policy-derived mask or that
            /// routed expert output is full/replicated.
            int local_expert_start = 0;
            int local_expert_count = -1;

            /// Bounded remote hot-expert cache configuration for dynamic placement.
            MoEHotExpertCacheConfig hot_expert_cache;

            /// Explicit semantic policy for routed expert replicas.
            ExpertReplicaPolicy expert_replica_policy =
                ExpertReplicaPolicy::HotExpertReplicaCache;

            /// Ordinary prefill assignment economy and graph-window policy.
            RoutedExpertPrefillRuntimeConfig routed_prefill_config;

            /// Durable residency-maintenance controller configuration.
            MoERebalanceRuntimeConfig rebalance_config;

            /// Optional host-visible histogram for decode expert tracking.
            /// Host-resident ExpertOverlay owns this object; a captured
            /// accelerator authority deliberately leaves the pointer null and
            /// publishes its routing evidence into device-resident banks.
            DecodeExpertHistogram *decode_histogram = nullptr;

            /// Layer index that should advance the decode histogram token window.
            ///
            /// Some MoE models have non-routed tail layers. The histogram
            /// allocates by transformer layer index, but the token window must
            /// advance at the final routed MoE layer, not necessarily
            /// n_layers - 1. A negative value preserves the legacy final-layer
            /// default for models that do not specify this explicitly.
            int decode_histogram_token_boundary_layer = -1;

            /** Sole typed writer of durable routed-expert placement. */
            MoEDurableResidencyAuthorityKind durable_residency_authority =
                MoEDurableResidencyAuthorityKind::None;

            /** Frozen physical execution backend of that sole authority. */
            MoEOverlayAuthorityExecutionKind authority_execution =
                MoEOverlayAuthorityExecutionKind::Unresolved;

            /// Optional same-layer routed-expert placement/overlay plan.
            std::shared_ptr<MoERoutedExpertPlacementPlan> routed_expert_plan = nullptr;

            /// Runtime-resolved overlay descriptor for domain devices, ranks, and MVP lowering.
            std::shared_ptr<MoEExpertOverlayRuntimePlan> expert_overlay_runtime_plan = nullptr;

            /// Optional rank-role execution plan used by overlay preparation and diagnostics.
            std::shared_ptr<const MoEExpertOverlayExecutionPlan> expert_overlay_execution_plan = nullptr;

            /**
             * Process-local device-owned sparse publication fabric for a
             * multi-GPU continuation domain. Every participant graph retains
             * this exact owner so mapped aliases and epochs outlive captures.
             */
            std::shared_ptr<MoEOverlayNodeLocalRouteExchange>
                node_local_route_exchange = nullptr;

            /**
             * Physical continuation-local route publication selected before
             * graph construction. Multi-GPU distributed continuation graphs
             * reject `Unresolved` rather than inferring policy from a pointer.
             */
            MoEOverlayNodeLocalRouteTransportPolicy
                node_local_route_transport_policy{};

            /// Versioned, transactional authority for live overlay residency.
            std::shared_ptr<MoEOverlayResidencyAuthority>
                expert_overlay_residency_authority = nullptr;

            /**
             * @brief Return whether arbitrary-tier ExpertOverlay owns placement.
             * @return True only for the shared RCU authority.
             */
            [[nodiscard]] bool usesExpertOverlayDurableResidencyAuthority() const noexcept
            {
                return durable_residency_authority ==
                       MoEDurableResidencyAuthorityKind::ExpertOverlayRCU;
            }

            /** Process-local prepared-engine banks selected by packet epoch. */
            std::shared_ptr<MoEOverlayParticipantResidencyRegistry>
                expert_overlay_participant_residency = nullptr;

            /** Original CPU expert-domain context, retained through every local
             * fragment collective and retired explicitly after graph owners.
             * GPU-only ranks outside that domain carry no context. */
            std::shared_ptr<IGlobalTPContext> expert_overlay_cpu_joint_context;

            /// Optional MPI context dedicated to overlay domain-worker commands.
            /// It is intentionally separate from the graph-builder MPI context so
            /// continuation-root graphs can avoid unrelated world collectives.
            std::shared_ptr<IMPIContext> overlay_mpi_ctx = nullptr;

            /// Optional PMA-admitted CPU SSD-backed routed-expert cache (Issue #76).
            std::shared_ptr<class CpuRoutedExpertStorageCache> cpu_expert_storage_cache = nullptr;

            /**
             * Setup-owned node-local activation channels after bilateral NUMA
             * first-touch. Captured graph builders resolve these immutable
             * objects and must never create a replacement lazily.
             */
            std::shared_ptr<MoEOverlayRankBatchTransportRegistry>
                rank_batch_transport_registry = nullptr;
            /** Same original source/row declaration retained by the admitted channel registry. */
            std::shared_ptr<const MoEOverlayActivationBatchInventory> activation_batch_inventory;

            /**
             * Node-local mapped control pages for a heterogeneous or
             * multi-group all-GPU ExpertOverlay authority.
             *
             * The object exposes process-local device aliases only. Policy
             * and lifecycle mutations are performed by captured CUDA/HIP
             * kernels; graph builders must never treat its POSIX mapping as a
             * host-side placement mirror.
             */
            std::shared_ptr<MoEOverlayNodeLocalDeviceControllerFabric>
                device_controller_fabric = nullptr;

            /// Returns true if MoE is enabled
            bool enabled() const { return num_experts > 0 && top_k > 0; }
        } moe;

        /// Refresh the explicit policy value after one of its source axes changes.
        void refreshMoEExecutionPolicy()
        {
            dense_parallel_policy = denseParallelPolicyFromFlags(
                dense_tp_enabled,
                dense_tp_decode_replicated,
                dense_tp_decode_mirrored_embedding);
            moe.execution_policy = makeMoEExecutionPolicy(
                dense_parallel_policy,
                moe.routed_compute_policy,
                moe.routed_decode_assignment_policy,
                moe.routed_prefill_assignment_policy,
                moe.routed_phase_policy);
            moe.expert_replica_policy =
                expertReplicaPolicyFromHotExpertCache(moe.hot_expert_cache);
        }

        // =================================================================
        // Heterogeneous Layer Configuration (Phase B)
        // =================================================================

        /// Per-layer type names (e.g., "full_attention", "gdn").
        /// When non-empty, size must equal n_layers.
        /// Used by schema factories to assign named templates.
        std::vector<std::string> layer_types;

        /// Per-layer FFN intermediate dimensions (for variable-width FFN).
        /// When non-empty, size must equal n_layers.
        /// Empty = all layers use `d_ff`.
        std::vector<int> layer_d_ff;

        /// Per-layer KV head counts (for variable GQA ratios).
        /// When non-empty, size must equal n_layers.
        /// Empty = all layers use `n_kv_heads`.
        std::vector<int> layer_n_kv_heads;

        /// Per-layer query head counts (for variable head configs).
        /// When non-empty, size must equal n_layers.
        /// Empty = all layers use `n_heads`.
        std::vector<int> layer_n_heads;

        /// Partial RoPE factor — fraction of head_dim that receives rotation.
        /// 1.0 = full RoPE (default, standard transformers).
        /// <1.0 = partial RoPE (e.g., 0.5 means first half of head_dim gets RoPE,
        ///         second half is pass-through). Used by Qwen 3.5 GDN layers.
        float partial_rotary_factor = 1.0f;

        // ── GDN (Gated Delta Network) Configuration ─────────────────────

        struct GDNConfig
        {
            int conv_kernel_size = 0; ///< Short convolution kernel width (e.g., 4 for Qwen 3.5)
            int state_size = 0;       ///< Recurrence state dimension (== head_dim)
            int inner_size = 0;       ///< Inner projection size (ssm.inner_size in GGUF)
            int group_count = 0;      ///< Group count (ssm.group_count in GGUF)
            int time_step_rank = 0;   ///< Time-step rank (ssm.time_step_rank in GGUF)

            /// Full attention layer interval (e.g. 4 = every 4th layer is FA)
            /// 0 means all layers use the default template (no hybrid)
            int full_attention_interval = 0;

            /// Returns true if GDN is configured
            bool enabled() const { return conv_kernel_size > 0 && state_size > 0; }
        } gdn;

        /// Per-layer head dimensions (for variable head_dim across layer types).
        /// When non-empty, size must equal n_layers.
        /// Empty = all layers use `head_dim`.
        std::vector<int> layer_head_dim;

        /// Whether attention output gating (sigmoid) is used
        bool has_attention_output_gate = false;

        /// Whether RMSNorm uses subtract-one weight transform:
        /// gamma_effective = 1.0 + gamma_stored (DeepSeek/Qwen3.5 convention)
        bool rms_norm_subtract_one = false;

        /// Get FFN dimension for a specific layer (falls back to d_ff)
        int getLayerDFF(int layer_idx) const
        {
            if (!layer_d_ff.empty() && layer_idx < static_cast<int>(layer_d_ff.size()))
                return layer_d_ff[layer_idx];
            return d_ff;
        }

        /// Get KV head count for a specific layer (falls back to n_kv_heads)
        int getLayerNKVHeads(int layer_idx) const
        {
            if (!layer_n_kv_heads.empty() && layer_idx < static_cast<int>(layer_n_kv_heads.size()))
                return layer_n_kv_heads[layer_idx];
            return n_kv_heads;
        }

        /// Get query head count for a specific layer (falls back to n_heads)
        int getLayerNHeads(int layer_idx) const
        {
            if (!layer_n_heads.empty() && layer_idx < static_cast<int>(layer_n_heads.size()))
                return layer_n_heads[layer_idx];
            return n_heads;
        }

        /// Get head dimension for a specific layer (falls back to head_dim)
        int getLayerHeadDim(int layer_idx) const
        {
            if (!layer_head_dim.empty() && layer_idx < static_cast<int>(layer_head_dim.size()))
                return layer_head_dim[layer_idx];
            return head_dim;
        }

        /// Returns true if layer at idx is a full-attention layer (vs GDN)
        bool isFullAttentionLayer(int layer_idx) const
        {
            if (!layer_types.empty() && layer_idx < static_cast<int>(layer_types.size()))
                return layer_types[layer_idx] == "full_attention";
            return true; // no heterogeneous config = all FA
        }

        /// Returns true if this model has GDN (gated delta network) layers
        bool hasGDN() const { return gdn.enabled(); }

        /**
         * @brief Whether the graph has recurrent (GDN) layers beside its attention layers.
         *
         * GDN geometry in the model metadata alone does not make a model
         * hybrid: a qwen35 model whose layers are all full attention keeps
         * that geometry and has no recurrent state.
         */
        bool hasRecurrentLayers() const
        {
            return hasGDN() && std::find(layer_types.begin(), layer_types.end(), "gdn") != layer_types.end();
        }

        /// Returns true if this model uses MoE
        bool isMoE() const { return moe.enabled(); }

        /// Returns true if this model has heterogeneous layer types
        bool hasHeterogeneousLayers() const { return !layer_types.empty(); }
    };

    // =========================================================================
    // Weight Structures
    // =========================================================================

    /**
     * @brief Layer weights for attention and FFN blocks
     *
     * Raw pointers since the graph builder does NOT own these weights.
     * Supports all standard transformer architectures:
     * - Qwen2: uses q_bias, k_bias, v_bias
     * - Qwen3: uses q_norm, k_norm (QK normalization)
     * - Qwen3.5: uses GDN weights (attn_qkv, attn_gate, ssm_*, gdn_norm)
     * - Llama: uses subset (no biases, no QK norms)
     */
    struct LayerWeights
    {
        Qwen4ExpLayerWeights<TensorBase *> flash_next; ///< Typed branch, indexer and PLE views.
        DeepSeekV4LayerWeights<TensorBase *> deepseek_v4; ///< DeepSeek-V4 extension views.
        DeepSeekV41LayerWeights<TensorBase *> deepseek_v41; ///< DeepSeek-V4.1 extension views.
        NemoChonkLayerWeights nemochonk;               ///< Typed GDP, MQA+DSA, Wide-Res, and Latent Shortcut MoE views.
        // Attention weights (Full Attention layers)
        TensorBase *wq = nullptr;        ///< Query projection
        TensorBase *wk = nullptr;        ///< Key projection
        TensorBase *wv = nullptr;        ///< Value projection
        TensorBase *wo = nullptr;        ///< Output projection
        TensorBase *attn_norm = nullptr; ///< Pre-attention norm gamma

        // Attention biases (optional, e.g., Qwen2 uses Q/K/V biases)
        TensorBase *q_bias = nullptr; ///< Query bias [d_model]
        TensorBase *k_bias = nullptr; ///< Key bias [n_kv_heads * head_dim]
        TensorBase *v_bias = nullptr; ///< Value bias [n_kv_heads * head_dim]

        // QK norm weights (optional, e.g., Qwen3 per-head RMSNorm before RoPE)
        TensorBase *q_norm = nullptr; ///< Q norm gamma [head_dim]
        TensorBase *k_norm = nullptr; ///< K norm gamma [head_dim]

        // GDN (Gated Delta Network) weights — used by Qwen3.5 GDN layers
        TensorBase *attn_qkv = nullptr;    ///< Fused QKV projection [d_model, 2*inner_size]
        TensorBase *attn_gate = nullptr;   ///< Output gate Z [d_model, inner_size]
        TensorBase *ssm_alpha = nullptr;   ///< Alpha projection (decay) [d_model, time_step_rank]
        TensorBase *ssm_beta = nullptr;    ///< Beta projection (input gate) [d_model, time_step_rank]
        TensorBase *ssm_conv1d = nullptr;  ///< Short conv1d weights [kernel, inner_size*2]
        TensorBase *ssm_dt_bias = nullptr; ///< Time-step bias [time_step_rank]
        TensorBase *ssm_a = nullptr;       ///< Decay parameter A [time_step_rank]
        TensorBase *ssm_norm = nullptr;    ///< GDN output norm gamma [state_size]
        TensorBase *ssm_out = nullptr;     ///< GDN output projection [inner_size, d_model]

        // FFN weights
        TensorBase *gate_proj = nullptr; ///< FFN gate projection
        TensorBase *up_proj = nullptr;   ///< FFN up projection
        TensorBase *down_proj = nullptr; ///< FFN down projection
        TensorBase *ffn_norm = nullptr;  ///< Pre-FFN norm gamma

        // MoE (Mixture of Experts) weights — used by Qwen3.5 MoE layers
        TensorBase *moe_gate = nullptr;               ///< Router gate [num_experts, d_model]
        TensorBase *moe_gate_exps = nullptr;          ///< Expert gate projections 3D [num_experts, intermediate, d_model]
        TensorBase *moe_up_exps = nullptr;            ///< Expert up projections 3D [num_experts, intermediate, d_model]
        TensorBase *moe_down_exps = nullptr;          ///< Expert down projections 3D [num_experts, d_model, intermediate]
        TensorBase *shared_expert_gate = nullptr;     ///< Shared expert gate proj [intermediate, d_model]
        TensorBase *shared_expert_up = nullptr;       ///< Shared expert up proj [intermediate, d_model]
        TensorBase *shared_expert_down = nullptr;     ///< Shared expert down proj [d_model, intermediate]
        TensorBase *shared_expert_gate_inp = nullptr; ///< Shared expert sigmoid gate [d_model]

        // Optional graph-facing bindings for prepared-weight lookup. Legacy
        // tests and hand-built graphs can leave these null; frozen model paths
        // populate them through toLegacyLayerWeights().
        const WeightBinding *wq_binding = nullptr;
        const WeightBinding *wk_binding = nullptr;
        const WeightBinding *wv_binding = nullptr;
        const WeightBinding *wo_binding = nullptr;
        const WeightBinding *gate_proj_binding = nullptr;
        const WeightBinding *up_proj_binding = nullptr;
        const WeightBinding *down_proj_binding = nullptr;
    };

    /**
     * @brief Graph-facing layer weight bindings.
     *
     * This is the Phase 6 bridge from frozen model-weight bindings to the
     * legacy TensorBase* stage params. Graph builders can inspect identity,
     * residency, and prepared refs while existing stages continue to consume
     * raw tensor pointers through toLegacyLayerWeights().
     */
    struct LayerWeightBindings
    {
        Qwen4ExpLayerWeights<const WeightBinding *> flash_next; ///< Frozen extension identities.
        DeepSeekV4LayerWeights<const WeightBinding *> deepseek_v4; ///< Frozen DeepSeek-V4 identities.
        DeepSeekV41LayerWeights<const WeightBinding *> deepseek_v41; ///< Frozen DeepSeek-V4.1 identities.
        // Attention weights (Full Attention layers)
        const WeightBinding *wq = nullptr;
        const WeightBinding *wk = nullptr;
        const WeightBinding *wv = nullptr;
        const WeightBinding *wo = nullptr;
        const WeightBinding *attn_norm = nullptr;

        // Attention biases
        const WeightBinding *q_bias = nullptr;
        const WeightBinding *k_bias = nullptr;
        const WeightBinding *v_bias = nullptr;

        // QK norm weights
        const WeightBinding *q_norm = nullptr;
        const WeightBinding *k_norm = nullptr;

        // GDN weights
        const WeightBinding *attn_qkv = nullptr;
        const WeightBinding *attn_gate = nullptr;
        const WeightBinding *ssm_alpha = nullptr;
        const WeightBinding *ssm_beta = nullptr;
        const WeightBinding *ssm_conv1d = nullptr;
        const WeightBinding *ssm_dt_bias = nullptr;
        const WeightBinding *ssm_a = nullptr;
        const WeightBinding *ssm_norm = nullptr;
        const WeightBinding *ssm_out = nullptr;

        // FFN weights
        const WeightBinding *gate_proj = nullptr;
        const WeightBinding *up_proj = nullptr;
        const WeightBinding *down_proj = nullptr;
        const WeightBinding *ffn_norm = nullptr;

        // MoE weights
        const WeightBinding *moe_gate = nullptr;
        const WeightBinding *moe_gate_exps = nullptr;
        const WeightBinding *moe_up_exps = nullptr;
        const WeightBinding *moe_down_exps = nullptr;
        const WeightBinding *shared_expert_gate = nullptr;
        const WeightBinding *shared_expert_up = nullptr;
        const WeightBinding *shared_expert_down = nullptr;
        const WeightBinding *shared_expert_gate_inp = nullptr;
    };

    /**
     * @brief Model-facing weights for one MTP/next-token-prediction depth.
     *
     * MTP sidecars are not part of the main transformer layer loop. They still
     * contain a normal full-attention block plus projection/norm weights that
     * combine the draft-token embedding with the terminal hidden row.
     */
    struct MTPDepthWeights
    {
        HyperConnectionWeights<TensorBase *> hyper_connection_head;
        TensorBase *nemochonk_hc_head_read = nullptr; ///< [3] NemoChonk trunk head wide-res readout weights. ///< Predictor's terminal branch mixer.
        int depth_index = 0;
        int source_layer_index = -1;
        bool nextn_block_layout = false;

        TensorBase *fc = nullptr;
        TensorBase *pre_fc_norm_hidden = nullptr;
        TensorBase *pre_fc_norm_embedding = nullptr;
        TensorBase *final_norm = nullptr;
        const WeightBinding *fc_binding = nullptr;
        LayerWeights fa_block;
    };

    struct MTPWeights
    {
        int depth = 0;
        bool use_dedicated_embeddings = false;
        std::vector<MTPDepthWeights> depths;

        bool empty() const { return depth <= 0 || depths.empty(); }
    };

    struct MTPForwardInput
    {
        /** Original Full/Chained cache role selected by the retained sidecar owner. */
        MTPSidecarCaptureRole capture_role = MTPSidecarCaptureRole::Full;
        const int *draft_token_ids = nullptr;
        /**
         * @brief Optional device-resident draft token IDs.
         *
         * When set on a GPU graph, embedding stages read token IDs directly
         * from this stable device buffer instead of uploading `draft_token_ids`
         * from host memory. The host pointer may still be populated for logging,
         * CPU fallback, or graph-cache bookkeeping, but the device pointer is
         * the execution source of truth.
         */
        const void *draft_token_ids_device = nullptr;
        TensorBase *terminal_hidden = nullptr;
        IKVCache *kv_cache = nullptr;
        const int *position_ids = nullptr;
        /**
         * @brief Optional device-resident INT32 position IDs for GPU sidecars.
         *
         * When set, MTP RoPE stages consume row positions directly from device
         * memory.  This keeps request-batched verifier/sidecar replay graph
         * capturable and avoids the per-step host position upload that Phase 10
         * is removing.
         */
        const void *position_ids_device = nullptr;
        const std::vector<int> *sequence_lengths = nullptr;
        const int32_t *sequence_lengths_device = nullptr;
        int batch_size = 1;
        int seq_len = 1;
        /**
         * @brief First request-local sequence slot addressed by this sidecar graph.
         *
         * Ordinary grouped decode starts at zero. Batched shifted-prefill may
         * group several temporal rows from one request, so its one-request
         * graph must append to that request's actual cache slot instead of
         * silently publishing every payload into slot zero.
         */
        int first_sequence_index = 0;
        /**
         * @brief Pooled serving seat of the MTP-shifted history (CPU), instead of @p kv_cache.
         *
         * Set only on the pooled serving route: the predictor's append and
         * attention then use this seat's prepared transaction for one
         * request. Excludes @p kv_cache.
         */
        PooledKVBlockForward *pooled_kv = nullptr;
        /** @brief The pages of a GPU serving session, instead of a cache. */
        IPagedBodyRecorder *paged_body = nullptr;
        /** @brief The seats of several requests, one row each, instead of @p pooled_kv. */
        const std::vector<PooledKVBlockForward *> *pooled_kv_group = nullptr;
        /**
         * @brief Exact producer stream for one-time sidecar device-state publication.
         *
         * GPU MoE sidecar construction may publish immutable runtime
         * descriptors before its first execution. The orchestrator supplies a
         * non-null stream and orders the eventual execution stream after that
         * producer with a named device event.
         */
        void *device_state_publication_stream = nullptr;
        DeviceId device = DeviceId::cpu();
        BufferId terminal_hidden_buffer_id = BufferId::PREFIX_TERMINAL_HIDDEN;
        bool kv_cache_only = false;
        /** When true on ROCm native local-TP sidecars, reduce local shard to 8B (val, id) pair before AllGather. */
        bool compact_shard_argmax = false;
        /** When true on CPU M=1 unpenalized greedy draft steps, exact-certified shadow argmax screening is allowed. */
        bool cpu_greedy_shadow_argmax = false;
        float *argmax_partial_values_device = nullptr;
        int32_t *argmax_partial_indices_device = nullptr;
        int argmax_partial_capacity = 0;
        /** Track 77 Lever B: guaranteed offline special-token rows on this shard outside prefix_cols. */
        int draft_shortlist_min_extra = 0;
        /** Original construction purpose; declarations never acquire execution authority. */
        ForwardGraphSubmissionIntent graph_submission_intent =
            ForwardGraphSubmissionIntent::Execute;
    };

    struct MTPForwardOutput
    {
        /**
         * @brief Native MTP-head output owned by this graph participant.
         *
         * The resolved terminal-head layout determines this tensor exactly: it
         * is a local vocabulary shard for explicit vocabulary-sharded GlobalTP
         * and a complete row for single-device or mirrored execution at any TP
         * scope.
         */
        TensorBase *logits = nullptr;

        /**
         * @brief Full-vocabulary GlobalTP sidecar rows produced by allgather.
         *
         * Explicit vocabulary-sharded GlobalTP gathers only its compact MTP
         * sidecar rows for sampling. Mirrored terminal-head policy leaves this
         * pointer null because every rank already owns the complete
         * distribution; a schema placeholder must never be advertised as a
         * produced tensor.
         */
        TensorBase *gathered_logits = nullptr;
        TensorBase *hidden = nullptr;

        TensorBase *embedding = nullptr;
        TensorBase *norm_hidden = nullptr;
        TensorBase *norm_embedding = nullptr;
        TensorBase *concat = nullptr;
        TensorBase *projected = nullptr;

        TensorBase *q = nullptr;
        TensorBase *k = nullptr;
        TensorBase *v = nullptr;
        TensorBase *k_full_prefill = nullptr;
        TensorBase *v_full_prefill = nullptr;
        TensorBase *q_raw = nullptr;
        TensorBase *q_gate = nullptr;
        TensorBase *attn_output = nullptr;
        TensorBase *attn_proj = nullptr;
        TensorBase *gate = nullptr;
        TensorBase *up = nullptr;
        TensorBase *ffn_output = nullptr;

        /// Complete policy-selected MoE borrows; absent for dense or KV-only sidecars.
        std::optional<MoEActivationBindings> moe;
    };

    struct MTPDepthWeightBindings
    {
        HyperConnectionWeights<const WeightBinding *> hyper_connection_head;
        int depth_index = 0;
        int source_layer_index = -1;
        bool nextn_block_layout = false;

        const WeightBinding *fc = nullptr;
        const WeightBinding *pre_fc_norm_hidden = nullptr;
        const WeightBinding *pre_fc_norm_embedding = nullptr;
        const WeightBinding *final_norm = nullptr;
        LayerWeightBindings fa_block;
    };

    struct MTPWeightBindings
    {
        int depth = 0;
        bool use_dedicated_embeddings = false;
        std::vector<MTPDepthWeightBindings> depths;

        bool empty() const { return depth <= 0 || depths.empty(); }
    };

    inline TensorBase *legacyTensor(const WeightBinding *binding)
    {
        return binding ? binding->tensor : nullptr;
    }

    inline LayerWeights toLegacyLayerWeights(const LayerWeightBindings &bindings)
    {
        LayerWeights weights;
        weights.flash_next = mapQwen4ExpLayerWeights(bindings.flash_next, legacyTensor);
        weights.deepseek_v4 = mapDeepSeekV4LayerWeights(bindings.deepseek_v4, legacyTensor);
        weights.deepseek_v41 = mapDeepSeekV41LayerWeights(bindings.deepseek_v41, legacyTensor);
        weights.wq = legacyTensor(bindings.wq);
        weights.wk = legacyTensor(bindings.wk);
        weights.wv = legacyTensor(bindings.wv);
        weights.wo = legacyTensor(bindings.wo);
        weights.attn_norm = legacyTensor(bindings.attn_norm);
        weights.q_bias = legacyTensor(bindings.q_bias);
        weights.k_bias = legacyTensor(bindings.k_bias);
        weights.v_bias = legacyTensor(bindings.v_bias);
        weights.q_norm = legacyTensor(bindings.q_norm);
        weights.k_norm = legacyTensor(bindings.k_norm);
        weights.attn_qkv = legacyTensor(bindings.attn_qkv);
        weights.attn_gate = legacyTensor(bindings.attn_gate);
        weights.ssm_alpha = legacyTensor(bindings.ssm_alpha);
        weights.ssm_beta = legacyTensor(bindings.ssm_beta);
        weights.ssm_conv1d = legacyTensor(bindings.ssm_conv1d);
        weights.ssm_dt_bias = legacyTensor(bindings.ssm_dt_bias);
        weights.ssm_a = legacyTensor(bindings.ssm_a);
        weights.ssm_norm = legacyTensor(bindings.ssm_norm);
        weights.ssm_out = legacyTensor(bindings.ssm_out);
        weights.gate_proj = legacyTensor(bindings.gate_proj);
        weights.up_proj = legacyTensor(bindings.up_proj);
        weights.down_proj = legacyTensor(bindings.down_proj);
        weights.ffn_norm = legacyTensor(bindings.ffn_norm);
        weights.moe_gate = legacyTensor(bindings.moe_gate);
        weights.moe_gate_exps = legacyTensor(bindings.moe_gate_exps);
        weights.moe_up_exps = legacyTensor(bindings.moe_up_exps);
        weights.moe_down_exps = legacyTensor(bindings.moe_down_exps);
        weights.shared_expert_gate = legacyTensor(bindings.shared_expert_gate);
        weights.shared_expert_up = legacyTensor(bindings.shared_expert_up);
        weights.shared_expert_down = legacyTensor(bindings.shared_expert_down);
        weights.shared_expert_gate_inp = legacyTensor(bindings.shared_expert_gate_inp);
        weights.wq_binding = bindings.wq;
        weights.wk_binding = bindings.wk;
        weights.wv_binding = bindings.wv;
        weights.wo_binding = bindings.wo;
        weights.gate_proj_binding = bindings.gate_proj;
        weights.up_proj_binding = bindings.up_proj;
        weights.down_proj_binding = bindings.down_proj;
        return weights;
    }

    inline MTPDepthWeights toLegacyMTPDepthWeights(const MTPDepthWeightBindings &bindings)
    {
        MTPDepthWeights weights;
        weights.hyper_connection_head = mapHyperConnectionWeights(bindings.hyper_connection_head, legacyTensor);
        weights.depth_index = bindings.depth_index;
        weights.source_layer_index = bindings.source_layer_index;
        weights.nextn_block_layout = bindings.nextn_block_layout;
        weights.fc = legacyTensor(bindings.fc);
        weights.pre_fc_norm_hidden = legacyTensor(bindings.pre_fc_norm_hidden);
        weights.pre_fc_norm_embedding = legacyTensor(bindings.pre_fc_norm_embedding);
        weights.final_norm = legacyTensor(bindings.final_norm);
        weights.fc_binding = bindings.fc;
        weights.fa_block = toLegacyLayerWeights(bindings.fa_block);
        return weights;
    }

    inline MTPWeights toLegacyMTPWeights(const MTPWeightBindings &bindings)
    {
        MTPWeights weights;
        weights.depth = bindings.depth;
        weights.use_dedicated_embeddings = bindings.use_dedicated_embeddings;
        weights.depths.reserve(bindings.depths.size());
        for (const auto &depth : bindings.depths)
            weights.depths.push_back(toLegacyMTPDepthWeights(depth));
        return weights;
    }

    /**
     * @brief Model-level frozen weight bindings.
     */
    struct ModelWeightBindings
    {
        HyperConnectionWeights<const WeightBinding *> hyper_connection_head;
        DeepSeekV4HyperConnectionWeights<const WeightBinding *> deepseek_v4_head; ///< output_hc_{fn,base,scale}.
        const WeightBinding *embedding_table = nullptr;
        const WeightBinding *final_norm = nullptr;
        const WeightBinding *lm_head = nullptr;
        MTPWeightBindings mtp;

        std::function<LayerWeightBindings(int layer_idx)> get_layer_weights;

        /** @brief Exact persistent allocation owner carried from the frozen source plan. */
        PhysicalMemoryOwner physical_memory_owner = PhysicalMemoryOwner::Count;
        const FrozenModelWeightSet *original_frozen_source = nullptr; ///< Same borrowed source retained by get_layer_weights; immutable metadata only.
    };

    /**
     * @brief Model-level weights
     *
     * Provides access to global weights and per-layer accessor.
     */
    struct ModelWeights
    {
        HyperConnectionWeights<TensorBase *> hyper_connection_head;
        DeepSeekV4HyperConnectionWeights<TensorBase *> deepseek_v4_head; ///< output_hc_{fn,base,scale}.
        TensorBase *nemochonk_hc_head_read = nullptr; ///< [3] NemoChonk trunk head wide-res readout weights.
        TensorBase *embedding_table = nullptr; ///< [vocab_size, d_model]
        TensorBase *final_norm = nullptr;      ///< [d_model]
        TensorBase *lm_head = nullptr;         ///< [vocab_size, d_model]
        MTPWeights mtp;

        /// Accessor for per-layer weights
        std::function<LayerWeights(int layer_idx)> get_layer_weights;
    };

    inline ModelWeights toLegacyModelWeights(const ModelWeightBindings &bindings)
    {
        ModelWeights weights;
        weights.hyper_connection_head = mapHyperConnectionWeights(bindings.hyper_connection_head, legacyTensor);
        weights.deepseek_v4_head = {legacyTensor(bindings.deepseek_v4_head.fn), legacyTensor(bindings.deepseek_v4_head.base),
                                    legacyTensor(bindings.deepseek_v4_head.scale)};
        weights.embedding_table = legacyTensor(bindings.embedding_table);
        weights.final_norm = legacyTensor(bindings.final_norm);
        weights.lm_head = legacyTensor(bindings.lm_head);
        weights.mtp = toLegacyMTPWeights(bindings.mtp);
        if (bindings.get_layer_weights)
        {
            weights.get_layer_weights = [get_layer_weights = bindings.get_layer_weights](int layer_idx)
            {
                return toLegacyLayerWeights(get_layer_weights(layer_idx));
            };
        }
        return weights;
    }

    inline const WeightBinding *optionalGlobalBinding(
        const FrozenModelWeightSet &weight_set,
        const std::string &canonical_name)
    {
        try
        {
            return &weight_set.global(canonical_name);
        }
        catch (const std::exception &)
        {
            return nullptr;
        }
    }

    inline std::vector<int> discoverNextNMTPLayers(const FrozenModelWeightSet &weight_set)
    {
        std::vector<int> layers;
        for (const auto &binding : weight_set.bindings())
        {
            const std::string &name = binding.identity.canonical_name;
            if (name.find(".nextn.eh_proj.weight") == std::string::npos)
                continue;
            const int layer = inferWeightLayer(name);
            if (layer >= 0)
                layers.push_back(layer);
        }

        std::sort(layers.begin(), layers.end());
        layers.erase(std::unique(layers.begin(), layers.end()), layers.end());
        return layers;
    }

    inline MTPDepthWeightBindings makeNextNDepthWeightBindings(
        const FrozenModelWeightSet &weight_set,
        int depth_index,
        int source_layer_index)
    {
        auto get = [&weight_set, source_layer_index](const std::string &suffix)
        {
            return weight_set.optionalLayer(source_layer_index, suffix);
        };

        MTPDepthWeightBindings depth;
        depth.depth_index = depth_index;
        depth.source_layer_index = source_layer_index;
        depth.nextn_block_layout = true;
        depth.fc = get("nextn.eh_proj.weight");
        depth.pre_fc_norm_hidden = get("nextn.hnorm.weight");
        depth.pre_fc_norm_embedding = get("nextn.enorm.weight");
        depth.final_norm = get("nextn.shared_head_norm.weight");
        depth.hyper_connection_head = loadHyperConnectionWeights(get, "nextn.hc_head_");
        depth.fa_block.flash_next = loadQwen4ExpLayerWeights(get);

        depth.fa_block.wq = get("attn_q.weight");
        depth.fa_block.wk = get("attn_k.weight");
        depth.fa_block.wv = get("attn_v.weight");
        depth.fa_block.wo = get("attn_output.weight");
        depth.fa_block.attn_norm = get("attn_norm.weight");
        depth.fa_block.q_norm = get("attn_q_norm.weight");
        depth.fa_block.k_norm = get("attn_k_norm.weight");
        depth.fa_block.ffn_norm = get("post_attention_norm.weight");
        depth.fa_block.gate_proj = get("ffn_gate.weight");
        depth.fa_block.up_proj = get("ffn_up.weight");
        depth.fa_block.down_proj = get("ffn_down.weight");

        depth.fa_block.moe_gate = get("ffn_gate_inp.weight");
        depth.fa_block.moe_gate_exps = get("ffn_gate_exps.weight");
        depth.fa_block.moe_up_exps = get("ffn_up_exps.weight");
        depth.fa_block.moe_down_exps = get("ffn_down_exps.weight");
        depth.fa_block.shared_expert_gate = get("ffn_gate_shexp.weight");
        depth.fa_block.shared_expert_up = get("ffn_up_shexp.weight");
        depth.fa_block.shared_expert_down = get("ffn_down_shexp.weight");
        depth.fa_block.shared_expert_gate_inp = get("ffn_gate_inp_shexp.weight");
        return depth;
    }

    inline MTPWeightBindings makeMTPWeightBindings(const FrozenModelWeightSet &weight_set)
    {
        MTPWeightBindings bindings;

        auto nextn_layers = discoverNextNMTPLayers(weight_set);
        if (!nextn_layers.empty())
        {
            bindings.depth = static_cast<int>(nextn_layers.size());
            bindings.depths.reserve(nextn_layers.size());
            for (size_t i = 0; i < nextn_layers.size(); ++i)
            {
                bindings.depths.push_back(makeNextNDepthWeightBindings(
                    weight_set,
                    static_cast<int>(i),
                    nextn_layers[i]));
            }
            return bindings;
        }

        if (!optionalGlobalBinding(weight_set, "mtp.fc.weight"))
            return bindings;

        MTPDepthWeightBindings depth;
        depth.depth_index = 0;
        depth.fc = optionalGlobalBinding(weight_set, "mtp.fc.weight");
        depth.pre_fc_norm_hidden = optionalGlobalBinding(weight_set, "mtp.pre_fc_norm_hidden.weight");
        depth.pre_fc_norm_embedding = optionalGlobalBinding(weight_set, "mtp.pre_fc_norm_embedding.weight");
        depth.final_norm = optionalGlobalBinding(weight_set, "mtp.norm.weight");

        const std::string prefix = "mtp.layers.0.";
        depth.fa_block.attn_norm = optionalGlobalBinding(weight_set, prefix + "input_layernorm.weight");
        depth.fa_block.wq = optionalGlobalBinding(weight_set, prefix + "self_attn.q_proj.weight");
        depth.fa_block.wk = optionalGlobalBinding(weight_set, prefix + "self_attn.k_proj.weight");
        depth.fa_block.wv = optionalGlobalBinding(weight_set, prefix + "self_attn.v_proj.weight");
        depth.fa_block.wo = optionalGlobalBinding(weight_set, prefix + "self_attn.o_proj.weight");
        depth.fa_block.q_norm = optionalGlobalBinding(weight_set, prefix + "self_attn.q_norm.weight");
        depth.fa_block.k_norm = optionalGlobalBinding(weight_set, prefix + "self_attn.k_norm.weight");
        depth.fa_block.ffn_norm = optionalGlobalBinding(weight_set, prefix + "post_attention_layernorm.weight");
        depth.fa_block.gate_proj = optionalGlobalBinding(weight_set, prefix + "mlp.gate_proj.weight");
        depth.fa_block.up_proj = optionalGlobalBinding(weight_set, prefix + "mlp.up_proj.weight");
        depth.fa_block.down_proj = optionalGlobalBinding(weight_set, prefix + "mlp.down_proj.weight");

        bindings.depth = 1;
        bindings.depths.push_back(depth);
        return bindings;
    }

    /**
     * @brief Adapt frozen bindings to graph-facing weight accessors.
     *
     * @p preferred_device is required when a frozen authority contains
     * heterogeneous overlay slices for the same routed-expert parent.  The
     * returned layer accessor then resolves each binding only on that device;
     * it never selects a CPU or peer-GPU slice by plan insertion order.
     */
    inline ModelWeightBindings makeModelWeightBindings(
        const FrozenModelWeightSet &weight_set,
        std::optional<DeviceId> preferred_device = std::nullopt)
    {
        ModelWeightBindings bindings;
        bindings.original_frozen_source = &weight_set;
        bindings.physical_memory_owner = weight_set.physicalMemoryOwner();
        bindings.embedding_table = optionalGlobalBinding(weight_set, "token_embd.weight");
        bindings.final_norm = optionalGlobalBinding(weight_set, "output_norm.weight");
        bindings.lm_head = optionalGlobalBinding(weight_set, "output.weight");
        bindings.hyper_connection_head = loadHyperConnectionWeights(
            [&weight_set](const std::string &name) { return optionalGlobalBinding(weight_set, name); },
            "output_hc_");
        bindings.deepseek_v4_head = {optionalGlobalBinding(weight_set, "output_hc_fn.weight"),
                                     optionalGlobalBinding(weight_set, "output_hc_base.weight"),
                                     optionalGlobalBinding(weight_set, "output_hc_scale.weight")};
        bindings.mtp = makeMTPWeightBindings(weight_set);
        bindings.get_layer_weights = [&weight_set, preferred_device](int layer_idx)
        {
            LayerWeightBindings layer;
            auto get = [&weight_set, layer_idx, preferred_device](
                           const std::string &suffix)
            {
                if (preferred_device)
                {
                    return weight_set.optionalLayerForDevice(
                        layer_idx, suffix, *preferred_device);
                }
                return weight_set.optionalLayer(layer_idx, suffix);
            };

            layer.wq = get("attn_q.weight");
            layer.wk = get("attn_k.weight");
            layer.wv = get("attn_v.weight");
            layer.wo = get("attn_output.weight");
            layer.attn_norm = get("attn_norm.weight");
            layer.q_bias = get("attn_q.bias");
            layer.k_bias = get("attn_k.bias");
            layer.v_bias = get("attn_v.bias");
            layer.q_norm = get("attn_q_norm.weight");
            layer.k_norm = get("attn_k_norm.weight");
            layer.attn_qkv = get("attn_qkv.weight");
            layer.attn_gate = get("attn_gate.weight");
            layer.ssm_alpha = get("ssm_alpha.weight");
            layer.ssm_beta = get("ssm_beta.weight");
            layer.ssm_conv1d = get("ssm_conv1d.weight");
            layer.ssm_dt_bias = get("ssm_dt.bias");
            layer.ssm_a = get("ssm_a");
            layer.ssm_norm = get("ssm_norm.weight");
            layer.ssm_out = get("ssm_out.weight");
            layer.gate_proj = get("ffn_gate.weight");
            layer.up_proj = get("ffn_up.weight");
            layer.down_proj = get("ffn_down.weight");
            layer.ffn_norm = get("ffn_norm.weight");
            if (!layer.ffn_norm)
                layer.ffn_norm = get("post_attention_norm.weight");
            layer.moe_gate = get("ffn_gate_inp.weight");
            layer.moe_gate_exps = get("ffn_gate_exps.weight");
            layer.moe_up_exps = get("ffn_up_exps.weight");
            layer.moe_down_exps = get("ffn_down_exps.weight");
            layer.shared_expert_gate = get("ffn_gate_shexp.weight");
            layer.shared_expert_up = get("ffn_up_shexp.weight");
            layer.shared_expert_down = get("ffn_down_shexp.weight");
            layer.shared_expert_gate_inp = get("ffn_gate_inp_shexp.weight");
            layer.flash_next = loadQwen4ExpLayerWeights(get);
            layer.deepseek_v4 = loadDeepSeekV4LayerWeights(get);
            layer.deepseek_v41 = loadDeepSeekV41LayerWeights(get);
            return layer;
        };
        return bindings;
    }

    // =========================================================================
    // Activation Buffers
    // =========================================================================

    /**
     * @brief Activation buffers for layer execution
     *
     * ## Buffer Lifecycle Semantics
     *
     * **INOUT (Input modified in-place)**:
     *   - `residual`: Accumulates attention/FFN outputs via +=
     *   - `normalized`: Receives norm output, may be reused
     *
     * **SCRATCH (Temporary workspace)**:
     *   - `Q`, `K`, `V`: Projection outputs, consumed by attention
     *   - `attn_output`: Pre-Wo output, consumed by projection
     *   - `gate`, `up`: FFN projections, consumed by SwiGLU
     *   - `ffn_output`: SwiGLU output, consumed by down projection
     *   - `workspace_scores`, `workspace_context`, `workspace_mask`: Attention scratch
     *
     * **OUTPUT (Write-only)**:
     *   - `current_hidden`: Final hidden state output
     *   - `attn_proj`: After Wo projection, before residual add
     */
    struct ActivationBuffers
    {
        // === INOUT Buffers ===
        TensorBase *residual = nullptr;
        TensorBase *normalized = nullptr;

        // === SCRATCH Buffers ===
        TensorBase *Q = nullptr;
        TensorBase *K = nullptr;
        TensorBase *V = nullptr;
        TensorBase *K_full_prefill = nullptr;
        TensorBase *V_full_prefill = nullptr;
        TensorBase *attn_output = nullptr;
        TensorBase *gate = nullptr;
        TensorBase *up = nullptr;
        TensorBase *ffn_output = nullptr;
        TensorBase *workspace_scores = nullptr;
        TensorBase *workspace_context = nullptr;
        TensorBase *workspace_mask = nullptr;

        // === Hybrid Mode Buffers ===
        /// FP32 Q after RoPE (Hybrid mode only - avoids requantization)
        /// When set, RoPE outputs to this buffer instead of modifying Q in-place
        TensorBase *Q_rope = nullptr;
        /// FP32 K after RoPE (Hybrid mode only - avoids requantization)
        /// When set, RoPE outputs to this buffer instead of modifying K in-place
        TensorBase *K_rope = nullptr;
        /// FP32 V dequantized (Hybrid mode only - for KV cache when V is Q8_1)
        /// V doesn't go through RoPE but needs to match KV cache precision
        TensorBase *V_dequant = nullptr;

        // === Batched Decode Buffers (for gather from multiple cache slots) ===
        TensorBase *gathered_K = nullptr; ///< [batch_size * max_kv_len, kv_dim]
        TensorBase *gathered_V = nullptr; ///< [batch_size * max_kv_len, kv_dim]

        // === HybridQ16 K Precision Fix: Per-head K scales ===
        /// Per-head dynamic scales from RoPE Q16->Q16 path
        /// Shape: [seq_len * n_kv_heads] for prefill, stored in KV cache for decode
        /// Only used when GEMM outputs K as Q16_1 (K precision fix mode)
        float *K_head_scales = nullptr;
        /// Capacity of K_head_scales buffer (in floats)
        size_t K_head_scales_capacity = 0;

        // === OUTPUT Buffers ===
        TensorBase *attn_proj = nullptr;
        TensorBase *current_hidden = nullptr;

        // === SNAPSHOT Buffers (for debugging, enabled with ENABLE_PIPELINE_SNAPSHOTS) ===
        /// Optional buffer to capture attention context before Wo projection
        /// Shape: [batch_size * seq_len, n_heads * head_dim]
        TensorBase *context_snapshot = nullptr;

        /// Optional buffer to capture attention output (Wo projection result, before residual add)
        /// Shape: [batch_size * seq_len, d_model] - corresponds to ATTENTION_OUTPUT
        TensorBase *attention_output_snapshot = nullptr;

        /// Optional buffer to capture attention residual (after residual add)
        /// Shape: [batch_size * seq_len, d_model] - corresponds to ATTENTION_RESIDUAL
        TensorBase *attention_residual_snapshot = nullptr;

        // === Dynamic Extension Buffers ==========================================
        /// Model-specific buffers keyed by BufferId (GDN, MoE, etc.)
        /// Populated automatically from BufferArena — new models add
        /// BufferId entries and schema buffer specs; no infrastructure changes.
        std::unordered_map<BufferId, TensorBase *> extensions;

        /// Optional remap from the canonical transformer buffer id used by
        /// shared graph builders to the concrete buffer id for this graph
        /// fragment. MTP sidecars use this to keep attention/FFN contracts on
        /// MTP scratch buffers instead of the main graph scratch buffers.
        std::unordered_map<BufferId, BufferId> binding_ids;

        /// Look up a buffer by BufferId in the extensions map.
        /// Returns nullptr if the BufferId is not present.
        TensorBase *get(BufferId id) const
        {
            auto it = extensions.find(id);
            return it != extensions.end() ? it->second : nullptr;
        }

        /// Resolve the arena BufferId for a canonical activation role.
        BufferId idFor(BufferId id) const
        {
            auto it = binding_ids.find(id);
            return it != binding_ids.end() ? it->second : id;
        }
    };

    /**
     * @brief Model-level buffers for full forward pass
     */
    struct ModelBuffers
    {
        TensorBase *current_hidden = nullptr; ///< [batch_size * seq_len, d_model]
        TensorBase *logits = nullptr;         ///< [batch_size * seq_len, vocab_size]

        /// Local logits for column-parallel LM head [batch_size * seq_len, vocab_local]
        /// Only used when lm_head_column_parallel is enabled
        TensorBase *logits_local = nullptr;

        /// Per-layer activation buffers
        ActivationBuffers layer_buffers;
    };

    // =========================================================================
    // Backward-compatible type aliases
    // =========================================================================
    using QwenStandardGraphConfig = GraphConfig;
    using Qwen2LayerWeights = LayerWeights;
    using Qwen2ModelWeights = ModelWeights;
    using Qwen2ActivationBuffers = ActivationBuffers;
    using Qwen2ModelBuffers = ModelBuffers;

} // namespace llaminar2
