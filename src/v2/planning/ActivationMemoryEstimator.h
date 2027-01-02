/**
 * @file ActivationMemoryEstimator.h
 * @brief Declares exact graph-arena memory geometry and sizing helpers.
 *
 * Production graph capture gives every registered BufferId a stable physical
 * allocation.  These declarations price that complete owner set before model
 * weights consume device capacity, including model-specific Qwen hybrid, MTP,
 * and MoE publication buffers.
 */

#pragma once
#include "backends/DeviceId.h"
#include "config/TensorParallelConfig.h"
#include "execution/config/RuntimeConfig.h"
#include "execution/moe/GPUExpertIntermediateTiling.h"
#include "execution/moe/RoutedProjectionWorkspaceOwnership.h"
#include "planning/ModelMemoryProfile.h"
#include <cstddef>

namespace llaminar2
{
class GraphArenaStorageLayout;

/**
 * @brief Complete runtime geometry that changes a captured activation arena.
 *
 * The fields mirror graph-resolver formulas rather than backend allocator
 * observations.  This keeps admission deterministic and lets tests compare
 * the planner directly with the declarative BufferArena schema.
 */
struct ActivationGraphMemoryGeometry
{
    std::optional<ImmutableRowLookupExecution> ngram_lookup; ///< Absent only for the unresolved higher-priority BOM.
    int batch_size = 1;             ///< Requests represented by the main graph.
    int resident_graph_rows = 1;    ///< Largest retained prefill bucket.
    int context_tokens = 0;         ///< Explicit admitted per-request context; required for sparse state.
    int prefix_slots = 0;           ///< Conversations that the arena of a model with whole-sequence slots keeps.
    bool paged_serving_state = false; ///< Serving requests keep attention state in pages and seats, not in the arena.
    int local_d_ff = 0;             ///< Participant-local dense FFN width.
    int local_n_heads = 0;          ///< Participant-local query head count.
    int local_n_kv_heads = 0;       ///< Participant-local KV head count.
    int local_vocab = 0;            ///< Participant-local vocabulary slice.
    /**
     * The phase-split policy retains full-width decode arena rows beside a
     * TP-sharded prefill graph, including a separate full-KV handoff pair.
     */
    bool replicated_dense_decode = false;
    int first_layer = 0;            ///< First main-model layer assigned here.
    int last_layer = -1;            ///< Last main-model layer assigned here.
    int total_shards = 1;           ///< Dense tensor-parallel participant count.
    int shard_index = 0;            ///< Original cohort coordinate for native routed source cuts.
    std::optional<DeviceShardingAssignment> shared_tp_assignment; ///< Original dense/shared source cut, never inferred from routed F.
    RoutedExpertComputePolicy routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
        ///< Frozen physical expert layout; determines which publication banks exist.
    GPUExpertIntermediateTiling gpu_expert_intermediate_tiling = GPUExpertIntermediateTiling::Coarse128;
    /** Same certified native graph declaration as the fixed routed projection quote. */
    RoutedProjectionWorkspaceOwnership routed_projection_workspace =
        RoutedProjectionWorkspaceOwnership::IncludesGenericProjections;
    int mtp_target_query_rows = 2;  ///< Flattened maximum verifier-row capacity.
    int serving_pair_rows = 0; ///< Hidden rows that the predictor of a paged serving session reads at once.
    int retained_mtp_candidate_rows = 0; ///< Explicit retained QSA target bank; zero when MTP capacity is absent.
    MTPTerminalLogitsLayout mtp_terminal_logits_layout =
        MTPTerminalLogitsLayout::FullVocabularyPerParticipant;
    int generation_request_capacity = 1; ///< Retained sampler request rows, including disabled MTP capacity.
    int ngram_fixed_head_participants = 0; ///< Source-declared native cohort P2/4/8; zero outside fixed-head lookup.
    int ngram_fixed_pipeline_local_heads = 0; ///< Actual PLE reader's assembled source heads.
    int ngram_fixed_pipeline_gathered_heads = 0; ///< Exact gather storage, including no bank for a singleton.
    std::size_t ngram_fixed_pipeline_scratch_words = 0; ///< Exact original addressed endpoint arena root.
    qwen4exp::QwenSparseAttentionArithmetic attention_arithmetic =
        qwen4exp::QwenSparseAttentionArithmetic::FixedFP32; ///< Same admitted arithmetic consumed
                                                            ///< by execution.
    qwen4exp::QwenSparseAttentionPhaseSchedule attention_phase_schedule = qwen4exp::QwenSparseAttentionPhaseSchedule::Uniform; ///< Same frozen scalar as actual graph dimensions.
    MTPShiftedKVHeadLayout mtp_shifted_kv_head_layout = MTPShiftedKVHeadLayout::PrimaryTensorParallelShard;
        ///< Existing predictor ownership also determines its retained Q/K/V and FFN arena widths.
    bool local_hot_terminal_observation = false; ///< Original combined policy admits one separate terminal-only arena root.
    deepseek4::IndexerStorage indexer_storage = deepseek4::IndexerStorage::MXFP4; ///< Part of quote reuse identity.
    /** @return Exact complete declaration identity, including every policy and ownership field. */
    bool operator==(const ActivationGraphMemoryGeometry &) const = default;
};

/** @brief Sizes stable activation owners used by captured inference graphs. */
class ActivationMemoryEstimator
{
public:
    /**
     * @brief Declare the CPU arena from the production model schema.
     * @param profile Exact source metadata, including hybrid projection geometry.
     * @param geometry Admitted participant row and sharding envelope.
     * @param device Exact CPU allocator identity.
     * @return Resolved physical roots consumed by the same arena registration API.
     */
    static GraphArenaStorageLayout declareCPUStorage(const ModelMemoryProfile &profile,
        const ActivationGraphMemoryGeometry &geometry, DeviceId device);

    /**
     * @brief Resolve the production schema's physical roots for any allocator.
     * @details The one schema/formula projection behind declareCPUStorage()
     * and device admission of schema-priced models (DeepSeek-V4).
     */
    static GraphArenaStorageLayout declareSchemaStorage(const ModelMemoryProfile &profile,
        const ActivationGraphMemoryGeometry &geometry, DeviceId device);

    /**
     * @brief Exact GPU graph-arena bytes of a DeepSeek-V4 participant.
     * @details Sums the same resolved roots the orchestrator registers,
     * including every DeepSeek-V4 state bank (packed window ring, FP32
     * compressor state, packed compressed/indexer pools, bounded indexer
     * scratch), plus request seeds. Cross-checks the declared DeepSeek-V4
     * roots against deepSeekV4ArenaExtensionBytes(); its canonical cache owns
     * no KV payload, so these banks are charged exactly once.
     */
    static std::size_t deepSeekV4DeviceArenaBytes(const ModelMemoryProfile &profile,
        const ActivationGraphMemoryGeometry &geometry, DeviceId device);

    /**
     * @brief Price only tier-specific PLE arena roles using the canonical declaration inventory.
     * @param profile Exact source metadata.
     * @param geometry Frozen graph envelope with concrete ngram_lookup.
     * @param device Actual graph participant.
     * @return Incremental lookup scratch/protocol bytes absent from the unresolved base.
     * @throws std::invalid_argument For absent tier or malformed Flash Next geometry.
     */
    static std::size_t immutableLookupArenaBytes(const ModelMemoryProfile &profile,
        const ActivationGraphMemoryGeometry &geometry, DeviceId device);

    /**
     * @brief Estimate the common transformer BufferArena owner set.
     *
     * This scalar overload intentionally covers only architecture-neutral
     * hidden, QKV, FFN, mask, and terminal-logit buffers.  Production model
     * admission uses the typed model-profile overload below.
     */
    static size_t estimate(
        int batch_size,
        int max_seq_len,
        int d_model,
        int d_ff,
        int n_heads,
        int n_kv_heads,
        int head_dim,
        int vocab_size,
        DeviceId device
    );

    /**
     * @brief Price the physical BufferArena ownership for a model profile.
     *
     * This overload includes architecture-specific projection buffers inferred
     * from the GGUF tensor inventory, plus the declarative MTP and MoE owners
     * whose dimensions come from @p geometry. It is the production planning
     * entrypoint; the scalar overload remains useful for generic-model tests.
     *
     * @param profile GGUF-derived model and tensor geometry.
     * @param geometry Complete participant-local captured graph geometry.
     * @param device Allocator being admitted. CPU roots use their exact native
     *        AlignedVector allocation rounding individually; GPU roots retain
     *        the native tensor byte extent.
     * @return Required bytes for the graph-owned BufferArena tensors.
     */
    static size_t estimate(
        const ModelMemoryProfile& profile,
        const ActivationGraphMemoryGeometry& geometry,
        DeviceId device
    );
};

} // namespace llaminar2
