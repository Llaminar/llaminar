/**
 * @file DeepSeekV4BufferLayout.h
 * @brief One declaration of DeepSeek-V4 arena identities, geometry, lifetimes and persistent-state sizes.
 *
 * Schema allocation, resolver formulas, graph lookup and memory admission
 * consume the same typed inventory:
 * deepSeekV4ArenaExtensionBytes() is the sum of exactly the declarations below
 * resolved through the formulas applyDeepSeekV4BufferGeometry() publishes, so
 * the planner can neither double count nor omit a DeepSeek-V4 bank.
 *
 * DeepSeek-V4 attention state is owned here, not by the canonical KV cache
 * (whose DeepSeek-V4 layers are `model_state` layers without any payload):
 *
 *   DSV4_RAW_RING          packed [layer][sequence][window] KV records (584 B)
 *   DSV4_COMP_RING_KV/SCORE FP32 [compressed layer][sequence][2*ratio][projection width]
 *   DSV4_COMP_POOL         packed [compressed layer][sequence][context/ratio] KV records
 *   DSV4_IDX_RING_KV/SCORE FP32 [ratio-4 layer][sequence][8][2*index_head_dim]
 *   DSV4_IDX_POOL          packed [ratio-4 layer][sequence][context/4] MXFP4 keys (68 B)
 *
 * Packed banks are INT32 arena words carrying the records described by
 * DeepSeekV4KVFormat.h. Only the pools grow with context; the window ring and
 * compressor state are O(window) / O(ratio) per sequence because each chunk
 * reads its own rows from projection scratch. Banks are laid out with an
 * explicit sequence axis (currently one sequence per graph).
 */
#pragma once

#include "../../execution/serving/ModelServingState.h"
#include "DeepSeekV4BufferId.h"
#include "../../memory/BufferId.h"
#include "models/CoreAttentionActivationLayout.h"
#include "../../execution/local_execution/graph/GraphSchema.h"
#include "../../kernels/deepseek4/DeepSeekV4KVFormat.h"
#include "../../config/TensorParallelConfig.h"
#include "../../kernels/deepseek4/DeepSeekV4ArchiveGeometry.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace llaminar2
{
struct GraphConfig;
struct GraphResolverConfig;

/** @brief Terminal selection borrows one FP32 trunk row from the Q root.
 * All attention Q readers retire before the final trunk producer. The terminal
 * selector follows that producer, so no additional allocation or live overlap
 * is introduced. Capacity is checked against the root at graph construction.
 */
struct DeepSeekV4TerminalTrunkBorrow
{
    static constexpr BufferId owner = deepseek4::DSV4_Q;
    [[nodiscard]] static constexpr size_t words(size_t hc, size_t hidden) noexcept { return hc * hidden; }
    [[nodiscard]] static constexpr bool fits(size_t trunk_words, size_t q_rows, size_t q_columns) noexcept
    {
        return trunk_words && q_columns && 1 + (trunk_words - 1) / q_columns <= q_rows;
    }
};
struct DeepSeekV4AttentionShard;
class DeepSeekV4Config;

/** @brief Indexer score scratch budget (vLLM VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64 equivalent). */
inline constexpr std::size_t kDeepSeekV4IndexerScoreBudgetBytes = std::size_t{64} << 20;

/**
 * @brief Metadata-only DeepSeek-V4 geometry consumed by activation admission.
 * @details Carried in ModelMemoryProfile (and across MPI) so planning prices
 * exactly the arena roles graph construction allocates.
 */
struct DeepSeekV4MemoryGeometry
{
    uint32_t layers = 0, hidden = 0, hc = 0, heads = 0, head_dim = 0, q_rank = 0, o_groups = 0, o_rank = 0;
    uint32_t window = 0, index_heads = 0, index_head_dim = 0, index_topk = 0, experts = 0, experts_used = 0;
    uint32_t csa_layers = 0, hca_layers = 0, rope_dim = 0;
    uint32_t image_bank_rows = 0; ///< Vision checkpoints: sentinel + IMAGE bank rows (0 for text-only).
    std::vector<uint32_t> compress_ratios; ///< Of every layer in order: 0 (window only), 4 or 128.
    /** @brief Project an authenticated config. */
    static DeepSeekV4MemoryGeometry fromConfig(const DeepSeekV4Config &model);
    /**
     * @brief Project this model geometry to an inclusive PP stage layer interval [first_layer, last_layer].
     * @details Recomputes layers, csa_layers, hca_layers, and compress_ratios for the stage; clears
     *          image_bank_rows for non-embedding stages (first_layer > 0) so arena admission matches
     *          DeepSeekV4Graph's stage-local banks byte-for-byte.
     */
    [[nodiscard]] DeepSeekV4MemoryGeometry slice(int first_layer, int last_layer) const;
    /** @brief Packed attention record of the raw ring and compressed pools. */
    deepseek4::PackedKVEntryFormat kvFormat() const
    {
        return {static_cast<int>(head_dim), static_cast<int>(rope_dim)};
    }
    /**
     * @brief Where the state of one layer lies in servingState().
     *
     * Its regions follow each other: the raw window, then kv and score of the
     * main compressor, then those of the indexer's compressor.
     */
    struct ServingLayer
    {
        int pool = -1, indexer = -1; ///< Page sections of the compressed kv and the indexer keys, if any.
        std::size_t region = 0;
    };
    ServingLayer servingLayer(int layer) const;
    /** @brief Index in servingState().regions of drafter stage @p stage's per-seat packed ring. */
    std::size_t servingDrafterRegion(std::size_t stage) const;
    /** @return Compressed rows in pages; raw window and carried compressor rows per request, plus any drafter stage rings. */
    ModelServingState servingState() const;
    /** @brief Runtime projection only: the checkpoint profile never selects a participant's storage. */
    deepseek4::IndexerStorage indexer_storage = deepseek4::IndexerStorage::MXFP4;
    /** @brief Optional DSpark drafter raw-window stages stored per seat behind the target layer regions. */
    uint32_t drafter_stages = 0;
    std::size_t drafter_stage_bytes = 0;
    [[nodiscard]] DeepSeekV4MemoryGeometry withIndexerStorage(deepseek4::IndexerStorage storage) const
    {
        auto layout = *this;
        layout.indexer_storage = storage;
        return layout;
    }
    [[nodiscard]] DeepSeekV4MemoryGeometry withDrafterRings(uint32_t stages, std::size_t stage_bytes) const
    {
        auto layout = *this;
        layout.drafter_stages = stages;
        layout.drafter_stage_bytes = stage_bytes;
        return layout;
    }
    /** @brief Packed indexer key record used by both the arena and archive formulas. */
    deepseek4::PackedIndexerKeyFormat indexerFormat() const { return {static_cast<int>(index_head_dim), indexer_storage}; }
};

/**
 * @brief Rows of the bounded indexer score scratch for one admitted envelope.
 * @return min(rows, max(1, kDeepSeekV4IndexerScoreBudgetBytes / (csaPoolRows * 4))).
 */
int deepSeekV4IndexerScoreRows(int rows, int contextTokens);

/** @brief Request image buffers are installed only on a topology that can publish them. */
enum class DeepSeekV4PromptImageLayout { None, CheckpointBank };

/**
 * @return The installed image publication policy for the admitted attention topology.
 * @param visionCapable Checkpoint declares the image sentinels and bank rows.
 * @param participants Dense attention participants (1 = singleton).
 * @param publication Sealed TP request-image publication (ignored for a singleton).
 * @details A singleton keeps its existing checkpoint-derived bank. A dense TP
 * participant installs the bank/map only when rank admission sealed rooted
 * publication from `--mmproj`; text TP keeps zero image roots.
 * @throws std::logic_error For a TP publication sealed on a text-only checkpoint
 *         or a singleton that claims peer publication.
 */
[[nodiscard]] inline DeepSeekV4PromptImageLayout deepSeekV4PromptImageLayout(bool visionCapable, int participants,
    PromptEmbeddingPeerPublication publication)
{
    const bool rooted = publication == PromptEmbeddingPeerPublication::RootedBroadcast;
    if (participants <= 1)
    {
        if (rooted)
            throw std::logic_error("DeepSeek-V4 singleton cannot carry a TP prompt-image publication");
        return visionCapable ? DeepSeekV4PromptImageLayout::CheckpointBank : DeepSeekV4PromptImageLayout::None;
    }
    if (rooted && !visionCapable)
        throw std::logic_error("DeepSeek-V4 TP prompt-image publication requires a vision-capable checkpoint");
    return rooted ? DeepSeekV4PromptImageLayout::CheckpointBank : DeepSeekV4PromptImageLayout::None;
}

/**
 * @brief Additional arena bytes of the DeepSeek-V4 extension over the shared MoE schema.
 * @param rows Admitted flattened activation rows.
 * @param contextTokens Admitted per-request context.
 * @return Bytes of every DeepSeek-V4 declaration (resolved through the same
 *         formulas as allocation) plus the widened trunk roles.
 */
std::size_t deepSeekV4ArenaExtensionBytes(const DeepSeekV4MemoryGeometry &geometry, int rows, int contextTokens);

/**
 * @brief Arena extension bytes of one dense tensor-parallel attention participant.
 * @param localHeads Query heads whose query/attention scratch the participant owns.
 * @param localGroups wo_a groups whose output the participant owns.
 * @param rows Admitted flattened activation rows.
 * @param contextTokens Admitted per-request context.
 * @param images Admitted image publication policy, not checkpoint capability alone.
 * @return Bytes of the exact declaration inventory. Query and attention scratch
 *         are sharded; model attention banks, the indexer and trunk are replicated.
 * @throws std::invalid_argument When the participant owns no head/group or more than the model.
 */
std::size_t deepSeekV4ParticipantArenaExtensionBytes(const DeepSeekV4MemoryGeometry &geometry, std::uint32_t localHeads,
                                                     std::uint32_t localGroups, int rows, int contextTokens,
                                                     DeepSeekV4PromptImageLayout images);

/** @brief Bytes of the context-proportional packed pools alone (diagnostic BOM line). */
std::size_t deepSeekV4PersistentPoolBytes(const DeepSeekV4MemoryGeometry &geometry, int contextTokens);

/** @brief One registered buffer and its schema allocation contract. */
struct DeepSeekV4BufferDeclaration
{
    BufferId id;
    BufferSpec spec;
};

/**
 * @brief Per-layer, per-sequence offsets into the concatenated state banks.
 * @details FP32 banks are addressed in elements, packed banks in INT32 words.
 */
struct DeepSeekV4StateLayout
{
    int firstLayer = 0;           ///< First global model layer owned by this stage's banks.
    int sequences = 1;            ///< Sequence slots of every bank.
    int window = 0;               ///< Raw ring rows per sequence.
    int csaPoolRows = 0;          ///< Compressed pool rows of a ratio-4 layer.
    int hcaPoolRows = 0;          ///< Compressed pool rows of a ratio-128 layer.
    int csaBlocks = 0, hcaBlocks = 0; ///< Compressed rows that a request can have. More than the pool rows when they lie in the pages of a session.
    [[nodiscard]] bool inPages() const noexcept { return csaBlocks > csaPoolRows; }
    int indexerScoreRows = 0;     ///< Rows of one bounded indexer scoring pass.
    deepseek4::PackedKVEntryFormat kv;           ///< Raw ring / pool record.
    deepseek4::PackedIndexerKeyFormat indexer;   ///< Indexer pool record.

    /** @brief Word offset of @p layer's raw ring for @p sequence. */
    std::size_t rawRingWordOffset(int layer, int sequence = 0) const;
    /** @brief Element offset of @p layer's compressor state for @p sequence. */
    std::size_t compStateElementOffset(const DeepSeekV4Config &model, int layer, int sequence = 0) const;
    /** @brief Word offset of @p layer's compressed pool for @p sequence. */
    std::size_t compPoolWordOffset(const DeepSeekV4Config &model, int layer, int sequence = 0) const;
    /** @brief Element offset of a ratio-4 @p layer's indexer compressor state. */
    std::size_t indexerStateElementOffset(const DeepSeekV4Config &model, int layer, int sequence = 0) const;
    /** @brief Word offset of a ratio-4 @p layer's indexer pool. */
    std::size_t indexerPoolWordOffset(const DeepSeekV4Config &model, int layer, int sequence = 0) const;
};

/**
 * @return Context tokens of the arena's state banks. Serving requests keep their state in pages and
 *         seats; the unused banks then have the size of the smallest context with a row in each pool.
 */
constexpr int deepSeekV4BankContext(bool paged_serving_state, int context_tokens) noexcept
{
    return paged_serving_state ? 128 : context_tokens;
}

/** @brief Let the map of image rows and the scores of the indexer cover the whole context, also where the state banks do not. */
void applyDeepSeekV4RequestContext(GraphResolverConfig &resolver, const DeepSeekV4MemoryGeometry &geometry, int rows, int context_tokens);

/** @brief Resolve the state-bank geometry from the admitted row and context envelope. */
DeepSeekV4StateLayout deepSeekV4StateLayout(const DeepSeekV4Config &model, int maxRows, int contextTokens,
    deepseek4::IndexerStorage storage = deepseek4::IndexerStorage::MXFP4, int firstLayer = 0);

/**
 * @brief Prefix-archive geometry of one layer with compression @p ratio.
 * @details The single definition of the carried compressor widths: a ratio-4
 * layer carries overlapping (2 * head_dim) main and (2 * indexer_head_dim)
 * indexer state rows, a ratio-128 layer one head_dim row, a window-only layer
 * none. Both the live cache owner and memory admission use it.
 */
deepseek4::DeepSeekV4LayerArchive deepSeekV4LayerArchive(int ratio, int headDim, int indexerHeadDim);

/**
 * @brief Prefix-archive geometry of the live banks, in model layer order.
 * @param model Authenticated configuration whose per-layer ratios own the banks.
 * @param contextTokens Admitted per-request context.
 * @param storage Indexer quantization layout.
 * @param firstLayer First global model layer owned by this stage.
 * @param layerCount Number of layers owned by this stage (-1 = all remaining layers).
 */
deepseek4::DeepSeekV4ArchiveGeometry deepSeekV4ArchiveGeometry(const DeepSeekV4Config &model, int contextTokens,
    deepseek4::IndexerStorage storage = deepseek4::IndexerStorage::MXFP4, int firstLayer = 0, int layerCount = -1);

/**
 * @brief The same archive extents from planning geometry, before any graph exists.
 * @details Planning records layer counts per ratio, not their order. Every
 * maximum the prefix capacity layout uses (maximumBlockBytes,
 * maximumEndpointBytes) sums per-layer extents for one block or frontier,
 * so it is independent of layer order and equals the live owner's value.
 * @param geometry Authenticated planning projection of the model.
 * @param contextTokens Admitted per-request context.
 */
deepseek4::DeepSeekV4ArchiveGeometry deepSeekV4ArchiveGeometry(const DeepSeekV4MemoryGeometry &geometry,
                                                              int contextTokens);

/** @brief The single inventory used by schema, resolver, arena binding and admission. */
std::span<const DeepSeekV4BufferDeclaration> deepSeekV4BufferDeclarations();

/** @brief Install the trunk/attention declarations and only the admitted image publication roots. */
void applyDeepSeekV4BufferLayout(GraphSchema &schema, DeepSeekV4PromptImageLayout images,
    CoreAttentionActivationLayout attention);

/**
 * @brief Publish exact formulas and buffer identities for one admitted envelope.
 * @param rows Flattened activation rows used for scratch and the indexer pass bound.
 * @param contextTokens Per-request context used for compressed pool capacities.
 */
void applyDeepSeekV4BufferGeometry(GraphResolverConfig &resolver, const DeepSeekV4MemoryGeometry &geometry,
                                   int rows, int contextTokens);

/**
 * @brief Publish the same arena roles at the retained participant's exact local widths.
 * @param resolver Graph arena formula and buffer-id owner.
 * @param geometry Original model geometry including all replicated banks.
 * @param rows Resident graph rows.
 * @param contextTokens Admitted model context capacity.
 * @param shard Whole-group coordinate authenticated by the original TP plan.
 */
void applyDeepSeekV4BufferGeometry(GraphResolverConfig &resolver, const DeepSeekV4MemoryGeometry &geometry,
                                  int rows, int contextTokens, const DeepSeekV4AttentionShard &shard);
} // namespace llaminar2
