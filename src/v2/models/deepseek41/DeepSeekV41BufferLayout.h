/**
 * @file DeepSeekV41BufferLayout.h
 * @brief The one DeepSeek-V4.1 arena inventory used by the schema, the resolver, the graph and memory admission.
 *
 * Roots that cross a stage or a layer are named; everything that lives inside one pre-attention stage shares one
 * scratch root whose regions PreAttentionScratch places.
 */
#pragma once

#include "../../execution/local_execution/graph/GraphResolver.h"
#include "../../execution/local_execution/graph/GraphSchema.h"
#include "../../memory/BufferId.h"
#include "DeepSeekV41MemoryGeometry.h"
#include "../../kernels/deepseek41/DeepSeekV41Grids.h"

#include <cstddef>
#include <optional>
#include <span>

namespace llaminar2
{
/** @brief Scores of one shortlist pass may take this much; more rows are scored in further passes. */
inline constexpr std::size_t kDeepSeekV41ScoreBudgetBytes = std::size_t{64} << 20;

/** @brief Word offsets of the regions that one pre-attention stage needs, for the widest layer kind. */
struct DeepSeekV41PreAttentionScratch
{
    int rows = 0, scoreRows = 0;
    std::size_t scoreStride = 0; ///< Entries a row may score: every entry of the longest pool.
    // The Engram regions are dead once the streams are written, so they share storage with everything below.
    std::size_t engramIds = 0, engramNative = 0, engramRows = 0, engramProjected = 0; ///< Ids take two words.
    std::size_t windowKV = 0, compressorKV = 0, compressorScore = 0, latent = 0, indexKey = 0;
    std::size_t queryRank = 0, query = 0, indexQuery = 0, indexWeights = 0, scores = 0, attended = 0, outputLow = 0, mixes = 0;
    std::size_t words = 0; ///< Extent of the whole root.
    /** @throws std::invalid_argument for non-positive rows; std::overflow_error for unrepresentable extents. */
    static DeepSeekV41PreAttentionScratch resolve(const DeepSeekV41StateLayout &layout, int rows);
};

/** @brief Scores of one shortlist pass of a GPU grid may take this much. A pass ends with a join of the whole grid, so it should hold many rows. */
inline constexpr std::size_t kDeepSeekV41GridScoreBudgetBytes = std::size_t{256} << 20;
/** @return Words of PostGridArguments::laneOffsets for a chunk of @p rows. */
constexpr std::size_t deepSeekV41LaneOffsetWords(std::size_t rows) noexcept { return static_cast<std::size_t>(deepseek41::kMaxExpertLanes) * 2 * (rows + 1); }
/** @brief Word offsets of the regions that the GPU grids need for a chunk of rows. No region outlives its grid. */
struct DeepSeekV41GridScratch
{
    int rows = 0;                         ///< Capacity of the chunk.
    int scoreRows = 0, attentionRows = 0; ///< Rows of one shortlist pass and of one attention pass.
    std::size_t scoreStride = 0, blockStride = 0;
    std::size_t mixes = 0;
    // Pre grid. The n-gram regions are dead before the regions behind them are written.
    std::size_t selection = 0, engramRows = 0, engramProjected = 0;
    std::size_t windowKV = 0, compressorKV = 0, compressorScore = 0, latent = 0, indexKey = 0, queryRank = 0, query = 0, indexQuery = 0, indexWeights = 0,
                scores = 0, blockScores = 0, attentionWeights = 0, attended = 0, outputLow = 0;
    // Post grid.
    std::size_t routerLogits = 0, experts = 0, localRoutes = 0, hostedEntries = 0, laneOffsets = 0, expertRows = 0, expertFirst = 0, routeOrder = 0, inputCodes = 0, inputScales = 0, activationCodes = 0, activationScales = 0,
                sharedGate = 0, sharedUp = 0;
    std::size_t words = 0; ///< Extent of the whole root.
    /** @throws std::invalid_argument for non-positive rows; std::overflow_error for unrepresentable extents. */
    static DeepSeekV41GridScratch resolve(const DeepSeekV41StateLayout &layout, int rows, const DeepSeekV41DenseShare &share);
};
/**
 * @brief Element offsets inside BufferId::DSV41_FFN_OUTPUT for a chunk of rows.
 * @details Two cards store their results into each other's root: the slots of their routes at the place where the other card would have put
 * them, and their part of the attention output or of the shared expert into @c peerPart.
 */
struct DeepSeekV41FFNOutput
{
    std::size_t slots = 0, shared = 0, routeWeights = 0, routeIds = 0, peerPart = 0, elements = 0;
    static DeepSeekV41FFNOutput resolve(const DeepSeekV41MemoryGeometry &geometry, int rows, int participants);
};
/**
 * @brief Launches of a captured prompt chunk that the card sizes before every replay.
 * @details Two grids per layer, the request and the arrival of the n-gram rows, and either the head read or the request for the next chunk.
 */
constexpr std::size_t deepSeekV41ChunkLaunches(std::size_t layers) noexcept { return 2 * layers + 3; }
/** @brief Graphs of one prefill bucket: with the vocabulary head for the end of a prompt, and without it. */
inline constexpr std::size_t kDeepSeekV41GraphsPerBucket = 2;
/** @brief Words of BufferId::DSV41_CHUNK_WORDS. */
struct DeepSeekV41ChunkWords
{
    static constexpr std::size_t kRowsAfter = 0, kAskedPosition = 1, kAskedRows = 2;
    static constexpr std::size_t kBlocks = 4; ///< Blocks of every sized launch of the last chunk graph, in graph order; 0 for one that did not run.
    static constexpr std::size_t kWords = kBlocks + deepseek41::IChunkSizing::kMaxLaunches;
    static_assert(kWords % 2 == 0, "the records hold 64-bit sums");
    /** @name Behind kWords, used under LLAMINAR_DEEPSEEK41_GRID_RECORDS only
     * @{ */
    /** @return First word of the deepseek41::GridTimes record of a grid. */
    static constexpr std::size_t times(std::size_t grid) noexcept { return kWords + 2 * grid * deepseek41::GridTimes::kWords; }
    /** @return First word of the route counts of a layer, in decode or in prefill. */
    static constexpr std::size_t routeCounts(std::size_t layers, std::size_t experts, bool prefill, std::size_t layer) noexcept { return times(2 * layers + 1) + ((prefill ? layers : 0) + layer) * experts; }
    /** @} */
    /** @return Extent of the root. Without the switch it ends at kWords. */
    static constexpr std::size_t rootWords(std::size_t layers, std::size_t experts, bool records) noexcept { return records ? routeCounts(layers, experts, true, layers) : kWords; }
};

/** @brief Which program computes the layers: the CPU stages or the GPU grids. */
enum class DeepSeekV41ArenaProgram : std::uint8_t { CPUStages, GPUGrids };

/** @brief One registered buffer and its schema allocation contract. */
struct DeepSeekV41BufferDeclaration
{
    BufferId id;
    BufferSpec spec;
};
std::span<const DeepSeekV41BufferDeclaration> deepSeekV41BufferDeclarations(DeepSeekV41ArenaProgram program = DeepSeekV41ArenaProgram::CPUStages);

/** @brief Widen the trunk to four streams and append every model-owned root. @throws std::invalid_argument when applied twice. */
void applyDeepSeekV41BufferLayout(GraphSchema &schema, DeepSeekV41ArenaProgram program = DeepSeekV41ArenaProgram::CPUStages);
/**
 * @brief Publish the dimension formulas and buffer identities for one admitted row and context envelope.
 * @param share Dense layers that this participant computes; empty for all of them.
 */
void applyDeepSeekV41BufferGeometry(GraphResolverConfig &resolver, const DeepSeekV41MemoryGeometry &geometry, int rows, int contextTokens,
                                    DeepSeekV41ArenaProgram program = DeepSeekV41ArenaProgram::CPUStages, const std::optional<DeepSeekV41DenseShare> &share = {});
} // namespace llaminar2
