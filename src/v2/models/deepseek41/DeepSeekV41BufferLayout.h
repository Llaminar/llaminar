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

#include <cstddef>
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

/** @brief One registered buffer and its schema allocation contract. */
struct DeepSeekV41BufferDeclaration
{
    BufferId id;
    BufferSpec spec;
};
std::span<const DeepSeekV41BufferDeclaration> deepSeekV41BufferDeclarations();

/** @brief Widen the trunk to four streams and append every model-owned root. @throws std::invalid_argument when applied twice. */
void applyDeepSeekV41BufferLayout(GraphSchema &schema);
/** @brief Publish the dimension formulas and buffer identities for one admitted row and context envelope. */
void applyDeepSeekV41BufferGeometry(GraphResolverConfig &resolver, const DeepSeekV41MemoryGeometry &geometry, int rows, int contextTokens);
/** @return Bytes of every declared root plus the three additional streams of the trunk. */
std::size_t deepSeekV41ArenaExtensionBytes(const DeepSeekV41MemoryGeometry &geometry, int rows, int contextTokens);
} // namespace llaminar2
