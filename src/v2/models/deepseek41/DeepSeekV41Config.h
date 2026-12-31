/**
 * @file DeepSeekV41Config.h
 * @brief Authenticated GGUF geometry for the DeepSeek-V4.1 text decoder.
 *
 * Reads the `deepseek41.*` directory once and fails closed. It creates no tensor payload and advertises no
 * backend. The per-layer policy names, for every layer, which earlier layer owns the compressed KV and the
 * shortlist it reads: in V4.1 this state crosses layers, unlike DeepSeek-V4.
 */
#pragma once

#include "kernels/common/ExpertSwiGLUActivationPolicy.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
struct GGUFModel;

/** @brief Work of one layer's pre-attention program beyond projections and sparse attention. */
enum class DeepSeekV41AttentionKind : std::uint8_t
{
    Window, ///< Raw sliding window only.
    Source, ///< Owns compressor, compressed KV and index keys; computes its shortlist over all of them.
    Select, ///< Computes a shortlist over the KV of an earlier source, inside its candidate blocks.
    Reuse,  ///< Reads the KV and the shortlist that earlier layers published.
};

/** @brief Immutable policy of one main layer. */
struct DeepSeekV41LayerPolicy
{
    DeepSeekV41AttentionKind kind = DeepSeekV41AttentionKind::Window;
    int ratio = 0;                ///< Tokens per compressed entry of the KV this layer reads; 0 for Window.
    int kvSource = -1;            ///< Layer that owns the compressed KV and index keys read here; -1 for Window.
    int shortlistSource = -1;     ///< Layer whose shortlist is read here (itself for Source and Select).
    bool publishesCandidates = false; ///< Publishes the candidate blocks used by later Select layers.
    bool usesCandidates = false;  ///< Scores only candidate blocks.
    int engramIndex = -1;         ///< Position in the Engram layer list, or -1.
    ExpertSwiGLUActivationPolicy routedSwiGLU, sharedSwiGLU;
    deepseek4::RopePolicy rope;   ///< YaRN with the compressed base unless Window.
};

/** @brief N-gram table geometry; hash constants keep all 64 bits. */
struct DeepSeekV41EngramGeometry
{
    std::vector<int> layers;
    int maximumOrder = 0, headsPerOrder = 0, rowElements = 0;
    std::int32_t compressedPad = 0;             ///< Pad token after the token map.
    std::vector<std::int32_t> tokenMap;         ///< Vocabulary id to compressed id.
    std::vector<std::int64_t> multipliers;      ///< [layer][order]
    std::vector<std::int64_t> primes, offsets;  ///< [layer][order-2][head]
    std::uint64_t rows = 0;
    std::uint32_t tableType = 0;                ///< GGUFTensorType of the table.
    std::size_t rowBytes = 0;                   ///< Native bytes of one row.
    /** @brief Table rows one token reads for one Engram layer. */
    int rowsPerLayer() const noexcept { return (maximumOrder - 1) * headsPerOrder; }

    /**
     * @brief Hash the n-grams that end at one position into table rows.
     * @param layerIndex Position in @c layers.
     * @param history Compressed ids, newest first, @c maximumOrder entries; compressedPad where history ends.
     * @param rows Receives rowsPerLayer() global rows, by order then head.
     */
    void hash(int layerIndex, std::span<const std::int32_t> history, std::span<std::int64_t> rows) const;
};

/** @brief Authenticated DeepSeek-V4.1 geometry and policy. */
class DeepSeekV41Config
{
public:
    /** @throws std::invalid_argument naming the key or tensor that is missing, malformed or unsupported. */
    explicit DeepSeekV41Config(const GGUFModel &model);

    int layers = 0, hidden = 0, heads = 0, headDim = 0, ropeDim = 0, qLoraRank = 0;
    int outputGroups = 0, outputLoraRank = 0, window = 0, contextLength = 0, vocab = 0;
    int experts = 0, expertsUsed = 0, expertIntermediate = 0;
    float routeScale = 0;
    int indexerHeads = 0, indexerHeadDim = 0, indexerTopK = 0;
    int candidateSource = -1, candidateBlocks = 0, candidateBlockSize = 0;
    int sinkhornIters = 0;
    float hcEps = 0, normEps = 0;
    bool visionCapable = false; ///< Every layer has an image routing bias.
    DeepSeekV41EngramGeometry engram;
    static constexpr int kHCMult = 4;

    /** @throws std::out_of_range */
    const DeepSeekV41LayerPolicy &layer(int index) const { return policy_.at(static_cast<std::size_t>(index)); }
    int lastKVSource() const noexcept { return last_kv_source_; }

    /**
     * @brief Trailing input rows of a layer that the logits of the last of @p length positions depend on.
     * @details Behind the last KV source a query reaches earlier rows only through the raw window. Layers up to
     * and including that source need every row, because the source compresses all of them.
     */
    int suffixInputs(int layer, int length) const noexcept;
    /**
     * @brief Rows of one prompt chunk that a layer must read for the logits of the last prompt token.
     * @param layer A layer, or the layer count for the vocabulary head.
     * @param rowsAfter Prompt rows that follow the chunk.
     * @return Trailing rows of the chunk; 0 when the layer has nothing to do yet.
     */
    int chunkInputs(int layer, int chunk, int rowsAfter) const noexcept;
    /** @brief Context-proportional bytes of compressed KV and index keys for @p positions tokens. */
    std::uint64_t compressedStateBytes(std::uint64_t positions) const noexcept;

private:
    int last_kv_source_ = -1;
    std::vector<DeepSeekV41LayerPolicy> policy_;
};
} // namespace llaminar2
