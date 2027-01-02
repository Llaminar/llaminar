/**
 * @file DeepSeekV41PreAttention.h
 * @brief One DeepSeek-V4.1 layer from the finished residual streams to the unwritten attention output.
 *
 * The invocation is complete: a stage binds every operand and all geometry once, and a backend launches it without a
 * lookup. Row r of a chunk lies at row r of every root that crosses a stage (streams, read weights, shortlist,
 * candidates), also when a layer computes trailing rows only. The three roots that the FFN half consumes at once
 * (output, post, comb) are packed: their row 0 is the first computed row.
 */
#pragma once

#include "DeepSeekV41Kernels.h"

#include <cstdint>

namespace llaminar2
{
class DeviceWorkspaceManager;
class ITensorGemm;
class TensorBase;
}

namespace llaminar2::deepseek41
{
/**
 * @brief Rows of one chunk that one layer reads and computes.
 * @details Behind the last KV source a prefill computes only the rows that the last logits depend on. Both extents are
 * trailing rows of the chunk, and the inputs include the queries.
 */
struct LayerRows
{
    int chunk = 0, inputs = 0, queries = 0;
    constexpr int firstInput() const noexcept { return chunk - inputs; }
    constexpr int firstQuery() const noexcept { return chunk - queries; }
    constexpr bool valid() const noexcept { return chunk > 0 && inputs > 0 && inputs <= chunk && queries >= 0 && queries <= inputs; }
    constexpr bool operator==(const LayerRows &) const noexcept = default;
};

/** @brief `output = input . weight^T` over the prepared engine of one weight; no engine means the layer lacks the role. */
struct Projection
{
    ITensorGemm *engine = nullptr;
    const TensorBase *input = nullptr; ///< First row is the first projected row.
    TensorBase *output = nullptr;
    int inputs = 0, outputs = 0;
    explicit operator bool() const noexcept { return engine != nullptr; }
};

/** @brief All operands of the attention half of one layer. */
struct PreAttentionInvocation
{
    LayerRows rows;
    const std::int32_t *positions = nullptr; ///< [chunk] consecutive absolute positions; read at launch.

    int hidden = 0, heads = 0, headDim = 0, queryRank = 0, outputGroups = 0, outputRank = 0, window = 0;
    int sinkhornIters = 0;
    float normEps = 0, hcEps = 0;
    RopePolicy rope;

    // Streams.
    float *trunk = nullptr;                          ///< [chunk, 4, hidden].
    float *pre = nullptr;                            ///< [chunk, 4] read weights; replaced by those of the FFN read.
    float *post = nullptr, *comb = nullptr;          ///< [queries, 4], [queries, 4, 4].
    float *normalized = nullptr;                     ///< [chunk, hidden] stream read.
    const float *normGain = nullptr;                 ///< [hidden].
    const float *mixWeight = nullptr;                ///< Mixer matrix [24, 4 * hidden].
    float *mixes = nullptr;                          ///< [queries, 24] products of the queries' streams.
    const float *mixScale = nullptr, *mixBase = nullptr;

    // Engram, before the stream read. The rows are looked up on the host and arrive decoded in the projection's input.
    Projection engram;
    float *engramProjected = nullptr;                ///< [chunk, 5, hidden].
    const float *engramWeight = nullptr;             ///< [4, hidden].

    // Raw window.
    Projection windowKV;
    float *kv = nullptr;                             ///< [inputs, headDim].
    const float *kvGain = nullptr;
    std::uint8_t *ring = nullptr;

    // Compressed KV of the source layer; a KV source also writes it.
    int ratio = 0, poolRows = 0;                     ///< ratio 0: raw window only.
    std::uint8_t *kvPool = nullptr, *indexPool = nullptr;
    Projection compressorKV, compressorScore, indexKey;
    float *compressorKVRows = nullptr, *compressorScoreRows = nullptr, *carryKV = nullptr, *carryScore = nullptr;
    float *latent = nullptr, *indexKeyRows = nullptr;
    const float *latentGain = nullptr, *indexKeyGain = nullptr;

    // Query.
    Projection queryDown, queryUp;
    float *queryLow = nullptr, *query = nullptr;     ///< [queries, queryRank], [queries, heads, headDim].
    const float *queryGain = nullptr;

    // Shortlist; computed by layers that select, read by the layers after them.
    Projection indexQuery, indexWeights;
    int indexHeads = 0, indexDim = 0, topK = 0, scoreRows = 0;
    float *indexQueryRows = nullptr, *indexWeightRows = nullptr, *scores = nullptr;
    CandidateUse candidateUse = CandidateUse::None;
    int candidateBlocks = 0, candidateBlockSize = 0;
    std::int32_t *shortlist = nullptr, *candidates = nullptr; ///< [chunk, topK], [chunk, candidateBlocks].

    // Attention and output.
    const float *sinks = nullptr;
    float *attended = nullptr;                       ///< [queries, heads, headDim].
    deepseek4::WeightFormat outputDownFormat = deepseek4::WeightFormat::FP32;
    const void *outputDown = nullptr;                ///< Native [groups * rank, groupWidth].
    float *outputLow = nullptr;                      ///< [queries, groups * rank].
    Projection outputUp;                             ///< To the packed [queries, hidden] attention output.

    bool ownsKV() const noexcept { return static_cast<bool>(compressorKV); }
    bool selects() const noexcept { return static_cast<bool>(indexQuery); }
};

/**
 * @brief Run the attention half of one layer on the CPU.
 * @details Every projection uses the engine path whose rows are independent of each other, also for one row, so the
 * chunk split changes no byte. The window ring is written last, after every reader of its previous contents.
 * @param shared DeepSeek-V4 primitives that this model uses unchanged.
 * @param workspace Admitted scratch of the prepared engines; null when none of them needs any.
 * @throws std::invalid_argument for incomplete operands or positions that are not consecutive.
 * @throws std::runtime_error when a prepared engine rejects its projection.
 */
void cpuPreAttention(const PreAttentionInvocation &call, deepseek4::IDeepSeekV4Kernels &shared, DeviceWorkspaceManager *workspace);
/** @brief One projection with independent rows. @throws std::runtime_error when the engine rejects it. */
void cpuProject(const Projection &projection, int rows, DeviceWorkspaceManager *workspace);
} // namespace llaminar2::deepseek41
