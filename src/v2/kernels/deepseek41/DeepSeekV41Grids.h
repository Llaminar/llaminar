/**
 * @file DeepSeekV41Grids.h
 * @brief The two cooperative GPU grids of one DeepSeek-V4.1 layer: geometry, arguments, admission and submission.
 *
 * A layer is `pre grid -> sum of the participants -> post grid`. Both take one argument image that names every operand. The image
 * holds capacities; how many rows live, and where they stand, is read from device memory, so a captured grid serves every prompt.
 * Host and device share this header. It names no backend.
 *
 *   Pre grid:  finish the previous FFN (or spread the embedding) and write the streams; add the n-gram rows; read; mix; project;
 *              compress, store and select; attend; project the output.
 *   Post grid: write the attention output; read; mix; route; run the shared and the routed experts that this card holds.
 *   Head grid: finish the last FFN and read the vocabulary head's input.
 */
#pragma once

#include "DeepSeekV41Kernels.h"
#include "backends/DeviceId.h"
#include "tensors/TensorType.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <type_traits>

namespace llaminar2
{
struct DeviceMoELayerRuntime;
}

namespace llaminar2::deepseek41
{
/** @brief Geometry of the released model. A grid is compiled for one geometry; its body holds no literal of it. */
struct ReleaseGeometry
{
    static constexpr int hidden = 5120, heads = 64, headDim = 512, ropeDim = 64, queryRank = 1280, outputGroups = 8, outputRank = 1024, window = 128,
                         indexHeads = 32, indexDim = 128, topK = 512, candidateBlocks = 2048, candidateBlockSize = 8, experts = 384, routes = 6,
                         expertWidth = 2304, engramInputs = 6144;
};
/** @brief Geometry of scripts/deepseek41/tiny_model.py with quantized experts. It runs the same source against the CPU and the reference. */
struct TinyGeometry
{
    static constexpr int hidden = 64, heads = 4, headDim = 64, ropeDim = 16, queryRank = 32, outputGroups = 2, outputRank = 16, window = 4,
                         indexHeads = 4, indexDim = 32, topK = 5, candidateBlocks = 3, candidateBlockSize = 4, experts = 6, routes = 2,
                         expertWidth = 64, engramInputs = 32;
};
enum class GridGeometry : std::uint8_t { Release, Tiny };

/** @brief Geometry of a loaded model, to be compared with the compiled ones. */
struct GridShape
{
    int hidden = 0, heads = 0, headDim = 0, ropeDim = 0, queryRank = 0, outputGroups = 0, outputRank = 0, window = 0, indexHeads = 0, indexDim = 0, topK = 0,
        candidateBlocks = 0, candidateBlockSize = 0, experts = 0, routes = 0, expertWidth = 0, engramInputs = 0;
    template <class G> static constexpr GridShape of() noexcept
    {
        return {G::hidden, G::heads, G::headDim, G::ropeDim, G::queryRank, G::outputGroups, G::outputRank, G::window, G::indexHeads, G::indexDim, G::topK,
                G::candidateBlocks, G::candidateBlockSize, G::experts, G::routes, G::expertWidth, G::engramInputs};
    }
    constexpr bool operator==(const GridShape &) const noexcept = default;
};
/** @throws std::invalid_argument naming the first dimension that no compiled grid has. */
GridGeometry admitGridGeometry(const GridShape &shape);

/** @brief Storage of a dense matrix, one output per row. */
enum class MatrixFormat : std::uint8_t
{
    None,
    FP32,
    BF16,
    Q8Planes, ///< Q8_0 codes and scales in the prepared planes; activations are rounded to Q8 as in every quantized projection.
    Q8Blocks, ///< Q8_0 blocks as in the file; read with FP32 activations by the grouped output projection.
};
/**
 * @brief Storage that a grid can read for a dense tensor.
 * @param grouped The grouped output projection, which reads the published blocks.
 * @throws std::invalid_argument naming @p tensor and its type for anything but FP32, BF16 and Q8_0.
 */
MatrixFormat admitDenseFormat(std::string_view tensor, TensorType type, bool grouped = false);
/** @brief Encoding of the n-gram table, whose rows are decoded inside the grid. @throws std::invalid_argument like admitDenseFormat. */
MatrixFormat admitTableFormat(std::string_view tensor, TensorType type);
/** @throws std::invalid_argument naming @p tensor and its type for anything but MXFP4. */
void admitExpertFormat(std::string_view tensor, TensorType type);

struct GridMatrix
{
    const void *values = nullptr;
    const void *scales = nullptr; ///< Half-precision scales of Q8Planes.
    MatrixFormat format = MatrixFormat::None;
    explicit constexpr operator bool() const noexcept { return format != MatrixFormat::None; }
};

/**
 * @brief Rows of one forward as the device sees them.
 * @details Behind the last KV source a prefill computes only the rows that the last logits need. The limits are constants of the
 * layer; the counts are device values, so neither the prompt length nor the rows after the chunk enters the graph identity.
 */
struct LiveExtents
{
    const std::int32_t *position = nullptr;  ///< [capacity] consecutive positions; only the first is read.
    const std::int32_t *rows = nullptr;      ///< Live rows of the chunk; null when always @c capacity.
    const std::int32_t *rowsAfter = nullptr; ///< Prompt rows behind the chunk; null when always none.
    int capacity = 0;
    int inputLimit = 0, queryLimit = 0;      ///< Trailing positions that the last logits need as inputs and as queries; 0 for all.
};
/** @brief Trailing rows of a chunk that a layer reads: DeepSeekV41Config::chunkInputs from a precomputed limit. */
DSV4_HD int trailingRows(int limit, int rows, int rowsAfter)
{
    if (limit == 0) return rows;
    const std::int64_t length = static_cast<std::int64_t>(rows) + rowsAfter, needed = (limit < length ? limit : length) - rowsAfter;
    return needed < 0 ? 0 : needed > rows ? rows : static_cast<int>(needed);
}

/** @brief What a pre grid does to the streams before its own read. */
struct StreamPrologue
{
    const float *embedding = nullptr;    ///< [hidden] First layer: the row goes into every stream and the first read takes the first stream.
    const float *slots = nullptr;        ///< [routes, hidden] Other layers: expert outputs in route order, not yet weighted.
    const float *routeWeights = nullptr; ///< [routes].
    const float *shared = nullptr;       ///< [hidden].
    const float *post = nullptr, *comb = nullptr; ///< Write weights of the previous FFN.
};

/** @brief One single-pass mixer; see HCMixArgs. */
struct GridMixer
{
    const float *weight = nullptr, *scale = nullptr, *base = nullptr;
    float *products = nullptr; ///< [24] products, then the inverse RMS of the streams.
    float *pre = nullptr, *post = nullptr, *comb = nullptr;
};
inline constexpr int kMixOutputs = 24;

enum class PreGridKind : std::uint8_t { Window, Source, Select, Reuse, Head };

/** @brief Unsigned words of the selection: four digit histograms and two counts per block, for the shortlist and for the candidate blocks. */
struct SelectionScratch
{
    static constexpr int kMaxGrid = 1024, kDigits = 4, kBins = 256;
    static constexpr int kWordsPerJob = kDigits * kBins + 2 * kMaxGrid, kWords = 2 * kWordsPerJob;
};
/** @return Elements of the attention weight scratch of one row. */
constexpr std::size_t attentionWeightElements(int heads, int window, int topK) noexcept
{
    return static_cast<std::size_t>(heads) * static_cast<std::size_t>(window + topK);
}

/** @brief Every operand of one pre grid. All pointers are device addresses. */
struct PreGridArguments
{
    LiveExtents extents;
    PreGridKind kind = PreGridKind::Window;
    StreamPrologue prologue;
    float *trunk = nullptr;       ///< [4, hidden].
    float *normalized = nullptr;  ///< [hidden] stream read.
    const float *normGain = nullptr;
    GridMixer mixer;              ///< Its pre holds the read weights of this read until the mixer replaces them.
    float normEps = 0, hcEps = 0;
    int sinkhornIters = 0;
    // N-gram write.
    GridMatrix engram;
    const std::byte *engramNative = nullptr; ///< Table rows of this layer in the table's encoding, received before the launch.
    MatrixFormat engramTable = MatrixFormat::None; ///< FP32, BF16 or Q8Blocks.
    float *engramRows = nullptr;       ///< [engramInputs] decoded rows.
    float *engramProjected = nullptr;  ///< [5, hidden].
    const float *engramWeight = nullptr;
    // Raw window.
    float frequencies[32] = {};   ///< Official rotary frequencies of the layer, computed on the host.
    GridMatrix windowKV;
    float *kv = nullptr;          ///< [headDim].
    const float *kvGain = nullptr;
    std::uint8_t *ring = nullptr;
    // Compressed KV.
    int ratio = 0, poolRows = 0;
    std::uint8_t *kvPool = nullptr, *indexPool = nullptr;
    GridMatrix compressorKV, compressorScore, indexKey;
    float *compressorKVRow = nullptr, *compressorScoreRow = nullptr, *carryKV = nullptr, *carryScore = nullptr, *latent = nullptr, *indexKeyRow = nullptr;
    const float *latentGain = nullptr, *indexKeyGain = nullptr;
    // Query.
    GridMatrix queryDown, queryUp;
    float *queryLow = nullptr, *query = nullptr;
    const float *queryGain = nullptr;
    // Shortlist.
    GridMatrix indexQuery, indexWeights;
    float *indexQueryRow = nullptr, *indexWeightRow = nullptr, *scores = nullptr;
    float *blockScores = nullptr;       ///< [poolRows / candidateBlockSize, rounded up]; only for Publish.
    std::uint32_t *selection = nullptr; ///< [SelectionScratch::kWords].
    CandidateUse candidateUse = CandidateUse::None;
    std::int32_t *shortlist = nullptr, *candidates = nullptr;
    // Attention and output.
    const float *sinks = nullptr;
    float *attentionWeights = nullptr, *attended = nullptr;
    GridMatrix outputDown, outputUp;
    float *outputLow = nullptr, *output = nullptr; ///< @c output is this participant's partial attention output.
};

/** @brief Every operand of one post grid. All pointers are device addresses. */
struct PostGridArguments
{
    LiveExtents extents;
    float *trunk = nullptr;
    const float *attention = nullptr;            ///< [hidden] complete attention output.
    const float *attentionPost = nullptr, *attentionComb = nullptr;
    float *normalized = nullptr;                 ///< [hidden] FFN input.
    const float *normGain = nullptr;
    GridMixer mixer;
    float normEps = 0, hcEps = 0;
    int sinkhornIters = 0;
    // Router.
    GridMatrix router;
    const float *routerBias = nullptr;
    float routeScale = 1;
    float *routerLogits = nullptr;               ///< [experts].
    float *routeIds = nullptr, *routeWeights = nullptr; ///< [routes]; ids are FP32 as in every router of the engine.
    DeviceMoELayerRuntime *runtime = nullptr;    ///< Placement table that names the matrices of every expert on this card.
    bool publishHistogram = false;
    const void **experts = nullptr;              ///< [routes] scratch: descriptor of each selected expert.
    // Experts.
    std::int8_t *inputCodes = nullptr, *activationCodes = nullptr; ///< [hidden], [routes, expertWidth].
    float *inputScales = nullptr, *activationScales = nullptr;     ///< One per 32 codes.
    float *slots = nullptr;                      ///< [routes, hidden] unweighted outputs.
    float routedLimit = 0, sharedLimit = 0;      ///< SwiGLU operand limits, 0 for none.
    GridMatrix sharedGate, sharedUp, sharedDown;
    float *sharedGateRow = nullptr, *sharedUpRow = nullptr, *shared = nullptr; ///< [expertWidth] twice, [hidden].
};
static_assert(std::is_trivially_copyable_v<PreGridArguments> && std::is_trivially_copyable_v<PostGridArguments>);

/** @throws std::invalid_argument naming the operand that a grid of this kind misses, has without a use, or cannot read. */
void admitPreGrid(const PreGridArguments &arguments);
/** @copydoc admitPreGrid */
void admitPostGrid(const PostGridArguments &arguments);

/** @brief Compiled resources of one admitted grid. */
struct GridResources
{
    unsigned blocks = 0, threads = 0, registers = 0, blocksPerProcessor = 0;
    std::size_t sharedBytes = 0, privateBytes = 0;
};
/** @brief One admitted cooperative grid with its argument image. */
class IGridProgram
{
public:
    virtual ~IGridProgram() = default;
    /** @brief Submit exactly one cooperative grid on @p stream, eagerly or into the graph that captures the stream. */
    virtual void record(void *stream) const = 0;
    virtual GridResources resources() const noexcept = 0;
};
/**
 * @brief Admit one grid outside capture, on the worker of @p device.
 * @throws std::invalid_argument for a backend without V4.1 grids or operands that the grid cannot read.
 */
std::unique_ptr<const IGridProgram> preparePreGrid(DeviceId device, GridGeometry geometry, const PreGridArguments &arguments);
/** @copydoc preparePreGrid */
std::unique_ptr<const IGridProgram> preparePostGrid(DeviceId device, GridGeometry geometry, const PostGridArguments &arguments);
} // namespace llaminar2::deepseek41
