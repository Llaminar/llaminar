/**
 * @file DeepSeekV41Grids.h
 * @brief The two cooperative GPU grids of one DeepSeek-V4.1 layer: geometry, arguments, admission and submission.
 *
 * A layer is `pre grid -> sum of the participants -> post grid`. Both take one argument image that names every operand. The image
 * holds capacities; how many rows live, and where they stand, is read from device memory, so a captured grid serves every prompt.
 * One program computes a chunk of prompt rows and the single row of a decode step; the latter is its compile-time specialization for
 * one row. Host and device share this header. It names no backend.
 *
 *   Pre grid:  finish the previous FFN (or spread the embedding) and write the streams; add the n-gram rows; read; mix; project;
 *              compress, store and select; attend; project the output.
 *   Post grid: write the attention output; read; mix; route; run the shared and the routed experts that this card holds.
 *   Head grid: finish the last FFN and read the vocabulary head's input.
 */
#pragma once

#include "DeepSeekV41Kernels.h"
#include "backends/DeviceId.h"
#include "collective/PeerPushReduction.h"
#include "execution/moe/MoEOverlayActivationPacketABI.h"
#include "execution/moe/MoEOverlayHostedDispatchRows.h"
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
    std::int32_t *blocks = nullptr;          ///< Receives the size that the launch really had; null in decode.
    int capacity = 0;
    int inputLimit = 0, queryLimit = 0;      ///< Trailing positions that the last logits need as inputs and as queries; 0 for all.
    bool chunk = false;                      ///< A chunk of prompt rows, also with a capacity of one row; otherwise the one row of a decode step.
};
/** @brief Trailing rows of a chunk that a layer reads: DeepSeekV41Config::chunkInputs from a precomputed limit. */
DSV4_HD int trailingRows(int limit, int rows, int rowsAfter)
{
    if (limit == 0) return rows;
    const std::int64_t length = static_cast<std::int64_t>(rows) + rowsAfter, needed = (limit < length ? limit : length) - rowsAfter;
    return needed < 0 ? 0 : needed > rows ? rows : static_cast<int>(needed);
}

/**
 * @brief Live rows of one layer in one chunk.
 * @details Row r of the chunk lies at row r of every operand, also when a layer computes trailing rows only.
 */
struct LiveSpan
{
    int first = 0;               ///< Absolute position of row 0.
    int rows = 1;                ///< Live rows of the chunk.
    int inputs = 1, queries = 1; ///< Trailing rows that the layer reads and computes; the inputs include the queries.
    DSV4_HD constexpr int firstInput() const noexcept { return rows - inputs; }
    DSV4_HD constexpr int firstQuery() const noexcept { return rows - queries; }
    DSV4_HD constexpr int end() const noexcept { return first + rows; }
};

/**
 * @brief What decides the size of one launch: independent tiles of its widest wave.
 * @details A launch gets as many blocks as the live rows can occupy and never more than the card keeps resident.
 */
struct LaunchWork
{
    int denseTiles = 0; ///< Tiles that share the weights among @c denseRows rows.
    int denseRows = 1;
    int rowTiles = 0;   ///< Tiles that every row has for itself.
    int least = 0;      ///< Blocks that run without any live row, because a CPU waits for the packet of every layer.
    int resident = 0;   ///< Blocks that fit the card at once.
    DSV4_HD constexpr int blocks(int liveRows) const noexcept
    {
        const std::int64_t dense = static_cast<std::int64_t>((liveRows + denseRows - 1) / denseRows) * denseTiles, own = static_cast<std::int64_t>(liveRows) * rowTiles,
                           work = dense > own ? dense : own;
        return static_cast<int>(work < least ? least : work < resident ? work : resident);
    }
};

/**
 * @brief The other card, when two cards compute the dense layers together.
 * @details A card computes whole output groups of the attention and a part of the shared expert, both as FP32 parts of a sum, and some of
 * the routed experts. Its grids store these results at the same place of the other card's bank; see CUDADeepSeekV41PeerSum.cuh.
 */
struct PeerSum
{
    PeerPushBinding peer{};     ///< Progress words of the two cards, from their communicator.
    void *bank = nullptr;       ///< This card's bank, whose address the other card knows; both banks have one layout.
    float *partial = nullptr;   ///< [rows, hidden] inside the bank: the other card's part of the attention output or of the shared expert.
    DSV4_HD explicit constexpr operator bool() const noexcept { return bank != nullptr; }
};

/**
 * @brief Where the decode grids of a card add up their nanoseconds, for the measurement LLAMINAR_DEEPSEEK41_GRID_RECORDS alone.
 * @details One record per grid in the order of a forward: pre and post grid of every layer, then the head grid. The thread that keeps the
 * record reads the clock of the card when a wave has ended and around every wait. Times start from the end of the grid before.
 */
struct GridTimes
{
    enum Word : int
    {
        kLast,          ///< Clock at the last reading; no sum.
        kCollectFrom,   ///< Start of an unfinished kLanesAlone; no sum.
        kForwards,
        kBetween,       ///< From the end of the grid before to the first instruction: launch, and other launches between them.
        kPeer,          ///< Waiting for the results of the other card.
        kPeerRetired,   ///< Waiting until the other card has read the previous exchange.
        kHosted,        ///< Waiting for the outputs of the CPU of this rank.
        kLanes,         ///< Waiting for those of other ranks, behind kHosted.
        kLanesAlone,    ///< From the start of that wave until the first other rank had answered, whatever this rank did.
        kWaves,         ///< One sum per wave, without the waits.
        kWords = kWaves + 24
    };
    std::uint64_t *record = nullptr;         ///< [kWords] of this grid.
    const std::uint64_t *before = nullptr;   ///< Record of the grid that ran before it.
    DSV4_HD explicit constexpr operator bool() const noexcept { return record != nullptr; }
};

/** @brief What a pre grid does to the streams before its own read. @c rows is the capacity of the chunk here and below. */
struct StreamPrologue
{
    const float *embedding = nullptr;    ///< [rows, hidden] First layer: the row goes into every stream and the first read takes the first stream.
    const float *slots = nullptr;        ///< [rows, routes, hidden] Other layers: weighted expert outputs in route order.
    const float *shared = nullptr;       ///< [rows, hidden].
    const float *post = nullptr, *comb = nullptr; ///< [rows, 4], [rows, 4, 4] write weights of the previous FFN.
};

/** @brief One single-pass mixer; see HCMixArgs. */
struct GridMixer
{
    const float *weight = nullptr, *scale = nullptr, *base = nullptr;
    float *products = nullptr; ///< [rows, kMixStride]: 24 products, then the inverse RMS of the streams.
    float *pre = nullptr, *post = nullptr, *comb = nullptr; ///< [rows, 4], [rows, 4], [rows, 4, 4].
};
inline constexpr int kMixOutputs = 24, kMixStride = 32;

enum class PreGridKind : std::uint8_t { Window, Source, Select, Reuse, Head };

/** @brief Unsigned words of the selection: four digit histograms and two counts per block, for the shortlist and for the candidate blocks. */
struct SelectionScratch
{
    static constexpr int kMaxGrid = 1024, kDigits = 4, kBins = 256;
    static constexpr int kWordsPerJob = kDigits * kBins + 2 * kMaxGrid, kWords = 2 * kWordsPerJob;
};
/** @return Elements from the attention weights of one head to those of the next: whole vectors of four. */
DSV4_HD constexpr int attentionWeightStride(int window, int topK) noexcept { return (window + topK + 3) / 4 * 4; }
/** @return Elements of the attention weight scratch of one row. */
DSV4_HD constexpr std::size_t attentionWeightElements(int heads, int window, int topK) noexcept
{
    return static_cast<std::size_t>(heads) * static_cast<std::size_t>(attentionWeightStride(window, topK));
}

/** @brief Every operand of one pre grid. All pointers are device addresses. */
struct PreGridArguments
{
    LiveExtents extents;
    GridTimes times;              ///< Empty outside a measurement; then the grid has no code for it.
    PreGridKind kind = PreGridKind::Window;
    StreamPrologue prologue;
    PeerSum peer;                 ///< Parts of the other card, which the prologue adds; this grid sends its attention output there.
    int heads = 0, outputGroups = 0; ///< Heads and output groups that this card computes.
    float *trunk = nullptr;       ///< [rows, 4, hidden].
    float *normalized = nullptr;  ///< [rows, hidden] stream read.
    const float *normGain = nullptr;
    GridMixer mixer;              ///< Its pre holds the read weights of this read until the mixer replaces them.
    float normEps = 0, hcEps = 0;
    int sinkhornIters = 0;
    // N-gram write.
    GridMatrix engram;
    const std::byte *engramNative = nullptr; ///< Table rows of this layer in the table's encoding, received before the launch.
    std::size_t engramNativeStride = 0;      ///< Bytes from one token's rows to those of the next.
    MatrixFormat engramTable = MatrixFormat::None; ///< FP32, BF16 or Q8Blocks.
    float *engramRows = nullptr;       ///< [rows, engramInputs] decoded table rows.
    float *engramProjected = nullptr;  ///< [rows, 5, hidden].
    const float *engramWeight = nullptr;
    // Raw window.
    float frequencies[32] = {};   ///< Official rotary frequencies of the layer, computed on the host.
    GridMatrix windowKV;
    float *kv = nullptr;          ///< [rows, headDim]. A chunk reads its own rows here and the rows before it from the ring.
    const float *kvGain = nullptr;
    std::uint8_t *ring = nullptr;
    // Compressed KV.
    int ratio = 0, poolRows = 0;
    std::uint8_t *kvPool = nullptr, *indexPool = nullptr;
    GridMatrix compressorKV, compressorScore, indexKey;
    float *compressorKVRow = nullptr, *compressorScoreRow = nullptr, *carryKV = nullptr, *carryScore = nullptr; ///< [rows, headDim] twice, [ratio, headDim] twice.
    float *latent = nullptr, *indexKeyRow = nullptr; ///< [rows, headDim], [rows, indexDim] by completed group of the chunk.
    const float *latentGain = nullptr, *indexKeyGain = nullptr;
    // Query.
    GridMatrix queryDown, queryUp;
    float *queryLow = nullptr, *query = nullptr; ///< [rows, queryRank], [rows, heads, headDim] for the heads of this card.
    const float *queryGain = nullptr;
    // Shortlist.
    GridMatrix indexQuery, indexWeights;
    float *indexQueryRow = nullptr, *indexWeightRow = nullptr; ///< [rows, indexHeads, indexDim], [rows, indexHeads].
    float *scores = nullptr;            ///< [scoreRows, scoreStride].
    int scoreRows = 1, scoreStride = 0; ///< Rows that are scored in one pass, and the longest pool.
    float *blockScores = nullptr;       ///< [scoreRows, blockStride]; only for Publish.
    int blockStride = 0;
    std::uint32_t *selection = nullptr; ///< [SelectionScratch::kWords]; only a decode grid, which selects with all its blocks.
    CandidateUse candidateUse = CandidateUse::None;
    std::int32_t *shortlist = nullptr, *candidates = nullptr; ///< [rows, topK], [rows, candidateBlocks].
    // Attention and output.
    const float *sinks = nullptr;
    float *attentionWeights = nullptr;  ///< [attentionRows, attentionWeightElements()].
    int attentionRows = 1;              ///< Rows that attend in one pass.
    float *attended = nullptr;          ///< [rows, heads, headDim].
    GridMatrix outputDown, outputUp;
    float *outputLow = nullptr, *output = nullptr; ///< [rows, groups * outputRank], [rows, hidden]; the latter is this participant's partial attention output.
};

/**
 * @brief Tickets of the routed experts that a CPU of this rank computes, as the ExpertOverlay service bound them.
 * @details The grid writes the packet from its own operands, so the sources that the tickets name are not read.
 */
struct HostedExperts
{
    MoEOverlayHostedDispatchPackLaunch dispatch;
    MoEOverlayCanonicalRouteTicketConsumeLaunch returned;
    DSV4_HD explicit constexpr operator bool() const noexcept { return dispatch.consumer_count != 0; }
};

/** @brief Other ranks of this host whose CPUs compute routed experts; the launch image has room for their lanes. */
inline constexpr int kMaxExpertLanes = 8;

/** @brief Every operand of one post grid. All pointers are device addresses. */
struct PostGridArguments
{
    LiveExtents extents;
    GridTimes times;                             ///< As in PreGridArguments.
    bool countsRoutes = false;                   ///< Count the rows that take each expert in the placement table; on one card only, and without code when it is off.
    float *trunk = nullptr;                      ///< [rows, 4, hidden].
    const float *attention = nullptr;            ///< [rows, hidden] complete attention output.
    const float *attentionPost = nullptr, *attentionComb = nullptr; ///< [rows, 4], [rows, 4, 4].
    float *normalized = nullptr;                 ///< [rows, hidden] FFN input.
    const float *normGain = nullptr;
    GridMixer mixer;
    float normEps = 0, hcEps = 0;
    int sinkhornIters = 0;
    // Router.
    GridMatrix router;
    const float *routerBias = nullptr;
    float routeScale = 1;
    float *routerLogits = nullptr;               ///< [rows, experts].
    float *routeIds = nullptr, *routeWeights = nullptr; ///< [rows, routes]; ids are FP32 as in every router of the engine.
    DeviceMoELayerRuntime *runtime = nullptr;    ///< Placement table that names the matrices of every expert on this card.
    HostedExperts hosted;                        ///< Experts on the CPU of this rank, if any.
    MoEOverlayActivationGridLane lanes[kMaxExpertLanes]; ///< Experts on the CPUs of other ranks.
    int laneCount = 0;                           ///< Without lanes and a hosted CPU, this card holds every expert.
    std::int32_t *laneOffsets = nullptr;         ///< [lanes, 2, rows + 1] first compact row and first entry of every row in the packet of a lane.
    std::int32_t *hostedEntries = nullptr;       ///< [1] outputs that the CPU returned.
    // Which rows an expert computes. A decode grid lists the routes of its row that this card computes instead.
    const void **experts = nullptr;              ///< [routes] descriptor by place in the list; decode only.
    std::int32_t *localRoutes = nullptr;         ///< [1 + routes] their number, then the route of each place; decode only.
    std::uint32_t *expertRows = nullptr;         ///< [experts, expertRowWords(rows)] bit r is set when row r takes the expert.
    std::int32_t *expertFirst = nullptr;         ///< [2, experts + 1] first entry and first tile of every expert in the order below.
    std::int32_t *routeOrder = nullptr;          ///< [rows * routes] row * routes + route, by expert, then row.
    // Experts. Activations lie in the order above; in decode this is the route.
    std::int8_t *inputCodes = nullptr, *activationCodes = nullptr; ///< [rows, hidden], [rows * routes, expertWidth].
    float *inputScales = nullptr, *activationScales = nullptr;     ///< One per 32 codes.
    float *slots = nullptr;                      ///< [rows, routes, hidden] outputs, multiplied by the weights of their routes.
    float routedLimit = 0, sharedLimit = 0;      ///< SwiGLU operand limits, 0 for none.
    int sharedWidth = 0;                         ///< Inner values of the shared expert that this card computes.
    PeerSum peer;                                ///< Parts of the other card, which the attention write adds; this grid sends its FFN output there.
    GridMatrix sharedGate, sharedUp, sharedDown;
    float *sharedGateRow = nullptr, *sharedUpRow = nullptr, *shared = nullptr; ///< [rows, sharedWidth] twice, [rows, hidden]; the latter is this card's part.
};
/** @return Whether a CPU waits for a packet of every layer, also of one that computes nothing. */
DSV4_HD constexpr bool servesCPUs(const PostGridArguments &a) noexcept { return a.laneCount > 0 || a.hosted; }
/** @return Words of one expert's row set in PostGridArguments::expertRows. */
DSV4_HD constexpr int expertRowWords(int rows) noexcept { return (rows + 31) / 32; }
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
class IChunkSizing;
/** @brief One admitted cooperative grid with its argument image. */
class IGridProgram
{
public:
    virtual ~IGridProgram() = default;
    /**
     * @brief Submit exactly one cooperative grid on @p stream, eagerly or into the graph that captures the stream.
     * @param rows Live rows of the layer when the caller knows them, as in decode; the launch has the size for these rows.
     */
    virtual void record(void *stream, int rows = 1) const = 0;
    /** @brief Record the grid of a chunk; the device sizes it before every replay. @p role is from IChunkSizing::reserve(). */
    virtual void record(void *stream, IChunkSizing &sizing, int role) const = 0;
    virtual GridResources resources() const noexcept = 0;
    virtual LaunchWork work() const noexcept = 0;
};
/**
 * @brief Admit one grid outside capture, on the worker of @p device.
 * @throws std::invalid_argument for a backend without V4.1 grids or operands that the grid cannot read.
 */
std::unique_ptr<const IGridProgram> preparePreGrid(DeviceId device, GridGeometry geometry, const PreGridArguments &arguments);
/** @copydoc preparePreGrid */
std::unique_ptr<const IGridProgram> preparePostGrid(DeviceId device, GridGeometry geometry, const PostGridArguments &arguments);

/** @brief Device words from which one launch sizes every grid of a chunk graph. */
struct ChunkExtentWords
{
    const std::int32_t *position = nullptr;        ///< Position of the chunk's first row.
    const std::int32_t *rows = nullptr;            ///< Live rows of the chunk; null when always @c capacity.
    const std::int32_t *requestPosition = nullptr; ///< Position of the first row of the submitted prompt; null when the chunk is the whole of it.
    const std::int32_t *requestRows = nullptr;     ///< Rows of the submitted prompt; null like requestPosition.
    std::int32_t *rowsAfter = nullptr;             ///< Receives the prompt rows behind the chunk, which LiveExtents reads.
    std::int32_t *blocks = nullptr;                ///< One word per launch, cleared here and written by every launch that runs.
    int capacity = 0;
    int nextCapacity = 0;                          ///< Largest number of rows of the chunk behind this one.
};
/** @brief The rows that a sized launch follows. */
enum class SizedRows : std::uint8_t
{
    Layer,       ///< Rows of a layer, bounded by LiveExtents::inputLimit.
    FirstWindow, ///< Rows of the chunk when it is the first of its prompt, otherwise none.
    NextWindow,  ///< Rows of the chunk behind this one.
};
/**
 * @brief The launches of one chunk graph whose sizes follow the live rows.
 * @details The first of them is preceded by a control launch of one thread. It reads the words that the chunk was published with and
 * sets the size of every launch behind it; a launch without live rows is switched off. The graph itself holds capacities only.
 */
class IChunkSizing
{
public:
    static constexpr int kMaxLaunches = 96;
    virtual ~IChunkSizing() = default;
    /** @brief Name the next launch in the order in which the graph records them. @return its role. */
    virtual int reserve() = 0;
    /** @brief Fix the work of a reserved launch; called for every role before the first one is recorded. */
    virtual void seal(int role, SizedRows rows, int inputLimit, const LaunchWork &work) = 0;
};
/** @throws std::invalid_argument for a backend that cannot size captured launches on the device, or for missing words. */
std::shared_ptr<IChunkSizing> prepareChunkSizing(DeviceId device, const ChunkExtentWords &words);
} // namespace llaminar2::deepseek41
