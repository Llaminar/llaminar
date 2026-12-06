/**
 * @file Test__CUDADeepSeekV4VerifierSparse.cpp
 * @brief Recorded grouped sparse target inputs compared with original same-history singleton CUDA.
 */
#include "backends/cuda/CUDAGraphCapture.h"
#include "kernels/deepseek4/DeepSeekV4VerifierSparseAttention.h"
#include "kernels/deepseek4/DeepSeekV4VerifierSparseSplits.h"
#include "kernels/deepseek4/DeepSeekV4VerifierIndexer.h"
#include "kernels/deepseek4/DeepSeekV4VerifierScratchGeometry.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>
namespace llaminar2::test
{
namespace
{
/** @brief Report CUDA setup, transfer or capture problems as hard test failures. */
void check(cudaError_t result)
{
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

/** @brief Device scratch stays fixed for the lifetime of the retained executable. */
template <class T>
class DeviceArray
{
public:
    /** @brief Reserve exact native bytes outside graph capture. */
    explicit DeviceArray(std::size_t count) : bytes_(count * sizeof(T))
    {
        check(cudaMalloc(reinterpret_cast<void **>(&data_), bytes_));
    }
    ~DeviceArray() { (void)cudaFree(data_); }
    DeviceArray(const DeviceArray &) = delete;
    DeviceArray &operator=(const DeviceArray &) = delete;
    /** @return Stable execution address owned by this fixture. */
    T *data() const noexcept { return data_; }
    /** @brief Publish exact test source bytes on the graph's incoming frontier. */
    void upload(std::span<const T> source, cudaStream_t stream) const
    {
        if (source.size_bytes() != bytes_) throw std::invalid_argument("bad upload extent");
        check(cudaMemcpyAsync(data_, source.data(), bytes_, cudaMemcpyHostToDevice, stream));
    }
    /** @brief Read an exact test result on the owning stream; caller joins outside capture. */
    void download(std::span<T> destination, cudaStream_t stream) const
    {
        if (destination.size_bytes() != bytes_) throw std::invalid_argument("bad download extent");
        check(cudaMemcpyAsync(destination.data(), data_, bytes_, cudaMemcpyDeviceToHost, stream));
    }

private:
    std::size_t bytes_;
    T *data_ = nullptr;
};

/** @brief Release native capture artifacts in dependency order after stream completion. */
struct CapturedAttention
{
    CapturedAttention() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~CapturedAttention()
    {
        if (exec) (void)cudaGraphExecDestroy(exec);
        if (graph) (void)cudaGraphDestroy(graph);
        if (stream) (void)cudaStreamDestroy(stream);
    }
    CapturedAttention(const CapturedAttention &) = delete;
    CapturedAttention &operator=(const CapturedAttention &) = delete;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
};

}
enum class VerifierSparseReplayPath { Standalone, ResidentModel };

/**
 * @brief Replay the frozen original frontier and packed keys through a retained sparse fragment.
 * @tparam path Exact production resident path or separately exposed diagnostic sparse path.
 * @tparam rows Width of the admitted leaf; small rows exercise empty CSA work independently of empty target work.
 * @details The resident kernels themselves authenticate physical gridDim against the original live schedule.
 * The host independently verifies the recorded split tape, inactive bytes, original scalar indexer/attention
 * outputs and ring/pool ownership. No serial oracle data is fed into the resident parent.
 */
template <VerifierSparseReplayPath path, int rows>
static void replayVerifierSparseAttention()
{
    using namespace deepseek4;
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    ASSERT_GT(devices, 0);
    check(cudaSetDevice(0));
    // Fixture v1: frozen entropy seeds and original frontier/partition trace.
    // Positions 124..128 cross the raw and HCA completion boundaries, moving
    // from four serial live splits to three inside the SAME five-row leaf.
    struct Trace { int ratio, first; std::uint32_t seed; std::array<int, 6> offsets; };
    static constexpr std::array tape{
        Trace{0, 127, 0x92be142d, {0, 4, 8, 12, 16, 20}},
        Trace{0, 0, 0x77ae361b, {0, 1, 2, 3, 4, 5}},
        Trace{0, 132, 0xc1203ce6, {0, 4, 8, 12, 16, 20}},
        Trace{4, 511, 0x06ad50f9, {0, 4, 8, 12, 16, 20}},
        Trace{4, 0, 0x64bf11a3, {0, 1, 2, 3, 4, 5}},
        Trace{4, 33, 0x849b3005, {0, 1, 2, 3, 4, 5}},
        Trace{4, 124, 0x2d0bffea, {0, 3, 6, 9, 12, 15}},
        Trace{4, 3, 0x87f25a42, {0, 1, 2, 3, 4, 5}},
        Trace{4, 1200, 0x7d9106ae, {0, 4, 8, 12, 16, 20}},
        Trace{128, 124, 0xc9f12633, {0, 4, 8, 12, 15, 18}},
        Trace{128, 0, 0x60b00f8e, {0, 1, 2, 3, 4, 5}},
        Trace{128, 127, 0x1af09d15, {0, 3, 6, 9, 12, 15}},
        Trace{128, 4093, 0x1f32a5ec, {0, 4, 8, 12, 16, 20}},
        Trace{128, 253, 0x9c9b8270, {0, 3, 6, 9, 12, 15}},
    };
    static_assert(rows == 2 || rows == 5);
    constexpr bool resident = path == VerifierSparseReplayPath::ResidentModel;
    constexpr int heads = 17, dim = 128, ropeDim = 64, window = 128, context = 8192, topK = 128;
    constexpr int groups = 2, chunks = 4;
    constexpr int indexHeads = 17, indexRatio = 4, idxRows = context / indexRatio, idxPending = 1 + (rows - 1) / indexRatio;
    constexpr PackedIndexerKeyFormat idxFormat{dim};
    constexpr std::size_t idxBytes = idxFormat.entryBytes();
    constexpr PackedKVEntryFormat format{dim, ropeDim};
    constexpr auto bytes = static_cast<std::size_t>(format.entryBytes());
    constexpr std::size_t queryFloats = rows * heads * dim, region = 16 * (2 + dim);
    constexpr float poison = 4019.625f, scale = 0.08838834765f;
    const auto rope = RopePolicy::make(ropeDim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const auto floats = quoteCUDADeepSeekV4VerifierSparsePartialFloats(rows, heads, dim);
    ASSERT_EQ(floats, rows * groups * chunks * region);
    const std::vector<float> dirty(floats, poison), dirtyOut(queryFloats + 4, poison);
    DeviceArray<float> query(queryFloats), kv(rows * dim), sinks(heads), partial(floats),
        output(dirtyOut.size()), serialOutput(dirtyOut.size()), serialPartial(groups * chunks * region);
    DeviceArray<std::int32_t> control(1), serialPositions(rows), selected(rows * topK), serialSelected(rows * topK), schedule(rows + 1);
    DeviceArray<std::uint32_t> due(1);
    DeviceArray<std::uint8_t> ring(window * bytes), serialRing(window * bytes), pendingRaw(rows * bytes);
    DeviceArray<std::uint8_t> committedPool(context / 4 * bytes), serialPool(context / 4 * bytes),
        pendingPool(2 * bytes);
    DeviceArray<float> indexQuery(rows * indexHeads * dim), indexWeights(rows * indexHeads),
        indexScores(rows * idxRows), serialScores(rows * idxRows);
    DeviceArray<std::uint8_t> indexPool(idxRows * idxBytes), serialIndexPool(idxRows * idxBytes), indexPending(idxPending * idxBytes);
    const std::vector<float> dirtyScores(rows * idxRows, poison);
    const auto ordinary = createCUDADeepSeekV4Kernels();
    ASSERT_NE(ordinary, nullptr);
    // One retained parent per kernel policy, not one executable per live
    // extent. Each parent imports a deferred live grid into a conditional body.
    struct ReplayOwner
    {
        CapturedAttention streamOwner;
        CUDAGraphCapture source{streamOwner.stream, 0};
        CUDAGraphCapture parent{streamOwner.stream, 0};
    };
    std::map<int, std::unique_ptr<ReplayOwner>> retained;
    for (const auto &t : tape)
    {
        SCOPED_TRACE(t.ratio);
        SCOPED_TRACE(t.first);
        auto state = t.seed;
        const auto next = [&] {
            state = (state ^ (state << 13));
            state = (state ^ (state >> 17));
            state = (state ^ (state << 5));
            return static_cast<float>(static_cast<int>(state & 511u) - 255) * 0.00390625f;
        };
        std::vector<float> queries(queryFloats), keys(rows * dim), sinkData(heads);
        std::generate(queries.begin(), queries.end(), next);
        std::generate(keys.begin(), keys.end(), next);
        std::generate(sinkData.begin(), sinkData.end(), next);
        std::vector<std::uint8_t> raw(window * bytes, 0x91), pool(context / 4 * bytes, 0x93), pending(2 * bytes, 0x94);
        std::array<float, dim> channels;
        const auto encode = [&](std::uint8_t *dest) {
            std::generate(channels.begin(), channels.end(), next);
            qat::packKVEntry(format, channels.data(), dest);
        };
        for (int p = std::max(0, t.first - window); p < t.first; ++p)
            encode(raw.data() + (p % window) * bytes);
        std::array<std::int32_t, rows> positions;
        std::iota(positions.begin(), positions.end(), t.first);
        std::vector<std::int32_t> picks(rows * topK, -1);
        const int base = t.ratio ? t.first / t.ratio : 0;
        if (t.ratio)
        {
            for (int b = 0; b < base; ++b) encode(pool.data() + b * bytes);
            for (int i = 0; i < (t.first + rows) / t.ratio - base; ++i) encode(pending.data() + i * bytes);
        }
        if (t.ratio == 4)
            for (int r = 0; r < rows; ++r)
            {
                const int visible = (positions[r] + 1) / t.ratio;
                const int keep = std::min(topK, visible);
                std::iota(picks.begin() + r * topK, picks.begin() + r * topK + keep, 0);
                if (keep) picks[r * topK + keep - 1] = visible - 1;
            }

        constexpr std::uint64_t binding = 0x32d439a2;
        constexpr float weightScale = 0.125f;
        const DeepSeekV4CUDAVerifierIndexer indexer{.rows = rows, .contextLimit = context, .heads = indexHeads,
            .format = idxFormat, .topK = topK, .weightScale = weightScale, .originalFrontier = control.data(),
            .query = indexQuery.data(), .weights = indexWeights.data(), .pool = indexPool.data(), .pendingPool = indexPending.data(),
            .scores = indexScores.data(), .selected = selected.data(), .scoreOffsets = nullptr};
        const DeepSeekV4CUDAVerifierSparseAttention a{
            .rows = rows, .contextLimit = context, .window = window, .heads = heads, .format = format,
            .scale = scale, .rope = rope, .ratio = t.ratio, .topK = t.ratio == 4 ? topK : 0,
            .originalFrontier = control.data(), .query = query.data(), .chunkKV = kv.data(), .sinks = sinks.data(),
            .rawRing = ring.data(), .pendingRaw = pendingRaw.data(),
            .pool = t.ratio ? committedPool.data() : nullptr, .pendingPool = t.ratio ? pendingPool.data() : nullptr,
            .selected = t.ratio == 4 ? selected.data() : nullptr, .output = output.data() + 2,
            .partial = partial.data(), .splitOffsets = schedule.data()};
        auto &graph = retained[t.ratio];
        if (!graph)
        {
            graph = std::make_unique<ReplayOwner>();
            const auto stream = graph->streamOwner.stream;
            EXPECT_THROW(runCUDADeepSeekV4VerifierSparseAttention(a, nullptr), std::invalid_argument);
            EXPECT_THROW(runCUDADeepSeekV4VerifierSparseAttention(a, stream), std::runtime_error);
            ASSERT_TRUE(graph->source.beginCapture());
            runCUDADeepSeekV4VerifierPackRaw({rows, format, kv.data(), pendingRaw.data()}, stream);
            runCUDADeepSeekV4VerifierSparseAttention(a, stream);
            ASSERT_TRUE(graph->source.endCapture());
            const std::array program{DeviceControlledLoopFragment{
                .name = "live sparse verifier replay",
                .capture = &graph->source,
                .execution = DeviceControlledLoopFragmentExecution::IfDeviceWordNonZero,
                .condition_word_device = due.data()}};
            ASSERT_TRUE(graph->parent.buildDeviceControlledTransaction(program));
            ASSERT_TRUE(graph->parent.instantiate());
            ASSERT_EQ(graph->parent.loweredLiveLaunchSiteCount(), 1u);

            const std::array<std::uint32_t, 1> skip{0};
            const std::array<std::int32_t, 1> noRequest{-1};
            due.upload(skip, stream); control.upload(noRequest, stream); output.upload(dirtyOut, stream);
            ASSERT_TRUE(graph->parent.launch());
            std::vector<float> unchanged(dirtyOut.size());
            output.download(unchanged, stream); check(cudaStreamSynchronize(stream));
            EXPECT_EQ(unchanged, dirtyOut);
        }
        const auto stream = graph->streamOwner.stream;
        const std::array<std::uint32_t, 1> execute{1};
        due.upload(execute, stream);
        control.upload(std::span(positions).first(1), stream); serialPositions.upload(positions, stream);
        query.upload(queries, stream); kv.upload(keys, stream); sinks.upload(sinkData, stream);
        ring.upload(raw, stream); serialRing.upload(raw, stream);
        committedPool.upload(pool, stream); serialPool.upload(pool, stream); pendingPool.upload(pending, stream);
        std::vector<std::uint8_t> idxOriginal, idxFresh;
        if (resident && t.ratio == indexRatio)
        {
            // Recreate frozen indexer operands independently of the packed
            // attention KV. The resident and serial indexers see the same keys.
            idxOriginal.assign(idxRows * idxBytes, 0xe2);
            idxFresh.assign(idxPending * idxBytes, 0x9d);
            const auto encodeIndex = [&](std::uint8_t *dest) {
                std::generate(channels.begin(), channels.end(), next);
                qat::packIndexerKey(idxFormat, channels.data(), dest);
            };
            for (int b = 0; b < base; ++b) encodeIndex(idxOriginal.data() + b * idxBytes);
            for (int b = base; b < (t.first + rows) / t.ratio; ++b) encodeIndex(idxFresh.data() + (b - base) * idxBytes);
            std::vector<float> idxQ(rows * indexHeads * dim), idxW(rows * indexHeads);
            std::generate(idxQ.begin(), idxQ.end(), next);
            std::generate(idxW.begin(), idxW.end(), next);
            for (std::size_t b = 0; b < idxQ.size(); b += kFP4BlockSize)
                qat::fakeQuantFP4Block(idxQ.data() + b, kFP4BlockSize);
            indexQuery.upload(idxQ, stream); indexWeights.upload(idxW, stream);
            indexPool.upload(idxOriginal, stream); serialIndexPool.upload(idxOriginal, stream); indexPending.upload(idxFresh, stream);
            indexScores.upload(dirtyScores, stream); serialScores.upload(dirtyScores, stream);
            std::ranges::fill(picks, -177);
            // Host fixture vectors can retire only after the cold upload consumes them.
            check(cudaStreamSynchronize(stream));
            serialSelected.upload(picks, stream);
        }
        else
        {
            serialSelected.upload(picks, stream);
            std::ranges::replace(picks, -1, -177); // Inactive selector slots have no producer on this path.
        }
        selected.upload(picks, stream); partial.upload(dirty, stream);
        output.upload(dirtyOut, stream); serialOutput.upload(dirtyOut, stream);

        // The launched sparse work kernel authenticates physical gridDim
        // against the device-produced offsets before touching any partial.
        ASSERT_TRUE(graph->parent.launch());
        // Diagnostic serial control, never used to execute a grouped leaf.
        // Each live pool completion is visible before that input's attention;
        // the ordinary raw writer publishes only after that input consumes it.
        for (int r = 0; r < rows; ++r)
        {
            if (t.ratio && (positions[r] + 1) % t.ratio == 0)
            {
                const int b = positions[r] / t.ratio;
                check(cudaMemcpyAsync(serialPool.data() + b * bytes, pendingPool.data() + (b - base) * bytes,
                                      bytes, cudaMemcpyDeviceToDevice, stream));
            }
            if (resident && t.ratio == indexRatio && positions[r] + 1 >= indexRatio)
            {
                if ((positions[r] + 1) % indexRatio == 0)
                {
                    const int b = positions[r] / indexRatio;
                    check(cudaMemcpyAsync(serialIndexPool.data() + b * idxBytes, indexPending.data() + (b - base) * idxBytes,
                                          idxBytes, cudaMemcpyDeviceToDevice, stream));
                }
                ordinary->indexerTopK({.extent = {.rows = 1}, .heads = indexHeads, .format = idxFormat,
                    .ratio = indexRatio, .topK = topK, .poolRows = idxRows, .scoreRows = 1, .positions = serialPositions.data() + r,
                    .query = indexQuery.data() + r * indexHeads * dim, .weights = indexWeights.data() + r * indexHeads,
                    .weightScale = weightScale, .pool = serialIndexPool.data(), .scores = serialScores.data() + r * idxRows,
                    .selected = serialSelected.data() + r * topK}, stream);
            }
            const auto access = t.ratio == 4 ? CompressedAccess::Selected :
                t.ratio ? CompressedAccess::All : CompressedAccess::None;
            ordinary->sparseAttention({.extent = {.rows = 1}, .heads = heads, .format = format,
                .window = window, .ratio = t.ratio, .topK = a.topK, .access = access, .scale = scale, .rope = rope,
                .positions = serialPositions.data() + r, .query = query.data() + r * heads * dim, .chunkKV = kv.data() + r * dim,
                .rawRing = serialRing.data(), .pool = t.ratio ? serialPool.data() : nullptr,
                .selected = a.selected ? serialSelected.data() + r * topK : nullptr, .sinks = sinks.data(),
                .output = serialOutput.data() + 2 + r * heads * dim, .partial = serialPartial.data(), .keyChunks = chunks}, stream);
            ordinary->rawStore({.extent = {.rows = 1}, .format = format, .window = window,
                .positions = serialPositions.data() + r, .kv = kv.data() + r * dim, .ring = serialRing.data()}, stream);
        }
        std::array<std::int32_t, rows + 1> observedSchedule;
        std::vector<float> actual(dirtyOut.size()), expectedOut(dirtyOut.size()), workRead(floats);
        std::vector<std::uint8_t> rawRead(raw.size()), poolRead(pool.size()), pendingRead(pending.size());
        schedule.download(observedSchedule, stream);
        output.download(actual, stream); serialOutput.download(expectedOut, stream); partial.download(workRead, stream);
        ring.download(rawRead, stream); committedPool.download(poolRead, stream); pendingPool.download(pendingRead, stream);
        std::vector<float> indexed, expectedIndexed;
        std::vector<std::int32_t> ids, expectedIds;
        std::vector<std::uint8_t> indexRead, indexFreshRead;
        if (resident && t.ratio == indexRatio)
        {
            indexed.resize(rows * idxRows); expectedIndexed.resize(rows * idxRows);
            ids.resize(rows * topK); expectedIds.resize(rows * topK);
            indexRead.resize(idxOriginal.size()); indexFreshRead.resize(idxFresh.size());
            indexScores.download(indexed, stream); serialScores.download(expectedIndexed, stream);
            selected.download(ids, stream); serialSelected.download(expectedIds, stream);
            indexPool.download(indexRead, stream); indexPending.download(indexFreshRead, stream);
        }
        check(cudaStreamSynchronize(stream));
        EXPECT_TRUE(std::ranges::equal(observedSchedule, std::span(t.offsets).first(rows + 1)));
        if (resident && t.ratio == indexRatio)
        {
            EXPECT_EQ(std::memcmp(indexed.data(), expectedIndexed.data(), indexed.size() * sizeof(float)), 0);
            for (int r = 0; r < rows; ++r)
                for (int k = 0; k < topK; ++k)
                {
                    const auto i = r * topK + k;
                    EXPECT_EQ(ids[i], k < std::min(topK, (positions[r] + 1) / indexRatio) ? expectedIds[i] : -177);
                }
            EXPECT_EQ(indexRead, idxOriginal);
            EXPECT_EQ(indexFreshRead, idxFresh);
        }
        EXPECT_TRUE(std::ranges::all_of(actual, [](float x) { return std::isfinite(x); }));
        EXPECT_EQ(std::memcmp(actual.data(), expectedOut.data(), actual.size() * sizeof(float)), 0);
        EXPECT_EQ(actual.front(), poison); EXPECT_EQ(actual.back(), poison);
        EXPECT_EQ(rawRead, raw); EXPECT_EQ(poolRead, pool); EXPECT_EQ(pendingRead, pending);
        for (int r = 0; r < rows; ++r)
            for (int g = 0; g < groups; ++g)
                for (int c = t.offsets[r + 1] - t.offsets[r]; c < chunks; ++c)
                {
                    const auto untouched = std::span(workRead).subspan(((r * groups + g) * chunks + c) * region, region);
                    EXPECT_TRUE(std::ranges::all_of(untouched, [](float x) { return x == poison; }));
                }
    }
}

/** @test The explicitly exposed diagnostic path preserves the original arithmetic and guards. */
TEST(CUDADeepSeekV4VerifierSparseReplay, RawWrapAndCompressedCompletionMatchSerial)
{
    replayVerifierSparseAttention<VerifierSparseReplayPath::Standalone, 5>();
}

} // namespace llaminar2::test
