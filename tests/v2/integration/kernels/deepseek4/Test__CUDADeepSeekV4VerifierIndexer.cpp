/**
 * @file Test__CUDADeepSeekV4VerifierIndexer.cpp
 * @brief Replay grouped CUDA Lightning Indexer work against independent M=1 state.
 *
 * The tape fixes exact input seeds, original geometry, initial frontier, and
 * logical score-tile offsets. The serial control modifies only its own pool
 * and uses the ordinary target indexer. Work/readback belongs to a test stream.
 */
#include "backends/cuda/CUDAGraphCapture.h"
#include "kernels/deepseek4/DeepSeekV4VerifierIndexer.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace llaminar2::test
{
namespace
{
/** @brief Keep native submission and asynchronous device failures fatal in the replay. */
void check(cudaError_t status)
{
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

/** @brief Exclusive diagnostic stream kept alive through destruction of every graph. */
class ReplayStream
{
public:
    /** @brief Reserve the fixture stream outside capture. */
    ReplayStream() { check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking)); }
    ~ReplayStream() { (void)cudaStreamDestroy(stream_); }
    ReplayStream(const ReplayStream &) = delete;
    ReplayStream &operator=(const ReplayStream &) = delete;
    /** @return The original non-default stream, not ambient CUDA state. */
    cudaStream_t get() const noexcept { return stream_; }
private:
    cudaStream_t stream_ = nullptr;
};

/** @brief Exact-sized CUDA storage for test operands, never allocated during capture. */
template <class T> class Array
{
public:
    /** @brief Bind immutable capacity for the entire replay family. */
    explicit Array(std::size_t n) : n_(n) { check(cudaMalloc(&p_, n * sizeof(T))); }
    ~Array() { (void)cudaFree(p_); }
    Array(const Array &) = delete;
    Array &operator=(const Array &) = delete;
    /** @return Original stable device address. */
    T *get() const noexcept { return p_; }
    /** @brief Publish the complete recorded fixture bytes on its original stream. */
    void upload(std::span<const T> data, cudaStream_t stream) const
    {
        if (data.size() != n_) throw std::invalid_argument("incorrect CUDA indexer replay upload shape");
        check(cudaMemcpyAsync(p_, data.data(), data.size_bytes(), cudaMemcpyHostToDevice, stream));
    }
    /** @brief Read terminal diagnostic bytes; the fixture joins the stream. */
    void read(std::span<T> data, cudaStream_t stream) const
    {
        if (data.size() != n_) throw std::invalid_argument("incorrect CUDA indexer replay read shape");
        check(cudaMemcpyAsync(data.data(), p_, data.size_bytes(), cudaMemcpyDeviceToHost, stream));
    }
private:
    std::size_t n_;
    T *p_ = nullptr;
};
} // namespace

/** @test Exact native scores, ties and indexer visibility over a growing and shrinking retained graph. */
TEST(CUDADeepSeekV4VerifierIndexerReplay, ExactTilesAndStableSelectionOverOriginalAndPendingKeys)
{
    using namespace deepseek4;
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    ASSERT_GT(devices, 0);
    check(cudaSetDevice(0));
    constexpr int heads = 17, dim = 128, context = 2048, poolRows = context / 4, topK = 127;
    constexpr PackedIndexerKeyFormat format{dim};
    constexpr auto bytes = static_cast<std::size_t>(format.entryBytes());
    constexpr float scale = 0.125f, dirtyFloat = -9973.5f;
    constexpr std::int32_t dirtyID = -719;
    struct Record { int rows, first; bool ties; std::uint32_t seed; std::array<int, 6> offsets; };
    static constexpr std::array tape{
        Record{5, 1200, true, 0x7d9106ae, {0, 2, 4, 6, 8, 10}},
        Record{5, 0, false, 0x91e98c75, {0, 0, 0, 0, 1, 2}},
        Record{5, 1024, false, 0x62ac778b, {0, 1, 2, 3, 5, 7}},
        Record{5, 3, false, 0x399a2ceb, {0, 1, 2, 3, 4, 5}},
        Record{5, 1200, false, 0xf1ed4e67, {0, 2, 4, 6, 8, 10}},
        Record{2, 3, false, 0xa401cc32, {0, 1, 2}},
        Record{2, 0, false, 0xc36a4c80, {0, 0, 0}},
        Record{2, 1023, true, 0x62cccdd9, {0, 1, 2}},
    };
    const auto ordinary = createCUDADeepSeekV4Kernels();
    ASSERT_NE(ordinary, nullptr);
    for (const int width : {5, 2})
    {
        SCOPED_TRACE(width);
        const auto scoreFloats = quoteCUDADeepSeekV4VerifierIndexerScoreFloats(width, context);
        ASSERT_EQ(scoreFloats, static_cast<std::size_t>(width) * poolRows);
        const int pendingRows = 1 + (width - 1) / 4;
        Array<std::int32_t> positions(width), selected(width * topK), serialSelected(width * topK), offsets(width + 1);
        Array<float> q(width * heads * dim), w(width * heads), scores(scoreFloats), serialScores(scoreFloats);
        Array<std::uint8_t> pool(poolRows * bytes), serialPool(poolRows * bytes), pending(pendingRows * bytes);
        const DeepSeekV4CUDAVerifierIndexer grouped{
            .rows = width, .contextLimit = context, .heads = heads, .format = format, .topK = topK, .weightScale = scale,
            .originalFrontier = positions.get(), .query = q.get(), .weights = w.get(), .pool = pool.get(), .pendingPool = pending.get(),
            .scores = scores.get(), .selected = selected.get(), .scoreOffsets = offsets.get()};
        ReplayStream owner;
        const auto stream = owner.get();
        CUDAGraphCapture graph(stream, 0);
        EXPECT_THROW(runCUDADeepSeekV4VerifierIndexer(grouped, nullptr), std::invalid_argument);
        ASSERT_TRUE(graph.beginCapture());
        runCUDADeepSeekV4VerifierIndexer(grouped, stream);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), 2u);
        const std::vector<std::int32_t> dirtySelected(width * topK, dirtyID);
        const std::vector<float> dirtyScores(scoreFloats, dirtyFloat);
        for (const auto &record : tape)
        {
            if (record.rows != width) continue;
            SCOPED_TRACE(record.first);
            auto seed = record.seed;
            const auto next = [&] {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                return (static_cast<int>(seed & 511u) - 255) * 0.0078125f;
            };
            std::vector<std::uint8_t> original(poolRows * bytes, 0x8c), fresh(pendingRows * bytes, 0x9d);
            const auto pack = [&](std::uint8_t *entry) {
                std::array<float, dim> sample;
                std::generate(sample.begin(), sample.end(), next);
                qat::packIndexerKey(format, sample.data(), entry);
            };
            const int base = record.first / 4;
            for (int b = 0; b < base; ++b) pack(original.data() + b * bytes);
            for (int b = base; b < (record.first + width) / 4; ++b) pack(fresh.data() + (b - base) * bytes);
            std::vector<float> qHost(width * heads * dim), wHost(width * heads, 0.0f);
            std::generate(qHost.begin(), qHost.end(), next);
            for (std::size_t j = 0; j < qHost.size(); j += kFP4BlockSize)
                qat::fakeQuantFP4Block(qHost.data() + j, kFP4BlockSize);
            if (!record.ties) std::generate(wHost.begin(), wHost.end(), next);
            std::vector<std::int32_t> pos(width);
            std::iota(pos.begin(), pos.end(), record.first);
            positions.upload(pos, stream); q.upload(qHost, stream); w.upload(wHost, stream);
            pool.upload(original, stream); serialPool.upload(original, stream); pending.upload(fresh, stream);
            scores.upload(dirtyScores, stream); serialScores.upload(dirtyScores, stream);
            selected.upload(dirtySelected, stream); serialSelected.upload(dirtySelected, stream);
            ASSERT_TRUE(graph.launch());
            // No bound exceeds its live ordinary serial visibility. The
            // test's D2D writes emulate each newly completed compressor record.
            for (int r = 0; r < width; ++r)
            {
                if ((pos[r] + 1) % 4 == 0)
                {
                    const int b = pos[r] / 4;
                    check(cudaMemcpyAsync(serialPool.get() + b * bytes, pending.get() + (b - base) * bytes,
                                          bytes, cudaMemcpyDeviceToDevice, stream));
                }
                ordinary->indexerTopK({.extent = {.rows = 1}, .heads = heads, .format = format, .ratio = 4, .topK = topK,
                    .poolRows = poolRows, .scoreRows = 1, .positions = positions.get() + r,
                    .query = q.get() + r * heads * dim, .weights = w.get() + r * heads, .weightScale = scale, .pool = serialPool.get(),
                    .scores = serialScores.get() + r * poolRows, .selected = serialSelected.get() + r * topK}, stream);
            }
            std::vector<float> actualScores(scoreFloats), expectedScores(scoreFloats);
            std::vector<std::int32_t> actualIDs(width * topK), expectedIDs(actualIDs.size()), actualOffsets(width + 1);
            std::vector<std::uint8_t> afterPool(original.size()), afterPending(fresh.size());
            scores.read(actualScores, stream); serialScores.read(expectedScores, stream);
            selected.read(actualIDs, stream); serialSelected.read(expectedIDs, stream); offsets.read(actualOffsets, stream);
            pool.read(afterPool, stream); pending.read(afterPending, stream);
            check(cudaStreamSynchronize(stream));
            EXPECT_EQ(std::memcmp(actualScores.data(), expectedScores.data(), scoreFloats * sizeof(float)), 0);
            EXPECT_TRUE(std::ranges::equal(actualOffsets, std::span(record.offsets).first(width + 1)));
            EXPECT_EQ(afterPool, original); EXPECT_EQ(afterPending, fresh);
            for (int r = 0; r < width; ++r)
                for (int k = 0; k < topK; ++k)
                {
                    const auto i = r * topK + k;
                    if (k >= std::min(topK, (pos[r] + 1) / 4))
                        EXPECT_EQ(actualIDs[i], dirtyID);
                    else
                    {
                        EXPECT_EQ(actualIDs[i], expectedIDs[i]);
                        if (record.ties) EXPECT_EQ(actualIDs[i], k);
                    }
                }
        }
    }
}
} // namespace llaminar2::test
