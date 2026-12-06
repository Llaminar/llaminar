/**
 * @file Test__CUDADeepSeekV4VerifierCompressor.cpp
 * @brief Replay original carry through the retained compressor and its singleton native oracle.
 */
#include "backends/cuda/CUDAGraphCapture.h"
#include "kernels/deepseek4/DeepSeekV4VerifierCompressor.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>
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

/** @brief Own the exact fixture stream independently of graph lifetime. */
struct ReplayStream
{
    ReplayStream() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~ReplayStream() { (void)cudaStreamDestroy(stream); }
    ReplayStream(const ReplayStream &) = delete;
    ReplayStream &operator=(const ReplayStream &) = delete;
    cudaStream_t stream = nullptr;
};
}

/** @test Native tentative CSA, HCA, and indexer records are byte-exact to serial pool/carry writes. */
TEST(CUDADeepSeekV4VerifierCompressorReplay, LiveCompletedRecordsAndNoDurableMutation)
{
    using namespace deepseek4;
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    int ordinal = -1;
    ASSERT_GT(devices, 0);
    check(cudaGetDevice(&ordinal));
    const auto ordinary = createCUDADeepSeekV4Kernels();
    ASSERT_NE(ordinary, nullptr);
    constexpr int rows = 5, context = 512, rotary = 64;
    constexpr float eps = 1e-6f;
    const auto rope = RopePolicy::make(rotary, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    struct Record { int first, completed; std::uint32_t seed; };
    static constexpr std::array csa{
        Record{3, 2, 0x7d847199}, Record{8, 1, 0x0dc34263}, Record{7, 2, 0x380cbb39},
        Record{0, 1, 0x63ac28c7}, Record{11, 2, 0x830dc472}};
    static constexpr std::array hca{
        Record{123, 1, 0x9c48487a}, Record{128, 0, 0xd93e0a20}, Record{255, 1, 0x015c285f},
        Record{0, 0, 0x64d63fba}, Record{254, 1, 0xa59c37cb}};
    for (const auto geometry : {CompressorGeometry{4, 512, context / 4, CompressedStream::Attention, rotary},
            CompressorGeometry{4, 128, context / 4, CompressedStream::Indexer, 0},
            CompressorGeometry{128, 512, context / 128, CompressedStream::Attention, rotary}})
    {
        SCOPED_TRACE(geometry.ratio);
        SCOPED_TRACE(static_cast<int>(geometry.stream));
        const int pitch = geometry.projectionWidth(), carry = geometry.stateRows(), ratio = geometry.ratio;
        const auto bytes = static_cast<std::size_t>(geometry.entryBytes());
        const auto pendingCapacity = 1 + (rows - 1) / ratio;
        DeviceArray<std::int32_t> positions(rows);
        DeviceArray<float> kv(rows * pitch), score(rows * pitch), pendingScore(rows * pitch), ape(ratio * pitch), gain(geometry.headDim),
            mainKV(carry * pitch), mainScore(carry * pitch), serialKV(carry * pitch), serialScore(carry * pitch);
        DeviceArray<std::uint8_t> pending((pendingCapacity + 2) * bytes), serialPool(geometry.poolRows * bytes);
        ReplayStream streamOwner;
        const auto stream = streamOwner.stream;
        CUDAGraphCapture graph(stream, ordinal);
        const DeepSeekV4CUDAVerifierCompressor grouped{
            .rows = rows, .contextLimit = context, .geometry = geometry, .originalFrontier = positions.data(),
            .kv = kv.data(), .score = pendingScore.data(), .ape = ape.data(), .stateKV = mainKV.data(),
            .stateScore = mainScore.data(), .gain = gain.data(), .eps = eps, .rope = rope, .pool = pending.data() + bytes};
        EXPECT_THROW(runCUDADeepSeekV4VerifierCompressor(grouped, nullptr), std::invalid_argument);
        ASSERT_TRUE(graph.beginCapture());
        runCUDADeepSeekV4VerifierCompressor(grouped, stream);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), 1u);
        for (const auto &record : ratio == 4 ? csa : hca)
        {
            SCOPED_TRACE(record.first);
            auto state = record.seed;
            const auto next = [&] {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                return static_cast<float>(static_cast<int>(state & 1023u) - 511) * 0.001953125f;
            };
            std::vector<float> keyData(rows * pitch), scoreData(rows * pitch), apeData(ratio * pitch), gainData(geometry.headDim),
                priorKV(carry * pitch), priorScore(carry * pitch);
            for (auto *data : {&keyData, &scoreData, &apeData, &gainData, &priorKV, &priorScore})
                std::generate(data->begin(), data->end(), next);
            for (auto &v : gainData) v += 2.0f;
            const std::vector<std::uint8_t> dirty((pendingCapacity + 2) * bytes, 0x7e);
            const std::vector<std::uint8_t> priorPool(geometry.poolRows * bytes, 0x69);
            std::array<std::int32_t, rows> pos;
            std::iota(pos.begin(), pos.end(), record.first);
            positions.upload(pos, stream); kv.upload(keyData, stream); score.upload(scoreData, stream);
            pendingScore.upload(scoreData, stream); ape.upload(apeData, stream); gain.upload(gainData, stream);
            mainKV.upload(priorKV, stream); mainScore.upload(priorScore, stream);
            serialKV.upload(priorKV, stream); serialScore.upload(priorScore, stream);
            pending.upload(dirty, stream); serialPool.upload(priorPool, stream);
            // The work node rejects even one submitted block when the live
            // pool count is zero. Alternating these cases reuses one executable.
            ASSERT_TRUE(graph.launch());
            for (int r = 0; r < rows; ++r)
            {
                ordinary->compressorPool({.extent = {.rows = 1}, .geometry = geometry, .positions = positions.data() + r,
                    .kv = kv.data() + r * pitch, .score = score.data() + r * pitch, .ape = ape.data(),
                    .stateKV = serialKV.data(), .stateScore = serialScore.data(), .gain = gain.data(), .eps = eps,
                    .rope = rope, .pool = serialPool.data()}, stream);
                ordinary->compressorStore({.extent = {.rows = 1}, .geometry = geometry, .positions = positions.data() + r,
                    .kv = kv.data() + r * pitch, .score = score.data() + r * pitch, .ape = ape.data(),
                    .stateKV = serialKV.data(), .stateScore = serialScore.data()}, stream);
            }
            std::vector<float> afterKV(priorKV.size()), afterScore(priorScore.size()), controlKV(priorKV.size()),
                controlScore(priorScore.size()), trialScore(scoreData.size()), trialKV(keyData.size());
            std::vector<std::uint8_t> actual(dirty.size()), controlPool(priorPool.size());
            mainKV.download(afterKV, stream); mainScore.download(afterScore, stream);
            pendingScore.download(trialScore, stream); kv.download(trialKV, stream);
            serialKV.download(controlKV, stream); serialScore.download(controlScore, stream);
            pending.download(actual, stream); serialPool.download(controlPool, stream);
            check(cudaStreamSynchronize(stream));
            EXPECT_EQ(afterKV, priorKV); EXPECT_EQ(afterScore, priorScore);
            EXPECT_EQ(trialKV, keyData); // Tentative KV is already its original publication, not copied.
            for (int r = 0; r < rows; ++r)
            {
                const auto p = (pos[r] % carry) * pitch;
                // With CSA the tape has <2*ratio live rows, so all remain visible.
                EXPECT_EQ(std::memcmp(controlKV.data() + p, keyData.data() + r * pitch, pitch * sizeof(float)), 0);
                EXPECT_EQ(std::memcmp(controlScore.data() + p, trialScore.data() + r * pitch, pitch * sizeof(float)), 0);
            }
            auto expected = dirty;
            std::copy_n(controlPool.data() + record.first / ratio * bytes, record.completed * bytes, expected.data() + bytes);
            EXPECT_EQ(actual, expected);
        }
    }
}

} // namespace llaminar2::test
