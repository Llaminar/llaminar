/**
 * @file Perf__CUDADeepSeekV4Indexer.cpp
 * @brief Throughput of the CUDA DeepSeek-V4 lightning-indexer top-k at release geometry.
 *
 * Each prefill row of a CSA layer scores every visible compressed block
 * (64 heads x 128 dims, FP4 QAT keys) and selects the top 512, so indexer work
 * grows with the square of the context. This harness times the production
 * `indexerTopK` launch sequence, using the production score-scratch bound
 * (`deepSeekV4IndexerScoreRows`), for one 512-row prefill chunk and one decode
 * row at the end of 32K, 256K and 1M contexts. It reports milliseconds per
 * call and scored head-dimension products per second; it asserts nothing about
 * speed. Profile one geometry per ncu/nsys launch with --gtest_filter and
 * LLAMINAR_DSV4_INDEXER_PERF_POOL to separate the score and select kernels.
 */
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4KVFormat.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::deepseek4;

namespace
{
#define CUDA_OK(expr) ASSERT_EQ((expr), cudaSuccess) << #expr

constexpr int kHeads = 64, kDim = 128, kTopK = 512, kRatio = 4;

/** @brief Release-geometry inputs for one context and row count, resident on the device. */
struct IndexerFixture
{
    int rows = 0, poolRows = 0, scoreRows = 0;
    void *buffers[6] = {};
    IndexerTopKArgs args{};

    IndexerFixture(int rowCount, int contextTokens)
        : rows(rowCount), poolRows(contextTokens / kRatio),
          scoreRows(deepSeekV4IndexerScoreRows(rowCount, contextTokens))
    {
        const PackedIndexerKeyFormat format{kDim};
        std::mt19937 rng(71);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        // 4,096 distinct packed keys tiled over the pool; scoring cost does not depend on repetition.
        std::vector<std::uint8_t> unique(static_cast<std::size_t>(4096) * format.entryBytes());
        std::vector<float> key(kDim);
        for (int b = 0; b < 4096; ++b)
        {
            for (auto &x : key) x = normal(rng);
            qat::hadamard(key.data(), kDim);
            qat::packIndexerKey(format, key.data(), &unique[static_cast<std::size_t>(b) * format.entryBytes()]);
        }
        std::vector<std::uint8_t> pool(static_cast<std::size_t>(poolRows) * format.entryBytes());
        for (std::size_t i = 0; i < pool.size(); ++i) pool[i] = unique[i % unique.size()];
        std::vector<float> query(static_cast<std::size_t>(rows) * kHeads * kDim);
        for (auto &x : query) x = normal(rng);
        for (int t = 0; t < rows * kHeads; ++t)
            qat::apply(ActivationQuant::HadamardFP4, &query[static_cast<std::size_t>(t) * kDim], kDim, 0);
        std::vector<float> weights(static_cast<std::size_t>(rows) * kHeads);
        for (auto &x : weights) x = normal(rng);
        // The chunk ends at the context capacity: the last row sees the whole pool.
        std::vector<std::int32_t> positions(rows);
        for (int r = 0; r < rows; ++r) positions[r] = contextTokens - rows + r;

        const std::size_t sizes[6] = {positions.size() * 4, query.size() * 4, weights.size() * 4, pool.size(),
                                      static_cast<std::size_t>(scoreRows) * poolRows * 4,
                                      static_cast<std::size_t>(rows) * kTopK * 4};
        const void *sources[4] = {positions.data(), query.data(), weights.data(), pool.data()};
        for (int i = 0; i < 6; ++i)
        {
            if (cudaMalloc(&buffers[i], sizes[i]) != cudaSuccess) return;
            if (i < 4 && cudaMemcpy(buffers[i], sources[i], sizes[i], cudaMemcpyHostToDevice) != cudaSuccess) return;
        }
        args = IndexerTopKArgs{{rows, nullptr}, kHeads, format, kRatio, kTopK, poolRows, scoreRows,
                               static_cast<const std::int32_t *>(buffers[0]), static_cast<const float *>(buffers[1]),
                               static_cast<const float *>(buffers[2]), 1.0f / std::sqrt(float(kDim * kHeads)),
                               static_cast<const std::uint8_t *>(buffers[3]), static_cast<float *>(buffers[4]),
                               static_cast<std::int32_t *>(buffers[5])};
    }
    ~IndexerFixture()
    {
        for (auto *b : buffers)
            if (b) cudaFree(b);
    }
    bool ready() const { return buffers[5] != nullptr; }
    /** @return Head-dimension products the score kernels evaluate for all rows. */
    double scoredProducts() const
    {
        double blocks = 0;
        for (int r = 0; r < rows; ++r) blocks += (static_cast<double>(poolRows) * kRatio - rows + r + 1) / kRatio;
        return blocks * kHeads * kDim;
    }
};

class DeepSeekV4IndexerPerf : public ::testing::TestWithParam<std::pair<int, int>>
{
};

TEST_P(DeepSeekV4IndexerPerf, ReleaseGeometry)
{
    const auto [rows, context] = GetParam();
    if (const char *only = std::getenv("LLAMINAR_DSV4_INDEXER_PERF_POOL"); only && std::atoi(only) != context / kRatio)
        GTEST_SKIP() << "geometry not selected for this profiler launch";
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_FAIL() << "CUDA performance harness requires a CUDA device";
    IndexerFixture fixture(rows, context);
    ASSERT_TRUE(fixture.ready()) << "device allocation failed";
    cudaStream_t stream{};
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto kernels = createCUDADeepSeekV4Kernels();
    kernels->indexerTopK(fixture.args, stream); // warm-up
    CUDA_OK(cudaStreamSynchronize(stream));
    cudaEvent_t start{}, stop{};
    CUDA_OK(cudaEventCreate(&start));
    CUDA_OK(cudaEventCreate(&stop));
    const int iterations = rows == 1 ? 50 : 5;
    CUDA_OK(cudaEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) kernels->indexerTopK(fixture.args, stream);
    CUDA_OK(cudaEventRecord(stop, stream));
    CUDA_OK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
    const double perCall = ms / iterations;
    std::printf("[DSV4IndexerPerf] rows=%d context=%d pool=%d scoreRows=%d passes=%d ms_per_call=%.3f "
                "Gproducts_per_s=%.1f\n",
                rows, context, fixture.poolRows, fixture.scoreRows,
                (rows + fixture.scoreRows - 1) / fixture.scoreRows, perCall,
                fixture.scoredProducts() / (perCall * 1e-3) / 1e9);
    CUDA_OK(cudaEventDestroy(start));
    CUDA_OK(cudaEventDestroy(stop));
    CUDA_OK(cudaStreamDestroy(stream));
}

INSTANTIATE_TEST_SUITE_P(Geometries, DeepSeekV4IndexerPerf,
                         ::testing::Values(std::pair{512, 32768}, std::pair{1, 32768}, std::pair{512, 262144},
                                           std::pair{1, 262144}, std::pair{512, 1048576}, std::pair{1, 1048576}),
                         [](const auto &info) {
                             return "Rows" + std::to_string(info.param.first) + "Context" +
                                    std::to_string(info.param.second);
                         });
} // namespace
