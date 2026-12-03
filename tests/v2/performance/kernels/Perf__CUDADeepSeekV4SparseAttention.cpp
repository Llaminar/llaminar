/**
 * @file Perf__CUDADeepSeekV4SparseAttention.cpp
 * @brief Throughput of the CUDA DeepSeek-V4 compressed sparse attention at release geometry.
 *
 * Every CSA query row attends its raw window (128 keys, chunk kv or the packed
 * ring) plus the indexer's top 512 compressed blocks with 64 query heads of
 * width 512 sharing one MQA key set. This harness times the production
 * `sparseAttention` launch for one 512-row prefill chunk and one decode row at
 * the end of 32K, 256K and 1M contexts. Selected ids are spread over the whole
 * visible pool so the record reads see the context's cache footprint. It
 * reports milliseconds per call and head-key pairs per second; it asserts
 * nothing about speed. Profile one geometry per ncu/nsys launch with
 * --gtest_filter and LLAMINAR_DSV4_ATTENTION_PERF_CONTEXT.
 */
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4KVFormat.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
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

constexpr int kHeads = 64, kDim = 512, kRope = 64, kWindow = 128, kTopK = 512, kRatio = 4;

/** @brief Release-geometry sparse-attention inputs for one context and row count, resident on the device. */
struct AttentionFixture
{
    int rows = 0, context = 0, poolRows = 0;
    void *buffers[9] = {};
    std::size_t partial_ = 0;
    SparseAttentionArgs args{};

    AttentionFixture(int rowCount, int contextTokens) : rows(rowCount), context(contextTokens), poolRows(contextTokens / kRatio)
    {
        const PackedKVEntryFormat format{kDim, kRope};
        std::mt19937 rng(91);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        // 4,096 distinct packed records tiled over the pool; the window ring holds 128 more.
        std::vector<std::uint8_t> unique(static_cast<std::size_t>(4096) * format.entryBytes());
        std::vector<float> value(kDim);
        for (int b = 0; b < 4096; ++b)
        {
            for (auto &x : value) x = normal(rng);
            qat::packKVEntry(format, value.data(), &unique[static_cast<std::size_t>(b) * format.entryBytes()]);
        }
        std::vector<std::uint8_t> pool(static_cast<std::size_t>(poolRows) * format.entryBytes());
        for (std::size_t i = 0; i < pool.size(); ++i) pool[i] = unique[i % unique.size()];
        std::vector<std::uint8_t> ring(unique.begin(), unique.begin() + static_cast<std::ptrdiff_t>(kWindow) * format.entryBytes());
        std::vector<float> query(static_cast<std::size_t>(rows) * kHeads * kDim);
        for (auto &x : query) x = normal(rng);
        std::vector<float> kv(static_cast<std::size_t>(rows) * kDim);
        for (auto &x : kv) x = normal(rng);
        for (int r = 0; r < rows; ++r) qat::apply(ActivationQuant::FP8NopeBF16Rope, &kv[static_cast<std::size_t>(r) * kDim], kDim, kRope);
        // The chunk ends at the context capacity; each row selects 512 distinct
        // blocks spread uniformly over its visible pool.
        std::vector<std::int32_t> positions(rows);
        std::vector<std::int32_t> selected(static_cast<std::size_t>(rows) * kTopK);
        for (int r = 0; r < rows; ++r)
        {
            positions[r] = contextTokens - rows + r;
            const int visible = (positions[r] + 1) / kRatio;
            for (int i = 0; i < kTopK; ++i)
                selected[static_cast<std::size_t>(r) * kTopK + i] =
                    static_cast<std::int32_t>((static_cast<long long>(i) * visible) / kTopK + r % std::max(1, visible / kTopK));
        }
        std::vector<float> sinks(kHeads, 0.25f);

        // Split decode: the CUDA dispatcher splits when keyChunks > 1, so the
        // fixture reserves the admitted partial buffer (groups x chunks x
        // 16 heads x (2 + headDim)) when the environment requests it.
        constexpr int kHeadTile = 16;
        const int chunks = std::getenv("LLAMINAR_DSV4_ATTENTION_SPLIT") ? kDeepSeekV4SparseAttentionChunks : 1;
        const int groups = (kHeads + kHeadTile - 1) / kHeadTile;
        partial_ = static_cast<std::size_t>(rows) * groups * chunks * 16 * (2 + kDim);
        const std::size_t sizes[9] = {positions.size() * 4, query.size() * 4, kv.size() * 4, ring.size(), pool.size(),
                                      selected.size() * 4, sinks.size() * 4, query.size() * 4,
                                      partial_ * 4};
        const void *sources[7] = {positions.data(), query.data(), kv.data(), ring.data(), pool.data(), selected.data(),
                                  sinks.data()};
        for (int i = 0; i < 9; ++i)
        {
            if (cudaMalloc(&buffers[i], sizes[i]) != cudaSuccess) return;
            if (i < 7 && cudaMemcpy(buffers[i], sources[i], sizes[i], cudaMemcpyHostToDevice) != cudaSuccess) return;
        }
        args = SparseAttentionArgs{{rows, nullptr}, kHeads, format, kWindow, kRatio, kTopK, CompressedAccess::Selected,
                                   1.0f / std::sqrt(static_cast<float>(kDim)),
                                   RopePolicy::make(kRope, 10000.0f, 0, 1.0f, 32.0f, 1.0f),
                                   static_cast<const std::int32_t *>(buffers[0]), static_cast<const float *>(buffers[1]),
                                   static_cast<const float *>(buffers[2]), static_cast<const std::uint8_t *>(buffers[3]),
                                   static_cast<const std::uint8_t *>(buffers[4]),
                                   static_cast<const std::int32_t *>(buffers[5]), static_cast<const float *>(buffers[6]),
                                   static_cast<float *>(buffers[7]), static_cast<float *>(buffers[8]), chunks};
    }
    ~AttentionFixture()
    {
        for (auto *b : buffers)
            if (b) cudaFree(b);
    }
    bool ready() const { return buffers[7] != nullptr; }
    /** @return (head, key) pairs all rows attend: the raw window plus the selected blocks. */
    double headKeyPairs() const { return static_cast<double>(rows) * kHeads * (kWindow + kTopK); }
};

class DeepSeekV4SparseAttentionPerf : public ::testing::TestWithParam<std::pair<int, int>>
{
};

TEST_P(DeepSeekV4SparseAttentionPerf, ReleaseGeometry)
{
    const auto [rows, context] = GetParam();
    if (const char *only = std::getenv("LLAMINAR_DSV4_ATTENTION_PERF_CONTEXT"); only && std::atoi(only) != context)
        GTEST_SKIP() << "geometry not selected for this profiler launch";
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0)
        GTEST_FAIL() << "CUDA performance harness requires a CUDA device";
    AttentionFixture fixture(rows, context);
    ASSERT_TRUE(fixture.ready()) << "device allocation failed";
    cudaStream_t stream{};
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto kernels = createCUDADeepSeekV4Kernels();
    kernels->sparseAttention(fixture.args, stream); // warm-up
    CUDA_OK(cudaStreamSynchronize(stream));
    cudaEvent_t start{}, stop{};
    CUDA_OK(cudaEventCreate(&start));
    CUDA_OK(cudaEventCreate(&stop));
    const int iterations = rows == 1 ? 200 : 10;
    CUDA_OK(cudaEventRecord(start, stream));
    for (int i = 0; i < iterations; ++i) kernels->sparseAttention(fixture.args, stream);
    CUDA_OK(cudaEventRecord(stop, stream));
    CUDA_OK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
    const double perCall = ms / iterations;
    std::printf("[DSV4SparseAttentionPerf] rows=%d context=%d pool=%d heads=%d dim=%d window=%d topK=%d "
                "ms_per_call=%.3f Gheadkeys_per_s=%.2f\n",
                rows, context, fixture.poolRows, kHeads, kDim, kWindow, kTopK, perCall,
                fixture.headKeyPairs() / (perCall * 1e-3) / 1e9);
    CUDA_OK(cudaEventDestroy(start));
    CUDA_OK(cudaEventDestroy(stop));
    CUDA_OK(cudaStreamDestroy(stream));
}

INSTANTIATE_TEST_SUITE_P(Geometries, DeepSeekV4SparseAttentionPerf,
                         ::testing::Values(std::pair{512, 32768}, std::pair{1, 32768}, std::pair{512, 262144},
                                           std::pair{1, 262144}, std::pair{512, 1048576}, std::pair{1, 1048576}),
                         [](const auto &info) {
                             return "Rows" + std::to_string(info.param.first) + "Context" +
                                    std::to_string(info.param.second);
                         });
} // namespace
