/**
 * @file Test__CUDADeepSeekV4DSparkBlockAttentionReplay.cpp
 * @brief Verify the native CUDA tensor-core proposal attention on one retained graph.
 *
 * Exact device pointers and stream identity are fixed at capture. Inputs move
 * from a wrapped ring through partial/poisoned records and back without
 * recapture. The recorder's conventional CPU softmax is an independent
 * numerical oracle, not the source of the launch parameters.
 */
#include "DeepSeekV4DSparkBlockAttentionReplay.generated.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <array>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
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

/** @return Decode every byte of the recorded ring without replacing invalid or inactive payloads. */
std::vector<std::uint8_t> decode(std::string_view input, std::size_t size)
{
    if (input.size() != 2 * size) throw std::invalid_argument("invalid recorded ring extent");
    std::vector<std::uint8_t> output(size);
    for (std::size_t i = 0; i < size; ++i)
    {
        unsigned code = 0;
        const char *begin = input.data() + 2 * i;
        const auto [p, ec] = std::from_chars(begin, begin + 2, code, 16);
        if (p != begin + 2 || ec != std::errc{}) throw std::invalid_argument("invalid recorded byte");
        output[i] = static_cast<std::uint8_t>(code);
    }
    return output;
}
} // namespace

/**
 * @brief Replay the recorded cases through one captured launch.
 * @param seats Rings of a serving session, or 0 for the single ring. The seat word then changes between replays of the same
 *        graph, and the other rings hold bytes that would change the result.
 */
void replay(std::uint32_t seats)
{
    using namespace deepseek4;
    int count = 0;
    check(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0) << "native CUDA integration requires an actual device";
    check(cudaSetDevice(0));
    const auto trace = nlohmann::json::parse(dsv4::kDSparkBlockAttentionReplay);
    ASSERT_EQ(trace.at("schema"), "llaminar.deepseek4.dspark.block_attention.v1");
    const int dim = trace.at("dim"), ropeDim = trace.at("rope"), heads = trace.at("heads");
    const int rows = trace.at("rows"), window = trace.at("window");
    const PackedKVEntryFormat format{dim, ropeDim};
    ASSERT_TRUE(rows > 1 && heads > 1 && window > 1 && format.valid());
    const auto extent = static_cast<std::size_t>(format.entryBytes()) * window;
    const auto fanout = static_cast<std::size_t>(rows) * heads * dim;
    const auto query = trace.at("query").get<std::vector<float>>();
    const auto sinks = trace.at("sinks").get<std::vector<float>>();
    ASSERT_EQ(query.size(), fanout); ASSERT_EQ(sinks.size(), static_cast<std::size_t>(heads));
    DeviceArray<float> gpuQueries(fanout), gpuTemporary(static_cast<std::size_t>(rows) * dim), gpuSinks(heads), gpuOut(fanout + 2);
    DeviceArray<std::int32_t> gpuPositions(rows);
    DeviceArray<std::uint8_t> gpuRing(extent * std::max(seats, 1u));
    DeviceArray<std::uint32_t> gpuSeat(1);
    CapturedAttention retained;
    gpuQueries.upload(query, retained.stream);
    gpuSinks.upload(sinks, retained.stream);
    check(cudaStreamSynchronize(retained.stream));
    const DSparkBlockAttentionArgs exact{.blockRows = rows, .heads = heads, .format = format, .window = window,
        .scale = trace.at("scale"), .rope = RopePolicy::make(ropeDim, trace.at("base"), 0, 1.0f, 32.0f, 1.0f),
        .positions = gpuPositions.data(), .query = gpuQueries.data(), .blockKV = gpuTemporary.data(), .ring = gpuRing.data(),
        .sinks = gpuSinks.data(), .output = gpuOut.data(), .seat = seats ? gpuSeat.data() : nullptr};
    EXPECT_THROW(runCUDADeepSeekV4DSparkBlockAttention(exact, nullptr), std::invalid_argument);
    auto invalid = exact;
    invalid.output = gpuQueries.data();
    EXPECT_THROW(runCUDADeepSeekV4DSparkBlockAttention(invalid, retained.stream), std::invalid_argument);
    invalid = exact;
    invalid.blockRows = 0;
    EXPECT_THROW(runCUDADeepSeekV4DSparkBlockAttention(invalid, retained.stream), std::invalid_argument);
    check(cudaStreamBeginCapture(retained.stream, cudaStreamCaptureModeThreadLocal));
    runCUDADeepSeekV4DSparkBlockAttention(exact, retained.stream);
    check(cudaStreamEndCapture(retained.stream, &retained.graph));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(retained.graph, nullptr, &nodes));
    ASSERT_EQ(nodes, 1u);
    cudaGraphNode_t node = nullptr;
    check(cudaGraphGetNodes(retained.graph, &node, &nodes));
    cudaGraphNodeType type;
    check(cudaGraphNodeGetType(node, &type));
    ASSERT_EQ(type, cudaGraphNodeTypeKernel);
    cudaKernelNodeParams launch{};
    check(cudaGraphKernelNodeGetParams(node, &launch));
    EXPECT_EQ(launch.gridDim.x, static_cast<unsigned>(rows * ((heads + 15) / 16)));
    EXPECT_EQ(launch.gridDim.y, 1u); EXPECT_EQ(launch.gridDim.z, 1u);
    EXPECT_EQ(launch.blockDim.x, 256u);
    check(cudaGraphInstantiate(&retained.exec, retained.graph, 0));
    std::map<std::string, nlohmann::json> cases;
    for (const auto &c : trace.at("cases")) ASSERT_TRUE(cases.emplace(c.at("name").get<std::string>(), c).second);
    ASSERT_EQ(cases.size(), 5u);
    constexpr float poison = -9876.5f;
    std::vector<float> dirty(fanout + 2, poison), readback(dirty.size());
    std::vector<std::uint8_t> ringReadback(extent * std::max(seats, 1u));
    std::uint32_t turn = 0;
    std::map<std::string, std::vector<float>> observed;
    // Keep every captured address while the committed key extent shrinks to zero
    // and wraps back to full. The full pending draft block is always live.
    for (const auto *name : {"wrapped", "partial", "empty", "inactive_poison", "future_changed", "wrapped", "empty"})
    {
        SCOPED_TRACE(name);
        ASSERT_TRUE(cases.contains(name));
        const auto &c = cases.at(name);
        const auto positions = c.at("positions").get<std::vector<std::int32_t>>();
        const auto temporary = c.at("temporary").get<std::vector<float>>();
        const auto own = decode(c.at("ring").get<std::string>(), extent);
        const std::array<std::uint32_t, 1> seat{seats ? turn++ % seats : 0u};
        std::vector<std::uint8_t> ring(ringReadback.size(), 0x5a);
        std::ranges::copy(own, ring.begin() + static_cast<std::ptrdiff_t>(seat[0] * extent));
        gpuSeat.upload(seat, retained.stream);
        const auto expected = c.at("expected").get<std::vector<float>>();
        ASSERT_EQ(expected.size(), fanout);
        gpuPositions.upload(positions, retained.stream);
        gpuTemporary.upload(temporary, retained.stream);
        gpuRing.upload(ring, retained.stream);
        gpuOut.upload(dirty, retained.stream);
        check(cudaGraphLaunch(retained.exec, retained.stream));
        gpuOut.download(readback, retained.stream);
        gpuRing.download(ringReadback, retained.stream);
        check(cudaStreamSynchronize(retained.stream));
        EXPECT_EQ(ringReadback, ring);
        for (std::size_t i = 0; i < fanout; ++i)
        {
            ASSERT_TRUE(std::isfinite(expected[i]) && std::isfinite(readback[i]));
            EXPECT_NEAR(readback[i], expected[i], 4e-6f) << i;
        }
        EXPECT_EQ(readback[fanout], poison); EXPECT_EQ(readback[fanout + 1], poison);
        const auto [previous, inserted] = observed.emplace(name, readback);
        if (!inserted) EXPECT_EQ(previous->second, readback);
    }
    EXPECT_EQ(observed.at("partial"), observed.at("inactive_poison"));
    auto first = std::span(observed.at("partial")).first(static_cast<std::size_t>(heads) * dim);
    auto changed = std::span(observed.at("future_changed")).first(first.size());
    EXPECT_FALSE(std::ranges::equal(first, changed));
}

/** @test Retained exact-grid attention keeps committed inputs immutable across wrap and partial replay, with one ring and with one per seat. */
TEST(CUDADeepSeekV4DSparkBlockAttentionReplay, RetainedGridAndIndependentPackedOracle)
{
    for (const std::uint32_t seats : {0u, 1u, 3u})
    {
        SCOPED_TRACE(seats);
        replay(seats);
        if (HasFatalFailure()) return;
    }
}
} // namespace llaminar2::test
