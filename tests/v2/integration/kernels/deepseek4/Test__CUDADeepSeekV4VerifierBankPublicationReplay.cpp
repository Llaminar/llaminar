/**
 * @file Test__CUDADeepSeekV4VerifierBankPublicationReplay.cpp
 * @brief Replay original native FP8/BF16 pending bytes and accepted raw, CSA/HCA and carry records.
 *
 * The diagnostic fixtures own uploads and readbacks outside graph definitions.
 * The production launch owns scheduling on device; a failed guard, changed
 * receipt, or copy to a rejected or inactive interval fails the replay.
 */
#include "DeepSeekV4DSparkBlockAttentionReplay.generated.h"
#include "DeepSeekV4SpeculativeBankPublicationReplay.generated.h"
#include "backends/cuda/CUDAGraphCapture.h"
#include "kernels/deepseek4/DeepSeekV4SpeculativeBankPublish.h"
#include "kernels/deepseek4/DeepSeekV4VerifierSparseAttention.h"
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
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

} // namespace

/** @test Exact pending row packing on recorded QAT inputs against the ordinary serial raw writer. */
TEST(CUDADeepSeekV4VerifierPackRawReplay, LiveRowsAndWrappedSerialBytes)
{
    using namespace deepseek4;
    int count = 0;
    check(cudaGetDeviceCount(&count));
    ASSERT_GT(count, 0);
    check(cudaSetDevice(0));
    const auto trace = nlohmann::json::parse(dsv4::kDSparkBlockAttentionReplay);
    ASSERT_EQ(trace.at("schema"), "llaminar.deepseek4.dspark.block_attention.v1");
    const int dim = trace.at("dim"), rope = trace.at("rope"), rows = trace.at("rows"), window = trace.at("window");
    const PackedKVEntryFormat format{dim, rope};
    ASSERT_TRUE(format.valid() && rows > 1 && rows <= window);
    const auto entry = static_cast<std::size_t>(format.entryBytes());
    DeviceArray<float> nativeInput(static_cast<std::size_t>(rows) * dim);
    DeviceArray<std::int32_t> nativePositions(rows);
    DeviceArray<std::uint8_t> pending((rows + 2) * entry), serial(window * entry);
    const auto ordinary = createCUDADeepSeekV4Kernels();
    ASSERT_NE(ordinary, nullptr);
    std::vector<std::uint8_t> guarded((rows + 2) * entry, 0xa5), result(guarded.size());
    const std::vector<std::uint8_t> emptyRing(window * entry, 0x79);
    std::vector<std::uint8_t> serialRing(emptyRing.size());
    for (const int width : {rows, 1})
    {
        SCOPED_TRACE(width);
        CapturedAttention retained;
        DeepSeekV4CUDAVerifierPackRaw pack{.rows = width, .format = format, .currentKeys = nativeInput.data(),
            .pendingRaw = pending.data() + entry};
        EXPECT_THROW(runCUDADeepSeekV4VerifierPackRaw(pack, nullptr), std::invalid_argument);
        auto aliased = pack;
        aliased.pendingRaw = reinterpret_cast<std::uint8_t *>(nativeInput.data());
        EXPECT_THROW(runCUDADeepSeekV4VerifierPackRaw(aliased, retained.stream), std::invalid_argument);
        check(cudaStreamBeginCapture(retained.stream, cudaStreamCaptureModeThreadLocal));
        runCUDADeepSeekV4VerifierPackRaw(pack, retained.stream);
        check(cudaStreamEndCapture(retained.stream, &retained.graph));
        std::size_t nodes = 0;
        check(cudaGraphGetNodes(retained.graph, nullptr, &nodes));
        ASSERT_EQ(nodes, 1u);
        cudaGraphNode_t node = nullptr;
        check(cudaGraphGetNodes(retained.graph, &node, &nodes));
        cudaKernelNodeParams launch{};
        check(cudaGraphKernelNodeGetParams(node, &launch));
        EXPECT_EQ(launch.gridDim.x, static_cast<unsigned>(width));
        EXPECT_EQ(launch.gridDim.y, 1u);
        check(cudaGraphInstantiate(&retained.exec, retained.graph, 0));
        for (const int replay : {3, 0, 1, 3})
        {
            SCOPED_TRACE(replay);
            const auto &scenario = trace.at("cases").at(replay);
            const auto input = scenario.at("temporary").get<std::vector<float>>();
            ASSERT_EQ(input.size(), static_cast<std::size_t>(rows) * dim);
            // Start immediately before a wrap independent of the draft token
            // schedule. Ordinary serial writes scatter to modulo slots; pending
            // writes retain the original input order at the protected address.
            std::vector<std::int32_t> positions(rows);
            for (int r = 0; r < rows; ++r) positions[r] = (2 + replay) * window - 1 + r;
            nativeInput.upload(input, retained.stream); nativePositions.upload(positions, retained.stream);
            pending.upload(guarded, retained.stream); serial.upload(emptyRing, retained.stream);
            check(cudaGraphLaunch(retained.exec, retained.stream));
            for (int r = 0; r < width; ++r)
                ordinary->rawStore({.extent = {.rows = 1}, .format = format, .window = window,
                    .positions = nativePositions.data() + r, .kv = nativeInput.data() + static_cast<std::size_t>(r) * dim,
                    .ring = serial.data()}, retained.stream);
            pending.download(result, retained.stream); serial.download(serialRing, retained.stream);
            std::vector<float> after(input.size());
            nativeInput.download(after, retained.stream);
            check(cudaStreamSynchronize(retained.stream));
            EXPECT_EQ(input, after);
            auto expected = guarded;
            auto expectedRing = emptyRing;
            for (int r = 0; r < width; ++r)
            {
                auto *row = expected.data() + (1 + r) * entry;
                qat::packKVEntry(format, input.data() + static_cast<std::size_t>(r) * dim, row);
                std::copy_n(row, entry, expectedRing.data() + (positions[r] % window) * entry);
            }
            EXPECT_EQ(result, expected);
            EXPECT_EQ(serialRing, expectedRing);
        }
    }
}

/** @test One retained publisher submits exact accepted tiles over mixed native banks. */
TEST(CUDADeepSeekV4SpeculativeBankPublicationReplay, NativeLiveGridAndLiteralAcceptedBytes)
{
    using namespace deepseek4;
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    ASSERT_GT(devices, 0);
    check(cudaSetDevice(0));
    const auto trace = nlohmann::json::parse(dsv4::kSpeculativeBankPublicationReplay);
    ASSERT_EQ(trace.at("schema"), "llaminar.deepseek4.speculative_bank_publication.v2");
    const DeepSeekV4VerifierPublicationGeometry geometry{
        .contextLimit = trace.at("context"), .rawWindow = trace.at("window"), .maxVerifierRows = trace.at("max_rows")};
    const auto &groups = trace.at("groups");
    ASSERT_FALSE(groups.empty());
    // An odd bank count past one control CTA's scan width must behave like
    // the same authentic tape. Every repeated bank gets independent backing.
    constexpr int bankCount = 137;
    struct Region { std::size_t pending, committed; };
    std::array<Region, bankCount> starts{};
    std::size_t stagedWords = 0, durableWords = 0;
    for (int i = 0; i < bankCount; ++i)
    {
        const auto &group = groups[i % groups.size()];
        starts[i] = {stagedWords + 1, durableWords + 1}; // One guard on each side.
        const auto words = group.at("words").get<std::size_t>();
        stagedWords += 2 + words * group.at("pending_slots").get<std::size_t>();
        durableWords += 2 + words * group.at("original_slots").get<std::size_t>();
    }
    DeviceArray<std::uint32_t> staged(stagedWords), durable(durableWords);
    DeviceArray<std::int32_t> receipt(3);
    DeviceArray<DeepSeekV4VerifierBankDescriptor> banks(bankCount);
    DeviceArray<DeepSeekV4VerifierBankScheduleEntry> schedule(bankCount);
    std::array<DeepSeekV4VerifierBankDescriptor, bankCount> descriptors;
    for (int i = 0; i < bankCount; ++i)
    {
        const auto &g = groups[i % groups.size()];
        descriptors[i] = {static_cast<DeepSeekV4PendingBank>(g.at("bank").get<int>()), g.at("ratio"), g.at("words"),
            g.at("pending_slots"), g.at("original_slots"), staged.data() + starts[i].pending, durable.data() + starts[i].committed};
    }
    ASSERT_NO_THROW(validateDeepSeekV4VerifierBankDescriptors(geometry, descriptors));
    auto alias = descriptors;
    alias[0].committed = const_cast<std::uint32_t *>(alias[0].pending);
    EXPECT_THROW(validateDeepSeekV4VerifierBankDescriptors(geometry, alias), std::invalid_argument);
    auto absent = descriptors;
    absent[0].pendingCapacityRows = 0;
    EXPECT_THROW(validateDeepSeekV4VerifierBankDescriptors(geometry, absent), std::invalid_argument);

    CapturedAttention streamOwner;
    const auto stream = streamOwner.stream;
    banks.upload(descriptors, stream);
    const DeepSeekV4CUDACommitBanks args{geometry, bankCount, banks.data(), schedule.data(),
        receipt.data(), receipt.data() + 1, receipt.data() + 2};
    EXPECT_THROW(runCUDADeepSeekV4SpeculativeBankPublish(args, nullptr), std::invalid_argument);
    auto wrong = args;
    wrong.verifierRows = wrong.acceptedInputRows;
    EXPECT_THROW(runCUDADeepSeekV4SpeculativeBankPublish(wrong, stream), std::invalid_argument);

    CUDAGraphCapture graph(stream, 0);
    ASSERT_TRUE(graph.beginCapture());
    runCUDADeepSeekV4SpeculativeBankPublish(args, stream);
    ASSERT_TRUE(graph.endCapture());
    ASSERT_TRUE(graph.instantiate());
    ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), 1u);

    constexpr std::uint32_t guard = 0x1234fedcu;
    std::vector<std::uint32_t> pending(stagedWords, guard), pendingAfter(stagedWords);
    std::vector<std::uint32_t> before(durableWords, guard), expected(durableWords, guard), seen(durableWords);
    std::array<DeepSeekV4VerifierBankScheduleEntry, bankCount> work;
    std::array<std::uint32_t, bankCount> expectedEnds;
    bool observedEmpty = false, consumedWrappedReplay = false, sawOneWidth = false;
    const auto &controller = groups[0].at("cases");
    for (std::size_t scenario = 0; scenario < controller.size(); ++scenario)
    {
        const auto &common = controller[scenario];
        const std::array<std::int32_t, 3> input{common.at("frontier"), common.at("verifier_rows"), common.at("accepted_inputs")};
        SCOPED_TRACE(scenario);
        unsigned tiles = 0;
        for (int i = 0; i < bankCount; ++i)
        {
            const auto &c = groups[i % groups.size()].at("cases").at(scenario);
            ASSERT_EQ(c.at("frontier"), input[0]);
            ASSERT_EQ(c.at("verifier_rows"), input[1]);
            ASSERT_EQ(c.at("accepted_inputs"), input[2]);
            const auto &d = descriptors[i];
            const auto words = d.wordsPerRecord;
            const auto copy = [&](const char *key, std::span<std::uint32_t> dst) {
                const auto tags = c.at(key).get<std::vector<std::uint32_t>>();
                ASSERT_EQ(tags.size() * words, dst.size());
                for (std::size_t row = 0; row < tags.size(); ++row)
                    for (int col = 0; col < words; ++col)
                    {
                        const auto tag = tags[row];
                        const auto native = tag == 0xa5a5a5a5u || tag == 0xd4d4d4d4u ? tag : tag ^ ((col + 1) * 991u);
                        dst[row * words + col] = native ^ (static_cast<std::uint32_t>(i) << 19);
                    }
            };
            copy("pending", std::span(pending).subspan(starts[i].pending, d.pendingCapacityRows * words));
            copy("before", std::span(before).subspan(starts[i].committed, d.committedCapacityRows * words));
            copy("after", std::span(expected).subspan(starts[i].committed, d.committedCapacityRows * words));
            const auto records = c.at("record_rows").get<int>();
            const auto live = static_cast<unsigned>(records * words);
            if (live) tiles += 1 + (live - 1) / kDeepSeekV4VerifierBankCopyTileWords;
            expectedEnds[i] = tiles;
            if (d.bank == DeepSeekV4PendingBank::Raw && input[2] > geometry.rawWindow && records == geometry.rawWindow)
                consumedWrappedReplay = true;
        }
        observedEmpty |= tiles == 0;
        sawOneWidth |= input[1] == 1;
        for (int repeat = 0; repeat < 2; ++repeat)
        {
            receipt.upload(input, stream); staged.upload(pending, stream); durable.upload(before, stream);
            ASSERT_TRUE(graph.launch());
            std::array<std::int32_t, 3> controlAfter{};
            durable.download(seen, stream); staged.download(pendingAfter, stream); receipt.download(controlAfter, stream);
            schedule.download(work, stream);
            check(cudaStreamSynchronize(stream));
            EXPECT_EQ(seen, expected); EXPECT_EQ(controlAfter, input); EXPECT_EQ(pendingAfter, pending);
            // The work kernel independently traps if launched with any
            // different grid, including a stale nonzero grid on an empty replay.
            for (int i = 0; i < bankCount; ++i)
                EXPECT_EQ(work[i].endBlock, expectedEnds[i]) << i;
        }
    }
    EXPECT_TRUE(observedEmpty);
    EXPECT_TRUE(consumedWrappedReplay);
    EXPECT_TRUE(sawOneWidth);
}

} // namespace llaminar2::test
