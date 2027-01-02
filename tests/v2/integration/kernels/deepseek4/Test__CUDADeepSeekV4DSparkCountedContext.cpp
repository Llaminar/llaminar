/**
 * @file Test__CUDADeepSeekV4DSparkCountedContext.cpp
 * @brief Verify captured exact-live Q8_0 FC/KV against the ordinary serial-arithmetic dispatcher.
 *
 * One retained graph per original FC/KV shape consumes the already packed
 * chronological suffix from different original counts. Test data and readback
 * stay outside the capture. The ordinary fixed projection is an independent
 * execution oracle; the fixture does not load a model or publish durable KV.
 */
#include "backends/cuda/CUDAGraphCapture.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DSparkCommittedSuffix.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4VerifierUndo.h"
#include "kernels/cuda/gemm/CUDADSparkCommittedQ8Projection.h"
#include "kernels/cuda/gemm/CUDADeviceWorkspace.h"
#include "kernels/cuda/gemm/CUDAQuantisedActivationProducers.h"
#include "kernels/cuda/serving/CUDAServingDrafts.h"
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

/** @brief The original public-M1 arithmetic dispatcher, not the counted implementation. */
extern "C" bool cudaNativeQuantisedPrefill_fp32_withPolicy(const std::int8_t *, const std::uint8_t *,
    llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes, float *, const float *, const std::int32_t *,
    int, int, int, float, float, const float *, const float *, std::uint8_t, std::uint8_t, int, void *, CUDAPrefillContext *);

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

/** @brief Compare identical original geometry with or without the committed publication epilogue. */
template <bool PublishContext>
void verifyCountedSuffix()
{
    using namespace deepseek4;
    using namespace llaminar2::cuda;
    initializeCUDAHardwareMetadata();
    check(cudaSetDevice(0));
    cudaDeviceProp hardware{};
    check(cudaGetDeviceProperties(&hardware, 0));
    constexpr int packed = 128, capacity = 193, floatsGuard = 16, bytesGuard = 64;
    constexpr float poison = -16384.f;
    constexpr std::int8_t poisonByte = -77;
    const auto fixedPrefill = std::unique_ptr<CUDAPrefillContext, decltype(&cudaPrefillContext_destroy)>(
        cudaPrefillContext_create(0), cudaPrefillContext_destroy);
    ASSERT_TRUE(fixedPrefill);
    // Same FC and KV matrix axes as the authenticated Vision-Exp pair. The
    // deterministic payload supplies distinct native scale/content witnesses;
    // real prepared-weight provenance is a separate model-level check.
    for (const auto [n, k] : {std::pair{4096, 12288}, std::pair{512, 4096}})
    {
        SCOPED_TRACE(::testing::Message() << "N=" << n << " K=" << k);
        CapturedAttention owner;
        const auto stream = owner.stream;
        const auto aElements = static_cast<std::size_t>(packed) * k;
        const auto aScaleElements = aElements / 32u;
        const auto cElements = static_cast<std::size_t>(packed) * n;
        const auto weightElements = static_cast<std::size_t>(n) * k;
        DeviceArray<std::uint8_t> weights(weightElements);
        DeviceArray<std::uint16_t> weightScales(weightElements / 32u);
        std::vector<std::uint8_t> nativeWeights(weightElements);
        std::vector<std::uint16_t> nativeScales(weightElements / 32u);
        for (std::size_t i = 0; i < nativeWeights.size(); ++i)
            nativeWeights[i] = static_cast<std::uint8_t>(static_cast<int>(i % 121u) - 60);
        for (std::size_t i = 0; i < nativeScales.size(); ++i)
            nativeScales[i] = static_cast<std::uint16_t>(0x2800u + i % 28u);
        weights.upload(nativeWeights, stream);
        weightScales.upload(nativeScales, stream);
        const DeviceNativeQuantisedMatrixDesc matrix{.payload = weights.data(), .scales = weightScales.data(),
            .n = n, .k = k, .blocks_per_row = static_cast<std::uint32_t>(k / 32), .codebook_id = 19,
            .source_codebook_id = 19, .source_identity_present = 1};
        const auto schedule = DSparkCommittedQ8Schedule::resolve(matrix, packed, hardware.multiProcessorCount);
        EXPECT_EQ(schedule.geometry(), DSparkCommittedQ8Schedule::quote(n, k, packed, hardware.multiProcessorCount));
        ::testing::Test::RecordProperty(n == 512 ? "KVPartitionPlanes" : "FCPartitionPlanes",
            schedule.partialElements() ? schedule.partitions() : 1);
        auto wrong = matrix;
        wrong.scales = nativeScales.data();
        EXPECT_FALSE(schedule.matches(wrong));
        std::vector<float> original(static_cast<std::size_t>(capacity) * k);
        for (std::size_t i = 0; i < original.size(); ++i)
            original[i] = static_cast<float>(static_cast<int>((i * 13 + i / k * 23) % 211u) - 105) / 64.f;
        DeviceArray<float> originalGpu(original.size()), capture(aElements + 2 * floatsGuard);
        DeviceArray<std::int8_t> a(aElements + 2 * bytesGuard), refA(aElements + 2 * bytesGuard);
        DeviceArray<float> sa(aScaleElements + 2 * floatsGuard), refSA(aScaleElements + 2 * floatsGuard);
        DeviceArray<float> output(cElements + 2 * floatsGuard), refOutput(cElements + 2 * floatsGuard);
        DeviceArray<float> partials(schedule.partialElements() + 2 * floatsGuard);
        DeviceArray<float> refPartials(schedule.partialElements() + 2 * floatsGuard);
        DeviceArray<std::int32_t> live(1);
        originalGpu.upload(original, stream);
        auto expectedCapture = std::vector<float>(aElements + 2 * floatsGuard, poison);
        auto expectedPartial = std::vector<float>(schedule.partialElements() + 2 * floatsGuard, poison);
        capture.upload(expectedCapture, stream);
        partials.upload(expectedPartial, stream);
        const std::vector<std::int8_t> aInitial(aElements + 2 * bytesGuard, poisonByte);
        const std::vector<float> scaleInitial(aScaleElements + 2 * floatsGuard, poison), outInitial(cElements + 2 * floatsGuard, poison);
        a.upload(aInitial, stream); refA.upload(aInitial, stream);
        sa.upload(scaleInitial, stream); refSA.upload(scaleInitial, stream);
        output.upload(outInitial, stream); refOutput.upload(outInitial, stream);
        const DSparkCommittedQ8Rows rows(live.data(), capacity, packed);
        const DSparkCommittedQ8Activation pack{capture.data() + floatsGuard, a.data() + bytesGuard,
            sa.data() + floatsGuard, aElements, aElements, aScaleElements, k};
        const DSparkCommittedQ8Contraction contract{matrix, pack.quantized, pack.scales, output.data() + floatsGuard,
            partials.data() + floatsGuard, aElements, aScaleElements, cElements, schedule.partialElements()};
        EXPECT_THROW(recordDSparkCommittedQ8Activation(rows, pack, 0, nullptr), std::invalid_argument);
        EXPECT_THROW(recordDSparkCommittedQ8Contraction(rows, schedule, contract, 0, nullptr), std::invalid_argument);
        auto invalid = contract;
        invalid.weight = wrong;
        EXPECT_THROW(recordDSparkCommittedQ8Contraction(rows, schedule, invalid, 0, stream), std::invalid_argument);
        const bool packRing = PublishContext && n == 512;
        constexpr PackedKVEntryFormat format{512, 64};
        constexpr float eps = 1e-6f;
        const auto rope = RopePolicy::make(format.ropeDim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
        const auto native = createCUDADeepSeekV4Kernels();
        DeviceArray<int> positions(capacity);
        DeviceArray<float> gain(n), referenceKV(cElements);
        const std::vector<std::uint8_t> ringInitial(packed * format.entryBytes() + 2 * bytesGuard, 0x5a);
        DeviceArray<std::uint8_t> packedKV(ringInitial.size()), referenceRing(ringInitial.size());
        const DSparkCommittedSuffixSource suffix{live.data(), positions.data(), capacity, packed, 1024};
        if constexpr (PublishContext)
        {
            std::vector<float> gains(n);
            for (int d = 0; d < n; ++d) gains[d] = 0.875f + static_cast<float>(d % 11) / 32.0f;
            gain.upload(gains, stream);
            check(cudaStreamSynchronize(stream));
        }
        if (packRing)
        {
            packedKV.upload(ringInitial, stream);
            referenceRing.upload(ringInitial, stream);
        }
        CUDAGraphCapture graph(stream, 0);
        ASSERT_TRUE(graph.beginCapture());
        recordDSparkCommittedQ8Activation(rows, pack, 0, stream);
        if (packRing)
        {
            // A split KV writer consumes its exact planes directly. Publishing
            // a separate finalized FP32 intermediate is forbidden in this leaf.
            const auto tiles = recordDSparkCommittedQ8Tiles(rows, schedule, contract, 0, stream);
            ASSERT_EQ(tiles.planes, schedule.partialElements() ? schedule.partitions() : 1);
            const DSparkCommittedSuffixKVArgs publication{suffix, format, rope, eps, {gain.data(), 512},
                {tiles.data, cElements * static_cast<unsigned>(tiles.planes)}, tiles.planes,
                {packedKV.data() + bytesGuard, packed * format.entryBytes()}};
            auto invalidKV = publication;
            invalidKV.ring = invalidKV.ring.first(invalidKV.ring.size() - 1);
            EXPECT_THROW(recordCUDADeepSeekV4DSparkCommittedSuffixKV(invalidKV, stream), std::invalid_argument);
            recordCUDADeepSeekV4DSparkCommittedSuffixKV(publication, stream);
        }
        else
        {
            recordDSparkCommittedQ8Contraction(rows, schedule, contract, 0, stream);
            if constexpr (PublishContext)
                recordCUDADeepSeekV4DSparkCommittedFCNorm(suffix, {gain.data(), static_cast<std::size_t>(n)},
                    {contract.output, cElements}, eps, stream);
        }
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), static_cast<unsigned>(packRing ? 3 : schedule.deferredSites() + PublishContext));
        cudaPrefillContext_bindWorkspace(fixedPrefill.get(), refPartials.data() + floatsGuard, schedule.partialElements() * sizeof(float));

        for (const int count : {181, 7, 0, 1, 181})
        {
            SCOPED_TRACE(count);
            const int used = std::min(count, packed), start = count - used;
            live.upload({&count, 1}, stream);
            // A wrapped full suffix, a short write crossing another wrap, an
            // empty original chunk, and a one-row write reuse the same ring.
            std::vector<int> absolutePositions(capacity, -1234);
            if constexpr (PublishContext)
            {
                const int first = count == 181 ? 111 : count == 7 ? 381 : 21;
                for (int i = 0; i < count; ++i) absolutePositions[i] = first + i;
                positions.upload(absolutePositions, stream);
            }
            if (used != 0)
            {
                // This slice consumes the already packed chronological FP32
                // suffix. This diagnostic upload is not part of the graph.
                std::copy_n(original.begin() + static_cast<std::size_t>(start) * k, static_cast<std::size_t>(used) * k,
                    expectedCapture.begin() + floatsGuard);
                capture.upload(expectedCapture, stream);
            }
            ASSERT_TRUE(graph.launch());
            if (used != 0)
            {
                const auto *literalSuffix = originalGpu.data() + static_cast<std::size_t>(start) * k;
                ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwise_rows(literalSuffix, refA.data() + bytesGuard,
                    refSA.data() + floatsGuard, used, k, 0, stream, nullptr));
                ASSERT_TRUE(cudaNativeQuantisedPrefill_fp32_withPolicy(refA.data() + bytesGuard, weights.data(),
                    {.primary = weightScales.data()}, refOutput.data() + floatsGuard, refSA.data() + floatsGuard,
                    nullptr, used, n, k, 1.f, 0.f, nullptr, nullptr, 19, 19, 0, stream, fixedPrefill.get()));
                const RowExtent live{used, nullptr};
                if (packRing)
                {
                    const auto *retainedPositions = positions.data() + start;
                    check(cudaMemcpyAsync(referenceKV.data(), refOutput.data() + floatsGuard,
                        static_cast<std::size_t>(used) * n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    native->headNormRope({.extent = live, .heads = 1, .headDim = n, .normalize = true,
                        .eps = eps, .gain = gain.data(), .rope = rope, .positions = retainedPositions, .data = referenceKV.data()}, stream);
                    native->rawStore({.extent = live, .format = format, .window = packed, .positions = retainedPositions,
                        .kv = referenceKV.data(), .ring = referenceRing.data() + bytesGuard}, stream);
                }
                else if constexpr (PublishContext)
                    native->headNormRope({.extent = live, .heads = 1, .headDim = n, .normalize = true, .eps = eps,
                        .gain = gain.data(), .rope = RopePolicy{.ropeDim = 0}, .data = refOutput.data() + floatsGuard}, stream);
            }
            std::vector<std::uint8_t> actualKV, expectedKV;
            if (packRing)
            {
                actualKV.resize(ringInitial.size());
                expectedKV.resize(ringInitial.size());
                packedKV.download(actualKV, stream);
                referenceRing.download(expectedKV, stream);
            }
            std::vector<std::int8_t> actualA(aInitial.size()), originalA(aInitial.size());
            std::vector<float> actualSA(scaleInitial.size()), originalSA(scaleInitial.size());
            std::vector<float> actualC(outInitial.size()), originalC(outInitial.size()), actualCapture(expectedCapture.size());
            std::vector<float> actualPartials(expectedPartial.size());
            a.download(actualA, stream); refA.download(originalA, stream);
            sa.download(actualSA, stream); refSA.download(originalSA, stream);
            output.download(actualC, stream); refOutput.download(originalC, stream);
            capture.download(actualCapture, stream);
            partials.download(actualPartials, stream);
            check(cudaStreamSynchronize(stream));
            EXPECT_EQ(actualCapture, expectedCapture);
            EXPECT_EQ(std::memcmp(actualA.data(), originalA.data(), actualA.size()), 0);
            EXPECT_EQ(std::memcmp(actualSA.data(), originalSA.data(), actualSA.size() * sizeof(float)), 0);
            if (packRing)
            {
                EXPECT_EQ(actualKV, expectedKV);
                if (schedule.partialElements()) EXPECT_EQ(actualC, outInitial);
            }
            if (!packRing || !schedule.partialElements())
                EXPECT_EQ(std::memcmp(actualC.data(), originalC.data(), actualC.size() * sizeof(float)), 0);
            const int planes = schedule.partialElements() ? schedule.partitions() : 0;
            for (int z = 0; z < planes; ++z)
            {
                const auto startOfPlane = floatsGuard + z * cElements;
                const auto inactive = startOfPlane + static_cast<std::size_t>(used) * n;
                EXPECT_TRUE(std::equal(actualPartials.begin() + inactive, actualPartials.begin() + startOfPlane + cElements,
                    expectedPartial.begin() + inactive));
            }
            EXPECT_TRUE(std::all_of(actualPartials.begin(), actualPartials.begin() + floatsGuard, [](float v) { return v == poison; }));
            EXPECT_TRUE(std::all_of(actualPartials.end() - floatsGuard, actualPartials.end(), [](float v) { return v == poison; }));
            expectedPartial = std::move(actualPartials);
        }
    }
}
TEST(CUDADeepSeekV4DSparkCountedSuffixContract, PitchedQ8ProjectionsMatchFixedOriginal)
{
    verifyCountedSuffix<false>();
}

TEST(CUDADeepSeekV4DSparkCountedSuffixContract, FusedContextPublicationMatchesOriginalNormAndRingBytes)
{
    verifyCountedSuffix<true>();
}

/**
 * @test The counted BF16 projection against its chains computed on the host, for row counts on both sides of a row tile, an empty chunk and a
 *       chunk larger than the window. Rows behind the live suffix keep their old contents, and a row has the same bits in every row count.
 */
TEST(CUDADeepSeekV4DSparkCountedSuffixContract, BF16ProjectionMatchesHostChainsForEveryLiveCount)
{
    using namespace deepseek4;
    initializeCUDAHardwareMetadata();
    check(cudaSetDevice(0));
    constexpr int window = 24, capacity = 40, guard = 16;
    constexpr float poison = -16384.f;
    const auto random = [state = 0x9e3779b9u]() mutable { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; };
    for (const auto [n, k] : {std::pair{512, 4096}, std::pair{64, 12288}, std::pair{40, 2560}}) // The last leaves a column tile and a segment partly filled.
    {
        SCOPED_TRACE(::testing::Message() << "N=" << n << " K=" << k);
        auto next = random;
        std::vector<std::uint16_t> matrix(static_cast<std::size_t>(n) * k);
        for (auto &w : matrix) w = static_cast<std::uint16_t>((next() & 0x807fu) | (117u + next() % 5u) << 7);
        std::vector<float> rows(static_cast<std::size_t>(window) * k);
        for (auto &v : rows) v = (static_cast<float>(next() % 65536u) - 32768.f) / 23170.f;
        std::vector<float> expected(static_cast<std::size_t>(window) * n);
        for (int r = 0; r < window; ++r)
            for (int c = 0; c < n; ++c)
            {
                std::array<float, 32> lanes{};
                for (int i = 0; i < k; ++i)
                {
                    float w;
                    const std::uint32_t bits = std::uint32_t(matrix[static_cast<std::size_t>(c) * k + i]) << 16;
                    std::memcpy(&w, &bits, sizeof(w));
                    lanes[i % 32] = std::fma(rows[static_cast<std::size_t>(r) * k + i], w, lanes[i % 32]);
                }
                for (int distance = 16; distance; distance >>= 1)
                    for (int l = 0; l < distance; ++l) lanes[l] += lanes[l + distance];
                expected[static_cast<std::size_t>(r) * n + c] = lanes[0];
            }
        CapturedAttention owner;
        const auto stream = owner.stream;
        DeviceArray<std::uint16_t> weights(matrix.size());
        DeviceArray<float> input(rows.size()), output(expected.size() + 2u * guard);
        DeviceArray<std::int32_t> live(1);
        weights.upload(matrix, stream);
        input.upload(rows, stream);
        const DSparkCommittedRows source{live.data(), capacity, window};
        CUDAGraphCapture graph(stream, 0);
        ASSERT_TRUE(graph.beginCapture());
        recordCUDADeepSeekV4DSparkCommittedBF16(source, {{weights.data(), matrix.size()}, {input.data(), rows.size()}, {output.data() + guard, expected.size()}, n, k}, stream);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        for (const int count : {6, 0, 1, 12, 13, 24, 40, 5})
        {
            SCOPED_TRACE(count);
            const std::vector<float> before(expected.size() + 2u * guard, poison);
            output.upload(before, stream);
            live.upload({&count, 1}, stream);
            ASSERT_TRUE(graph.launch());
            std::vector<float> after(before.size());
            output.download(after, stream);
            check(cudaStreamSynchronize(stream));
            auto wanted = before;
            std::copy_n(expected.begin(), static_cast<std::size_t>(std::min(count, window)) * n, wanted.begin() + guard);
            const auto [x, y] = std::mismatch(after.begin(), after.end(), wanted.begin());
            EXPECT_TRUE(x == after.end()) << "cell " << (x - after.begin()) - guard << " is " << *x << ", expected " << *y;
        }
        EXPECT_THROW(recordCUDADeepSeekV4DSparkCommittedBF16(source, {{weights.data(), matrix.size()}, {input.data(), rows.size()},
            {output.data() + guard, expected.size() - 1u}, n, k}, stream), std::invalid_argument);
    }
}

/** @test Summing the equal leading elements of four rows once leaves the bits of the full projection, also for a group that is not complete. */
TEST(CUDADeepSeekV4DSparkCountedSuffixContract, CommonElementsForkWithoutChangingBits)
{
    using namespace deepseek4;
    initializeCUDAHardwareMetadata();
    check(cudaSetDevice(0));
    constexpr int n = 40, k = 8192, common = 4096, window = 24;
    std::uint32_t state = 0x7a11c0deu;
    const auto next = [&] { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; };
    std::vector<std::uint16_t> matrix(std::size_t(n) * k);
    for (auto &w : matrix) w = static_cast<std::uint16_t>((next() & 0x807fu) | (117u + next() % 5u) << 7);
    std::vector<float> rows(std::size_t(window) * k);
    for (auto &v : rows) v = (static_cast<float>(next() % 65536u) - 32768.f) / 23170.f;
    for (int r = 0; r < window; ++r) std::copy_n(rows.begin() + std::ptrdiff_t(r - r % kDSparkForkedRows) * k, common, rows.begin() + std::ptrdiff_t(r) * k);
    CapturedAttention owner;
    const auto stream = owner.stream;
    DeviceArray<std::uint16_t> weights(matrix.size());
    DeviceArray<float> input(rows.size()), forked(std::size_t(window) * n), full(std::size_t(window) * n);
    DeviceArray<std::int32_t> live(1);
    weights.upload(matrix, stream);
    input.upload(rows, stream);
    const DSparkCommittedRows counted{live.data(), window, window};
    DSparkCommittedBF16Projection projection{{weights.data(), matrix.size()}, {input.data(), rows.size()}, {full.data(), std::size_t(window) * n}, n, k};
    CUDAGraphCapture graph(stream, 0);
    ASSERT_TRUE(graph.beginCapture());
    recordCUDADeepSeekV4DSparkCommittedBF16(counted, projection, stream);
    projection.output = {forked.data(), std::size_t(window) * n};
    projection.common = common;
    recordCUDADeepSeekV4DSparkCommittedBF16(counted, projection, stream);
    ASSERT_TRUE(graph.endCapture());
    ASSERT_TRUE(graph.instantiate());
    const std::vector<float> poison(std::size_t(window) * n, -16384.f);
    for (const int count : {4, 8, 12, 24, 16, 5, 1, 0})
    {
        SCOPED_TRACE(count);
        live.upload({&count, 1}, stream);
        forked.upload(poison, stream);
        full.upload(poison, stream);
        ASSERT_TRUE(graph.launch());
        std::vector<float> x(poison.size()), y(poison.size());
        forked.download(x, stream);
        full.download(y, stream);
        check(cudaStreamSynchronize(stream));
        EXPECT_EQ(std::memcmp(x.data(), y.data(), x.size() * sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(y.data(), poison.data(), y.size() * sizeof(float)) == 0, count == 0);
    }
    projection.common = 1024;
    EXPECT_THROW(recordCUDADeepSeekV4DSparkCommittedBF16(counted, projection, stream), std::invalid_argument);
}

/** @test Three draft layers in one projection launch and one publication launch, sized by one control launch, leave the bytes of three launches each, for every kind of live count. */
TEST(CUDADeepSeekV4DSparkCountedSuffixContract, JoinedLayersMatchSeparateLaunches)
{
    using namespace deepseek4;
    initializeCUDAHardwareMetadata();
    check(cudaSetDevice(0));
    constexpr int layers = 3, k = 4096, window = 24, capacity = 40, limit = 1000;
    constexpr PackedKVEntryFormat format{512, 64};
    constexpr int n = format.headDim;
    constexpr std::size_t plane = std::size_t(window) * n, ringBytes = std::size_t(window) * format.entryBytes(), weightCells = std::size_t(n) * k;
    const auto rope = RopePolicy::make(format.ropeDim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    std::uint32_t state = 0x51f15eedu;
    const auto next = [&] { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return state; };
    std::vector<std::uint16_t> matrix(layers * weightCells);
    for (auto &w : matrix) w = static_cast<std::uint16_t>((next() & 0x807fu) | (117u + next() % 5u) << 7);
    std::vector<float> rows(std::size_t(window) * k), gains(std::size_t(layers) * n);
    for (auto &v : rows) v = (static_cast<float>(next() % 65536u) - 32768.f) / 23170.f;
    for (auto &v : gains) v = 0.5f + static_cast<float>(next() % 1024u) / 1024.f;
    CapturedAttention owner;
    const auto stream = owner.stream;
    DeviceArray<std::uint16_t> weights(matrix.size());
    DeviceArray<float> input(rows.size()), gain(gains.size()), joinedPlanes(layers * plane), alonePlanes(layers * plane);
    DeviceArray<std::int32_t> live(1), absolute(capacity);
    DeviceArray<std::uint8_t> joinedRings(layers * ringBytes), aloneRings(layers * ringBytes);
    weights.upload(matrix, stream);
    input.upload(rows, stream);
    gain.upload(gains, stream);
    const DSparkCommittedRows counted{live.data(), capacity, window};
    const DSparkCommittedSuffixSource source{live.data(), absolute.data(), capacity, window, limit};
    const auto family = [&](DeviceArray<float> &planes, DeviceArray<std::uint8_t> &rings) {
        std::pair<std::vector<DSparkCommittedBF16Projection>, std::vector<DSparkCommittedSuffixKVArgs>> out;
        for (std::size_t l = 0; l < layers; ++l)
        {
            out.first.push_back({{weights.data() + l * weightCells, weightCells}, {input.data(), rows.size()}, {planes.data() + l * plane, plane}, n, k});
            out.second.push_back({source, format, rope, 1e-6f, {gain.data() + l * n, std::size_t(n)}, {planes.data() + l * plane, plane}, 1, {rings.data() + l * ringBytes, ringBytes}});
        }
        return out;
    };
    const auto joined = family(joinedPlanes, joinedRings), alone = family(alonePlanes, aloneRings);
    CUDAGraphCapture one(stream, 0), many(stream, 0);
    ASSERT_TRUE(one.beginCapture());
    CUDACountedLaunches chain;
    recordCUDADeepSeekV4DSparkCommittedBF16(counted, joined.first, stream, &chain);
    recordCUDADeepSeekV4DSparkCommittedSuffixKV(joined.second, stream, &chain);
    EXPECT_EQ(chain.size(), 2u); // Nothing is on the stream before the owner of the chain records it.
    chain.record(stream);
    EXPECT_THROW(chain.record(stream), std::invalid_argument);
    ASSERT_TRUE(one.endCapture());
    ASSERT_TRUE(one.instantiate());
    EXPECT_EQ(one.loweredLiveLaunchSiteCount(), 2u);
    ASSERT_TRUE(many.beginCapture());
    for (std::size_t l = 0; l < layers; ++l)
    {
        recordCUDADeepSeekV4DSparkCommittedBF16(counted, alone.first[l], stream);
        recordCUDADeepSeekV4DSparkCommittedSuffixKV(alone.second[l], stream);
    }
    ASSERT_TRUE(many.endCapture());
    ASSERT_TRUE(many.instantiate());
    EXPECT_EQ(many.loweredLiveLaunchSiteCount(), 2u * layers);
    const std::vector<float> poison(layers * plane, -16384.f);
    const std::vector<std::uint8_t> empty(layers * ringBytes, 0x7d);
    joinedRings.upload(empty, stream); // The rings keep their records from one count to the next, as in a request.
    aloneRings.upload(empty, stream);
    int first = 5;
    for (const int count : {6, 1, 0, 3, 12, 13, 24, 40, 2})
    {
        SCOPED_TRACE(count);
        std::vector<std::int32_t> positions(capacity, -999);
        for (int i = 0; i < count; ++i) positions[i] = first + i;
        first += count;
        live.upload({&count, 1}, stream);
        absolute.upload(positions, stream);
        joinedPlanes.upload(poison, stream);
        alonePlanes.upload(poison, stream);
        ASSERT_TRUE(one.launch());
        ASSERT_TRUE(many.launch());
        std::vector<float> x(poison.size()), y(poison.size());
        std::vector<std::uint8_t> r(empty.size()), q(empty.size());
        joinedPlanes.download(x, stream);
        alonePlanes.download(y, stream);
        joinedRings.download(r, stream);
        aloneRings.download(q, stream);
        check(cudaStreamSynchronize(stream));
        EXPECT_EQ(std::memcmp(x.data(), y.data(), x.size() * sizeof(float)), 0);
        EXPECT_EQ(r, q);
        if (count) EXPECT_NE(r, empty);
    }
    auto wrong = joined;
    wrong.first[1].output = wrong.first[0].output;
    EXPECT_THROW(recordCUDADeepSeekV4DSparkCommittedBF16(counted, wrong.first, stream), std::invalid_argument);
    wrong.second[1].ring = wrong.second[0].ring;
    EXPECT_THROW(recordCUDADeepSeekV4DSparkCommittedSuffixKV(wrong.second, stream), std::invalid_argument);
}

/** @test The one-plane path accepts native finalized rows without interpreting them as split scratch. */
TEST(CUDADeepSeekV4DSparkCountedSuffixContract, FinalizedKVPlanePreservesPackedRingAndGuards)
{
    using namespace deepseek4;
    check(cudaSetDevice(0));
    constexpr int width = 66, window = 4, capacity = 9, guard = 4;
    constexpr PackedKVEntryFormat format{width, 2};
    constexpr auto ringBytes = window * format.entryBytes();
    constexpr float eps = 1e-6f;
    const auto rope = RopePolicy::make(format.ropeDim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const auto original = createCUDADeepSeekV4Kernels();
    DeviceArray<float> projection(window * width), reference(window * width), gain(width);
    DeviceArray<std::int32_t> full(1), absolute(capacity);
    DeviceArray<std::uint8_t> ring(ringBytes + 2 * guard), control(ringBytes + 2 * guard);
    CapturedAttention owner;
    const auto stream = owner.stream;
    const std::vector<float> gains(width, 0.9375f);
    std::vector<float> packed(window * width);
    for (std::size_t i = 0; i < packed.size(); ++i)
        packed[i] = static_cast<float>(static_cast<int>(i % 43u) - 21) / 32.f;
    std::vector<std::uint8_t> poison(ringBytes + 2 * guard, 0x7d), actual(poison.size()), expected(poison.size());
    gain.upload(gains, stream); projection.upload(packed, stream);
    ring.upload(poison, stream); control.upload(poison, stream);
    const DSparkCommittedSuffixSource source{full.data(), absolute.data(), capacity, window, 47};
    const DSparkCommittedSuffixKVArgs publication{source, format, rope, eps, {gain.data(), width},
        {projection.data(), window * width}, 1, {ring.data() + guard, ringBytes}};
    EXPECT_THROW(recordCUDADeepSeekV4DSparkCommittedSuffixKV(publication, nullptr), std::invalid_argument);
    CUDAGraphCapture graph(stream, 0);
    ASSERT_TRUE(graph.beginCapture());
    recordCUDADeepSeekV4DSparkCommittedSuffixKV(publication, stream);
    ASSERT_TRUE(graph.endCapture());
    ASSERT_TRUE(graph.instantiate());
    ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), 1u);
    for (const auto [rows, first] : {std::pair{9, 3}, std::pair{2, 15}, std::pair{0, -999}, std::pair{1, 21}, std::pair{9, 3}})
    {
        SCOPED_TRACE(rows);
        std::array<std::int32_t, capacity> positions;
        positions.fill(-999);
        for (int i = 0; i < rows; ++i) positions[i] = first + i;
        full.upload({&rows, 1}, stream); absolute.upload(positions, stream);
        ASSERT_TRUE(graph.launch());
        const int used = std::min(rows, window);
        if (used)
        {
            reference.upload(packed, stream);
            const auto *const accepted = absolute.data() + rows - used;
            const RowExtent shape{used, nullptr};
            original->headNormRope({.extent = shape, .heads = 1, .headDim = width, .normalize = true,
                .eps = eps, .gain = gain.data(), .rope = rope, .positions = accepted, .data = reference.data()}, stream);
            original->rawStore({.extent = shape, .format = format, .window = window, .positions = accepted,
                .kv = reference.data(), .ring = control.data() + guard}, stream);
        }
        ring.download(actual, stream); control.download(expected, stream);
        check(cudaStreamSynchronize(stream));
        EXPECT_EQ(actual, expected);
        EXPECT_TRUE(std::equal(actual.begin(), actual.begin() + guard, poison.begin()));
        EXPECT_TRUE(std::equal(actual.end() - guard, actual.end(), poison.end() - guard));
    }
}

/**
 * @test Rows that count go to the ring of their request, whichever requests a body has and however many of its drafts count.
 * Each ring then has the bytes that the kernels for one request write, and the rings of other seats stay as they were.
 */
TEST(CUDADeepSeekV4DSparkCountedSuffixContract, RowsOfSeveralRequestsReachTheirOwnRings)
{
    using namespace deepseek4;
    check(cudaSetDevice(0));
    constexpr int width = 66, window = 8, seats = 5, limit = 90, most = 8;
    constexpr PackedKVEntryFormat format{width, 2};
    constexpr auto ringBytes = window * format.entryBytes();
    constexpr float eps = 1e-6f;
    const auto rope = RopePolicy::make(format.ropeDim, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const auto original = createCUDADeepSeekV4Kernels();
    CapturedAttention owner;
    const auto stream = owner.stream;
    // The features of the body are at once the projected rows here: width columns, moved together by the first kernel.
    DeviceArray<float> features(most * width), reference(window * width), gain(width);
    DeviceArray<std::int32_t> count(1), positions(most), absolute(window);
    DeviceArray<std::uint32_t> owners(most);
    DeviceArray<std::uint8_t> rings(seats * ringBytes), control(seats * ringBytes);
    DeviceArray<serving_step::Window> turn(1);
    gain.upload(std::vector<float>(width, 0.9375f), stream);
    const std::vector<std::uint8_t> poison(seats * ringBytes, 0x7d);
    rings.upload(poison, stream); control.upload(poison, stream);

    const serving_drafts::KeptRows kept{features.data(), width, most, count.data(), positions.data(), owners.data()};
    const auto publication = [&](DSparkCommittedSeats of, int capacity) {
        return DSparkCommittedSuffixKVArgs{{count.data(), positions.data(), capacity, window, limit, of}, format, rope, eps, {gain.data(), width},
            {features.data(), std::size_t(std::min(capacity, window)) * width}, 1, {rings.data(), seats * ringBytes}};
    };
    const auto mixed = publication({owners.data(), seats, true}, most), single = publication({owners.data(), seats, false}, most);
    EXPECT_THROW(recordCUDADeepSeekV4DSparkCommittedSuffixKV(publication({nullptr, seats, false}, most), stream), std::invalid_argument);
    EXPECT_THROW(recordCUDADeepSeekV4DSparkCommittedSuffixKV(publication({owners.data(), seats - 1, true}, most), stream), std::invalid_argument);
    CUDAGraphCapture mixed_graph(stream, 0), single_graph(stream, 0);
    ASSERT_TRUE(mixed_graph.beginCapture());
    check(llaminar2::cuda::serving::recordKeptRows(turn.data(), kept, most, stream));
    recordCUDADeepSeekV4DSparkCommittedSuffixKV(mixed, stream);
    ASSERT_TRUE(mixed_graph.endCapture() && mixed_graph.instantiate());
    ASSERT_TRUE(single_graph.beginCapture());
    recordCUDADeepSeekV4DSparkCommittedSuffixKV(single, stream);
    ASSERT_TRUE(single_graph.endCapture() && single_graph.instantiate());

    const auto rowsOf = [&](int seed) {
        std::vector<float> rows(most * width);
        for (std::size_t i = 0; i < rows.size(); ++i) rows[i] = static_cast<float>(static_cast<int>((i * 7 + seed * 13) % 43u) - 21) / 32.f;
        return rows;
    };
    /** Rows [first, first + used) of the features, at consecutive positions, as the kernels for one request write them. */
    const auto expect = [&](const std::vector<float> &rows, int first, int used, int seat, int position) {
        std::vector<float> own(window * width, 0.f);
        std::copy_n(rows.begin() + first * width, used * width, own.begin());
        std::vector<std::int32_t> at(window, 0);
        for (int i = 0; i < used; ++i) at[i] = position + i;
        reference.upload(own, stream); absolute.upload(at, stream);
        const RowExtent shape{used, nullptr};
        original->headNormRope({.extent = shape, .heads = 1, .headDim = width, .normalize = true, .eps = eps, .gain = gain.data(), .rope = rope,
            .positions = absolute.data(), .data = reference.data()}, stream);
        original->rawStore({.extent = shape, .format = format, .window = window, .positions = absolute.data(), .kv = reference.data(),
            .ring = control.data() + seat * ringBytes}, stream);
        check(cudaStreamSynchronize(stream));
    };
    const auto compare = [&] {
        std::vector<std::uint8_t> actual(poison.size()), expected(poison.size());
        rings.download(actual, stream); control.download(expected, stream);
        check(cudaStreamSynchronize(stream));
        EXPECT_NE(expected, poison);
        EXPECT_EQ(actual, expected);
    };
    struct Request { std::uint32_t seat, position, accepted; };
    int seed = 0;
    for (const auto &[each, requests] : std::vector<std::pair<std::uint32_t, std::vector<Request>>>{
             {4, {{3, 6, 1}, {0, 40, 3}}}, {4, {{1, 15, 0}, {4, 7, 2}}}, {2, {{4, 10, 1}, {2, 0, 0}, {0, 44, 0}, {3, 8, 1}}}, {8, {{2, 1, 6}}}, {1, {{1, 16, 0}, {3, 10, 0}}}})
    {
        SCOPED_TRACE(++seed);
        const auto rows = rowsOf(seed);
        std::vector<serving_step::Window> w(1);
        std::memset(static_cast<void *>(w.data()), 0, sizeof(w[0]));
        w[0].settle_width = each;
        std::int32_t live = 0;
        for (std::uint32_t i = 0; i < requests.size(); ++i)
        {
            const auto &r = requests[i];
            for (std::uint32_t row = 0; row < each; ++row) w[0].position[i * each + row] = r.position + row;
            w[0].settle_seat[i] = r.seat;
            w[0].settle_row[i] = i * each + r.accepted;
            live += static_cast<std::int32_t>(r.accepted) + 1;
        }
        w[0].settled = static_cast<std::uint32_t>(requests.size());
        turn.upload(w, stream);
        features.upload(rows, stream);
        ASSERT_TRUE(mixed_graph.launch());
        std::vector<std::int32_t> got(1);
        count.download(got, stream);
        check(cudaStreamSynchronize(stream));
        EXPECT_EQ(got[0], live);
        for (std::uint32_t i = 0; i < requests.size(); ++i)
            expect(rows, static_cast<int>(i * each), static_cast<int>(requests[i].accepted) + 1, static_cast<int>(requests[i].seat), static_cast<int>(requests[i].position));
        compare();
    }
    // A piece of a prompt belongs to one seat, which one word names.
    const auto rows = rowsOf(99);
    features.upload(rows, stream);
    count.upload(std::vector<std::int32_t>{5}, stream);
    owners.upload(std::vector<std::uint32_t>{2, 77, 77, 77, 77, 77, 77, 77}, stream);
    positions.upload(std::vector<std::int32_t>{30, 31, 32, 33, 34, -1, -1, -1}, stream);
    ASSERT_TRUE(single_graph.launch());
    expect(rows, 0, 5, 2, 30);
    compare();
}

/**
 * @test Saving and restoring per-seat verifier rows across Window, HCA and CSA layers restores every rejected row's
 *       ring entry and compressor carry in its own seat while keeping accepted rows and untouched seats unchanged.
 */
TEST(CUDADeepSeekV4DSparkCountedSuffixContract, ServingVerifierSaveAndUndoRestoresRejectedRowsBySeat)
{
    using namespace deepseek4;
    check(cudaSetDevice(0));
    constexpr unsigned seats = 6u, maximumRows = 6u, perSeatRows = 6u, entryBytes = 584u, window = 16u;
    struct LayerGeometry
    {
        unsigned attentionRows, attentionWidth, indexerRows, indexerWidth;
    };
    const std::array<LayerGeometry, 3> specs{{
        {0u, 0u, 0u, 0u},      // Window-only
        {256u, 64u, 0u, 0u},   // HCA (ratio 128 -> stateRows 256)
        {8u, 64u, 8u, 32u},    // CSA (ratio 4 -> stateRows 8, plus indexer)
    }};
    struct LayerBuffers
    {
        std::vector<std::uint8_t> ring;
        std::vector<float> attKV, attScore, idxKV, idxScore;
        std::unique_ptr<DeviceArray<std::uint8_t>> dRing, dSaved;
        std::unique_ptr<DeviceArray<float>> dAttKV, dAttScore, dIdxKV, dIdxScore;
        VerifierUndoLayer desc{};
    };
    CapturedAttention owner;
    const auto stream = owner.stream;
    const DeviceId device = DeviceId::cuda(0);
    std::array<LayerBuffers, 3> layers{};
    std::vector<VerifierUndoLayer> descriptors(specs.size());
    DeviceArray<std::byte> table(deepseek4::cuda::VerifierUndoProgram::tableBytes(specs.size()));
    auto *const deviceTable = reinterpret_cast<VerifierUndoLayer *>(table.data());

    for (std::size_t l = 0; l < specs.size(); ++l)
    {
        auto &b = layers[l];
        const auto &s = specs[l];
        b.ring.resize(std::size_t(seats) * window * entryBytes);
        b.dRing = std::make_unique<DeviceArray<std::uint8_t>>(b.ring.size());
        b.desc.ring = b.dRing->data();
        b.desc.entryBytes = entryBytes;
        b.desc.window = window;
        if (s.attentionRows)
        {
            const std::size_t cells = std::size_t(seats) * s.attentionRows * s.attentionWidth;
            b.attKV.resize(cells);
            b.attScore.resize(cells);
            b.dAttKV = std::make_unique<DeviceArray<float>>(cells);
            b.dAttScore = std::make_unique<DeviceArray<float>>(cells);
            b.desc.attentionKV = b.dAttKV->data();
            b.desc.attentionScore = b.dAttScore->data();
            b.desc.attentionRows = s.attentionRows;
            b.desc.attentionWidth = s.attentionWidth;
        }
        if (s.indexerRows)
        {
            const std::size_t cells = std::size_t(seats) * s.indexerRows * s.indexerWidth;
            b.idxKV.resize(cells);
            b.idxScore.resize(cells);
            b.dIdxKV = std::make_unique<DeviceArray<float>>(cells);
            b.dIdxScore = std::make_unique<DeviceArray<float>>(cells);
            b.desc.indexerKV = b.dIdxKV->data();
            b.desc.indexerScore = b.dIdxScore->data();
            b.desc.indexerRows = s.indexerRows;
            b.desc.indexerWidth = s.indexerWidth;
        }
        b.dSaved = std::make_unique<DeviceArray<std::uint8_t>>(b.desc.bytes(maximumRows));
        b.desc.saved = b.dSaved->data();
        descriptors[l] = b.desc;
        deepseek4::cuda::storeVerifierUndoLayer(b.desc, deviceTable + l, stream);
    }
    check(cudaStreamSynchronize(stream));

    DeviceArray<std::int32_t> positions(maximumRows);
    DeviceArray<std::uint32_t> rowSeats(maximumRows);
    DeviceArray<serving_step::Window> turn(1);
    const std::span<const std::byte> tableView{table.data(), deepseek4::cuda::VerifierUndoProgram::tableBytes(specs.size())};

    EXPECT_THROW((void)deepseek4::cuda::VerifierSaveProgram::prepare(device, deviceTable, specs.size(), positions.data(), 4u, rowSeats.data(), 0u), std::invalid_argument);
    EXPECT_THROW((void)deepseek4::cuda::VerifierSaveProgram::prepare(device, deviceTable, specs.size(), positions.data(), 4u, nullptr, 2u), std::invalid_argument);
    EXPECT_THROW((void)deepseek4::cuda::VerifierUndoProgram::prepareServing(device, descriptors, maximumRows, nullptr, tableView), std::invalid_argument);
    EXPECT_THROW((void)deepseek4::cuda::VerifierUndoProgram::prepareServing(device, {}, maximumRows, turn.data(), tableView), std::invalid_argument);
    EXPECT_THROW((void)deepseek4::cuda::VerifierUndoProgram::prepareServing(device, descriptors, maximumRows, turn.data(), tableView.first(tableView.size() - 1u), perSeatRows),
        std::invalid_argument);
    EXPECT_THROW((void)deepseek4::cuda::VerifierSaveProgram::prepare(device, deviceTable, specs.size(), positions.data(), 6u, rowSeats.data(), seats, 4u),
        std::invalid_argument);

    const auto save4w2 = deepseek4::cuda::VerifierSaveProgram::prepare(device, deviceTable, specs.size(), positions.data(), 4u, rowSeats.data(), seats, 2u);
    const auto save6w2 = deepseek4::cuda::VerifierSaveProgram::prepare(device, deviceTable, specs.size(), positions.data(), 6u, rowSeats.data(), seats, 2u);
    const auto save6w3 = deepseek4::cuda::VerifierSaveProgram::prepare(device, deviceTable, specs.size(), positions.data(), 6u, rowSeats.data(), seats, 3u);
    const auto save6w6 = deepseek4::cuda::VerifierSaveProgram::prepare(device, deviceTable, specs.size(), positions.data(), 6u, rowSeats.data(), seats, 6u);
    const auto undo = deepseek4::cuda::VerifierUndoProgram::prepareServing(device, descriptors, maximumRows, turn.data(), tableView, perSeatRows);

    const auto captureSave = [&](const deepseek4::cuda::VerifierSaveProgram &save) {
        auto graph = std::make_unique<CUDAGraphCapture>(stream, 0);
        EXPECT_TRUE(graph->beginCapture());
        save.record(stream);
        EXPECT_TRUE(graph->endCapture() && graph->instantiate());
        return graph;
    };
    const auto save4w2Graph = captureSave(save4w2), save6w2Graph = captureSave(save6w2), save6w3Graph = captureSave(save6w3),
               save6w6Graph = captureSave(save6w6);
    CUDAGraphCapture undoGraph(stream, 0);
    ASSERT_TRUE(undoGraph.beginCapture());
    undo.record(stream);
    ASSERT_TRUE(undoGraph.endCapture() && undoGraph.instantiate());

    struct Request { std::uint32_t seat, position, accepted; };
    struct Round { unsigned rows, width; std::vector<Request> requests; };
    const std::vector<Round> rounds{
        {6u, 2u, {{4u, 15u, 0u}, {1u, 31u, 1u}, {5u, 0u, 0u}}},
        {6u, 3u, {{2u, 7u, 0u}, {0u, 255u, 2u}}},
        {4u, 2u, {{3u, 14u, 0u}, {5u, 6u, 0u}}},
        {6u, 6u, {{1u, 13u, 2u}}},
        {6u, 6u, {{1u, 19u, 5u}}},
        {6u, 6u, {{4u, 253u, 0u}}},
    };

    const auto writeSlot = [&](LayerBuffers &b, unsigned seat, unsigned pos, std::uint32_t tag) {
        const std::size_t ringOff = (std::size_t(seat) * window + std::size_t(pos % window)) * entryBytes;
        for (std::size_t i = 0; i < entryBytes; ++i)
            b.ring[ringOff + i] = static_cast<std::uint8_t>((tag * 37u + i * 13u + seat * 7u + pos) & 0xffu);
        if (b.desc.attentionRows)
        {
            const std::size_t off = (std::size_t(seat) * b.desc.attentionRows + std::size_t(pos % b.desc.attentionRows)) * b.desc.attentionWidth;
            for (std::size_t i = 0; i < b.desc.attentionWidth; ++i)
            {
                b.attKV[off + i] = static_cast<float>(tag * 100u + seat * 10u + i) * 0.25f;
                b.attScore[off + i] = -static_cast<float>(tag * 100u + pos + i) * 0.125f;
            }
        }
        if (b.desc.indexerRows)
        {
            const std::size_t off = (std::size_t(seat) * b.desc.indexerRows + std::size_t(pos % b.desc.indexerRows)) * b.desc.indexerWidth;
            for (std::size_t i = 0; i < b.desc.indexerWidth; ++i)
            {
                b.idxKV[off + i] = static_cast<float>(tag * 50u + seat * 5u + i) * 0.5f;
                b.idxScore[off + i] = -static_cast<float>(tag * 50u + pos + i) * 0.25f;
            }
        }
    };

    std::uint32_t seed = 1u;
    for (const auto &round : rounds)
    {
        SCOPED_TRACE(::testing::Message() << "rows=" << round.rows << " width=" << round.width << " seed=" << seed);
        // Seed distinct committed state across every layer and seat.
        for (std::size_t l = 0; l < layers.size(); ++l)
        {
            auto &b = layers[l];
            for (std::size_t i = 0; i < b.ring.size(); ++i) b.ring[i] = static_cast<std::uint8_t>((seed * 53u + l * 19u + i * 3u) & 0xffu);
            b.dRing->upload(b.ring, stream);
            for (std::size_t i = 0; i < b.attKV.size(); ++i)
            {
                b.attKV[i] = static_cast<float>((seed * 17u + l * 11u + i) % 1024u) - 512.f;
                b.attScore[i] = static_cast<float>((seed * 29u + l * 7u + i) % 1024u) - 512.f;
            }
            if (b.dAttKV) { b.dAttKV->upload(b.attKV, stream); b.dAttScore->upload(b.attScore, stream); }
            for (std::size_t i = 0; i < b.idxKV.size(); ++i)
            {
                b.idxKV[i] = static_cast<float>((seed * 31u + l * 13u + i) % 512u) - 256.f;
                b.idxScore[i] = static_cast<float>((seed * 41u + l * 5u + i) % 512u) - 256.f;
            }
            if (b.dIdxKV) { b.dIdxKV->upload(b.idxKV, stream); b.dIdxScore->upload(b.idxScore, stream); }
        }
        std::vector<std::int32_t> pos(maximumRows, -999);
        std::vector<std::uint32_t> who(maximumRows, 99u);
        std::vector<serving_step::Window> w(1);
        std::memset(static_cast<void *>(w.data()), 0, sizeof(w[0]));
        w[0].settled = static_cast<std::uint32_t>(round.requests.size());
        w[0].settle_width = round.width;
        for (std::uint32_t i = 0; i < round.requests.size(); ++i)
        {
            const auto &r = round.requests[i];
            w[0].settle_seat[i] = r.seat;
            w[0].settle_row[i] = i * round.width + r.accepted;
            who[i] = r.seat; // One seat per request (matches window.owner); slots >= requests stay poisoned (99).
            for (std::uint32_t d = 0; d < round.width; ++d)
                pos[i * round.width + d] = static_cast<std::int32_t>(r.position + d);
        }
        positions.upload(pos, stream);
        rowSeats.upload(who, stream);
        turn.upload(w, stream);

        // 1. Captured save before the forward mutates committed state.
        auto *saveGraph = round.rows == 4u ? save4w2Graph.get()
            : (round.width == 2u ? save6w2Graph.get() : round.width == 3u ? save6w3Graph.get() : save6w6Graph.get());
        ASSERT_TRUE(saveGraph->launch());

        // 2. Simulate the forward writing all rows (accepted + rejected), while building expected post-undo state.
        std::array<LayerBuffers, 3> expected{};
        for (std::size_t l = 0; l < layers.size(); ++l)
        {
            expected[l].ring = layers[l].ring;
            expected[l].attKV = layers[l].attKV;
            expected[l].attScore = layers[l].attScore;
            expected[l].idxKV = layers[l].idxKV;
            expected[l].idxScore = layers[l].idxScore;
            expected[l].desc = layers[l].desc;
            for (std::uint32_t i = 0; i < round.requests.size(); ++i)
            {
                const auto &r = round.requests[i];
                for (std::uint32_t d = 0; d < round.width; ++d)
                {
                    const std::uint32_t tag = seed * 1000u + static_cast<std::uint32_t>(l) * 100u + i * 10u + d + 1u;
                    writeSlot(layers[l], r.seat, r.position + d, tag);
                    if (d <= r.accepted) writeSlot(expected[l], r.seat, r.position + d, tag);
                }
            }
            layers[l].dRing->upload(layers[l].ring, stream);
            if (layers[l].dAttKV) { layers[l].dAttKV->upload(layers[l].attKV, stream); layers[l].dAttScore->upload(layers[l].attScore, stream); }
            if (layers[l].dIdxKV) { layers[l].dIdxKV->upload(layers[l].idxKV, stream); layers[l].dIdxScore->upload(layers[l].idxScore, stream); }
        }

        // 3. Captured serving undo restores only rejected rows in each request's seat.
        ASSERT_TRUE(undoGraph.launch());
        for (std::size_t l = 0; l < layers.size(); ++l)
        {
            std::vector<std::uint8_t> gotRing(layers[l].ring.size());
            layers[l].dRing->download(gotRing, stream);
            std::vector<float> gotAttKV(layers[l].attKV.size()), gotAttScore(layers[l].attScore.size());
            std::vector<float> gotIdxKV(layers[l].idxKV.size()), gotIdxScore(layers[l].idxScore.size());
            if (layers[l].dAttKV) { layers[l].dAttKV->download(gotAttKV, stream); layers[l].dAttScore->download(gotAttScore, stream); }
            if (layers[l].dIdxKV) { layers[l].dIdxKV->download(gotIdxKV, stream); layers[l].dIdxScore->download(gotIdxScore, stream); }
            check(cudaStreamSynchronize(stream));
            EXPECT_EQ(gotRing, expected[l].ring) << "layer " << l;
            EXPECT_EQ(gotAttKV, expected[l].attKV) << "layer " << l;
            EXPECT_EQ(gotAttScore, expected[l].attScore) << "layer " << l;
            EXPECT_EQ(gotIdxKV, expected[l].idxKV) << "layer " << l;
            EXPECT_EQ(gotIdxScore, expected[l].idxScore) << "layer " << l;
        }
        ++seed;
    }

    // Counted live-row VerifierSaveProgram replay (Issue #163 Stage 2): capture one
    // capacity=6 save graph reading *dLiveRows and per-row reqFirst/rowSeats, then replay
    // ragged live counts (5 rows mixed, then 3 rows mixed, then 6 rows) with poisoned tail slots.
    DeviceArray<std::uint8_t> reqFirst(maximumRows);
    DeviceArray<std::uint32_t> dLiveRows(1);
    const auto saveCounted = deepseek4::cuda::VerifierSaveProgram::prepare(device, deviceTable, specs.size(), positions.data(),
        maximumRows, rowSeats.data(), seats, 1u, reqFirst.data(), dLiveRows.data());
    const auto saveCountedGraph = captureSave(saveCounted);

    struct MixedReq { std::uint32_t seat, position, width, accepted; };
    const std::vector<std::vector<MixedReq>> countedRounds{
        {{4u, 15u, 3u, 1u}, {1u, 31u, 2u, 0u}}, // live = 5 (mixed 3 + 2)
        {{2u, 7u, 1u, 0u}, {0u, 254u, 2u, 0u}}, // live = 3 (mixed 1 + 2)
        {{5u, 10u, 4u, 2u}, {3u, 20u, 2u, 1u}}, // live = 6 (mixed 4 + 2)
    };
    for (const auto &reqs : countedRounds)
    {
        std::uint32_t live = 0u, maxW = 0u;
        for (const auto &r : reqs) { live += r.width; maxW = std::max(maxW, r.width); }
        SCOPED_TRACE(::testing::Message() << "counted live=" << live << " seed=" << seed);
        for (std::size_t l = 0; l < layers.size(); ++l)
        {
            auto &b = layers[l];
            for (std::size_t i = 0; i < b.ring.size(); ++i) b.ring[i] = static_cast<std::uint8_t>((seed * 59u + l * 23u + i * 5u) & 0xffu);
            b.dRing->upload(b.ring, stream);
            for (std::size_t i = 0; i < b.attKV.size(); ++i)
            {
                b.attKV[i] = static_cast<float>((seed * 19u + l * 13u + i) % 1024u) - 512.f;
                b.attScore[i] = static_cast<float>((seed * 31u + l * 7u + i) % 1024u) - 512.f;
            }
            if (b.dAttKV) { b.dAttKV->upload(b.attKV, stream); b.dAttScore->upload(b.attScore, stream); }
            for (std::size_t i = 0; i < b.idxKV.size(); ++i)
            {
                b.idxKV[i] = static_cast<float>((seed * 37u + l * 11u + i) % 512u) - 256.f;
                b.idxScore[i] = static_cast<float>((seed * 43u + l * 3u + i) % 512u) - 256.f;
            }
            if (b.dIdxKV) { b.dIdxKV->upload(b.idxKV, stream); b.dIdxScore->upload(b.idxScore, stream); }
        }
        std::vector<std::int32_t> pos(maximumRows, -999);
        std::vector<std::uint32_t> who(maximumRows, 99u);
        std::vector<std::uint8_t> first(maximumRows, 255u);
        std::vector<serving_step::Window> w(1);
        std::memset(static_cast<void *>(w.data()), 0, sizeof(w[0]));
        w[0].settled = static_cast<std::uint32_t>(reqs.size());
        w[0].settle_width = 0u;
        w[0].settle_max_width = maxW;
        std::uint32_t cursor = 0u;
        for (std::uint32_t i = 0u; i < reqs.size(); ++i)
        {
            const auto &r = reqs[i];
            w[0].settle_seat[i] = r.seat;
            w[0].settle_first[i] = cursor;
            w[0].settle_end[i] = cursor + r.width;
            w[0].settle_row[i] = cursor + r.accepted;
            for (std::uint32_t d = 0u; d < r.width; ++d)
            {
                pos[cursor + d] = static_cast<std::int32_t>(r.position + d);
                who[cursor + d] = r.seat;
                first[cursor + d] = static_cast<std::uint8_t>(cursor);
            }
            cursor += r.width;
        }
        positions.upload(pos, stream);
        rowSeats.upload(who, stream);
        reqFirst.upload(first, stream);
        dLiveRows.upload(std::vector<std::uint32_t>{live}, stream);
        turn.upload(w, stream);

        // 1. Captured counted save reads *dLiveRows and never touches poisoned tail slots [live, 6).
        ASSERT_TRUE(saveCountedGraph->launch());

        // 2. Simulate forward writing every live row and build expected post-undo state.
        std::array<LayerBuffers, 3> expected{};
        for (std::size_t l = 0; l < layers.size(); ++l)
        {
            expected[l].ring = layers[l].ring;
            expected[l].attKV = layers[l].attKV;
            expected[l].attScore = layers[l].attScore;
            expected[l].idxKV = layers[l].idxKV;
            expected[l].idxScore = layers[l].idxScore;
            expected[l].desc = layers[l].desc;
            for (std::uint32_t i = 0; i < reqs.size(); ++i)
            {
                const auto &r = reqs[i];
                for (std::uint32_t d = 0; d < r.width; ++d)
                {
                    const std::uint32_t tag = seed * 1000u + static_cast<std::uint32_t>(l) * 100u + i * 10u + d + 1u;
                    writeSlot(layers[l], r.seat, r.position + d, tag);
                    if (d <= r.accepted) writeSlot(expected[l], r.seat, r.position + d, tag);
                }
            }
            layers[l].dRing->upload(layers[l].ring, stream);
            if (layers[l].dAttKV) { layers[l].dAttKV->upload(layers[l].attKV, stream); layers[l].dAttScore->upload(layers[l].attScore, stream); }
            if (layers[l].dIdxKV) { layers[l].dIdxKV->upload(layers[l].idxKV, stream); layers[l].dIdxScore->upload(layers[l].idxScore, stream); }
        }

        // 3. Undo restores only rejected rows across mixed widths.
        ASSERT_TRUE(undoGraph.launch());
        for (std::size_t l = 0; l < layers.size(); ++l)
        {
            std::vector<std::uint8_t> gotRing(layers[l].ring.size());
            layers[l].dRing->download(gotRing, stream);
            std::vector<float> gotAttKV(layers[l].attKV.size()), gotAttScore(layers[l].attScore.size());
            std::vector<float> gotIdxKV(layers[l].idxKV.size()), gotIdxScore(layers[l].idxScore.size());
            if (layers[l].dAttKV) { layers[l].dAttKV->download(gotAttKV, stream); layers[l].dAttScore->download(gotAttScore, stream); }
            if (layers[l].dIdxKV) { layers[l].dIdxKV->download(gotIdxKV, stream); layers[l].dIdxScore->download(gotIdxScore, stream); }
            check(cudaStreamSynchronize(stream));
            EXPECT_EQ(gotRing, expected[l].ring) << "layer " << l;
            EXPECT_EQ(gotAttKV, expected[l].attKV) << "layer " << l;
            EXPECT_EQ(gotAttScore, expected[l].attScore) << "layer " << l;
            EXPECT_EQ(gotIdxKV, expected[l].idxKV) << "layer " << l;
            EXPECT_EQ(gotIdxScore, expected[l].idxScore) << "layer " << l;
        }
        ++seed;
    }
}
} // namespace llaminar2::test
