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
#include "kernels/cuda/gemm/CUDADSparkCommittedQ8Projection.h"
#include "kernels/cuda/gemm/CUDADeviceWorkspace.h"
#include "kernels/cuda/gemm/CUDAQuantisedActivationProducers.h"
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <algorithm>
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

/** @test The actual FC/KV geometries retain physical planes while replaying only the nonzero live suffix. */
TEST(CUDADeepSeekV4DSparkCountedSuffixContract, PitchedQ8ProjectionsMatchFixedOriginal)
{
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
        RecordProperty(n == 512 ? "KVPartitionPlanes" : "FCPartitionPlanes", schedule.partialElements() ? schedule.partitions() : 1);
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
        CUDAGraphCapture graph(stream, 0);
        ASSERT_TRUE(graph.beginCapture());
        recordDSparkCommittedQ8Activation(rows, pack, 0, stream);
        recordDSparkCommittedQ8Contraction(rows, schedule, contract, 0, stream);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), static_cast<unsigned>(schedule.deferredSites()));
        cudaPrefillContext_bindWorkspace(fixedPrefill.get(), refPartials.data() + floatsGuard, schedule.partialElements() * sizeof(float));

        for (const int count : {181, 7, 0, 1, 181})
        {
            SCOPED_TRACE(count);
            const int used = std::min(count, packed), start = count - used;
            live.upload({&count, 1}, stream);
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
} // namespace llaminar2::test
