/**
 * @file DeepSeekV4PrefillProjectionWaveReplay.inc
 * @brief Restore recorded activation prefixes through the production resident K32/BK64 CUDA wave.
 *
 * The independent control submits the original pack and standalone tensor
 * dispatch. The candidate must preserve the prepared source plus the original
 * activation, scale, and FP32 output bytes while ignoring all inactive rows.
 */
#include "kernels/cuda/gemm/CUDANativeQuantisedResidentBK64.h"
#include "kernels/cuda/gemm/CUDADeviceWorkspace.h"
#include "kernels/cuda/gemm/CUDAQuantisedActivationProducers.h"
#include "kernels/common/NativeQuantisedScaleLoad.h"

extern "C" bool cudaNativeQuantisedPrefill_fp32_withPolicy(const std::int8_t *, const std::uint8_t *,
    llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes, float *, const float *, const std::int32_t *,
    int, int, int, float, float, const float *, const float *, std::uint8_t, std::uint8_t,
    int, void *, CUDAPrefillContext *);

/** @test All registered native sources retain byte-exact capture across dirty partial, empty and regenerated waves. */
TEST_F(DeepSeekV4CUDAKernels, ResidentPrefillProjectionWaveReplay)
{
    namespace backend = llaminar2::cuda::prefill;
    namespace prepared_test = llaminar2::test;
    using llaminar2::DeviceRowRange;
    constexpr int n = 137, canonicalK = 256, q8TailK = 288, capacity = 53;
    constexpr auto packedBlocks = capacity * q8TailK / 32;
    constexpr std::uint64_t generation = 17u;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));
    DeviceBuffer<float> input(capacity * q8TailK), scales(packedBlocks + 2), output(capacity * n + 2);
    DeviceBuffer<float> partial(packedBlocks * n);
    DeviceBuffer<std::int8_t> codes(capacity * q8TailK + 32);
    DeviceBuffer<std::int32_t> count(3), sums(packedBlocks);
    const std::vector<std::int8_t> dirtyCodes(codes.count, std::int8_t{-125});
    const std::vector<float> dirtyScales(scales.count, -1684.25f), dirtyOutput(output.count, -1599.75f);
    const std::unique_ptr<CUDAPrefillContext, decltype(&cudaPrefillContext_destroy)> context(
        cudaPrefillContext_create(ordinal), cudaPrefillContext_destroy);
    ASSERT_TRUE(context);
    cudaPrefillContext_bindWorkspace(context.get(), partial.data, partial.count * sizeof(float));
    const auto reset = [&] {
        upload(codes, dirtyCodes);
        upload(scales, dirtyScales);
        upload(output, dirtyOutput);
    };
    for (const auto &format : prepared_test::quantizedVerifierFormats())
    {
        SCOPED_TRACE(format.label);
        // Q8_0 admits a single K32 block in the last K64 tile. Its direct
        // copy must not read the nonexistent second payload or scale plane.
        const int k = format.device_execution_codebook_id == 19u ? q8TailK : canonicalK;
        auto source = format.create({n, std::size_t(k)}, 91711u);
        auto prepared = prepared_test::makeGpuPreparedGemm(source.get(), device, std::string("dsv4.qfn.prefill.wave.") + format.label);
        llaminar2::DeviceNativeQuantisedMatrixDesc weights;
        ASSERT_TRUE(prepared.kernel->inspectPreparedNativeQuantisedMatrixDesc(weights));
        ASSERT_EQ(weights.codebook_id, format.device_execution_codebook_id);
        const auto live = DeviceRowRange::deviceCounted(capacity, count.data + 1);
        EXPECT_THROW((void)backend::ResidentBK64WaveProgram::prepare(device, live, weights, input.data, output.data + 1,
            {codes.data + 1, std::size_t(capacity * k)}, {scales.data + 1, packedBlocks}, generation), std::invalid_argument);
        EXPECT_THROW((void)backend::ResidentBK64WaveProgram::prepare(device, live.slice(1, capacity - 1),
            weights, input.data, output.data + 1, {codes.data + 16, std::size_t(capacity * k)},
            {scales.data + 1, packedBlocks}, generation), std::invalid_argument);
        const auto wave = backend::ResidentBK64WaveProgram::prepare(device, live, weights, input.data, output.data + 1,
            {codes.data + 16, std::size_t(capacity * k)}, {scales.data + 1, packedBlocks}, generation);
        EXPECT_THROW(wave.record(stream_, generation + 1u), std::invalid_argument);
        llaminar2::CUDAGraphCapture capture(stream_, ordinal);
        ASSERT_TRUE(capture.beginCapture());
        wave.record(stream_, generation);
        ASSERT_TRUE(capture.endCapture());
        EXPECT_EQ(capture.computeNodeCount(), 2u);
        ASSERT_TRUE(capture.instantiate());
        EXPECT_EQ(capture.loweredLiveLaunchSiteCount(), 1u);
        unsigned frame = 0u;
        for (const int rows : {53, 19, 0, 1, 53, 0, 35})
        {
            SCOPED_TRACE(rows);
            upload(input, randomVector(input.count, 347u + frame++, 0.075f));
            reset();
            if (rows)
            {
                ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwiseWithSums(input.data, codes.data + 16,
                    scales.data + 1, sums.data, rows, k, ordinal, stream_));
                ASSERT_TRUE(cudaNativeQuantisedPrefill_fp32_withPolicy(codes.data + 16, weights.payload,
                    llaminar2::native_quantised_scale::metadataPlanes(weights), output.data + 1, scales.data + 1,
                    sums.data, rows, n, k, 1.0f, 0.0f, nullptr, nullptr, weights.codebook_id,
                    weights.arithmeticPolicyCodebookId(), ordinal, stream_, context.get()));
            }
            const auto codeReference = download(codes);
            const auto scaleReference = download(scales);
            const auto outputReference = download(output);
            reset();
            constexpr std::int32_t guard = 2039832847;
            upload(count, std::vector<std::int32_t>{guard, rows, guard});
            ASSERT_TRUE(capture.launch());
            const auto actual = download(output);
            const auto scaleActual = download(scales);
            EXPECT_EQ(download(codes), codeReference);
            EXPECT_EQ(std::memcmp(scaleActual.data(), scaleReference.data(), scaleActual.size() * sizeof(float)), 0);
            EXPECT_EQ(std::memcmp(actual.data(), outputReference.data(), actual.size() * sizeof(float)), 0);
            EXPECT_EQ(download(count), (std::vector<std::int32_t>{guard, rows, guard}));
            EXPECT_EQ(actual.front(), dirtyOutput.front());
            EXPECT_TRUE(std::equal(actual.begin() + 1 + rows * n, actual.end(), dirtyOutput.begin() + 1 + rows * n));
        }
    }
}
