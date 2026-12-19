/**
 * @file DeepSeekV4DecodeOutputReplay.inc
 * @brief Captured original-vs-resident attention output replay with prepared CUDA formats.
 *
 * Included by Test__DeepSeekV4CUDAKernels.cpp to use its original exact-stream
 * fixture. The complete writer and TP partial producer must publish the same
 * projection bytes, but only the complete writer may update the HC trunk.
 */
#include "../../../utils/GpuPreparedGemmHarness.h"
#include "../../../utils/QuantizedVerifierFormats.h"
#include "kernels/common/FloatingPointVerifierLaunch.h"
#include "kernels/common/NativeQuantisedScaleLoad.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeOutput.h"
#include "kernels/cuda/gemm/CUDADeviceWorkspace.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmKernel.h"

extern "C"
{
    bool cudaQuantGemm_quantizeActivationsBlockwise(const float *, std::int8_t *, float *, int, int, int, void *);
    bool cudaNativeQuantisedGemvTuned_fp32_withPolicy(const std::int8_t *, const std::uint8_t *,
        llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes, float *, const float *, int, int,
        float, float, const float *, const float *, std::uint8_t, std::uint8_t, int, void *, CUDAGemvContext *,
        CUDARowMajorWeights **);
    bool cudaFp32_stage_batched_projection_pointers(const float **, const float **, float **,
        const float *const *, const float *const *, float *const *, int, int, void *);
}

/** @test The retained local output/HC component keeps original bytes and records one actual cooperative kernel. */
TEST_F(DeepSeekV4CUDAKernels, DecodeOutputProjectionAndHCReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));
    const auto replayWidth = [&](int width) {
    SCOPED_TRACE(width);
    constexpr int groups = 4, rank = 64, k = groups * rank, n = 137, hc = 4;
    constexpr std::size_t packBytes = k + (k / 32) * sizeof(float), guard = 16;
    const RowExtent row{1, nullptr};
    DeviceBuffer<float> input(groups * width), low(k + 2), projection(n + 2), trunk(hc * n + 2), post(hc), comb(hc * hc);
    DeviceBuffer<float> aFloat(k * width), bFloat(n * k), partial(n * (k / 32));
    DeviceBuffer<std::uint16_t> aBF16(k * width), b16(n * k);
    DeviceBuffer<std::uint8_t> aQ8(k * (width / 32) * math::kQ8BlockBytes), pack(packBytes + 2 * guard);
    DeviceBuffer<const float *> aRefs(1), bRefs(1);
    DeviceBuffer<float *> cRefs(1);
    constexpr int rawWindow = 11;
    const PackedKVEntryFormat rawFormat{128, 64};
    DeviceBuffer<float> rawKV(rawFormat.headDim);
    DeviceBuffer<std::int32_t> rawPos(1);
    DeviceBuffer<std::uint8_t> rawRing(rawWindow * rawFormat.entryBytes() + 16);
    const std::vector<std::uint8_t> rawGuard(rawRing.count, 0xD6);
    auto kv = randomVector(rawKV.count, 856, 0.125f);
    qat::apply(ActivationQuant::FP8NopeBF16Rope, kv.data(), rawFormat.headDim, rawFormat.ropeDim);
    upload(rawKV, kv);
    const RawStoreArgs raw{row, rawFormat, rawWindow, rawPos.data, rawKV.data, rawRing.data + 8};
    const auto aF = randomVector(aFloat.count, 814, 0.075f);
    const auto bF = randomVector(bFloat.count, 836, 0.05f);
    const auto coefficients = randomVector(comb.count, 924, 0.25f);
    const std::vector<float> gains{0.25f, -0.5f, -0.0f, 0.125f};
    upload(aFloat, aF);
    upload(bFloat, bF);
    upload(post, gains);
    upload(comb, coefficients);
    std::vector<std::uint16_t> aBits(aBF16.count);
    for (std::size_t i = 0; i < aBits.size(); ++i)
        aBits[i] = static_cast<std::uint16_t>(qat::bitsOf(aF[i]) >> 16);
    upload(aBF16, aBits);
    std::vector<std::uint8_t> q8(aQ8.count);
    for (std::size_t block = 0; block < q8.size() / math::kQ8BlockBytes; ++block)
    {
        auto *const item = q8.data() + block * math::kQ8BlockBytes;
        item[0] = 0u;
        item[1] = 0x24u;
        for (std::size_t byte = 2; byte < math::kQ8BlockBytes; ++byte)
            item[byte] = static_cast<std::uint8_t>(block * 7u + byte * 21u);
    }
    upload(aQ8, q8);
    const std::vector<std::uint8_t> packGuard(pack.count, 0x5du);
    const std::vector<float> lowGuard(low.count, -1503.125f), projectionGuard(projection.count, -901.125f);
    std::unique_ptr<CUDAGemvContext, decltype(&cudaGemvContext_destroy)> gemv(cudaGemvContext_create(ordinal), cudaGemvContext_destroy);
    ASSERT_TRUE(gemv);
    cudaGemvContext_bindWorkspace(gemv.get(), partial.data, partial.count * sizeof(float));

    const auto run = [&](WeightFormat aFormat, const void *aWeight, backend::DecodeProjectionWeights weights) {
        SCOPED_TRACE(static_cast<int>(aFormat));
        const bool usesNative = std::holds_alternative<backend::NativeDecodeProjection>(weights);
        const GroupedProjectionArgs a{row, groups, rank, width, aFormat, aWeight, input.data, low.data + 1};
        const HCWriteArgs write{row, hc, n, projection.data + 1, post.data, comb.data, trunk.data + 1, trunk.data + 1};
        const backend::DecodeOutputBinding binding{a, weights, projection.data + 1, write,
            usesNative ? std::span<std::int8_t>{reinterpret_cast<std::int8_t *>(pack.data + guard), k}
                       : std::span<std::int8_t>{},
            usesNative ? std::span<float>{reinterpret_cast<float *>(pack.data + guard + k), k / 32}
                       : std::span<float>{}};
        const auto program = backend::DecodeOutputProgram::prepare(device, binding, 7u,
            llaminar2::NativeCoResidencyReservation::none());
        ASSERT_GT(program.blocks(), 0u);
        EXPECT_THROW(program.record(stream_, 8u), std::logic_error);
        const backend::AttentionOutputPartialBinding partialBinding{a, weights,
            {binding.projection, n}, n, binding.codes, binding.scales, raw};
        const auto partialProgram = backend::DecodeOutputProgram::preparePartial(device, partialBinding, 7u,
            llaminar2::NativeCoResidencyReservation::none());
        auto invalid = partialBinding;
        invalid.partial = invalid.partial.first(n - 1);
        EXPECT_THROW((void)backend::DecodeOutputProgram::preparePartial(device, invalid, 7u,
            llaminar2::NativeCoResidencyReservation::none()), std::invalid_argument);
        auto noRaw = partialBinding;
        noRaw.raw.reset();
        const auto noRawProgram = backend::DecodeOutputProgram::preparePartial(device, noRaw, 7u,
            llaminar2::NativeCoResidencyReservation::none());
        EXPECT_NE(program.captureIdentity(), partialProgram.captureIdentity());
        llaminar2::CUDAGraphCapture control(stream_, ordinal), candidate(stream_, ordinal), partialOnly(stream_, ordinal),
            partialWithoutRaw(stream_, ordinal);
        ASSERT_TRUE(control.beginCapture());
        gpu_->groupedProjection(a, stream_);
        if (const auto *native = std::get_if<backend::NativeDecodeProjection>(&weights))
        {
            auto *const codes = reinterpret_cast<std::int8_t *>(pack.data + guard);
            auto *const scales = reinterpret_cast<float *>(pack.data + guard + k);
            const auto &w = native->weights;
            ASSERT_TRUE(cudaQuantGemm_quantizeActivationsBlockwise(a.output, codes, scales, 1, k, ordinal, stream_));
            ASSERT_TRUE(cudaNativeQuantisedGemvTuned_fp32_withPolicy(codes, w.payload,
                llaminar2::native_quantised_scale::metadataPlanes(w), binding.projection, scales, n, k, 1.0f, 0.0f,
                nullptr, nullptr, w.codebook_id, w.arithmeticPolicyCodebookId(), ordinal, stream_, gemv.get(), nullptr));
        }
        else
        {
            const auto &d = std::get<backend::FloatingDecodeProjection>(weights);
            using Encoding = backend::FloatingDecodeProjection::Encoding;
            const float *hostA[]{a.output};
            const float *hostB[]{static_cast<const float *>(d.weights)};
            float *hostC[]{binding.projection};
            ASSERT_TRUE(cudaFp32_stage_batched_projection_pointers(aRefs.data, bRefs.data, cRefs.data,
                hostA, hostB, hostC, 1, ordinal, stream_));
            if (d.encoding == Encoding::FP32)
                ASSERT_TRUE(cudaFp32_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data, 1, n, k, 1, ordinal, stream_));
            else
                ASSERT_TRUE(cudaFp32x16_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data, 1, n, k, 1,
                    d.encoding == Encoding::BF16 ? 1 : 0, ordinal, stream_));
        }
        gpu_->hcWrite(write, stream_);
        gpu_->rawStore(raw, stream_);
        ASSERT_TRUE(control.endCapture());
        ASSERT_TRUE(candidate.beginCapture());
        program.record(stream_, 7u);
        ASSERT_TRUE(candidate.endCapture());
        ASSERT_EQ(candidate.computeNodeCount(), 1u);
        std::size_t count = 0u;
        CUDA_OK(cudaGraphGetNodes(candidate.graph(), nullptr, &count));
        ASSERT_EQ(count, 1u);
        cudaGraphNode_t node{};
        CUDA_OK(cudaGraphGetNodes(candidate.graph(), &node, &count));
        cudaKernelNodeParams params{};
        CUDA_OK(cudaGraphKernelNodeGetParams(node, &params));
        EXPECT_EQ(params.gridDim.x, program.blocks());
        EXPECT_EQ(params.gridDim.y, 1u);
        EXPECT_EQ(params.gridDim.z, 1u);
        cudaKernelNodeAttrValue cooperative{};
        CUDA_OK(cudaGraphKernelNodeGetAttribute(node, cudaKernelNodeAttributeCooperative, &cooperative));
        EXPECT_NE(cooperative.cooperative, 0);
        ASSERT_TRUE(partialOnly.beginCapture());
        partialProgram.record(stream_, 7u);
        ASSERT_TRUE(partialOnly.endCapture());
        EXPECT_EQ(partialOnly.computeNodeCount(), 1u);
        ASSERT_TRUE(partialWithoutRaw.beginCapture());
        noRawProgram.record(stream_, 7u);
        ASSERT_TRUE(partialWithoutRaw.endCapture());
        EXPECT_EQ(partialWithoutRaw.computeNodeCount(), 1u);
        ASSERT_TRUE(control.instantiate() && candidate.instantiate() && partialOnly.instantiate() && partialWithoutRaw.instantiate());

        for (const int seed : {446, 0, 488, 446})
        {
            SCOPED_TRACE(seed);
            const auto activation = seed ? randomVector(input.count, seed, 0.15f) : std::vector<float>(input.count, 0.0f);
            const auto initial = randomVector(trunk.count, seed + 7, 0.31f);
            const auto replay = [&](auto &graph) {
                upload(input, activation);
                upload(low, lowGuard);
                upload(projection, projectionGuard);
                upload(trunk, initial);
                upload(pack, packGuard);
                upload(rawPos, std::vector<std::int32_t>{seed});
                upload(rawRing, rawGuard);
                EXPECT_TRUE(graph.launch());
                return std::tuple{download(low), download(projection), download(trunk), download(pack), download(rawRing)};
            };
            const auto [lowA, projectionA, trunkA, packA, rawA] = replay(control);
            const auto [lowB, projectionB, trunkB, packB, rawB] = replay(candidate);
            const auto [lowPartial, projectionPartial, trunkPartial, packPartial, rawPartial] = replay(partialOnly);
            EXPECT_EQ(rawB, rawGuard);
            EXPECT_NE(rawA, rawGuard);
            EXPECT_EQ(rawPartial, rawA);
            const auto [lowNoRaw, projectionNoRaw, trunkNoRaw, packNoRaw, noRawRing] = replay(partialWithoutRaw);
            EXPECT_EQ(noRawRing, rawGuard);
            const auto bytesMatch = [](const auto &lhs, const auto &rhs) {
                return std::memcmp(lhs.data(), rhs.data(), lhs.size() * sizeof(lhs.front())) == 0;
            };
            EXPECT_TRUE(bytesMatch(lowA, lowB));
            EXPECT_TRUE(bytesMatch(projectionA, projectionB));
            EXPECT_TRUE(bytesMatch(trunkA, trunkB));
            EXPECT_TRUE(bytesMatch(packA, packB));
            EXPECT_TRUE(bytesMatch(lowA, lowPartial));
            EXPECT_TRUE(bytesMatch(projectionA, projectionPartial));
            EXPECT_TRUE(bytesMatch(packA, packPartial));
            EXPECT_TRUE(bytesMatch(initial, trunkPartial)) << "HC must wait for the real graph TP sum";
            EXPECT_TRUE(bytesMatch(lowPartial, lowNoRaw));
            EXPECT_TRUE(bytesMatch(projectionPartial, projectionNoRaw));
            EXPECT_TRUE(bytesMatch(packPartial, packNoRaw));
            EXPECT_TRUE(bytesMatch(initial, trunkNoRaw));
            EXPECT_EQ(lowB.front(), lowGuard.front());
            EXPECT_EQ(lowB.back(), lowGuard.back());
            EXPECT_EQ(projectionB.front(), projectionGuard.front());
            EXPECT_EQ(projectionB.back(), projectionGuard.back());
            EXPECT_EQ(trunkB.front(), initial.front());
            EXPECT_EQ(trunkB.back(), initial.back());
            EXPECT_TRUE(std::equal(packB.begin(), packB.begin() + guard, packGuard.begin()));
            EXPECT_TRUE(std::equal(packB.end() - guard, packB.end(), packGuard.end() - guard));
        }
    };

    if (width == 4096)
    {
        using Encoding = backend::FloatingDecodeProjection::Encoding;
        std::vector<std::uint16_t> native(b16.count);
        for (std::size_t i = 0; i < native.size(); ++i)
            native[i] = static_cast<std::uint16_t>(qat::bitsOf(bF[i]) >> 16);
        upload(b16, native);
        ASSERT_NO_FATAL_FAILURE(run(WeightFormat::BF16, aBF16.data,
            backend::FloatingDecodeProjection{Encoding::BF16, b16.data, n, k}));
        return;
    }
    for (const auto &format : llaminar2::test::quantizedVerifierFormats())
    {
        SCOPED_TRACE(format.label);
        auto source = format.create({n, k}, 933);
        auto prepared = llaminar2::test::makeGpuPreparedGemm(source.get(), device, std::string("dsv4.qfn.wo.") + format.label);
        llaminar2::DeviceNativeQuantisedMatrixDesc descriptor;
        ASSERT_TRUE(prepared.kernel->inspectPreparedNativeQuantisedMatrixDesc(descriptor));
        ASSERT_NO_FATAL_FAILURE(run(WeightFormat::Q8_0, aQ8.data, backend::NativeDecodeProjection{descriptor}));
    }
    using Encoding = backend::FloatingDecodeProjection::Encoding;
    ASSERT_NO_FATAL_FAILURE(run(WeightFormat::FP32, aFloat.data, backend::FloatingDecodeProjection{Encoding::FP32, bFloat.data, n, k}));
    for (const auto weight : {Encoding::FP16, Encoding::BF16})
    {
        std::vector<std::uint16_t> native(b16.count);
        for (std::size_t i = 0; i < native.size(); ++i)
            native[i] = weight == Encoding::BF16 ? static_cast<std::uint16_t>(qat::bitsOf(bF[i]) >> 16) :
                static_cast<std::uint16_t>(0x2c00u | ((i * 13u) & 0x03ffu) | ((i & 1u) << 15));
        upload(b16, native);
        ASSERT_NO_FATAL_FAILURE(run(WeightFormat::BF16, aBF16.data, backend::FloatingDecodeProjection{weight, b16.data, n, k}));
    }
    };
    // 160 exercises one four-step packet and one ordered tail step in every format.
    ASSERT_NO_FATAL_FAILURE(replayWidth(160));
    ASSERT_NO_FATAL_FAILURE(replayWidth(4096));
}
