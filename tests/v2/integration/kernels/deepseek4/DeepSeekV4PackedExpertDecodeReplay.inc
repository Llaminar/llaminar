/**
 * @file DeepSeekV4PackedExpertDecodeReplay.inc
 * @brief Verify resident exact-row expert tiles against the original standalone decode pipeline.
 */
#include "DeepSeekV4PackedExpertDecodeReplay.h"
#include "kernels/cuda/moe/CUDAMoEBatchInvariantPolicy.h"

extern "C"
{
    bool cudaMoE_grouped_gate_up_native_quantised_decode_table_kpart(const float *,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *, const llaminar2::DeviceNativeQuantisedMatrixDesc *,
        const int *, float *const *, float *const *, std::int8_t *, float *, bool, float *, float *,
        int, int, int, int, std::uint8_t, int, int, void *, llaminar2::CUDAMoESwiGLUPublication);
    bool cudaMoE_grouped_swiglu_down_native_quantised_decode_table_kpart(const float *const *, const float *const *,
        const llaminar2::DeviceNativeQuantisedMatrixDesc *, const int *, const float *, std::int8_t *, float *, float *,
        float *, float *, int, int, int, int, std::uint8_t, int, int, void *, llaminar2::CUDAMoEDecodeDownInput, float);
}

/** @test Replay original prepared formats through the gate clamp, K32 publication and original Down fold. */
TEST_F(DeepSeekV4CUDAKernels, ResidentPackedExpertDecodeReplay)
{
    using llaminar2::DeviceNativeQuantisedMatrixDesc;
    namespace fixture = llaminar2::test;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));
    constexpr int hidden = 1024, guard = 16;
    constexpr int gateParts = llaminar2::CUDAMoEBatchInvariantPolicy::gate_up_k_partitions;
    constexpr int downParts = llaminar2::CUDAMoEBatchInvariantPolicy::down_k_partitions;
    DeviceBuffer<float> hiddenOwner(hidden), hiddenScales(hidden / 32), weight(1), down(hidden + 2 * guard);
    DeviceBuffer<std::int8_t> hiddenCodes(hidden);
    DeviceBuffer<int> expertId(1);
    DeviceBuffer<DeviceNativeQuantisedMatrixDesc> gateTable(1), upTable(1), downTable(1);
    upload(expertId, std::vector<int>{0});
    // The full format inventory uses deliberately non-QFN shapes. At 256
    // intermediate columns original Down is direct K32. At 768 it is split-K.
    for (const int intermediate : {256, 768})
    {
        SCOPED_TRACE(intermediate);
        DeviceBuffer<float> gatePartials(intermediate * gateParts), upPartials(intermediate * gateParts);
        DeviceBuffer<float> downPartials(hidden * downParts), swigluScales(intermediate / 32 + 2 * guard);
        DeviceBuffer<std::int8_t> swigluCodes(intermediate + 2 * guard);
        const std::vector<float> dirtyDown(down.count, -1309.5f), dirtyScales(swigluScales.count, -321.0f);
        const std::vector<std::int8_t> dirtyCodes(swigluCodes.count, -128);
        const auto reset = [&] { upload(down, dirtyDown); upload(swigluScales, dirtyScales); upload(swigluCodes, dirtyCodes); };
        for (const auto &format : fixture::quantizedVerifierFormats())
        {
            SCOPED_TRACE(format.label);
            auto g = format.create({intermediate, hidden}, 597);
            auto u = format.create({intermediate, hidden}, 598);
            auto d = format.create({hidden, intermediate}, 599);
            auto gateGemm = fixture::makeGpuPreparedGemm(g.get(), device, "dsv4.qfn.decode.expert.gate");
            auto upGemm = fixture::makeGpuPreparedGemm(u.get(), device, "dsv4.qfn.decode.expert.up");
            auto downGemm = fixture::makeGpuPreparedGemm(d.get(), device, "dsv4.qfn.decode.expert.down");
            fixture::PackedExpertDecodeReplayBinding b{.hiddenCodes = hiddenCodes.data,
                .hiddenScales = hiddenScales.data, .swigluCodes = swigluCodes.data + guard,
                .swigluScales = swigluScales.data + guard, .downResult = down.data + guard};
            ASSERT_TRUE(gateGemm.kernel->inspectPreparedNativeQuantisedMatrixDesc(b.gate));
            ASSERT_TRUE(upGemm.kernel->inspectPreparedNativeQuantisedMatrixDesc(b.up));
            ASSERT_TRUE(downGemm.kernel->inspectPreparedNativeQuantisedMatrixDesc(b.down));
            upload(gateTable, std::vector{b.gate});
            upload(upTable, std::vector{b.up});
            upload(downTable, std::vector{b.down});
            for (const bool preweighted : {true, false})
            {
                // The original unweighted split-K publication control is
                // unambiguous in the broad lane, with no narrow-direct arm.
                if (!preweighted && intermediate / 32 <= downParts) continue;
                SCOPED_TRACE(preweighted);
                b.routeWeight = preweighted ? weight.data : nullptr;
                b.operandLimit = preweighted ? 0.75f : 0.0f;
                unsigned blocks = 0;
                CUDA_OK(fixture::preparePackedExpertDecodeReplay(ordinal, b, blocks));
                llaminar2::CUDAGraphCapture candidate(stream_, ordinal), original(stream_, ordinal);
                ASSERT_TRUE(candidate.beginCapture());
                CUDA_OK(fixture::recordPackedExpertDecodeReplay(stream_, b, blocks));
                ASSERT_TRUE(candidate.endCapture());
                EXPECT_EQ(candidate.computeNodeCount(), 1u);
                ASSERT_TRUE(candidate.instantiate());
                ASSERT_TRUE(original.beginCapture());
                ASSERT_TRUE(cudaMoE_grouped_gate_up_native_quantised_decode_table_kpart(hiddenOwner.data,
                    gateTable.data, upTable.data, expertId.data, nullptr, nullptr, hiddenCodes.data,
                    hiddenScales.data, true, gatePartials.data, upPartials.data, 1, intermediate, hidden, 1,
                    b.gate.codebook_id, gateParts, ordinal, stream_, {b.swigluCodes, b.swigluScales, b.operandLimit}));
                ASSERT_TRUE(cudaMoE_grouped_swiglu_down_native_quantised_decode_table_kpart(nullptr, nullptr,
                    downTable.data, expertId.data, b.routeWeight, b.swigluCodes, b.swigluScales,
                    downPartials.data, nullptr, b.downResult, 1, hidden, intermediate, 1, b.down.codebook_id,
                    downParts, ordinal, stream_, llaminar2::CUDAMoEDecodeDownInput::PublishedSwiGLU, b.operandLimit));
                ASSERT_TRUE(original.endCapture() && original.instantiate());
                for (const int frame : {1, 2, 1})
                {
                    SCOPED_TRACE(frame);
                    std::vector<std::int8_t> codes(hidden);
                    for (int i = 0; i < hidden; ++i) codes[i] = static_cast<std::int8_t>((i * 11 + frame * 113) % 253 - 126);
                    upload(hiddenCodes, codes);
                    upload(hiddenScales, std::vector<float>(hiddenScales.count, frame * 0.00024f));
                    upload(weight, std::vector<float>{frame * 0.1297f});
                    reset();
                    ASSERT_TRUE(original.launch());
                    const auto refCodes = download(swigluCodes);
                    const auto refScales = download(swigluScales);
                    const auto refDown = download(down);
                    reset();
                    ASSERT_TRUE(candidate.launch());
                    EXPECT_EQ(download(swigluCodes), refCodes);
                    const auto actualScales = download(swigluScales), actualDown = download(down);
                    EXPECT_EQ(std::memcmp(actualScales.data(), refScales.data(), refScales.size() * sizeof(float)), 0);
                    EXPECT_EQ(std::memcmp(actualDown.data(), refDown.data(), refDown.size() * sizeof(float)), 0);
                    EXPECT_TRUE(std::equal(actualDown.begin(), actualDown.begin() + guard, dirtyDown.begin()));
                    EXPECT_TRUE(std::equal(actualDown.end() - guard, actualDown.end(), dirtyDown.end() - guard));
                }
            }
        }
    }
}
