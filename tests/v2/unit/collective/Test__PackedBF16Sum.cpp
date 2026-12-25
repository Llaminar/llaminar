/** @file Test__PackedBF16Sum.cpp
 * @brief Admission and captured-identity contracts for an already packed projection.
 * Device-free: never dereference the simulated row publication or submit communication.
 */
#include "collective/NativeCollectiveRowsContract.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "mocks/MockLocalTPContext.h"
#include "tensors/TensorClasses.h"
#include <gtest/gtest.h>

using namespace llaminar2;

/** @test An FP32 allocation is not permission to cast its packed payload or alter its live extent. */
TEST(NativeCollectiveRows, PackedBF16SumRetainsOnlyTheCountedInPlaceNativeSum)
{
    const auto *count = reinterpret_cast<const std::int32_t *>(4096);
    auto *receipt = reinterpret_cast<unsigned long long *>(8192);
    auto *bank = reinterpret_cast<void *>(0x10000000);
    auto *other = reinterpret_cast<void *>(0x30000000);
    auto *stream = reinterpret_cast<void *>(4096);
    using Type = CollectiveDataType;
    using Op = NativeRowCollective;
    for (int rows : {1, 257, 12288, 16384})
    {
        const auto plain = NativeCollectiveRows(DeviceRowRange::deviceCounted(rows, count), 4096).withPayloadReceipt(receipt);
        const auto packed = plain.packedBF16Sum();
        EXPECT_EQ(plain.payload(), NativeRowPayload::Tensor);
        EXPECT_EQ(packed.payload(), NativeRowPayload::PackedBF16Sum);
        EXPECT_EQ(packed.rows().captureIdentity(), plain.rows().captureIdentity());
        EXPECT_EQ(packed.payloadReceipt(), receipt);
        EXPECT_EQ(packed.bankElements(), std::size_t(rows) * 4096);
        EXPECT_THROW((void)packed.packedBF16Sum(), std::invalid_argument);
        EXPECT_THROW((void)NativeCollectiveRows(DeviceRowRange::fullyActive(rows), 4096).packedBF16Sum(), std::invalid_argument);
        for (int live : {rows, 0, 1, rows - 1, rows}) EXPECT_EQ(packed.rows().activeRowsFor(live), live);
        for (int degree : {2, 3, 7, 8, 17})
            for (int rank = 0; rank < degree; ++rank)
                for (auto op : {Op::AllReduce, Op::ReduceScatter, Op::AllGather})
                    for (auto reduction : {CollectiveOp::ALLREDUCE_SUM, CollectiveOp::ALLREDUCE_MIN,
                                           CollectiveOp::ALLREDUCE_MAX, CollectiveOp::ALLGATHER})
                        for (auto type : {Type::BFLOAT16, Type::FLOAT16, Type::FLOAT32, Type::INT8, Type::INT32})
                            for (void *dest : {bank, other})
                                EXPECT_EQ(nativeCollectiveRowsValid(op, bank, dest, packed, type, reduction, degree, rank, stream),
                                    op == Op::AllReduce && reduction == CollectiveOp::ALLREDUCE_SUM &&
                                    type == Type::BFLOAT16 && dest == bank);
    }
}

/** @test Invalid rebinding cannot invalidate a previously admitted producer or replace its capture key. */
TEST(NativeCollectiveRows, PackedProducerCannotLoseItsImageDuringRebind)
{
    test::MockLocalTPContext ctx;
    ctx.setBackend(CollectiveBackendType::NCCL);
    ctx.setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});
    FP32Tensor bank{{17, 32}, DeviceId::cpu()};
    const auto rows = [](std::uintptr_t owner) {
        return NativeCollectiveRows(DeviceRowRange::deviceCounted(17, reinterpret_cast<const int *>(owner)), 32);
    };
    TPAllreduceStage::Params p;
    p.device_id = DeviceId::cuda(0);
    p.tp_ctx = &ctx;
    p.sideband_device_index = 0;
    p.tensor = &bank;
    p.tensor_buffer_id = BufferId::ATTN_PROJ;
    p.count = 17 * 32;
    p.arithmetic_policy = TPAllreduceArithmeticPolicy::NativeCollective;
    p.precision = "fp32";
    p.live_rows = rows(4096);
    TPAllreduceStage stage(p);
    const auto plain = stage.graphCaptureVariantSignature();
    p.live_rows = rows(4096).packedBF16Sum();
    p.precision = "bf16";
    stage.setParams(p);
    const auto original = stage.graphCaptureVariantSignature();
    EXPECT_NE(original, plain);
    EXPECT_EQ(original, TPAllreduceStage(p).graphCaptureVariantSignature());
    const auto reject = [&](auto mutate) {
        auto invalid = p;
        mutate(invalid);
        EXPECT_THROW((void)TPAllreduceStage(invalid), std::invalid_argument);
        EXPECT_THROW(stage.setParams(invalid), std::invalid_argument);
        EXPECT_EQ(stage.graphCaptureVariantSignature(), original);
    };
    reject([](auto &v) { v.precision = "fp32"; });
    reject([](auto &v) { v.precision = "fp16"; });
    reject([](auto &v) { v.device_id = DeviceId::rocm(0); });
    reject([](auto &v) { v.tp_ctx = nullptr; });
    reject([](auto &v) { v.sideband_device_index = -1; });
    reject([](auto &v) { v.sideband_device_index = 1; }); // in range but belongs to CUDA:1
    reject([](auto &v) { v.sideband_device_index = 2; });
    test::MockLocalTPContext reversed;
    reversed.setBackend(CollectiveBackendType::NCCL);
    reversed.setDevices({GlobalDeviceAddress::cuda(1), GlobalDeviceAddress::cuda(0)});
    reject([&](auto &v) { v.tp_ctx = &reversed; });
    auto reordered = p;
    reordered.tp_ctx = &reversed;
    reordered.sideband_device_index = 1;
    EXPECT_NE(TPAllreduceStage(reordered).graphCaptureVariantSignature(), original);
    reject([](auto &v) { v.tensor = nullptr; });
    reject([](auto &v) { v.tensor_buffer_id.reset(); });
    reject([](auto &v) { v.arithmetic_policy = TPAllreduceArithmeticPolicy::CanonicalRankOrder; });
    reject([](auto &v) { v.sidebands.emplace_back(); });
    reject([](auto &v) { v.sideband_workspace_bindings.emplace_back(); });
    reject([](auto &v) { --v.count; });
    reject([](auto &v) {
        v.live_rows = NativeCollectiveRows(DeviceRowRange::deviceCounted(34,
            reinterpret_cast<const int *>(4096)), 16).packedBF16Sum();
    });
    p.live_rows = rows(8192).packedBF16Sum();
    stage.setParams(p);
    EXPECT_NE(original, stage.graphCaptureVariantSignature());
    p.live_rows = rows(4096).packedBF16Sum().withPayloadReceipt(reinterpret_cast<unsigned long long *>(8192));
    stage.setParams(p);
    EXPECT_NE(original, stage.graphCaptureVariantSignature());
}
