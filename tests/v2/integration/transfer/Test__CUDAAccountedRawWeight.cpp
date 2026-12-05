/**
 * @file Test__CUDAAccountedRawWeight.cpp
 * @brief Native immutable weight storage publication and physical retirement.
 *
 * This test observes the actual CUDA bytes only at the setup/terminal test
 * boundary; serving never copies these immutable weights back to the host.
 * The device and its rank backing are taken from the original observations.
 */
#include "backends/BackendManager.h"
#include "backends/ExplicitGPUStream.h"
#include "backends/HardwareInventory.h"
#include "backends/IWorkerGPUContext.h"
#include "backends/NativeContextPreparation.h"
#include "tensors/TensorClasses.h"
#include "transfer/TransferEngine.h"
#include <gtest/gtest.h>
#include <array>
#include <cstring>
#include <exception>

namespace llaminar2::test
{
namespace
{
/** @brief Keep the physical context retirement boundary on every assertion and exception path. */
struct OriginalContextRetirement
{
    NativeContextPreparation &preparation;
    bool admitted = false;

    /** @brief The permit and weight scopes have already released all payload owners. */
    ~OriginalContextRetirement() noexcept
    {
        try
        {
            if (admitted) EXPECT_EQ(preparation.retireReleasedContexts(), 1u);
            else preparation.retireUnadmitted();
        }
        catch (...) { std::terminate(); }
    }
};
} // namespace

TEST(CUDAAccountedRawWeightLifecycle, ExactBytesAndLeaseRetireWithOriginalTensor)
{
    const auto device = DeviceId::cuda(0);
    auto &discovery = DeviceManager::instance();
    discovery.initialize(-1, false);
    auto *backend = getBackendFor(device);
    ASSERT_TRUE(backend && backend->deviceCount() > device.ordinal);
    const int native = discovery.find_device(ComputeBackendType::GPU_CUDA, device.ordinal);
    ASSERT_GE(native, 0);
    const auto &gpu = discovery.devices().at(native);
    ASSERT_TRUE(discovery.hardware());
    const auto host = discovery.hardware()->cpuDevice();
    const std::array resources{
        PhysicalMemoryResource{.world_rank = 0, .device = DeviceId::cpu(),
            .total_bytes = host.total_memory_bytes, .admission_available_bytes = host.free_memory_bytes},
        PhysicalMemoryResource{.world_rank = 0, .device = device,
            .total_bytes = gpu.total_memory_bytes, .admission_available_bytes = gpu.free_memory_bytes,
            .backing = gpu.memory_backing,
            .pool_available_bytes = gpu.memory_backing == PhysicalMemoryBacking::RankHostPool ? gpu.free_memory_bytes : 0u}};
    auto preparation = NativeContextPreparation::create(resources, 0, std::array{device});
    OriginalContextRetirement retirement{*preparation};
    constexpr std::array expected{1.f, -0.5f, 4.f, -0.f, 0.125f, -64.f, 12.f, 3.5f};
    constexpr auto owner = PhysicalMemoryOwner::AdditionalModelWeights;
    constexpr auto allocation = PhysicalMemoryMaterializationKind::NewAllocation;
    auto &transfer = TransferEngine::instance();
    {
        const auto original = preparation->acquire(device);
        preparation->freezeForPlanning();
        PhysicalMemoryPlanBuilder plan(preparation->mandatoryBOM());
        plan.add(preparation->originalResource(device), owner, sizeof(expected));
        preparation->admitFinal(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()));
        retirement.admitted = true;
        const auto &memory = original.memory();
        const auto &worker = original.worker();
        void *stream = ExplicitGPUStream(worker->defaultStream()).get();
        {
            FP32Tensor weight({expected.size()}, device);
            auto *data = weight.mutable_data();
            std::memcpy(data, expected.data(), sizeof(expected));
            EXPECT_THROW(transfer.admitAndUploadRawGPUWeight(weight, original, owner, stream), std::invalid_argument);
            EXPECT_EQ(memory->claimedBytes(device, owner, allocation), 0u);
            worker->submitAndWait([&] {
                EXPECT_THROW(transfer.admitAndUploadRawGPUWeight(weight, original, owner, nullptr), std::invalid_argument);
                transfer.admitAndUploadRawGPUWeight(weight, original, owner, stream);
                const auto *const root = weight.gpu_data_ptr();
                ASSERT_NE(root, nullptr);
                EXPECT_EQ(memory->claimedBytes(device, owner, allocation), sizeof(expected));
                transfer.admitAndUploadRawGPUWeight(weight, original, owner, stream);
                EXPECT_EQ(weight.gpu_data_ptr(), root);
                EXPECT_EQ(memory->claimedBytes(device, owner, allocation), sizeof(expected));
                EXPECT_THROW(transfer.admitAndUploadRawGPUWeight(weight, original, PhysicalMemoryOwner::PrimaryModelWeights,
                    stream), std::invalid_argument);
                EXPECT_THROW(transfer.requireDeviceOutput(&weight, device, stream), std::invalid_argument);
                EXPECT_THROW(weight.releaseDeviceMemory(), std::invalid_argument);
                EXPECT_THROW(weight.mutable_data(), std::invalid_argument);
                EXPECT_THROW(weight.raw_mutable_data(), std::invalid_argument);
                transfer.requireDeviceInput(&weight, device, stream);
                std::array<float, expected.size()> observed{};
                const bool submitted = backend->deviceToHostOnStream(observed.data(), root, sizeof(expected), device.ordinal, stream);
                const bool complete = backend->synchronizeStream(stream, device.ordinal);
                ASSERT_TRUE(submitted && complete);
                EXPECT_EQ(std::memcmp(observed.data(), expected.data(), sizeof(expected)), 0);
            });
        }
        EXPECT_EQ(memory->claimedBytes(device, owner, allocation), 0u);
    }
}
} // namespace llaminar2::test
