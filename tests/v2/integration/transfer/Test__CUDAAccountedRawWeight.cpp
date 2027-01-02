/**
 * @file Test__CUDAAccountedRawWeight.cpp
 * @brief Native GPU root claims, setup publication and physical retirement.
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
#include "memory/BufferArena.h"
#include "tensors/TensorClasses.h"
#include "transfer/TransferEngine.h"
#include <gtest/gtest.h>
#include <array>
#include <cstring>
#include <exception>
#include "models/deepseek4/DeepSeekV4BufferId.h"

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
/** @brief Exercise one mutable GPU-only root shape with the exact source-owned lease. */
void verifyActivationRoots(const PreparedGPUContextUsePermit &original, IBackend &backend, void *stream)
{
    const auto device = original.device();
    const auto &memory = original.memory();
    constexpr auto owner = PhysicalMemoryOwner::ActivationArena;
    constexpr auto allocation = PhysicalMemoryMaterializationKind::NewAllocation;
    constexpr std::size_t cells = 15, bytes = cells * sizeof(std::uint32_t);
    auto &transfer = TransferEngine::instance();
    EXPECT_THROW((void)transfer.admitGPUActivationRoot({3,5}, TensorType::FP32, original, stream), std::invalid_argument);
    EXPECT_EQ(memory->claimedBytes(device, owner, allocation), 0u);
    original.worker()->submitAndWait([&] {
        EXPECT_THROW((void)transfer.admitGPUActivationRoot({3,5}, TensorType::FP32, original, nullptr), std::invalid_argument);
        EXPECT_THROW((void)transfer.admitGPUActivationRoot({0,5}, TensorType::FP32, original, stream), std::invalid_argument);
        EXPECT_THROW((void)transfer.admitGPUActivationRoot({3,5}, TensorType::BF16, original, stream), std::invalid_argument);
        EXPECT_EQ(memory->claimedBytes(device, owner, allocation), 0u);
        for (const auto kind : {TensorType::FP32, TensorType::INT32})
        {
            auto tensor = transfer.admitGPUActivationRoot({3,5}, kind, original, stream);
            ASSERT_TRUE(tensor && tensor->gpu_data_ptr());
            EXPECT_EQ(tensor->native_type(), kind);
            EXPECT_EQ(tensor->size_bytes(), bytes);
            EXPECT_EQ(memory->claimedBytes(device, owner, allocation), bytes);
            std::shared_ptr<TensorBase> lazy;
            {
                BufferArena arena(ArenaConfig{.physical_memory_authority = memory});
                const BufferDescriptor descriptor{.name = "accounted_scratch", .shape = {3,5},
                    .tensor_type = kind == TensorType::FP32 ? BufferTensorType::FP32 : BufferTensorType::INT32,
                    .device = device, .storage = BufferDescriptor::StoragePolicy::DeviceOnly};
                ASSERT_TRUE(arena.registerBuffer(deepseek4::DSV4_Q, descriptor));
                ASSERT_TRUE(arena.allocate());
                lazy = arena.getSharedTensor(deepseek4::DSV4_Q);
            }
            ASSERT_TRUE(lazy);
            EXPECT_EQ(lazy->gpu_data_ptr(), nullptr);
            EXPECT_TRUE(lazy->isGpuOnly());
            EXPECT_EQ(memory->claimedBytes(device, owner, allocation), bytes);
            EXPECT_THROW(transfer.prepareDeviceOutput(lazy.get(), device, stream), std::exception);
            EXPECT_EQ(lazy->gpu_data_ptr(), nullptr);
            EXPECT_EQ(memory->claimedBytes(device, owner, allocation), bytes);
            EXPECT_THROW((void)transfer.admitGPUActivationRoot({1}, kind, original, stream), std::exception);
            EXPECT_EQ(memory->claimedBytes(device, owner, allocation), bytes);
            EXPECT_THROW(transfer.requireGPUActivationRoot(*tensor, *memory, DeviceId::cuda(1)), std::invalid_argument);
            EXPECT_THROW(transfer.allocateDeviceStorage(tensor.get(), DeviceId::cuda(1)), std::invalid_argument);
            EXPECT_THROW(tensor->releaseDeviceMemory(), std::invalid_argument);
            EXPECT_FALSE(transfer.transferActivation(tensor.get(), DeviceId::cpu()).success);
            EXPECT_FALSE(transfer.download(tensor.get()).success);
            EXPECT_FALSE(tensor->hostValid());
            transfer.requireGPUActivationRoot(*tensor, *memory, device);
            transfer.requireDeviceInput(tensor.get(), device, stream);
            std::array<std::uint32_t, cells> observed{};
            const auto observe = [&] {
                ASSERT_TRUE(backend.deviceToHostOnStream(observed.data(), tensor->gpu_data_ptr(), bytes, device.ordinal, stream));
                ASSERT_TRUE(backend.synchronizeStream(stream, device.ordinal));
            };
            observed.fill(~std::uint32_t{0});
            ASSERT_NO_FATAL_FAILURE(observe());
            EXPECT_EQ(observed, (std::array<std::uint32_t, cells>{}));
            // A device-only placement does not make the contents immutable.
            transfer.requireDeviceOutput(tensor.get(), device, stream);
            ASSERT_TRUE(backend.memset(tensor->gpu_data_ptr(), 0x3e, bytes, device.ordinal, stream));
            transfer.publishDeviceWrite(tensor.get(), device, stream);
            ASSERT_NO_FATAL_FAILURE(observe());
            std::array<std::uint32_t, cells> expected;
            expected.fill(0x3e3e3e3eu);
            EXPECT_EQ(observed, expected);
            auto borrower = tensor;
            tensor.reset();
            EXPECT_EQ(memory->claimedBytes(device, owner, allocation), bytes);
            borrower.reset();
            EXPECT_EQ(memory->claimedBytes(device, owner, allocation), 0u);

            EXPECT_THROW(transfer.prepareDeviceOutput(lazy.get(), DeviceId::cuda(1), stream), std::invalid_argument);
            EXPECT_EQ(memory->claimedBytes(device, owner, allocation), 0u);
            transfer.prepareDeviceOutput(lazy.get(), device, stream);
            auto *const storage = lazy->gpu_data_ptr();
            ASSERT_NE(storage, nullptr);
            EXPECT_EQ(memory->claimedBytes(device, owner, allocation), bytes);
            transfer.prepareDeviceOutput(lazy.get(), device, stream);
            EXPECT_EQ(lazy->gpu_data_ptr(), storage);
            EXPECT_EQ(memory->claimedBytes(device, owner, allocation), bytes);
            transfer.requireGPUActivationRoot(*lazy, *memory, device);
            EXPECT_THROW(transfer.requireDeviceInput(lazy.get(), device, stream), std::runtime_error);
            lazy.reset();
            EXPECT_EQ(memory->claimedBytes(device, owner, allocation), 0u);
        }
    });
}

/** @brief Exercise the original qualified CUDA context; select one independent storage contract. */
void verifyStorageOwner(bool activation)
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
        plan.add(preparation->originalResource(device), activation ? PhysicalMemoryOwner::ActivationArena : owner,
            activation ? 15u * sizeof(std::uint32_t) : sizeof(expected));
        preparation->admitFinal(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()));
        retirement.admitted = true;
        const auto &memory = original.memory();
        const auto &worker = original.worker();
        void *stream = ExplicitGPUStream(worker->defaultStream()).get();
        if (activation)
        {
            ASSERT_NO_FATAL_FAILURE(verifyActivationRoots(original, *backend, stream));
            return;
        }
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
} // namespace

/** @test Raw native weights cannot mutate or release outside the original storage lifetime. */
TEST(CUDAAccountedRawWeightLifecycle, ExactBytesAndLeaseRetireWithOriginalTensor)
{
    verifyStorageOwner(false);
}

/** @test Both exact device-only shapes are physically claimed, writable and non-migrating. */
TEST(CUDAAccountedActivationRootLifecycle, SetupPublicationAndLastBorrowRetireExactBytes)
{
    verifyStorageOwner(true);
}
} // namespace llaminar2::test
