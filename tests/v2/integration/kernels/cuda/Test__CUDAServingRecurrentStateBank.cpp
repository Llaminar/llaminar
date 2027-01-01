/**
 * @file Test__CUDAServingRecurrentStateBank.cpp
 * @brief Operations on one seat change that seat only, in stream order, and an image restores every byte.
 */
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IWorkerGPUContext.h"
#include "execution/serving/GPUServingRecurrentStateBank.h"
#include "planning/PhysicalMemoryAuthority.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <functional>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{
using namespace llaminar2;
constexpr int kSeats = 5;

void check(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }

HybridKVCacheConfig hybrid(int first_layer = 0)
{
    HybridKVCacheConfig config;
    config.layer_types = {"gdn", "gdn", "gdn", "full_attention", "gdn", "gdn", "gdn", "full_attention"};
    config.first_layer_index = first_layer;
    config.gdn_conv_kernel_size = 4;
    config.gdn_state_size = 16;
    config.gdn_inner_size = 64;
    config.gdn_group_count = 2;
    config.gdn_time_step_rank = 4;
    config.n_heads = config.local_n_heads = 4;
    return config;
}
std::shared_ptr<PhysicalMemoryAuthority> admit(std::size_t bytes)
{
    PhysicalMemoryBOMBuilder gpu({.world_rank = 0, .device = DeviceId::cuda(0), .total_bytes = bytes, .admission_available_bytes = bytes});
    gpu.add(PhysicalMemoryOwner::RecurrentLiveState, bytes);
    PhysicalMemoryPlanBuilder builder;
    auto plan = builder.add(gpu.build()).build();
    return std::make_shared<PhysicalMemoryAuthority>(std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(std::move(plan)), 0);
}
std::size_t claimed(const PhysicalMemoryAuthority &a)
{
    return a.claimedBytes(DeviceId::cuda(0), PhysicalMemoryOwner::RecurrentLiveState, PhysicalMemoryMaterializationKind::NewAllocation);
}

class Test__CUDAServingRecurrentStateBank : public testing::Test
{
protected:
    void *stream = nullptr;
    void SetUp() override { ensureNvidiaFactoryRegistered(); }
    void onDevice(const std::function<void()> &test)
    {
        auto &context = GPUDeviceContextPool::instance().getNvidiaContext(0);
        context.submitAndWait([&] { stream = context.defaultStream(); test(); });
    }
    using Image = std::vector<std::uint8_t>;
    Image read(const GPUServingSeatStates &bank, int seat)
    {
        void *image = nullptr;
        check(cudaMalloc(&image, bank.seatBytes()));
        EXPECT_TRUE(bank.copySeat(seat, image, bank.seatBytes(), stream));
        Image host(bank.seatBytes());
        check(cudaMemcpyAsync(host.data(), image, host.size(), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
        check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
        check(cudaFree(image));
        return host;
    }
    void write(GPUServingSeatStates &bank, int seat, const Image &host)
    {
        void *image = nullptr;
        check(cudaMalloc(&image, host.size()));
        check(cudaMemcpyAsync(image, host.data(), host.size(), cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
        EXPECT_TRUE(bank.loadSeat(seat, image, host.size(), stream));
        check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
        check(cudaFree(image));
    }
};

TEST_F(Test__CUDAServingRecurrentStateBank, ClaimsThePricedBytesAndReturnsThem)
{
    onDevice([&] {
        const auto config = hybrid();
        const auto bytes = GPUServingRecurrentStateBank::physicalBytes(config, kSeats);
        const auto authority = admit(bytes);
        {
            GPUServingRecurrentStateBank bank(config, kSeats, DeviceId::cuda(0), stream, authority);
            EXPECT_EQ(claimed(*authority), bytes);
            // Per layer: value heads x key width x value width, and three rows of Q, K and V for the convolution.
            EXPECT_EQ(bank.seatBytes(), 6u * sizeof(float) * (4 * 16 * 16 + 3 * (2 * 2 * 16 + 64)));
            EXPECT_GE(bytes, kSeats * bank.seatBytes());
        }
        EXPECT_EQ(claimed(*authority), 0u);
        EXPECT_ANY_THROW(GPUServingRecurrentStateBank(config, kSeats, DeviceId::cuda(0), stream, admit(bytes - 1))) << "more than was admitted";
    });
}

TEST_F(Test__CUDAServingRecurrentStateBank, ASeatIsClearedSavedAndLoadedAlone)
{
    onDevice([&] {
        const auto config = hybrid();
        GPUServingRecurrentStateBank bank(config, kSeats, DeviceId::cuda(0), stream, admit(GPUServingRecurrentStateBank::physicalBytes(config, kSeats)));
        const Image zero(bank.seatBytes(), 0);
        std::vector<Image> expected(kSeats, zero);
        for (int seat = 0; seat < kSeats; ++seat) EXPECT_EQ(read(bank, seat), zero) << "a new bank is empty";
        std::mt19937 random(5);
        const auto same = [&](const char *after) { for (int seat = 0; seat < kSeats; ++seat) EXPECT_EQ(read(bank, seat), expected[seat]) << after << ", seat " << seat; };
        for (int seat = 0; seat < kSeats; ++seat)
        {
            for (auto &byte : expected[seat]) byte = static_cast<std::uint8_t>(random());
            write(bank, seat, expected[seat]);
        }
        same("load");
        for (const int seat : {2, 0, kSeats - 1})
        {
            EXPECT_TRUE(bank.resetSeat(seat, stream));
            expected[seat] = zero;
            same("reset");
        }
        expected[4] = expected[1];
        write(bank, 4, read(bank, 1)); // A prefix reused in another seat.
        same("copy");
    });
}

TEST_F(Test__CUDAServingRecurrentStateBank, EveryLayerAddressesItsOwnBank)
{
    onDevice([&] {
        const auto config = hybrid(8);
        GPUServingRecurrentStateBank bank(config, kSeats, DeviceId::cuda(0), stream, admit(GPUServingRecurrentStateBank::physicalBytes(config, kSeats)));
        EXPECT_EQ(bank.getGDNState(3), nullptr) << "layers have their global index";
        EXPECT_EQ(bank.getGDNState(11), nullptr) << "an attention layer has no recurrent state";
        ASSERT_NE(bank.getGDNState(8), nullptr);
        EXPECT_EQ(bank.getGDNSequenceState(8, kSeats - 1), bank.getGDNState(8));
        EXPECT_EQ(bank.getGDNSequenceState(8, kSeats), nullptr);
        // Kernels of a body for one request start from the primary state, so seats count from there.
        for (const int layer : {8, 9, 10, 12, 13, 14})
        {
            const auto *state = bank.getGDNState(layer);
            EXPECT_EQ(state->recurrence_device_state.primary_state, state->recurrence_device_state.request_state_bank);
            EXPECT_EQ(state->conv_device_state.primary_state, state->conv_device_state.request_state_bank);
            EXPECT_TRUE(state->recurrence_state.empty()) << "no host copy";
        }
        EXPECT_EQ(bank.layoutIdentity().size(), 7u);
        EXPECT_NE(bank.layoutIdentity(), GPUServingRecurrentStateBank(hybrid(), 1, DeviceId::cuda(0), stream,
            admit(GPUServingRecurrentStateBank::physicalBytes(hybrid(), 1))).layoutIdentity());
    });
}

/** @test A model that declares its regions: each has a place for every seat, and an image has them in their order. */
TEST_F(Test__CUDAServingRecurrentStateBank, DeclaredRegionsAreClearedSavedAndLoadedAlone)
{
    onDevice([&] {
        const std::vector<std::size_t> regions{128 * 146, 8 * 1024, 8 * 1024, 4, 256 * 512};
        const auto bytes = GPUServingRegionBank::physicalBytes(regions, kSeats);
        const auto authority = admit(bytes);
        {
            GPUServingRegionBank bank(regions, kSeats, DeviceId::cuda(0), stream, authority);
            EXPECT_EQ(claimed(*authority), bytes);
            ASSERT_EQ(bank.spans().size(), regions.size());
            std::size_t floats = 0;
            for (std::size_t i = 0; i < regions.size(); ++i)
            {
                EXPECT_EQ(bank.spans()[i].bytes, regions[i] * sizeof(float));
                EXPECT_EQ(reinterpret_cast<std::uintptr_t>(bank.spans()[i].bank) % 256u, 0u);
                floats += regions[i];
            }
            EXPECT_EQ(bank.seatBytes(), floats * sizeof(float));
            const Image zero(bank.seatBytes(), 0);
            std::vector<Image> expected(kSeats, zero);
            std::mt19937 random(9);
            for (int seat = 0; seat < kSeats; ++seat)
            {
                EXPECT_EQ(read(bank, seat), zero) << "a new bank is empty";
                for (auto &byte : expected[seat]) byte = static_cast<std::uint8_t>(random());
                write(bank, seat, expected[seat]);
            }
            EXPECT_TRUE(bank.resetSeat(2, stream));
            expected[2] = zero;
            for (int seat = 0; seat < kSeats; ++seat) EXPECT_EQ(read(bank, seat), expected[seat]) << "seat " << seat;
            // The regions of an image follow each other.
            std::vector<std::uint8_t> third(regions[2] * sizeof(float));
            check(cudaMemcpyAsync(third.data(), bank.spans()[2].bank + 3 * regions[2], third.size(), cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
            check(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
            EXPECT_TRUE(std::equal(third.begin(), third.end(), expected[3].begin() + (regions[0] + regions[1]) * sizeof(float)));
            EXPECT_FALSE(bank.resetSeat(kSeats, stream));
            EXPECT_FALSE(bank.resetSeat(0, nullptr));
        }
        EXPECT_EQ(claimed(*authority), 0u);
        EXPECT_THROW((void)GPUServingRegionBank::physicalBytes(std::vector<std::size_t>{6}, 1), std::invalid_argument);
        EXPECT_THROW((void)GPUServingRegionBank::physicalBytes(std::vector<std::size_t>{}, 1), std::invalid_argument);
        EXPECT_ANY_THROW(GPUServingRegionBank(regions, kSeats, DeviceId::cuda(0), stream, admit(bytes - 1))) << "more than was admitted";
    });
}

TEST_F(Test__CUDAServingRecurrentStateBank, RefusesWrongSeatsExtentsAndStreams)
{
    onDevice([&] {
        const auto config = hybrid();
        const auto bytes = GPUServingRecurrentStateBank::physicalBytes(config, 1);
        GPUServingRecurrentStateBank bank(config, 1, DeviceId::cuda(0), stream, admit(bytes));
        int image = 0;
        EXPECT_FALSE(bank.resetSeat(-1, stream));
        EXPECT_FALSE(bank.resetSeat(1, stream));
        EXPECT_FALSE(bank.resetSeat(0, nullptr)) << "the default stream has no order with the loop";
        EXPECT_FALSE(bank.copySeat(0, &image, sizeof(image), stream));
        EXPECT_FALSE(bank.loadSeat(0, nullptr, bank.seatBytes(), stream));
        EXPECT_THROW(GPUServingRecurrentStateBank(config, 0, DeviceId::cuda(0), stream, admit(bytes)), std::invalid_argument);
        EXPECT_THROW(GPUServingRecurrentStateBank(config, 1, DeviceId::cpu(), stream, admit(bytes)), std::invalid_argument);
        auto split = config;
        split.local_n_heads = 2;
        EXPECT_THROW((void)GPUServingRecurrentStateBank::physicalBytes(split, 1), std::invalid_argument);
    });
}
} // namespace
