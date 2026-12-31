/**
 * @file Test__DeepSeekV41AuxiliaryState.cpp
 * @brief Lifecycle of the state owner: exact banks, a reset that keeps every byte, and no archive.
 */
#include "kernels/cpu/CPURingKVCache.h"
#include "models/deepseek41/DeepSeekV41AuxiliaryState.h"
#include "tensors/Tensors.h"
#include "utils/MPIContext.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>

using namespace llaminar2;

namespace
{
std::unique_ptr<IKVCache> cache(int requests)
{
    static MPIContext mpi(0, 1, MPI_COMM_SELF);
    return createCPURingKVCache(ActivationPrecision::FP32, mpi, 1, requests, 16, 1, 128, DeviceId::cpu());
}
using Banks = std::vector<DeepSeekV41AuxiliaryState::Bank>;
} // namespace

TEST(DeepSeekV41AuxiliaryState, BorrowsExactBanksOfOneRequest)
{
    FP32Tensor carry({8});
    const Banks banks{{&carry, BufferId::DSV41_CARRY_KV, 32}};
    const auto one = cache(1), two = cache(2);
    EXPECT_NO_THROW(DeepSeekV41AuxiliaryState(*one, DeviceId::cpu(), banks));
    EXPECT_THROW(DeepSeekV41AuxiliaryState(*two, DeviceId::cpu(), banks), std::invalid_argument);
    EXPECT_THROW(DeepSeekV41AuxiliaryState(*one, DeviceId::invalid(), banks), std::invalid_argument);
    // A card's state is written on its own stream; without one nothing may touch the banks.
    DeepSeekV41AuxiliaryState card(*one, DeviceId::cuda(0), banks);
    EXPECT_THROW(card.initialize(nullptr), std::invalid_argument);
    EXPECT_THROW(card.requireReady(nullptr), std::invalid_argument);
    EXPECT_THROW(DeepSeekV41AuxiliaryState(*one, DeviceId::cpu(), {}), std::invalid_argument);
    EXPECT_THROW(DeepSeekV41AuxiliaryState(*one, DeviceId::cpu(), Banks{{&carry, BufferId::DSV41_CARRY_KV, 28}}), std::invalid_argument);
    EXPECT_THROW(DeepSeekV41AuxiliaryState(*one, DeviceId::cpu(), Banks{{nullptr, BufferId::DSV41_CARRY_KV, 32}}), std::invalid_argument);
}

/** @brief Positions bound every read, so the owner clears nothing; the engine test runs requests over stale banks. */
TEST(DeepSeekV41AuxiliaryState, ResetKeepsTheBanksAndArchivesAreErrors)
{
    FP32Tensor carry({8});
    std::fill_n(carry.mutable_data(), 8, 3.0f);
    const auto owner = cache(1);
    owner->attachAuxiliaryState(std::make_unique<DeepSeekV41AuxiliaryState>(*owner, DeviceId::cpu(), Banks{{&carry, BufferId::DSV41_CARRY_KV, 32}}), nullptr);
    auto &state = *owner->auxiliaryState();
    EXPECT_EQ(state.kind(), CacheAuxiliaryStateKind::DeepSeekV41);
    EXPECT_NO_THROW(state.requireReady(nullptr));
    EXPECT_THROW(state.initialize(nullptr), std::invalid_argument) << "attaching initialized it";
    ASSERT_TRUE(owner->resetRequestState({.boundary = IKVCache::StateResetBoundary::RequestBoundary, .reason = "next request"}));
    EXPECT_TRUE(std::all_of(carry.data(), carry.data() + 8, [](float v) { return v == 3.0f; }));
    EXPECT_THROW(state.reset({0, 1, 1, 1}, nullptr), std::invalid_argument);
    EXPECT_EQ(state.checkpointCapacity(0), 0u);
    EXPECT_THROW((void)state.endpointArchiveBytes(0, 4), std::logic_error);
    EXPECT_THROW((void)state.blockArchiveBytes({}), std::logic_error);
    EXPECT_THROW(state.exportEndpoint(0, 4, {}, nullptr), std::logic_error);
    EXPECT_THROW(state.importEndpoint(0, 4, {}, nullptr), std::logic_error);
    EXPECT_THROW(state.captureCheckpoint(0, {}, nullptr), std::logic_error);
}
