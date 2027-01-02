/**
 * @file Test__DeepSeekV41AuxiliaryState.cpp
 * @brief Lifecycle of the state owner: exact banks, a reset that keeps every byte, saved conversations, and no block archive.
 */
#include "kernels/cpu/CPURingKVCache.h"
#include "models/deepseek41/DeepSeekV41AuxiliaryState.h"
#include "tensors/Tensors.h"
#include "utils/MPIContext.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <span>
#include <vector>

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

/** @brief A copy holds the whole state of its length, in its own slot, and bringing it back undoes everything that came behind it. */
TEST(DeepSeekV41AuxiliaryState, SavedConversationsComeBackByteForByte)
{
    constexpr int kSlots = 3, kContext = 16;
    const DeepSeekV41MemoryGeometry geometry{.layers = 3, .hidden = 64, .heads = 2, .head_dim = 32, .q_rank = 8, .output_groups = 1, .output_rank = 8, .window = 4, .index_heads = 1, .index_dim = 32,
        .index_topk = 2, .candidate_blocks = 1, .candidate_block_size = 2, .vocab = 20, .experts = 2, .routes = 1, .expert_width = 32, .engram_order = 4, .engram_rows_per_layer = 1, .engram_row_elements = 1,
        .engram_table_type = 0, .engram_row_bytes = 4, .engram_table_rows = 1, .engram_layers = {0}, .source_layers = {0, 1}, .source_ratios = {2, 1}};
    const DeepSeekV41StateLayout layout(geometry, kContext);
    const DeepSeekV41PrefixSlotLayout slot(layout);
    const std::vector<std::pair<BufferId, std::size_t>> extents{{BufferId::DSV41_RING, layout.ringBankWords()}, {BufferId::DSV41_KV_POOL, layout.kvPoolBankWords()},
        {BufferId::DSV41_INDEX_POOL, layout.indexPoolBankWords()}, {BufferId::DSV41_CARRY_KV, layout.carryBankElements()}, {BufferId::DSV41_CARRY_SCORE, layout.carryBankElements()},
        {BufferId::DSV41_TOKEN_HISTORY, layout.tokenHistoryWords()}, {BufferId::DSV41_PREFIX_SLOTS, kSlots * slot.words}};
    std::vector<std::unique_ptr<INT32Tensor>> tensors;
    Banks banks;
    for (const auto &[id, words] : extents)
    {
        tensors.push_back(std::make_unique<INT32Tensor>(std::vector<std::size_t>{words}));
        banks.push_back({tensors.back().get(), id, words * 4});
    }
    const auto live = [&](std::size_t bank) { return std::span(static_cast<std::int32_t *>(tensors[bank]->raw_mutable_data()), extents[bank].second); };
    // Every state has values of its own: the pools by entry, as they are never changed, and the rest by the length.
    const auto compute = [&](int conversation, int tokens) {
        for (const std::size_t bank : {0u, 3u, 4u, 5u})
            for (std::size_t i = 0; auto &word : live(bank)) word = static_cast<std::int32_t>(1000000 * conversation + 1000 * tokens + 17 * bank + i++);
        for (const std::size_t bank : {1u, 2u})
            for (std::size_t source = 0; source < 2; ++source)
            {
                const auto begin = bank == 1 ? layout.kvPoolOffset(source) : layout.indexPoolOffset(source), end = bank == 1 ? layout.kvPoolOffset(source + 1) : layout.indexPoolOffset(source + 1);
                const auto row = (end - begin) / static_cast<std::size_t>(layout.poolRows(source));
                for (std::size_t i = begin; i < begin + row * static_cast<std::size_t>(tokens / layout.ratio(source)); ++i) live(bank)[i] = static_cast<std::int32_t>(1000000 * conversation + 31 * bank + i);
            }
    };
    const auto state = [&] {
        std::vector<std::vector<std::int32_t>> all;
        for (std::size_t bank = 0; bank + 1 < tensors.size(); ++bank) all.emplace_back(live(bank).begin(), live(bank).end());
        return all;
    };
    const auto owner = cache(1);
    EXPECT_THROW(DeepSeekV41AuxiliaryState(*owner, DeviceId::cpu(), {banks.begin(), banks.end() - 1}, DeepSeekV41AuxiliaryState::Slots{layout, kSlots}), std::invalid_argument);
    EXPECT_THROW(DeepSeekV41AuxiliaryState(*owner, DeviceId::cpu(), banks, DeepSeekV41AuxiliaryState::Slots{layout, kSlots - 1}), std::invalid_argument);
    EXPECT_THROW(DeepSeekV41AuxiliaryState(*owner, DeviceId::cpu(), banks, DeepSeekV41AuxiliaryState::Slots{layout, 0}), std::invalid_argument);
    DeepSeekV41AuxiliaryState none(*owner, DeviceId::cpu(), banks);
    EXPECT_EQ(none.sequenceSlots(), nullptr);
    owner->attachAuxiliaryState(std::make_unique<DeepSeekV41AuxiliaryState>(*owner, DeviceId::cpu(), banks, DeepSeekV41AuxiliaryState::Slots{layout, kSlots}), nullptr);
    auto *const slots = owner->auxiliaryState()->sequenceSlots();
    ASSERT_NE(slots, nullptr);
    EXPECT_EQ(slots->count(), kSlots);
    EXPECT_THROW(slots->save(kSlots, 4, {}, nullptr), std::invalid_argument);
    EXPECT_THROW(slots->save(0, 0, {}, nullptr), std::invalid_argument);
    EXPECT_THROW(slots->save(0, kContext + 1, {}, nullptr), std::invalid_argument);
    EXPECT_EQ(slots->liveBytes(kContext), (layout.ringBankWords() + layout.kvPoolBankWords() + layout.indexPoolBankWords() + 2 * layout.carryBankElements() + 3) * 4);
    EXPECT_LT(slots->liveBytes(1), slots->liveBytes(2));

    std::vector<std::vector<std::vector<std::int32_t>>> saved;
    const int lengths[kSlots]{1, 7, kContext};
    for (int s = 0; s < kSlots; ++s)
    {
        for (const std::size_t bank : {1u, 2u}) std::ranges::fill(live(bank), 0);
        compute(s + 1, lengths[s]);
        saved.push_back(state());
        const std::vector<std::int32_t> logits(20, 77 + s);
        slots->save(s, lengths[s], std::as_bytes(std::span(logits)), nullptr);
    }
    for (const int s : {1, 2, 0, 1})
    {
        compute(9, kContext); // Another conversation.
        for (const std::size_t bank : {1u, 2u}) std::ranges::fill(live(bank), 0);
        slots->restore(s, lengths[s], nullptr);
        EXPECT_EQ(state(), saved[static_cast<std::size_t>(s)]) << "slot " << s;
    }
    EXPECT_EQ(slots->terminalLogits(1).capacity, 80u);
    const std::vector<std::int32_t> tooMany(21);
    EXPECT_THROW(slots->save(0, 4, std::as_bytes(std::span(tooMany)), nullptr), std::invalid_argument);
    EXPECT_EQ(static_cast<const std::int32_t *>(slots->terminalLogits(1).data)[19], 78) << "no copy reaches into the logits";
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
