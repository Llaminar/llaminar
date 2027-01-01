/**
 * @file Test__PooledServingSlotOwner.cpp
 * @brief Seats, cached prompts, their tiers and the completion plan of pooled serving.
 *
 * The tests run the real pool, page table, seats, cache and disk file. The
 * harness replaces only the model: every KV byte, recurrent state and logits
 * row is a function of the exact tokens before it. A request that reused
 * anything computed for other tokens therefore differs from the expected bytes,
 * which are always computed independently of the cache.
 */
#include "../../../utils/PagedKVTestPools.h"
#include <gtest/gtest.h>

#include "execution/PromptEmbeddingRows.h"
#include "execution/prefix_cache/BlockHash.h"
#include "execution/serving/CPUServingRecurrentStateBank.h"
#include "execution/serving/GPUServingPooledTier.h"
#include "execution/serving/GPUServingSession.h"
#include "execution/serving/PooledServingSlotOwner.h"
#include "execution/serving/ServingRanks.h"
#include "execution/serving/ServingSession.h"
#include "kernels/CPUGDNStateLayout.h"
#include "planning/PagedKVInstance.h"
#include "utils/PrefixDiskHooks.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
constexpr int kPage = 8, kLayers = 2, kDim = 8, kVocab = 6, kHidden = 5;
constexpr std::size_t kFrameBytes = kPage * kLayers * 2 * kDim * sizeof(float);
constexpr std::size_t kSlotBytes = 4096;
constexpr std::size_t kFileHead = 4096 + 1024 * 512; ///< Header and entry table of the store.
using State = PooledSeatState;
using Room = PooledPrefixCache::Room;
using Tokens = std::vector<std::int32_t>;

struct TempDir
{
    std::string path;
    TempDir()
    {
        char pattern[] = "/tmp/llaminar-seats-XXXXXX";
        path = ::mkdtemp(pattern);
    }
    ~TempDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

/** @return @p size tokens; the first @p shared are common to every salt. */
Tokens prompt(int size, int salt = 0, int shared = 0)
{
    Tokens tokens(static_cast<std::size_t>(size));
    for (int i = 0; i < size; ++i) tokens[static_cast<std::size_t>(i)] = i < shared ? 7 + i : 1000 * (salt + 1) + i;
    return tokens;
}

/** @brief One number that stands for an exact token history. */
std::uint64_t historyHash(std::span<const std::int32_t> tokens)
{
    return hashPrefixBytes(tokens.data(), tokens.size_bytes());
}
float valueOf(std::uint64_t history, int salt)
{
    return static_cast<float>(static_cast<int>(combinePrefixHash(history, static_cast<std::uint64_t>(salt)) >> 40 & 4095) - 2048) * 0.125f;
}

std::uint64_t clock_seconds = 1000;
std::uint64_t testClock() noexcept { return clock_seconds; }

std::shared_ptr<PhysicalMemoryAuthority> admit(PhysicalMemoryOwner owner, std::size_t bytes)
{
    PhysicalMemoryPlanBuilder builder;
    builder.add({.world_rank = 0, .device = DeviceId::cpu(), .total_bytes = bytes, .admission_available_bytes = bytes}, owner, bytes);
    return std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(builder.build()), 0);
}

struct Options
{
    std::size_t frames = 64;
    int seats = 2;
    std::size_t disk_slots = 0; ///< Zero runs without a disk tier.
    std::string directory;      ///< Existing store to reopen; empty uses the server's own.
    std::size_t prompts = 24;   ///< Running and cached together.
    std::size_t rows = 24;      ///< Kept logits.
    std::optional<std::size_t> images; ///< Set for a hybrid model.
    bool mtp = false;                  ///< With a predictor and its shifted history.
    bool zero_start = false;           ///< The predictor also sees a pair of a zero state and the first token.
    std::uint64_t producer = 7;
    PooledPrefixReuse reuse = PooledPrefixReuse::Enabled;
    PooledPrefixCache::Clock clock = testClock;
    IPrefixRanks *ranks = nullptr; ///< The ranks this server is one of.
};

/** @brief A pooled server whose model is a hash of its input. */
class Server
{
public:
    explicit Server(Options options) : options_(std::move(options))
    {
        const auto cpu = DeviceId::cpu();
        const auto seats = static_cast<std::size_t>(options_.seats);
        const PagedKVInstancePolicy policy{kPage, 4 * seats + 4 + options_.prompts, 4, 3 * seats + 2,
            PagedKVForwardWorkspacePlan{seats, 64, 1, kDim}};
        const auto make = [&](std::size_t frames, int layers, PagedKVPageRole role) {
            auto role_policy = policy;
            role_policy.role = role;
            const PagedKVPoolBudget budget{.remaining_budget_bytes = 1u << 20,
                .page = test::kvPage(kPage, 1, kDim, KVStorageFormat::FP32, static_cast<std::size_t>(layers)),
                .request_records = policy.request_records, .max_pages_per_request = std::min<std::size_t>(options_.frames, 40)};
            auto plan = planPagedKVInstance({}, budget, role_policy, cpu);
            // A budget buys whole allocation blocks. The tests need an exact number of frames.
            plan->pool_geometry.frames = frames;
            plan->table_geometry.frame_capacity = 2 * frames + 4;
            const auto local = CPUStoragePlacement::local();
            plan->total_bytes = PhysicalPagePool::physicalBytes(plan->pool_geometry, cpu) +
                CPUFP32PagedKVTable::physicalBytes(plan->table_geometry, cpu) + plan->forward_workspaces->physicalBytes(
                    plan->pool_geometry.page, plan->table_geometry, cpu, local);
            return std::move(*PagedKVInstance::create(admit(PhysicalMemoryOwner::KVCache, plan->total_bytes), *plan, cpu));
        };
        instance_ = make(options_.frames, kLayers, PagedKVPageRole::Main);
        EXPECT_EQ(instance_->pool().geometry().page.bytes(), kFrameBytes);
        if (options_.mtp)
            shifted_ = make(options_.frames + pooledShiftedSpareFrames(options_.seats, options_.prompts - options_.seats), 1, PagedKVPageRole::Shifted);
        owner_ = std::make_unique<PooledServingSlotOwner>(*instance_, options_.seats, options_.prompts, options_.reuse,
            shifted_ ? &*shifted_ : nullptr, options_.clock);
        if (options_.mtp)
        {
            const CPUServingMTPGeometry geometry{.seats = options_.seats, .verifier_rows = 4, .residual_width = kHidden,
                .origin = options_.zero_start ? MTPShiftedCacheOrigin::VisibleZeroHiddenTokenZero : MTPShiftedCacheOrigin::SuccessorPairsOnly};
            waiting_authority_ = admit(PhysicalMemoryOwner::RecurrentCheckpointState, geometry.physicalBytes());
            waiting_ = std::make_unique<CPUServingMTPState>(geometry, cpu, *waiting_authority_);
            owner_->bindMTP(*waiting_);
        }
        host_ = admit(PhysicalMemoryOwner::PrefixHostTier, 1u << 22);
        if (options_.rows) cache().bindTerminalRows(kVocab, options_.mtp ? kHidden : 0, options_.rows, cpu, host_);
        if (options_.images)
        {
            hybrid_.layer_types = {"gdn", "full_attention", "gdn", "full_attention"};
            hybrid_.gdn_conv_kernel_size = 4;
            hybrid_.gdn_state_size = 16;
            hybrid_.gdn_inner_size = 64;
            hybrid_.gdn_group_count = 2;
            hybrid_.gdn_time_step_rank = 4;
            hybrid_.n_heads = hybrid_.local_n_heads = 4;
            live_ = admit(PhysicalMemoryOwner::RecurrentLiveState, CPUServingRecurrentStateBank::physicalBytes(hybrid_, options_.seats));
            bank_ = std::make_unique<CPUServingRecurrentStateBank>(hybrid_, options_.seats, cpu, *live_);
            if (options_.zero_start)
                joined_ = std::make_unique<JoinedServingSeatState>(*bank_, std::vector{waiting_->waitingRow()});
            owner_->bindRecurrent(joined_ ? static_cast<IServingSeatState &>(*joined_) : *bank_, *options_.images, cpu, host_);
        }
        ram_ = std::make_shared<PrefixCacheTierTelemetry>(1u << 30);
        disk_ = std::make_shared<PrefixCacheTierTelemetry>(1u << 30);
        cache().bindTelemetry(ram_, disk_);
        if (options_.disk_slots)
            cache().bindDisk({options_.directory.empty() ? own_.path : options_.directory, kFileHead + options_.disk_slots * kSlotBytes},
                options_.producer, {}, std::chrono::milliseconds(0), options_.ranks);
        running_.resize(seats);
    }

    PooledServingSlotOwner &owner() { return *owner_; }
    PooledPrefixCache &cache() { return owner_->cache(); }
    PhysicalPagePool &pool() { return instance_->pool(); }
    PooledKVBlockForward &seat(int slot) { return *owner_->bindingFor(slot); }
    const PooledServingObservation &seen() const { return seen_; }
    const std::string &error() const { return error_; }
    std::size_t operations(bool disk, PrefixTierEvent event) const
    {
        return (disk ? disk_ : ram_)->snapshot().activity.operations[static_cast<std::size_t>(event)];
    }
    std::size_t bytes(bool disk, PrefixTierEvent event) const
    {
        return (disk ? disk_ : ram_)->snapshot().activity.bytes[static_cast<std::size_t>(event)];
    }

    // ----- Expected bytes, computed from tokens alone -----

    static std::array<float, kVocab> logitsOf(std::span<const std::int32_t> tokens)
    {
        std::array<float, kVocab> logits{};
        for (int i = 0; i < kVocab; ++i) logits[static_cast<std::size_t>(i)] = valueOf(historyHash(tokens), 900 + i);
        return logits;
    }
    std::vector<float> stateOf(std::span<const std::int32_t> tokens)
    {
        std::vector<float> state(bank_->seatFloats());
        const auto history = historyHash(tokens);
        for (std::size_t i = 0; i < state.size(); ++i) state[i] = valueOf(history, 2000 + static_cast<int>(i % 97));
        return state;
    }
    /** @return Pairs of a history that holds the pairs of all its @p rows tokens as far as they are known. */
    std::size_t pairsOf(std::size_t rows) const { return options_.zero_start ? rows : rows - 1; }
    /** @return The tokens that determine pair @p row. */
    std::size_t tokensOfPair(std::size_t row) const { return options_.zero_start ? row + 1 : row + 2; }
    /** @brief The main hidden state after the last of @p tokens. */
    static std::array<float, kHidden> hiddenOf(std::span<const std::int32_t> tokens)
    {
        std::array<float, kHidden> hidden{};
        if (tokens.empty()) return hidden;
        for (int i = 0; i < kHidden; ++i) hidden[static_cast<std::size_t>(i)] = valueOf(historyHash(tokens), 3000 + i);
        return hidden;
    }
    /** @brief Append pairs to the shifted history until it has @p rows, as the predictor does. */
    void appendPairs(int slot, std::size_t rows)
    {
        const std::span<const std::int32_t> tokens(running_[static_cast<std::size_t>(slot)].tokens);
        auto &pairs = *owner_->shiftedBindingFor(slot);
        const auto from = static_cast<std::size_t>(pairs.position());
        if (rows == from) return;
        if (waiting_->pendingRows(slot))
        {
            // The first pair needs this state. It came from the last forward or from the cache.
            const auto expected = hiddenOf(tokens.first(tokensOfPair(from) - 1));
            ASSERT_TRUE(std::equal(expected.begin(), expected.end(), waiting_->pending(slot).begin(), waiting_->pending(slot).end()));
        }
        ASSERT_TRUE(pairs.prepare(static_cast<int>(rows - from))) << "room in the main pool is room for both";
        std::vector<float> keys, values;
        for (auto row = from; row < rows; ++row)
        {
            const auto history = historyHash(tokens.first(tokensOfPair(row)));
            for (int i = 0; i < kDim; ++i) keys.push_back(valueOf(history, 4000 + i));
            for (int i = 0; i < kDim; ++i) values.push_back(valueOf(history, 4000 + kDim + i));
        }
        pairs.writeLayer({0}, keys, values);
        ASSERT_TRUE(pairs.consumeLayer({0}, [](const auto &) { return true; }));
        pairs.commit();
    }
    /** @brief One MTP round: propose @p depth drafts, verify them, and accept the first @p accepted. */
    void round(int slot, int depth, int accepted)
    {
        auto &request = running_[static_cast<std::size_t>(slot)];
        auto &binding = seat(slot);
        const auto from = request.rows;
        ASSERT_EQ(static_cast<std::size_t>(binding.position()), from);
        generate(request, from + static_cast<std::size_t>(accepted) + 1);
        ASSERT_NO_FATAL_FAILURE(appendPairs(slot, pairsOf(from + 1)));
        waiting_->keepPending(slot, 0);
        if (depth > 1)
        {
            auto &pairs = *owner_->shiftedBindingFor(slot);
            auto drafts = pairs.speculate();
            ASSERT_TRUE(drafts);
            for (int draft = 1; draft < depth; ++draft)
            {
                const std::vector<float> guess(kDim, 0.5f);
                ASSERT_TRUE(pairs.prepare(1)) << "a proposal always finds room";
                pairs.writeLayer({0}, guess, guess);
                ASSERT_TRUE(pairs.consumeLayer({0}, [](const auto &) { return true; }));
                pairs.commit();
            }
        }
        ASSERT_NO_FATAL_FAILURE(stage(slot, from, depth + 1, accepted + 1));
        binding.commit(accepted + 1);
        request.rows += static_cast<std::size_t>(accepted) + 1;
        ASSERT_NO_FATAL_FAILURE(appendPairs(slot, pairsOf(request.rows)));
        waiting_->setPending(slot, hiddenOf(std::span(request.tokens).first(request.rows)));
        if (bank_) ASSERT_TRUE(bank_->loadSeat(slot, stateOf(std::span(request.tokens).first(request.rows))));
    }
    /** @brief Compare everything a seat holds with a cold computation of its tokens. */
    void expectSeat(int slot)
    {
        const auto &tokens = running_[static_cast<std::size_t>(slot)].tokens;
        const auto &binding = seat(slot);
        const int rows = binding.position();
        ASSERT_LE(static_cast<std::size_t>(rows), tokens.size());
        for (int row = 0; row < rows; ++row)
        {
            const auto &page = *binding.publication().snapshot.pageAt(static_cast<std::size_t>(row / kPage));
            const auto history = historyHash(std::span(tokens).first(static_cast<std::size_t>(row) + 1));
            for (int layer = 0; layer < kLayers; ++layer)
            {
                const auto stored = page.storage(PhysicalPagePool::FrameSection{static_cast<std::size_t>(layer)});
                std::array<float, 2 * kDim> got{}, expected{};
                std::memcpy(got.data(), stored.data() + static_cast<std::size_t>(row % kPage) * sizeof(got), sizeof(got));
                for (int i = 0; i < 2 * kDim; ++i) expected[static_cast<std::size_t>(i)] = valueOf(history, 100 * layer + i);
                ASSERT_EQ(got, expected) << "slot " << slot << " row " << row << " layer " << layer << " of " << rows;
            }
        }
        if (waiting_)
        {
            const auto &pairs = *owner_->shiftedBindingFor(slot);
            ASSERT_EQ(pairs.position(), rows - waiting_->pendingRows(slot) + options_.zero_start);
            for (int row = 0; row < pairs.position(); ++row)
            {
                const auto stored = pairs.publication().snapshot.pageAt(static_cast<std::size_t>(row / kPage))->storage(PhysicalPagePool::FrameSection{0});
                std::array<float, 2 * kDim> got{}, expected{};
                std::memcpy(got.data(), stored.data() + static_cast<std::size_t>(row % kPage) * sizeof(got), sizeof(got));
                const auto history = historyHash(std::span(tokens).first(tokensOfPair(static_cast<std::size_t>(row))));
                for (int i = 0; i < 2 * kDim; ++i) expected[static_cast<std::size_t>(i)] = valueOf(history, 4000 + i);
                ASSERT_EQ(got, expected) << "slot " << slot << " pair " << row << " of " << pairs.position();
            }
            if (waiting_->pendingRows(slot))
            {
                const auto expected = hiddenOf(std::span(tokens).first(static_cast<std::size_t>(rows)));
                ASSERT_TRUE(std::equal(expected.begin(), expected.end(), waiting_->pending(slot).begin(), waiting_->pending(slot).end()));
            }
        }
        if (bank_ && rows)
        {
            std::vector<float> state(bank_->seatFloats());
            ASSERT_TRUE(bank_->copySeat(slot, state));
            ASSERT_EQ(state, stateOf(std::span(tokens).first(static_cast<std::size_t>(rows)))) << "recurrent state after " << rows;
        }
    }

    // ----- Requests -----

    /** @param output Tokens the request may generate after its prompt. */
    State open(int slot, const Tokens &tokens, std::string_view ttl = "", int output = 1)
    {
        running_[static_cast<std::size_t>(slot)] = {tokens, tokens.size()};
        const auto state = owner_->open({.slot = slot, .request_id = ++requests_, .retention = ttl, .prompt = tokens,
            .peak_rows = static_cast<int>(tokens.size()) + output - 1}, seen_, error_);
        return admitted(slot, state);
    }
    State resume(int slot) { return admitted(slot, owner_->resume(slot, seen_, error_)); }
    /** @brief Let the disk finish and continue the seat until it is ready or refused. */
    State settle(int slot, State state)
    {
        for (int round = 0; state == State::Waiting && round < 100; ++round)
        {
            owner_->wait();
            owner_->poll();
            state = resume(slot);
        }
        return state;
    }
    State start(int slot, const Tokens &tokens, std::string_view ttl = "", int output = 1)
    {
        return settle(slot, open(slot, tokens, ttl, output));
    }
    /** @brief Run rows that the pool allows now. @return Whether they ran. */
    bool step(int slot, int rows)
    {
        if (owner_->planStep({slot}, {std::vector<int>(static_cast<std::size_t>(rows), 1)}).empty()) return false;
        forward(slot, rows);
        return true;
    }
    /** @brief One committed forward: attention rows and recurrent state advance together. */
    void forward(int slot, int rows)
    {
        auto &request = running_[static_cast<std::size_t>(slot)];
        auto &binding = seat(slot);
        const auto from = std::exchange(request.rows, request.rows + static_cast<std::size_t>(rows));
        ASSERT_EQ(static_cast<std::size_t>(binding.position()), from) << "a request runs only with all its rows";
        generate(request, request.rows);
        ASSERT_NO_FATAL_FAILURE(stage(slot, from, rows, rows));
        binding.commit();
        if (waiting_)
        {
            ASSERT_NO_FATAL_FAILURE(appendPairs(slot, pairsOf(request.rows)));
            waiting_->setPending(slot, hiddenOf(std::span(request.tokens).first(request.rows)));
        }
        if (bank_) ASSERT_TRUE(bank_->loadSeat(slot, stateOf(std::span(request.tokens).first(static_cast<std::size_t>(binding.position())))));
        owner_->captureBoundary(slot);
        if (static_cast<std::size_t>(binding.position()) == request.prompt)
            owner_->publishTerminal(slot, logitsOf(std::span(request.tokens).first(request.prompt)));
    }
    /** @brief Width of the next prefill step, or zero when the prompt is complete. */
    int chunk(int slot, int limit = 16)
    {
        const auto [tokens, size, at] = running_[static_cast<std::size_t>(slot)];
        return at >= size ? 0 : static_cast<int>(owner_->prefillChunk(slot, at, std::min<std::size_t>(static_cast<std::size_t>(limit), size - at)));
    }
    /** @brief Finish the prompt, waiting for the disk whenever the pool does. @return The step widths. */
    std::vector<int> prefill(int slot)
    {
        std::vector<int> widths;
        for (int stalls = 0; const int rows = chunk(slot);)
            if (step(slot, rows)) widths.push_back(rows);
            else if (owner_->busy() && ++stalls < 100) { owner_->wait(); owner_->poll(); }
            else { ADD_FAILURE() << "the pool never made room for slot " << slot; break; }
        return widths;
    }
    /** @brief Run rows that a session has chosen. @return Every token up to the last one. */
    std::span<const std::int32_t> advance(int slot, const std::vector<int> &tokens)
    {
        auto &request = running_[static_cast<std::size_t>(slot)];
        for (std::size_t i = 0; i < tokens.size(); ++i)
            if (request.rows + i == request.tokens.size()) request.tokens.push_back(tokens[i]);
            else EXPECT_EQ(request.tokens[request.rows + i], tokens[i]);
        forward(slot, static_cast<int>(tokens.size()));
        return std::span(request.tokens).first(request.rows);
    }
    /** @brief Choose the next token of a request instead of the model. */
    void say(int slot, std::int32_t token) { running_[static_cast<std::size_t>(slot)].tokens.push_back(token); }
    /** @brief Run a request for @p rows more tokens, waiting for the disk whenever the pool does. */
    void grow(int slot, int rows)
    {
        for (int stalls = 0; rows > 0;)
            if (step(slot, 1)) --rows;
            else if (owner_->busy() && ++stalls < 1000) { owner_->wait(); owner_->poll(); }
            else FAIL() << "the pool never made room for slot " << slot;
    }
    void retire(int slot)
    {
        std::string error;
        EXPECT_TRUE(owner_->retire(slot, error)) << error;
        if (bank_) EXPECT_TRUE(bank_->resetSeat(slot));
        if (waiting_) waiting_->resetSeat(slot);
    }
    void cancel(int slot)
    {
        owner_->releaseSlot(slot);
        if (bank_) EXPECT_TRUE(bank_->resetSeat(slot));
        if (waiting_) waiting_->resetSeat(slot);
    }
    /** @brief One complete request, checked before and after its prefill. @return What it reused. */
    PooledServingObservation run(const Tokens &tokens, std::string_view ttl = "", int generated = 0, int slot = 0)
    {
        EXPECT_EQ(start(slot, tokens, ttl, generated + 1), State::Ready) << error_;
        const auto reused = seen_;
        expectSeat(slot);
        (void)prefill(slot);
        for (int i = 0; i < generated; ++i) EXPECT_TRUE(step(slot, 1));
        expectSeat(slot);
        retire(slot);
        return reused;
    }

    // ----- Cache state -----

    /** @brief Learn what other servers have on disk now. */
    void look()
    {
        cache().lookAround();
        while (cache().disk()->looking())
        {
            owner_->poll();
            std::this_thread::yield();
        }
    }
    const PooledPrefixCache::Entry *entry(const Tokens &tokens)
    {
        for (const auto &[id, entry] : cache().entries())
            if (entry.content.tokens == tokens) return &entry;
        return nullptr;
    }
    std::size_t pages(const Tokens &tokens) { return entry(tokens) ? entry(tokens)->residentPages() : 0; }
    /** @brief makeRoom() that waits for the disk. */
    Room makeRoom(std::size_t frames)
    {
        auto room = cache().makeRoom(frames);
        for (int round = 0; room == Room::Waiting && round < 100; ++round)
        {
            owner_->wait();
            owner_->poll();
            room = cache().makeRoom(frames);
        }
        return room;
    }
    void moveToDisk() { EXPECT_EQ(makeRoom(options_.frames), Room::Ready); }
    /** @brief Run other prompts until logits, states and pages of @p tokens are only on disk. */
    void leaveOnlyTheDiskCopy(const Tokens &tokens)
    {
        moveToDisk();
        for (int i = 0; i < 16; ++i)
        {
            ASSERT_TRUE(entry(tokens));
            const auto &content = entry(tokens)->content;
            const bool states = std::any_of(content.checkpoints.begin(), content.checkpoints.end(),
                [](const auto &checkpoint) { return checkpoint.image != nullptr; });
            if (!content.terminal && !states) return;
            (void)run(prompt(9, 100 + ++fillers_));
            moveToDisk();
        }
        FAIL() << "the prompt never left RAM";
    }
    /** @return Frames of the shifted pool that neither a request nor a cached prompt reads. */
    std::size_t lostPairs()
    {
        if (!shifted_) return 0;
        std::set<std::size_t> frames;
        for (const auto &[id, entry] : cache().entries())
            for (std::size_t page = 0; page < entry.residentPages(); ++page)
                if (const auto frame = entry.ram->frame(page).shifted; frame.generation) frames.insert(frame.index);
        return shifted_->pool().geometry().frames - shifted_->pool().unprotectedFrames() - frames.size();
    }
    std::size_t cachedFrames()
    {
        std::set<std::size_t> frames;
        for (const auto &[id, entry] : cache().entries())
            for (std::size_t page = 0; page < entry.residentPages(); ++page) frames.insert(entry.ram->frame(page).main.index);
        return frames.size();
    }
    void damage(const StoredExtentRef &extent, std::uint64_t at = 100)
    {
        std::fstream file(cache().disk()->path(), std::ios::in | std::ios::out | std::ios::binary);
        const auto offset = static_cast<std::streamoff>(cache().disk()->offsetOf(extent->slots.front()) + at);
        file.seekg(offset);
        const char old = static_cast<char>(file.get());
        file.seekp(offset);
        file.put(static_cast<char>(old ^ 4));
        ASSERT_TRUE(file.good());
    }
    /** @return What is left of every bounded resource, for a failure message. */
    std::string resources()
    {
        const auto &table = instance_->table();
        return "free frames " + std::to_string(pool().unprotectedFrames()) + ", roots " +
            std::to_string(table.occupiedBanks()) + "/" + std::to_string(table.bankCount()) + ", entries " +
            std::to_string(cache().size());
    }
    const StoredPrompt &stored(const Tokens &tokens) { return cache().disk()->prompt(entry(tokens)->stored.value()); }

private:
    struct Request
    {
        Tokens tokens; ///< Prompt, then what was generated.
        std::size_t prompt = 0;
        std::size_t rows = 0; ///< Rows it has, also while it is suspended.
    };
    /** @brief Let the model choose tokens until the request has @p size of them. */
    static void generate(Request &request, std::size_t size)
    {
        while (request.tokens.size() < size)
            request.tokens.push_back(static_cast<std::int32_t>(historyHash(request.tokens) % 5000));
    }
    /** @brief Write and read every layer of new main rows. Those from @p right on belong to wrong drafts. */
    void stage(int slot, std::size_t from, int rows, int right)
    {
        const auto &request = running_[static_cast<std::size_t>(slot)];
        auto &binding = seat(slot);
        ASSERT_TRUE(binding.prepare(rows)) << "a planned step never meets pool pressure";
        for (int layer = 0; layer < kLayers; ++layer)
        {
            std::vector<float> keys, values;
            for (int row = 0; row < rows; ++row)
            {
                const auto history = row < right ? historyHash(std::span(request.tokens).first(from + static_cast<std::size_t>(row) + 1)) : 1u;
                for (int i = 0; i < kDim; ++i) keys.push_back(valueOf(history, 100 * layer + i));
                for (int i = 0; i < kDim; ++i) values.push_back(valueOf(history, 100 * layer + kDim + i));
            }
            binding.writeLayer({static_cast<std::size_t>(layer)}, keys, values);
            ASSERT_TRUE(binding.consumeLayer({static_cast<std::size_t>(layer)}, [&](const auto &view) {
                return view.rows() == static_cast<int>(from) + rows;
            }));
        }
    }
    State admitted(int slot, State state)
    {
        const auto &request = running_[static_cast<std::size_t>(slot)];
        EXPECT_EQ(owner_->bindingFor(slot) == nullptr, state == State::Refused);
        EXPECT_EQ(error_.empty(), state != State::Refused);
        if (state != State::Ready) return state;
        running_[static_cast<std::size_t>(slot)].rows = static_cast<std::size_t>(seen_.restored_rows);
        EXPECT_EQ(seat(slot).position(), seen_.restored_rows);
        EXPECT_EQ(seen_.hit, seen_.restored_rows > 0);
        EXPECT_EQ(seen_.source_tier == "-", !seen_.hit);
        EXPECT_EQ(seen_.matched_blocks, (seen_.restored_rows + kPage - 1) / kPage);
        const bool complete = static_cast<std::size_t>(seen_.restored_rows) == request.prompt;
        EXPECT_EQ(seen_.terminal_logits.empty(), !complete);
        if (complete)
        {
            const auto expected = logitsOf(request.tokens);
            EXPECT_TRUE(std::equal(expected.begin(), expected.end(), seen_.terminal_logits.begin(), seen_.terminal_logits.end()));
        }
        return state;
    }

    Options options_;
    TempDir own_;
    std::optional<PagedKVInstance> instance_, shifted_;
    std::shared_ptr<PhysicalMemoryAuthority> waiting_authority_;
    std::unique_ptr<CPUServingMTPState> waiting_;
    std::shared_ptr<PhysicalMemoryAuthority> host_, live_;
    HybridKVCacheConfig hybrid_;
    std::unique_ptr<CPUServingRecurrentStateBank> bank_;
    std::unique_ptr<JoinedServingSeatState> joined_;
    std::unique_ptr<PooledServingSlotOwner> owner_;
    std::shared_ptr<PrefixCacheTierTelemetry> ram_, disk_;
    std::vector<Request> running_;
    PooledServingObservation seen_;
    std::string error_;
    std::uint64_t requests_ = 0;
    int fillers_ = 0;
};
} // namespace

// ===========================================================================
// Reuse
// ===========================================================================

/** @test Every kind of overlap ends at the longest usable token, from RAM and
 * from disk, and the seat then holds exactly what a cold run would. */
TEST(PooledServingSlotOwner, WarmPromptsReuseTheLongestPrefix)
{
    const auto base = prompt(29); // Three full pages and five rows.
    const auto changed = [&](int at, int size) {
        auto tokens = prompt(size);
        for (std::size_t i = static_cast<std::size_t>(at); i < tokens.size(); ++i) tokens[i] += 500000;
        return tokens;
    };
    const auto first = [&](int size) { return Tokens(base.begin(), base.begin() + size); };
    for (const bool disk : {false, true})
    {
        SCOPED_TRACE(disk ? "disk" : "ram");
        Server server({.seats = 1, .disk_slots = disk ? 100u : 0u});
        EXPECT_FALSE(server.run(base, "", 3).hit);
        for (const auto &[tokens, rows] : std::vector<std::pair<Tokens, int>>{
                 {base, 29},            // The same prompt, logits included.
                 {prompt(45), 29},      // A continuation.
                 {first(20), 19},       // A shorter one has no logits of its own.
                 {first(16), 15}, {first(17), 16},
                 {changed(20, 40), 20}, // A changed question, inside a page,
                 {changed(16, 40), 16}, // at a page boundary,
                 {changed(3, 40), 3},   // and inside the first page.
                 {changed(28, 29), 28}, {changed(0, 40), 0}, {first(1), 0}})
        {
            SCOPED_TRACE(rows);
            if (disk) server.moveToDisk();
            ASSERT_EQ(server.start(0, tokens), State::Ready) << server.error();
            EXPECT_EQ(server.seen().restored_rows, rows);
            EXPECT_TRUE(server.seen().lookup_enabled);
            EXPECT_EQ(server.seen().source_tier, !rows ? "-" : disk ? "disk" : "ram");
            server.expectSeat(0);
            (void)server.prefill(0);
            server.expectSeat(0);
            server.cancel(0);
        }
        EXPECT_EQ(server.cache().size(), 1u) << "cancelled requests keep nothing";
    }
}

/** @test Requests share the committed pages of a request that is still running.
 * Whole pages are the same frames; a partly used page is copied, so neither
 * request can change what the other one reads. */
TEST(PooledServingSlotOwner, RunningRequestsShareCommittedPages)
{
    Server server({.seats = 3});
    const auto base = prompt(20);
    ASSERT_EQ(server.open(0, base, "", 6), State::Ready);
    ASSERT_TRUE(server.step(0, 16));
    // The producer has two pages. Both are shared before it has finished.
    ASSERT_EQ(server.open(1, base, "", 6), State::Ready);
    EXPECT_EQ(server.seen().restored_rows, 16);
    EXPECT_EQ(server.seen().source_tier, "ram");
    const auto frame = [&](int slot, std::size_t page) { return server.seat(slot).publication().snapshot.pageAt(page)->frameIdentity(); };
    EXPECT_EQ(frame(0, 0), frame(1, 0));
    EXPECT_EQ(frame(0, 1), frame(1, 1));
    (void)server.prefill(0);
    (void)server.prefill(1);
    // Now a complete prompt with its logits.
    ASSERT_EQ(server.open(2, base, "", 6), State::Ready);
    EXPECT_EQ(server.seen().restored_rows, 20);
    EXPECT_NE(frame(2, 2), frame(0, 2));
    EXPECT_NE(frame(2, 2), frame(1, 2));
    for (int i = 0; i < 5; ++i)
        for (const int slot : {2, 0, 1}) ASSERT_TRUE(server.step(slot, 1));
    for (const int slot : {0, 1, 2}) server.expectSeat(slot);
    server.cancel(1);
    server.expectSeat(0);
    server.expectSeat(2);
    server.retire(0);
    server.expectSeat(2);
    server.retire(2);
    EXPECT_EQ(server.cache().size(), 1u) << "the same prompt is kept once";
    EXPECT_EQ(server.pool().unprotectedFrames(), 64u - 3u);
    EXPECT_EQ(server.run(base).restored_rows, 20);
}

/** @test Identical prompts that start together compute independently, and the
 * second one to finish finds the prompt already kept. */
TEST(PooledServingSlotOwner, IdenticalPromptsRunIndependently)
{
    Server server({});
    const auto base = prompt(16);
    ASSERT_EQ(server.open(0, base), State::Ready);
    ASSERT_EQ(server.open(1, base), State::Ready);
    EXPECT_FALSE(server.seen().hit);
    (void)server.prefill(0);
    (void)server.prefill(1);
    server.retire(0);
    server.expectSeat(1);
    server.retire(1);
    EXPECT_EQ(server.cache().size(), 1u);
    EXPECT_EQ(server.pool().unprotectedFrames(), 62u);
}

/** @test Branches of one conversation are kept separately and share the pages of
 * their common start. */
TEST(PooledServingSlotOwner, BranchesShareTheirCommonPages)
{
    Server server({});
    const auto left = prompt(40, 1, 20), right = prompt(40, 2, 20);
    (void)server.run(left);
    EXPECT_EQ(server.run(right).restored_rows, 20);
    EXPECT_EQ(server.cache().size(), 2u);
    EXPECT_EQ(server.pool().unprotectedFrames(), 64u - (5u + 3u)) << "two common pages";
    EXPECT_EQ(server.run(left).restored_rows, 40);
    EXPECT_EQ(server.run(right).restored_rows, 40);
}

/** @test Many prompts share a few logits rows. One that lost its row computes its
 * last token again. */
TEST(PooledServingSlotOwner, LogitsRowsAreSharedByManyPrompts)
{
    Server server({.seats = 1, .rows = 2});
    for (int i = 0; i < 4; ++i) (void)server.run(prompt(16, i));
    for (const auto &[salt, rows] : std::map<int, int, std::greater<>>{{3, 16}, {2, 16}, {1, 15}, {0, 15}})
    {
        ASSERT_EQ(server.open(0, prompt(16, salt)), State::Ready);
        EXPECT_EQ(server.seen().restored_rows, rows) << salt;
        server.cancel(0);
    }
    Server off({.seats = 1, .rows = 0}); // --prefix-cache-terminal-state off
    (void)off.run(prompt(16));
    EXPECT_EQ(off.run(prompt(16)).restored_rows, 15);
}

/** @test Cache hits keep working however many different prompts a server has served.
 * Nothing that a hit uses may be left behind. */
TEST(PooledServingSlotOwner, HitsKeepWorkingAfterManyDifferentPrompts)
{
    Server server({.seats = 1, .prompts = 2});
    for (int i = 0; i < 300; ++i)
    {
        (void)server.run(prompt(20, i));
        ASSERT_EQ(server.open(0, prompt(20, i)), State::Ready) << i << ": " << server.error();
        ASSERT_EQ(server.seen().restored_rows, 20);
        if (i % 2) server.cancel(0);
        else server.retire(0);
    }
}

/** @test With prefix reuse off nothing is looked up and nothing is kept. */
TEST(PooledServingSlotOwner, ReuseCanBeSwitchedOff)
{
    Server server({.rows = 0, .reuse = PooledPrefixReuse::Disabled});
    for (int i = 0; i < 2; ++i)
    {
        const auto seen = server.run(prompt(20), "24h", 4);
        EXPECT_FALSE(seen.lookup_enabled);
        EXPECT_FALSE(seen.hit);
    }
    EXPECT_EQ(server.cache().size(), 0u);
    EXPECT_EQ(server.pool().unprotectedFrames(), 64u);
}

/** @test The index never holds more prompts than planned, and it is never a limit
 * on how many different prompts a server can take. */
TEST(PooledServingSlotOwner, IndexIsBoundedAndNeverRefusesARequest)
{
    for (const std::size_t disk : {0u, 100u})
    {
        Server server({.seats = 2, .disk_slots = disk, .prompts = 3});
        for (int i = 0; i < 8; ++i)
        {
            EXPECT_FALSE(server.run(prompt(16, i)).hit);
            EXPECT_LE(server.cache().size(), 3u);
        }
        EXPECT_TRUE(server.run(prompt(16, 7)).hit);
        EXPECT_FALSE(server.run(prompt(16, 0)).hit);
        // Two running requests leave room for one cached prompt.
        ASSERT_EQ(server.open(0, prompt(16, 20)), State::Ready);
        ASSERT_EQ(server.open(1, prompt(16, 21)), State::Ready);
        EXPECT_EQ(server.cache().size(), 1u);
    }
}

/** @test A request that cannot start changes nothing. */
TEST(PooledServingSlotOwner, RefusalsChangeNothing)
{
    Server server({});
    (void)server.run(prompt(16));
    EXPECT_EQ(server.open(0, prompt(16), "5m"), State::Refused);
    EXPECT_NE(server.error().find("accepted values"), std::string::npos) << server.error();
    ASSERT_EQ(server.open(0, prompt(16)), State::Ready);
    PooledServingObservation seen;
    std::string error;
    const auto tokens = prompt(9);
    EXPECT_EQ(server.owner().open({.slot = 0, .request_id = 99, .prompt = tokens, .peak_rows = 9}, seen, error), State::Refused);
    EXPECT_NE(error.find("another request"), std::string::npos) << error;
    EXPECT_EQ(server.seat(0).position(), 16);
    EXPECT_EQ(server.owner().open({.slot = 1, .request_id = 0, .prompt = tokens, .peak_rows = 9}, seen, error), State::Refused);
    EXPECT_EQ(server.owner().open({.slot = 7, .request_id = 5, .prompt = tokens, .peak_rows = 9}, seen, error), State::Refused);
    EXPECT_EQ(server.owner().open({.slot = 1, .request_id = 5, .prompt = {}, .peak_rows = 9}, seen, error), State::Refused);
    EXPECT_EQ(server.owner().resume(0, seen, error), State::Refused) << "a running seat waits for nothing";
    EXPECT_EQ(server.owner().bindingFor(1), nullptr);
    EXPECT_EQ(server.cache().size(), 1u);
    server.cancel(0);
    // A request that ends before its prompt does cannot be kept as that prompt.
    ASSERT_EQ(server.open(1, prompt(16, 5)), State::Ready);
    ASSERT_TRUE(server.step(1, 8));
    EXPECT_FALSE(server.owner().retire(1, error));
    EXPECT_NE(error.find("8 of 16 prompt tokens"), std::string::npos) << error;
}

// ===========================================================================
// Pressure
// ===========================================================================

/** @test Pressure takes exactly the missing pages from the lowest-ranked prompt,
 * last page first. With a disk the prompt is written once, before its first page
 * leaves; later pages leave without I/O. Without one the prompt gets shorter. */
TEST(PooledServingSlotOwner, PressureTakesExactlyTheMissingPagesLastPageFirst)
{
    for (const bool disk : {false, true})
    {
        SCOPED_TRACE(disk ? "disk" : "ram only");
        Server server({.frames = 20, .seats = 1, .disk_slots = disk ? 100u : 0u});
        const auto older = prompt(64, 1), newer = prompt(64, 2);
        (void)server.run(older);
        (void)server.run(newer);
        ASSERT_EQ(server.pool().unprotectedFrames(), 4u);
        EXPECT_EQ(server.cache().makeRoom(4), Room::Ready);
        EXPECT_EQ(server.operations(true, PrefixTierEvent::Write), 0u) << "free space is no reason to move";

        EXPECT_EQ(server.cache().makeRoom(6), disk ? Room::Waiting : Room::Ready);
        if (disk)
        {
            EXPECT_EQ(server.pages(older), 8u) << "nothing leaves before its copy is complete";
            ASSERT_EQ(server.makeRoom(6), Room::Ready);
            EXPECT_EQ(server.bytes(true, PrefixTierEvent::Write), 8 * kFrameBytes + kVocab * sizeof(float));
        }
        EXPECT_EQ(server.pool().unprotectedFrames(), 6u);
        EXPECT_EQ(server.cache().makeRoom(9), Room::Ready) << "the rest leaves at once";
        EXPECT_EQ(server.pool().unprotectedFrames(), 9u);
        EXPECT_EQ(server.pages(newer), 8u);
        const Tokens head(older.begin(), older.begin() + 24);
        EXPECT_EQ(server.pages(disk ? older : head), 3u);
        EXPECT_EQ(server.operations(true, PrefixTierEvent::Write), disk ? 1u : 0u);

        ASSERT_EQ(server.start(0, older), State::Ready);
        EXPECT_EQ(server.seen().restored_rows, disk ? 64 : 24);
        EXPECT_EQ(server.seen().source_tier, disk ? "disk" : "ram");
        server.expectSeat(0);
        if (disk) EXPECT_EQ(server.bytes(true, PrefixTierEvent::Read), 5 * kFrameBytes) << "only the missing pages are read";
        server.cancel(0);

        // More than the cache can give releases nothing.
        const auto before = server.cachedFrames();
        EXPECT_EQ(server.makeRoom(21), Room::None);
        EXPECT_EQ(server.cachedFrames(), before);
    }
}

/** @test A page that several prompts share leaves with its last reader, and it is
 * written to disk once. */
TEST(PooledServingSlotOwner, SharedPagesMoveOnce)
{
    Server server({.frames = 20, .seats = 1, .disk_slots = 100});
    const auto turn = prompt(32), next = prompt(64), other = prompt(32, 9);
    (void)server.run(turn);
    (void)server.run(next);
    (void)server.run(other);
    ASSERT_EQ(server.pool().unprotectedFrames(), 8u);
    // The first turn is the oldest, but all its pages belong to the next one too.
    ASSERT_EQ(server.makeRoom(9), Room::Ready);
    EXPECT_EQ(server.pages(turn), 4u);
    EXPECT_EQ(server.pages(next), 7u);
    EXPECT_FALSE(server.entry(turn)->stored);
    ASSERT_EQ(server.makeRoom(12), Room::Ready);
    EXPECT_EQ(server.pages(next), 4u);
    // From here both must yield. Only the first turn's logits are new to the disk.
    const auto used = server.cache().disk()->usedBytes();
    ASSERT_EQ(server.makeRoom(13), Room::Ready);
    EXPECT_EQ(server.pages(turn), 3u);
    EXPECT_EQ(server.pages(next), 3u);
    EXPECT_EQ(server.cache().disk()->usedBytes(), used + 2 * kSlotBytes) << "logits and manifest";
    EXPECT_EQ(server.stored(turn).pages[3], server.stored(next).pages[3]);
    EXPECT_EQ(server.pages(other), 4u);
    EXPECT_EQ(server.run(next).restored_rows, 64);
    EXPECT_EQ(server.run(turn).restored_rows, 32);
    EXPECT_EQ(server.run(other).restored_rows, 32);
}

/** @test A normal end writes the prompts that are only in RAM, the highest rank first and as
 * far as the quota goes. The next server has them. */
TEST(PooledServingSlotOwner, PromptsInRAMSurviveANormalEnd)
{
    TempDir directory;
    const Options options{.frames = 40, .disk_slots = 18, .directory = directory.path};
    {
        Server server(options);
        for (const auto &[salt, ttl] : std::vector<std::pair<int, const char *>>{{1, "24h"}, {2, ""}, {3, ""}, {4, "24h"}})
            (void)server.run(prompt(32, salt), ttl);
        EXPECT_EQ(server.cache().disk()->usedBytes(), 0u) << "nothing moves while there is room";
        server.cache().persist();
        EXPECT_FALSE(server.owner().busy());
    }
    Server restarted(options);
    EXPECT_EQ(restarted.cache().size(), 3u) << "four pages, logits and manifest each";
    EXPECT_FALSE(restarted.entry(prompt(32, 2)));
    for (const int salt : {1, 3, 4})
    {
        const auto seen = restarted.run(prompt(32, salt));
        EXPECT_EQ(seen.restored_rows, 32);
        EXPECT_EQ(seen.source_tier, "disk");
    }
}

/** @test Prompts with a common start leave RAM together. Their common pages are written once,
 * although neither was on disk before. */
TEST(PooledServingSlotOwner, CommonPagesAreWrittenOnce)
{
    Server server({.frames = 40, .seats = 1, .disk_slots = 100});
    std::vector<Tokens> branches;
    for (int i = 0; i < 4; ++i)
    {
        branches.push_back(prompt(48));
        for (std::size_t at = 32; at < 48; ++at) branches.back()[at] += 1000 * i;
        (void)server.run(branches.back());
    }
    ASSERT_EQ(server.cachedFrames(), 4u + 4u * 2u);
    server.moveToDisk();
    EXPECT_EQ(server.bytes(true, PrefixTierEvent::Write), (4 + 4 * 2) * kFrameBytes + 4 * kVocab * sizeof(float));
    for (const auto &tokens : branches) EXPECT_EQ(server.run(tokens).restored_rows, 48);
}

/** @test A page that came back from disk has a copy there. It leaves again, and a
 * prompt that extends it is written, without writing that page again. */
TEST(PooledServingSlotOwner, PagesFromDiskAreNotWrittenAgain)
{
    Server server({.frames = 20, .seats = 1, .disk_slots = 100});
    const auto turn = prompt(32), next = prompt(56);
    (void)server.run(turn);
    server.moveToDisk();
    EXPECT_EQ(server.run(next).source_tier, "disk");
    const auto written = server.bytes(true, PrefixTierEvent::Write);
    server.moveToDisk();
    EXPECT_EQ(server.bytes(true, PrefixTierEvent::Write) - written, 3 * kFrameBytes + kVocab * sizeof(float));
    EXPECT_GT(server.bytes(true, PrefixTierEvent::BackingReuse), 0u);
    EXPECT_EQ(server.run(next).restored_rows, 56);
}

/** @test The worked example of the design, one page for 0.1M tokens. A prompt with a
 * longer TTL outlasts a newer one with a shorter TTL, and a prompt keeps its
 * first page as long as nothing needs it. */
TEST(PooledServingSlotOwner, LongerPriorityOutlastsNewerPrompts)
{
    clock_seconds = 1000;
    Server server({.frames = 11, .seats = 1, .disk_slots = 200});
    const auto a = prompt(80, 1), b = prompt(80, 2), c = prompt(80, 3), d = prompt(80, 4);
    const auto expect = [&](std::array<std::size_t, 4> pages) {
        EXPECT_EQ((std::array{server.pages(a), server.pages(b), server.pages(c), server.pages(d)}), pages);
    };
    (void)server.run(a, "30m");
    expect({10, 0, 0, 0});
    (void)server.run(b, "12h");
    expect({1, 10, 0, 0});
    (void)server.run(c, "30m");
    expect({0, 1, 10, 0});
    (void)server.run(d);
    expect({0, 1, 0, 10});
    EXPECT_EQ(server.run(b).restored_rows, 80);
}

/** @test A TTL is measured from the last request that used the prompt, in wall
 * time, from RAM and from disk. When it runs out the prompt stays until
 * something needs its place. */
TEST(PooledServingSlotOwner, UseRenewsPriority)
{
    for (const std::size_t disk : {0u, 100u})
    {
        SCOPED_TRACE(disk);
        clock_seconds = 100;
        Server server({.seats = 1, .disk_slots = disk, .prompts = 3});
        const auto kept = prompt(16, 1);
        (void)server.run(kept, "30m");
        if (disk) server.moveToDisk();
        clock_seconds = 1800;
        ASSERT_EQ(server.start(0, kept), State::Ready);
        EXPECT_EQ(server.seen().source_tier, disk ? "disk" : "ram");
        server.cancel(0);
        clock_seconds = 1901; // Past the first TTL, inside the renewed one.
        for (int i = 2; i < 6; ++i) (void)server.run(prompt(16, i));
        EXPECT_TRUE(server.entry(kept));
        clock_seconds = 3600; // Exactly 30 minutes after the last use.
        EXPECT_TRUE(server.entry(kept)) << "time alone removes nothing";
        (void)server.run(prompt(16, 6));
        EXPECT_FALSE(server.entry(kept));
    }
}

/** @test The disk makes room by dropping prompts that rank lower, and only when
 * that is enough. A prompt that ranks below everything on disk is dropped
 * without writing it. */
TEST(PooledServingSlotOwner, DiskKeepsTheHigherRankedPrompts)
{
    clock_seconds = 1000;
    Server server({.seats = 1, .disk_slots = 9}); // Two prompts of two pages, logits and manifest.
    const auto low = prompt(16, 1), high = prompt(16, 2), next = prompt(16, 3), plain = prompt(16, 4);
    (void)server.run(low);
    (void)server.run(high, "24h");
    server.moveToDisk();
    EXPECT_TRUE(server.entry(low)->stored);
    (void)server.run(next, "24h");
    server.moveToDisk();
    EXPECT_FALSE(server.entry(low)) << "the lowest-ranked prompt left the last tier";
    EXPECT_TRUE(server.entry(high)->stored);
    EXPECT_TRUE(server.entry(next)->stored);
    const auto written = server.operations(true, PrefixTierEvent::Write);
    (void)server.run(plain);
    server.moveToDisk();
    EXPECT_FALSE(server.entry(plain));
    EXPECT_TRUE(server.entry(high)->stored);
    EXPECT_TRUE(server.entry(next)->stored);
    EXPECT_EQ(server.operations(true, PrefixTierEvent::Write), written);
    // Larger than the whole tier: nothing on disk is sacrificed for it.
    (void)server.run(prompt(72, 5), "24h");
    server.moveToDisk();
    EXPECT_TRUE(server.entry(high)->stored);
    EXPECT_TRUE(server.entry(next)->stored);
}

/** @test A prompt that loses its place on disk keeps what a running request holds
 * in RAM, and stays usable up to there. */
TEST(PooledServingSlotOwner, LosingTheDiskCopyKeepsTheResidentHead)
{
    clock_seconds = 1000;
    Server server({.frames = 20, .disk_slots = 7}); // One prompt of four pages.
    const auto first = prompt(32, 1), better = prompt(32, 2);
    (void)server.run(first);
    server.moveToDisk();
    ASSERT_EQ(server.start(1, prompt(17, 1), "", 8), State::Ready); // Holds the first two pages.
    ASSERT_EQ(server.seen().restored_rows, 16);
    EXPECT_EQ(server.pages(first), 2u);
    (void)server.run(better, "24h");
    ASSERT_EQ(server.makeRoom(17), Room::Ready);
    EXPECT_TRUE(server.entry(better)->stored);
    EXPECT_FALSE(server.entry(first)) << "its disk copy made room for a better prompt";
    ASSERT_EQ(server.start(0, first), State::Ready);
    EXPECT_EQ(server.seen().restored_rows, 16);
    EXPECT_EQ(server.seen().source_tier, "ram");
    server.expectSeat(0);
    server.expectSeat(1);
}

/** @test When the disk fails, running requests still get their pages. The prompt
 * that could not be written is lost only when its pages are needed. */
TEST(PooledServingSlotOwner, FailedWritesNeverStopRequests)
{
    Server server({.frames = 20, .seats = 1, .disk_slots = 100});
    const auto older = prompt(64, 1), newer = prompt(64, 2);
    (void)server.run(older);
    (void)server.run(newer);
    {
        const ScopedPrefixDiskHooks hooks([](auto, auto) { return ENOSPC; }, {}, {});
        EXPECT_EQ(server.cache().makeRoom(6), Room::Waiting);
        server.owner().wait();
        server.owner().poll();
        EXPECT_EQ(server.pages(older), 8u) << "a failed write takes nothing away";
        EXPECT_EQ(server.run(older).restored_rows, 64);
        EXPECT_EQ(server.run(prompt(80, 3), "", 4).restored_rows, 0);
    }
    EXPECT_EQ(server.cache().disk()->usedBytes(), 0u);
    (void)server.run(prompt(64, 4));
    server.moveToDisk();
    EXPECT_GT(server.cache().disk()->usedBytes(), 0u) << "a repaired disk is used again";
    EXPECT_EQ(server.run(prompt(64, 4)).source_tier, "disk");
}

// ===========================================================================
// Waiting for the disk
// ===========================================================================

/** @test While one request waits for its prompt, others start, run and finish. */
TEST(PooledServingSlotOwner, OthersRunWhileOneWaitsForTheDisk)
{
    Server server({.seats = 2, .disk_slots = 100});
    const auto cold = prompt(40, 1);
    (void)server.run(cold);
    server.moveToDisk();
    DiskGate gate;
    const ScopedPrefixDiskHooks hooks({}, [&](auto) { return gate.pass(); }, {});
    ASSERT_EQ(server.open(0, cold), State::Waiting);
    gate.reached();
    EXPECT_EQ(server.resume(0), State::Waiting);
    EXPECT_FALSE(server.owner().ready());
    EXPECT_TRUE(server.owner().busy());
    EXPECT_FALSE(server.run(prompt(40, 2), "", 5, /*slot=*/1).hit);
    EXPECT_EQ(server.run(prompt(40, 2), "", 5, /*slot=*/1).source_tier, "ram");
    EXPECT_EQ(server.resume(0), State::Waiting);
    gate.open();
    ASSERT_EQ(server.settle(0, State::Waiting), State::Ready) << server.error();
    EXPECT_EQ(server.seen().restored_rows, 40);
    EXPECT_EQ(server.seen().source_tier, "disk");
    server.expectSeat(0);
    server.retire(0);
}

/** @test Requests that need the same stored pages wait for one read. */
TEST(PooledServingSlotOwner, OneReadServesEveryWaitingRequest)
{
    Server server({.seats = 3, .disk_slots = 100});
    const auto base = prompt(40);
    (void)server.run(base);
    server.moveToDisk();
    DiskGate gate;
    const ScopedPrefixDiskHooks hooks({}, [&](auto) { return gate.pass(); }, {});
    ASSERT_EQ(server.open(0, prompt(24)), State::Waiting);
    gate.reached();
    ASSERT_EQ(server.open(1, prompt(20)), State::Waiting);
    ASSERT_EQ(server.open(2, prompt(60)), State::Waiting); // Needs more than the first read brings.
    gate.open();
    for (const auto &[slot, rows] : std::map<int, int>{{0, 23}, {1, 19}, {2, 40}})
    {
        ASSERT_EQ(server.settle(slot, State::Waiting), State::Ready) << server.error();
        EXPECT_EQ(server.seen().restored_rows, rows);
        server.expectSeat(slot);
    }
    EXPECT_EQ(server.operations(true, PrefixTierEvent::Read), 2u);
    EXPECT_EQ(server.bytes(true, PrefixTierEvent::Read), 5 * kFrameBytes) << "no page is read twice";
    for (const int slot : {0, 1, 2}) server.cancel(slot);
}

/** @test A request can be cancelled at any moment of its wait. The read finishes
 * into the cache and every page stays accounted for. */
TEST(PooledServingSlotOwner, CancelWhileWaitingLosesNothing)
{
    Server server({.frames = 16, .seats = 2, .disk_slots = 100});
    const auto base = prompt(40);
    (void)server.run(base);
    server.moveToDisk();
    {
        DiskGate gate;
        const ScopedPrefixDiskHooks hooks({}, [&](auto) { return gate.pass(); }, {});
        ASSERT_EQ(server.open(0, base), State::Waiting);
        gate.reached();
        server.cancel(0);
        // The frames of the read are not free, and its entry cannot leave.
        EXPECT_EQ(server.pool().unprotectedFrames(), 11u);
        EXPECT_EQ(server.cache().makeRoom(16), Room::None);
        gate.open();
        server.owner().wait();
    }
    // Finished, but not installed yet.
    ASSERT_EQ(server.open(0, prompt(24)), State::Waiting);
    server.cancel(0);
    server.owner().poll();
    EXPECT_EQ(server.pages(base), 5u);
    EXPECT_EQ(server.run(base).source_tier, "ram");
    server.moveToDisk();
    EXPECT_EQ(server.pool().unprotectedFrames(), 16u);
}

/** @test A cancelled request leaves its read behind, and its seat is free at once. However many
 * such reads wait for a slow disk, the requests that run now still get their pages. */
TEST(PooledServingSlotOwner, ReadsOfCancelledRequestsTakeNoPlaceFromRunningOnes)
{
    Server server({.frames = 64, .seats = 2, .disk_slots = 200});
    constexpr int kReads = 12;
    for (int i = 0; i < kReads; ++i) (void)server.run(prompt(16, 10 + i));
    server.moveToDisk();
    DiskGate gate;
    const ScopedPrefixDiskHooks hooks({}, [&](auto) { return gate.pass(); }, {});
    for (int i = 0; i < kReads; ++i)
    {
        ASSERT_NE(server.open(0, prompt(16, 10 + i)), State::Refused) << server.error();
        if (!i) gate.reached();
        server.cancel(0);
    }
    ASSERT_TRUE(server.owner().busy());
    EXPECT_FALSE(server.run(prompt(40, 2), "", 5, /*slot=*/1).hit);
    gate.open();
    while (server.owner().busy())
    {
        server.owner().wait();
        server.owner().poll();
    }
    EXPECT_EQ(server.operations(true, PrefixTierEvent::Read), 3u) << "one more than there are seats";
    EXPECT_EQ(server.run(prompt(16, 10)).source_tier, "ram") << "a finished read stays useful";
    EXPECT_EQ(server.run(prompt(16, 10 + kReads - 1)).source_tier, "disk") << "a read that had to wait lost nothing";
}

/** @test A read that finds no room for the logits of its prompt has not begun. However often it is tried, a later one still can. */
TEST(PooledServingSlotOwner, AReadThatCannotBeginTakesNoPlace)
{
    Server server({.frames = 64, .seats = 2, .disk_slots = 200, .rows = 1});
    for (const int which : {1, 2})
    {
        (void)server.run(prompt(16, which));
        server.moveToDisk(); // Before the next prompt takes the only row.
    }
    const auto settled = [&](int slot, State state, int tries) {
        for (; state == State::Waiting && tries; --tries)
        {
            server.owner().wait();
            server.owner().poll();
            state = server.resume(slot);
        }
        return state;
    };
    ASSERT_EQ(settled(0, server.open(0, prompt(16, 1)), 50), State::Ready) << server.error();
    ASSERT_EQ(settled(1, server.open(1, prompt(16, 2)), 20), State::Waiting) << "the other request holds the only row for logits";
    server.cancel(0);
    EXPECT_EQ(settled(1, State::Waiting, 50), State::Ready) << server.error();
    server.cancel(1);
}

/** @test A suspended request that is cancelled leaves its write behind, and its seat is free at once.
 * However many such writes a slow disk would collect, a running request can still publish its pages. */
TEST(PooledServingSlotOwner, WritesOfCancelledRequestsTakeNoPlaceFromRunningOnes)
{
    Server server({.frames = 40, .seats = 2, .disk_slots = 200, .prompts = 4});
    ASSERT_EQ(server.open(0, prompt(8, 1), "", 9), State::Ready);
    (void)server.prefill(0);
    DiskGate gate;
    const ScopedPrefixDiskHooks hooks([&](auto, auto) { return gate.pass(); }, {}, {});
    const std::shared_ptr<void> opened(nullptr, [&](void *) { gate.open(); }); // Also after a failed check.
    for (int i = 0; i < 16; ++i)
    {
        ASSERT_EQ(server.open(1, prompt(9, 10 + i), "", 8), State::Ready) << server.error();
        (void)server.prefill(1);
        // The older request asks for one page more than there is, but does not run yet.
        const auto rows = static_cast<int>(server.pool().unprotectedFrames() + 1) * kPage;
        EXPECT_TRUE(server.owner().planStep({0}, {std::vector<int>(static_cast<std::size_t>(rows), 1)}).empty());
        EXPECT_TRUE(server.owner().suspended(1));
        if (!i) gate.reached();
        server.cancel(1);
    }
    ASSERT_TRUE(server.owner().busy());
    EXPECT_TRUE(server.step(0, 1)) << server.resources();
    gate.open();
    while (server.owner().busy())
    {
        server.owner().wait();
        server.owner().poll();
    }
    EXPECT_EQ(server.operations(true, PrefixTierEvent::Write), 0u) << "nobody is left who could use them";
    server.expectSeat(0);
    server.retire(0);
    EXPECT_EQ(server.pool().unprotectedFrames() + server.cachedFrames(), 40u);
}

/** @test The same when the request returns before its write has ended, and has to leave again. */
TEST(PooledServingSlotOwner, WritesOfReturnedRequestsTakeNoPlaceFromRunningOnes)
{
    Server server({.frames = 40, .seats = 2, .disk_slots = 200, .prompts = 4});
    ASSERT_EQ(server.open(0, prompt(8, 1), "", 9), State::Ready);
    (void)server.prefill(0);
    ASSERT_EQ(server.open(1, prompt(9, 2), "", 200), State::Ready);
    (void)server.prefill(1);
    DiskGate gate;
    const ScopedPrefixDiskHooks hooks([&](auto, auto) { return gate.pass(); }, {}, {});
    const std::shared_ptr<void> opened(nullptr, [&](void *) { gate.open(); }); // Also after a failed check.
    for (int i = 0; i < 16; ++i)
    {
        const auto rows = static_cast<int>(server.pool().unprotectedFrames() + 1) * kPage;
        EXPECT_TRUE(server.owner().planStep({0}, {std::vector<int>(static_cast<std::size_t>(rows), 1)}).empty());
        EXPECT_TRUE(server.owner().suspended(1));
        if (!i) gate.reached();
        // Nobody asks for the room any more, so it returns with the pages that it still has.
        ASSERT_TRUE(server.step(1, 1)) << i << ": " << server.resources();
    }
    ASSERT_TRUE(server.owner().busy());
    EXPECT_TRUE(server.step(0, 1)) << server.resources();
    gate.open();
    while (server.owner().busy())
    {
        server.owner().wait();
        server.owner().poll();
    }
    server.grow(1, 20);
    for (const int slot : {0, 1})
    {
        server.expectSeat(slot);
        server.retire(slot);
    }
    EXPECT_EQ(server.pool().unprotectedFrames() + server.cachedFrames(), 40u);
}

/** @test A damaged part of any kind fails the request that needed it, with the
 * reason. What is still good in RAM stays usable, the rest is forgotten, and the
 * next request computes it. */
TEST(PooledServingSlotOwner, DamagedPromptFailsOnce)
{
    const auto base = prompt(29);
    for (const std::string_view part : {"page", "logits", "state", "partly resident"})
    {
        SCOPED_TRACE(part);
        const bool hybrid = part == "state", head = part == "partly resident";
        Server server({.seats = 1, .disk_slots = 400, .rows = 2, .images = hybrid ? std::optional<std::size_t>(3) : std::nullopt});
        (void)server.run(base);
        if (head)
        {
            const auto free = server.pool().unprotectedFrames();
            ASSERT_EQ(server.makeRoom(free + 2), Room::Ready);
        }
        else ASSERT_NO_FATAL_FAILURE(server.leaveOnlyTheDiskCopy(base));
        const auto &stored = server.stored(base);
        server.damage(part == "state" ? stored.checkpoints.back().state : part == "logits" ? stored.terminal : stored.pages[2], 9);
        ASSERT_EQ(server.start(0, base), State::Refused);
        EXPECT_NE(server.error().find("damaged"), std::string::npos) << server.error();
        ASSERT_EQ(server.start(0, base), State::Ready) << server.error();
        EXPECT_EQ(server.seen().restored_rows, head ? 16 : 0);
        EXPECT_EQ(server.seen().source_tier, head ? "ram" : "-");
        server.expectSeat(0);
        (void)server.prefill(0);
        server.retire(0);
        EXPECT_EQ(server.run(base).restored_rows, 29);
    }
}

/** @test A restarted server finds its prompts again and never those of another
 * program or of a server that is still running. */
TEST(PooledServingSlotOwner, RestartFindsTheCache)
{
    clock_seconds = 1000;
    for (const bool hybrid : {false, true})
    {
        SCOPED_TRACE(hybrid);
        TempDir directory;
        const Options options{.seats = 1, .disk_slots = 200, .directory = directory.path, .prompts = 4,
            .images = hybrid ? std::optional<std::size_t>(6) : std::nullopt};
        const auto first = prompt(29, 1), second = prompt(40, 2);
        {
            Server server(options);
            (void)server.run(first, "24h");
            (void)server.run(second);
            server.moveToDisk();
            (void)server.run(prompt(12, 3)); // Only in RAM: it does not survive.
        }
        {
            Server server(options);
            EXPECT_EQ(server.cache().size(), 2u);
            Server neighbour(options);
            EXPECT_EQ(neighbour.cache().size(), 2u) << "it reads the other server's file";
            EXPECT_EQ(neighbour.cache().disk()->usedBytes(), 0u);
            const auto again = server.run(first);
            EXPECT_EQ(again.restored_rows, 29);
            EXPECT_EQ(again.source_tier, "disk");
            EXPECT_EQ(server.run(second).restored_rows, 40);
            // The priority came back too: the plain prompt goes first.
            for (int i = 5; i < 8; ++i) (void)server.run(prompt(16, i));
            EXPECT_TRUE(server.entry(first));
            EXPECT_FALSE(server.entry(second));
        }
        auto other = options;
        other.producer = 8;
        EXPECT_EQ(Server(other).cache().size(), 0u);
        EXPECT_EQ(Server(options).cache().size(), 0u) << "the other program took the file over";
    }
}

/** @test Pages that a request is about to attach are not idle, even after their read
 * has finished: the completion plan must not promise them to another request. */
TEST(PooledServingSlotOwner, LoadedPagesAreHeldUntilTheirRequestAttachesThem)
{
    Server server({.frames = 12, .disk_slots = 20});
    const auto cached = prompt(40, 1);
    (void)server.run(cached);
    server.moveToDisk();
    ASSERT_EQ(server.open(0, cached), State::Waiting);
    server.owner().wait();
    server.owner().poll();
    ASSERT_EQ(server.pages(cached), 5u);
    EXPECT_EQ(server.cache().idleFrames(), 0u);
    ASSERT_EQ(server.settle(0, State::Waiting), State::Ready);
    server.expectSeat(0);
    server.retire(0);
    EXPECT_EQ(server.cache().idleFrames(), 5u);
}

/** @test Servers with the same model and settings use each other's prompts on disk.
 * Pages from another server need no copy of their own. When it drops a prompt, a
 * request that was about to read it computes the prompt instead of failing. */
TEST(PooledServingSlotOwner, ServersShareTheirPromptsOnDisk)
{
    clock_seconds = 1000;
    for (const bool hybrid : {false, true})
    {
        SCOPED_TRACE(hybrid);
        TempDir directory;
        const Options options{.frames = 40, .disk_slots = hybrid ? 24u : 8u, .directory = directory.path,
            .images = hybrid ? std::optional<std::size_t>(6) : std::nullopt};
        Server a(options), b(options);
        const auto base = prompt(40, 1), longer = prompt(60, 1);
        (void)a.run(base);
        a.moveToDisk();
        b.look();
        ASSERT_TRUE(b.entry(base));
        // Every byte is checked against a cold computation.
        for (int i = 0; i < 2; ++i)
        {
            const auto reused = b.run(base);
            EXPECT_EQ(reused.restored_rows, 40);
            EXPECT_EQ(reused.source_tier, "disk");
            b.moveToDisk();
            EXPECT_EQ(b.pages(base), 0u);
            EXPECT_EQ(b.operations(true, PrefixTierEvent::Write), 0u) << "its pages have a copy already";
        }
        EXPECT_EQ(b.run(longer).restored_rows, 40);

        // The owner drops the prompt while the other server still lists it.
        (void)a.run(prompt(40, 7), "24h");
        a.moveToDisk();
        EXPECT_FALSE(a.entry(base));
        ASSERT_EQ(b.makeRoom(40), Room::Ready);
        const auto lost = b.start(0, prompt(40, 1));
        ASSERT_EQ(lost, State::Ready) << b.error();
        b.expectSeat(0);
        (void)b.prefill(0);
        b.expectSeat(0);
        b.retire(0);
        b.look();
        EXPECT_TRUE(b.entry(prompt(40, 7)));
        EXPECT_EQ(b.run(prompt(40, 7)).source_tier, "disk");
    }
}

/** @test Two servers on one small disk, with prompts, evictions, looks and restarts in
 * random order. Whatever one of them removes under the other, every request gets
 * exactly the bytes of a cold computation and none fails. */
TEST(PooledServingSlotOwner, SharedDiskTrafficStaysExact)
{
    for (const bool hybrid : {false, true})
    {
        SCOPED_TRACE(hybrid);
        clock_seconds = 1000;
        TempDir directory;
        const Options options{.frames = 24, .seats = 1, .disk_slots = hybrid ? 60u : 25u, .directory = directory.path,
            .prompts = 9, .rows = 4, .images = hybrid ? std::optional<std::size_t>(5) : std::nullopt};
        std::array<std::unique_ptr<Server>, 2> servers{std::make_unique<Server>(options), std::make_unique<Server>(options)};
        std::mt19937 random(hybrid ? 11 : 5);
        const auto pick = [&](int count) { return static_cast<int>(random() % static_cast<unsigned>(count)); };
        std::size_t shared = 0, reused = 0;
        for (int step = 0; step < 400; ++step)
        {
            ++clock_seconds;
            auto &server = servers[static_cast<std::size_t>(pick(2))];
            if (pick(50) == 0) { server.reset(); server = std::make_unique<Server>(options); }
            if (pick(3) == 0) server->look();
            // Six conversations, more than either server can keep in RAM.
            auto tokens = prompt(16 + pick(60), pick(6));
            if (pick(3) == 0) for (std::size_t i = 24; i < tokens.size(); ++i) tokens[i] += 100000;
            PrefixMatch match;
            const auto *entry = server->cache().find(tokens, match, false);
            shared += entry && entry->shared && !entry->ram;
            ASSERT_EQ(server->start(0, tokens), State::Ready) << server->error();
            reused += server->seen().hit;
            ASSERT_NO_FATAL_FAILURE(server->expectSeat(0));
            (void)server->prefill(0);
            ASSERT_NO_FATAL_FAILURE(server->expectSeat(0));
            server->retire(0);
            if (pick(2)) (void)server->cache().makeRoom(static_cast<std::size_t>(1 + pick(24)));
        }
        EXPECT_GT(reused, 80u);
        EXPECT_GT(shared, 5u) << "the servers must really have used each other's prompts";
    }
}

// ===========================================================================
// MTP
// ===========================================================================

/** @test With MTP a prompt keeps its shifted history and the hidden state that waits
 * for the next token. The same prompt again needs no forward, and a longer one goes on
 * where it ended. A changed one starts one row before the first difference, because the
 * last pair contains the token behind it. All of this also from disk and after a restart. */
TEST(PooledServingSlotOwner, MTPPrefixesKeepBothHistories)
{
    for (const int size : {40, 41, 39}) // At a page boundary, behind it and before it.
        for (const bool disk : {false, true})
        {
            SCOPED_TRACE(std::to_string(size) + (disk ? " disk" : " ram"));
            TempDir directory;
            const Options options{.frames = 30, .disk_slots = disk ? 400u : 0u, .directory = directory.path, .prompts = 60, .rows = 4, .mtp = true};
            auto server = std::make_unique<Server>(options);
            const auto first = prompt(size, 1);
            (void)server->run(first, "", 3);
            const auto away = [&] {
                if (!disk) return;
                server->leaveOnlyTheDiskCopy(first);
                server.reset();
                server = std::make_unique<Server>(options);
            };
            away();
            const auto same = server->run(first, "", 9);
            EXPECT_EQ(same.restored_rows, size);
            EXPECT_EQ(same.source_tier, disk ? "disk" : "ram");
            away();
            const auto next_turn = server->run(prompt(size + 25, 1), "", 5);
            EXPECT_EQ(next_turn.restored_rows, size) << "its next token completes the pair that waited";
            for (const int difference : {15, 16, 17})
            {
                auto changed = first;
                for (auto i = static_cast<std::size_t>(difference); i < changed.size(); ++i) changed[i] += 5000 * difference;
                away();
                EXPECT_EQ(server->run(changed, "", 2).restored_rows, difference - 1);
            }
            server->makeRoom(options.frames);
            EXPECT_EQ(server->lostPairs(), 0u);
        }
}

/** @test Two requests continue the same page-aligned prompt with different tokens. They
 * share its last main page, but the shifted half of that page ends with their own token. */
TEST(PooledServingSlotOwner, MTPRequestsShareOnlyWhatIsEqualInBothHistories)
{
    Server server({.frames = 40, .seats = 3, .disk_slots = 80, .mtp = true});
    const auto common = prompt(40, 1);
    (void)server.run(common);
    for (const int slot : {0, 1})
    {
        ASSERT_EQ(server.start(slot, common, "", 30), State::Ready);
        EXPECT_EQ(server.seen().restored_rows, 40);
    }
    server.say(1, 77); // Another first token than the model would choose.
    server.grow(0, 12);
    server.grow(1, 12);
    server.expectSeat(0);
    server.expectSeat(1);
    const auto page = [&](int slot, auto &binding) { return binding(slot).publication().snapshot.pageAt(4)->frameIdentity(); };
    const auto main = [&](int slot) -> auto & { return *server.owner().bindingFor(slot); };
    const auto shifted = [&](int slot) -> auto & { return *server.owner().shiftedBindingFor(slot); };
    EXPECT_EQ(page(0, main), page(1, main));
    EXPECT_NE(page(0, shifted), page(1, shifted));
    server.retire(0);
    server.retire(1);
    EXPECT_EQ(server.run(common, "", 4).restored_rows, 40);
}

/** @test A prompt that lost its disk copy ends at a page boundary. The shifted half of its
 * last page then has a row more than a prompt of that length writes, so the copy that
 * another prompt has of the same page is not its copy. */
TEST(PooledServingSlotOwner, MTPPromptsAreStoredWithTheRowsOfTheirLength)
{
    TempDir directory;
    const Options options{.frames = 16, .disk_slots = 17, .directory = directory.path, .rows = 4, .mtp = true};
    const auto longer = prompt(40, 1), other = prompt(48, 2), first = prompt(24, 1);
    const auto branchAt = [&](std::size_t at) {
        auto tokens = longer;
        for (auto i = at; i < tokens.size(); ++i) tokens[i] += 7000;
        return tokens;
    };
    {
        Server server(options);
        for (const auto &tokens : {longer, branchAt(32)})
        {
            (void)server.run(tokens);
            ASSERT_EQ(server.makeRoom(options.frames - 3), Room::Ready); // RAM keeps their common pages.
            ASSERT_TRUE(server.entry(tokens)->stored);
        }
        ASSERT_EQ(server.start(1, branchAt(25)), State::Ready);
        EXPECT_EQ(server.seen().restored_rows, 24); // It holds those pages.
        (void)server.run(other);
        ASSERT_EQ(server.makeRoom(options.frames - 3), Room::Ready); // Its place on disk came from the branch.
        ASSERT_FALSE(server.entry(branchAt(32)));
        ASSERT_TRUE(server.entry(first)) << "what RAM held of it";
        server.cancel(1);
        server.moveToDisk();
        ASSERT_TRUE(server.entry(first) && server.entry(first)->stored);
        EXPECT_EQ(server.run(first).restored_rows, 23);
    }
    Server restarted(options);
    ASSERT_TRUE(restarted.entry(first)) << "its pages have the size that a prompt of its length needs";
    EXPECT_EQ(restarted.run(first).restored_rows, 23);
}

/** @test A suspended request with MTP keeps the hidden state that waits in its seat, and
 * its shifted pages move and return with the main ones. */
TEST(PooledServingSlotOwner, MTPRequestsAreSuspendedWithBothHistories)
{
    for (const int size : {33, 40})
    {
        SCOPED_TRACE(size);
        Server server({.frames = 12, .disk_slots = 60, .mtp = true});
        ASSERT_EQ(server.open(0, prompt(33, 1), "", 48), State::Ready);
        (void)server.prefill(0);
        ASSERT_EQ(server.open(1, prompt(size, 2), "", 40), State::Ready);
        (void)server.prefill(1);
        server.grow(0, 47);
        ASSERT_TRUE(server.owner().suspended(1));
        server.expectSeat(0);
        server.retire(0);
        server.grow(1, 39);
        server.expectSeat(1);
        server.retire(1);
        while (server.owner().busy()) { server.owner().wait(); server.owner().poll(); }
        EXPECT_EQ(server.lostPairs(), 0u);
    }
}

// ===========================================================================
// Hybrid models
// ===========================================================================

/** @test A hybrid prompt is reusable only where its recurrent state was saved: from a
 * running request, from RAM and from disk, always both halves at one boundary. */
TEST(PooledServingSlotOwner, HybridHitsRestoreBothHalvesAtOneBoundary)
{
    const auto base = prompt(20);
    const auto changed = [](int at) {
        auto tokens = prompt(30);
        tokens[static_cast<std::size_t>(at)] = -1;
        return tokens;
    };
    for (const auto &[mtp, zero_start] : std::vector<std::pair<bool, bool>>{{false, false}, {true, false}, {true, true}})
    {
        // With MTP the state is saved one token before the page ends when the
        // last pair of a shared prefix contains the token behind it.
        const int page_end = mtp && !zero_start ? 15 : 16;
        Server server({.disk_slots = 400, .rows = 2, .images = 3, .mtp = mtp, .zero_start = zero_start});
        ASSERT_EQ(server.open(0, base, "", 3), State::Ready);
        ASSERT_EQ(server.chunk(0), page_end) << "the prefill stops at the last page boundary";
        ASSERT_TRUE(server.step(0, page_end));
        if (page_end == 15) ASSERT_TRUE(server.step(0, 1)); // Completes the last pair of the boundary.
        // Row 18 matches, but only this one has a state.
        ASSERT_EQ(server.open(1, changed(18)), State::Ready);
        EXPECT_EQ(server.seen().restored_rows, page_end);
        EXPECT_TRUE(server.seen().recurrent_restored);
        server.expectSeat(1);
        server.cancel(1);
        // The prompt end is saved before generated tokens advance the state.
        EXPECT_EQ(server.prefill(0), std::vector<int>{4});
        ASSERT_TRUE(server.step(0, 1));
        ASSERT_TRUE(server.step(0, 1));
        server.retire(0);
        EXPECT_EQ(server.cache().recurrent()->available(), 1u);

        for (const bool disk : {false, true})
            for (const auto &[tokens, rows] : std::vector<std::pair<Tokens, int>>{
                     {base, 20}, {prompt(30), 20}, {changed(19), page_end}, {changed(16), page_end}, {changed(15), 0}})
            {
                SCOPED_TRACE((mtp ? "mtp " : "") + std::string(disk ? "disk " : "ram ") + std::to_string(rows));
                if (disk) ASSERT_NO_FATAL_FAILURE(server.leaveOnlyTheDiskCopy(base));
                ASSERT_EQ(server.start(0, tokens), State::Ready) << server.error();
                EXPECT_EQ(server.seen().restored_rows, rows);
                EXPECT_EQ(server.seen().source_tier, !rows ? "-" : disk ? "disk" : "ram");
                EXPECT_EQ(server.seen().recurrent_restored, rows > 0);
                server.expectSeat(0);
                (void)server.prefill(0);
                server.expectSeat(0);
                server.cancel(0);
            }
    }
}

/** @test A hybrid prefix with MTP ends inside a page, so its request needs a frame for a
 * copy. When a running request has the last one, the hit waits for it. Computing the
 * whole prompt again would need more frames, not fewer. */
TEST(PooledServingSlotOwner, MTPHybridHitWaitsForTheFrameOfItsLastPage)
{
    Server server({.frames = 12, .images = 4, .mtp = true});
    (void)server.run(prompt(25, 1));
    ASSERT_EQ(server.start(1, prompt(64, 2)), State::Ready);
    (void)server.prefill(1);
    ASSERT_EQ(server.pool().unprotectedFrames(), 0u);
    auto changed = prompt(28, 1);
    changed[24] = changed[25] = -1;
    ASSERT_EQ(server.open(0, changed), State::Waiting);
    EXPECT_EQ(server.resume(0), State::Waiting);
    server.expectSeat(1);
    server.cancel(1);
    ASSERT_EQ(server.resume(0), State::Ready);
    EXPECT_EQ(server.seen().restored_rows, 23);
    server.expectSeat(0);
    (void)server.prefill(0);
    server.expectSeat(0);
}

/** @test Saved states are optional. Without a free image a request still runs, the
 * end of a prompt never takes the boundary its next turn needs, and with a disk
 * an older prompt moves there before its image is taken. */
TEST(PooledServingSlotOwner, HybridImagePressureOnlyShortensReuse)
{
    Server none({.images = 0});
    EXPECT_FALSE(none.run(prompt(20)).hit);
    EXPECT_FALSE(none.run(prompt(20)).hit);
    EXPECT_EQ(none.cache().size(), 0u) << "pages without a state are useless";

    Server one({.images = 1});
    (void)one.run(prompt(20));
    ASSERT_EQ(one.open(0, prompt(20)), State::Ready);
    EXPECT_EQ(one.seen().restored_rows, 16) << "the prompt end gave way to the page boundary";
    one.cancel(0);

    // Without a disk, prompt ends go before boundaries, whatever their rank.
    Server ram({.images = 3});
    const auto first = prompt(20, 1), second = prompt(20, 2);
    (void)ram.run(first);
    (void)ram.run(second);
    EXPECT_EQ(ram.run(first).restored_rows, 16);
    ASSERT_EQ(ram.open(0, second), State::Ready);
    EXPECT_EQ(ram.seen().restored_rows, 16) << "the repeat of the first prompt saved its end again";
    ram.cancel(0);

    Server disk({.disk_slots = 400, .images = 2});
    (void)disk.run(first);
    ASSERT_EQ(disk.open(0, second), State::Ready);
    disk.owner().wait(); // The first prompt is written as soon as its images are wanted.
    disk.owner().poll();
    (void)disk.prefill(0);
    disk.expectSeat(0);
    disk.retire(0);
    EXPECT_EQ(disk.run(second).restored_rows, 20);
    const auto again = disk.run(first);
    EXPECT_EQ(again.restored_rows, 20) << "nothing was lost";
    EXPECT_EQ(again.source_tier, "disk");
}

/** @test Multi-turn conversations share recurrent checkpoint images across consecutive idle entries.
 * Under tight image budgets (both RAM-only and tiered disk, and in GPUServingPooledTier::writeState),
 * shared idle images must evict cleanly instead of leaking permanently at use_count > 1. */
TEST(PooledServingSlotOwner, MultiTurnSharedCheckpointsEvictCleanlyUnderImagePressure)
{
    // 1. RAM-only multi-turn chain: 16 growing turns with only 4 images and room for 32 prompt entries.
    // Every turn shares the previous turn's page-boundary image across two idle entries (use_count >= 2).
    {
        Server ram({.frames = 128, .seats = 2, .prompts = 32, .rows = 16, .images = 4});
        Tokens conversation = prompt(20, 1);
        for (int turn = 0; turn < 16; ++turn)
        {
            const auto outcome = ram.run(conversation);
            if (turn > 0)
            {
                const int prev_prompt = static_cast<int>(conversation.size()) - 12;
                const int prev_boundary = (prev_prompt - 1) / kPage * kPage;
                EXPECT_GE(outcome.restored_rows, prev_boundary) << "RAM multi-turn reuse broke at turn " << turn;
            }
            for (int i = 0; i < 12; ++i) conversation.push_back(50000 + turn * 100 + i);
        }
    }

    // 2. Tiered disk multi-turn chain: shared idle images demote cleanly to disk and remain restorable.
    {
        Server disk({.frames = 128, .seats = 2, .disk_slots = 1200, .prompts = 32, .rows = 16, .images = 4});
        Tokens conversation = prompt(20, 2);
        const Tokens turn0 = conversation;
        for (int turn = 0; turn < 16; ++turn)
        {
            const auto outcome = disk.run(conversation);
            if (turn > 0)
            {
                const int prev_prompt = static_cast<int>(conversation.size()) - 12;
                const int prev_boundary = (prev_prompt - 1) / kPage * kPage;
                EXPECT_GE(outcome.restored_rows, prev_boundary) << "tiered multi-turn reuse broke at turn " << turn;
            }
            for (int i = 0; i < 12; ++i) conversation.push_back(70000 + turn * 100 + i);
        }
        // An early turn demoted to disk stays reusable when requested again.
        const auto replay = disk.run(turn0);
        EXPECT_GE(replay.restored_rows, 16) << "demoted multi-turn checkpoint should restore cleanly from disk";
    }

    // 3. Direct GPUServingPooledTier multi-turn stress:
    //    (a) At the minimum admitted image count (2 * seats = 4): writeState() must never throw
    //        "the lower tier has no room for the recurrent state of a request".
    //    (b) With room for both seats' active boundaries (2 * seats + 2 = 6): both conversations
    //        must sustain multi-turn prefix reuse across all 20 turns without leaking shared images.
    for (const std::size_t kImages : {std::size_t{4}, std::size_t{6}})
    {
        constexpr int kSeats = 2;
        constexpr int kGPUPage = 16;
        constexpr std::size_t kStateBytes = 256;
        const auto cpu = DeviceId::cpu();
        const PagedKVInstancePolicy policy{kGPUPage, 4 * kSeats + 4 + 32, 4, 3 * kSeats + 2,
            PagedKVForwardWorkspacePlan{kSeats, 64, 1, kDim}};
        const PagedKVPoolBudget budget{.remaining_budget_bytes = 1u << 20,
            .page = test::kvPage(kGPUPage, 1, kDim, KVStorageFormat::FP32, kLayers),
            .request_records = policy.request_records, .max_pages_per_request = 40};
        auto plan = planPagedKVInstance({}, budget, policy, cpu);
        plan->pool_geometry.frames = 128;
        plan->table_geometry.frame_capacity = 260;
        const auto local = CPUStoragePlacement::local();
        plan->total_bytes = PhysicalPagePool::physicalBytes(plan->pool_geometry, cpu) +
            CPUFP32PagedKVTable::physicalBytes(plan->table_geometry, cpu) +
            plan->forward_workspaces->physicalBytes(plan->pool_geometry.page, plan->table_geometry, cpu, local);
        auto instance = std::move(*PagedKVInstance::create(admit(PhysicalMemoryOwner::KVCache, plan->total_bytes), *plan, cpu));
        GPUServingPages pages = GPUServingPages::of(
            {.family = KVCacheFamily::Hybrid, .format = KVStorageFormat::FP32, .layers = kLayers, .query_heads = 1, .kv_heads = 1, .head_dim = kDim},
            kGPUPage, DeviceId::cuda(0));
        GPUServingPooledTier tier(instance, pages, kGPUPage, kSeats, 32, testClock);
        tier.bindRecurrent(kStateBytes, {1u}, kImages, admit(PhysicalMemoryOwner::PrefixHostTier, kImages * kStateBytes));
        std::vector<std::uint8_t> page_bytes(pages.frame_bytes * 40, 0x3Au);
        std::vector<std::uint8_t> state_bytes(kStateBytes, 0x5Bu);
        std::vector<float> logits(kVocab, 1.0f);
        const ServingPageBuffer buf{page_bytes, pages.frame_bytes, state_bytes, logits, 0u};

        std::array<Tokens, kSeats> convs{prompt(24, 10), prompt(24, 20)};
        for (int turn = 0; turn < 20; ++turn)
        {
            for (int seat = 0; seat < kSeats; ++seat)
            {
                ServingBatchRequest req;
                req.id = static_cast<std::uint64_t>(turn * kSeats + seat + 1);
                req.prompt = convs[seat];
                IServingLowerTier::Found found{};
                std::string error;
                ASSERT_EQ(tier.open(seat, req, found, error), IServingLowerTier::Opening::Ready) << error;
                if (turn > 0 && kImages >= 6u)
                    EXPECT_GT(found.rows, 0u) << "seat " << seat << " turn " << turn << " images=" << kImages;
                const std::uint32_t prompt_rows = static_cast<std::uint32_t>(req.prompt.size());
                const std::uint32_t whole = (prompt_rows - 1u) / kGPUPage * kGPUPage;
                if (whole > tier.rows(seat))
                {
                    const std::uint32_t first = tier.rows(seat) / kGPUPage * kGPUPage;
                    ASSERT_TRUE(tier.write(seat, first, whole - first, buf, error)) << error;
                    ASSERT_NO_THROW(tier.writeState(seat, state_bytes)) << "whole turn=" << turn << " seat=" << seat << " images=" << kImages;
                }
                const std::uint32_t first = tier.rows(seat) / kGPUPage * kGPUPage;
                ASSERT_TRUE(tier.write(seat, first, prompt_rows - first, buf, error)) << error;
                ASSERT_NO_THROW(tier.writeState(seat, state_bytes)) << "prompt-end turn=" << turn << " seat=" << seat << " images=" << kImages;
                tier.publish(seat);
                for (int i = 0; i < kGPUPage; ++i) convs[seat].push_back(90000 + seat * 10000 + turn * 32 + i);
            }
        }
    }
}

/** @test A prompt-end checkpoint whose only earlier checkpoint is more than one page behind
 * (for example when a GPU whole-page checkpoint was evicted before archival) must NOT be treated
 * as cheaply disposable when another prompt tries to save its own prompt-end. */
TEST(PooledServingSlotOwner, PromptEndWithoutAdjacentBoundaryIsNotTreatedAsDisposable)
{
    constexpr int kSeats = 2;
    constexpr int kGPUPage = 16;
    constexpr std::size_t kStateBytes = 256;
    constexpr std::size_t kImages = 4;
    const auto cpu = DeviceId::cpu();
    const PagedKVInstancePolicy policy{kGPUPage, 4 * kSeats + 4 + 32, 4, 3 * kSeats + 2,
        PagedKVForwardWorkspacePlan{kSeats, 64, 1, kDim}};
    const PagedKVPoolBudget budget{.remaining_budget_bytes = 1u << 20,
        .page = test::kvPage(kGPUPage, 1, kDim, KVStorageFormat::FP32, kLayers),
        .request_records = policy.request_records, .max_pages_per_request = 40};
    auto plan = planPagedKVInstance({}, budget, policy, cpu);
    plan->pool_geometry.frames = 128;
    plan->table_geometry.frame_capacity = 260;
    const auto local = CPUStoragePlacement::local();
    plan->total_bytes = PhysicalPagePool::physicalBytes(plan->pool_geometry, cpu) +
        CPUFP32PagedKVTable::physicalBytes(plan->table_geometry, cpu) +
        plan->forward_workspaces->physicalBytes(plan->pool_geometry.page, plan->table_geometry, cpu, local);
    auto instance = std::move(*PagedKVInstance::create(admit(PhysicalMemoryOwner::KVCache, plan->total_bytes), *plan, cpu));
    GPUServingPages pages = GPUServingPages::of(
        {.family = KVCacheFamily::Hybrid, .format = KVStorageFormat::FP32, .layers = kLayers, .query_heads = 1, .kv_heads = 1, .head_dim = kDim},
        kGPUPage, DeviceId::cuda(0));
    GPUServingPooledTier tier(instance, pages, kGPUPage, kSeats, 32, testClock);
    tier.bindRecurrent(kStateBytes, {1u}, kImages, admit(PhysicalMemoryOwner::PrefixHostTier, kImages * kStateBytes));
    std::vector<std::uint8_t> page_bytes(pages.frame_bytes * 40, 0x3Au);
    std::vector<std::uint8_t> state_bytes(kStateBytes, 0x5Bu);
    std::vector<float> logits(kVocab, 1.0f);
    const ServingPageBuffer buf{page_bytes, pages.frame_bytes, state_bytes, logits, 0u};

    std::string error;
    IServingLowerTier::Found found{};
    // 1. Oldest idle entry (clock=100): saves only whole=16 (img 1).
    clock_seconds = 100;
    {
        ServingBatchRequest req; req.id = 1; req.prompt = prompt(20, 99);
        ASSERT_EQ(tier.open(0, req, found, error), IServingLowerTier::Opening::Ready) << error;
        ASSERT_TRUE(tier.write(0, 0, 16, buf, error));
        tier.writeState(0, state_bytes);
        tier.publish(0);
    }
    // 2. Turn 1 (clock=200): saves whole=16 (img 2).
    clock_seconds = 200;
    const Tokens turn1 = prompt(20, 10);
    {
        ServingBatchRequest req; req.id = 2; req.prompt = turn1;
        ASSERT_EQ(tier.open(0, req, found, error), IServingLowerTier::Opening::Ready) << error;
        ASSERT_TRUE(tier.write(0, 0, 16, buf, error));
        tier.writeState(0, state_bytes);
        tier.publish(0);
    }
    // 3. Turn 2 (clock=300, NEWEST!): extends turn1 to 84 tokens. Inherits @16 (img 2), skips whole=80
    //    (simulating GPU whole-page eviction), and writes ONLY prompt_end=84 (img 3, gap 68 > page 16).
    clock_seconds = 300;
    Tokens turn2 = turn1;
    for (int i = 0; i < 64; ++i) turn2.push_back(40000 + i);
    {
        ServingBatchRequest req; req.id = 3; req.prompt = turn2;
        ASSERT_EQ(tier.open(0, req, found, error), IServingLowerTier::Opening::Ready) << error;
        EXPECT_EQ(found.rows, 16u);
        ASSERT_TRUE(tier.write(0, 16, 68, buf, error));
        tier.writeState(0, state_bytes);
        tier.publish(0);
    }
    // 4. New prompt B (clock=400) fills img 4 (@16) and then needs 1 eviction for @20.
    //    With the adjacent-boundary guard, turn2@84 is NOT misclassified as a disposable prompt-end,
    //    so LRU evicts the oldest entry (clock=100) and turn2@84 survives intact.
    clock_seconds = 400;
    {
        ServingBatchRequest req; req.id = 4; req.prompt = prompt(20, 77);
        ASSERT_EQ(tier.open(1, req, found, error), IServingLowerTier::Opening::Ready) << error;
        ASSERT_TRUE(tier.write(1, 0, 16, buf, error));
        tier.writeState(1, state_bytes);
        ASSERT_TRUE(tier.write(1, 16, 4, buf, error));
        tier.writeState(1, state_bytes);
        tier.publish(1);
    }
    // 5. Turn 3 extending turn2 MUST still hit 84 (not truncated back to 16!).
    clock_seconds = 500;
    Tokens turn3 = turn2;
    for (int i = 0; i < 16; ++i) turn3.push_back(50000 + i);
    ServingBatchRequest req; req.id = 5; req.prompt = turn3;
    ASSERT_EQ(tier.open(0, req, found, error), IServingLowerTier::Opening::Ready) << error;
    EXPECT_EQ(found.rows, 84u) << "newest prompt_end@84 had no adjacent whole-page boundary and must not be dropped ahead of older LRU entries";
    tier.close(0);
}

/** @test Boundary policy: page-aligned tail, sparse frontiers, prompt end. */
TEST(PooledServingSlotOwner, HybridCheckpointBoundariesFollowThePromptNotTheChunk)
{
    const PooledCheckpointPolicy on{64, true}, off{64, false};
    EXPECT_EQ(on.boundaries(150, 0), std::vector<int>({128, 150}));
    EXPECT_EQ(off.boundaries(150, 0), std::vector<int>({128}));
    EXPECT_EQ(on.boundaries(150, 128), std::vector<int>({150}));
    EXPECT_TRUE(on.boundaries(150, 150).empty());
    EXPECT_EQ(on.boundaries(128, 0), std::vector<int>({64, 128}));
    EXPECT_EQ(on.boundaries(40, 0), std::vector<int>({40}));
    EXPECT_EQ(on.boundaries(1800, 0), std::vector<int>({512, 1024, 1792, 1800}));
    EXPECT_EQ(on.boundaries(20000, 5000), std::vector<int>({8192, 16384, 19968, 20000}));
    EXPECT_TRUE(on.sparseFrontier(512));
    EXPECT_TRUE(on.sparseFrontier(1024));
    EXPECT_TRUE(on.sparseFrontier(2048));
    EXPECT_TRUE(on.sparseFrontier(8192));
    EXPECT_FALSE(on.sparseFrontier(12288));
    const PooledCheckpointPolicy mtp{64, true, true};
    EXPECT_EQ(mtp.boundaries(150, 0), std::vector<int>({127, 150}));
    EXPECT_EQ(mtp.boundaries(150, 127), std::vector<int>({150}));
    EXPECT_EQ(mtp.boundaries(40, 0), std::vector<int>({40}));
    EXPECT_EQ(mtp.boundaries(20000, 5000), std::vector<int>({8191, 16383, 19967, 20000}));
    EXPECT_TRUE(mtp.sparseFrontier(511));
    EXPECT_TRUE(mtp.sparseFrontier(8191));
    EXPECT_FALSE(mtp.sparseFrontier(8192));
    // No boundary divides a range that one step computes as a whole.
    const std::vector<std::pair<int, int>> images{{100, 162}, {4000, 4200}};
    EXPECT_EQ(on.boundaries(170, 0, images), std::vector<int>({64, 170}));
    EXPECT_EQ(on.boundaries(230, 0, images), std::vector<int>({192, 230}));
    EXPECT_EQ(on.boundaries(9000, 0, images), std::vector<int>({512, 1024, 2048, 8192, 8960, 9000})) << "4096 lies in the second image";
    EXPECT_EQ(mtp.boundaries(170, 0, images), std::vector<int>({63, 170}));
    EXPECT_EQ(on.boundaries(60, 0, std::vector<std::pair<int, int>>{{0, 60}}), std::vector<int>({60}));
    EXPECT_EQ(on.imagesPerRecord(4096), 6u);
    EXPECT_EQ(off.imagesPerRecord(20000), 8u);
}

// ===========================================================================
// Completion plan
// ===========================================================================

/** @test Completion-plan arithmetic: future growth is overcommitted, never
 * frames. Two requests at 4K that can each reach 32K are admissible in a 40K
 * pool (the design example, in pages of 1K), because the first can finish
 * and hand its frames to the second. */
TEST(PooledCompletionPlan, OvercommitsGrowthOnlyWhileAnOrderExists)
{
    std::vector<PooledPlanEntry> two{{0, 28, 4}, {1, 28, 4}};
    EXPECT_EQ(pooledPlanRequiredFrames(two), 28u);
    EXPECT_TRUE(pooledPlanFeasible(two, 40 - 8));
    std::vector<PooledPlanEntry> three{{0, 28, 4}, {1, 28, 4}, {2, 28, 4}};
    EXPECT_TRUE(pooledPlanFeasible(three, 40 - 12));
    EXPECT_FALSE(pooledPlanFeasible(three, 27));
    std::vector<PooledPlanEntry> mixed{{0, 10, 0}, {1, 3, 6}, {2, 12, 1}};
    EXPECT_EQ(pooledPlanRequiredFrames(mixed), 6u) << "max(3, 10 - 6, 12 - 6)";
    EXPECT_EQ(mixed.front().slot, 1) << "the plan runs the smallest growth first";
}

/** @test Rows are held when growing every request at once would leave no order in
 * which all can finish. The one the plan finishes first always grows. */
TEST(PooledServingSlotOwner, PlanHoldsRowsToKeepACompletionOrder)
{
    Server server({.frames = 20, .rows = 0, .reuse = PooledPrefixReuse::Disabled});
    std::string reason;
    for (const int slot : {0, 1})
    {
        ASSERT_EQ(server.owner().admissionVerdict(16, 128, reason), PooledAdmission::Admit) << reason;
        ASSERT_EQ(server.open(slot, prompt(16, slot), "", 113), State::Ready);
    }
    bool held = false;
    std::set<int> running{0, 1};
    for (int step = 0; step < 32 && !running.empty(); ++step)
    {
        const std::vector<int> slots(running.begin(), running.end());
        const auto run = server.owner().planStep(slots, std::vector<std::vector<int>>(slots.size(), std::vector<int>(16, 1)));
        ASSERT_FALSE(run.empty()) << "the plan always lets one request grow";
        held |= run.size() < slots.size();
        for (const auto index : run)
        {
            server.forward(slots[index], 16);
            if (server.seat(slots[index]).position() < 128) continue;
            running.erase(slots[index]);
            server.cancel(slots[index]);
        }
    }
    EXPECT_TRUE(running.empty());
    EXPECT_TRUE(held) << "two 16-page peaks in 20 frames cannot grow in lockstep to the end";
}

/** @test A request that can never fit is refused. One that fits only after running
 * work has ended waits. Idle prompts count as room. */
TEST(PooledServingSlotOwner, AdmissionCountsWhatCanBeReleased)
{
    Server server({.frames = 20, .disk_slots = 100});
    std::string reason;
    EXPECT_EQ(server.owner().admissionVerdict(160, 160, reason), PooledAdmission::Refuse);
    EXPECT_NE(reason.find("more than the whole pool"), std::string::npos) << reason;
    (void)server.run(prompt(64, 1));
    (void)server.run(prompt(64, 2));
    EXPECT_EQ(server.owner().admissionVerdict(144, 144, reason), PooledAdmission::Admit) << reason;
    auto outside = server.pool().tryAdmit(4); // Frames that no request will give back.
    ASSERT_TRUE(outside);
    EXPECT_EQ(server.owner().admissionVerdict(144, 144, reason), PooledAdmission::Wait);
    EXPECT_NE(reason.find("cannot finish every running request"), std::string::npos) << reason;
    outside.reset();
    ASSERT_EQ(server.open(0, prompt(48, 3), "", 17), State::Ready);
    (void)server.prefill(0);
    // Both can finish, one after the other, although their peaks exceed the pool.
    EXPECT_EQ(server.owner().admissionVerdict(8, 152, reason), PooledAdmission::Admit) << reason;
}

// ===========================================================================
// Suspension
// ===========================================================================

/** @test With a disk tier, requests run together although their longest answers do not
 * fit together. When the older one needs a page, the younger stops and exactly the
 * missing pages move, last page first. It comes back with every byte it had. */
TEST(PooledServingSlotOwner, TheYoungestRequestYieldsExactlyWhatIsMissing)
{
    for (const bool hybrid : {false, true})
    {
        SCOPED_TRACE(hybrid);
        const std::optional<std::size_t> images = hybrid ? std::optional<std::size_t>(4) : std::nullopt;
        std::string reason;
        {
            // Without a disk the second one stops in its prompt: the first may need the rest.
            Server ram({.frames = 12, .images = images});
            ASSERT_EQ(ram.open(0, prompt(33, 1), "", 48), State::Ready); // Ten pages at its peak.
            (void)ram.prefill(0);
            ASSERT_EQ(ram.open(1, prompt(33, 2), "", 48), State::Ready);
            EXPECT_TRUE(ram.step(1, 16));
            EXPECT_FALSE(ram.step(1, 16));
        }
        Server server({.frames = 12, .disk_slots = 40, .images = images});
        ASSERT_EQ(server.owner().admissionVerdict(33, 80, reason), PooledAdmission::Admit) << reason;
        ASSERT_EQ(server.open(0, prompt(33, 1), "", 48), State::Ready);
        (void)server.prefill(0);
        ASSERT_EQ(server.owner().admissionVerdict(33, 80, reason), PooledAdmission::Admit) << reason;
        ASSERT_EQ(server.open(1, prompt(33, 2), "", 48), State::Ready);
        (void)server.prefill(1);
        server.grow(1, 7); // Five full pages.
        ASSERT_EQ(server.pool().unprotectedFrames(), 2u);
        server.grow(0, 23); // Seven full pages: the last two frames are gone.
        EXPECT_FALSE(server.owner().suspended(1));
        EXPECT_EQ(server.bytes(true, PrefixTierEvent::Write), 0u) << "nothing moves without a deficit";

        server.grow(0, 1);
        EXPECT_TRUE(server.owner().suspended(1));
        EXPECT_EQ(server.owner().suspensions().now, 1);
        EXPECT_EQ(server.bytes(true, PrefixTierEvent::Write), kFrameBytes) << "one page was missing";
        EXPECT_FALSE(server.step(1, 1)) << "it cannot run without its last page";
        EXPECT_EQ(server.owner().admissionVerdict(8, 8, reason), PooledAdmission::Wait);
        EXPECT_NE(reason.find("suspended"), std::string::npos) << reason;
        server.grow(0, 23); // Its peak, ten pages.
        EXPECT_EQ(server.bytes(true, PrefixTierEvent::Write), 3 * kFrameBytes);
        server.expectSeat(0);
        EXPECT_EQ(server.bytes(true, PrefixTierEvent::Read), 0u);

        server.retire(0);
        server.grow(1, 40);
        EXPECT_FALSE(server.owner().suspended(1));
        EXPECT_EQ(server.bytes(true, PrefixTierEvent::Read), 3 * kFrameBytes) << "only what had left";
        EXPECT_EQ(server.owner().suspensions().now, 0);
        EXPECT_EQ(server.owner().suspensions().total, 1u);
        server.expectSeat(1);
        server.retire(1);
        while (server.owner().busy()) { server.owner().wait(); server.owner().poll(); }
        EXPECT_EQ(server.pool().unprotectedFrames() + server.cachedFrames(), 12u);
    }
}

/** @test Pages that a running request still reads do not move with a suspended one, and
 * a request that comes back shares them again. */
TEST(PooledServingSlotOwner, SharedPagesStayWhenARequestIsSuspended)
{
    Server server({.frames = 13, .disk_slots = 60, .prompts = 4});
    ASSERT_EQ(server.open(0, prompt(48, 1), "", 48), State::Ready); // Six pages, twelve at its peak.
    (void)server.prefill(0);
    auto branch = prompt(64, 1);
    for (std::size_t i = 48; i < branch.size(); ++i) branch[i] += 1000;
    ASSERT_EQ(server.open(1, branch, "", 32), State::Ready); // Two pages of its own.
    ASSERT_EQ(server.seen().restored_rows, 48);
    (void)server.prefill(1);
    ASSERT_EQ(server.pool().unprotectedFrames(), 5u);
    server.grow(0, 47);
    EXPECT_TRUE(server.owner().suspended(1));
    EXPECT_EQ(server.bytes(true, PrefixTierEvent::Write), kFrameBytes) << "only its own last page";
    server.expectSeat(0);
    server.retire(0);
    ASSERT_TRUE(server.step(1, 1) || (server.owner().wait(), server.owner().poll(), server.step(1, 1)));
    server.expectSeat(1);
    EXPECT_EQ(server.cachedFrames(), 6u);
    EXPECT_EQ(server.pool().unprotectedFrames(), 13u - 9u) << "the prompt in the cache and this request share six pages";
}

/** @test Two suspended requests that share pages write them once. */
TEST(PooledServingSlotOwner, SuspendedRequestsShareTheirDiskCopies)
{
    Server server({.frames = 17, .seats = 3, .disk_slots = 60});
    ASSERT_EQ(server.open(0, prompt(8, 1), "", 121), State::Ready); // Sixteen pages at its peak.
    (void)server.prefill(0);
    const auto common = prompt(40, 2);
    for (const int slot : {1, 2})
    {
        auto tokens = common;
        for (int i = 0; i < 9; ++i) tokens.push_back(1000 * slot + i);
        ASSERT_EQ(server.open(slot, tokens, "", 40), State::Ready);
        EXPECT_EQ(server.seen().restored_rows, slot == 2 ? 40 : 0);
        (void)server.prefill(slot);
    }
    ASSERT_EQ(server.pool().unprotectedFrames(), 17u - 1 - 7 - 2);
    server.grow(0, 120);
    EXPECT_TRUE(server.owner().suspended(1) && server.owner().suspended(2));
    server.expectSeat(0);
    // Five shared pages once, one full page and a single row for each. One page may stay.
    const auto all = 7 * kFrameBytes + 2 * kFrameBytes / kPage;
    EXPECT_LE(server.bytes(true, PrefixTierEvent::Write), all);
    EXPECT_GE(server.bytes(true, PrefixTierEvent::Write), all - kFrameBytes);
    server.cancel(0);
    server.grow(1, 30);
    server.grow(2, 30);
    EXPECT_FALSE(server.owner().suspended(1) || server.owner().suspended(2)) << "they run together again";
    server.expectSeat(1);
    server.expectSeat(2);
    EXPECT_EQ(server.pool().unprotectedFrames(), 17u - 15u) << "ten pages each, five of them shared";
    EXPECT_LE(server.bytes(true, PrefixTierEvent::Read), all);
}

/** @test Without room on the disk for the pages of the younger request, the plan falls
 * back to RAM: requests wait for each other and nothing is suspended. */
TEST(PooledServingSlotOwner, SuspensionNeedsReservedDiskSpace)
{
    Server server({.frames = 12, .disk_slots = 3});
    std::string reason;
    ASSERT_EQ(server.open(0, prompt(33, 1), "", 48), State::Ready);
    (void)server.prefill(0);
    ASSERT_EQ(server.owner().admissionVerdict(9, 80, reason), PooledAdmission::Admit) << reason;
    ASSERT_EQ(server.open(1, prompt(9, 2), "", 72), State::Ready);
    (void)server.prefill(1);
    server.grow(1, 14); // Three pages are three slots.
    EXPECT_FALSE(server.step(1, 2)) << "a fourth page has no place on the disk";
    server.grow(0, 47); // The older request reaches its peak all the same.
    server.expectSeat(0);
    server.retire(0);
    server.grow(1, 57);
    server.expectSeat(1);
}

/** @test Running requests come before cached prompts, on the disk as in RAM. */
TEST(PooledServingSlotOwner, ReservedDiskSpaceEvictsCachedPrompts)
{
    Server server({.frames = 12, .disk_slots = 12});
    (void)server.run(prompt(40, 7));
    server.moveToDisk(); // Five pages and a manifest.
    ASSERT_TRUE(server.entry(prompt(40, 7)));
    ASSERT_EQ(server.open(0, prompt(33, 1), "", 48), State::Ready);
    (void)server.prefill(0);
    ASSERT_EQ(server.open(1, prompt(33, 2), "", 48), State::Ready);
    (void)server.prefill(1);
    EXPECT_TRUE(server.entry(prompt(40, 7))) << "six free slots are enough";
    server.grow(1, 16);
    EXPECT_FALSE(server.entry(prompt(40, 7)));
    EXPECT_EQ(server.cache().disk()->reserved(), 7u);
    server.grow(0, 47);
    server.expectSeat(0);
    server.retire(0);
    server.grow(1, 10);
    server.expectSeat(1);
}

/** @test A request that cannot move out or come back ends with the reason. The others
 * keep running, and nothing leaks when a request ends while its pages move. */
TEST(PooledServingSlotOwner, DiskErrorsEndOnlyTheSuspendedRequest)
{
    enum class Fault { Write, Read, Damage, CancelDuringWrite, CancelDuringRead };
    for (const auto fault : {Fault::Write, Fault::Read, Fault::Damage, Fault::CancelDuringWrite, Fault::CancelDuringRead})
    {
        SCOPED_TRACE(static_cast<int>(fault));
        Server server({.frames = 12, .disk_slots = 40});
        ASSERT_EQ(server.open(0, prompt(33, 1), "", 48), State::Ready);
        (void)server.prefill(0);
        ASSERT_EQ(server.open(1, prompt(33, 2), "", 48), State::Ready);
        (void)server.prefill(1);
        server.grow(0, 23);
        const auto settle = [&] { while (server.owner().busy()) { server.owner().wait(); server.owner().poll(); } };
        if (fault == Fault::Write)
        {
            const ScopedPrefixDiskHooks hooks([](auto, auto) { return EIO; }, {}, {});
            EXPECT_FALSE(server.step(0, 1));
            settle();
            EXPECT_NE(server.owner().failure(1).find("could not move to disk"), std::string::npos) << server.owner().failure(1);
            EXPECT_FALSE(server.step(0, 1)) << "the frames come back when the session ends that request";
            EXPECT_FALSE(server.owner().busy());
        }
        else if (fault == Fault::CancelDuringWrite)
        {
            EXPECT_FALSE(server.step(0, 1));
            EXPECT_TRUE(server.owner().busy());
        }
        else
        {
            server.grow(0, 24);
            ASSERT_TRUE(server.owner().suspended(1));
            server.expectSeat(0);
            if (fault == Fault::Damage)
            {
                std::fstream file(server.cache().disk()->path(), std::ios::in | std::ios::out | std::ios::binary);
                file.seekp(static_cast<std::streamoff>(server.cache().disk()->offsetOf(0) + 9));
                file.put('x');
            }
            const ScopedPrefixDiskHooks hooks({}, [&](auto) { return fault == Fault::Read ? EIO : 0; }, {});
            server.retire(0);
            EXPECT_FALSE(server.step(1, 1)) << "its pages are on the way";
            EXPECT_TRUE(server.owner().busy());
            if (fault != Fault::CancelDuringRead)
            {
                settle();
                EXPECT_FALSE(server.step(1, 1));
                const auto why = server.owner().failure(1);
                EXPECT_NE(why.find("lost its pages on disk"), std::string::npos) << why;
                EXPECT_NE(why.find(fault == Fault::Read ? "cannot read" : "damaged"), std::string::npos) << why;
            }
        }
        server.cancel(1);
        EXPECT_EQ(server.owner().failure(1), "");
        settle();
        if (server.owner().bindingFor(0))
        {
            server.grow(0, 24 - (fault == Fault::Write || fault == Fault::CancelDuringWrite ? 0 : 24));
            server.expectSeat(0);
            server.retire(0);
        }
        settle();
        EXPECT_EQ(server.pool().unprotectedFrames() + server.cachedFrames(), 12u) << server.resources();
        server.moveToDisk();
        EXPECT_EQ(server.run(prompt(90, 9)).restored_rows, 0);
    }
}

/** @test A full page that has a copy from an earlier suspension is not written again. */
TEST(PooledServingSlotOwner, RepeatedSuspensionWritesOnlyNewPages)
{
    Server server({.frames = 13, .seats = 3, .disk_slots = 60});
    ASSERT_EQ(server.open(0, prompt(33, 1), "", 24), State::Ready); // Seven pages at its peak.
    (void)server.prefill(0);
    ASSERT_EQ(server.open(1, prompt(17, 2), "", 72), State::Ready); // Eleven.
    (void)server.prefill(1);
    ASSERT_EQ(server.open(2, prompt(33, 3), "", 64), State::Ready); // Twelve.
    (void)server.prefill(2);
    server.grow(2, 7); // Every frame is in use, and all its pages are full.
    ASSERT_EQ(server.pool().unprotectedFrames(), 0u);
    server.grow(0, 23);
    ASSERT_TRUE(server.owner().suspended(2));
    EXPECT_EQ(server.bytes(true, PrefixTierEvent::Write), 2 * kFrameBytes);
    server.cancel(0); // Its prompt does not enter the cache.
    server.grow(2, 1);
    ASSERT_FALSE(server.owner().suspended(2));
    server.expectSeat(2);
    server.grow(1, 71); // Eleven pages, so four of the six leave.
    ASSERT_TRUE(server.owner().suspended(2));
    // Two of them still have a copy. The last one holds a single row.
    EXPECT_EQ(server.bytes(true, PrefixTierEvent::Write), 3 * kFrameBytes + kFrameBytes / kPage);
    server.retire(1);
    server.grow(2, 20);
    server.expectSeat(2);
}

/** @test A full pool is the normal state of a cache. A hit inside a page needs one
 * frame for its private copy: an idle prompt gives it up, never the source. When
 * running requests hold everything, the hit ends at the last whole page. */
TEST(PooledServingSlotOwner, HitInsideAPageWorksInAFullPool)
{
    for (const std::size_t disk : {0u, 200u})
        for (const bool oldest : {false, true})
        {
            SCOPED_TRACE((disk ? "disk" : "ram only") + std::string(oldest ? ", oldest source" : ", newest source"));
            Server server({.frames = 20, .seats = 3, .disk_slots = disk});
            const auto first = prompt(64, 1), last = prompt(64, 2);
            (void)server.run(first);
            (void)server.run(last);
            (void)server.run(prompt(32, 3));
            ASSERT_EQ(server.pool().unprotectedFrames(), 0u);
            const auto source = oldest ? first : last;
            const Tokens shorter(source.begin(), source.begin() + 30);
            ASSERT_EQ(server.open(0, shorter), State::Ready) << server.error();
            // The idle prompts are not on disk yet, so the copy cannot wait for them.
            EXPECT_EQ(server.seen().restored_rows, disk ? 24 : 29);
            EXPECT_EQ(server.seen().source_tier, "ram");
            server.expectSeat(0);
            (void)server.prefill(0);
            server.expectSeat(0);
            server.cancel(0);
            if (disk)
            {
                ASSERT_EQ(server.open(0, shorter), State::Ready) << server.error();
                EXPECT_EQ(server.seen().restored_rows, 29);
                server.cancel(0);
            }
            // Now running requests hold every frame that the source does not.
            ASSERT_EQ(server.makeRoom(server.cachedFrames() ? 12 : 20), Room::Ready);
        }
    Server server({.frames = 20, .seats = 2});
    (void)server.run(prompt(32, 1));
    ASSERT_EQ(server.open(1, prompt(128, 2)), State::Ready);
    (void)server.prefill(1);
    ASSERT_EQ(server.pool().unprotectedFrames(), 0u);
    ASSERT_EQ(server.open(0, prompt(30, 1)), State::Ready);
    EXPECT_EQ(server.seen().restored_rows, 24);
    server.expectSeat(0);
}

/** @test A stored prompt whose pages do not fit beside the running requests waits
 * for them instead of failing or computing again. It holds nothing meanwhile. */
TEST(PooledServingSlotOwner, DiskHitWaitsForRunningRequests)
{
    Server server({.frames = 20, .disk_slots = 200});
    const auto cold = prompt(96, 1);
    (void)server.run(cold);
    server.moveToDisk();
    ASSERT_EQ(server.open(1, prompt(80, 2), "", 17), State::Ready);
    (void)server.prefill(1);
    ASSERT_EQ(server.pool().unprotectedFrames(), 10u);
    ASSERT_EQ(server.open(0, cold), State::Waiting);
    EXPECT_FALSE(server.owner().busy()) << "twelve pages do not fit";
    EXPECT_EQ(server.pool().unprotectedFrames(), 10u);
    ASSERT_EQ(server.resume(0), State::Waiting);
    for (int i = 0; i < 16; ++i) ASSERT_TRUE(server.step(1, 1)) << "the running request is never blocked";
    server.retire(1);
    ASSERT_EQ(server.settle(0, server.resume(0)), State::Ready) << server.error();
    EXPECT_EQ(server.seen().restored_rows, 96);
    server.expectSeat(0);
}

/**
 * @test Random traffic against a pool and a disk that are far too small.
 *
 * Requests are drawn from a tree of shared prefixes and open, run, end and are
 * cancelled in random order, while disk work finishes at random moments. Every
 * attached seat must equal a cold computation, somebody must always be able to
 * continue, and at the end every frame is either free or cached.
 *
 * A seed replays exactly: finished disk work is installed only where the seed
 * says so. LLAMINAR_SEAT_TRAFFIC_SEEDS runs more of them than the suite does.
 */
TEST(PooledServingSlotOwner, RandomTrafficStaysExactAndNeverStops)
{
    const char *more = std::getenv("LLAMINAR_SEAT_TRAFFIC_SEEDS");
    const unsigned seeds = more ? static_cast<unsigned>(std::atoi(more)) : 4;
    std::size_t total_disk_hits = 0, suspensions = 0;
    struct Case { std::string_view name; Options options; };
    for (const auto &[name, options] : std::vector<Case>{
             {"ram", {.frames = 24, .seats = 4, .prompts = 9, .rows = 5}},
             {"disk", {.frames = 24, .seats = 4, .disk_slots = 60, .prompts = 9, .rows = 5}},
             {"hybrid ram", {.frames = 24, .seats = 4, .prompts = 9, .rows = 5, .images = 5}},
             {"hybrid disk", {.frames = 24, .seats = 4, .disk_slots = 120, .prompts = 9, .rows = 5, .images = 5}},
             {"mtp ram", {.frames = 24, .seats = 4, .prompts = 9, .rows = 5, .mtp = true}},
             {"mtp disk", {.frames = 24, .seats = 4, .disk_slots = 60, .prompts = 9, .rows = 5, .mtp = true}},
             {"long mtp answers", {.frames = 24, .seats = 4, .disk_slots = 60, .prompts = 9, .rows = 5, .mtp = true}},
             {"hybrid mtp ram", {.frames = 24, .seats = 4, .prompts = 9, .rows = 5, .images = 5, .mtp = true}},
             {"hybrid mtp disk", {.frames = 24, .seats = 4, .disk_slots = 120, .prompts = 9, .rows = 5, .images = 5, .mtp = true}},
             {"long hybrid mtp answers", {.frames = 24, .seats = 4, .disk_slots = 120, .prompts = 9, .rows = 5, .images = 5, .mtp = true}},
             {"zero start ram", {.frames = 24, .seats = 4, .prompts = 9, .rows = 5, .images = 5, .mtp = true, .zero_start = true}},
             {"zero start disk", {.frames = 24, .seats = 4, .disk_slots = 120, .prompts = 9, .rows = 5, .images = 5, .mtp = true, .zero_start = true}},
             {"long zero start answers", {.frames = 24, .seats = 4, .disk_slots = 120, .prompts = 9, .rows = 5, .images = 5, .mtp = true, .zero_start = true}},
             {"long answers", {.frames = 24, .seats = 4, .disk_slots = 60, .prompts = 9, .rows = 5}},
             {"long answers, small disk", {.frames = 24, .seats = 4, .disk_slots = 16, .prompts = 9, .rows = 5}},
             {"long hybrid answers", {.frames = 24, .seats = 4, .disk_slots = 120, .prompts = 9, .rows = 5, .images = 5}}})
        for (unsigned seed = 1; seed <= seeds; ++seed)
        {
            SCOPED_TRACE(std::string(name) + " seed " + std::to_string(seed));
            clock_seconds = 1000;
            std::mt19937 random(seed);
            const auto pick = [&](int count) { return static_cast<int>(random() % static_cast<unsigned>(count)); };
            Server server(options);
            const bool long_answers = name.starts_with("long");
            struct Running { State state; int generate; int depth = 0; };
            std::map<int, Running> running;
            std::size_t finished = 0, hits = 0, disk_hits = 0, idle = 0, suspended = 0;
            std::set<int> away;
            const auto finishDisk = [&] {
                while (server.owner().busy()) { server.owner().wait(); server.owner().poll(); }
            };
            const auto ready = [&](int slot, State state) {
                running[slot].state = state;
                if (state != State::Ready) return;
                hits += server.seen().hit;
                disk_hits += server.seen().source_tier == "disk";
                server.expectSeat(slot);
            };
            for (int step = 0; step < 800; ++step)
            {
                ++clock_seconds;
                bool progress = false;
                if (pick(4) == 0) finishDisk();
                for (auto &[slot, request] : running)
                    if (request.state == State::Waiting)
                    {
                        const auto state = server.resume(slot);
                        ASSERT_NE(state, State::Refused) << server.error() << " step " << step << " " << server.resources();
                        if (state == State::Waiting) continue;
                        ready(slot, state);
                        progress = true;
                    }
                const int slot = pick(options.seats);
                if (!running.contains(slot))
                {
                    // A conversation tree: long common start, then branches.
                    auto tokens = prompt(4 + pick(76), 0, 0);
                    if (pick(2)) for (std::size_t i = 24; i < tokens.size(); ++i) tokens[i] += 100000;
                    if (pick(3) == 0) for (std::size_t i = 45; i < tokens.size(); ++i) tokens[i] += 200000 * (1 + pick(3));
                    const int generate = long_answers ? pick(90) : pick(12);
                    std::string reason;
                    if (server.owner().admissionVerdict(static_cast<int>(tokens.size()), static_cast<int>(tokens.size()) + generate, reason) == PooledAdmission::Admit)
                    {
                        const char *ttl[] = {"", "30m", "24h", "in_memory"};
                        running[slot] = {State::Waiting, generate};
                        const auto state = server.open(slot, tokens, ttl[pick(4)], generate + 1);
                        ASSERT_NE(state, State::Refused) << server.error() << " step " << step << " " << server.resources();
                        ready(slot, state);
                        progress = true;
                    }
                }
                else if (pick(12) == 0)
                {
                    server.cancel(slot);
                    running.erase(slot);
                    progress = true;
                }
                std::vector<int> slots;
                std::vector<std::vector<int>> rows;
                for (const auto &[at, request] : running)
                    if (request.state == State::Ready)
                    {
                        const int prefill = server.chunk(at);
                        if (prefill && !rows.empty()) continue; // One prefill per step, as in the session.
                        slots.push_back(at);
                        if (options.mtp && !prefill) running[at].depth = std::max(0, std::min(pick(4), request.generate - 1));
                        rows.emplace_back(static_cast<std::size_t>(prefill ? prefill : 1 + request.depth), 1);
                        if (prefill) break;
                    }
                for (const auto index : server.owner().planStep(slots, rows))
                {
                    const int at = slots[index];
                    ASSERT_EQ(server.owner().failure(at), "");
                    const bool decode = !server.chunk(at);
                    const int depth = decode ? running[at].depth : 0;
                    const int accepted = depth ? pick(depth + 1) : 0;
                    if (decode && std::exchange(running[at].generate, running[at].generate - 1 - accepted) <= 0)
                    {
                        server.expectSeat(at);
                        server.retire(at);
                        running.erase(at);
                        ++finished;
                    }
                    else if (depth) ASSERT_NO_FATAL_FAILURE(server.round(at, depth, accepted));
                    else ASSERT_NO_FATAL_FAILURE(server.forward(at, static_cast<int>(rows[index].size())));
                    progress = true;
                }
                if (const auto *disk = server.cache().disk())
                {
                    std::size_t unsaved = 0;
                    for (const auto &request : server.cache().suspended())
                        if (!request->returning) unsaved += request->unsavedPages(); // A returning one holds its pages.
                    ASSERT_LE(unsaved, disk->reserved()) << "every page of a suspended request has a place on disk";
                    ASSERT_LE(disk->freeSlots() + disk->reserved(), disk->slots());
                }
                for (int at = 0; at < options.seats; ++at)
                    if (!running.contains(at) || !server.owner().suspended(at)) away.erase(at);
                    else suspended += away.insert(at).second;
                if (progress) { idle = 0; continue; }
                finishDisk();
                // Nothing moved and no disk work can change that: the free slots
                // may just have drawn requests that do not fit now.
                ASSERT_LT(++idle, 200u) << "every request is stuck";
            }
            EXPECT_GT(finished, long_answers ? 4u : 25u);
            EXPECT_GT(hits, finished / 4);
            total_disk_hits += disk_hits;
            suspensions += suspended;
            for (const auto &[slot, request] : running) server.cancel(slot);
            finishDisk();
            EXPECT_EQ(server.pool().unprotectedFrames() + server.cachedFrames(), options.frames) << "every frame is free or cached";
            EXPECT_EQ(server.lostPairs(), 0u);
            for (const auto &[id, entry] : server.cache().entries())
            {
                EXPECT_EQ(entry.pins, 0);
                EXPECT_FALSE(entry.saving || entry.load);
            }
            EXPECT_EQ(server.makeRoom(options.frames), Room::Ready);
        }
    EXPECT_GT(total_disk_hits, 10u * seeds);
    EXPECT_GT(suspensions, 2u * seeds);
}

// ===========================================================================
// Serving session
// ===========================================================================

namespace
{
/** @brief Seats and forwards with a scripted outcome. */
class ScriptedPool final : public IServingRowExecutor, public IPooledServingSeats
{
public:
    static constexpr int kLogits = 8;
    std::function<State(const PooledSeatRequest &, PooledServingObservation &, std::string &)> on_open;
    std::function<State(int, PooledServingObservation &, std::string &)> on_resume;
    std::function<std::vector<std::size_t>(const std::vector<int> &)> on_plan;
    std::function<bool(const std::vector<int> &)> refuse_step; ///< True refuses before submission.
    std::string retire_error;
    std::map<int, std::string> failures;
    PooledSuspensions suspended;
    int wait_above = 1 << 30; ///< Admission waits for peaks above this.
    bool disk_busy = false, disk_ready = false;
    std::vector<std::uint64_t> opened;
    std::vector<std::vector<int>> forwarded;
    std::vector<const PromptEmbeddingRows *> images; ///< What each forward could replace.
    bool refuse_images = false;
    int retired = 0, waits = 0;

    // Seats
    PooledAdmission admissionVerdict(int, int peak_rows, std::string &reason) override
    {
        reason = peak_rows > wait_above ? "scripted wait" : "";
        return peak_rows > wait_above ? PooledAdmission::Wait : PooledAdmission::Admit;
    }
    State open(const PooledSeatRequest &request, PooledServingObservation &seen, std::string &error) override
    {
        opened.push_back(request.request_id);
        seen = {.lookup_enabled = true};
        return on_open ? on_open(request, seen, error) : State::Ready;
    }
    State resume(int slot, PooledServingObservation &seen, std::string &error) override
    {
        seen = {.lookup_enabled = true};
        return on_resume ? on_resume(slot, seen, error) : State::Ready;
    }
    std::vector<std::size_t> planStep(const std::vector<int> &slots, const std::vector<std::vector<int>> &) override
    {
        if (on_plan) return on_plan(slots);
        std::vector<std::size_t> all(slots.size());
        std::iota(all.begin(), all.end(), 0);
        return all;
    }
    std::size_t prefillChunk(int, std::size_t, std::size_t chunk) const override { return chunk; }
    void publishTerminal(int, std::span<const float>) override {}
    bool retire(int, std::string &error) override
    {
        ++retired;
        error = retire_error;
        return retire_error.empty();
    }
    std::string failure(int slot) const override { return failures.contains(slot) ? failures.at(slot) : ""; }
    PooledSuspensions suspensions() const override { return suspended; }
    void poll() override { if (std::exchange(disk_ready, false)) disk_busy = false; }
    bool ready() const override { return disk_ready; }
    bool busy() const override { return disk_busy; }
    void wait() const override { ++const_cast<ScriptedPool *>(this)->waits; const_cast<ScriptedPool *>(this)->disk_ready = true; }

    // Forwards
    IPooledServingSeats &seats() const override { return const_cast<ScriptedPool &>(*this); }
    const ServingMTPBinding *servingMTP() const override { return nullptr; }
    bool forwardServingRows(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows) override
    {
        refused_ = refuse_step && refuse_step(slots);
        if (refused_) return false;
        images.push_back(staged_.get());
        forwarded.push_back({});
        for (const auto &row : rows) forwarded.back().insert(forwarded.back().end(), row.begin(), row.end());
        logits_.assign(rows.size() * kLogits, 0.0f);
        for (std::size_t r = 0; r < rows.size(); ++r) logits_[r * kLogits + 3] = 1.0f;
        return true;
    }
    bool stagePromptRows(std::shared_ptr<const PromptEmbeddingRows> rows) override
    {
        if (rows && refuse_images) return false;
        staged_ = std::move(rows);
        return true;
    }
    const float *servingRowLogits(int row) const override { return logits_.data() + row * kLogits; }
    bool resetServingRow(int) override { return true; }
    bool servingStepRefusedBeforeSubmission() const override { return refused_; }
    std::string servingRowError() const override { return refused_ ? "scripted shortfall" : ""; }

private:
    std::vector<float> logits_;
    std::shared_ptr<const PromptEmbeddingRows> staged_;
    bool refused_ = false;
};

/** @return Rows that replace the prompt positions [first, last); @p picture is their content. */
std::shared_ptr<PromptEmbeddingRows> picture(std::size_t prompt, int first, int last, float picture)
{
    auto rows = std::make_shared<PromptEmbeddingRows>();
    rows->width = 2;
    rows->rows = {picture, 1.0f};
    rows->position_rows.assign(prompt, 0);
    std::fill(rows->position_rows.begin() + first, rows->position_rows.begin() + last, 1);
    rows->atomic_spans = {{first, last}};
    return rows;
}

ServingBatchRequest request(std::uint64_t id, std::size_t prompt, int output, int token = 5)
{
    ServingBatchRequest request;
    request.id = id;
    request.prompt.assign(prompt, token);
    request.max_new_tokens = output;
    request.sampling.temperature = 0.0f;
    request.sampling.top_k = 1;
    request.sampling.seed = static_cast<unsigned int>(id);
    return request;
}

/** @brief A session over a scripted pool that collects every event. */
struct Session
{
    ScriptedPool pool;
    ServingSession session;
    std::map<std::uint64_t, ServingBatchEvent> ended;
    std::map<std::uint64_t, std::size_t> tokens;
    std::set<std::uint64_t> started, prompt_ready; ///< What the events have reported.
    std::string error;

    explicit Session(int slots, int queue = 8, int chunk = 512) : session(pool, 64, ScriptedPool::kLogits, chunk)
    {
        EXPECT_TRUE(session.begin(slots, slots, error, nullptr, queue)) << error;
    }
    void submit(ServingBatchRequest request)
    {
        EXPECT_NE(session.submit(std::move(request), error), ServingSubmissionOutcome::Refused) << error;
    }
    void step(int count = 1)
    {
        while (count-- > 0)
            for (const auto &event : session.step())
            {
                tokens[event.id] += event.tokens.size();
                if (event.started_at) started.insert(event.id);
                if (event.prompt_ready_at) prompt_ready.insert(event.id);
                if (event.finished()) ended[event.id] = event;
            }
    }
    /** @brief Step the way the serving loop does: only while there is runnable work. */
    int runWhileRunnable(int limit = 100)
    {
        int steps = 0;
        for (; steps < limit && session.hasRunnableWork(); ++steps) step();
        return steps;
    }
};
} // namespace

/** @test A picture is computed in one chunk, replaces rows only of its own request, and is part of
 * what identifies the prompt. */
TEST(PooledServingSession, PicturesStayWithTheirRequest)
{
    Session s(2, 8, 8);
    std::map<std::uint64_t, std::vector<std::int32_t>> keys;
    s.pool.on_open = [&](const PooledSeatRequest &asked, PooledServingObservation &, std::string &) {
        keys[asked.request_id].assign(asked.prompt.begin(), asked.prompt.end());
        EXPECT_EQ(asked.whole.size(), asked.request_id % 3 == 0 ? 0u : 1u);
        return State::Ready;
    };
    auto one = request(1, 20, 2), other = one, text = one;
    one.prompt_rows = picture(20, 5, 12, 1.0f);
    other.id = 2;
    other.prompt_rows = picture(20, 5, 12, 2.0f);
    text.id = 3;
    s.submit(one);
    s.submit(other);
    s.submit(text);
    s.runWhileRunnable();
    ASSERT_EQ(s.ended.size(), 3u);
    for (const auto &[id, event] : s.ended) EXPECT_EQ(event.finish, ServingFinishReason::Length) << id << event.error;
    std::map<const PromptEmbeddingRows *, std::vector<std::size_t>> chunks;
    for (std::size_t i = 0; i < s.pool.forwarded.size(); ++i) chunks[s.pool.images[i]].push_back(s.pool.forwarded[i].size());
    EXPECT_EQ(chunks[one.prompt_rows.get()], std::vector<std::size_t>({8})) << "[5, 13) holds the whole picture";
    EXPECT_EQ(chunks[other.prompt_rows.get()], std::vector<std::size_t>({8}));
    EXPECT_GE(chunks[nullptr].size(), 7u) << "text around the pictures, the text request and every decode step";
    EXPECT_EQ(keys[3], text.prompt);
    EXPECT_NE(keys[1], keys[2]);
    EXPECT_TRUE(std::equal(keys[1].begin(), keys[1].begin() + 5, text.prompt.begin()));
    EXPECT_LT(keys[1][5], 0) << "no vocabulary token";

    auto large = request(4, 20, 2);
    large.prompt_rows = picture(20, 5, 14, 1.0f);
    EXPECT_EQ(s.session.submit(large, s.error), ServingSubmissionOutcome::Refused);
    EXPECT_NE(s.error.find("--prefill-max-bucket-size"), std::string::npos) << s.error;
    large.prompt_rows = picture(21, 5, 12, 1.0f);
    EXPECT_EQ(s.session.submit(large, s.error), ServingSubmissionOutcome::Refused) << "rows beyond the prompt";

    s.pool.refuse_images = true;
    one.id = 5;
    text.id = 6;
    s.submit(one);
    s.submit(text);
    s.runWhileRunnable();
    EXPECT_EQ(s.ended.at(5).finish, ServingFinishReason::Error);
    EXPECT_EQ(s.ended.at(6).finish, ServingFinishReason::Length);
}

/** @test A pooled session asks only the pool about prefixes, reports each request's
 * own reuse, and retires completed prompts into the cache. */
TEST(PooledServingSession, UsesThePoolAndReportsEachRequest)
{
    Session s(2);
    s.pool.on_open = [](const PooledSeatRequest &request, PooledServingObservation &seen, std::string &) {
        EXPECT_EQ(request.peak_rows, 5 + 2);
        if (request.slot == 0) seen = {.lookup_enabled = true, .hit = true, .restored_rows = 2, .matched_blocks = 1, .source_tier = "disk"};
        return State::Ready;
    };
    s.submit(request(21, 5, 2, 1));
    s.submit(request(22, 5, 2, 2));
    s.runWhileRunnable();
    ASSERT_EQ(s.ended.size(), 2u);
    const auto &hit = s.ended.at(21), &miss = s.ended.at(22);
    EXPECT_TRUE(hit.pooled_hit && hit.prefix_cache_enabled && miss.prefix_cache_enabled);
    EXPECT_EQ(hit.pooled_source_tier, "disk");
    EXPECT_EQ(hit.cached_prompt_tokens, 2);
    EXPECT_EQ(hit.prefix_matched_blocks, 1);
    EXPECT_FALSE(miss.pooled_hit);
    EXPECT_EQ(miss.pooled_source_tier, "-");
    EXPECT_EQ(miss.cached_prompt_tokens, 0);
    EXPECT_EQ(s.pool.retired, 2);
}

/** @test A pool refusal ends that request with its reason and never falls back to
 * the ring. A retirement that contradicts the prompt seals the session. */
TEST(PooledServingSession, RefusalsAndContradictionsArePrecise)
{
    {
        Session s(1);
        s.pool.on_open = [](const PooledSeatRequest &request, PooledServingObservation &, std::string &error) {
            if (request.request_id != 11) return State::Ready;
            error = "scripted refusal";
            return State::Refused;
        };
        s.submit(request(11, 5, 3));
        s.submit(request(12, 5, 3));
        s.runWhileRunnable();
        EXPECT_EQ(s.ended.at(11).finish, ServingFinishReason::Error);
        EXPECT_EQ(s.ended.at(11).error, "scripted refusal");
        EXPECT_EQ(s.ended.at(12).finish, ServingFinishReason::Length);
        EXPECT_EQ(s.pool.retired, 1);
    }
    for (const bool malformed : {false, true})
    {
        Session s(1);
        if (malformed) // A complete hit without logits has no first token.
            s.pool.on_open = [](const PooledSeatRequest &, PooledServingObservation &seen, std::string &) {
                seen.hit = true;
                seen.restored_rows = 5;
                return State::Ready;
            };
        else s.pool.retire_error = "a completed request holds 4 of 5 prompt tokens";
        s.submit(request(91, 5, 1));
        s.step();
        ASSERT_EQ(s.ended.at(91).finish, ServingFinishReason::Error);
        EXPECT_NE(s.ended.at(91).error.find(malformed ? "terminal logits mismatch" : s.pool.retire_error), std::string::npos);
        EXPECT_EQ(s.pool.retired, malformed ? 0 : 1);
        EXPECT_EQ(s.session.submit(request(92, 5, 1), s.error), ServingSubmissionOutcome::Refused);
    }
}

/** @test A suspended request that the pool cannot bring back ends with the pool's
 * reason. The others go on. */
TEST(PooledServingSession, APoolFailureEndsOnlyItsRequest)
{
    Session s(2);
    s.submit(request(1, 5, 10));
    s.submit(request(2, 5, 10));
    s.step(4);
    ASSERT_TRUE(s.ended.empty());
    s.pool.suspended = {1, 3};
    EXPECT_EQ(s.session.occupancy().resident, 2);
    EXPECT_EQ(s.session.occupancy().suspended, 1);
    EXPECT_EQ(s.session.occupancy().suspensions, 3u);
    s.pool.failures[1] = "scripted damage";
    s.step();
    ASSERT_EQ(s.ended.size(), 1u);
    EXPECT_EQ(s.ended.at(2).finish, ServingFinishReason::Error);
    EXPECT_EQ(s.ended.at(2).error, "scripted damage");
    s.runWhileRunnable();
    EXPECT_EQ(s.ended.at(1).finish, ServingFinishReason::Length);
    EXPECT_EQ(s.tokens.at(1), 10u);
}

/** @test Disk work can hold frames after the last request has ended. A request that
 * waits for them is not refused; without disk work nothing can free them. */
TEST(PooledServingSession, AdmissionWaitsForDiskWorkEvenWhenNothingRuns)
{
    for (const bool busy : {true, false})
    {
        SCOPED_TRACE(busy);
        Session s(1);
        s.pool.wait_above = 4;
        s.pool.disk_busy = busy;
        s.submit(request(1, 5, 2));
        s.runWhileRunnable();
        ASSERT_EQ(s.ended.empty(), busy);
        if (!busy)
        {
            EXPECT_NE(s.ended.at(1).error.find("scripted wait"), std::string::npos) << s.ended.at(1).error;
            continue;
        }
        s.pool.wait_above = 1 << 30;
        s.pool.disk_ready = true;
        s.runWhileRunnable();
        EXPECT_EQ(s.ended.at(1).finish, ServingFinishReason::Length);
    }
}

/** @test A complete hit samples from the kept logits without a forward. A hit
 * without them computes exactly the last prompt token. */
TEST(PooledServingSession, CompleteHitsNeedNoPrefill)
{
    for (const bool complete : {false, true})
    {
        std::array<float, ScriptedPool::kLogits> logits{};
        logits[6] = 1.0f;
        Session s(1);
        s.pool.on_open = [&](const PooledSeatRequest &request, PooledServingObservation &seen, std::string &) {
            seen.hit = true;
            seen.source_tier = "ram";
            seen.restored_rows = static_cast<int>(request.prompt.size()) - !complete;
            if (complete) seen.terminal_logits = logits;
            return State::Ready;
        };
        s.submit(request(1, 5, 2));
        s.step();
        EXPECT_EQ(s.tokens[1], 1u);
        if (complete) EXPECT_TRUE(s.pool.forwarded.empty());
        else ASSERT_EQ(s.pool.forwarded, (std::vector<std::vector<int>>{{5}}));
        s.runWhileRunnable();
        EXPECT_EQ(s.pool.forwarded.back(), std::vector<int>{complete ? 6 : 3});
        EXPECT_EQ(s.ended.at(1).finish, ServingFinishReason::Length);
    }
}

/** @test A client allows output only after it has seen that the prompt is ready. It
 * sees that also when the whole prompt was cached, in RAM or on disk. */
TEST(PooledServingSession, ACachedPromptIsReportedBeforeAnyOutputIsAllowed)
{
    for (const bool from_disk : {false, true})
    {
        SCOPED_TRACE(from_disk);
        std::array<float, ScriptedPool::kLogits> logits{};
        logits[6] = 1.0f;
        const auto restore = [&](PooledServingObservation &seen) {
            seen.hit = true;
            seen.restored_rows = 5;
            seen.terminal_logits = logits;
            return State::Ready;
        };
        Session s(1);
        s.pool.on_open = [&](const PooledSeatRequest &, PooledServingObservation &seen, std::string &) {
            s.pool.disk_busy = from_disk;
            return from_disk ? State::Waiting : restore(seen);
        };
        s.pool.on_resume = [&](int, PooledServingObservation &seen, std::string &) {
            return s.pool.disk_busy ? State::Waiting : restore(seen);
        };
        auto paced = request(1, 5, 2);
        paced.paced = true;
        s.submit(paced);
        s.runWhileRunnable();
        EXPECT_TRUE(s.started.contains(1));
        EXPECT_EQ(s.prompt_ready.contains(1), !from_disk);
        s.pool.disk_ready = from_disk;
        s.runWhileRunnable();
        EXPECT_TRUE(s.prompt_ready.contains(1));
        EXPECT_EQ(s.tokens[1], 0u);
        s.session.grant(1, 2);
        s.runWhileRunnable();
        EXPECT_EQ(s.tokens[1], 2u);
        EXPECT_EQ(s.ended.at(1).finish, ServingFinishReason::Length);
    }
}

/** @test A big request at the head of the queue that must wait is never overtaken. */
TEST(PooledServingSession, WaitingHeadIsNeverOvertaken)
{
    Session s(3);
    s.pool.wait_above = 20;
    s.submit(request(1, 4, 6));
    s.step();
    s.submit(request(2, 4, 30));
    s.submit(request(3, 4, 2));
    s.step(3);
    EXPECT_EQ(s.pool.opened, std::vector<std::uint64_t>{1});
    s.pool.wait_above = 1 << 30;
    s.runWhileRunnable();
    EXPECT_TRUE(s.session.idle());
    EXPECT_EQ(s.pool.opened, (std::vector<std::uint64_t>{1, 2, 3}));
}

/** @test A step refused before submission fails only its newest request. */
TEST(PooledServingSession, RefusedStepFailsOnlyItsNewestRequest)
{
    Session s(2);
    bool refused = false;
    s.pool.refuse_step = [&](const std::vector<int> &slots) { return slots.size() == 2 && !std::exchange(refused, true); };
    s.submit(request(1, 3, 5, 1));
    s.submit(request(2, 3, 5, 2));
    s.runWhileRunnable();
    ASSERT_TRUE(refused);
    EXPECT_EQ(s.ended.at(1).finish, ServingFinishReason::Length) << s.ended.at(1).error;
    EXPECT_EQ(s.tokens[1], 5u);
    EXPECT_EQ(s.ended.at(2).finish, ServingFinishReason::Error);
    EXPECT_NE(s.ended.at(2).error.find("scripted shortfall"), std::string::npos);
}

/** @test A request whose prefix comes from disk skips steps while others run. When
 * it is the only one, the session reports no runnable work until the disk is
 * ready, so the serving loop sleeps instead of spinning. */
TEST(PooledServingSession, LoadingRequestSkipsStepsWithoutSpinning)
{
    Session s(2);
    int resumes = 0;
    bool loaded = false;
    s.pool.on_open = [&](const PooledSeatRequest &request, PooledServingObservation &, std::string &) {
        if (request.request_id != 1) return State::Ready;
        s.pool.disk_busy = true;
        return State::Waiting;
    };
    s.pool.on_resume = [&](int, PooledServingObservation &seen, std::string &) {
        ++resumes;
        if (!loaded) return State::Waiting;
        seen = {.lookup_enabled = true, .hit = true, .restored_rows = 4, .matched_blocks = 1, .source_tier = "disk"};
        return State::Ready;
    };
    s.submit(request(1, 5, 2, 1));
    s.submit(request(2, 5, 4, 2));
    EXPECT_LT(s.runWhileRunnable(), 20);
    EXPECT_EQ(s.ended.size(), 1u);
    EXPECT_EQ(s.ended.at(2).finish, ServingFinishReason::Length) << "the other request never waited";
    EXPECT_FALSE(s.session.hasRunnableWork());
    EXPECT_FALSE(s.session.idle());
    EXPECT_EQ(s.pool.waits, 0) << "the serving loop is never blocked inside a step";
    // A new request runs meanwhile; the loading one is asked again, not forever.
    s.submit(request(3, 5, 1, 3));
    EXPECT_TRUE(s.session.hasRunnableWork());
    s.runWhileRunnable();
    EXPECT_EQ(s.ended.at(3).finish, ServingFinishReason::Length);
    EXPECT_FALSE(s.session.hasRunnableWork());

    loaded = true;
    s.pool.disk_ready = true;
    EXPECT_TRUE(s.session.hasRunnableWork());
    s.runWhileRunnable();
    EXPECT_EQ(s.ended.at(1).finish, ServingFinishReason::Length);
    EXPECT_EQ(s.ended.at(1).cached_prompt_tokens, 4);
    EXPECT_EQ(s.ended.at(1).pooled_source_tier, "disk");
    EXPECT_TRUE(s.session.idle());
}

/** @test A caller that steps until the session is idle waits for the disk inside the
 * step, but only when nothing else can run. */
TEST(PooledServingSession, SteppingCallerWaitsForTheDisk)
{
    Session s(1);
    s.pool.on_open = [&](const PooledSeatRequest &, PooledServingObservation &, std::string &) {
        s.pool.disk_busy = true;
        return State::Waiting;
    };
    s.pool.on_resume = [&](int, PooledServingObservation &, std::string &) { return s.pool.disk_busy ? State::Waiting : State::Ready; };
    s.submit(request(1, 5, 2));
    int steps = 0;
    for (; steps < 20 && !s.session.idle(); ++steps) s.step();
    EXPECT_TRUE(s.session.idle());
    EXPECT_EQ(s.pool.waits, 1);
    EXPECT_EQ(s.ended.at(1).finish, ServingFinishReason::Length);
}

/** @test A stored prompt that turns out to be damaged ends its own request only. A
 * waiting request can also be cancelled. */
TEST(PooledServingSession, LoadingRequestCanFailOrBeCancelled)
{
    Session s(3);
    s.pool.on_open = [&](const PooledSeatRequest &request, PooledServingObservation &, std::string &) {
        s.pool.disk_busy = true;
        return request.request_id == 3 ? State::Ready : State::Waiting;
    };
    s.pool.on_resume = [&](int slot, PooledServingObservation &, std::string &error) {
        if (slot || s.pool.disk_busy) return State::Waiting;
        error = "scripted damage";
        return State::Refused;
    };
    s.submit(request(1, 5, 2, 1));
    s.submit(request(2, 5, 2, 2));
    s.submit(request(3, 5, 2, 3));
    s.runWhileRunnable();
    s.session.cancel(2);
    EXPECT_TRUE(s.session.hasRunnableWork());
    s.runWhileRunnable();
    EXPECT_EQ(s.ended.at(2).finish, ServingFinishReason::Cancelled);
    s.pool.disk_ready = true;
    s.runWhileRunnable();
    EXPECT_EQ(s.ended.at(1).finish, ServingFinishReason::Error);
    EXPECT_NE(s.ended.at(1).error.find("scripted damage"), std::string::npos) << s.ended.at(1).error;
    EXPECT_EQ(s.ended.at(3).finish, ServingFinishReason::Length);
    EXPECT_TRUE(s.session.idle());
    EXPECT_TRUE(s.session.failure().empty());
    EXPECT_EQ(s.pool.retired, 1);
}

/** @test Rows without a free page sit out a step. The next prompt takes the prefill
 * slot meanwhile, and with nothing else to do the session has no runnable work. */
TEST(PooledServingSession, HeldRowsLetOthersRun)
{
    Session s(2);
    bool room = false;
    s.pool.on_plan = [&](const std::vector<int> &slots) {
        std::vector<std::size_t> run;
        for (std::size_t i = 0; i < slots.size(); ++i)
            if (slots[i] != 0 || room) run.push_back(i);
        s.pool.disk_busy = !room;
        return run;
    };
    s.submit(request(1, 5, 2, 1));
    s.submit(request(2, 5, 3, 2));
    EXPECT_LT(s.runWhileRunnable(), 20);
    EXPECT_EQ(s.ended.size(), 1u);
    EXPECT_EQ(s.ended.at(2).finish, ServingFinishReason::Length);
    EXPECT_FALSE(s.session.hasRunnableWork());
    room = true;
    s.pool.disk_ready = true;
    s.runWhileRunnable();
    EXPECT_EQ(s.ended.at(1).finish, ServingFinishReason::Length);
}

/** @test If no page can ever come, the newest request fails and gives its pages to
 * the others. Nobody waits forever. */
TEST(PooledServingSession, PoolThatCannotMoveEndsTheNewestRequest)
{
    Session s(2);
    s.pool.on_plan = [&](const std::vector<int> &slots) {
        return s.ended.contains(2) ? std::vector<std::size_t>(slots.size(), 0) : std::vector<std::size_t>{};
    };
    s.submit(request(1, 5, 2, 1));
    s.submit(request(2, 5, 2, 2));
    EXPECT_LT(s.runWhileRunnable(), 20);
    EXPECT_EQ(s.ended.at(2).finish, ServingFinishReason::Error);
    EXPECT_NE(s.ended.at(2).error.find("cannot give any running request its next page"), std::string::npos);
    EXPECT_EQ(s.ended.at(1).finish, ServingFinishReason::Length);
}

// ===========================================================================
// One session over several ranks
// ===========================================================================

namespace
{
/** @brief A rank's server behind the interfaces of a session: the model is a hash of its input. */
class RankServer final : public IServingRowExecutor, public IPooledServingSeats
{
public:
    explicit RankServer(Options options) : server_(with(std::move(options), seconds)) {}
    std::uint64_t seconds = 0;
    std::function<bool()> lose_forward; ///< True makes a forward fail after it was submitted.
    std::vector<std::vector<int>> forwarded; ///< The slots of each forward.
    int hits = 0, disk_hits = 0;

    Server &server() { return server_; }
    ServingRankState state()
    {
        return {.rows = this, .seats = this, .pool = &server_.owner(), .seconds = &seconds, .vocab = kVocab};
    }

    PooledAdmission admissionVerdict(int prompt, int peak, std::string &reason) override
    {
        return server_.owner().admissionVerdict(prompt, peak, reason);
    }
    State open(const PooledSeatRequest &request, PooledServingObservation &seen, std::string &error) override
    {
        const auto state = server_.open(request.slot, {request.prompt.begin(), request.prompt.end()}, request.retention,
            request.peak_rows - static_cast<int>(request.prompt.size()) + 1);
        seen = server_.seen();
        error = server_.error();
        hits += seen.hit;
        return state;
    }
    State resume(int slot, PooledServingObservation &seen, std::string &error) override
    {
        const auto state = server_.resume(slot);
        seen = server_.seen();
        disk_hits += state == State::Ready && seen.source_tier == "disk";
        error = server_.error();
        return state;
    }
    std::vector<std::size_t> planStep(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows) override
    {
        return server_.owner().planStep(slots, rows);
    }
    std::size_t prefillChunk(int slot, std::size_t consumed, std::size_t chunk) const override
    {
        return server_.owner().prefillChunk(slot, consumed, chunk);
    }
    void publishTerminal(int, std::span<const float>) override {} // The server's own forward has published it.
    bool retire(int slot, std::string &error) override { return server_.owner().retire(slot, error); }
    std::string failure(int slot) const override { return server_.owner().failure(slot); }
    PooledSuspensions suspensions() const override { return server_.owner().suspensions(); }
    void poll() override { server_.owner().poll(); }
    bool ready() const override { return server_.owner().ready(); }
    bool busy() const override { return server_.owner().busy(); }
    void wait() const override { server_.owner().wait(); }

    IPooledServingSeats &seats() const override { return const_cast<RankServer &>(*this); }
    const ServingMTPBinding *servingMTP() const override { return nullptr; }
    bool stagePromptRows(std::shared_ptr<const PromptEmbeddingRows> rows) override { return !rows; }
    bool forwardServingRows(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows) override
    {
        if (lose_forward && lose_forward()) return false;
        forwarded.push_back(slots);
        logits_.clear();
        for (std::size_t r = 0; r < slots.size(); ++r)
        {
            const auto history = server_.advance(slots[r], rows[r]);
            const auto row = Server::logitsOf(history);
            logits_.insert(logits_.end(), row.begin(), row.end());
        }
        return true;
    }
    const float *servingRowLogits(int row) const override { return logits_.data() + row * kVocab; }
    bool resetServingRow(int slot) override
    {
        server_.cancel(slot);
        return true;
    }
    bool servingStepRefusedBeforeSubmission() const override { return false; }
    std::string servingRowError() const override { return "scripted loss"; }

private:
    static Options with(Options options, std::uint64_t &seconds)
    {
        options.clock = [&seconds] { return seconds; };
        return options;
    }
    mutable Server server_;
    std::vector<float> logits_;
};

/** @brief Ranks in threads of this process. */
class RankThreads
{
public:
    explicit RankThreads(std::vector<Options> ranks) : meeting_(static_cast<std::ptrdiff_t>(ranks.size())), values_(ranks.size()), lists_(ranks.size())
    {
        servers.resize(ranks.size());
        std::vector<std::future<void>> opening; // Ranks with a disk tier compare what they find there.
        for (std::size_t rank = 0; rank < ranks.size(); ++rank)
        {
            links_.push_back(std::make_unique<Link>(*this, rank));
            ranks[rank].ranks = links_.back().get();
            opening.push_back(std::async(std::launch::async, [this, rank, options = std::move(ranks[rank])] {
                servers[rank] = std::make_unique<RankServer>(options);
            }));
        }
        for (auto &open : opening) open.get();
    }
    /** @brief Run @p session on the first rank while the others follow. @return Why each follower ended early, if it did. */
    std::vector<std::string> run(const std::function<void(ServingRankLeader &)> &session)
    {
        std::vector<std::future<std::string>> followers;
        for (std::size_t rank = 1; rank < servers.size(); ++rank)
            followers.push_back(std::async(std::launch::async, [this, rank] { return follow(rank); }));
        {
            ServingRankLeader leader(servers.front()->state(), *links_.front(), [this] { return ++now_; });
            session(leader);
        }
        links_.front()->publish({});
        std::vector<std::string> ended;
        for (auto &follower : followers) ended.push_back(follower.get());
        return ended;
    }
    std::vector<std::unique_ptr<RankServer>> servers;
    std::size_t operations() const { return sent_.size(); }

private:
    struct Link final : IServingRankLink
    {
        Link(RankThreads &all, std::size_t rank) : all(all), rank(rank) {}
        void publish(std::span<const std::int32_t> operation) override
        {
            std::lock_guard lock(all.mutex_);
            all.sent_.emplace_back(operation.begin(), operation.end());
            all.changed_.notify_all();
        }
        bool agree(std::uint64_t value) override
        {
            all.values_[rank] = value;
            all.meeting_.arrive_and_wait();
            const bool same = std::all_of(all.values_.begin(), all.values_.end(), [&](auto other) { return other == value; });
            const bool lost = all.lost_;
            all.meeting_.arrive_and_wait();
            if (lost) throw std::runtime_error("another rank has ended");
            return same;
        }
        void share(std::span<std::int32_t> words) override
        {
            for (auto &word : words)
            {
                all.values_[rank] = static_cast<std::uint32_t>(word);
                all.meeting_.arrive_and_wait();
                word = static_cast<std::int32_t>(all.values_.front());
                all.meeting_.arrive_and_wait();
            }
        }
        void worst(std::span<std::uint8_t> codes) override
        {
            for (auto &code : codes)
            {
                all.values_[rank] = code;
                all.meeting_.arrive_and_wait();
                const auto largest = *std::max_element(all.values_.begin(), all.values_.end());
                all.meeting_.arrive_and_wait();
                code = static_cast<std::uint8_t>(largest);
            }
        }
        std::vector<std::uint64_t> common(std::span<const std::uint64_t> values) override
        {
            all.lists_[rank].assign(values.begin(), values.end());
            all.meeting_.arrive_and_wait();
            auto shared = all.lists_.front();
            for (const auto &list : all.lists_)
                std::erase_if(shared, [&](auto value) { return std::find(list.begin(), list.end(), value) == list.end(); });
            all.meeting_.arrive_and_wait();
            return shared;
        }
        [[noreturn]] void abandon(const std::string &reason) override { throw std::runtime_error("all ranks end: " + reason); }
        RankThreads &all;
        std::size_t rank;
    };
    std::string follow(std::size_t rank)
    {
        try
        {
            ServingRankFollower follower(servers[rank]->state(), *links_[rank]);
            for (std::size_t next = 0;; ++next)
            {
                std::unique_lock lock(mutex_);
                changed_.wait(lock, [&] { return sent_.size() > next; });
                const auto operation = sent_[next];
                lock.unlock();
                if (operation.empty()) return {};
                follower.run(operation);
            }
        }
        catch (const std::exception &error)
        {
            lost_ = true;
            meeting_.arrive_and_drop();
            return error.what();
        }
    }
    std::atomic<bool> lost_ = false; ///< A follower has ended; the next comparison ends the others.
    std::barrier<> meeting_;
    std::vector<std::uint64_t> values_;
    std::vector<std::vector<std::uint64_t>> lists_;
    std::vector<std::unique_ptr<Link>> links_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<std::vector<std::int32_t>> sent_;
    std::uint64_t now_ = 1000;
};

/**
 * @brief Random conversations through one session.
 *
 * What a request asks depends only on its number. When it comes, and when one that will be
 * cancelled ends, also depends on how fast the session is.
 * @return The tokens of every request that was not cancelled.
 */
std::map<std::uint64_t, Tokens> converse(IServingRowExecutor &rows, int seats, unsigned seed, int requests,
    bool may_fail = false)
{
    ServingSession session(rows, 160, kVocab, 16);
    std::string error;
    EXPECT_TRUE(session.begin(seats, seats, error, nullptr, 8)) << error;
    std::mt19937 pace(seed);
    std::map<std::uint64_t, Tokens> answers;
    std::set<std::uint64_t> open;
    const auto cancelled = [](std::uint64_t id) { return id % 9 == 4; };
    std::uint64_t next = 0;
    for (int step = 0, idle = 0; next < static_cast<std::uint64_t>(requests) || !session.idle(); ++step)
    {
        if (next < static_cast<std::uint64_t>(requests) && open.size() < static_cast<std::size_t>(seats) + 4 && pace() % 2)
        {
            std::mt19937 random(1000 * seed + static_cast<unsigned>(++next));
            const auto pick = [&](int count) { return static_cast<int>(random() % static_cast<unsigned>(count)); };
            auto tokens = prompt(4 + pick(76), 0, 0);
            if (pick(2)) for (std::size_t i = 24; i < tokens.size(); ++i) tokens[i] += 100000;
            if (pick(3) == 0) for (std::size_t i = 45; i < tokens.size(); ++i) tokens[i] += 200000 * (1 + pick(3));
            ServingBatchRequest request;
            request.id = next;
            request.prompt = std::move(tokens);
            request.max_new_tokens = 1 + pick(60);
            request.sampling.temperature = pick(2) ? 1.0f : 0.0f;
            request.sampling.seed = static_cast<unsigned int>(next);
            open.insert(request.id);
            EXPECT_NE(session.submit(std::move(request), error), ServingSubmissionOutcome::Refused) << error;
        }
        for (const auto id : open)
            if (cancelled(id) && pace() % 20 == 0) session.cancel(id);
        bool progress = false;
        for (const auto &event : session.step())
        {
            progress = true;
            auto &answer = answers[event.id];
            answer.insert(answer.end(), event.tokens.begin(), event.tokens.end());
            if (!event.finished()) continue;
            open.erase(event.id);
            EXPECT_TRUE(may_fail || event.finish != ServingFinishReason::Error) << event.id << ": " << event.error;
        }
        idle = progress ? 0 : idle + 1;
        if (!progress && !session.hasRunnableWork() && rows.seats().busy()) rows.seats().wait();
        if (idle > 2000) { ADD_FAILURE() << "the session is stuck at step " << step; break; }
    }
    EXPECT_EQ(session.failure(), "");
    session.end();
    std::erase_if(answers, [&](const auto &answer) { return cancelled(answer.first); });
    return answers;
}
} // namespace

/** @test Ranks that are told the same operations take the same decisions: seats, reuse,
 * eviction, kept logits and recurrent states. The answers are those of one rank alone. */
TEST(PooledServingRanks, EveryRankDecidesAlike)
{
    for (const std::size_t ranks : {1u, 2u, 3u, 5u})
        for (const bool hybrid : {false, true})
            for (unsigned seed = 1; seed <= 3; ++seed)
            {
                SCOPED_TRACE(std::to_string(ranks) + (hybrid ? " ranks, hybrid, seed " : " ranks, seed ") + std::to_string(seed));
                Options options{.frames = 26, .seats = 4, .prompts = 9, .rows = 5};
                if (hybrid) options.images = 5;
                RankServer alone(options);
                const auto expected = converse(alone, options.seats, seed, 60);
                RankThreads all(std::vector<Options>(ranks, options));
                std::map<std::uint64_t, Tokens> answers;
                const auto ended = all.run([&](ServingRankLeader &leader) { answers = converse(leader, options.seats, seed, 60); });
                for (const auto &why : ended) EXPECT_EQ(why, "");
                EXPECT_EQ(answers, expected);
                EXPECT_GT(alone.hits, 10);
                for (const auto &rank : all.servers)
                {
                    EXPECT_EQ(rank->forwarded, alone.forwarded);
                    EXPECT_EQ(rank->server().owner().fingerprint(), all.servers.front()->server().owner().fingerprint());
                    EXPECT_EQ(rank->server().pool().unprotectedFrames() + rank->server().cachedFrames(), options.frames);
                }
            }
}

/** @test With a disk tier the ranks finish transfers at different times, lose some of them on one rank
 * only, and find different files after a restart. They still decide alike, and every answer is right. */
TEST(PooledServingRanks, DisksOfDifferentSpeedAndHealthDecideAlike)
{
    std::size_t suspensions = 0, disk_hits = 0, kept = 0;
    for (const bool hybrid : {false, true})
        for (unsigned seed = 1; seed <= 6; ++seed)
        {
            SCOPED_TRACE((hybrid ? "hybrid, seed " : "seed ") + std::to_string(seed));
            Options options{.frames = 24, .seats = 4, .disk_slots = 120, .prompts = 9, .rows = 5};
            if (hybrid) options.images = 5;
            auto cold = options;
            cold.disk_slots = 0;
            cold.frames = 200; // Nothing has to yield here.
            RankServer alone(cold);
            const auto expected = converse(alone, options.seats, seed, 60);
            std::vector<TempDir> directories(3);
            std::vector<Options> ranks(3, options);
            for (std::size_t rank = 0; rank < ranks.size(); ++rank) ranks[rank].directory = directories[rank].path;
            for (int run = 0; run < 3; ++run)
            {
                SCOPED_TRACE("run " + std::to_string(run));
                RankThreads all(ranks);
                if (run) kept += all.servers.front()->server().cache().entries().size();
                {
                    std::atomic<unsigned> calls = seed;
                    const auto slow = [&] { std::this_thread::sleep_for(std::chrono::microseconds(calls.fetch_add(1) * 7919 % 700)); };
                    // One transfer in some hundred fails, and on one rank only.
                    const auto fails = [&] { return run == 2 && calls.load() % 211 == 0; };
                    const ScopedPrefixDiskHooks hooks([&](auto, auto) { slow(); return fails() ? EIO : 0; },
                        [&](auto) { slow(); return 0; }, {});
                    std::map<std::uint64_t, Tokens> answers;
                    const auto ended = all.run([&](ServingRankLeader &leader) {
                        answers = converse(leader, options.seats, seed, 60, /*may_fail=*/run == 2);
                        leader.persist();
                    });
                    for (const auto &why : ended) EXPECT_EQ(why, "");
                    if (run < 2) EXPECT_EQ(answers, expected);
                    else
                        for (const auto &[id, tokens] : answers)
                            EXPECT_TRUE(std::equal(tokens.begin(), tokens.end(), expected.at(id).begin())) << id;
                }
                for (const auto &rank : all.servers)
                {
                    EXPECT_EQ(rank->forwarded, all.servers.front()->forwarded);
                    EXPECT_EQ(rank->server().owner().fingerprint(), all.servers.front()->server().owner().fingerprint());
                    EXPECT_FALSE(rank->server().cache().busy());
                }
                suspensions += all.servers.front()->suspensions().total;
                disk_hits += static_cast<std::size_t>(all.servers.front()->disk_hits);
                if (run == 0 && seed % 2) // The next start finds less on one rank, or nothing at all.
                {
                    auto &server = *all.servers[1];
                    if (seed == 5) std::filesystem::remove(server.server().cache().disk()->path());
                    else if (const auto &entries = server.server().cache().entries(); !entries.empty() && entries.begin()->second.stored)
                    {
                        std::fstream file(server.server().cache().disk()->path(), std::ios::in | std::ios::out | std::ios::binary);
                        file.seekp(4096 + *entries.begin()->second.stored * 512 + 16);
                        file.put('x');
                    }
                }
            }
        }
    EXPECT_GT(suspensions, 10u);
    EXPECT_GT(disk_hits, 10u);
    EXPECT_GT(kept, 10u);
}

/** @test A directory that one rank cannot use stops all of them at the start. */
TEST(PooledServingRanks, AnUnusableDirectoryStopsAllRanks)
{
    const Options options{.frames = 26, .seats = 2, .disk_slots = 40};
    auto broken = options;
    broken.directory = "/dev/null/prefixes";
    EXPECT_THROW(RankThreads({options, broken, options}), std::invalid_argument);
}

/** @test A rank that decides differently ends the session on all ranks before any of them computes. */
TEST(PooledServingRanks, ADifferenceEndsAllRanksBeforeTheForward)
{
    const Options options{.frames = 26, .seats = 4, .prompts = 9, .rows = 5};
    auto smaller = options;
    smaller.frames = 24;
    RankThreads all({options, options, smaller});
    std::string reason;
    const auto ended = all.run([&](ServingRankLeader &leader) {
        try { (void)converse(leader, options.seats, 1, 4); }
        catch (const std::exception &error) { reason = error.what(); }
    });
    EXPECT_NE(reason.find("the ranks of this serving session differ"), std::string::npos) << reason;
    for (const auto &why : ended) EXPECT_NE(why.find("the ranks of this serving session differ"), std::string::npos) << why;
    for (const auto &rank : all.servers) EXPECT_TRUE(rank->forwarded.empty());
}

/** @test A forward that one rank loses ends all ranks, whichever rank it is. */
TEST(PooledServingRanks, ALostForwardEndsAllRanks)
{
    for (const std::size_t lost : {0u, 1u})
    {
        const Options options{.frames = 26, .seats = 2, .prompts = 9, .rows = 5};
        RankThreads all({options, options});
        all.servers[lost]->lose_forward = [&, count = 0]() mutable { return ++count == 3; };
        std::string reason;
        const auto ended = all.run([&](ServingRankLeader &leader) {
            try { (void)converse(leader, options.seats, 1, 1); }
            catch (const std::exception &error) { reason = error.what(); }
        });
        if (lost) EXPECT_NE(ended.front().find("scripted loss"), std::string::npos) << ended.front();
        else EXPECT_NE(reason.find("all ranks end: forward"), std::string::npos) << reason;
    }
}

/** @test An operation that is cut off or has words left over is refused, whatever it is. */
TEST(PooledServingRanks, MalformedOperationsAreRefused)
{
    struct Recorder final : IServingRankLink
    {
        void publish(std::span<const std::int32_t> operation) override { sent.try_emplace(operation[0], operation.begin(), operation.end()); }
        bool agree(std::uint64_t) override { return true; }
        void worst(std::span<std::uint8_t>) override {}
        void share(std::span<std::int32_t>) override {}
        std::vector<std::uint64_t> common(std::span<const std::uint64_t> values) override { return {values.begin(), values.end()}; }
        [[noreturn]] void abandon(const std::string &reason) override { throw std::runtime_error(reason); }
        std::map<std::int32_t, std::vector<std::int32_t>> sent; ///< One operation of each kind.
    } link;
    const Options options{.frames = 26, .seats = 2};
    {
        RankServer server(options);
        ServingRankLeader leader(server.state(), link, [] { return 5u; });
        (void)converse(leader, options.seats, 1, 5);
    }
    EXPECT_GE(link.sent.size(), 7u);
    link.sent[0] = {0, 0, 0};
    for (const auto &[kind, operation] : link.sent)
    {
        RankServer server(options);
        ServingRankFollower follower(server.state(), link);
        auto longer = operation;
        longer.push_back(1);
        EXPECT_THROW(follower.run(longer), std::runtime_error) << kind;
        for (std::size_t words = 0; words < operation.size(); ++words)
            EXPECT_THROW(follower.run(std::span(operation).first(words)), std::runtime_error) << kind << " with " << words << " words";
    }
}
