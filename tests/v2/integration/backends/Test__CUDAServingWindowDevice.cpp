/**
 * @file Test__CUDAServingWindowDevice.cpp
 * @brief A complete serving session on the GPU: requests, seats, pages, attention, sampling and reports.
 *
 * The model is a toy, everything around it is the production code. Each request must give the tokens that it
 * gives alone, whatever else runs, whatever seat and pages it gets and however long the windows are.
 */
#include "CUDAServingToySession.h"
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"
#include "execution/serving/CUDAServingWindowDevice.h"
#include "execution/serving/GPUServingRecurrentStateBank.h"
#include "kernels/common/ServingPenaltyRules.h"
#include "kernels/cpu/turboquant/TurboQuantContext.h"
#include "planning/PhysicalMemoryAuthority.h"

#include <gtest/gtest.h>

#include "execution/serving/GPUServingPooledTier.h"
#include "kernels/cpu/attention/CPUFP32PagedKVTable.h"
#include "planning/PagedKVInstance.h"
#include "utils/PagedKVTestPools.h"

#include <algorithm>
#include <filesystem>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>

namespace
{
using namespace llaminar2;
using namespace serving_toy_model;
std::shared_ptr<PhysicalMemoryAuthority> admit(std::size_t pages, std::size_t control, std::size_t states = 0, std::size_t images = 0, std::size_t staging = 0)
{
    PhysicalMemoryBOMBuilder gpu({.world_rank = 0, .device = DeviceId::cuda(0), .total_bytes = pages + control + states + images + staging, .admission_available_bytes = pages + control + states + images + staging});
    gpu.add(PhysicalMemoryOwner::KVCache, pages);
    gpu.add(PhysicalMemoryOwner::SequenceMetadata, control);
    if (states) gpu.add(PhysicalMemoryOwner::RecurrentLiveState, states);
    if (images) gpu.add(PhysicalMemoryOwner::RecurrentCheckpointState, images);
    if (staging) gpu.add(PhysicalMemoryOwner::PrefixArchiveStaging, staging);
    PhysicalMemoryPlanBuilder builder;
    auto plan = builder.add(gpu.build()).build();
    return std::make_shared<PhysicalMemoryAuthority>(std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(std::move(plan)), 0);
}

/** @brief A session with a toy model. With @p checkpoints the model has recurrent state, and that many can be saved. */
/** @brief The real tier: the prefix cache of a CPU pool, with a disk store in a directory of the test. */
struct PooledTier
{
    std::optional<PagedKVInstance> instance;
    std::unique_ptr<GPUServingPooledTier> tier;

    static std::shared_ptr<PhysicalMemoryAuthority> host(PhysicalMemoryOwner owner, std::size_t bytes)
    {
        PhysicalMemoryPlanBuilder builder;
        builder.add({.world_rank = 0, .device = DeviceId::cpu(), .total_bytes = bytes, .admission_available_bytes = bytes}, owner, bytes);
        return std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(builder.build()), 0);
    }
    PooledTier(const GPUServingGeometry &g, const GPUServingPages &pages, KVStorageFormat format, std::size_t frames, const std::string &directory)
    {
        const auto cpu = DeviceId::cpu();
        constexpr std::size_t kPrompts = 24;
        const PagedKVInstancePolicy policy{.page_tokens = static_cast<int>(g.page_rows), .bank_count = 3 * std::size_t(g.seats) + 2 + kPrompts, .readers_per_bank = 4,
            .request_records = 2 * std::size_t(g.seats) + 2, .forward_workspaces = PagedKVForwardWorkspacePlan{1, 64, kKeys, kWidth}, .format = format};
        const PagedKVPoolBudget budget{.remaining_budget_bytes = 64u << 20, .page = test::kvPage(static_cast<int>(g.page_rows), kKeys, kWidth, format, kLayers),
            .request_records = policy.request_records, .max_pages_per_request = std::min<std::size_t>(frames, 40)};
        auto plan = planPagedKVInstance({}, budget, policy, cpu).value();
        plan.pool_geometry.frames = frames; // A budget buys whole allocation blocks; the test needs this number.
        plan.table_geometry.frame_capacity = 2 * frames + 4;
        plan.total_bytes = PhysicalPagePool::physicalBytes(plan.pool_geometry, cpu) + CPUFP32PagedKVTable::physicalBytes(plan.table_geometry, cpu) +
            plan.forward_workspaces->physicalBytes(plan.pool_geometry.page, plan.table_geometry, cpu, CPUStoragePlacement::local());
        std::string refusal;
        instance = PagedKVInstance::create(host(PhysicalMemoryOwner::KVCache, plan.total_bytes), plan, cpu, CPUStoragePlacement::local(), &refusal);
        if (!instance) throw std::runtime_error(refusal);
        tier = std::make_unique<GPUServingPooledTier>(*instance, pages, g.page_rows, static_cast<int>(g.seats), kPrompts);
        const std::size_t logits = 6;
        tier->cache().bindTerminalRows(kVocabulary, 0, logits, cpu, host(PhysicalMemoryOwner::PrefixHostTier, 1u << 20));
        if (g.state_bytes) tier->bindRecurrent(g.state_bytes, {g.state_bytes}, 2 * g.seats + 3, host(PhysicalMemoryOwner::PrefixHostTier, 64u << 20));
        tier->cache().bindDisk({directory, 512u << 20}, 7u, [] {});
    }
    ~PooledTier() { if (tier) tier->cache().persist(); }
};

struct Server
{
    ToyModel model;
    GPUServingGeometry geometry;
    std::unique_ptr<GPUServingRecurrentStateBank> bank; ///< Before the authority: prepare() fills it.
    std::shared_ptr<PhysicalMemoryAuthority> memory;
    CUDAServingWindowDevice device;
    GPUServingSession session;
    std::map<std::uint64_t, Heard> heard;
    static GPUServingGeometry recording(GPUServingGeometry g, bool logits, bool tier, std::uint32_t counted_decode_min = 0u)
    {
        g.records_logits = logits;
        g.counted_decode_min = counted_decode_min;
        if (tier) { g.staging_pages = 3; g.away_pages = 200; }
        return g;
    }
    std::map<std::uint64_t, std::vector<float>> logits;
    std::map<std::string, long> from; ///< The same by tier.
    bool permits = false; ///< Whether paced requests get outputs, a few at a time.
    long cached = 0; ///< Prompt tokens that came from the index.
    Server(IWorkerGPUContext &context, std::uint32_t seats, std::uint32_t frames, std::uint32_t steps, KVStorageFormat format = KVStorageFormat::FP16,
           std::optional<std::uint32_t> checkpoints = {}, bool logits = false, IServingLowerTier *tier = nullptr, std::uint32_t drafts = 0, bool uses_states = true, int layers = kLayers,
           std::uint32_t counted_decode_min = 0u)
        : model(context), geometry(recording(geometryOf(seats, frames, format, drafts, layers), logits, tier, counted_decode_min)), memory(prepare(context, checkpoints, uses_states)),
          device(geometry, context, memory, codecs(), model, bank.get()), session(device, 100, steps, tier)
    {
    }
    std::shared_ptr<PhysicalMemoryAuthority> prepare(IWorkerGPUContext &context, std::optional<std::uint32_t> checkpoints, bool uses_states)
    {
        model.uses_states = uses_states;
        if (!checkpoints) return admit(geometry.frameBytes(), geometry.controlBytes(), 0, 0, geometry.stagingBytes());
        const auto config = hybrid();
        const GPUServingRecurrentStateBank::Drafts drafts{static_cast<int>(geometry.hidden_width), geometry.most_drafts ? static_cast<int>(geometry.mostRows()) : 0};
        const auto states = GPUServingRecurrentStateBank::physicalBytes(config, static_cast<int>(geometry.seats), drafts);
        geometry.state_bytes = 2 * sizeof(float) * (4 * 16 * 16 + 3 * (2 * 2 * 16 + 64)) + geometry.hidden_width * sizeof(float);
        geometry.state_spans = static_cast<std::uint32_t>(GPUServingRecurrentStateBank::spanCount(config, drafts));
        geometry.checkpoints = *checkpoints;
        auto authority = admit(geometry.frameBytes(), geometry.controlBytes(), states, (geometry.checkpointBytes() + 255) / 256 * 256, geometry.stagingBytes());
        bank = std::make_unique<GPUServingRecurrentStateBank>(config, static_cast<int>(geometry.seats), DeviceId::cuda(0), context.defaultStream(), authority, drafts);
        model.bank = bank.get();
        return authority;
    }
    void step()
    {
        for (auto &e : session.step())
        {
            auto &h = heard[e.id];
            h.tokens.insert(h.tokens.end(), e.tokens.begin(), e.tokens.end());
            h.finish = e.finish;
            if (e.cached_prompt_tokens) { EXPECT_TRUE(e.prefix_cache_enabled) << "clients would hear of no reuse"; }
            logits[e.id].insert(logits[e.id].end(), e.logits.begin(), e.logits.end());
            if (e.finished()) { cached += e.cached_prompt_tokens; from[e.pooled_source_tier] += e.cached_prompt_tokens; }
            if (e.prompt_ready_at && !e.finished() && permits) session.grant(e.id, 1 + static_cast<int>(e.id % 5));
            if (e.finish == ServingFinishReason::Error) ADD_FAILURE() << e.error;
        }
    }
    void finish() { while (session.hasRunnableWork()) step(); }
};

class Test__CUDAServingWindowDevice : public testing::Test
{
protected:
    void SetUp() override { ensureNvidiaFactoryRegistered(); }
    static void onDevice(const std::function<void(IWorkerGPUContext &)> &test)
    {
        auto &context = GPUDeviceContextPool::instance().getNvidiaContext(0);
        context.submitAndWait([&] { test(context); });
    }
};

TEST_F(Test__CUDAServingWindowDevice, EveryRequestGivesTheTokensItGivesAlone)
{
    onDevice([](IWorkerGPUContext &context) {
        std::mt19937 random(7);
        std::vector<ServingBatchRequest> requests;
        for (std::uint64_t id = 1; id <= 60; ++id) requests.push_back(randomRequest(id, random));
        std::string error;
        std::map<std::uint64_t, Heard> alone;
        {
            Server one(context, 1, 16, 1);
            for (const auto &r : requests) { ASSERT_NE(one.session.submit(r, error), ServingSubmissionOutcome::Refused) << error; one.finish(); }
            alone = one.heard;
        }
        std::size_t distinct = 0;
        for (const auto &[id, h] : alone) { std::set<std::int32_t> seen(h.tokens.begin(), h.tokens.end()); distinct += seen.size() > 5; }
        EXPECT_GT(distinct, 20u) << "the toy model repeats itself, so it proves nothing";
        for (const auto &[seats, frames, steps] : {std::tuple{4u, 64u, 8u}, {8u, 40u, 32u}, {3u, 20u, 1u}})
        {
            Server server(context, seats, frames, steps);
            for (const auto &r : requests)
            {
                ASSERT_NE(server.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                if (random() % 3 == 0) server.step();
            }
            server.finish();
            for (const auto &r : requests)
            {
                EXPECT_EQ(server.heard[r.id].tokens, alone[r.id].tokens) << "request " << r.id << " with " << seats << " seats and " << frames << " pages";
                EXPECT_EQ(server.heard[r.id].finish, alone[r.id].finish);
            }
            server.session.end();
            EXPECT_EQ(server.device.freeFrames(), frames) << "pages stayed behind";
        }
    });
}

/**
 * @test With a predictor every request gives the tokens that it gives without one: greedy and sampled, with penalties, in
 * company, with little memory, reused prefixes, suspension and a lower tier. The predictor always gets the hidden row before
 * each token.
 */
TEST_F(Test__CUDAServingWindowDevice, DraftsChangeNoToken)
{
    onDevice([](IWorkerGPUContext &context) {
        std::mt19937 random(211);
        std::vector<ServingBatchRequest> requests;
        for (std::uint64_t id = 1; id <= 48; ++id)
        {
            requests.push_back(randomRequest(id, random));
            if (id % 4 == 0) requests.back().prompt = requests[random() % (id - 1)].prompt;
            if (id % 8 == 0) for (int n = 1 + random() % 30; n; --n) requests.back().prompt.push_back(random() % kVocabulary);
            requests.back().paced = id % 3 == 0;
        }
        std::string error;
        for (const bool uses_states : {false, true})
        {
            std::map<std::uint64_t, Heard> alone;
            for (const auto &r : requests)
            {
                Server one(context, 1, 16, 8, KVStorageFormat::FP16, 0, false, nullptr, 0, uses_states, 1);
                ASSERT_NE(one.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                one.permits = true;
                one.finish();
                alone.merge(one.heard);
            }
            struct Case { std::uint32_t seats, frames, steps, drafts; bool tier; };
            for (const Case c : {Case{1, 16, 8, 1, false}, {4, 64, 8, 1, false}, {4, 64, 5, 3, false}, {7, 36, 8, 2, false}, {5, 22, 6, 2, true}, {5, 22, 6, 1, true}})
            {
                SCOPED_TRACE(std::to_string(c.seats) + " seats, " + std::to_string(c.frames) + " pages, " + std::to_string(c.drafts) + " drafts" + (c.tier ? ", tier" : "") + (uses_states ? ", states" : ""));
                MemoryTier tier(16, true);
                Server server(context, c.seats, c.frames, c.steps, KVStorageFormat::FP16, 4, false, c.tier ? &tier : nullptr, c.drafts, uses_states);
                for (const auto &r : requests) ASSERT_NE(server.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                server.permits = true;
                server.finish();
                ASSERT_EQ(server.session.failure(), "");
                long outputs = 0;
                for (const auto &r : requests)
                {
                    EXPECT_EQ(server.heard.at(r.id).tokens, alone.at(r.id).tokens) << "request " << r.id;
                    EXPECT_EQ(server.heard.at(r.id).finish, alone.at(r.id).finish) << "request " << r.id;
                    outputs += static_cast<long>(server.heard.at(r.id).tokens.size());
                }
                const auto seen = server.model.seen(static_cast<cudaStream_t>(context.defaultStream()));
                EXPECT_EQ(seen.wrong, 0u) << "of " << seen.pairs << " hidden rows";
                EXPECT_GT(seen.pairs, 2000u);
                std::printf("%u drafts: %u rows for %ld outputs, %lu suspensions, %ld prompt tokens reused\n", c.drafts, seen.decoded, outputs,
                    static_cast<unsigned long>(server.session.occupancy().suspensions), server.cached);
                if (c.tier) { EXPECT_GT(server.session.occupancy().suspensions, 0u); }
                // Without recurrent state both draw the same token. Then only the end of a request can leave a draft unused.
                if (!uses_states) { EXPECT_LE(seen.decoded, outputs + static_cast<long>(requests.size()) * c.drafts); }
                server.session.end();
                EXPECT_EQ(server.device.freeFrames(), c.frames);
            }
        }
    });
}

TEST_F(Test__CUDAServingWindowDevice, EveryCodecServesRequestsTogether)
{
    onDevice([](IWorkerGPUContext &context) {
        std::map<std::vector<std::int32_t>, int> texts;
        for (const auto format : {KVStorageFormat::FP32, KVStorageFormat::BF16, KVStorageFormat::Q8_1, KVStorageFormat::TQ4, KVStorageFormat::TQ8})
        {
            std::mt19937 random(23);
            std::vector<ServingBatchRequest> requests;
            for (std::uint64_t id = 1; id <= 12; ++id) requests.push_back(randomRequest(id, random));
            std::string error;
            Server one(context, 1, 16, 32, format), many(context, 5, 60, 8, format);
            for (const auto &r : requests)
            {
                ASSERT_NE(one.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                ASSERT_NE(many.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
            }
            one.finish();
            many.finish();
            std::vector<std::int32_t> all;
            for (const auto &r : requests)
            {
                EXPECT_EQ(many.heard[r.id].tokens, one.heard[r.id].tokens) << KVStorageFormatName(format) << ", request " << r.id;
                all.insert(all.end(), one.heard[r.id].tokens.begin(), one.heard[r.id].tokens.end());
            }
            ++texts[all];
        }
        EXPECT_GT(texts.size(), 2u) << "the codecs seem not to be used";
    });
}

TEST_F(Test__CUDAServingWindowDevice, APromptThatStartsWithPagesOfAnotherOneGivesItsOwnTokens)
{
    onDevice([](IWorkerGPUContext &context) {
        std::mt19937 random(41);
        std::vector<std::vector<int>> common(4);
        for (auto &c : common) { c.resize(110); for (auto &t : c) t = random() % kVocabulary; }
        std::vector<ServingBatchRequest> requests;
        std::size_t prompts = 0;
        for (std::uint64_t id = 1; id <= 60; ++id)
        {
            auto r = randomRequest(id, random);
            const auto &c = common[random() % common.size()];
            r.prompt.resize(1 + random() % 20);
            r.prompt.insert(r.prompt.begin(), c.begin(), c.begin() + (id % 2 ? 20 + random() % 90 : 96));
            prompts += r.prompt.size();
            requests.push_back(r);
        }
        std::string error;
        for (const auto &checkpoints : {std::optional<std::uint32_t>{}, {8u}, {1u}, {0u}})
        {
        std::map<std::uint64_t, Heard> cold;
        for (const auto &r : requests)
        {
            if (r.id % 4) continue; // Every fourth one on a new server, which cannot know its prompt.
            Server one(context, 1, 16, 32, KVStorageFormat::FP16, checkpoints);
            ASSERT_NE(one.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
            one.finish();
            EXPECT_EQ(one.cached, 0);
            cold[r.id] = one.heard[r.id];
        }
        ASSERT_EQ(cold.size(), 15u);
        for (const auto &[seats, frames] : {std::pair{4u, 64u}, {6u, 34u}, {1u, 17u}})
        {
            Server server(context, seats, frames, 8, KVStorageFormat::FP16, checkpoints);
            for (const auto &r : requests)
            {
                ASSERT_NE(server.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                if (random() % 2) server.step();
            }
            server.finish();
            for (const auto &[id, want] : cold) EXPECT_EQ(server.heard[id].tokens, want.tokens) << "request " << id << ", " << frames << " pages";
            std::printf("%u seats, %u pages, %s: %ld of %zu prompt tokens from the index\n", seats, frames,
                checkpoints ? ("recurrent with " + std::to_string(*checkpoints) + " checkpoints").c_str() : "attention only", server.cached, prompts);
            if (!checkpoints || *checkpoints > 1) { EXPECT_GT(server.cached, 0); }
            if (checkpoints && !*checkpoints) { EXPECT_EQ(server.cached, 0) << "without a saved state nothing can be reused"; }
            server.session.end();
            EXPECT_EQ(server.device.freeFrames(), frames);
        }
        }
    });
}

TEST_F(Test__CUDAServingWindowDevice, PacedForcedAndCancelledRequestsDoNotDisturbOthers)
{
    onDevice([](IWorkerGPUContext &context) {
        std::mt19937 random(9);
        std::string error;
        auto quiet = randomRequest(1, random);
        quiet.max_new_tokens = 80;
        quiet.stop_tokens.clear();
        Server alone(context, 1, 16, 32);
        ASSERT_NE(alone.session.submit(quiet, error), ServingSubmissionOutcome::Refused);
        alone.finish();
        Server server(context, 3, 48, 4);
        ASSERT_NE(server.session.submit(quiet, error), ServingSubmissionOutcome::Refused);
        auto paced = randomRequest(2, random), gone = randomRequest(3, random);
        paced.paced = true; paced.max_new_tokens = 50; paced.stop_tokens.clear(); gone.max_new_tokens = 100; gone.stop_tokens.clear();
        ASSERT_NE(server.session.submit(paced, error), ServingSubmissionOutcome::Refused);
        ASSERT_NE(server.session.submit(gone, error), ServingSubmissionOutcome::Refused);
        for (int i = 0; i < 4; ++i) server.step();
        server.session.cancel(3);
        server.session.force(2, 111);
        server.session.force(2, 112);
        server.session.grant(2, 3);
        server.finish();
        EXPECT_EQ(server.heard[1].tokens, alone.heard[1].tokens);
        EXPECT_EQ(server.heard[3].finish, ServingFinishReason::Cancelled);
        ASSERT_EQ(server.heard[2].tokens.size(), 5u);
        EXPECT_EQ(server.heard[2].tokens[0], 111);
        EXPECT_EQ(server.heard[2].tokens[1], 112);
    });
}

/**
 * @test Prompts and suspended requests go to a lower tier and come back, and every request gives the tokens it gives alone.
 *
 * The pool is too small for all requests. The tier outlives the first session, as RAM and disk outlive a request or a server.
 */
TEST_F(Test__CUDAServingWindowDevice, PagesThatWentDownAndUpGiveTheSameTokens)
{
    onDevice([](IWorkerGPUContext &context) {
        // Without room for a saved state a request still takes its own state down and up.
        for (const auto &checkpoints : {std::optional<std::uint32_t>{}, {2u}, {0u}})
            for (const auto format : {KVStorageFormat::FP16, KVStorageFormat::TQ4})
            {
                const bool recurrent = checkpoints.has_value();
                if (recurrent && format != KVStorageFormat::FP16) continue;
                SCOPED_TRACE(std::string(recurrent ? "recurrent with " + std::to_string(*checkpoints) + " checkpoints, " : "attention only, ") + KVStorageFormatName(format));
                std::mt19937 random(83 + recurrent);
                std::vector<ServingBatchRequest> requests;
                for (std::uint64_t id = 1; id <= 40; ++id)
                {
                    requests.push_back(randomRequest(id, random));
                    // Repeated prompts, and prompts that go on where another one ends.
                    if (id % 3 == 0) requests.back().prompt = requests[random() % (id - 1)].prompt;
                    requests.back().paced = id % 2; // As a client of the server: it asks for output once its prompt is ready.
                    if (id % 6 == 0) for (int n = 1 + random() % 30; n; --n) requests.back().prompt.push_back(random() % kVocabulary);
                }
                std::map<std::uint64_t, Heard> alone;
                for (const auto &r : requests)
                {
                    Server server(context, 1, 16, 8, format, checkpoints);
                    std::string error;
                    ASSERT_NE(server.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                    server.permits = true;
                    server.finish();
                    alone.merge(server.heard);
                }
                MemoryTier tier(16, recurrent);
                for (int start = 0; start < 2; ++start)
                {
                    Server server(context, 5, 22, 6, format, checkpoints, false, &tier);
                    std::string error;
                    for (const auto &r : requests) ASSERT_NE(server.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                    server.permits = true;
                    server.finish();
                    ASSERT_EQ(server.session.failure(), "");
                    for (const auto &r : requests)
                    {
                        EXPECT_EQ(server.heard.at(r.id).tokens, alone.at(r.id).tokens) << "request " << r.id << " start " << start;
                        EXPECT_EQ(server.heard.at(r.id).finish, alone.at(r.id).finish) << "request " << r.id << " start " << start;
                    }
                    EXPECT_GT(server.session.occupancy().suspensions, 0u) << "the pool was meant to be too small";
                    std::printf("start %d: %lu suspensions, %u rows down, %u stagings, %u whole and %u partial prompts from the tier\n", start,
                        static_cast<unsigned long>(server.session.occupancy().suspensions), tier.written, tier.readings, tier.whole, tier.parts);
                }
                if (!recurrent || *checkpoints) { EXPECT_GT(tier.parts, 0u); }
                EXPECT_GT(tier.whole, 0u);
            }
    });
}

/**
 * @test The same with the prefix cache of the CPU pool below the device: RAM that is too small for all prompts, a disk,
 * and a second server that finds there what the first one has written.
 */
TEST_F(Test__CUDAServingWindowDevice, RamAndDiskGiveTheSameTokens)
{
    onDevice([](IWorkerGPUContext &context) {
        using Case = std::pair<std::optional<std::uint32_t>, KVStorageFormat>;
        for (const auto &[checkpoints, format] : {Case{std::nullopt, KVStorageFormat::FP16}, Case{std::nullopt, KVStorageFormat::FP32}, Case{std::nullopt, KVStorageFormat::Q8_1},
                 Case{std::nullopt, KVStorageFormat::TQ4}, Case{2u, KVStorageFormat::FP16}, Case{0u, KVStorageFormat::FP16}})
        {
            const bool recurrent = checkpoints.has_value();
            SCOPED_TRACE(std::string(recurrent ? "recurrent with " + std::to_string(*checkpoints) + " checkpoints, " : "attention only, ") + KVStorageFormatName(format));
            std::mt19937 random(131 + recurrent);
            std::vector<ServingBatchRequest> requests;
            for (std::uint64_t id = 1; id <= 60; ++id)
            {
                requests.push_back(randomRequest(id, random));
                if (id % 2 == 0) requests.back().prompt = requests[random() % (id - 1)].prompt;
                requests.back().paced = id % 4 != 0;
                if (id % 6 == 0) for (int n = 1 + random() % 30; n; --n) requests.back().prompt.push_back(random() % kVocabulary);
            }
            std::map<std::uint64_t, Heard> alone;
            for (const auto &r : requests)
            {
                Server server(context, 1, 16, 8, format, checkpoints);
                std::string error;
                ASSERT_NE(server.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                server.permits = true;
                server.finish();
                alone.merge(server.heard);
            }
            const auto directory = std::filesystem::temp_directory_path() / ("llaminar-gpu-tier-" + std::to_string(::getpid()));
            std::filesystem::remove_all(directory);
            for (int start = 0; start < 2; ++start)
            {
                auto shape = Server::recording(geometryOf(5, 22, format), false, true);
                if (recurrent) shape.state_bytes = 2 * sizeof(float) * (4 * 16 * 16 + 3 * (2 * 2 * 16 + 64));
                PooledTier lower(shape, shape.pages, format, 48, directory.string());
                Server server(context, 5, 22, 6, format, checkpoints, false, lower.tier.get());
                std::string error;
                for (const auto &r : requests) ASSERT_NE(server.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
                server.permits = true;
                server.finish();
                ASSERT_EQ(server.session.failure(), "");
                for (const auto &r : requests) EXPECT_EQ(server.heard.at(r.id).tokens, alone.at(r.id).tokens) << "request " << r.id << " start " << start;
                std::printf("%s start %d: %lu suspensions, tokens from the device %ld, ram %ld, disk %ld\n", recurrent ? "recurrent" : "attention", start,
                    static_cast<unsigned long>(server.session.occupancy().suspensions), server.from["device"], server.from["ram"], server.from["disk"]);
                EXPECT_GT(server.from["ram"] + server.from["disk"], 0);
                if (start) EXPECT_GT(server.from["disk"], 0) << "the second server finds the prompts of the first";
            }
            std::filesystem::remove_all(directory);
        }
    });
}

TEST_F(Test__CUDAServingWindowDevice, RecordedLogitsAreThoseBehindEachOutput)
{
    onDevice([](IWorkerGPUContext &context) {
        std::mt19937 random(5);
        std::vector<ServingBatchRequest> requests;
        for (std::uint64_t id = 1; id <= 6; ++id)
        {
            requests.push_back(randomRequest(id, random));
            auto &r = requests.back();
            r.sampling = {};
            r.sampling.temperature = 0.0f;
            r.stop_tokens.clear();
            r.record_logits = r.record_logit_digests = true;
        }
        std::map<std::uint64_t, Heard> alone, together;
        std::map<std::uint64_t, std::vector<float>> want, got;
        const auto run = [&](const std::vector<ServingBatchRequest> &some, std::map<std::uint64_t, Heard> &heard, std::map<std::uint64_t, std::vector<float>> &logits) {
            Server server(context, 4, 4 * 16, 8, KVStorageFormat::FP16, {}, true);
            std::string error;
            for (const auto &r : some) ASSERT_NE(server.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
            server.finish();
            heard.merge(server.heard);
            logits.merge(server.logits);
        };
        for (const auto &r : requests) run({r}, alone, want);
        run(requests, together, got);
        for (const auto &r : requests)
        {
            SCOPED_TRACE("request " + std::to_string(r.id));
            const auto &tokens = alone.at(r.id).tokens;
            ASSERT_EQ(want.at(r.id).size(), tokens.size() * kVocabulary);
            for (std::size_t i = 0; i < tokens.size(); ++i)
            {
                const auto *row = &want.at(r.id)[i * kVocabulary];
                ASSERT_EQ(std::max_element(row, row + kVocabulary) - row, tokens[i]) << "output " << i;
            }
            EXPECT_EQ(together.at(r.id).tokens, tokens);
            ASSERT_EQ(got.at(r.id).size(), want.at(r.id).size());
            EXPECT_EQ(std::memcmp(got.at(r.id).data(), want.at(r.id).data(), want.at(r.id).size() * sizeof(float)), 0);
        }
    });
}

TEST_F(Test__CUDAServingWindowDevice, AWindowIsOneGraphWithinTheLimit)
{
    onDevice([](IWorkerGPUContext &context) {
        Server small(context, 1, 16, 8), large(context, 8, 64, 8);
        EXPECT_EQ(small.model.bodies, 6) << "one request, and pieces of 2 to 32 rows";
        EXPECT_EQ(large.model.bodies, 13);
        // The bodies are alternatives: more seats add bodies, but no kernels to a step.
        EXPECT_EQ(small.device.kernels(), large.device.kernels());
        std::printf("kernels of a window around a body of %d: %zu\n", kLayers * 4 + 2, large.device.kernels());
    });
}

TEST_F(Test__CUDAServingWindowDevice, WhatCannotWorkIsRefusedWithItsReason)
{
    onDevice([](IWorkerGPUContext &context) {
        ToyModel model(context);
        const auto refused = [&](auto change, const std::string &why) {
            auto g = geometryOf(2, 32);
            change(g);
            try
            {
                CUDAServingWindowDevice device(g, context, admit(g.frameBytes() + 256, g.controlBytes()), codecs(), model, nullptr);
                ADD_FAILURE() << why;
            }
            catch (const std::exception &e) { EXPECT_NE(std::string(e.what()).find(why), std::string::npos) << e.what(); }
        };
        refused([](auto &g) { g.page_rows = 24; }, "power of two");
        refused([](auto &g) { g.page_rows = 48; }, "power of two");
        refused([](auto &g) { g.frames = 15; }, "one full request needs 16");
        refused([](auto &g) { g.most_chunk_rows = 48; }, "power of two");
        refused([](auto &g) { g.seats = 65; }, "1 to 64");
        refused([&](auto &) { model.skip_attention = true; }, "attention of a layer");
        Server server(context, 1, 16, 4);
        std::string error;
        ServingBatchRequest r;
        r.id = 1; r.prompt = {kVocabulary}; r.max_new_tokens = 1;
        EXPECT_EQ(server.session.submit(r, error), ServingSubmissionOutcome::Refused);
        EXPECT_NE(error.find("vocabulary"), std::string::npos) << error;
        r.prompt = {1};
        r.record_logit_digests = true;
        EXPECT_EQ(server.session.submit(r, error), ServingSubmissionOutcome::Refused);
        EXPECT_NE(error.find("does not record logits"), std::string::npos) << error;
        r.record_logit_digests = false;
        r.sampling.dry_multiplier = 1.0f;
        r.sampling.dry_breaker_tokens.assign(serving_penalty::kMaxBreakers + 1, {5});
        EXPECT_EQ(server.session.submit(r, error), ServingSubmissionOutcome::Refused);
        EXPECT_NE(error.find("breakers"), std::string::npos) << error;
    });
}

TEST_F(Test__CUDAServingWindowDevice, StartupCalibrationProducesValidLedgerAndCleanSession)
{
    onDevice([](IWorkerGPUContext &context) {
        std::mt19937 random(313);
        std::vector<ServingBatchRequest> requests;
        for (std::uint64_t id = 1; id <= 8; ++id) requests.push_back(randomRequest(id, random));
        std::string error;

        std::map<std::uint64_t, Heard> baseline;
        {
            Server ref(context, 4, 64, 8, KVStorageFormat::FP16, 4, false, nullptr, 3, true);
            for (const auto &r : requests) ASSERT_NE(ref.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
            ref.finish();
            ASSERT_EQ(ref.session.failure(), "");
            baseline = ref.heard;
        }

        Server calibrated(context, 4, 64, 8, KVStorageFormat::FP16, 4, false, nullptr, 3, true);
        const auto ledger = calibrated.device.calibrateStepCostLedger();
        EXPECT_TRUE(ledger.valid());
        EXPECT_GT(ledger.target_base_us, 0u);
        EXPECT_GT(ledger.target_row_us, 0u);
        EXPECT_GT(ledger.draft_start_us + ledger.draft_per_us, 0u);
        EXPECT_EQ(calibrated.device.geometry().cost_target_base_us, ledger.target_base_us);
        EXPECT_EQ(calibrated.device.geometry().cost_target_row_us, ledger.target_row_us);
        EXPECT_EQ(calibrated.device.geometry().cost_draft_start_us, ledger.draft_start_us);
        EXPECT_EQ(calibrated.device.geometry().cost_draft_per_us, ledger.draft_per_us);
        EXPECT_EQ(calibrated.device.geometry().cost_target_knee_rows, ledger.target_knee_rows);
        EXPECT_EQ(calibrated.device.geometry().cost_target_row_hi_us, ledger.target_row_hi_us);
        EXPECT_EQ(calibrated.device.freeFrames(), 64u) << "calibration must leave every page frame free";

        for (const auto &r : requests) ASSERT_NE(calibrated.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
        calibrated.finish();
        ASSERT_EQ(calibrated.session.failure(), "");
        for (const auto &r : requests)
        {
            EXPECT_EQ(calibrated.heard.at(r.id).tokens, baseline.at(r.id).tokens) << "request " << r.id;
            EXPECT_EQ(calibrated.heard.at(r.id).finish, baseline.at(r.id).finish) << "request " << r.id;
        }
        calibrated.session.end();
        EXPECT_EQ(calibrated.device.freeFrames(), 64u);
    });
}

/** @test Counted decode bodies collapse 4..12 row bodies into one device-counted graph with bit-identical tokens & logits (Issue #163 Stage 2). */
TEST_F(Test__CUDAServingWindowDevice, CountedDecodeBodiesMatchExactBodiesBitwise)
{
    onDevice([](IWorkerGPUContext &context) {
        std::mt19937 random(919);
        std::vector<ServingBatchRequest> requests;
        for (std::uint64_t id = 1; id <= 24; ++id)
        {
            auto r = randomRequest(id, random);
            r.record_logit_digests = true;
            requests.push_back(std::move(r));
        }
        std::string error;

        Server exact(context, 12, 192, 8, KVStorageFormat::FP16, {}, true, nullptr, 0, false, kLayers, 0u);
        Server counted(context, 12, 192, 8, KVStorageFormat::FP16, {}, true, nullptr, 0, false, kLayers, 4u);
        EXPECT_EQ(exact.model.bodies, 12 + 5);
        EXPECT_EQ(counted.model.bodies, 4 + 5) << "rows 4..12 must collapse into one counted decode body";

        for (const auto &r : requests)
        {
            ASSERT_NE(exact.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
            ASSERT_NE(counted.session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
        }
        exact.finish();
        counted.finish();
        ASSERT_EQ(exact.session.failure(), "");
        ASSERT_EQ(counted.session.failure(), "");

        for (const auto &r : requests)
        {
            SCOPED_TRACE("request " + std::to_string(r.id));
            EXPECT_EQ(counted.heard.at(r.id).tokens, exact.heard.at(r.id).tokens);
            EXPECT_EQ(counted.heard.at(r.id).finish, exact.heard.at(r.id).finish);
            ASSERT_EQ(counted.logits.at(r.id).size(), exact.logits.at(r.id).size());
            EXPECT_EQ(std::memcmp(counted.logits.at(r.id).data(), exact.logits.at(r.id).data(),
                exact.logits.at(r.id).size() * sizeof(float)), 0);
        }
        exact.session.end();
        counted.session.end();
        EXPECT_EQ(counted.device.freeFrames(), 192u);
    });
}
} // namespace
