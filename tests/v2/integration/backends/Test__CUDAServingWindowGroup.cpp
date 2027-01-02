/**
 * @file Test__CUDAServingWindowGroup.cpp
 * @brief One serving session over the windows of two CUDA cards.
 *
 * The model is the toy of the tests for one card, and each of its layers ends with a sum over the cards. Everything else is
 * production code. A request must give the tokens and logits that it gives alone, the cards must hold the same pages, and
 * whatever differs on one card must end the session before a client hears of it.
 */
#include "CUDAServingToySession.h"
#include "backends/BackendManager.h"
#include "backends/GPUDeviceContextPool.h"
#include "collective/ILocalTPContext.h"
#include "execution/serving/CUDAServingWindowGroup.h"
#include "planning/CollectiveMemoryEstimator.h"
#include "planning/PhysicalMemoryAuthority.h"

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstring>
#include <functional>
#include <iostream>
#include <optional>
#include <set>

namespace
{
using namespace llaminar2;
using namespace serving_toy_model;
constexpr int kCards = 2;

void onCard(int card, const std::function<void()> &work) { GPUDeviceContextPool::instance().getNvidiaContext(card).submitAndWait(work); }

/** @brief The exchange between both cards, one for the process. After an abort it is of no use any more. */
struct Exchange
{
    std::unique_ptr<ILocalTPContext> tp;
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    Exchange()
    {
        ensureNvidiaFactoryRegistered();
        tp = createLocalTPContext({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)}, {}, CollectiveBackendType::NCCL, RankOrderedQuotePolicy::MeasuredDomain);
        if (!tp) throw std::runtime_error("no exchange between the cards");
        const auto bom = CollectiveMemoryEstimator::localTP(64, 4096, CollectiveBackendType::NCCL);
        PhysicalMemoryPlanBuilder plan;
        std::size_t host = 0;
        for (int card = 0; card < kCards; ++card)
        {
            std::size_t bytes = bom.perDeviceBytes() + CollectiveMemoryEstimator::nativePipelineBoundaryBytes(CollectiveBackendType::NCCL);
            for (const auto &item : tp->rankOrderedResources())
                if (item.device == DeviceId::cuda(card)) { bytes += item.device_bytes; host += item.hostBytes(); }
            plan.add({0, DeviceId::cuda(card), bytes, bytes}, PhysicalMemoryOwner::LocalCollective, bytes);
        }
        if (host) plan.add({0, DeviceId::cpu(), host, host}, PhysicalMemoryOwner::LocalCollective, host);
        authority = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
        if (!tp->reserveCollectiveResources(bom.backend_payload_capacity_bytes, bom.fp16_scratch_elements, authority)) throw std::runtime_error("the exchange got no memory");
    }
    static Exchange &get() { static auto *one = new Exchange; return *one; }
};

struct Setup
{
    std::uint32_t seats = 4, frames = 64, steps = 8, drafts = 0;
    std::optional<std::uint32_t> checkpoints{};
    bool logits = false;
    IServingLowerTier *tier = nullptr;
    std::chrono::milliseconds limit{10000};
    int layers = kLayers; ///< With drafts the last one belongs to the predictor.
    bool hosted = false;  ///< The host launches every body, as with experts on CPUs.
};
/** @brief Stands for the ranks with CPU experts: checks the order of the calls, and can refuse each of them after the others heard of it. */
struct RecordedSteps final : IServingHostSteps
{
    int windows = 0, bodies = 0, aborts = 0, refused_body = 0;
    bool in_window = false, in_body = false, refuses_open = false, refuses_close = false;
    int after_idle = 0, decode_rows = 0;
    bool open(bool idle, std::string &error) override
    {
        EXPECT_FALSE(in_window);
        ++windows;
        after_idle += idle;
        in_window = true;
        if (refuses_open) error = "no window";
        return !refuses_open;
    }
    bool begin(std::string &error) override
    {
        EXPECT_TRUE(in_window && !in_body);
        if (++bodies == refused_body) { error = "no placement"; return false; }
        return in_body = true;
    }
    bool end(std::uint32_t rows, std::string &) override { EXPECT_TRUE(in_body); in_body = false; decode_rows += rows; return true; }
    bool close(std::string &error) override
    {
        EXPECT_TRUE(in_window && !in_body);
        if (refuses_close) { error = "no end"; return false; }
        in_window = false;
        return true;
    }
    void abort() noexcept override { ++aborts; in_window = in_body = false; }
};
/** @brief A session on both cards. */
struct Server
{
    struct Card
    {
        std::unique_ptr<ToyModel> model;
        std::shared_ptr<PhysicalMemoryAuthority> memory;
        std::unique_ptr<GPUServingRecurrentStateBank> bank;
        std::uint32_t *trouble = nullptr;
    };
    std::array<Card, kCards> cards;
    GPUServingGeometry geometry;
    std::unique_ptr<CUDAServingWindowGroup> group;
    std::unique_ptr<GPUServingSession> session;
    std::map<std::uint64_t, Heard> heard;
    std::map<std::uint64_t, std::vector<float>> logits;
    std::string error;
    bool permits = false;
    long cached = 0;
    RecordedSteps steps;

    explicit Server(const Setup &s)
    {
        geometry = geometryOf(s.seats, s.frames, KVStorageFormat::FP16, s.drafts, s.layers);
        geometry.cards = kCards;
        geometry.records_logits = s.logits;
        geometry.cpu_experts = s.hosted;
        if (s.tier) { geometry.staging_pages = 3; geometry.away_pages = 200; }
        const auto config = hybrid();
        const GPUServingRecurrentStateBank::Drafts drafts{static_cast<int>(geometry.hidden_width), geometry.most_drafts ? static_cast<int>(geometry.mostRows()) : 0};
        std::size_t states = 0, images = 0;
        if (s.checkpoints)
        {
            states = GPUServingRecurrentStateBank::physicalBytes(config, static_cast<int>(s.seats), drafts);
            geometry.state_bytes = 2 * sizeof(float) * (4 * 16 * 16 + 3 * (2 * 2 * 16 + 64)) + geometry.hidden_width * sizeof(float);
            geometry.state_spans = static_cast<std::uint32_t>(GPUServingRecurrentStateBank::spanCount(config, drafts));
            geometry.checkpoints = *s.checkpoints;
            images = (geometry.checkpointBytes() + 255) / 256 * 256;
        }
        std::vector<CUDAServingWindowGroup::Card> parts(kCards);
        for (int i = 0; i < kCards; ++i)
        {
            auto &c = cards[i];
            auto &context = GPUDeviceContextPool::instance().getNvidiaContext(i);
            const auto device = DeviceId::cuda(i);
            const std::size_t all = geometry.frameBytes() + geometry.controlBytes() + states + images + geometry.stagingBytes();
            PhysicalMemoryBOMBuilder gpu({.world_rank = 0, .device = device, .total_bytes = all, .admission_available_bytes = all});
            gpu.add(PhysicalMemoryOwner::KVCache, geometry.frameBytes());
            gpu.add(PhysicalMemoryOwner::SequenceMetadata, geometry.controlBytes());
            if (states) gpu.add(PhysicalMemoryOwner::RecurrentLiveState, states);
            if (images) gpu.add(PhysicalMemoryOwner::RecurrentCheckpointState, images);
            if (s.tier) gpu.add(PhysicalMemoryOwner::PrefixArchiveStaging, geometry.stagingBytes());
            PhysicalMemoryPlanBuilder plan;
            c.memory = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(plan.add(gpu.build()).build()), 0);
            if (!Exchange::get().tp->exportPeerPushBinding(i, parts[i].exchange)) throw std::runtime_error("no direct access between the cards");
            onCard(i, [&] {
                c.model = std::make_unique<ToyModel>(context);
                if (cudaMalloc(&c.trouble, sizeof(*c.trouble)) != cudaSuccess || cudaMemset(c.trouble, 0, sizeof(*c.trouble)) != cudaSuccess) throw std::runtime_error("no memory for a word of the test");
                c.model->cards = parts[i].exchange;
                c.model->trouble = c.trouble;
                c.model->hosted = s.hosted;
                if (s.checkpoints) c.bank = std::make_unique<GPUServingRecurrentStateBank>(config, static_cast<int>(s.seats), device, context.defaultStream(), c.memory, drafts);
                c.model->bank = c.bank.get();
            });
            parts[i].context = &context;
            parts[i].authority = c.memory;
            parts[i].source = c.model.get();
            parts[i].recurrent = c.bank.get();
        }
        group = std::make_unique<CUDAServingWindowGroup>(geometry, std::move(parts), codecs(),
            CUDAServingWindowGroup::Limits{.abort = [] { return Exchange::get().tp->signalNativeCompletionAbort(); }, .window = s.limit});
        if (group->bindHostSteps(&steps) != s.hosted) throw std::logic_error("the group does not know whether its bodies need the host");
        session = std::make_unique<GPUServingSession>(*group, 100, s.steps, s.tier);
    }
    ~Server()
    {
        session.reset();
        group.reset();
        for (int i = 0; i < kCards; ++i) onCard(i, [&] { cards[i].model.reset(); cards[i].bank.reset(); cudaFree(cards[i].trouble); });
    }
    void makeTrouble(int card, std::uint32_t what)
    {
        onCard(card, [&] { ASSERT_EQ(cudaMemcpy(cards[card].trouble, &what, sizeof(what), cudaMemcpyHostToDevice), cudaSuccess); });
    }
    void submit(const ServingBatchRequest &r)
    {
        std::string why;
        if (session->submit(r, why) == ServingSubmissionOutcome::Refused) throw std::runtime_error(why);
    }
    void step()
    {
        for (auto &e : session->step())
        {
            auto &h = heard[e.id];
            h.tokens.insert(h.tokens.end(), e.tokens.begin(), e.tokens.end());
            h.finish = e.finish;
            logits[e.id].insert(logits[e.id].end(), e.logits.begin(), e.logits.end());
            if (e.finished()) cached += e.cached_prompt_tokens;
            if (e.prompt_ready_at && !e.finished() && permits) session->grant(e.id, 1 + static_cast<int>(e.id % 5));
            if (e.finish == ServingFinishReason::Error) error = e.error;
        }
    }
    /** @brief Run until all requests have ended. Windows that move no request for a long time are a failure, not a reason to wait. */
    void finish()
    {
        std::size_t known = 0;
        for (int idle = 0; session->hasRunnableWork(); ++idle)
        {
            step();
            std::size_t now = 0;
            for (const auto &[id, h] : heard) now += 1 + h.tokens.size() + (h.finish != ServingFinishReason::None);
            if (std::exchange(known, now) != now) idle = 0;
            if (idle < 1000) continue;
            std::string open;
            for (const auto &[id, h] : heard) if (h.finish == ServingFinishReason::None) open += " " + std::to_string(id) + ":" + std::to_string(h.tokens.size());
            throw std::runtime_error("1000 windows moved no request; open (request:tokens):" + open);
        }
    }
    std::uint32_t freeFrames(int card) { std::uint32_t n = 0; onCard(card, [&] { n = group->card(card).freeFrames(); }); return n; }
};
std::vector<ServingBatchRequest> traffic(int count, unsigned seed)
{
    std::mt19937 random(seed);
    std::vector<ServingBatchRequest> requests;
    for (int id = 1; id <= count; ++id) requests.push_back(randomRequest(id, random));
    return requests;
}
/** @brief Greedy requests that run for many windows. */
std::vector<ServingBatchRequest> longTraffic(int count)
{
    auto requests = traffic(count, 11);
    for (auto &r : requests) { r.max_new_tokens = 90; r.stop_tokens.clear(); r.sampling = {}; r.sampling.temperature = 0.0f; }
    return requests;
}
} // namespace

TEST(CUDAServingWindowGroup, EveryRequestGivesWhatItGivesAlone)
{
    auto requests = traffic(40, 7);
    for (auto &r : requests) r.record_logits = true;
    std::map<std::uint64_t, Heard> alone;
    std::map<std::uint64_t, std::vector<float>> logits;
    {
        Server one({.seats = 1, .frames = 16, .steps = 1, .logits = true});
        for (const auto &r : requests) { one.submit(r); one.finish(); }
        ASSERT_EQ(one.error, "");
        alone = one.heard;
        logits = one.logits;
    }
    std::size_t distinct = 0;
    for (const auto &[id, h] : alone) { std::set<std::int32_t> seen(h.tokens.begin(), h.tokens.end()); distinct += seen.size() > 5; }
    EXPECT_GT(distinct, 12u) << "the toy model repeats itself, so it proves nothing";
    std::mt19937 random(5);
    for (const auto &[seats, frames, steps] : {std::tuple{4u, 64u, 8u}, {8u, 40u, 32u}, {3u, 20u, 1u}})
    {
        Server server({.seats = seats, .frames = frames, .steps = steps, .logits = true});
        for (const auto &r : requests) { server.submit(r); if (random() % 3 == 0) server.step(); }
        server.finish();
        ASSERT_EQ(server.error, "");
        for (const auto &r : requests)
        {
            EXPECT_EQ(server.heard[r.id].tokens, alone[r.id].tokens) << "request " << r.id << " with " << seats << " seats";
            EXPECT_EQ(server.heard[r.id].finish, alone[r.id].finish);
            const auto &a = server.logits[r.id], &b = logits[r.id];
            ASSERT_EQ(a.size(), b.size());
            EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0) << "logits of request " << r.id;
        }
        server.session->end();
        for (int i = 0; i < kCards; ++i) EXPECT_EQ(server.freeFrames(i), frames) << "pages stayed behind on card " << i;
        EXPECT_LE(server.group->card(0).kernels(), 1024u);
    }
}

TEST(CUDAServingWindowGroup, SharedPrefixesAndDraftsGiveTheSame)
{
    std::mt19937 random(41);
    std::vector<std::vector<int>> common(4);
    for (auto &c : common) { c.resize(110); for (auto &t : c) t = random() % kVocabulary; }
    auto requests = traffic(40, 41);
    for (auto &r : requests)
    {
        const auto &c = common[random() % common.size()];
        r.prompt.resize(1 + random() % 20);
        r.prompt.insert(r.prompt.begin(), c.begin(), c.begin() + 20 + random() % 90);
    }
    for (const auto &[checkpoints, drafts] : {std::pair{std::optional<std::uint32_t>{}, 0u}, {8u, 0u}, {8u, 3u}})
    {
        std::map<std::uint64_t, Heard> cold;
        {
            Server one({.seats = 1, .frames = 16, .steps = 32, .checkpoints = checkpoints ? std::optional<std::uint32_t>(0) : std::nullopt, .layers = drafts ? kLayers - 1 : kLayers});
            for (const auto &r : requests) { one.submit(r); one.finish(); }
            ASSERT_EQ(one.error, "");
            cold = one.heard;
        }
        Server server({.seats = 5, .frames = 50, .drafts = drafts, .checkpoints = checkpoints});
        for (const auto &r : requests) { server.submit(r); if (random() % 2) server.step(); }
        server.finish();
        ASSERT_EQ(server.error, "");
        for (const auto &r : requests) EXPECT_EQ(server.heard[r.id].tokens, cold[r.id].tokens) << "request " << r.id << ", " << drafts << " drafts";
        EXPECT_GT(server.cached, 0);
    }
}

TEST(CUDAServingWindowGroup, SuspendedRequestsGiveTheSame)
{
    // Without room for a saved state a request still takes its own state down and up.
    for (const auto &checkpoints : {std::optional<std::uint32_t>{}, {2u}, {0u}})
    {
        const bool recurrent = checkpoints.has_value();
        SCOPED_TRACE(recurrent ? std::to_string(*checkpoints) + " checkpoints" : "attention only");
        std::mt19937 random(83 + recurrent);
        auto requests = traffic(40, 83 + recurrent);
        for (auto &r : requests)
        {
            if (r.id % 3 == 0) r.prompt = requests[random() % (r.id - 1)].prompt;
            r.paced = r.id % 2;
            if (r.id % 6 == 0) for (int n = 1 + random() % 30; n; --n) r.prompt.push_back(random() % kVocabulary);
        }
        std::map<std::uint64_t, Heard> alone;
        {
            Server one({.seats = 1, .frames = 16, .checkpoints = checkpoints});
            one.permits = true;
            for (const auto &r : requests) { one.submit(r); one.finish(); }
            ASSERT_EQ(one.error, "");
            alone = one.heard;
        }
        MemoryTier tier(16, recurrent);
        for (int start = 0; start < 2; ++start)
        {
            Server server({.seats = 5, .frames = 22, .steps = 6, .checkpoints = checkpoints, .tier = &tier});
            server.permits = true;
            for (const auto &r : requests) server.submit(r);
            server.finish();
            ASSERT_EQ(server.error, "");
            for (const auto &r : requests)
            {
                EXPECT_EQ(server.heard[r.id].tokens, alone[r.id].tokens) << "request " << r.id << " start " << start;
                EXPECT_EQ(server.heard[r.id].finish, alone[r.id].finish);
            }
            EXPECT_GT(server.session->occupancy().suspensions, 0u) << "the pool was meant to be too small";
        }
        if (!recurrent || *checkpoints) { EXPECT_GT(tier.parts, 0u); }
        EXPECT_GT(tier.whole, 0u);
    }
}

TEST(CUDAServingWindowGroup, ADifferenceEndsTheSessionBeforeAClientHearsOfIt)
{
    const char *names[]{"a token", "a sampled token", "a logit of the last output"};
    for (int kind = 0; kind < 3; ++kind)
        for (int card = 0; card < kCards; ++card)
        {
            SCOPED_TRACE(std::string(names[kind]) + ", card " + std::to_string(card));
            Server server({.seats = 3, .frames = 60, .steps = kind == 2 ? 1u : 6u, .logits = kind == 2});
            const auto requests = longTraffic(3);
            for (const auto &r : requests) server.submit(r);
            for (int i = 0; i < 6; ++i) server.step(); // All prompts are done.
            ASSERT_EQ(server.error, "");
            std::map<std::uint64_t, std::size_t> before;
            for (const auto &[id, h] : server.heard) before[id] = h.tokens.size();
            if (kind == 0)
                onCard(card, [&] {
                    const std::int32_t wrong[]{1};
                    std::string error;
                    // The token that the first request feeds next, on one card only.
                    ASSERT_TRUE(server.group->card(card).writeTokens(0, static_cast<std::uint32_t>(requests[0].prompt.size() + before[1] - 1), wrong, error)) << error;
                });
            else server.makeTrouble(card, 1);
            const auto start = std::chrono::steady_clock::now();
            server.step();
            EXPECT_NE(server.error, "");
            EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2)) << "a card has waited for the other";
            for (const auto &[id, n] : before) EXPECT_EQ(server.heard[id].tokens.size(), n) << "tokens of a bad window reached a client";
            std::cout << names[kind] << " on card " << card << ": " << server.error << std::endl;
            ServingWindowResult result;
            std::string error;
            EXPECT_FALSE(server.group->run({}, 1, result, error)) << "a sealed session started a window";
        }
}

/** @test With one step in every window and too few pages for all seats, every request still ends, with the tokens of ample pages. */
TEST(CUDAServingWindowGroup, WindowsOfOneStepEndUnderPagePressure)
{
    const auto requests = traffic(40, 7);
    Server ample({.seats = 5, .frames = 80});
    for (const auto &r : requests) ample.submit(r);
    ample.finish();
    ASSERT_EQ(ample.error, "");
    for (const bool hosted : {false, true})
        for (const auto steps : {6u, 1u})
        {
            SCOPED_TRACE(std::string(hosted ? "host" : "loop") + ", steps " + std::to_string(steps));
            MemoryTier tier(16, false);
            Server server({.seats = 5, .frames = 22, .steps = steps, .tier = &tier, .hosted = hosted});
            for (const auto &r : requests) server.submit(r);
            EXPECT_NO_THROW(server.finish());
            EXPECT_EQ(server.error, "");
            for (const auto &r : requests) EXPECT_EQ(server.heard[r.id].tokens, ample.heard[r.id].tokens) << "request " << r.id;
        }
}

/** @test Turns that the host launches give the bytes of the captured loop, also for rows from a lower tier, and call the other ranks once for each body. */
TEST(CUDAServingWindowGroup, TurnsOfTheHostGiveWhatTheLoopGives)
{
    auto requests = traffic(40, 7);
    for (auto &r : requests) { r.record_logits = true; if (r.id % 4 == 0) r.prompt = requests[r.id / 4].prompt; }
    for (const bool recurrent : {false, true})
    {
        const auto checkpoints = recurrent ? std::optional<std::uint32_t>(2) : std::nullopt;
        Server loop({.seats = 5, .frames = 64, .checkpoints = checkpoints, .logits = true});
        for (const auto &r : requests) loop.submit(r);
        loop.finish();
        ASSERT_EQ(loop.error, "");
        EXPECT_EQ(loop.steps.windows, 0) << "a loop on the device needs no host";
        for (const auto steps : {1u, 8u})
        {
            SCOPED_TRACE(std::to_string(steps) + " steps in a window" + (recurrent ? ", recurrent" : ""));
            MemoryTier tier(16, recurrent);
            Server server({.seats = 5, .frames = 22, .steps = steps, .checkpoints = checkpoints, .logits = true, .tier = &tier, .hosted = true});
            std::size_t tokens = 0;
            for (int round = 0; round < 2; ++round) // The second time the prompts are in the tier.
            {
                server.heard.clear();
                server.logits.clear();
                for (const auto &r : requests) server.submit(r);
                server.finish();
                ASSERT_EQ(server.error, "");
                for (const auto &r : requests)
                {
                    EXPECT_EQ(server.heard[r.id].tokens, loop.heard[r.id].tokens) << "request " << r.id;
                    EXPECT_EQ(server.heard[r.id].finish, loop.heard[r.id].finish);
                    const auto &a = server.logits[r.id], &b = loop.logits[r.id];
                    ASSERT_EQ(a.size(), b.size());
                    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)), 0) << "logits of request " << r.id;
                    tokens += server.heard[r.id].tokens.size();
                }
            }
            EXPECT_GT(tier.readings, 0u);
            EXPECT_FALSE(server.steps.in_window);
            EXPECT_EQ(server.steps.aborts, 0);
            // Every token but the first one of a request comes from a decode row, and the session paused only between the two rounds.
            EXPECT_EQ(server.steps.decode_rows + 2 * requests.size(), tokens);
            EXPECT_EQ(server.steps.after_idle, 2);
            for (const auto &card : server.cards) EXPECT_EQ(card.model->launches, server.steps.bodies) << "a copy of staged rows is no work for the host";
            // An idle session and one that only gives its seats back leave the other ranks alone.
            const int windows = server.steps.windows;
            server.step();
            server.session->end();
            EXPECT_EQ(server.steps.windows, windows);
            for (int i = 0; i < kCards; ++i) EXPECT_EQ(server.freeFrames(i), 22u);
        }
    }
}

/** @test The other ranks refuse a body: nobody waits, they hear of the end once, and no client gets a token of that window. */
TEST(CUDAServingWindowGroup, ARefusedBodyOfTheHostEndsTheSession)
{
    Server server({.seats = 3, .frames = 60, .steps = 6, .hosted = true});
    for (const auto &r : longTraffic(3)) server.submit(r);
    for (int i = 0; i < 6; ++i) server.step();
    ASSERT_EQ(server.error, "");
    std::map<std::uint64_t, std::size_t> before;
    for (const auto &[id, h] : server.heard) before[id] = h.tokens.size();
    server.steps.refused_body = server.steps.bodies + 2; // The window is open then.
    server.step();
    EXPECT_NE(server.error.find("no placement"), std::string::npos) << server.error;
    EXPECT_EQ(server.steps.aborts, 1);
    for (const auto &[id, n] : before) EXPECT_EQ(server.heard[id].tokens.size(), n);
    ServingWindowResult result;
    std::string error;
    EXPECT_FALSE(server.group->run({}, 1, result, error)) << "a sealed session started a window";
}

/** @test The window cannot open or close on the other ranks: they hear of the end once, the session ends, and no client gets its tokens. */
void expectTheSessionToEnd(bool at_open)
{
    Server server({.seats = 3, .frames = 60, .steps = 6, .hosted = true});
    for (const auto &r : longTraffic(3)) server.submit(r);
    for (int i = 0; i < 6; ++i) server.step();
    ASSERT_EQ(server.error, "");
    std::map<std::uint64_t, std::size_t> before;
    for (const auto &[id, h] : server.heard) before[id] = h.tokens.size();
    (at_open ? server.steps.refuses_open : server.steps.refuses_close) = true;
    server.step();
    EXPECT_NE(server.error.find(at_open ? "no window" : "no end"), std::string::npos) << server.error;
    EXPECT_EQ(server.steps.aborts, 1);
    EXPECT_FALSE(server.steps.in_window) << "the other ranks still wait for a body";
    for (const auto &[id, n] : before) EXPECT_EQ(server.heard[id].tokens.size(), n);
    ServingWindowResult result;
    std::string error;
    EXPECT_FALSE(server.group->run({}, 1, result, error)) << "a sealed session started a window";
}
TEST(CUDAServingWindowGroup, AWindowThatDoesNotOpenOnAllRanksEndsTheSession) { expectTheSessionToEnd(true); }
TEST(CUDAServingWindowGroup, AWindowThatDoesNotCloseOnAllRanksEndsTheSession) { expectTheSessionToEnd(false); }

/** @test One card does not launch its body while the other waits for it in a sum. The abort word never goes back, so this has a process of its own. */
TEST(CUDAServingWindowGroup, AMissingLaunchOfOneCardEndsTheSession)
{
    Server server({.seats = 3, .frames = 60, .steps = 6, .hosted = true});
    for (const auto &r : longTraffic(3)) server.submit(r);
    for (int i = 0; i < 6; ++i) server.step();
    ASSERT_EQ(server.error, "");
    for (auto &card : server.cards) card.model->waits_for_gpu = true;
    server.cards[1].model->fails_at = server.cards[1].model->launches + 2;
    const auto start = std::chrono::steady_clock::now();
    server.step();
    EXPECT_NE(server.error.find("told to fail"), std::string::npos) << server.error;
    EXPECT_LT(std::chrono::steady_clock::now() - start, std::chrono::seconds(2)) << "the other card was not released";
    EXPECT_EQ(server.steps.aborts, 1);
    for (const auto &card : server.cards) EXPECT_TRUE(card.model->abandoned) << "its host still waits for a GPU that cannot continue";
}

/** The abort word never goes back, so this has a process of its own. */
TEST(CUDAServingWindowGroup, AWindowThatTakesTooLongIsStopped)
{
    {
        Server server({.seats = 3, .frames = 60, .steps = 6, .limit = std::chrono::milliseconds(5)});
        for (const auto &r : longTraffic(3)) server.submit(r);
        server.step(); // Only tells the clients that their requests have started.
        ASSERT_EQ(server.error, "");
        server.makeTrouble(1, 2);
        const auto start = std::chrono::steady_clock::now();
        server.step();
        const auto took = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        EXPECT_NE(server.error.find("took longer"), std::string::npos) << server.error;
        for (const auto &[id, h] : server.heard) { EXPECT_TRUE(h.tokens.empty()); EXPECT_EQ(h.finish, ServingFinishReason::Error); }
        EXPECT_EQ(server.heard.size(), 3u);
        EXPECT_LT(took, 1000.0);
        std::cout << "stopped after " << took << " ms: " << server.error << std::endl;
    }
}
