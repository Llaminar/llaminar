/**
 * @file Test__GPUServingSession.cpp
 * @brief The host side of the GPU serving session over a device that follows the step rules on host memory.
 */
#include "execution/serving/GPUServingSession.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <map>
#include <numeric>
#include <random>
#include <thread>

namespace
{
using namespace llaminar2;
using namespace llaminar2::serving_step;
using namespace llaminar2::serving_pages;
constexpr std::uint32_t kContext = 160, kPageRows = 16, kChunk = 32;

/** @brief A toy model whose next token is a hash of everything the request has fed so far. */
class ToyDevice final : public IServingWindowDevice
{
public:
    ToyDevice(std::uint32_t seats, std::uint32_t frames)
        : seats_(seats), tokens_(seats * tokenStride(kContext)), records_(frames), free_(frames), rows_(seats), table_(seats * kContext / kPageRows)
    {
        std::iota(free_.begin(), free_.end(), 0u);
        state = {seats_.data(), tokens_.data(), {records_.data(), free_.data(), table_.data(), rows_.data(), frames, seats, kContext / kPageRows, kPageRows, frames, 0, 0},
            seats, kContext, kChunk, kMaxBodyRows};
    }
    State state{};
    int windows = 0, most_together = 0;
    int prompt_delay_ms = 0;
    std::vector<std::uint32_t> requested_steps;
    std::string breaks; ///< A reason to fail the next window.

    int seats() const override { return static_cast<int>(seats_.size()); }
    int context() const override { return kContext; }
    std::uint64_t arithmeticIdentity() const override { return 1; }
    // Without a lower tier nothing is exchanged. Test__CUDAServingWindowDevice covers it with real pages.
    ServingPageBuffer &staging() override { return no_pages_; }
    bool stage(std::uint32_t, bool, bool, std::string &error) override { error = "nothing to stage"; return false; }
    const ServingPageBuffer *collect(int, std::uint32_t, std::uint32_t, ServingStateSource, bool, std::string &error) override { error = "nothing to collect"; return nullptr; }
    bool reusesPrefixes() const override { return false; }
    int pageTokens() const override { return kPageRows; }
    int mostDrafts() const override { return drafts; }
    int drafts = 0;
    std::vector<std::vector<std::int32_t>> depths; ///< The policy row of each request that got a seat.
    std::string refuses(const ServingBatchRequest &r) const override { return r.prompt_rows ? "no images here" : ""; }
    bool prepareSeat(int seat, const ServingBatchRequest &r, std::span<const std::int32_t> depth, std::string &error) override
    {
        if (r.prompt.front() < 0) { error = "not a token"; return false; }
        depths.emplace_back(depth.begin(), depth.end());
        std::ranges::copy(r.prompt, &tokenAt(state, seat, 0));
        return true;
    }
    bool writeTokens(int seat, std::uint32_t first, std::span<const std::int32_t> tokens, std::string &) override
    {
        std::ranges::copy(tokens, &tokenAt(state, seat, first));
        return true;
    }
    bool run(std::span<const Command> commands, std::uint32_t steps, ServingWindowResult &result, std::string &error) override
    {
        ++windows;
        requested_steps.push_back(steps);
        if (!breaks.empty()) { error = breaks; return false; }
        std::vector<Seat> before;
        for (const auto &c : commands)
        {
            result.late += !apply(state, c);
            if (c.kind == Command::Kind::Admit) admitted_.insert_or_assign(c.seat, c.request.prompt_tokens);
        }
        Window w{};
        bool ran_prompt = false;
        for (openWindow(w, steps); !w.complete;)
        {
            next(state, w);
            if (!w.rows) break;
            if (!w.decoding) ran_prompt = true;
            most_together = std::max(most_together, w.decoding ? static_cast<int>(w.rows) : 0);
            std::vector<std::int32_t> sampled;
            for (std::uint32_t i = 0; i < (w.decoding ? w.rows : 1u); ++i)
            {
                std::uint32_t hash = 17;
                for (std::uint32_t p = 0; p < w.position[i] + (w.decoding ? 1u : w.rows); ++p) hash = hash * 31 + tokenAt(state, w.seat[i], p);
                sampled.push_back(hash % 97);
            }
            after(state, w, sampled.data());
        }
        if (ran_prompt && prompt_delay_ms > 0)
            std::this_thread::sleep_for(std::chrono::milliseconds(prompt_delay_ms));
        result.seats = seats_;
        for (std::uint32_t seat = 0; seat < seats_.size(); ++seat)
        {
            const auto &s = seats_[seat];
            const std::uint32_t reported = admitted_[seat];
            result.outputs.push_back(s.id ? std::vector<std::int32_t>(&tokenAt(state, seat, reported), &tokenAt(state, seat, s.tokens)) : std::vector<std::int32_t>{});
            admitted_[seat] = s.tokens;
        }
        return true;
    }

private:
    ServingPageBuffer no_pages_;
    std::vector<Seat> seats_;
    std::vector<std::int32_t> tokens_;
    std::vector<FrameRecord> records_;
    std::vector<std::uint32_t> free_, rows_;
    std::vector<PageEntry> table_;
    std::map<std::uint32_t, std::uint32_t> admitted_; ///< Tokens of each seat that the host knows.
};

ServingBatchRequest requestOf(std::uint64_t id, std::vector<std::int32_t> prompt, int most, bool paced = false)
{
    ServingBatchRequest r;
    r.id = id; r.prompt = std::move(prompt); r.max_new_tokens = most; r.paced = paced;
    return r;
}
struct Heard { std::vector<std::int32_t> tokens; ServingFinishReason finish = ServingFinishReason::None; bool started = false, ready = false; std::string error; };
/** @brief Step until nothing can move, and collect what each client hears. */
void listen(GPUServingSession &session, std::map<std::uint64_t, Heard> &heard)
{
    while (session.hasRunnableWork())
        for (auto &e : session.step())
        {
            auto &h = heard[e.id];
            EXPECT_EQ(h.finish, ServingFinishReason::None) << "an event after the end of request " << e.id;
            h.tokens.insert(h.tokens.end(), e.tokens.begin(), e.tokens.end());
            EXPECT_EQ(static_cast<int>(h.tokens.size()), e.completion_tokens);
            h.finish = e.finish; h.started |= e.started_at.has_value(); h.ready |= e.prompt_ready_at.has_value(); h.error = e.error;
        }
}
Heard alone(const ServingBatchRequest &r)
{
    ToyDevice device(1, kContext / kPageRows);
    GPUServingSession session(device, 0, 1);
    std::string error;
    auto free = r;
    free.paced = false;
    EXPECT_EQ(session.submit(free, error), ServingSubmissionOutcome::Direct) << error;
    std::map<std::uint64_t, Heard> heard;
    listen(session, heard);
    return heard[r.id];
}

/** @test The depth setting of the server reaches the seat of each request, within what the device can draft. */
TEST(Test__GPUServingSession, TheDepthPolicyFitsTheDevice)
{
    using namespace llaminar2::sampling_math;
    const auto rowOf = [](const MTPRuntimeConfig &mtp, float temperature) {
        ToyDevice device(1, kContext / kPageRows);
        device.drafts = 3;
        GPUServingSession session(device, 0, 1, nullptr, mtp);
        auto r = requestOf(1, {5, 6, 7}, 4);
        r.sampling.temperature = temperature;
        std::string error;
        EXPECT_NE(session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
        std::map<std::uint64_t, Heard> heard;
        listen(session, heard);
        EXPECT_EQ(device.depths.size(), 1u);
        return device.depths.front();
    };
    for (const float temperature : {0.0f, 0.8f})
    {
        MTPRuntimeConfig mtp;
        mtp.enabled = true;
        mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
        mtp.depth_policy.min_depth = 1;
        mtp.depth_policy.max_depth = 8;
        auto row = rowOf(mtp, temperature);
        ASSERT_EQ(row.size(), static_cast<std::size_t>(kDeviceGenerationControlCount));
        EXPECT_EQ(row[kDeviceGenerationControlDepthPolicyMode], static_cast<int>(DeviceGenerationPolicyMode::Dynamic));
        EXPECT_EQ(row[kDeviceGenerationControlMinimumDraftDepth], 1);
        EXPECT_EQ(row[kDeviceGenerationControlMaximumDraftDepth], 3);
        EXPECT_LE(row[kDeviceGenerationControlCurrentDraftDepth], 3);
        EXPECT_EQ(row[kDeviceGenerationControlMtp2PerHopStopEnabled], 0) << "a step plans its drafts together";
        mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;
        mtp.draft_tokens = 2;
        row = rowOf(mtp, temperature);
        EXPECT_EQ(row[kDeviceGenerationControlCurrentDraftDepth], 2);
        EXPECT_EQ(row[kDeviceGenerationControlDepthPolicyMode], static_cast<int>(DeviceGenerationPolicyMode::Fixed));
    }
    ToyDevice device(1, kContext / kPageRows);
    device.drafts = 3;
    MTPRuntimeConfig never;
    never.enabled = true;
    never.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    never.depth_policy.min_depth = 0;
    EXPECT_THROW(GPUServingSession(device, 0, 1, nullptr, never), std::invalid_argument);
}

TEST(Test__GPUServingSession, EveryRequestHearsWhatItHearsAlone)
{
    std::mt19937 random(3);
    for (const std::uint32_t steps : {1u, 5u, 64u})
    {
        ToyDevice device(4, 24);
        GPUServingSession session(device, 100, steps);
        std::vector<ServingBatchRequest> all;
        std::map<std::uint64_t, Heard> heard;
        std::string error;
        for (std::uint64_t id = 1; id <= 40; ++id)
        {
            std::vector<std::int32_t> prompt(1 + random() % 100);
            for (auto &t : prompt) t = random() % 97;
            auto r = requestOf(id, prompt, 1 + random() % 80);
            for (int n = random() % 3; n; --n) r.stop_tokens.push_back(random() % 97);
            ASSERT_NE(session.submit(r, error), ServingSubmissionOutcome::Refused) << error;
            all.push_back(r);
            if (random() % 3 == 0) for (auto &e : session.step()) { auto &h = heard[e.id]; h.tokens.insert(h.tokens.end(), e.tokens.begin(), e.tokens.end()); h.finish = e.finish; }
        }
        listen(session, heard);
        EXPECT_TRUE(session.idle());
        for (const auto &r : all)
        {
            const auto want = alone(r);
            EXPECT_EQ(heard[r.id].tokens, want.tokens) << "request " << r.id << ", windows of " << steps;
            EXPECT_EQ(heard[r.id].finish, want.finish);
        }
        EXPECT_EQ(device.most_together, 4);
        session.end();
        EXPECT_EQ(device.state.pages.free_count, 24u) << "pages stayed behind";
        for (int seat = 0; seat < 4; ++seat) EXPECT_EQ(device.state.seats[seat].phase, Phase::Empty);
    }
}

TEST(Test__GPUServingSession, APacedRequestIsReadyBeforeItMayProduce)
{
    ToyDevice device(2, 20);
    GPUServingSession session(device, 0, 8);
    std::string error;
    const auto r = requestOf(5, std::vector<std::int32_t>(50, 3), 20, true);
    ASSERT_EQ(session.submit(r, error), ServingSubmissionOutcome::Direct);
    std::map<std::uint64_t, Heard> heard;
    listen(session, heard);
    EXPECT_TRUE(heard[5].started && heard[5].ready);
    EXPECT_TRUE(heard[5].tokens.empty());
    EXPECT_FALSE(session.hasRunnableWork());
    std::size_t expected = 0;
    for (const int tokens : {1, 3, 1, 9})
    {
        session.grant(5, tokens);
        listen(session, heard);
        EXPECT_EQ(heard[5].tokens.size(), expected += tokens);
    }
    session.grant(5, 100);
    listen(session, heard);
    EXPECT_EQ(heard[5].tokens, alone(r).tokens);
    EXPECT_EQ(heard[5].finish, ServingFinishReason::Length);
}

TEST(Test__GPUServingSession, AForcedTokenIsTheNextOutput)
{
    ToyDevice device(1, 20);
    GPUServingSession session(device, 0, 4);
    std::string error;
    ASSERT_EQ(session.submit(requestOf(1, {1, 2, 3}, 30, true), error), ServingSubmissionOutcome::Direct);
    std::map<std::uint64_t, Heard> heard;
    session.force(1, 70); // Before it has a seat.
    listen(session, heard);
    EXPECT_EQ(heard[1].tokens, std::vector<std::int32_t>{70});
    session.grant(1, 2);
    listen(session, heard);
    ASSERT_EQ(heard[1].tokens.size(), 3u);
    session.force(1, 71);
    session.force(1, 72);
    listen(session, heard);
    ASSERT_EQ(heard[1].tokens.size(), 5u);
    EXPECT_EQ(heard[1].tokens[3], 71);
    EXPECT_EQ(heard[1].tokens[4], 72);
}

TEST(Test__GPUServingSession, AFullContextReportsItsLastOutput)
{
    ToyDevice device(1, kContext / kPageRows);
    GPUServingSession session(device, 0, 16);
    std::string error;
    ASSERT_EQ(session.submit(requestOf(1, std::vector<std::int32_t>(kContext - 1, 5), 100, true), error), ServingSubmissionOutcome::Direct);
    for (int t = 0; t < 4; ++t) session.force(1, 60 + t);
    std::map<std::uint64_t, Heard> heard;
    listen(session, heard);
    EXPECT_EQ(heard[1].tokens, (std::vector<std::int32_t>{60, 61})) << "one is fed again, the last needs no row";
    EXPECT_EQ(heard[1].finish, ServingFinishReason::Length);
}

TEST(Test__GPUServingSession, CancelledRequestsLeaveTheirSeats)
{
    ToyDevice device(1, 20);
    GPUServingSession session(device, 5, 2);
    std::string error;
    for (std::uint64_t id : {1, 2, 3}) ASSERT_NE(session.submit(requestOf(id, {static_cast<int>(id)}, 100), error), ServingSubmissionOutcome::Refused);
    EXPECT_EQ(session.occupancy().queued, 3);
    std::map<std::uint64_t, Heard> heard;
    const auto step = [&] { for (auto &e : session.step()) { heard[e.id].finish = e.finish; heard[e.id].tokens.insert(heard[e.id].tokens.end(), e.tokens.begin(), e.tokens.end()); } };
    step(); step();
    EXPECT_EQ(session.occupancy().resident, 1);
    session.cancel(1);
    session.cancel(2); // Still waits.
    step();
    EXPECT_EQ(heard[1].finish, ServingFinishReason::Cancelled);
    EXPECT_EQ(heard[2].finish, ServingFinishReason::Cancelled);
    EXPECT_FALSE(heard[1].tokens.empty());
    EXPECT_TRUE(heard[2].tokens.empty());
    // The id may come back at once; it is another request.
    ASSERT_EQ(session.submit(requestOf(1, {9}, 3), error), ServingSubmissionOutcome::Queued) << error;
    heard.erase(1);
    listen(session, heard);
    EXPECT_EQ(heard[3].tokens.size(), 100u);
    EXPECT_EQ(heard[1].tokens, alone(requestOf(1, {9}, 3)).tokens);
}

TEST(Test__GPUServingSession, RefusalsSayWhy)
{
    ToyDevice device(1, 20);
    GPUServingSession session(device, 1, 2);
    std::string error;
    const auto refused = [&](ServingBatchRequest r, const std::string &why) {
        error.clear();
        EXPECT_EQ(session.submit(std::move(r), error), ServingSubmissionOutcome::Refused);
        EXPECT_NE(error.find(why), std::string::npos) << error;
    };
    refused(requestOf(1, {}, 5), "prompt");
    refused(requestOf(1, std::vector<std::int32_t>(kContext + 1, 1), 5), "context");
    auto many = requestOf(1, {1}, 5);
    many.stop_tokens.assign(kMaxStopTokens + 1, 4);
    refused(many, "17");
    ASSERT_EQ(session.submit(requestOf(1, {1}, 5), error), ServingSubmissionOutcome::Direct);
    refused(requestOf(1, {1}, 5), "already live");
    ASSERT_EQ(session.submit(requestOf(2, {-1}, 5), error), ServingSubmissionOutcome::Queued);
    refused(requestOf(3, {1}, 5), "full");
    std::map<std::uint64_t, Heard> heard;
    listen(session, heard);
    EXPECT_EQ(heard[1].tokens.size(), 5u);
    EXPECT_EQ(heard[2].finish, ServingFinishReason::Error) << "a request that cannot start must not stop the others";
    EXPECT_EQ(heard[2].error, "not a token");
}

TEST(Test__GPUServingSession, SlowPromptPrefillDoesNotThrottlePureDecodeWindows)
{
    ToyDevice device(1, 20);
    device.prompt_delay_ms = 25; // Exceeds the 20 ms streaming flush budget if wrongly fed into the decode EMA.
    GPUServingSession session(device, 0, 8);
    std::string error;
    ASSERT_EQ(session.submit(requestOf(1, std::vector<std::int32_t>(50, 7), 20), error), ServingSubmissionOutcome::Direct);
    std::map<std::uint64_t, Heard> heard;
    listen(session, heard);
    EXPECT_EQ(heard[1].tokens.size(), 20u);
    EXPECT_EQ(heard[1].finish, ServingFinishReason::Length);
    // Prompt chunks flush after 1 step; once pure decode starts, the 25 ms prompt must NOT have
    // poisoned last_step_ms_, so pure decode runs full multi-step (8-step) windows.
    EXPECT_TRUE(std::ranges::any_of(device.requested_steps, [](std::uint32_t s) { return s == 8u; }))
        << "Slow prompt prefill polluted the decode EMA and throttled pure decode windows";
}

TEST(Test__GPUServingSession, AFailedWindowEndsEveryRequest)
{
    ToyDevice device(2, 20);
    GPUServingSession session(device, 5, 2);
    std::string error;
    for (std::uint64_t id : {1, 2, 3}) ASSERT_NE(session.submit(requestOf(id, {1}, 50), error), ServingSubmissionOutcome::Refused);
    (void)session.step();
    device.breaks = "device lost";
    const auto events = session.step();
    ASSERT_EQ(events.size(), 3u);
    for (const auto &e : events) { EXPECT_EQ(e.finish, ServingFinishReason::Error); EXPECT_EQ(e.error, "device lost"); }
    EXPECT_EQ(session.failure(), "device lost");
    EXPECT_EQ(session.submit(requestOf(4, {1}, 5), error), ServingSubmissionOutcome::Refused);
    EXPECT_FALSE(session.hasRunnableWork());
    session.end();
}
} // namespace
