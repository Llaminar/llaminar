/**
 * @file Test__ServingStepRulesReplay.cpp
 * @brief The step rules of the GPU serving session, replayed on host memory with a toy model.
 *
 * The next token of the toy model is a hash of all tokens in the pages of a request. A wrong page, position,
 * order or commit therefore changes the output. Every request must give the tokens that it gives alone.
 */
#include "execution/serving/PooledRecurrentCheckpoints.h"
#include "kernels/common/ServingDraftScheduler.h"
#include "kernels/common/ServingGroupRules.h"
#include "kernels/common/ServingStepRules.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <barrier>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <thread>
#include <tuple>
#include <vector>

namespace
{
using namespace llaminar2::serving_step;
using namespace llaminar2::serving_pages;

struct Request { std::vector<std::int32_t> prompt; std::uint32_t max_output; std::vector<std::int32_t> stop; };
struct Result { std::vector<std::int32_t> output; Finish finish; bool operator==(const Result &) const = default; };

constexpr std::uint32_t kContext = 160, kPageRows = 16, kMostRows = 32;

class ToySession
{
public:
    Window window{};
    Step step{}; ///< The last step of the last window.
    std::vector<std::uint32_t> pieces; ///< Of the prompt chunk of the last step.
    ToySession(std::uint32_t seats, std::uint32_t frames, unsigned seed = 1)
        : seats_(seats), tokens_(seats * tokenStride(kContext)), records_(frames), free_(frames), rows_(seats),
          table_(seats * kContext / kPageRows), bytes_(frames * kPageRows, -1), predictor_(frames * kPageRows)
    {
        std::iota(free_.begin(), free_.end(), 0u);
        std::shuffle(free_.begin(), free_.end(), std::mt19937(seed));
        state = {seats_.data(), tokens_.data(),
            {records_.data(), free_.data(), table_.data(), rows_.data(), frames, seats, kContext / kPageRows, kPageRows, frames, 0, 0},
            seats, kContext, kMostRows, kMaxBodyRows};
    }
    State state{};
    /** @brief Let every later request choose its depth by @p policy. */
    void choosesDepth(const llaminar2::sampling_math::DeviceGenerationPolicy &policy)
    {
        using namespace llaminar2::sampling_math;
        depth_ = policy;
        policies_.assign(state.seat_count * kDeviceGenerationControlCount, 0);
        state.depth_policies = policies_.data();
    }
    bool recurrent = false; ///< The model has state besides its pages.
    llaminar2::serving_group::Binding group{};   ///< With words, this is a card that computes with others.
    std::function<void()> exchange;              ///< Of the digests.
    std::function<void(std::uint32_t)> disturb;  ///< Before the plan of a turn, and with 0 behind it.
    std::uint32_t wrong_drafts = 3; ///< One of so many drafts is wrong.
    long drafted = 0, accepted = 0, rejected = 0, predictor_rows = 0;
    std::uint32_t most_rows = 0; ///< Rows of the largest body for several requests.
    long block_turns = 0;        ///< Bodies that gave all drafts of a request.
    std::optional<std::uint32_t> start(std::uint64_t id, const Request &r, std::uint32_t permitted)
    {
        for (std::uint32_t seat = 0; seat < state.seat_count; ++seat)
        {
            if (state.seats[seat].phase != Phase::Empty) continue;
            std::copy(r.prompt.begin(), r.prompt.end(), &tokenAt(state, seat, 0));
            Seat request{};
            request.id = id;
            request.order = ++order_;
            request.prompt_tokens = r.prompt.size();
            request.max_output = r.max_output;
            request.permitted = permitted;
            request.drafts = state.most_drafts;
            if (depth_)
            {
                using namespace llaminar2::sampling_math;
                std::int32_t *policy = &policies_[seat * kDeviceGenerationControlCount];
                std::fill_n(policy, kDeviceGenerationControlCount, 0);
                EXPECT_TRUE(initialize_device_generation_control(static_cast<int>(r.max_output), static_cast<int>(r.max_output), *depth_, policy));
                request.drafts = static_cast<std::uint32_t>(depth_->initial_depth);
            }
            request.stop_count = r.stop.size();
            std::copy(r.stop.begin(), r.stop.end(), request.stop);
            EXPECT_TRUE(admit(state, seat, request));
            return seat;
        }
        return std::nullopt;
    }
    /** @brief Run a window of one step, or of @p steps. @return Whether it had work. */
    bool run(std::uint32_t steps = 1)
    {
        pieces.clear();
        openWindow(window, steps);
        if (group.words) llaminar2::serving_group::open(*group.words);
        bool worked = false;
        while (!window.complete)
        {
            const bool opens = !window.in_step;
            if (!group.words) next(state, window);
            else
            {
                if (disturb) disturb(group.words->turn + 1);
                llaminar2::serving_group::propose(state, window, group);
                if (disturb) disturb(0);
                exchange();
                if (!llaminar2::serving_group::agree(state, window, group)) break;
            }
            if (!window.rows) break;
            if (opens && window.step.restore) std::tie(recurrent_[window.step.prompt.seat], pending_[window.step.prompt.seat]) = saved_.at(window.step.restore - 1);
            worked = true;
            EXPECT_LT(window.body, caseCount(state));
            if (window.following)
            {
                follow();
                after(state, window, nullptr);
                save();
                if (!window.in_step) checkPredictor();
                continue;
            }
            std::vector<std::int32_t> sampled;
            // The model leaves its recurrent state as it was when it computes drafts. A state for every row waits for the choice.
            std::vector<std::uint32_t> states(window.rows);
            const bool drafting = window.drafting, decoding = window.decoding;
            if (decoding || (!drafting && !window.step.loads)) hideRows();
            if (drafting)
            {
                if (state.block_drafts)
                {
                    EXPECT_EQ(window.rows, 1u);
                    EXPECT_EQ(window.turn, 0u);
                    ++block_turns;
                    // As the block of a real drafter: always complete, also when the request uses only some of it.
                    const auto first = window.position[0] + 1u;
                    std::vector<std::int32_t> before;
                    for (std::uint32_t i = 0; i < state.most_drafts && first + i < tokenStride(kContext); ++i)
                    {
                        before.push_back(tokenAt(state, window.seat[0], first + i));
                        sampled.push_back(draft(window.seat[0], window.position[0] + i));
                        tokenAt(state, window.seat[0], first + i) = sampled.back(); // The next one reads it.
                    }
                    for (std::uint32_t i = 0; i < before.size(); ++i) tokenAt(state, window.seat[0], first + i) = before[i];
                }
                else
                    for (std::uint32_t i = 0; i < window.rows; ++i) sampled.push_back(draft(window.seat[i], window.position[i]));
            }
            else if (decoding)
            {
                EXPECT_EQ(window.rows, window.requests * window.width);
                most_rows = std::max(most_rows, window.rows);
                for (std::uint32_t request = 0; request < window.requests; ++request)
                {
                    const std::uint32_t seat = window.owner[request], live = recurrent_[seat];
                    for (std::uint32_t row = request * window.width; row < (request + 1) * window.width; ++row)
                    {
                        EXPECT_EQ(window.seat[row], seat);
                        sampled.push_back(forward({seat, window.position[row], 1}));
                        states[row] = recurrent_[seat];
                    }
                    recurrent_[seat] = live;
                }
            }
            else if (window.step.loads)
            {
                EXPECT_EQ(window.body, caseCount(state) - 1u);
                sampled.push_back(load({window.seat[0], window.position[0], window.rows}));
            }
            else
            {
                pieces.push_back(window.rows);
                sampled.push_back(forward({window.seat[0], window.position[0], window.rows}));
            }
            if (group.words && !llaminar2::serving_group::counts(window, group)) break;
            after(state, window, sampled.data());
            EXPECT_EQ(window.settled != 0, drafting ? !state.block_drafts : decoding || !window.step.loads);
            EXPECT_EQ(window.settles_drafts != 0, drafting);
            if (window.settled) { EXPECT_EQ(window.settles_states != 0, decoding && window.settle_width > 1); }
            if (!drafting)
                for (std::uint32_t i = 0; i < window.settled; ++i) pending_[window.settle_seat[i]] = hidden_[window.settle_row[i]];
            if (decoding)
                for (std::uint32_t i = 0; i < window.settled; ++i)
                {
                    recurrent_[window.settle_seat[i]] = states[window.settle_row[i]];
                    const std::uint32_t kept = window.settle_row[i] % window.settle_width;
                    drafted += window.settle_width - 1;
                    accepted += kept;
                    rejected += window.settle_width - 1 - kept;
                }
            save();
        }
        step = window.step;
        return worked;
    }
    Result result(std::uint32_t seat)
    {
        const Seat &s = state.seats[seat];
        const auto *from = &tokenAt(state, seat, 0);
        return {{from + s.prompt_tokens, from + s.tokens}, s.finish};
    }

    /** @brief What the host has staged: rows from one position on, and the state and the output behind the last one. */
    struct Staged { std::uint32_t seat, from; std::vector<std::int32_t> rows; std::uint32_t state; std::int32_t output; } staged{};
    std::uint32_t loaded = 0; ///< Rows that came from there.
    /** @brief What the host copies of a request that leaves. */
    std::pair<std::vector<std::int32_t>, std::uint32_t> copyOf(std::uint32_t seat)
    {
        std::vector<std::int32_t> rows;
        for (std::uint32_t p = state.seats[seat].stays * kPageRows; p < state.seats[seat].copied; ++p)
            rows.push_back(row(entryOf(state.pages, seat, p / kPageRows).index(), p % kPageRows));
        return {rows, std::exchange(recurrent_[seat], 0u)};
    }

private:
    void save()
    {
        const std::uint32_t seat = window.step.prompt.seat;
        if (!window.in_step && window.step.save) saved_[window.step.save - 1] = {recurrent_[seat], pending_[seat]};
    }
    std::int32_t load(Chunk c)
    {
        // The rows come with those of the predictor, and the state with the hidden row.
        for (std::uint32_t p = c.position; p < c.position + c.rows; ++p)
            predictor_[entryOf(state.pages, c.seat, p / kPageRows).index() * kPageRows + p % kPageRows] = pairOf(p ? hiddenOf(c.seat, p - 1) : 0, tokenAt(state, c.seat, p));
        pending_[c.seat] = hiddenOf(c.seat, c.position + c.rows - 1);
        EXPECT_EQ(c.seat, staged.seat);
        EXPECT_EQ(c.position, staged.from);
        EXPECT_EQ(c.rows, staged.rows.size());
        for (std::uint32_t i = 0; i < c.rows; ++i) row(entryOf(state.pages, c.seat, (c.position + i) / kPageRows).index(), (c.position + i) % kPageRows) = staged.rows[i];
        recurrent_[c.seat] = staged.state; // Of no use before the last portion.
        loaded += c.rows;
        return staged.output;
    }
    std::int32_t &row(std::uint32_t frame, std::uint32_t r) { return bytes_[frame * kPageRows + r]; }
    // The hidden row of a position stands for all tokens up to there. A KV row of the predictor has the hidden row before it and its own token.
    std::uint32_t hiddenOf(std::uint32_t seat, std::uint32_t position)
    {
        std::uint32_t hash = 3;
        for (std::uint32_t p = 0; p <= position; ++p) hash = hash * 37 + static_cast<std::uint32_t>(tokenAt(state, seat, p));
        return hash;
    }
    static std::uint32_t pairOf(std::uint32_t hidden, std::int32_t token) { return hidden * 41 + static_cast<std::uint32_t>(token); }
    /** @brief What the model gives besides its outputs: its hidden rows. The pairs for the predictor are made at once, because the pending row of a seat changes next. */
    void hideRows()
    {
        hidden_.clear();
        pairs_.clear();
        const bool piece = !window.decoding;
        for (std::uint32_t r = 0; r < window.rows; ++r)
        {
            const std::uint32_t seat = window.seat[piece ? 0 : r], position = piece ? window.position[0] + r : window.position[r];
            if (!position) pending_[seat] = 0;
            pairs_.push_back(pairOf(r % window.width ? hidden_.back() : pending_[seat], tokenAt(state, seat, position)));
            hidden_.push_back(hiddenOf(seat, position));
        }
    }
    void follow()
    {
        EXPECT_EQ(pairs_.size(), window.rows);
        predictor_rows += window.rows;
        const bool piece = !window.decoding;
        for (std::uint32_t r = 0; r < window.rows; ++r)
        {
            const std::uint32_t seat = window.seat[piece ? 0 : r], position = piece ? window.position[0] + r : window.position[r];
            predictor_[entryOf(state.pages, seat, position / kPageRows).index() * kPageRows + position % kPageRows] = pairs_[r];
        }
    }
    /** @brief After a step the predictor has a right KV row for every row of a request. */
    void checkPredictor()
    {
        for (std::uint32_t seat = 0; seat < state.seat_count; ++seat)
            for (std::uint32_t p = 0; p < state.pages.rows[seat]; ++p)
                ASSERT_EQ(predictor_[entryOf(state.pages, seat, p / kPageRows).index() * kPageRows + p % kPageRows],
                    pairOf(p ? hiddenOf(seat, p - 1) : 0, tokenAt(state, seat, p))) << "seat " << seat << " row " << p;
    }
    /** @brief The predictor: often the token that the model will draw, sometimes another one. */
    std::int32_t draft(std::uint32_t seat, std::uint32_t position)
    {
        std::uint32_t state_of = recurrent_[seat], hash = 17;
        const std::uint32_t known = state.pages.rows[seat];
        for (std::uint32_t p = known; p <= position; ++p) state_of = state_of * 33 + static_cast<std::uint32_t>(tokenAt(state, seat, p));
        if (recurrent) hash = state_of;
        for (std::uint32_t p = 0; p <= position; ++p)
            hash = hash * 31 + static_cast<std::uint32_t>(p < known ? row(entryOf(state.pages, seat, p / kPageRows).index(), p % kPageRows) : tokenAt(state, seat, p));
        return static_cast<std::int32_t>((hash % 97 + (hash / 97 % wrong_drafts == 0)) % 97);
    }
    std::int32_t forward(Chunk c)
    {
        for (std::uint32_t p = c.position; p < c.position + c.rows; ++p)
            row(entryOf(state.pages, c.seat, p / kPageRows).index(), p % kPageRows) = tokenAt(state, c.seat, p);
        // Recurrent state sees each token once, in order; its place is the seat.
        std::uint32_t &state_of = recurrent_[c.seat];
        if (!c.position) state_of = 5;
        for (std::uint32_t p = c.position; p < c.position + c.rows; ++p) state_of = state_of * 33 + static_cast<std::uint32_t>(tokenAt(state, c.seat, p));
        std::uint32_t hash = recurrent ? state_of : 17;
        for (std::uint32_t p = 0; p < c.position + c.rows; ++p)
            hash = hash * 31 + static_cast<std::uint32_t>(row(entryOf(state.pages, c.seat, p / kPageRows).index(), p % kPageRows));
        return static_cast<std::int32_t>(hash % 97);
    }
    std::optional<llaminar2::sampling_math::DeviceGenerationPolicy> depth_;
    std::vector<std::int32_t> policies_;
    std::vector<Seat> seats_;
    std::vector<std::int32_t> tokens_;
    std::vector<FrameRecord> records_;
    std::vector<std::uint32_t> free_, rows_;
    std::vector<PageEntry> table_;
    std::vector<std::int32_t> bytes_;
    std::vector<std::uint32_t> predictor_, hidden_, pairs_;
    std::map<std::uint32_t, std::uint32_t> pending_; ///< By seat: the hidden row of its last token but one.
    std::uint32_t order_ = 0;
    std::map<std::uint32_t, std::uint32_t> recurrent_; ///< By seat.
    std::map<std::uint32_t, std::pair<std::uint32_t, std::uint32_t>> saved_; ///< By checkpoint slot: that and the hidden row.
};

Result alone(const Request &request, bool recurrent = false)
{
    ToySession session(1, kContext / kPageRows);
    session.recurrent = recurrent;
    session.start(1, request, ~0u);
    while (session.run()) {}
    return session.result(0);
}
std::vector<Request> randomRequests(std::mt19937 &random, int count)
{
    std::vector<Request> all;
    for (int i = 0; i < count; ++i)
    {
        Request r;
        for (std::uint32_t n = 1 + random() % 120; n; --n) r.prompt.push_back(random() % 97);
        r.max_output = 1 + random() % 60;
        for (std::uint32_t n = random() % 3; n; --n) r.stop.push_back(random() % 97);
        all.push_back(r);
    }
    return all;
}

/** @brief Sessions that compute each step together, each in its own thread, with an exchange like that of the cards. */
class ToyGroup
{
public:
    std::vector<ToySession> cards;
    std::vector<llaminar2::serving_group::Words> words;
    std::vector<std::uint32_t> abort;
    ToyGroup(std::uint32_t count, std::uint32_t seats, std::uint32_t frames) : words(count), abort(count), seen_(count, std::vector<float>(count * llaminar2::serving_group::kDigestFields)), meet_(count)
    {
        cards.reserve(count);
        for (std::uint32_t i = 0; i < count; ++i)
        {
            auto &card = cards.emplace_back(seats, frames);
            card.group = {&words[i], seen_[i].data(), &abort[i], count};
            card.exchange = [this, i] {
                meet_.arrive_and_wait();
                for (std::size_t j = 0; j < words.size() && !abort[i]; ++j) std::ranges::copy(words[j].digest, seen_[i].begin() + j * llaminar2::serving_group::kDigestFields);
                meet_.arrive_and_wait();
            };
        }
    }
    bool run(std::uint32_t steps)
    {
        std::vector<std::thread> threads;
        std::vector<char> worked(cards.size());
        for (std::size_t i = 0; i < cards.size(); ++i) threads.emplace_back([&, i] { worked[i] = cards[i].run(steps); });
        for (auto &t : threads) t.join();
        return worked.front();
    }

private:
    std::vector<std::vector<float>> seen_;
    std::barrier<> meet_;
};
/** @test Cards that agree in every turn give each request the tokens that it gives alone, for any number of cards. */
TEST(Test__ServingStepRulesReplay, CardsOfAGroupGiveTheTokensOfOneSession)
{
    for (const std::uint32_t count : {2u, 3u, 5u})
        for (unsigned seed = 1; seed <= 12; ++seed)
        {
            SCOPED_TRACE(std::to_string(count) + " cards, seed " + std::to_string(seed));
            std::mt19937 random(seed);
            const auto requests = randomRequests(random, 6);
            ToyGroup group(count, 3, kContext / kPageRows + 6);
            for (auto &card : group.cards) { card.recurrent = seed % 2; card.state.most_drafts = seed % 3 ? kMaxDrafts : 0; }
            std::map<std::uint32_t, std::size_t> running;
            for (std::size_t next = 0, finished = 0, windows = 0; finished < requests.size(); ++windows)
            {
                ASSERT_LT(windows, 2000u) << "no progress";
                while (next < requests.size())
                {
                    std::optional<std::uint32_t> seat;
                    for (auto &card : group.cards) seat = card.start(next + 1, requests[next], ~0u);
                    if (!seat) break;
                    running[*seat] = next++;
                }
                group.run(1 + random() % 8);
                for (std::size_t i = 0; i < count; ++i) { ASSERT_TRUE(group.cards[i].window.healthy); ASSERT_EQ(group.words[i].failed, 0u); }
                for (auto at = running.begin(); at != running.end();)
                {
                    if (group.cards[0].state.seats[at->first].phase != Phase::Finished) { ++at; continue; }
                    for (auto &card : group.cards)
                    {
                        EXPECT_EQ(card.result(at->first), alone(requests[at->second], seed % 2));
                        EXPECT_TRUE(release(card.state, at->first, at->second + 1));
                    }
                    ++finished;
                    at = running.erase(at);
                }
            }
        }
}
/** @test Whatever differs on one card ends the window on all cards in the same turn, before a body runs, or in the turn after a failure. */
TEST(Test__ServingStepRulesReplay, ADifferenceBetweenCardsEndsTheWindowOnAll)
{
    using llaminar2::serving_group::Failure;
    using llaminar2::serving_group::Stop;
    struct Case { const char *name; Stop stop; std::function<void(ToySession &, bool)> change; };
    const std::vector<Case> cases{
        {"a token", Stop::Different, [](ToySession &c, bool planned) { if (!planned) ++tokenAt(c.state, 0, c.state.seats[0].tokens - 1); }},
        {"a position", Stop::Different, [](ToySession &c, bool planned) { if (!planned) ++c.state.pages.rows[0]; }},
        {"a body", Stop::Different, [](ToySession &c, bool planned) { if (!planned) c.state.seats[1].permitted = c.state.seats[1].outputs(); }},
        {"free pages", Stop::Different, [](ToySession &c, bool planned) { if (!planned) --c.state.pages.free_count; }},
        {"a permission", Stop::Different, [](ToySession &c, bool planned) { if (!planned) --c.state.seats[1].permitted; }},
        {"the steps", Stop::Different, [](ToySession &c, bool planned) { if (!planned) --c.window.steps_left; }},
        {"no work", Stop::Different, [](ToySession &c, bool planned) { if (!planned) for (int s = 0; s < 2; ++s) c.state.seats[s].permitted = c.state.seats[s].outputs(); }},
        {"a wrong page rule", Stop::Different, [](ToySession &c, bool planned) { if (!planned) ++c.state.pages.refused; }},
        {"a launch size", Stop::Different, [](ToySession &c, bool planned) { if (!planned) c.group.words->failed |= Failure::kLaunchSize; }},
    };
    for (const auto &test : cases)
        for (const std::uint32_t turn : {1u, 2u, 4u})
            for (std::uint32_t faulty = 0; faulty < 3; ++faulty)
            {
                SCOPED_TRACE(std::string(test.name) + ", turn " + std::to_string(turn) + ", card " + std::to_string(faulty));
                ToyGroup group(3, 2, 2 * kContext / kPageRows);
                const Request request{{1, 2, 3, 4, 5}, 60, {}};
                for (auto &card : group.cards) { card.start(1, request, 50); card.start(2, request, 50); }
                for (int i = 0; i < 3; ++i) group.run(4); // Both prompts are done.
                std::uint32_t at = 0;
                auto &bad = group.cards[faulty];
                bad.disturb = [&](std::uint32_t before) { if (before) at = before; if (at == turn) test.change(bad, !before); };
                group.run(8);
                for (std::size_t i = 0; i < group.cards.size(); ++i)
                {
                    EXPECT_FALSE(group.cards[i].window.healthy) << "card " << i;
                    EXPECT_EQ(group.words[i].stop, test.stop) << "card " << i;
                    EXPECT_EQ(group.words[i].turn, turn) << "card " << i;
                }
            }
    // A failure that all cards have is no difference, and still ends the window.
    ToyGroup group(2, 1, kContext / kPageRows);
    for (auto &card : group.cards) card.start(1, {{1, 2, 3}, 20, {}}, ~0u);
    group.run(8); // Ends with the prompt.
    for (auto &card : group.cards) { card.disturb = [&card](std::uint32_t turn) { if (turn == 2) ++card.state.pages.refused; }; }
    group.run(8);
    for (std::size_t i = 0; i < 2; ++i) { EXPECT_EQ(group.words[i].stop, Stop::Failed); EXPECT_EQ(group.words[i].failed, Failure::kBookkeeping); }
    // The host ends an exchange: no card counts what it has got.
    ToyGroup stopped(2, 1, kContext / kPageRows);
    for (auto &card : stopped.cards) card.start(1, {{1, 2, 3}, 20, {}}, ~0u);
    stopped.abort = {1u, 1u};
    stopped.run(8);
    for (std::size_t i = 0; i < 2; ++i) { EXPECT_EQ(stopped.words[i].stop, Stop::Aborted); EXPECT_EQ(stopped.cards[i].state.seats[0].outputs(), 0u); }
}

/** @test A policy that moves the depth of each request changes the steps, never the tokens. A server that drafts well ends deep, one that drafts badly shallow. */
TEST(Test__ServingStepRulesReplay, ADepthPolicyMovesTheDraftsAndNotTheTokens)
{
    using namespace llaminar2::sampling_math;
    DeviceGenerationPolicy policy;
    policy.mode = DeviceGenerationPolicyMode::Dynamic;
    policy.minimum_depth = 1; policy.initial_depth = 2; policy.maximum_depth = kMaxDrafts;
    policy.window_size = 4; policy.minimum_samples = 2; policy.cooldown_steps = 0; policy.promote_consecutive_windows = 1;
    ASSERT_TRUE(policy.valid());
    for (const std::uint32_t wrong : {1u, 3u, 1000000u}) // Every draft is wrong, some are, hardly one is.
    {
        long changes = 0, deepest = 0, shallowest = 0;
        for (unsigned seed = 1; seed <= 20; ++seed)
        {
            SCOPED_TRACE("one of " + std::to_string(wrong) + " wrong, seed " + std::to_string(seed));
            std::mt19937 random(seed);
            const auto requests = randomRequests(random, 8);
            ToySession session(4, kContext / kPageRows + 14, seed);
            session.state.most_drafts = kMaxDrafts;
            session.recurrent = seed % 2;
            session.wrong_drafts = wrong;
            session.choosesDepth(policy);
            std::map<std::uint32_t, std::size_t> running;
            std::size_t next = 0, finished = 0;
            for (int steps = 0; finished < requests.size(); ++steps)
            {
                ASSERT_LT(steps, 20000) << "no progress";
                if (next < requests.size())
                    if (const auto seat = session.start(next + 1, requests[next], ~0u)) running[*seat] = next++;
                session.run();
                ASSERT_EQ(session.state.lost_policies, 0u);
                for (auto it = running.begin(); it != running.end();)
                {
                    const auto [seat, index] = *it;
                    const Seat &s = session.state.seats[seat];
                    ASSERT_GE(s.drafts, 1u);
                    ASSERT_LE(s.drafts, kMaxDrafts);
                    if (s.phase != Phase::Finished) { ++it; continue; }
                    ASSERT_EQ(session.result(seat).output, alone(requests[index], seed % 2).output) << "request " << index;
                    changes += s.depth_changes;
                    deepest += s.depth_changes && s.drafts == kMaxDrafts;
                    shallowest += s.depth_changes && s.drafts == 1u;
                    ASSERT_TRUE(release(session.state, seat, index + 1));
                    it = running.erase(it);
                    ++finished;
                }
            }
        }
        EXPECT_GT(changes, 20);
        if (wrong == 1u) { EXPECT_GT(shallowest, 20); EXPECT_EQ(deepest, 0); }
        if (wrong == 1000000u) { EXPECT_GT(deepest, 20); EXPECT_EQ(shallowest, 0); }
    }
}

/**
 * With drafts the same requests give the same tokens in fewer steps, however many drafts are wrong, and also when
 * pages, permissions or the end of a request leave no room for them.
 */
class ServingStepRulesDrafts : public testing::TestWithParam<std::tuple<std::uint32_t, bool>> {};
INSTANTIATE_TEST_SUITE_P(Drafts, ServingStepRulesDrafts, testing::Combine(testing::Range(0u, kMaxDrafts + 1u), testing::Bool()));
TEST_P(ServingStepRulesDrafts, EveryRequestGivesTheTokensItGivesAlone)
{
    const auto [drafts, block] = GetParam(); // A block has all drafts of a request at once.
    long together = 0, held = 0, stops = 0, lengths = 0, drafted = 0, accepted = 0, rejected = 0, followed = 0, blocks = 0;
    for (unsigned seed = 1; seed <= 60; ++seed)
    {
        SCOPED_TRACE("seed " + std::to_string(seed));
        std::mt19937 random(seed);
        const auto requests = randomRequests(random, 12);
        // Room for the longest request, and little more: some steps must wait for pages.
        ToySession session(4, kContext / kPageRows + 14, seed);
        session.state.most_drafts = drafts;
        session.state.block_drafts = block ? drafts : 0u;
        session.recurrent = seed % 2;
        session.wrong_drafts = 1 + seed % 5; // With one, no draft is right.
        std::map<std::uint32_t, std::size_t> running;
        std::size_t next = 0, finished = 0;
        for (int steps = 0; finished < requests.size(); ++steps)
        {
            ASSERT_LT(steps, 20000) << "no progress";
            if (next < requests.size() && random() % 3 == 0)
                if (const auto seat = session.start(next + 1, requests[next], 1 + random() % 4)) running[*seat] = next++;
            for (const auto &[seat, index] : running)
                if (random() % 2) { EXPECT_TRUE(permit(session.state, seat, index + 1, random() % 5)); }
            session.run();
            together += session.step.decode_rows > 1;
            held += session.step.held;
            for (auto it = running.begin(); it != running.end();)
            {
                const auto [seat, index] = *it;
                if (session.state.seats[seat].phase != Phase::Finished) { ++it; continue; }
                const Result got = session.result(seat);
                ASSERT_EQ(got.output, alone(requests[index], seed % 2).output) << "request " << index;
                ASSERT_EQ(got.finish, alone(requests[index], seed % 2).finish) << "request " << index;
                (got.finish == Finish::Stop ? stops : lengths)++;
                ASSERT_TRUE(release(session.state, seat, index + 1));
                it = running.erase(it);
                ++finished;
            }
        }
        ASSERT_EQ(session.state.pages.free_count, session.state.pages.frame_count) << "a page is lost";
        ASSERT_LE(session.most_rows, std::min(4 * (drafts + 1), kMaxBodyRows));
        drafted += session.drafted;
        accepted += session.accepted;
        rejected += session.rejected;
        followed += session.predictor_rows;
        blocks += session.block_turns;
    }
    EXPECT_EQ(blocks > 100, block && drafts > 0);
    EXPECT_EQ(drafted, accepted + rejected);
    EXPECT_EQ(drafted > 1000, drafts > 0);
    EXPECT_EQ(accepted > 500, drafts > 0);
    EXPECT_EQ(rejected > 500, drafts > 0);
    EXPECT_EQ(followed > 1000, drafts > 0);
    EXPECT_GT(together, 100);
    EXPECT_GT(held, 100) << "no step had to wait for pages";
    EXPECT_GT(stops, 50);
    EXPECT_GT(lengths, 50);
}

TEST(Test__ServingStepRulesReplay, BlockDrafterStopsDraftingWhenContextLeavesLessThanABlock)
{
    constexpr std::uint32_t kBlock = 5u;
    const Request request{std::vector<std::int32_t>(kContext - 7u, 11), 10u, {}};
    ToySession session(2, kContext / kPageRows + 4, 7);
    session.state.most_drafts = kBlock;
    session.state.block_drafts = kBlock;
    session.wrong_drafts = 1u; // Every draft is rejected so the frontier advances by 1 per step through the boundary.
    const auto seat = session.start(1, request, ~0u).value();
    bool sawBlockDraft = false, sawZeroDraftNearEnd = false;
    for (int steps = 0; session.state.seats[seat].phase != Phase::Finished; ++steps)
    {
        ASSERT_LT(steps, 100);
        const std::uint32_t before = session.state.pages.rows[seat];
        const bool inDecode = session.state.seats[seat].phase == Phase::Decode;
        session.run();
        if (!inDecode) continue;
        ASSERT_EQ(session.step.decode_rows, 1u);
        if (kContext - before >= kBlock)
        {
            EXPECT_GT(session.step.drafts[0], 0u);
            EXPECT_LE(before, kContext - kBlock);
            sawBlockDraft = true;
        }
        else
        {
            EXPECT_EQ(session.step.drafts[0], 0u);
            sawZeroDraftNearEnd = true;
        }
    }
    EXPECT_TRUE(sawBlockDraft);
    EXPECT_TRUE(sawZeroDraftNearEnd);
    EXPECT_EQ(session.result(seat), alone(request, false));
}

TEST(Test__ServingStepRulesReplay, PiecesHaveCapturedSizesAndDependOnTheRequestAlone)
{
    for (std::uint32_t tokens = 1; tokens <= 120; ++tokens)
    {
        const auto cut = [&](bool company) {
            ToySession session(3, 30);
            if (company) { session.start(2, {{7}, 100, {}}, ~0u); session.run(); }
            const auto seat = session.start(1, {std::vector<std::int32_t>(tokens, 5), 1, {}}, 1).value();
            std::vector<std::uint32_t> all;
            for (std::uint32_t done = 0; session.state.seats[seat].phase == Phase::Prompt;)
            {
                session.run();
                EXPECT_EQ(session.step.prompt.position, done);
                EXPECT_LE(session.step.prompt.rows, kMostRows);
                for (const auto rows : session.pieces) EXPECT_EQ(rows & (rows - 1), 0u) << "no captured body for " << rows;
                all.insert(all.end(), session.pieces.begin(), session.pieces.end());
                done += session.step.prompt.rows;
                EXPECT_EQ(session.step.prompt_ends != 0, done == tokens);
            }
            return all;
        };
        const auto alone = cut(false);
        ASSERT_EQ(std::accumulate(alone.begin(), alone.end(), 0u), tokens) << "padded or missing rows";
        ASSERT_EQ(alone, cut(true));
    }
}

TEST(Test__ServingStepRulesReplay, RequestsNeverWaitForEachOtherInACircle)
{
    // Two requests of ten pages each and twelve pages in all: both fit half, neither may take the page that the other needs to end.
    ToySession session(2, 12);
    for (int id = 1; id <= 2; ++id) session.start(id, {std::vector<std::int32_t>(16, id), 145, {}}, ~0u);
    int steps = 0;
    for (; session.run(); ++steps) ASSERT_LT(steps, 1000);
    for (int seat = 0; seat < 2; ++seat)
    {
        EXPECT_EQ(session.state.seats[seat].phase, Phase::Finished);
        EXPECT_EQ(session.state.seats[seat].outputs(), 145u);
    }
}

TEST(Test__ServingStepRulesReplay, ARequestWithoutPermissionWaitsAndOthersContinue)
{
    ToySession session(2, 20);
    session.start(1, {{1, 2, 3}, 5, {}}, 0);
    session.start(2, {{4, 5, 6}, 5, {}}, ~0u);
    for (int i = 0; i < 20; ++i) session.run();
    EXPECT_EQ(session.state.seats[0].outputs(), 0u);
    EXPECT_EQ(session.state.seats[0].phase, Phase::Ready) << "a client may wait for the prompt before it asks for output";
    EXPECT_EQ(session.state.pages.rows[0], 3u);
    EXPECT_EQ(session.state.seats[1].phase, Phase::Finished) << "a waiting request must not block a younger one";
    EXPECT_TRUE(permit(session.state, 0, 1, 2));
    while (session.run()) {}
    EXPECT_EQ(session.state.seats[0].outputs(), 2u);
}

TEST(Test__ServingStepRulesReplay, WaitingForPermissionDoesNotChangeTheTokens)
{
    const auto play = [](std::uint32_t at_once) {
        ToySession session(1, 20);
        session.start(1, {std::vector<std::int32_t>(40, 7), 12, {}}, at_once);
        while (session.run() || session.state.seats[0].runs()) permit(session.state, 0, 1, 1 + at_once % 3);
        return std::vector<std::int32_t>(&tokenAt(session.state, 0, 40), &tokenAt(session.state, 0, 52));
    };
    const auto free = play(~0u);
    for (const std::uint32_t permitted : {0u, 1u, 5u}) EXPECT_EQ(play(permitted), free) << permitted;
}

TEST(Test__ServingStepRulesReplay, OutputsOfTheHostReplaceDrawnOnes)
{
    for (const std::uint32_t before : {0u, 1u, 4u})
    {
        ToySession session(1, 20);
        session.start(1, {{1, 2, 3}, 12, {90}}, before);
        while (session.run()) {}
        Seat &seat = session.state.seats[0];
        ASSERT_EQ(seat.outputs(), before);
        const std::uint32_t at = seat.tokens;
        for (std::uint32_t i = 0; i < 3; ++i) tokenAt(session.state, 0, at + i) = 90 + i + 1;
        EXPECT_FALSE(force(session.state, 0, 2, at + 3)) << "another request";
        EXPECT_FALSE(force(session.state, 0, 1, at)) << "nothing new";
        EXPECT_TRUE(force(session.state, 0, 1, at + 3));
        while (session.run()) {}
        EXPECT_EQ(seat.outputs(), before + 3) << "they need no permission and use none up";
        for (std::uint32_t i = 0; i < 3; ++i) EXPECT_EQ(tokenAt(session.state, 0, at + i), static_cast<std::int32_t>(91 + i));
        EXPECT_EQ(session.state.pages.rows[0], seat.tokens - 1u) << "the last output is not fed";
        tokenAt(session.state, 0, seat.tokens) = 90;
        EXPECT_TRUE(force(session.state, 0, 1, seat.tokens + 1));
        while (session.run()) {}
        EXPECT_EQ(seat.finish, Finish::Stop) << "a stop token ends the request, whoever chose it";
    }
}

TEST(Test__ServingStepRulesReplay, EveryShapeHasItsOwnBody)
{
    std::map<std::uint32_t, std::uint32_t> rows_of;
    constexpr std::uint32_t kSeats = 6, kMost = 512;
    State s{};
    s.seat_count = kSeats;
    s.most_chunk_rows = kMost;
    s.most_body_rows = kMaxBodyRows;
    const BodyLimits limits = bodyLimits(s);
    for (std::uint32_t rows = 1; rows <= kSeats; ++rows) EXPECT_TRUE(rows_of.emplace(decodeBody(s, rows, 0), rows).second);
    for (std::uint32_t rows = 2; rows <= kMost; rows *= 2) EXPECT_TRUE(rows_of.emplace(pieceBody(limits, rows), rows).second);
    EXPECT_EQ(pieceBody(limits, 1), decodeBody(s, 1, 0)) << "one row of one request is the same work";
    // Bodies that count their rows: each piece has the smallest one that holds it, a single row as well.
    const BodyLimits counted{.seats = 3, .most_rows = 6, .most_chunk_rows = 512, .counted_pieces = 64};
    EXPECT_EQ(plainBodyCount(counted), 3u + 4u);
    for (const auto [rows, body] : {std::pair{1u, 3u}, {2u, 3u}, {64u, 3u}, {65u, 4u}, {128u, 4u}, {129u, 5u}, {512u, 6u}}) EXPECT_EQ(pieceBody(counted, rows), body) << rows << " rows";
    EXPECT_EQ(rows_of.size(), bodyCount(limits, 0));
    EXPECT_EQ(rows_of.rbegin()->first + 1, bodyCount(limits, 0)) << "no gap";
    EXPECT_EQ(bodyCount(limits, 0), 15u);
    // Drafts put their bodies behind those.
    s.most_drafts = 2;
    for (std::uint32_t drafts = 1; drafts <= s.most_drafts; ++drafts)
        for (std::uint32_t requests = 1; requests <= mostRequests(limits, drafts + 1); ++requests) EXPECT_TRUE(rows_of.emplace(decodeBody(s, requests, drafts), 0).second);
    const auto model = rows_of;
    for (std::uint32_t requests = 1; requests <= kSeats; ++requests) EXPECT_TRUE(rows_of.emplace(draftBody(s, requests), 0).second);
    for (const auto &[body, rows] : model) EXPECT_TRUE(rows_of.emplace(followingBody(s, body), 0).second) << "the KV of the predictor behind body " << body;
    EXPECT_EQ(rows_of.size(), bodyCount(limits, 2));
    EXPECT_EQ(rows_of.rbegin()->first + 1, bodyCount(limits, 2)) << "no gap";
    EXPECT_EQ(caseCount(s), 60u); // 32 rows fit all 6 seats with two drafts.
    // A predictor that gives all drafts of a request at once has one body for that, in the same place.
    s.block_drafts = 1;
    auto blocks = model;
    EXPECT_TRUE(blocks.emplace(draftBody(s, 1), 0).second);
    for (const auto &[body, rows] : model) EXPECT_TRUE(blocks.emplace(followingBody(s, body), 0).second);
    EXPECT_EQ(blocks.size(), caseCount(s));
    EXPECT_EQ(blocks.rbegin()->first + 1, caseCount(s)) << "no gap";
    EXPECT_EQ(caseCount(s), 60u - (kSeats - 1u));
}

TEST(Test__ServingStepRulesReplay, LongWindowsGiveTheSameAsShortOnes)
{
    std::mt19937 random(3);
    const auto requests = randomRequests(random, 3);
    const auto play = [&](std::uint32_t steps) {
        ToySession session(3, 40);
        for (std::size_t i = 0; i < requests.size(); ++i) session.start(i + 1, requests[i], ~0u);
        while (session.run(steps)) {}
        return std::vector{session.result(0), session.result(1), session.result(2)};
    };
    const auto one = play(1);
    for (const std::uint32_t steps : {2u, 7u, 1000u}) EXPECT_EQ(play(steps), one) << steps;
}

TEST(Test__ServingStepRulesReplay, CommandsForAnotherRequestChangeNothing)
{
    ToySession session(1, 10);
    session.start(7, {{1, 2, 3}, 5, {}}, ~0u);
    session.run();
    EXPECT_FALSE(cancel(session.state, 0, 6));
    EXPECT_FALSE(permit(session.state, 0, 6, 1));
    EXPECT_FALSE(release(session.state, 0, 7)) << "still running";
    EXPECT_TRUE(cancel(session.state, 0, 7));
    EXPECT_FALSE(cancel(session.state, 0, 7));
    EXPECT_EQ(session.state.seats[0].finish, Finish::Cancelled);
    EXPECT_EQ(session.state.pages.free_count, 10u);
    EXPECT_FALSE(session.run());
    EXPECT_TRUE(release(session.state, 0, 7));
    EXPECT_EQ(session.state.seats[0].phase, Phase::Empty);
}

TEST(Test__ServingStepRulesReplay, AFullContextEndsWithItsLength)
{
    ToySession session(1, kContext / kPageRows);
    session.start(1, {std::vector<std::int32_t>(kContext - 2, 3), 1000, {}}, ~0u);
    while (session.run()) {}
    EXPECT_EQ(session.state.seats[0].finish, Finish::Length);
    EXPECT_EQ(session.state.seats[0].outputs(), 3u) << "two outputs are fed again, the third needs no row";
}

/** @brief A session whose requests can start with pages of others. */
/** @test More requests than one body can have run in several turns of the same step. */
TEST(Test__ServingStepRulesReplay, ManyRequestsShareAStepInSeveralTurns)
{
    std::mt19937 random(5);
    auto requests = randomRequests(random, 40);
    for (auto &r : requests) { r.prompt.resize(1 + r.prompt.size() % 12); r.max_output = 100; r.stop.clear(); } // All decode at the same time.
    // Verify multi-turn wave splitting across both narrow sub-bodies and the full 64-row wire capacity.
    for (const auto &[drafts, body_rows] : {std::pair{2u, kMaxBodyRows}, {0u, 32u}, {2u, 32u}, {0u, 8u}, {2u, 8u}, {0u, 6u}, {2u, 6u}, {0u, 1u}})
    {
        SCOPED_TRACE(testing::Message() << drafts << " drafts, bodies of " << body_rows);
        ToySession session(40, 400);
        session.state.most_drafts = drafts;
        session.state.most_body_rows = body_rows;
        session.recurrent = true;
        for (std::size_t i = 0; i < requests.size(); ++i) ASSERT_TRUE(session.start(i + 1, requests[i], ~0u));
        std::uint32_t most = 0;
        while (session.run()) most = std::max(most, session.step.decode_rows);
        EXPECT_GT(most, body_rows / (drafts + 1u)) << "one step was meant to be too large for a body";
        EXPECT_EQ(session.most_rows, body_rows / (drafts + 1u) * (drafts + 1u)) << "the largest body is used";
        for (std::uint32_t seat = 0; seat < 40; ++seat) EXPECT_EQ(session.result(seat), alone(requests[seat], true)) << "request " << seat;
    }
}

class ReusingSession : public ToySession
{
public:
    /** @param slots Checkpoints of recurrent state; zero for a model without it. */
    ReusingSession(std::uint32_t seats, std::uint32_t frames, std::uint32_t slots = 0)
        : ToySession(seats, frames, 7), kept_(frames), known_(frames * kPageRows), buckets_(16), slots_(slots), keys_(seats * kContext / kPageRows)
    {
        recurrent = slots != 0;
        // A hidden row belongs to a saved state like recurrent state, so a model with a predictor can reuse prefixes only with slots.
        state.most_drafts = slots ? 2u : 0u;
        state.prefixes = {kept_.data(), known_.data(), buckets_.data(), 16u, 0u, 0u, slots_.data(), slots, recurrent};
        state.page_keys = keys_.data();
    }
    std::optional<std::uint32_t> admitWith(std::uint64_t id, const Request &r, std::uint64_t domain, std::uint64_t hash_mask = ~0ull)
    {
        const auto seat = start(id, r, ~0u);
        if (!seat) return seat;
        state.seats[*seat].domain = domain;
        std::uint64_t key = domain;
        for (std::uint32_t page = 0; (page + 1) * kPageRows <= r.prompt.size(); ++page)
            keys_[*seat * kContext / kPageRows + page] = (key = pageKey(key, &r.prompt[page * kPageRows], kPageRows)) & hash_mask;
        return seat;
    }
    /** @brief Count everything again and compare it with the counters. */
    void expectConsistent()
    {
        std::vector<std::uint32_t> holders(state.pages.frame_count);
        for (std::uint32_t seat = 0; seat < state.seat_count; ++seat)
            for (std::uint32_t page = 0; page < pagesFor(state.pages, state.pages.rows[seat]); ++page) ++holders[entryOf(state.pages, seat, page).index()];
        std::uint32_t kept = 0, idle = 0, free = 0;
        std::vector<std::uint32_t> children(state.pages.frame_count);
        for (std::uint32_t frame = 0; frame < state.pages.frame_count; ++frame)
        {
            const auto &f = state.pages.frames[frame];
            ASSERT_EQ(f.assigned ? f.holders : 0u, holders[frame] + f.kept) << "holders of frame " << frame;
            kept += f.kept;
            idle += f.kept && f.holders == 1u;
            free += !f.assigned;
            if (f.kept && kept_[frame].parent)
            {
                const std::uint32_t parent = kept_[frame].parent - 1u;
                ++children[parent];
                ASSERT_TRUE(state.pages.frames[parent].kept);
                ASSERT_GE(state.pages.frames[parent].holders, f.holders) << "who holds a kept page holds the pages before it";
            }
        }
        for (std::uint32_t frame = 0; frame < state.pages.frame_count; ++frame) ASSERT_EQ(kept_[frame].children, children[frame]);
        for (std::uint32_t slot = 0; slot < slots_.size(); ++slot)
            if (slots_[slot]) { ASSERT_EQ(kept_[slots_[slot] - 1].checkpoint, slot + 1); ASSERT_TRUE(state.pages.frames[slots_[slot] - 1].kept); }
        ASSERT_EQ(state.prefixes.kept, kept);
        ASSERT_EQ(state.pages.idle, idle);
        ASSERT_EQ(state.pages.free_count, free);
        ASSERT_EQ(state.pages.refused, 0u);
    }

private:
    std::vector<KeptPage> kept_;
    std::vector<std::int32_t> known_;
    std::vector<std::uint32_t> buckets_, slots_;
    std::vector<std::uint64_t> keys_;
};

TEST(Test__ServingStepRulesReplay, ReusedPrefixesGiveTheTokensOfAColdPrompt)
{
    // A mask of 3 makes nearly all keys collide. With slots the model has recurrent state.
    for (const auto &[mask, slots] : {std::pair{~0ull, 0u}, {3ull, 0u}, {~0ull, 6u}, {~0ull, 1u}})
    {
        std::mt19937 random(31);
        std::vector<std::vector<std::int32_t>> common(5);
        for (auto &c : common) for (int i = 0; i < 100; ++i) c.push_back(random() % 97);
        for (int i = 0; i < 40; ++i) common[1][i] = common[0][i]; // Two trees with one root.
        ReusingSession session(4, 24, slots);
        std::map<std::uint64_t, Request> all;
        std::map<std::uint32_t, std::uint64_t> running;
        std::uint64_t id = 0, cached = 0, prompts = 0;
        for (int turn = 0; turn < 4000; ++turn)
        {
            if (random() % 3 == 0)
            {
                Request r;
                const auto &c = common[random() % common.size()];
                r.prompt.assign(c.begin(), c.begin() + 1 + random() % c.size());
                for (int n = random() % 20; n; --n) r.prompt.push_back(random() % 97);
                r.max_output = 1 + random() % 30;
                if (const auto seat = session.admitWith(id + 1, r, 9, mask)) { all[++id] = r; running[*seat] = id; }
            }
            session.run(1 + random() % 3);
            ASSERT_NO_FATAL_FAILURE(session.expectConsistent()) << "turn " << turn;
            for (auto it = running.begin(); it != running.end();)
            {
                if (session.state.seats[it->first].phase != Phase::Finished) { ++it; continue; }
                const auto result = session.result(it->first);
                ASSERT_EQ(result, alone(all[it->second], slots != 0)) << "request " << it->second << " with " << slots << " slots";
                cached += session.state.seats[it->first].cached_tokens;
                prompts += all[it->second].prompt.size();
                ASSERT_TRUE(release(session.state, it->first, it->second));
                it = running.erase(it);
            }
        }
        EXPECT_GT(id, 300u);
        // Random cuts of common texts seldom end at the same page, which recurrent state needs.
        EXPECT_GT(cached * (slots ? 40 : 4), prompts) << cached << " of " << prompts << " prompt tokens came from the index";
    }
}

/**
 * @test Rows from a lower tier replace computed ones: any part of a prompt, in portions, together with what the pool has
 * already, or the whole prompt with its first output. When the host loses them the request computes its prompt.
 */
TEST(Test__ServingStepRulesReplay, StagedRowsGiveTheTokensOfAColdPrompt)
{
    for (const std::uint32_t slots : {0u, 6u, 1u})
    {
        std::mt19937 random(53 + slots);
        std::vector<std::vector<std::int32_t>> common(4);
        for (auto &c : common) for (int i = 0; i < 120; ++i) c.push_back(random() % 97);
        ReusingSession session(4, 24, slots);
        session.state.staging_rows = 3 * kPageRows;
        std::map<std::uint64_t, Request> all;
        std::map<std::uint32_t, std::uint64_t> running;
        std::uint64_t id = 0;
        std::uint32_t lost = 0, whole = 0, portions = 0;
        for (int turn = 0; turn < 4000; ++turn)
        {
            if (random() % 3 == 0)
            {
                Request r;
                const auto &c = common[random() % common.size()];
                r.prompt.assign(c.begin(), c.begin() + 1 + random() % c.size());
                if (random() % 2) for (int n = random() % 20; n; --n) r.prompt.push_back(random() % 97);
                r.max_output = 1 + random() % 30;
                const std::uint32_t size = r.prompt.size(), pages = (size - 1) / kPageRows;
                const std::uint32_t loadable = random() % 4 == 0 ? size : random() % 3 && pages ? (1 + random() % pages) * kPageRows : 0u;
                if (const auto seat = session.admitWith(id + 1, r, 9))
                {
                    session.state.seats[*seat].loadable = loadable;
                    all[++id] = r;
                    running[*seat] = id;
                    whole += loadable == size;
                }
            }
            // The host answers one request at a time: the staging memory is there once.
            for (std::uint32_t seat = 0; seat < session.state.seat_count; ++seat)
            {
                const Seat &to = session.state.seats[seat];
                if (to.phase != Phase::Prompt || !to.asks) continue;
                const auto &prompt = all[to.id].prompt;
                const std::uint32_t from = to.asks - 1u, rows = random() % 12 ? std::min(to.loadable - from, session.state.staging_rows) : 0u;
                EXPECT_FALSE(stage(session.state, seat, to.id, from + 1u, rows)) << "not what it asked for";
                session.staged = {seat, from, {prompt.begin() + from, prompt.begin() + from + rows}, 5u, 0};
                for (std::uint32_t i = 0; i < from + rows; ++i) session.staged.state = session.staged.state * 33 + static_cast<std::uint32_t>(prompt[i]);
                if (from + rows == prompt.size()) session.staged.output = alone({prompt, 1, {}}, slots != 0).output.at(0);
                lost += rows == 0;
                portions += rows != 0;
                ASSERT_TRUE(stage(session.state, seat, to.id, from, rows));
                break;
            }
            session.run(1 + random() % 3);
            ASSERT_NO_FATAL_FAILURE(session.expectConsistent()) << "turn " << turn;
            for (auto it = running.begin(); it != running.end();)
            {
                if (session.state.seats[it->first].phase != Phase::Finished) { ++it; continue; }
                ASSERT_EQ(session.result(it->first), alone(all[it->second], slots != 0)) << "request " << it->second << " with " << slots << " slots";
                ASSERT_TRUE(release(session.state, it->first, it->second));
                it = running.erase(it);
            }
        }
        EXPECT_GT(id, 300u);
        EXPECT_GT(lost, 10u);
        EXPECT_GT(whole, 50u);
        EXPECT_GT(portions, 200u);
        EXPECT_GT(session.loaded, 4000u);
    }
}

/**
 * @test A pool that is far too small for its requests: the youngest gives way, returns, and gives the tokens it gives alone.
 *
 * Without room in the lower tier nobody is suspended, and they wait for each other as before. All of them finish.
 */
TEST(Test__ServingStepRulesReplay, SuspendedRequestsGiveTheTokensTheyGiveAlone)
{
    struct Case { std::uint32_t frames, room, slots; bool reuses; };
    for (const Case c : {Case{12, 40, 0, true}, {12, 40, 6, true}, {10, 40, 6, true}, {12, 14, 6, true}, {12, 40, 0, false}, {12, 0, 6, true}})
    {
        SCOPED_TRACE(std::to_string(c.frames) + " frames, room for " + std::to_string(c.room) + ", " + std::to_string(c.slots) + " slots");
        std::mt19937 random(97 + c.frames + c.room + c.slots);
        std::vector<std::int32_t> common;
        for (int i = 0; i < 60; ++i) common.push_back(random() % 97);
        ReusingSession session(4, c.frames, c.slots);
        if (!c.reuses) session.state.prefixes = {};
        session.state.staging_rows = 3 * kPageRows;
        session.state.away_pages = c.room;
        std::map<std::uint64_t, Request> all;
        std::map<std::uint32_t, std::uint64_t> running;
        struct Copy { std::uint32_t first; std::vector<std::int32_t> rows; std::uint32_t state; };
        std::map<std::uint64_t, Copy> copies;
        std::uint64_t id = 0;
        std::uint32_t suspensions = 0, more = 0, cancelled = 0;
        int idle = 0;
        for (int turn = 0; turn < 6000 || !running.empty(); ++turn)
        {
            if (turn < 6000 && random() % 2 == 0)
            {
                Request r;
                if (random() % 3 == 0) r.prompt.assign(common.begin(), common.begin() + 1 + random() % common.size());
                for (int n = 1 + random() % 60; n; --n) r.prompt.push_back(random() % 97);
                r.max_output = 1 + random() % 40;
                const std::uint32_t size = r.prompt.size(), pages = (size - 1) / kPageRows;
                if (const auto seat = session.admitWith(id + 1, r, 9))
                {
                    // Some prompts are in the lower tier already, in part or as a whole.
                    session.state.seats[*seat].loadable = random() % 5 == 0 ? size : random() % 3 == 0 && pages ? (1 + random() % pages) * kPageRows : 0u;
                    all[++id] = r;
                    running[*seat] = id;
                }
            }
            // The staging memory is there once: the oldest request that asks gets it, unless an older one still has rows in it.
            const std::uint32_t asks = seatByAge(session.state, true, [&](std::uint32_t i) { return session.state.seats[i].asks || session.state.seats[i].staged_rows; });
            bool staged = false;
            for (std::uint32_t seat = 0; seat < session.state.seat_count; ++seat)
            {
                Seat &to = session.state.seats[seat];
                if (to.phase == Phase::Leaving && random() % 3) // A copy can take longer than a window.
                {
                    auto [rows, state] = session.copyOf(seat);
                    auto &copy = copies[to.id];
                    more += to.copied != to.away_rows;
                    if (to.copied == to.away_rows) copy = {0u, {}, state};
                    rows.insert(rows.end(), copy.rows.begin(), copy.rows.end()); // Those that left earlier are behind them.
                    copy.first = to.stays * kPageRows;
                    copy.rows = rows;
                    ASSERT_TRUE(leave(session.state, seat, to.id, copy.first));
                    ++suspensions;
                }
                else if (to.phase == Phase::Away && to.asks && seat == asks)
                {
                    const auto &copy = copies.at(to.id);
                    const std::uint32_t from = to.asks - 1u, rows = std::min(to.away_rows - from, session.state.staging_rows);
                    ASSERT_GE(from, copy.first);
                    session.staged = {seat, from, {copy.rows.begin() + (from - copy.first), copy.rows.begin() + (from - copy.first + rows)}, copy.state, 0};
                    ASSERT_TRUE(stage(session.state, seat, to.id, from, rows));
                    staged = true;
                }
                else if (to.phase == Phase::Prompt && to.asks && seat == asks)
                {
                    const auto &prompt = all[to.id].prompt;
                    const std::uint32_t from = to.asks - 1u, rows = random() % 12 ? std::min(to.loadable - from, session.state.staging_rows) : 0u;
                    session.staged = {seat, from, {prompt.begin() + from, prompt.begin() + from + rows}, 5u, 0};
                    for (std::uint32_t i = 0; i < from + rows; ++i) session.staged.state = session.staged.state * 33 + static_cast<std::uint32_t>(prompt[i]);
                    if (from + rows == prompt.size()) session.staged.output = alone({prompt, 1, {}}, c.slots != 0).output.at(0);
                    ASSERT_TRUE(stage(session.state, seat, to.id, from, rows));
                    staged = true;
                }
                else if (to.suspended() && random() % 60 == 0)
                {
                    ASSERT_TRUE(cancel(session.state, seat, to.id));
                    ++cancelled;
                }
            }
            idle = session.run(1 + random() % 3) || staged ? 0 : idle + 1;
            const auto waits = [&] {
                std::string text = "nobody can go on: " + std::to_string(session.state.pages.free_count) + " free, " + std::to_string(session.state.pages.idle) + " idle";
                for (std::uint32_t i = 0; i < session.state.seat_count; ++i)
                {
                    const Seat &w = session.state.seats[i];
                    text += "\n  order " + std::to_string(w.order) + " phase " + std::to_string(int(w.phase)) + " rows " + std::to_string(session.state.pages.rows[i]) + " prompt " +
                            std::to_string(w.prompt_tokens) + " tokens " + std::to_string(w.tokens) + " away " + std::to_string(w.away_rows) + " asks " + std::to_string(w.asks) + " staged " +
                            std::to_string(w.staged_rows) + " needs " + std::to_string(growthOf(session.state, i));
                }
                return text;
            };
            ASSERT_LT(idle, 60) << waits();
            if (c.reuses) ASSERT_NO_FATAL_FAILURE(session.expectConsistent()) << "turn " << turn;
            for (auto it = running.begin(); it != running.end();)
            {
                const Seat &to = session.state.seats[it->first];
                if (to.phase != Phase::Finished) { ++it; continue; }
                if (to.finish != Finish::Cancelled) { ASSERT_EQ(session.result(it->first), alone(all[it->second], c.slots != 0)) << "request " << it->second; }
                copies.erase(to.id);
                ASSERT_TRUE(release(session.state, it->first, it->second));
                it = running.erase(it);
            }
        }
        EXPECT_GT(id, 300u);
        if (c.room) { EXPECT_GT(suspensions, 60u); EXPECT_GT(more, 2u) << "a request that is away gives up more"; EXPECT_GT(cancelled, 2u); }
        else { EXPECT_EQ(suspensions, 0u); }
        EXPECT_EQ(session.accepted > 300, c.slots != 0);
    }
}

TEST(Test__ServingStepRulesReplay, OnlyTheSameTokensInTheSameDomainShareAPage)
{
    ReusingSession session(1, 20);
    auto cachedOf = [&, id = std::uint64_t{0}](std::vector<std::int32_t> prompt, std::uint64_t domain, std::uint64_t mask = ~0ull) mutable {
        EXPECT_TRUE(session.admitWith(++id, {prompt, 1, {}}, domain, mask));
        while (session.run()) {}
        const auto cached = session.state.seats[0].cached_tokens;
        EXPECT_TRUE(release(session.state, 0, id));
        session.expectConsistent();
        return cached;
    };
    std::vector<std::int32_t> prompt(50, 3);
    EXPECT_EQ(cachedOf(prompt, 1), 0u);
    EXPECT_EQ(cachedOf(prompt, 1), 48u) << "three full pages";
    EXPECT_EQ(cachedOf(prompt, 2), 0u) << "another trust domain";
    prompt[20] = 4;
    EXPECT_EQ(cachedOf(prompt, 1), 16u) << "the second page differs";
    prompt.resize(48);
    EXPECT_EQ(cachedOf(prompt, 1), 32u) << "one token has to be computed for the first output";
    // Equal keys for everything: the tokens decide.
    std::vector<std::int32_t> other(50, 5);
    EXPECT_EQ(cachedOf(other, 7, 0), 0u);
    other[0] = 6;
    EXPECT_EQ(cachedOf(other, 7, 0), 0u);
}

TEST(Test__ServingStepRulesReplay, RecurrentStateIsReusedOnlyWhereItWasSaved)
{
    ReusingSession session(1, 40, 2);
    std::uint64_t id = 0;
    const auto play = [&](std::vector<std::int32_t> prompt) {
        const Request r{prompt, 5, {}};
        EXPECT_TRUE(session.admitWith(++id, r, 1));
        while (session.run()) {}
        EXPECT_EQ(session.result(0), alone(r, true));
        const auto cached = session.state.seats[0].cached_tokens;
        EXPECT_TRUE(release(session.state, 0, id));
        session.expectConsistent();
        return cached;
    };
    std::vector<std::int32_t> prompt(70, 3), shorter(prompt.begin(), prompt.begin() + 50), longer = prompt;
    longer.resize(100, 8);
    EXPECT_EQ(play(prompt), 0u);
    EXPECT_EQ(play(prompt), 64u);
    EXPECT_EQ(play(shorter), 0u) << "its pages are there, but the state was saved after 64 tokens only";
    EXPECT_EQ(play(shorter), 48u);
    EXPECT_EQ(play(longer), 64u) << "a longer prompt starts at the last saved state";
    EXPECT_EQ(play(shorter), 0u) << "two slots: the state used longest ago is gone, its pages are not enough";
}

TEST(Test__ServingStepRulesReplay, SparseFrontiersNeverEvictActivePromptTailsOrThrashSlotZero)
{
    using namespace llaminar2::serving_pages;
    constexpr std::uint32_t kFrames = 8u, kSlots = 2u;
    std::vector<FrameRecord> frames(kFrames);
    for (auto &f : frames) { f.kept = 1u; f.holders = 2u; } // Active pages held by running seats + index.
    PagePool pool{};
    pool.frames = frames.data();
    pool.frame_count = kFrames;
    std::vector<KeptPage> pages(kFrames);
    std::vector<std::uint32_t> slots(kSlots, kNoEntry);
    PrefixIndex index{};
    index.page = pages.data();
    index.slot = slots.data();
    index.slots = kSlots;
    index.clock = 10u;

    // 1. Two active prompt tails occupy both checkpoint slots with strictly increasing clocks.
    const std::uint32_t s1 = takeCheckpoint(pool, index, 1u, /*sparse=*/false);
    const std::uint32_t s2 = takeCheckpoint(pool, index, 2u, /*sparse=*/false);
    EXPECT_EQ(s1, 1u);
    EXPECT_EQ(s2, 2u);
    EXPECT_GT(pages[1].restored, pages[0].restored) << "consecutive saves must advance clock to avoid slot-0 thrashing";

    // 2. An optional sparse frontier must NOT evict either active prompt tail.
    EXPECT_EQ(takeCheckpoint(pool, index, 3u, /*sparse=*/true), 0u);
    EXPECT_EQ(pages[0].checkpoint, 1u);
    EXPECT_EQ(pages[1].checkpoint, 2u);

    // 3. Another active prompt tail DOES take the oldest active tail (LRU, not fixed slot 0).
    EXPECT_EQ(takeCheckpoint(pool, index, 3u, /*sparse=*/false), 1u); // Evicts entry 1 (older).
    EXPECT_EQ(pages[0].checkpoint, 0u);
    EXPECT_EQ(pages[1].checkpoint, 2u);
    EXPECT_EQ(pages[2].checkpoint, 1u);
    EXPECT_EQ(takeCheckpoint(pool, index, 4u, /*sparse=*/false), 2u); // Evicts entry 2 (now older than 3).
    EXPECT_EQ(pages[1].checkpoint, 0u);
    EXPECT_EQ(pages[2].checkpoint, 1u);
    EXPECT_EQ(pages[3].checkpoint, 2u);

    // 4. Once entry 3 becomes idle (holders == 1), a sparse frontier takes the idle slot cleanly,
    //    and an active unshared sparse slot yields before an active shared sparse slot or active tail.
    frames[2].holders = 1u;
    EXPECT_EQ(takeCheckpoint(pool, index, 5u, /*sparse=*/true), 1u); // Takes idle slot 1; entry 4 (active tail) stays.
    EXPECT_EQ(pages[3].checkpoint, 2u);
    EXPECT_EQ(pages[4].checkpoint, 1u);
    EXPECT_EQ(pages[4].checkpoint_sparse, 1u);

    // Entry 5 is active unshared sparse (holders == 2); entry 6 (sparse) evicts it without touching active tail entry 4.
    EXPECT_EQ(takeCheckpoint(pool, index, 6u, /*sparse=*/true), 1u);
    EXPECT_EQ(pages[3].checkpoint, 2u);
    EXPECT_EQ(pages[5].checkpoint, 1u);
    EXPECT_EQ(pages[4].checkpoint, 0u);
    EXPECT_EQ(pages[4].checkpoint_sparse, 0u);

    // 5. Proven-shared sparse frontier (reused via noteCheckpointReuse / second hit) outlives active prompt tails
    //    while active, demotes shallower proven-shared ancestors on the same chain, and ages out cleanly once idle.
    frames[5].holders = 2u;
    pages[5].parent = 5u; // Chain: entry 5 (shallower) -> entry 6 (deeper).
    pages[5].checkpoint_sparse = 1u;
    EXPECT_EQ(takeCheckpoint(pool, index, 6u, /*sparse=*/true), 0u); // Second seat hits entry 6 -> promoted to 2u.
    EXPECT_EQ(pages[5].checkpoint_sparse, 2u);
    // Entry 7 (active prompt tail) evicts older active prompt tail entry 4 (slot 2), NOT proven-shared entry 6 (slot 1)!
    EXPECT_EQ(takeCheckpoint(pool, index, 7u, /*sparse=*/false), 2u);
    EXPECT_EQ(pages[5].checkpoint, 1u);
    EXPECT_EQ(pages[6].checkpoint, 2u);
    EXPECT_EQ(pages[3].checkpoint, 0u);
    // Once entry 6 becomes idle (holders == 1), it yields normally to LRU so it never leaks across workloads.
    frames[5].holders = 1u;
    EXPECT_EQ(takeCheckpoint(pool, index, 8u, /*sparse=*/false), 1u);
    EXPECT_EQ(pages[5].checkpoint, 0u);
    EXPECT_EQ(pages[7].checkpoint, 1u);

    // Promoting an existing sparse checkpoint to a prompt tail updates its kind and clock in place without copying.
    pages[7].checkpoint_sparse = 1u;
    const std::uint64_t before_clock = pages[7].restored;
    EXPECT_EQ(takeCheckpoint(pool, index, 8u, /*sparse=*/false), 0u);
    EXPECT_EQ(pages[7].checkpoint, 1u);
    EXPECT_EQ(pages[7].checkpoint_sparse, 0u);
    EXPECT_GT(pages[7].restored, before_clock);
}

TEST(Test__ServingStepRulesReplay, StatesAreSavedWhereTheCPUPoolSavesThem)
{
    for (const int page : {16, 48, 64, 256})
        for (const int prompt : {1, 16, 17, 100, 512, 513, 1024, 1025, 2048, 2049, 4096, 4097, 5000, 8192, 8193, 40000, 65537})
        {
            State s{};
            Seat seat{};
            seat.prompt_tokens = prompt;
            s.seats = &seat;
            s.pages.page_rows = page;
            s.prefixes.buckets = 1;
            s.prefixes.needs_checkpoint = true;
            std::vector<int> got;
            for (std::uint32_t at = 0; (at = nextCheckpoint(s, 0, at));) got.push_back(static_cast<int>(at));
            EXPECT_EQ(got, (llaminar2::PooledCheckpointPolicy{.page_tokens = page}.boundaries(prompt, 0))) << "page " << page << ", prompt " << prompt;
        }
}

TEST(Test__ServingStepRulesReplay, PressureTakesTheOldestPrefixFromItsEnd)
{
    ReusingSession session(1, 12);
    std::uint64_t id = 0;
    const auto play = [&](std::int32_t token, std::uint32_t length) {
        EXPECT_TRUE(session.admitWith(++id, {std::vector<std::int32_t>(length, token), 1, {}}, 1));
        while (session.run()) {}
        const auto cached = session.state.seats[0].cached_tokens;
        EXPECT_TRUE(release(session.state, 0, id));
        session.expectConsistent();
        return cached;
    };
    play(1, 81); // Five full pages each.
    play(2, 81);
    EXPECT_EQ(session.state.pages.idle, 10u);
    EXPECT_EQ(play(1, 81), 80u);
    play(3, 81); // Needs six pages, two are free: four of the second prompt go.
    EXPECT_EQ(play(1, 81), 80u) << "this one was used later";
    EXPECT_EQ(play(2, 81), 16u) << "only its first page is left";
}

TEST(Test__ServingStepRulesReplay, DynamicPolicyCapsDraftsByLiveDecodersToFitOneBody)
{
    using namespace llaminar2::serving_step;
    using namespace llaminar2::sampling_math;
    // 8 seats, most_body_rows = 8, most_drafts = 5.
    ToySession session(8, 128);
    session.state.most_body_rows = 8;
    session.state.most_drafts = 5;
    session.state.block_drafts = 5;
    session.state.batched_block_drafts = 1;
    std::vector<std::int32_t> policies(8 * kDeviceGenerationControlCount, 0);
    for (int i = 0; i < 8; ++i)
    {
        auto *p = policies.data() + i * kDeviceGenerationControlCount;
        p[kDeviceGenerationControlDepthPolicyMode] = static_cast<std::int32_t>(DeviceGenerationPolicyMode::Dynamic);
        p[kDeviceGenerationControlCurrentDraftDepth] = 5;
    }
    session.state.depth_policies = policies.data();
    const auto makeSeat = [&](std::uint64_t id) {
        Seat s{};
        s.id = id;
        s.order = static_cast<std::uint32_t>(id);
        s.prompt_tokens = 4;
        s.max_output = 32;
        s.permitted = 32;
        s.drafts = 5;
        return s;
    };
    const auto makeReady = [&](std::uint32_t seat) {
        ASSERT_TRUE(admit(session.state, seat, makeSeat(seat + 1)));
        ASSERT_TRUE(llaminar2::serving_pages::grantAppend(session.state.pages, seat, 4));
        llaminar2::serving_pages::commitAppend(session.state.pages, seat, 4);
        session.state.seats[seat].phase = Phase::Decode;
        session.state.seats[seat].tokens = 5;
        session.state.seats[seat].forced_until = 4;
    };

    // n=1: calibrated batched-draft curve with Beta(4,2) prior (~0.67) picks k=3 (1 * 4 <= 8).
    makeReady(0);
    EXPECT_EQ(draftsOf(session.state, 0, 1u), 3u);
    // n=2: picks k=2 (2 * 3 <= 8).
    makeReady(1);
    EXPECT_EQ(draftsOf(session.state, 0, 2u), 2u);
    // n=4: picks k=1 (4 * 2 <= 8).
    makeReady(2);
    makeReady(3);
    EXPECT_EQ(draftsOf(session.state, 0, 4u), 1u);
    // n=8: capped to 0 (8 * 1 = 8 <= 8, zero wasted draft forwards).
    for (std::uint32_t i = 4; i < 8; ++i) makeReady(i);
    Step step{};
    plan(session.state, step);
    EXPECT_EQ(step.decode_rows, 8u);
    for (std::uint32_t i = 0; i < 8; ++i) EXPECT_EQ(step.drafts[i], 0u);
    session.state.depth_policies = nullptr;
}

TEST(Test__ServingStepRulesReplay, CalibratedBatchedDynamicPreservesTokensAndPolicies)
{
    using namespace llaminar2::sampling_math;
    DeviceGenerationPolicy policy;
    policy.mode = DeviceGenerationPolicyMode::Dynamic;
    policy.minimum_depth = 1;
    policy.initial_depth = 2;
    policy.window_size = 4;
    policy.minimum_samples = 2;
    policy.cooldown_steps = 0;
    policy.promote_consecutive_windows = 1;
    for (const bool block : {false, true})
    {
        for (const std::uint32_t max_drafts : block ? std::vector<std::uint32_t>{5u} : std::vector<std::uint32_t>{4u, 5u})
        {
            policy.maximum_depth = static_cast<int>(max_drafts);
            ASSERT_TRUE(policy.valid());
            for (unsigned seed = 1; seed <= 15; ++seed)
            {
                std::mt19937 random(seed);
                ToySession session(8, 96, seed);
                auto &s = session.state;
                s.most_body_rows = block ? 8u : 16u;
                s.most_drafts = max_drafts;
                s.block_drafts = block ? 5u : 0u;
                session.recurrent = seed % 2;
                session.wrong_drafts = seed % 3 == 0 ? 1000000u : 1u + seed % 4;
                session.choosesDepth(policy);
                const auto requests = randomRequests(random, 8);
                for (unsigned i = 0; i < 8; ++i) ASSERT_EQ(session.start(i + 1, requests[i], ~0u), i);
                for (int steps = 0; session.run(); ++steps)
                {
                    ASSERT_LT(steps, 2000);
                    ASSERT_EQ(s.lost_policies, 0u);
                    ASSERT_EQ(s.pages.refused, 0u);
                }
                for (unsigned i = 0; i < 8; ++i)
                {
                    EXPECT_EQ(session.result(i).output, alone(requests[i], session.recurrent).output);
                    EXPECT_EQ(policyOf(s, i)[kDeviceGenerationControlErrorCode], 0);
                }
            }
        }
    }
}

TEST(Test__ServingStepRulesReplay, ExactCounterfactualCensoringAndHopCounts)
{
    using namespace llaminar2::sampling_math;
    for (unsigned c = 1; c <= 5; ++c)
        for (unsigned d = 1; d <= 5; ++d)
            for (unsigned a = 0; a <= d; ++a)
            {
                DeviceGenerationPolicy policy;
                policy.mode = DeviceGenerationPolicyMode::Dynamic;
                policy.minimum_depth = 1;
                policy.initial_depth = static_cast<int>(c);
                policy.maximum_depth = 5;
                policy.window_size = 4;
                policy.minimum_samples = 2;
                policy.cooldown_steps = 0;
                policy.promote_consecutive_windows = 1;
                ToySession session(1, 10);
                auto &s = session.state;
                s.most_drafts = 5;
                session.choosesDepth(policy);
                ASSERT_TRUE(session.start(1, {{1, 2}, 90, {}}, ~0u));
                auto *p = policyOf(s, 0);
                auto *z = p + kDeviceGenerationControlMtp2DraftConfQ0;
                observeHops(s, 0, d, a);
                learnDepth(s, 0, d, a, 1u + std::min(a, c));
                EXPECT_EQ(s.lost_policies, 0u);
                EXPECT_EQ(p[kDeviceGenerationControlErrorCode], 0);
                const bool censored = d < c && a == d;
                EXPECT_EQ(p[kDeviceGenerationControlDepthWindowVerifierRuns], censored ? 0 : 1);
                EXPECT_EQ(p[kDeviceGenerationControlDepthWindowAcceptedTokens],
                          censored ? 0 : static_cast<int>(std::min(a, c)));
                EXPECT_EQ(p[kDeviceGenerationControlDepthWindowRollbacks], (a < d && a < c) ? 1 : 0);
                EXPECT_EQ(p[kDeviceGenerationControlLastTransactionEmittedTokenCount], static_cast<int>(a + 1u));
                for (unsigned j = 0; j < 4; ++j)
                {
                    EXPECT_EQ(z[j], (j + 1 < d && j + 1 <= a) ? 1 : 0);
                    EXPECT_EQ(z[j + 4], (j < a) ? 1 : 0);
                }
            }
}

TEST(Test__ServingStepRulesReplay, InlineDynamicHarmonizesLoadScalesAndDeduplicatesProbes)
{
    using namespace llaminar2::sampling_math;
    DeviceGenerationPolicy policy;
    policy.mode = DeviceGenerationPolicyMode::Dynamic;
    policy.minimum_depth = 1;
    policy.initial_depth = 1;
    policy.maximum_depth = 5;
    policy.window_size = 4;
    policy.minimum_samples = 2;
    policy.cooldown_steps = 0;
    policy.promote_consecutive_windows = 1;

    // Inline Qwen4Exp geometry (B=16, D=5): cold prior p0=4/5=0.80 scales cleanly from N=1..16.
    ToySession session(16, 256);
    auto &s = session.state;
    s.most_body_rows = 16;
    s.most_drafts = 5;
    session.choosesDepth(policy);
    for (unsigned i = 0; i < 16; ++i)
    {
        ASSERT_EQ(session.start(i + 1, {{1, 2}, 120, {}}, ~0u), i);
        ASSERT_TRUE(grantAppend(s.pages, i, 2));
        commitAppend(s.pages, i, 2);
        auto &r = s.seats[i];
        r.phase = Phase::Decode;
        r.tokens = 3;
        // Divergent per-seat drafts would fragment findTurn() without harmonization.
        r.drafts = 1u + (i % 5u);
        const auto live = i + 1u;
        const auto k = commonDepth(s, live);
        if (live == 1u) EXPECT_EQ(k, 3u);
        else if (live == 2u) EXPECT_GE(k, 2u);
        else if (live >= 4u && live <= 8u) EXPECT_EQ(k, 1u);
        else if (live >= 12u) EXPECT_EQ(k, 0u);
    }

    // At N=16 (B=16), every k >= 1 is strictly dominated even at p=1.0 -> probe due still selects 0.
    policyOf(s, 0)[kDeviceGenerationControlTransactionCount] = 3;
    EXPECT_EQ(commonDepth(s, 16u), 0u);

    // At N=8 with staggered arrivals (clocks 7..0), oldest seat is not due -> no probe storm!
    for (unsigned i = 8; i < 16; ++i) s.seats[i].phase = Phase::Finished;
    for (unsigned i = 0; i < 8; ++i) policyOf(s, i)[kDeviceGenerationControlTransactionCount] = static_cast<int>(7u - i);
    EXPECT_EQ(commonDepth(s, 8u), 1u); // seat 4 has clock=3, but max_clock=7 -> no probe burst!

    // Locked seats (DRY, forced, Fixed, Observe) stay pinned while movable seats harmonize in one group.
    s.seats[0].drafts = 0;
    s.seats[0].finds_repeats = 1;
    s.seats[1].forced_until = 4;
    policyOf(s, 2)[kDeviceGenerationControlDepthPolicyMode] = static_cast<int>(DeviceGenerationPolicyMode::Fixed);
    s.seats[2].drafts = 1;
    policyOf(s, 3)[kDeviceGenerationControlDepthPolicyMode] = static_cast<int>(DeviceGenerationPolicyMode::Observe);
    s.seats[3].drafts = 1;
    for (unsigned i = 4; i < 8; ++i) policyOf(s, i)[kDeviceGenerationControlTransactionCount] = 0;
    Step step{};
    plan(s, step);
    ASSERT_EQ(step.decode_rows, 8u);
    EXPECT_EQ(step.drafts[0], 0u);
    EXPECT_EQ(step.drafts[1], 0u);
    EXPECT_EQ(step.drafts[2], 1u);
    EXPECT_EQ(step.drafts[3], 1u);
    for (unsigned i = 4; i < 8; ++i) EXPECT_EQ(step.drafts[i], step.drafts[4]);

    // When oldest movable seat hits quadratic probe boundary (clock=3 -> 4), probes undominated cap.
    policyOf(s, 4)[kDeviceGenerationControlTransactionCount] = 3;
    const auto probed = commonDepth(s, 8u);
    EXPECT_GT(probed, 1u);
    EXPECT_LE(probed, 5u);

    // Quadratic probe predicate check.
    for (unsigned t = 0; t < 4096; ++t)
    {
        const auto root = static_cast<unsigned>(std::sqrt(t / 4u));
        EXPECT_EQ(probeDue(t), t != 0 && t == 4u * root * root);
    }
}

TEST(Test__ServingStepRulesReplay, IncrementalCommonDepthMatchesDirectFindTurnPricing)
{
    using namespace llaminar2::sampling_math;
    std::mt19937 random(112);
    for (const int mode : {0, 1, 2})
    {
        for (unsigned n = 1; n <= 32; ++n)
        {
            ToySession session(n, n * 10);
            auto &s = session.state;
            s.most_body_rows = mode ? 8u : 16u;
            s.most_drafts = 5u;
            s.block_drafts = mode ? 5u : 0u;
            s.batched_block_drafts = mode == 2 ? 1u : 0u;
            DeviceGenerationPolicy policy;
            policy.mode = DeviceGenerationPolicyMode::Dynamic;
            policy.minimum_depth = 1;
            policy.initial_depth = 2;
            policy.maximum_depth = 5;
            policy.window_size = 4;
            policy.minimum_samples = 2;
            policy.cooldown_steps = 0;
            policy.promote_consecutive_windows = 1;
            session.choosesDepth(policy);
            std::vector<std::vector<unsigned>> yield(n);
            for (unsigned i = 0; i < n; ++i)
            {
                ASSERT_TRUE(session.start(i + 1, {{1, 2}, 120, {}}, ~0u));
                ASSERT_TRUE(grantAppend(s.pages, i, 2));
                commitAppend(s.pages, i, 2);
                auto &r = s.seats[i];
                r.phase = Phase::Decode;
                r.tokens = 3;
                if (i != 0 && random() % 2)
                    policyOf(s, i)[kDeviceGenerationControlDepthPolicyMode] = static_cast<int>(DeviceGenerationPolicyMode::Observe);
                unsigned risk[5]{}, pass[5]{};
                for (unsigned t = 0; t < 10; ++t)
                {
                    const auto d = 1u + random() % s.most_drafts, a = random() % (d + 1u);
                    observeHops(s, i, d, a);
                    ++r.rounds;
                    r.accepted += a;
                    r.drafted += d;
                    for (unsigned j = 0; j < d; ++j)
                    {
                        risk[j] += j <= a;
                        pass[j] += j < a;
                    }
                }
                const std::uint64_t pool_den = mode ? (3ull * r.drafted + 6ull) : (5ull * r.drafted + 10ull);
                const std::uint64_t pool_num = mode ? (3ull * r.accepted + 4ull) : (5ull * r.accepted + 8ull);
                const std::uint64_t p_pool = (pool_num * kUnit + pool_den / 2u) / pool_den;
                unsigned surv = kUnit;
                yield[i].push_back(surv);
                for (unsigned j = 0; j < s.most_drafts; ++j)
                {
                    const std::uint64_t den = risk[j] + 2ull;
                    const std::uint64_t p_j = (std::uint64_t(pass[j]) * kUnit + 2ull * p_pool + den / 2u) / den;
                    surv = static_cast<unsigned>((std::uint64_t(surv) * p_j + kUnit / 2u) / kUnit);
                    yield[i].push_back(yield[i].back() + surv);
                }
            }
            unsigned best = 0;
            std::uint64_t bestCost = 1, bestYield = 0;
            for (unsigned k = 0; k <= s.most_drafts; ++k)
            {
                Window w{};
                w.step.decode_rows = n;
                std::uint64_t us = 0, reward = 0;
                for (unsigned i = 0; i < n; ++i)
                {
                    w.step.drafts[i] = moving(s, i) ? k : s.seats[i].drafts;
                    reward += yield[i][w.step.drafts[i]];
                }
                while (findTurn(s, w))
                {
                    if (w.drafting) us += mode ? 1200u + 300u * w.requests : 1200u + 400u * w.requests;
                    else
                    {
                        const auto rows = w.requests * (w.turn - s.most_drafts + 1u);
                        us += mode ? 6000u + 970u * rows : 14000u + 2900u * rows;
                    }
                    w.passed += w.requests;
                }
                if (reward * bestCost > bestYield * us)
                {
                    best = k;
                    bestCost = us;
                    bestYield = reward;
                }
            }
            EXPECT_EQ(commonDepth(s, n), best);
        }
    }
}

TEST(Test__ServingStepRulesReplay, MixedBlockVerifyConfidenceScheduledReplayExactAndZeroPageLeak)
{
    using namespace llaminar2::sampling_math;
    using namespace llaminar2::serving_draft;

    DeviceGenerationPolicy policy;
    policy.mode = DeviceGenerationPolicyMode::Dynamic;
    policy.minimum_depth = 1;
    policy.initial_depth = 5;
    policy.maximum_depth = 5;
    policy.window_size = 4;
    policy.minimum_samples = 2;
    policy.cooldown_steps = 0;
    policy.promote_consecutive_windows = 1;
    ASSERT_TRUE(policy.valid());

    constexpr std::uint32_t kSeats = 4u, kFrames = 96u;
    ToySession session(kSeats, kFrames, 77);
    auto &s = session.state;
    s.most_body_rows = 32u;
    s.most_drafts = 5u;
    s.block_drafts = 5u;
    s.batched_block_drafts = 1u;
    s.mixed_block_verify = 1u;
    s.confidence_scheduled = 1u;
    s.cost_target_base_us = 19800u;
    s.cost_target_row_us = 1760u;
    s.cost_draft_start_us = 4600u;
    s.cost_draft_per_us = 80u;
    session.choosesDepth(policy);

    std::mt19937 rng(77);
    const auto requests = randomRequests(rng, kSeats);
    for (std::uint32_t i = 0u; i < kSeats; ++i) ASSERT_EQ(session.start(i + 1u, requests[i], ~0u), i);

    // Run a custom mixed-block-verify loop invoking scheduleStepDrafts after drafting with
    // heterogeneous confidence (even seats high confidence, odd seats low confidence) and
    // verify bit-exact tokens + zero page leaks when reserved_drafts > trimmed drafts!
    Window w{};
    std::uint32_t steps_done = 0u;
    bool saw_mixed_trim = false;
    bool worked = true;
    while (worked && steps_done < 4000u)
    {
        worked = false;
        openWindow(w, 1u);
        while (!w.complete && steps_done < 4000u)
        {
            next(s, w);
            ASSERT_EQ(s.pages.refused, 0u);
            ASSERT_EQ(s.lost_policies, 0u);
            if (!w.rows) break;
            worked = true;
            ++steps_done;
            if (w.following)
            {
                after(s, w, nullptr);
                continue;
            }
            std::vector<std::int32_t> sampled;
            if (w.drafting)
            {
                ASSERT_EQ(w.turn, 0u);
                for (std::uint32_t req = 0u; req < w.requests; ++req)
                {
                    const std::uint32_t member = w.member[req];
                    const std::uint32_t seat = w.owner[req];
                    const std::uint32_t pos0 = w.position[req];
                    // Produce deterministic draft tokens (even seats match target hash; odd seats miss).
                    for (std::uint32_t j = 0u; j < s.most_drafts; ++j)
                    {
                        if (seat % 2u == 0u)
                        {
                            std::uint32_t h = 3u;
                            for (std::uint32_t p = 0u; p <= pos0 + j; ++p)
                            {
                                const std::int32_t tok = p <= pos0 ? tokenAt(s, seat, p) : sampled[req * s.most_drafts + (p - pos0 - 1u)];
                                h = h * 37u + static_cast<std::uint32_t>(tok);
                            }
                            sampled.push_back(static_cast<std::int32_t>(h % 97u) + 1);
                        }
                        else
                        {
                            sampled.push_back(999);
                        }
                        w.draft_confidence[member * kMaxDrafts + j] = (seat % 2u == 0u) ? 3.5f : -3.5f;
                    }
                }
                after(s, w, sampled.data(), [&](State &st, Window &win) {
                    const std::uint32_t before_sum = [&]() {
                        std::uint32_t acc = 0u;
                        for (std::uint32_t i = 0u; i < win.step.decode_rows; ++i) acc += win.step.drafts[i];
                        return acc;
                    }();
                    scheduleStepDrafts(st, win);
                    std::uint32_t after_sum = 0u;
                    for (std::uint32_t i = 0u; i < win.step.decode_rows; ++i) after_sum += win.step.drafts[i];
                    if (after_sum < before_sum) saw_mixed_trim = true;
                });
                continue;
            }
            if (w.decoding)
            {
                for (std::uint32_t row = 0u; row < w.rows; ++row)
                {
                    const std::uint32_t seat = w.seat[row], pos = w.position[row];
                    std::uint32_t h = 3u;
                    for (std::uint32_t p = 0u; p <= pos; ++p) h = h * 37u + static_cast<std::uint32_t>(tokenAt(s, seat, p));
                    sampled.push_back(static_cast<std::int32_t>(h % 97u) + 1);
                }
            }
            else
            {
                const std::uint32_t seat = w.seat[0], pos = w.position[0] + w.rows - 1u;
                std::uint32_t h = 3u;
                for (std::uint32_t p = 0u; p <= pos; ++p) h = h * 37u + static_cast<std::uint32_t>(tokenAt(s, seat, p));
                sampled.push_back(static_cast<std::int32_t>(h % 97u) + 1);
            }
            after(s, w, sampled.data());
        }
    }
    EXPECT_TRUE(saw_mixed_trim);
    for (std::uint32_t i = 0u; i < kSeats; ++i)
    {
        EXPECT_EQ(s.seats[i].phase, Phase::Finished);
        EXPECT_EQ(policyOf(s, i)[kDeviceGenerationControlErrorCode], 0);
        // Verify exact match against deterministic standalone target hash sequence.
        const auto &req = requests[i];
        std::vector<std::int32_t> expected(req.prompt.begin(), req.prompt.end());
        while (expected.size() - req.prompt.size() < req.max_output)
        {
            std::uint32_t h = 3u;
            for (const auto tok : expected) h = h * 37u + static_cast<std::uint32_t>(tok);
            const auto next_tok = static_cast<std::int32_t>(h % 97u) + 1;
            expected.push_back(next_tok);
            if (std::find(req.stop.begin(), req.stop.end(), next_tok) != req.stop.end()) break;
        }
        const std::vector<std::int32_t> expected_out(expected.begin() + static_cast<std::ptrdiff_t>(req.prompt.size()), expected.end());
        EXPECT_EQ(session.result(i).output, expected_out);
        EXPECT_TRUE(release(s, i, i + 1u));
    }
    // Every single frame must be returned to the free pool (zero leaks from reserved_drafts trimming).
    EXPECT_EQ(s.pages.free_count, kFrames);
}

TEST(Test__ServingStepRulesReplay, PlanConfidenceDraftGateRespectsCalibratedH100Costs)
{
    using namespace llaminar2::sampling_math;

    DeviceGenerationPolicy policy;
    policy.mode = DeviceGenerationPolicyMode::Dynamic;
    policy.minimum_depth = 1;
    policy.initial_depth = 5;
    policy.maximum_depth = 5;
    policy.window_size = 4;
    policy.minimum_samples = 2;
    policy.cooldown_steps = 0;
    policy.promote_consecutive_windows = 1;

    ToySession session(16, 256);
    auto &s = session.state;
    s.most_body_rows = 32u;
    s.most_drafts = 5u;
    s.block_drafts = 5u;
    s.batched_block_drafts = 1u;
    s.mixed_block_verify = 1u;
    s.confidence_scheduled = 1u;
    s.cost_target_base_us = 19800u;
    s.cost_target_row_us = 1760u;
    s.cost_draft_start_us = 4600u;
    s.cost_draft_per_us = 80u;
    session.choosesDepth(policy);

    for (std::uint32_t i = 0u; i < 8u; ++i)
    {
        ASSERT_EQ(session.start(i + 1u, {{1, 2}, 120, {}}, ~0u), i);
        ASSERT_TRUE(grantAppend(s.pages, i, 2));
        commitAppend(s.pages, i, 2);
        s.seats[i].phase = Phase::Decode;
        s.seats[i].tokens = 3;
    }

    // 1) Low observed acceptance (0/5 for 20 rounds) across all 8 seats -> gate turns OFF drafting (0)
    //    so zero drafter tax is paid!
    for (std::uint32_t i = 0u; i < 8u; ++i)
    {
        for (int t = 0; t < 20; ++t)
        {
            observeHops(s, i, 5u, 0u);
            ++s.seats[i].rounds;
            s.seats[i].drafted += 5u;
        }
    }
    EXPECT_EQ(planConfidenceDraftGate(s, 8u), 0u);
    for (std::uint32_t i = 0u; i < 8u; ++i) EXPECT_EQ(s.sched_best[i], 0u);

    // 2) Quadratic probe step (clock = 3 -> 4) with p=1 upper bound recovers seat probing!
    policyOf(s, 0)[kDeviceGenerationControlTransactionCount] = 3;
    EXPECT_GT(planConfidenceDraftGate(s, 8u), 0u);
    policyOf(s, 0)[kDeviceGenerationControlTransactionCount] = 4;

    // 3) Seat 0 switches to high acceptance (5/5 for 20 rounds) while seats 1..7 stay low ->
    //    heterogeneous Dinkelbach gate enables seat 0 (full block 5) and keeps seats 1..7 off (0)!
    s.seats[0].rounds = s.seats[0].drafted = s.seats[0].accepted = 0u;
    std::fill_n(policyOf(s, 0) + kDeviceGenerationControlMtp2DraftConfQ0, 8, 0);
    for (int t = 0; t < 20; ++t)
    {
        observeHops(s, 0u, 5u, 5u);
        ++s.seats[0].rounds;
        s.seats[0].drafted += 5u;
        s.seats[0].accepted += 5u;
    }
    EXPECT_GT(planConfidenceDraftGate(s, 8u), 0u);
    EXPECT_EQ(s.sched_best[0], 5u);
    for (std::uint32_t i = 1u; i < 8u; ++i) EXPECT_EQ(s.sched_best[i], 0u);

    // 4) Confidence-trimmed rounds (reserved_drafts > 0, drafts == 0) must feed back into
    //    trimmed_draft_rounds and shut off planConfidenceDraftGate without mutating Seat::drafted/rounds.
    s.seats[0].rounds = s.seats[0].drafted = s.seats[0].accepted = 0u;
    s.trimmed_draft_rounds[0] = 0u;
    std::fill_n(policyOf(s, 0) + kDeviceGenerationControlMtp2DraftConfQ0, 8, 0);
    policyOf(s, 0)[kDeviceGenerationControlTransactionCount] = 5; // non-probe clock
    for (int t = 0; t < 20; ++t)
    {
        Step step{};
        step.decode_rows = 1u;
        step.decode_seat[0] = 0u;
        step.decode_position[0] = s.pages.rows[0];
        step.drafts[0] = 0u;
        step.reserved_drafts[0] = 5u;
        ASSERT_TRUE(grantAppend(s.pages, 0u, 6u));
        Decoded dec{};
        dec.accepted[0] = 0u;
        dec.token[0] = 42;
        commit(s, step, dec, 0);
    }
    EXPECT_EQ(s.seats[0].rounds, 0u);
    EXPECT_EQ(s.seats[0].drafted, 0u);
    EXPECT_EQ(s.trimmed_draft_rounds[0], 20u);
    policyOf(s, 0)[kDeviceGenerationControlTransactionCount] = 5; // non-probe clock
    EXPECT_EQ(planConfidenceDraftGate(s, 8u), 0u);
    EXPECT_EQ(s.sched_best[0], 0u);

    // 5) Quadratic probe accounting across a wave boundary (B=32, 29 locked rows -> only 3 rows before wave 2):
    //    subsequent paused seats must observe full reserved probe_rows and must not stampede into wave 2.
    s.most_body_rows = 12u; // 8 seats anchored + 4 rows left in wave 1
    policyOf(s, 0)[kDeviceGenerationControlTransactionCount] = 3; // probeDue(4) == true
    EXPECT_GT(planConfidenceDraftGate(s, 8u), 0u);
    std::uint32_t probed = 0u;
    for (std::uint32_t i = 0u; i < 8u; ++i)
        if (s.sched_best[i] > 0u) ++probed;
    EXPECT_LE(probed, 2u); // Must not stampede all 8 seats past wave 1!
}

/** @test mostDrafting derives uniformly from kMaxBodyRows / block_drafts without a hardcoded 8-request cap (Issue #163). */
TEST(Test__ServingStepRulesReplay, MostDraftingDerivesFromMaxBodyRows)
{
    EXPECT_EQ(mostDrafting(BodyLimits{16u, 48u, 512u, 16u, 5u, 1u, 1u}), 12u); // floor(64 / 5) = 12
    EXPECT_EQ(mostDrafting(BodyLimits{8u, 48u, 512u, 16u, 5u, 1u, 1u}), 8u);   // bounded by seats
    EXPECT_EQ(mostDrafting(BodyLimits{16u, 6u, 512u, 16u, 5u, 1u, 1u}), 6u);   // bounded by most_rows
    EXPECT_EQ(mostDrafting(BodyLimits{16u, 48u, 512u, 16u, 5u, 0u, 0u}), 1u);  // unbatched block drafter
    EXPECT_EQ(mostDrafting(BodyLimits{16u, 48u, 512u, 16u, 0u, 0u, 0u}), 16u); // inline MTP
}

/** @test 2-segment concave cost ledger matches affine when knee==0 and prices sublinear MoE curves accurately (Issue #163). */
TEST(Test__ServingStepRulesReplay, ConcaveCostLedgerPricingAndDraftGate)
{
    using namespace llaminar2::sampling_math;
    const StepCostLedger affine{6000u, 830u, 1200u, 300u, 0u, 0u};
    EXPECT_EQ(targetBodyRowCostUs(affine, 1u), 830u);
    EXPECT_EQ(targetBodyRowCostUs(affine, 24u), 24u * 830u);
    EXPECT_EQ(targetWaveCostUs(affine, 48u, 48u), 6000u + 48u * 830u);
    EXPECT_EQ(targetWaveCostUs(affine, 50u, 48u), 2u * 6000u + 50u * 830u);

    // Issue #163 2x H100 concave curve: 6000 + 830*min(R,8) + 425*max(0,R-8).
    const StepCostLedger concave{6000u, 830u, 1200u, 300u, 8u, 425u};
    EXPECT_EQ(targetBodyRowCostUs(concave, 8u), 8u * 830u);
    EXPECT_EQ(targetBodyRowCostUs(concave, 24u), 8u * 830u + 16u * 425u);
    EXPECT_EQ(targetWaveCostUs(concave, 48u, 48u), 6000u + 8u * 830u + 40u * 425u);
    EXPECT_EQ(targetWaveCostUs(concave, 56u, 48u),
        (6000u + 8u * 830u + 40u * 425u) + (6000u + 8u * 830u));

    // At P=8, B=48 with moderate acceptance (~0.50/hop -> E_gain ~ 0.875 tok/seat), the 830 us/row
    // low-R affine slope overestimates the cost of adding draft rows above R=8 and turns drafting off,
    // whereas the concave 425 us/row high-R slope correctly keeps drafting active in 1 single 48-row wave.
    DeviceGenerationPolicy policy;
    policy.mode = DeviceGenerationPolicyMode::Dynamic;
    policy.minimum_depth = 1;
    policy.initial_depth = 5;
    policy.maximum_depth = 5;
    policy.window_size = 4;
    policy.minimum_samples = 2;
    policy.cooldown_steps = 0;
    policy.promote_consecutive_windows = 1;
    ToySession session(8, 256);
    State &s = session.state;
    s.most_drafts = 5u;
    s.most_body_rows = 48u;
    s.block_drafts = 5u;
    s.batched_block_drafts = 1u;
    s.mixed_block_verify = 1u;
    s.confidence_scheduled = 1u;
    s.cost_target_base_us = 6000u;
    s.cost_target_row_us = 830u;
    s.cost_draft_start_us = 1200u;
    s.cost_draft_per_us = 300u;
    session.choosesDepth(policy);
    for (std::uint32_t i = 0u; i < 8u; ++i)
    {
        ASSERT_EQ(session.start(i + 1u, {{1, 2}, 120, {}}, ~0u), i);
        ASSERT_TRUE(grantAppend(s.pages, i, 2));
        commitAppend(s.pages, i, 2);
        s.seats[i].phase = Phase::Decode;
        s.seats[i].tokens = 3;
        policyOf(s, i)[kDeviceGenerationControlTransactionCount] = 5; // non-probe step
        // 50% hop-0 acceptance, 0% later hops -> marginal gain 0.50 tok/row.
        for (int t = 0; t < 20; ++t)
        {
            observeHops(s, i, 5u, (t & 1) ? 1u : 0u);
            ++s.seats[i].rounds;
            s.seats[i].drafted += 5u;
            s.seats[i].accepted += (t & 1) ? 1u : 0u;
        }
    }
    // Under pure affine 830 us/row: E(0)/T(0) = 8 / 12640 = 0.633 tok/ms; adding 1 draft/seat
    // costs +3600 (draft) + 6640 (target) = +10240 us for +4 tok -> 12 / 22880 = 0.524 tok/ms (OFF).
    s.cost_target_knee_rows = 0u;
    s.cost_target_row_hi_us = 0u;
    EXPECT_EQ(planConfidenceDraftGate(s, 8u), 0u);

    // Under 2-segment concave (knee=8, hi=425) with 1200/50 us drafter & higher hop-0 (~0.80):
    // test a seat regime right between the two slopes (hop0 ~ 0.65 -> wins under hi=425, loses under 830).
    for (std::uint32_t i = 0u; i < 8u; ++i)
    {
        s.seats[i].rounds = s.seats[i].drafted = s.seats[i].accepted = 0u;
        std::fill_n(policyOf(s, i) + kDeviceGenerationControlMtp2DraftConfQ0, 8, 0);
        for (int t = 0; t < 20; ++t)
        {
            const std::uint32_t acc = (t % 5 == 0) ? 0u : (t % 5 == 4 ? 2u : 1u); // S_0~0.75, S_1~0.18 -> wins at 425 us/row, loses at 830 us/row
            observeHops(s, i, 5u, acc);
            ++s.seats[i].rounds;
            s.seats[i].drafted += 5u;
            s.seats[i].accepted += acc;
        }
    }
    s.cost_target_knee_rows = 0u;
    s.cost_target_row_hi_us = 0u;
    const std::uint32_t gate_aff = planConfidenceDraftGate(s, 8u);
    s.cost_target_knee_rows = 8u;
    s.cost_target_row_hi_us = 425u;
    const std::uint32_t gate_concave = planConfidenceDraftGate(s, 8u);
    EXPECT_EQ(gate_aff, 0u);
    EXPECT_GT(gate_concave, 0u);
    for (std::uint32_t i = 0u; i < 8u; ++i) EXPECT_EQ(s.sched_best[i], 5u);
}

/** @test planConfidenceDraftGate discovers asymmetric post-knee subsets when locked_rows < K and homogeneous k lose to k=0. */
TEST(Test__ServingStepRulesReplay, AsymmetricLowLoadConcaveCrossingInPlanConfidenceDraftGate)
{
    using namespace llaminar2::sampling_math;
    DeviceGenerationPolicy policy;
    policy.mode = DeviceGenerationPolicyMode::Dynamic;
    policy.minimum_depth = 1;
    policy.initial_depth = 5;
    policy.maximum_depth = 5;
    policy.window_size = 4;
    policy.minimum_samples = 2;
    policy.cooldown_steps = 0;
    policy.promote_consecutive_windows = 1;

    ToySession session(6, 256);
    State &s = session.state;
    s.most_drafts = 5u;
    s.most_body_rows = 48u;
    s.block_drafts = 5u;
    s.batched_block_drafts = 1u;
    s.mixed_block_verify = 1u;
    s.confidence_scheduled = 1u;
    s.cost_target_base_us = 2000u;
    s.cost_target_row_us = 3200u;
    s.cost_draft_start_us = 200u;
    s.cost_draft_per_us = 900u;
    s.cost_target_knee_rows = 8u;
    s.cost_target_row_hi_us = 200u;
    session.choosesDepth(policy);

    for (std::uint32_t i = 0u; i < 6u; ++i)
    {
        ASSERT_EQ(session.start(i + 1u, {{1, 2}, 120, {}}, ~0u), i);
        ASSERT_TRUE(grantAppend(s.pages, i, 2));
        commitAppend(s.pages, i, 2);
        s.seats[i].phase = Phase::Decode;
        s.seats[i].tokens = 3;
        policyOf(s, i)[kDeviceGenerationControlTransactionCount] = 5; // non-probe step
        for (int t = 0; t < 20; ++t)
        {
            // Seats 0..1: ~70% per-hop survival (acc pattern avg ~2.0); seats 2..5: 0/5 acceptance.
            const std::uint32_t acc = (i < 2u) ? ((t % 10 < 3) ? 0u : (t % 10 < 5) ? 1u : (t % 10 < 7) ? 2u : 5u) : 0u;
            observeHops(s, i, 5u, acc);
            ++s.seats[i].rounds;
            s.seats[i].drafted += 5u;
            s.seats[i].accepted += acc;
        }
    }
    // locked_rows=6 < knee=8: all homogeneous k=1..5 lose to k=0 (4 cold seats waste draft_per),
    // and pre-knee row_lo=3200 rejects seats 0..1; probing post-knee row_hi=200 must admit seats 0..1
    // (total rows=16 > K=8) while keeping seats 2..5 at 0.
    EXPECT_GT(planConfidenceDraftGate(s, 6u), 0u);
    EXPECT_EQ(s.sched_best[0], 5u);
    EXPECT_EQ(s.sched_best[1], 5u);
    for (std::uint32_t i = 2u; i < 6u; ++i) EXPECT_EQ(s.sched_best[i], 0u);
}

/** @test Counted decode bodies collapse rows >= counted_decode_min into 1 body with exact bijection across mixed, plain, and uniform modes (Issue #163 Stage 2). */
TEST(Test__ServingStepRulesReplay, CountedDecodeBodiesCollapseWideRowsAndPreserveBijection)
{
    // 1) Mixed block verify: P=8, k=5, most_body_rows=48, counted_decode_min=9.
    //    48 decode bodies + 5 pieces (53 model bodies) collapse to 8 exact + 1 counted + 5 pieces = 14 model bodies.
    {
        const BodyLimits exact_lim{8u, 48u, 512u, 32u, 5u, 1u, 1u, 0u};
        const BodyLimits counted_lim{8u, 48u, 512u, 32u, 5u, 1u, 1u, 9u};
        EXPECT_EQ(modelBodyCount(exact_lim, 5u), 53u);
        EXPECT_EQ(modelBodyCount(counted_lim, 5u), 14u);
        EXPECT_EQ(bodyCount(exact_lim, 5u), 2u * 53u + 8u);
        EXPECT_EQ(bodyCount(counted_lim, 5u), 2u * 14u + 8u);

        State s{};
        s.seat_count = 8u;
        s.most_body_rows = 48u;
        s.most_chunk_rows = 512u;
        s.counted_pieces = 32u;
        s.most_drafts = 5u;
        s.block_drafts = 5u;
        s.batched_block_drafts = 1u;
        s.mixed_block_verify = 1u;
        s.counted_decode_min = 9u;
        for (std::uint32_t r = 1u; r <= 8u; ++r) EXPECT_EQ(mixedDecodeBody(s, r), r - 1u);
        EXPECT_EQ(pieceBody(counted_lim, 32u), 8u);
        EXPECT_EQ(pieceBody(counted_lim, 512u), 12u);
        for (std::uint32_t r = 9u; r <= 48u; ++r) EXPECT_EQ(mixedDecodeBody(s, r), 13u);
    }

    // 2) Mixed block verify with seats=2, k=5, most_body_rows=12, counted_decode_min=9:
    //    plain exact: 1..2 (bodies 0..1), pieces: 2..6 (plainBodyCount=7), mixed exact: 3..8 (bodies 7..12), counted: 9..12 (body 13).
    {
        const BodyLimits lim{2u, 12u, 512u, 32u, 5u, 1u, 1u, 9u};
        EXPECT_EQ(modelBodyCount(lim, 5u), 14u);
        State s{};
        s.seat_count = 2u; s.most_body_rows = 12u; s.most_chunk_rows = 512u; s.counted_pieces = 32u;
        s.most_drafts = 5u; s.block_drafts = 5u; s.batched_block_drafts = 1u; s.mixed_block_verify = 1u; s.counted_decode_min = 9u;
        EXPECT_EQ(mixedDecodeBody(s, 1u), 0u);
        EXPECT_EQ(mixedDecodeBody(s, 2u), 1u);
        EXPECT_EQ(mixedDecodeBody(s, 3u), 7u);
        EXPECT_EQ(mixedDecodeBody(s, 8u), 12u);
        for (std::uint32_t r = 9u; r <= 12u; ++r) EXPECT_EQ(mixedDecodeBody(s, r), 13u);
    }

    // 3) Mixed block verify with seats=16, k=2, most_body_rows=48, counted_decode_min=9:
    //    plain exact capped at 8 (bodies 0..7), pieces 8..12, ONE counted mixed body 13 covering ALL 9..48 (no duplicate plain counted body).
    {
        const BodyLimits lim{16u, 48u, 512u, 32u, 5u, 1u, 1u, 9u};
        EXPECT_EQ(plainDecodeBodyCount(lim), 8u);
        EXPECT_EQ(modelBodyCount(lim, 2u), 14u);
        State s{};
        s.seat_count = 16u; s.most_body_rows = 48u; s.most_chunk_rows = 512u; s.counted_pieces = 32u;
        s.most_drafts = 2u; s.block_drafts = 5u; s.batched_block_drafts = 1u; s.mixed_block_verify = 1u; s.counted_decode_min = 9u;
        for (std::uint32_t r = 1u; r <= 8u; ++r) EXPECT_EQ(mixedDecodeBody(s, r), r - 1u);
        for (std::uint32_t r = 9u; r <= 48u; ++r) EXPECT_EQ(mixedDecodeBody(s, r), 13u);
    }

    // 4) Mixed block verify below threshold (seats=1, k=5, most_body_rows=6, counted_decode_min=9): no counted body added.
    {
        const BodyLimits lim{1u, 6u, 512u, 32u, 5u, 1u, 1u, 9u};
        EXPECT_EQ(modelBodyCount(lim, 5u), 11u); // 1 plain + 5 pieces + 5 mixed (2..6)
    }

    // 5) Plain no-MTP decode (seats=64, drafts=0, most_body_rows=64, counted_decode_min=9):
    //    64 plain decode bodies collapse to 8 exact + 1 counted = 9, plus 5 pieces = 14 model bodies.
    {
        const BodyLimits exact_lim{64u, 64u, 512u, 32u, 0u, 0u, 0u, 0u};
        const BodyLimits counted_lim{64u, 64u, 512u, 32u, 0u, 0u, 0u, 9u};
        EXPECT_EQ(modelBodyCount(exact_lim, 0u), 69u);
        EXPECT_EQ(modelBodyCount(counted_lim, 0u), 14u);
        State s{};
        s.seat_count = 64u; s.most_body_rows = 64u; s.most_chunk_rows = 512u; s.counted_pieces = 32u; s.counted_decode_min = 9u;
        for (std::uint32_t r = 1u; r <= 8u; ++r) EXPECT_EQ(decodeBody(s, r, 0u), r - 1u);
        for (std::uint32_t r = 9u; r <= 64u; ++r) EXPECT_EQ(decodeBody(s, r, 0u), 8u);
        EXPECT_EQ(pieceBody(counted_lim, 32u), 9u);
    }

    // 6) Uniform-width speculative decode (seats=16, drafts=1, most_body_rows=32, counted_decode_min=9):
    //    w=1: 8 exact + 1 counted (bodies 0..8); pieces 9..13 (plainBodyCount=14); w=2: 4 exact + 1 counted (bodies 14..18).
    {
        const BodyLimits lim{16u, 32u, 512u, 32u, 0u, 0u, 0u, 9u};
        EXPECT_EQ(modelBodyCount(lim, 1u), 19u);
        State s{};
        s.seat_count = 16u; s.most_body_rows = 32u; s.most_chunk_rows = 512u; s.counted_pieces = 32u;
        s.most_drafts = 1u; s.counted_decode_min = 9u;
        for (std::uint32_t r = 1u; r <= 4u; ++r) EXPECT_EQ(decodeBody(s, r, 1u), 14u + r - 1u);
        for (std::uint32_t r = 5u; r <= 16u; ++r) EXPECT_EQ(decodeBody(s, r, 1u), 18u);
    }

    // 7) Multi-step serving replay produces identical tokens and finishes with counted_decode_min=4 vs 0.
    const auto runReplay = [](std::uint32_t counted_min) {
        ToySession session(12u, 64u);
        session.state.most_body_rows = 12u;
        session.state.counted_decode_min = counted_min;
        for (std::uint32_t i = 0u; i < 12u; ++i)
        {
            std::vector<std::int32_t> prompt(3u + (i % 5u));
            for (std::size_t j = 0; j < prompt.size(); ++j) prompt[j] = static_cast<std::int32_t>((i * 17u + j * 11u) % 97u);
            EXPECT_EQ(session.start(i + 1u, {prompt, 6u + (i % 4u), {}}, ~0u), i);
        }
        std::vector<std::vector<std::int32_t>> outputs(12u);
        bool saw_counted_body = false;
        const std::uint32_t counted_id = counted_min ? (counted_min - 1u) : ~0u;
        for (int guard = 0; guard < 200; ++guard)
        {
            bool any = false;
            for (std::uint32_t i = 0u; i < 12u; ++i) any |= session.state.seats[i].lives();
            if (!any) break;
            Window w{};
            openWindow(w, 8u);
            while (w.healthy && !w.complete)
            {
                next(session.state, w);
                if (!w.healthy || w.complete) break;
                if (w.decoding && w.body == counted_id && w.rows >= counted_min) saw_counted_body = true;
                std::vector<std::int32_t> sampled(w.rows, 0);
                if (w.decoding)
                {
                    for (std::uint32_t r = 0u; r < w.rows; ++r)
                        sampled[r] = static_cast<std::int32_t>((w.seat[r] * 13u + w.position[r] * 7u + 5u) % 97u);
                }
                else
                {
                    sampled[0] = static_cast<std::int32_t>((w.seat[0] * 13u + (w.position[0] + w.rows - 1u) * 7u + 5u) % 97u);
                }
                after(session.state, w, sampled.data());
            }
            EXPECT_EQ(w.healthy, 1);
            for (std::uint32_t i = 0u; i < 12u; ++i)
            {
                if (session.state.seats[i].phase == Phase::Finished)
                {
                    const auto &r = session.state.seats[i];
                    for (std::uint32_t p = r.prompt_tokens; p < r.tokens; ++p)
                        outputs[i].push_back(tokenAt(session.state, i, p));
                    EXPECT_TRUE(release(session.state, i, r.id));
                }
            }
        }
        if (counted_min) EXPECT_TRUE(saw_counted_body);
        return outputs;
    };
    EXPECT_EQ(runReplay(4u), runReplay(0u));
}
} // namespace
