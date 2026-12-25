/**
 * @file Test__ServingStepRulesReplay.cpp
 * @brief The step rules of the GPU serving session, replayed on host memory with a toy model.
 *
 * The next token of the toy model is a hash of all tokens in the pages of a request. A wrong page, position,
 * order or commit therefore changes the output. Every request must give the tokens that it gives alone.
 */
#include "execution/serving/PooledRecurrentCheckpoints.h"
#include "kernels/common/ServingStepRules.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <numeric>
#include <optional>
#include <random>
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
          table_(seats * kContext / kPageRows), bytes_(frames * kPageRows, -1)
    {
        std::iota(free_.begin(), free_.end(), 0u);
        std::shuffle(free_.begin(), free_.end(), std::mt19937(seed));
        state = {seats_.data(), tokens_.data(),
            {records_.data(), free_.data(), table_.data(), rows_.data(), frames, seats, kContext / kPageRows, kPageRows, frames, 0, 0},
            seats, kContext, kMostRows};
    }
    State state{};
    bool recurrent = false; ///< The model has state besides its pages.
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
        bool worked = false;
        while (!window.complete)
        {
            const bool opens = !window.in_step;
            next(state, window);
            if (opens)
                for (std::uint32_t i = 0; i < window.step.copies; ++i)
                    for (std::uint32_t r = 0; r < window.step.copy[i].rows; ++r) row(window.step.copy[i].to, r) = row(window.step.copy[i].from, r);
            if (!window.rows) break;
            if (opens && window.step.restore) recurrent_[window.step.prompt.seat] = saved_.at(window.step.restore - 1);
            worked = true;
            EXPECT_LT(window.body, bodyCount(state.seat_count, state.most_chunk_rows));
            std::vector<std::int32_t> sampled;
            if (window.decoding)
                for (std::uint32_t i = 0; i < window.rows; ++i) sampled.push_back(forward({window.seat[i], window.position[i], 1}));
            else
            {
                pieces.push_back(window.rows);
                sampled.push_back(forward({window.seat[0], window.position[0], window.rows}));
            }
            after(state, window, sampled.data());
            if (!window.in_step && window.step.save) saved_[window.step.save - 1] = recurrent_[window.step.prompt.seat];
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

private:
    std::int32_t &row(std::uint32_t frame, std::uint32_t r) { return bytes_[frame * kPageRows + r]; }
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
    std::vector<Seat> seats_;
    std::vector<std::int32_t> tokens_;
    std::vector<FrameRecord> records_;
    std::vector<std::uint32_t> free_, rows_;
    std::vector<PageEntry> table_;
    std::vector<std::int32_t> bytes_;
    std::uint32_t order_ = 0;
    std::map<std::uint32_t, std::uint32_t> recurrent_, saved_; ///< By seat, and by checkpoint slot.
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

TEST(Test__ServingStepRulesReplay, EveryRequestGivesTheTokensItGivesAlone)
{
    long together = 0, held = 0, stops = 0, lengths = 0;
    for (unsigned seed = 1; seed <= 60; ++seed)
    {
        SCOPED_TRACE("seed " + std::to_string(seed));
        std::mt19937 random(seed);
        const auto requests = randomRequests(random, 12);
        // Room for the longest request, and little more: some steps must wait for pages.
        ToySession session(4, kContext / kPageRows + 14, seed);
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
                ASSERT_EQ(got.output, alone(requests[index]).output) << "request " << index;
                ASSERT_EQ(got.finish, alone(requests[index]).finish) << "request " << index;
                (got.finish == Finish::Stop ? stops : lengths)++;
                ASSERT_TRUE(release(session.state, seat, index + 1));
                it = running.erase(it);
                ++finished;
            }
        }
        ASSERT_EQ(session.state.pages.free_count, session.state.pages.frame_count) << "a page is lost";
    }
    EXPECT_GT(together, 100);
    EXPECT_GT(held, 100) << "no step had to wait for pages";
    EXPECT_GT(stops, 50);
    EXPECT_GT(lengths, 50);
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
    for (std::uint32_t rows = 1; rows <= kSeats; ++rows) EXPECT_TRUE(rows_of.emplace(decodeBody(rows), rows).second);
    for (std::uint32_t rows = 2; rows <= kMost; rows *= 2) EXPECT_TRUE(rows_of.emplace(pieceBody(kSeats, rows), rows).second);
    EXPECT_EQ(pieceBody(kSeats, 1), decodeBody(1)) << "one row of one request is the same work";
    EXPECT_EQ(rows_of.size(), bodyCount(kSeats, kMost));
    EXPECT_EQ(rows_of.rbegin()->first + 1, bodyCount(kSeats, kMost)) << "no gap";
    EXPECT_EQ(bodyCount(kSeats, kMost), 15u);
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
class ReusingSession : public ToySession
{
public:
    /** @param slots Checkpoints of recurrent state; zero for a model without it. */
    ReusingSession(std::uint32_t seats, std::uint32_t frames, std::uint32_t slots = 0)
        : ToySession(seats, frames, 7), kept_(frames), known_(frames * kPageRows), buckets_(16), slots_(slots), keys_(seats * kContext / kPageRows)
    {
        recurrent = slots != 0;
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

TEST(Test__ServingStepRulesReplay, StatesAreSavedWhereTheCPUPoolSavesThem)
{
    for (const int page : {16, 48, 64, 256})
        for (const int prompt : {1, 16, 17, 100, 4096, 4097, 5000, 8192, 8193, 40000, 65537})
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
} // namespace
