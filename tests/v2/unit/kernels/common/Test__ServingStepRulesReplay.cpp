/**
 * @file Test__ServingStepRulesReplay.cpp
 * @brief The step rules of the GPU serving session, replayed on host memory with a toy model.
 *
 * The next token of the toy model is a hash of all tokens in the pages of a request. A wrong page, position,
 * order or commit therefore changes the output. Every request must give the tokens that it gives alone.
 */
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
        std::uint32_t hash = 17;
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
};

Result alone(const Request &request)
{
    ToySession session(1, kContext / kPageRows);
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
} // namespace
