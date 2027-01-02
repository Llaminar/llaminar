/**
 * @file DeepSeekV41Conversations.h
 * @brief The byte rule of the prefix cache: a prompt that continues a saved conversation has the logits of the same prompt read from the start.
 *
 * The reference is the same runner after its prefix cache was emptied. Every row is compared byte by byte, also the rows that are decoded behind
 * the prompt, because these see the restored state again.
 */
#pragma once

#include "execution/runner/IOrchestrationRunner.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::test
{
class DeepSeekV41Conversations
{
public:
    using Tokens = std::vector<std::int32_t>;
    /** @param row Logits of the last computed row. @param source Tokens that prompts are made of. */
    DeepSeekV41Conversations(IOrchestrationRunner &runner, std::function<std::vector<float>()> row, Tokens source, int vocab)
        : runner_(runner), row_(std::move(row)), source_(std::move(source)), vocab_(vocab)
    {
    }
    /** @return The first @p length tokens of the source; another @p conversation differs from it in its first token. */
    Tokens prompt(int length, int conversation = 0) const
    {
        Tokens tokens(source_.begin(), source_.begin() + length);
        tokens[0] = (tokens[0] + conversation) % vocab_;
        return tokens;
    }
    /** @return @p tokens with another token at @p place. */
    Tokens changed(Tokens tokens, std::size_t place) const
    {
        tokens.at(place) = (tokens.at(place) + 1) % vocab_;
        return tokens;
    }
    static Tokens joined(Tokens tokens, const Tokens &more)
    {
        tokens.insert(tokens.end(), more.begin(), more.end());
        return tokens;
    }

    /** @brief Ask for @p tokens, then decode @p decoded tokens that no prompt of these tests continues with. @return All rows. */
    std::vector<float> ask(const Tokens &tokens, int decoded)
    {
        runner_.clearCache();
        if (!runner_.prefill(tokens)) throw std::runtime_error(runner_.lastError());
        auto rows = row_();
        // A fed token waits for the next one, so the first of these gives no row of its own.
        for (int n = 0; n <= decoded && decoded > 0; ++n)
        {
            if (const auto step = runner_.forceDecodeToken((tokens.back() + 7 + n) % vocab_); !step.error.empty()) throw std::runtime_error(step.error);
            if (n == 0) continue;
            const auto row = row_();
            rows.insert(rows.end(), row.begin(), row.end());
        }
        return rows;
    }
    int reused() const { return runner_.requestRuntimeSummary().prefix_request.matched_tokens; }
    /** @return The rows of @p tokens read from the start. The cache is empty afterwards. */
    const std::vector<float> &fromTheStart(const Tokens &tokens, int decoded)
    {
        auto &rows = expected_[{tokens, decoded}];
        if (rows.empty())
        {
            forget();
            rows = ask(tokens, decoded);
            if (reused() != 0) throw std::logic_error("the reference was not read from the start");
            forget();
        }
        return rows;
    }
    void forget()
    {
        if (!runner_.purgePrefixCache()) throw std::runtime_error(runner_.lastError());
    }
    /** @brief Ask for @p tokens; the request must reuse @p saved tokens and give the rows of a full read, which the caller has made before. */
    void expect(const Tokens &tokens, int decoded, int saved, const std::string &what)
    {
        const auto found = expected_.find({tokens, decoded});
        if (found == expected_.end()) throw std::logic_error("the full read was not made before: " + what);
        const auto rows = ask(tokens, decoded);
        ++compared;
        EXPECT_EQ(reused(), saved) << what;
        ASSERT_EQ(rows.size(), found->second.size()) << what;
        for (std::size_t at = 0; at < rows.size(); at += static_cast<std::size_t>(vocab_))
            ASSERT_EQ(std::memcmp(rows.data() + at, found->second.data() + at, static_cast<std::size_t>(vocab_) * sizeof(float)), 0)
                << what << ": row " << at / static_cast<std::size_t>(vocab_) << " behind a prompt of " << tokens.size() << " tokens, " << saved << " of them saved";
    }

    /** @brief Every pair of a saved length and a number of new rows, with an answer of @p answer tokens between the two prompts. */
    void continueEvery(const std::vector<int> &saved, const std::vector<int> &more, int answer)
    {
        for (const int length : saved)
            for (const int rows : more)
            {
                if (length + rows + 3 > static_cast<int>(source_.size())) continue;
                const auto tokens = prompt(length + rows);
                (void)fromTheStart(tokens, 2);
                forget();
                (void)ask(prompt(length), answer);
                expect(tokens, 2, length, std::to_string(rows) + " new rows behind " + std::to_string(length));
                if (::testing::Test::HasFatalFailure()) return;
            }
    }
    /** @brief Which prompts a slot serves: those that begin with all of its tokens, and no other. @p length of at least 3. */
    void expectOnlyWholePrompts(int length, int more)
    {
        const auto saved = prompt(length), longer = prompt(length + more);
        const auto half = static_cast<std::size_t>(length) / 2, last = static_cast<std::size_t>(length) - 1;
        const std::vector<std::pair<Tokens, int>> cases{{longer, length}, {changed(longer, 0), 0}, {changed(longer, half), 0}, {changed(longer, last), 0}, {prompt(length - 1), 0}, {saved, length}};
        for (const auto &[tokens, reuse] : cases) (void)fromTheStart(tokens, 2);
        for (const auto &[tokens, reuse] : cases)
        {
            forget();
            (void)ask(saved, 1);
            expect(tokens, 2, reuse, "a prompt of " + std::to_string(tokens.size()) + " behind a saved one of " + std::to_string(length));
            if (::testing::Test::HasFatalFailure()) return;
        }
    }
    /** @brief Several conversations in @p slots slots: all of them continue, one more takes the place of the one used longest ago. */
    void expectConversationsToShare(int slots, int length, int more)
    {
        const auto round = [&](int conversation, int n) { return prompt(length + n * more, conversation); };
        for (int c = 0; c <= slots; ++c)
            for (int n = 0; n < 4; ++n) (void)fromTheStart(round(c, n), 1);
        const auto title = joined(round(1, 2), {1, 2, 3});
        (void)fromTheStart(title, 1);
        forget();
        for (int c = 0; c < slots; ++c) expect(round(c, 0), 1, 0, "first round of conversation " + std::to_string(c));
        for (int n = 1; n < 3; ++n)
            for (int c = slots - 1; c >= 0; --c) expect(round(c, n), 1, length + (n - 1) * more, "round " + std::to_string(n) + " of conversation " + std::to_string(c));
        if (::testing::Test::HasFatalFailure()) return;
        // Conversation slots - 1 was used longest ago.
        expect(round(slots, 0), 1, 0, "one conversation more than slots");
        expect(round(0, 3), 1, length + 2 * more, "a conversation that kept its slot");
        expect(round(slots - 1, 3), 1, 0, "the conversation that lost its slot returns");
        if (::testing::Test::HasFatalFailure() || slots < 3) return;
        forget();
        // A side request repeats the conversation and asks for something else. With a free slot it does not take its place.
        expect(round(1, 2), 1, 0, "a conversation");
        expect(title, 1, length + 2 * more, "a request for its title");
        expect(round(1, 3), 1, length + 2 * more, "its next round");
    }
    /**
     * @brief Conversations that begin with one system message: the first saves the state behind it, the others continue there.
     * @param shared Tokens of the system message; the token behind it is the one that ends it. The runner keeps at least four slots.
     */
    void expectConversationsToShareTheirBeginning(int shared, int more)
    {
        const int user = vocab_ - 1, minimum = shared;
        runner_.saveSharedBeginningBefore(user, minimum);
        const auto replaced = [&](Tokens tokens) {
            for (auto &token : tokens)
                if (token == user) token = 0;
            return tokens;
        };
        const auto conversation = [&](int c, int length, int system = 0) {
            auto tokens = replaced(prompt(shared, system));
            tokens.push_back(user);
            return joined(std::move(tokens), replaced(prompt(length, c)));
        };
        const auto brief = replaced(prompt(shared - 1));
        const auto belowMinimum = joined(joined(brief, {user}), replaced(prompt(more)));
        const std::vector<Tokens> all{conversation(1, more), conversation(2, more), conversation(3, 1), conversation(1, more + 3), conversation(4, more), conversation(5, more),
                                      conversation(1, more, 1), conversation(2, more, 1), belowMinimum, replaced(prompt(shared)),
                                      joined({user}, replaced(prompt(shared + more))), joined({user}, replaced(prompt(shared + more + 2)))};
        // The reference computes every prompt in one piece, as a server without the option does.
        runner_.saveSharedBeginningBefore(-1, minimum);
        for (const auto &tokens : all) (void)fromTheStart(tokens, 2);
        runner_.saveSharedBeginningBefore(user, minimum);
        expect(all[0], 2, 0, "the first conversation saves the system message on its way");
        expect(all[1], 2, shared, "the second conversation continues behind it");
        expect(all[2], 2, shared, "one token behind the system message and its end");
        expect(all[3], 2, shared + 1 + more, "the first conversation continues itself");
        for (const int c : {4, 5}) expect(all[static_cast<std::size_t>(c)], 2, shared, "conversation " + std::to_string(c) + " still finds it");
        expect(all[9], 2, shared, "the system message alone is a whole prompt");
        expect(all[6], 2, 0, "another system message");
        expect(all[7], 2, shared, "its second conversation");
        forget();
        expect(all[8], 2, 0, "a short beginning");
        (void)ask(joined(joined(brief, {user}), {0}), 0);
        EXPECT_EQ(reused(), 0) << "a beginning below the minimum is not saved";
        expect(all[10], 2, 0, "a conversation without a system message");
        expect(all[11], 2, shared + more + 1, "its next round");
        runner_.saveSharedBeginningBefore(-1, minimum);
        forget();
    }
    /** @brief Many requests in a random order of conversations and lengths. Reuse is whatever the slots hold; the bytes must not depend on it. */
    void expectAnyOrderToGiveTheSameBytes(const std::vector<int> &lengths, int conversations, int requests, unsigned seed)
    {
        for (int c = 0; c < conversations; ++c)
            for (const int length : lengths) (void)fromTheStart(prompt(length, c), 2);
        forget();
        std::mt19937 random(seed);
        int reusing = 0;
        for (int n = 0; n < requests; ++n)
        {
            const auto tokens = prompt(lengths[random() % lengths.size()], static_cast<int>(random() % static_cast<unsigned>(conversations)));
            const auto rows = ask(tokens, 2);
            ++compared;
            reusing += reused() > 0;
            ASSERT_TRUE(rows == expected_.at({tokens, 2})) << "request " << n << " of " << tokens.size() << " tokens, " << reused() << " reused";
        }
        EXPECT_GT(reusing, requests / 8) << "hardly any request continued a saved one";
        EXPECT_LT(reusing, requests);
    }
    std::size_t compared = 0;

private:
    IOrchestrationRunner &runner_;
    std::function<std::vector<float>()> row_;
    Tokens source_;
    int vocab_;
    std::map<std::pair<Tokens, int>, std::vector<float>> expected_;
};
} // namespace llaminar2::test
