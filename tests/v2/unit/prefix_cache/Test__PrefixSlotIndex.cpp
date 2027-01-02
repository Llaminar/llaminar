/**
 * @file Test__PrefixSlotIndex.cpp
 * @brief A slot serves exactly the prompts that begin with all of its tokens, and its place goes to the conversation that needs it least.
 */
#include "execution/prefix_cache/PrefixSlotIndex.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <random>
#include <vector>

using namespace llaminar2;

namespace
{
using Tokens = std::vector<std::int32_t>;
Tokens counting(int first, int count)
{
    Tokens tokens(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) tokens[static_cast<std::size_t>(i)] = first + i;
    return tokens;
}
int save(PrefixSlotIndex &index, const Tokens &prompt, bool logits = true, PrefixSlotContent content = PrefixSlotContent::Conversation)
{
    const int slot = index.claim(prompt, content);
    EXPECT_EQ(index.tokens(slot), 0) << "a claimed slot is empty until it is published";
    EXPECT_NE(index.find(prompt), std::optional(slot));
    index.publish(slot, prompt, logits, content);
    return slot;
}
} // namespace

TEST(PrefixSlotIndex, FindsTheLongestWholePrompt)
{
    PrefixSlotIndex index(4, 64);
    EXPECT_FALSE(index.find(counting(0, 9)));
    const int brief = save(index, counting(0, 5)), longer = save(index, counting(0, 9)), other = save(index, counting(100, 20));
    EXPECT_EQ(index.find(counting(0, 5)), brief);
    EXPECT_EQ(index.find(counting(0, 8)), brief);
    EXPECT_EQ(index.find(counting(0, 9)), longer);
    EXPECT_EQ(index.find(counting(0, 30)), longer);
    EXPECT_EQ(index.find(counting(100, 21)), other);
    EXPECT_FALSE(index.find(counting(0, 4))) << "a prompt that ends inside a saved one";
    EXPECT_FALSE(index.find({}));
    index.clear();
    EXPECT_FALSE(index.find(counting(0, 30)));
}

TEST(PrefixSlotIndex, OneOtherTokenIsAnotherConversation)
{
    PrefixSlotIndex index(1, 64);
    const auto saved = counting(0, 33);
    save(index, saved);
    for (std::size_t place = 0; place < saved.size(); ++place)
    {
        auto prompt = counting(0, 40);
        prompt[place] += 1000;
        EXPECT_FALSE(index.find(prompt)) << "token " << place;
    }
    EXPECT_TRUE(index.find(counting(0, 40)));
}

TEST(PrefixSlotIndex, WholePromptNeedsItsLogits)
{
    PrefixSlotIndex index(2, 64);
    const int slot = save(index, counting(0, 9), false);
    EXPECT_FALSE(index.find(counting(0, 9)));
    EXPECT_EQ(index.find(counting(0, 10)), slot);
    EXPECT_EQ(save(index, counting(0, 9), true), slot) << "the same prompt takes no second slot";
    EXPECT_EQ(index.find(counting(0, 9)), slot);
}

TEST(PrefixSlotIndex, ConversationReplacesItselfWhenAllSlotsAreInUse)
{
    PrefixSlotIndex index(3, 64);
    const int a = save(index, counting(0, 5)), b = save(index, counting(100, 5)), c = save(index, counting(200, 5));
    EXPECT_EQ(save(index, counting(200, 9)), c) << "also when others were used longer ago";
    EXPECT_EQ(save(index, counting(0, 9)), a);
    index.use(b);
    EXPECT_EQ(save(index, counting(300, 5)), c) << "used longest ago";
    EXPECT_TRUE(index.find(counting(0, 10)));
    EXPECT_TRUE(index.find(counting(100, 10)));
    EXPECT_FALSE(index.find(counting(200, 10)));
}

TEST(PrefixSlotIndex, EarlierStateStaysWhileThereIsRoom)
{
    PrefixSlotIndex index(3, 64);
    const int round = save(index, counting(0, 9));
    auto title = counting(0, 9);
    title.insert(title.end(), {500, 501});
    save(index, title);
    EXPECT_EQ(index.find(counting(0, 20)), round) << "a side request must not take the conversation's place";
    index.use(round);
    save(index, counting(0, 20));
    // Full. The next conversation takes an earlier state, no end of a conversation.
    save(index, counting(700, 4));
    EXPECT_TRUE(index.find(counting(0, 21)));
    EXPECT_EQ(index.tokens(*index.find(counting(0, 21))), 20);
    title.push_back(502);
    EXPECT_EQ(index.tokens(*index.find(title)), 11);
    EXPECT_TRUE(index.find(counting(700, 5)));
}

/** @brief A shared beginning keeps its one slot: conversations neither take it nor count it as their own earlier state. */
TEST(PrefixSlotIndex, OneSlotKeepsTheSharedBeginning)
{
    PrefixSlotIndex index(3, 64);
    const auto conversation = [](int first, int count) {
        auto tokens = counting(0, 8);
        for (int i = 0; i < count; ++i) tokens.push_back(first + i);
        return tokens;
    };
    const int shared = save(index, counting(0, 8), true, PrefixSlotContent::SharedBeginning);
    const int a = save(index, conversation(100, 3)), b = save(index, conversation(200, 3));
    EXPECT_EQ(save(index, conversation(100, 6)), a) << "a conversation replaces itself";
    EXPECT_EQ(index.find(conversation(300, 3)), shared);
    EXPECT_EQ(save(index, conversation(300, 3)), b) << "used longest ago, apart from the shared beginning";
    for (int first = 400; first < 2000; first += 100) EXPECT_NE(save(index, conversation(first, 3)), shared);
    // Another agent with another system message.
    EXPECT_EQ(save(index, counting(5000, 9), true, PrefixSlotContent::SharedBeginning), shared);
    EXPECT_FALSE(index.find(conversation(3000, 2)));
    EXPECT_EQ(index.find(counting(5000, 10)), shared);
    // What was a conversation may turn out to be the beginning of others.
    index.clear();
    const int whole = save(index, counting(0, 8));
    EXPECT_EQ(save(index, counting(0, 8), true, PrefixSlotContent::SharedBeginning), whole);
    save(index, counting(700, 3));
    save(index, counting(800, 3));
    EXPECT_NE(save(index, counting(900, 3)), whole);
}

/** @brief Every card has an index of its own. Equal requests must leave equal slots, and a find must be what a plain search gives. */
TEST(PrefixSlotIndex, EqualRequestsLeaveEqualSlots)
{
    std::mt19937 random(5);
    PrefixSlotIndex first(4, 64), second(4, 64);
    std::vector<Tokens> held(4);
    for (int n = 0; n < 5000; ++n)
    {
        Tokens prompt(1 + random() % 12);
        for (auto &token : prompt) token = static_cast<std::int32_t>(random() % 2);
        const auto found = first.find(prompt);
        ASSERT_EQ(found, second.find(prompt));
        std::size_t longest = 0;
        for (const auto &tokens : held)
            if (tokens.size() <= prompt.size() && std::equal(tokens.begin(), tokens.end(), prompt.begin())) longest = std::max(longest, tokens.size());
        ASSERT_EQ(found ? static_cast<std::size_t>(first.tokens(*found)) : 0u, longest);
        if (found) { first.use(*found); second.use(*found); }
        if (longest == prompt.size()) continue;
        const int slot = save(first, prompt);
        ASSERT_EQ(slot, save(second, prompt));
        held[static_cast<std::size_t>(slot)] = prompt;
    }
}

TEST(PrefixSlotIndex, RefusesUseOutOfOrder)
{
    EXPECT_THROW(PrefixSlotIndex(0, 64), std::invalid_argument);
    EXPECT_THROW(PrefixSlotIndex(1, 0), std::invalid_argument);
    PrefixSlotIndex index(1, 64);
    save(index, counting(0, 3));
    EXPECT_THROW(index.publish(0, counting(0, 4), true), std::logic_error) << "the slot was not claimed";
    EXPECT_THROW(index.publish(index.claim(counting(0, 4)), {}, true), std::logic_error);
}
