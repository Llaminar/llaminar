/**
 * @file Test__ServingPenaltyRulesReplay.cpp
 * @brief DRY penalties that grow with a text equal those of the host sampler, which reads the whole text each time.
 */
#include "kernels/common/ServingPenaltyRules.h"
#include "utils/Sampler.h"

#include <gtest/gtest.h>

#include <map>
#include <random>
#include <string>
#include <vector>

namespace
{
using namespace llaminar2;
using namespace llaminar2::serving_penalty;

/** @brief The device kernel, one place after another. */
class Text
{
public:
    explicit Text(const DrySettings &d) : d_(d) {}
    std::map<int, float> add(std::int32_t token)
    {
        outputs_.push_back(token);
        const std::uint32_t n = outputs_.size(), window = d_.window(n);
        std::vector<std::uint32_t> now(n);
        std::uint32_t limit = window;
        for (std::uint32_t age = 0; age < window; ++age)
            if (const int longest = breakerAt(d_, outputs_.data(), n, n - 1u - age); longest >= 0) { limit = repeatLimit(age, longest); break; }
        std::map<int, float> penalties;
        for (std::uint32_t place = 0; place + 1u < n; ++place)
        {
            now[place] = matchLength(outputs_.data(), n, place, before_.data());
            const float penalty = repeatPenalty(d_, n, place, now[place], limit);
            const int follows = outputs_[place + 1u];
            if (penalty != 0.0f && !isBreaker(d_, follows) && std::abs(penalty) > std::abs(penalties[follows])) penalties[follows] = penalty;
        }
        std::erase_if(penalties, [](const auto &e) { return e.second == 0.0f; });
        before_ = now;
        return penalties;
    }

private:
    DrySettings d_;
    std::vector<std::int32_t> outputs_;
    std::vector<std::uint32_t> before_;
};

TEST(Test__ServingPenaltyRulesReplay, EveryStepEqualsTheHostSampler)
{
    std::mt19937 random(11);
    long compared = 0, with_breaker = 0;
    for (int round = 0; round < 400; ++round)
    {
        const int alphabet = 2 + random() % 6, vocabulary = 8;
        DrySettings d{};
        d.multiplier = random() % 4 ? 0.8f : -0.3f;
        d.base = std::vector<float>{1.0f, 1.0000005f, 1.1f, 1.75f, 4.0f}[random() % 5];
        d.allowed = random() % 4;
        d.last_n = random() % 2 ? -1 : 1 + static_cast<int>(random() % 50);
        std::vector<std::vector<int>> breakers(random() % 4);
        for (auto &b : breakers)
        {
            for (int n = 1 + random() % 3; n; --n) b.push_back(random() % alphabet);
            ASSERT_TRUE(addBreaker(d, b.data(), b.size()));
        }
        SamplingParams p;
        p.dry_multiplier = d.multiplier; p.dry_base = d.base; p.dry_allowed_length = d.allowed; p.dry_penalty_last_n = d.last_n;
        Sampler sampler(1);
        std::vector<std::string> names;
        for (std::size_t b = 0; b < breakers.size(); ++b) names.push_back(std::to_string(b));
        sampler.initDryBreakers(names, [&](const std::string &name) { return breakers[std::stoi(name)]; });
        Text text(d);
        const bool copies = random() % 2; // Some texts end in one long repetition.
        std::vector<int> said;
        for (int n = 0; n < 150; ++n)
        {
            const int token = copies && n > 40 ? said[n - 7] : static_cast<int>(random() % alphabet);
            said.push_back(token);
            sampler.record_token(token);
            const auto got = text.add(token);
            std::map<int, float> want;
            for (const auto &e : sampler.compute_penalty_map(p, vocabulary)) want[e.token_id] = e.penalty;
            ASSERT_EQ(got, want) << "round " << round << ", output " << n;
            compared += want.size();
            with_breaker += !want.empty() && !breakers.empty();
        }
    }
    EXPECT_GT(compared, 10000);
    EXPECT_GT(with_breaker, 1000);
}

/** The host sampler took the last token of a sequence for its first one and then never found it in a text. */
TEST(Test__ServingPenaltyRulesReplay, ABreakerOfSeveralTokensIsFoundInReadingOrder)
{
    SamplingParams p;
    p.dry_multiplier = 1.0f; p.dry_base = 2.0f; p.dry_allowed_length = 1; p.dry_penalty_last_n = -1;
    const auto penalized = [&](const std::vector<int> &breaker) {
        Sampler sampler(1);
        sampler.initDryBreakers({"breaker"}, [&](const std::string &) { return breaker; });
        for (const int token : {1, 2, 3, 4, 1, 2, 3}) sampler.record_token(token); // 4 would repeat "1 2 3 4".
        std::map<int, float> penalties;
        for (const auto &e : sampler.compute_penalty_map(p, 8)) penalties[e.token_id] = e.penalty;
        return penalties;
    };
    EXPECT_EQ(penalized({7}).at(4), 4.0f) << "three tokens match, one is allowed";
    EXPECT_EQ(penalized({1, 2}).at(4), 1.0f) << "only the token after the breaker counts";
    EXPECT_EQ(penalized({2, 1}).at(4), 4.0f) << "these two tokens never follow each other in this order";
    EXPECT_TRUE(penalized({2, 3}).empty()) << "nothing follows the breaker yet";
}

/** The breakers of a request reached no sampler: only tests installed them. */
TEST(Test__ServingPenaltyRulesReplay, ASamplerUsesTheBreakersOfTheRequest)
{
    SamplingParams p;
    p.dry_multiplier = 1.0f; p.dry_base = 2.0f; p.dry_allowed_length = 1; p.dry_penalty_last_n = -1;
    Sampler sampler(1);
    for (const int token : {1, 2, 3, 4, 1, 2, 3}) sampler.record_token(token);
    const auto penalty = [&] { const auto all = sampler.compute_penalty_map(p, 8); return all.empty() ? 0.0f : all.begin()->penalty; };
    EXPECT_EQ(penalty(), 4.0f);
    p.dry_breaker_tokens = {{1, 2}};
    EXPECT_EQ(penalty(), 1.0f);
    p.dry_breaker_tokens = {{3}};
    EXPECT_EQ(penalty(), 0.0f);
    p.dry_breaker_tokens.clear();
    EXPECT_EQ(penalty(), 4.0f) << "the next request has other settings";
}

TEST(Test__ServingPenaltyRulesReplay, TooManyBreakersAreRefused)
{
    DrySettings d{};
    const std::vector<std::int32_t> tokens(kMaxBreakerTokens + 1, 3);
    EXPECT_FALSE(addBreaker(d, tokens.data(), tokens.size()));
    for (std::uint32_t i = 0; i < kMaxBreakers; ++i) EXPECT_TRUE(addBreaker(d, tokens.data(), 1));
    EXPECT_FALSE(addBreaker(d, tokens.data(), 1));
    EXPECT_EQ(d.breakers, kMaxBreakers);
}
} // namespace
