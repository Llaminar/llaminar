/**
 * @file Test__ServingMTPWindow.cpp
 * @brief MTP rounds of a serving session on a model that is a hash of its input.
 *
 * The logits of model and predictor depend on the exact token history, so a wrong
 * history, seat or decision changes the output. Greedy requests and those with an
 * authored seed must give the tokens and decision logits of plain decoding; the
 * others must keep the distribution of the model.
 */
#include "execution/serving/ServingSession.h"
#include "utils/UnlimitedServingSeats.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

using namespace llaminar2;

namespace
{
constexpr int kVocab = 12, kContext = 64;
using Tokens = std::vector<std::int32_t>;

/** @param noise How far the predictor is from the model; zero for the model itself. */
std::vector<float> logitsAfter(std::span<const std::int32_t> history, float noise = 0.0f)
{
    std::uint64_t state = 14695981039346656037u;
    for (const auto token : history) state = (state ^ static_cast<std::uint64_t>(token + 1)) * 1099511628211u;
    std::mt19937_64 random(state);
    std::vector<float> logits(kVocab);
    for (auto &value : logits) value = static_cast<float>(random() % 1024) / 256.0f;
    for (auto &value : logits) value += noise * (static_cast<float>(random() % 1024) / 256.0f - 2.0f);
    return logits;
}

/** @brief Seats that know only their token history. */
class HashModel final : public IServingRowExecutor, public IServingMTPExecutor
{
public:
    /** @param policy Empty decodes without MTP. */
    HashModel(std::optional<MTPDepthPolicyConfig> policy, float noise) : noise_(noise)
    {
        if (policy) binding_ = ServingMTPBinding{this, *policy, 3};
    }
    int refused_slot = -1;           ///< The pool has no room for this seat's verifiers.
    std::size_t drafts = 0, verifiers = 0, shortened = 0;
    std::size_t draft_calls = 0, verifier_calls = 0;
    bool row_list = true;            ///< Requests with different numbers of drafts share a verifier.
    std::size_t uneven = 0;          ///< Requests with other row numbers than the first one of their verifier.

    // Rows
    bool forwardServingRows(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows) override
    {
        logits_.clear();
        for (std::size_t i = 0; i < slots.size(); ++i)
        {
            auto &history = seats_[slots[i]];
            history.insert(history.end(), rows[i].begin(), rows[i].end());
            logits_.push_back(logitsAfter(history));
        }
        return true;
    }
    bool stagePromptRows(std::shared_ptr<const PromptEmbeddingRows> rows) override { return !rows; }
    const float *servingRowLogits(int row) const override { return logits_.at(static_cast<std::size_t>(row)).data(); }
    const ServingMTPBinding *servingMTP() const override { return binding_ ? &*binding_ : nullptr; }
    IPooledServingSeats &seats() const override { return room_; }
    bool servingStepRefusedBeforeSubmission() const override { return false; }
    bool resetServingRow(int slot) override { seats_.erase(slot); return true; }

    // MTP
    bool bindServingMTP(PooledServingSlotOwner *, CPUServingMTPState *) override { return true; }
    int maxServingDraftDepth() const override { return 7; }
    bool proposeServingDrafts(std::span<const ServingDraftRequest> requests) override
    {
        ++draft_calls;
        std::vector<Tokens> histories;
        std::vector<bool> more(requests.size(), true);
        for (const auto &request : requests)
        {
            histories.push_back(seats_.at(request.slot));
            histories.back().push_back(request.fed_token);
            request.drafts->clear();
        }
        // One draft of every request that wants it, then the next one.
        for (int hop = 0; std::ranges::contains(more, true); ++hop)
            for (std::size_t i = 0; i < requests.size(); ++i)
            {
                if (!more[i]) continue;
                const auto draft = requests[i].select(hop, logitsAfter(histories[i], noise_));
                requests[i].drafts->push_back(draft.token);
                histories[i].push_back(draft.token);
                more[i] = draft.more && hop + 1 < requests[i].depth;
            }
        for (const auto &request : requests)
        {
            drafts += request.drafts->size();
            shortened += static_cast<int>(request.drafts->size()) < request.depth;
        }
        return true;
    }
    bool sharesVerifierAcrossDraftCounts() const override { return row_list; }
    bool forwardServingVerifier(std::span<const ServingVerifierRequest> requests) override
    {
        EXPECT_TRUE(staged_.empty()) << "the last verifier has been settled";
        if (std::ranges::contains(requests, refused_slot, &ServingVerifierRequest::slot)) return false;
        ++verifier_calls;
        verifiers += requests.size();
        logits_.clear();
        first_.clear();
        for (const auto &request : requests)
        {
            EXPECT_TRUE(row_list || request.rows.size() == requests.front().rows.size());
            uneven += request.rows.size() != requests.front().rows.size();
            auto history = seats_.at(request.slot);
            EXPECT_LE(history.size() + request.rows.size(), static_cast<std::size_t>(kContext));
            staged_.emplace_back(request.slot, Tokens{});
            first_.push_back(static_cast<int>(logits_.size()));
            for (const auto token : request.rows)
            {
                history.push_back(token);
                staged_.back().second.push_back(token);
                logits_.push_back(logitsAfter(history));
            }
        }
        return true;
    }
    const float *servingVerifierLogits(int request, int row) const override
    {
        return servingRowLogits(first_.at(static_cast<std::size_t>(request)) + row);
    }
    bool settleServingVerifier(std::span<const int> accepted) override
    {
        EXPECT_EQ(accepted.size(), staged_.size());
        for (std::size_t i = 0; i < accepted.size(); ++i)
        {
            auto &[slot, tokens] = staged_[i];
            auto &history = seats_.at(slot);
            history.insert(history.end(), tokens.begin(), tokens.begin() + accepted[i]);
        }
        staged_.clear();
        return true;
    }
    bool servingVerifierRefusedBeforeSubmission() const override { return true; }

private:
    const float noise_;
    std::optional<ServingMTPBinding> binding_;
    mutable llaminar2::test::UnlimitedServingSeats room_;
    std::map<int, Tokens> seats_;
    std::vector<std::vector<float>> logits_;
    std::vector<std::pair<int, Tokens>> staged_; ///< Verifier rows of every seat.
    std::vector<int> first_;                     ///< First verifier row of every seat.
};

/** @brief A request, and what its client does. */
struct Client
{
    ServingBatchRequest request;
    std::deque<int> turns; ///< Paced: grant so many tokens, or force token -(turn + 1).
    int starts = 0;        ///< Step of its submission.
};

struct Outcome
{
    Tokens tokens;
    std::vector<std::uint64_t> digests;
    ServingFinishReason finish = ServingFinishReason::None;
    std::optional<ServingMTPReport> mtp;
    std::string error;
};

std::map<std::uint64_t, Outcome> serve(HashModel &model, std::vector<Client> clients, int capacity = 3)
{
    ServingSession session(model, kContext, kVocab, 5);
    std::string error;
    EXPECT_TRUE(session.begin(capacity, capacity, error, nullptr, static_cast<int>(clients.size()))) << error;
    std::map<std::uint64_t, Outcome> outcomes;
    std::map<std::uint64_t, std::size_t> wanted; // Tokens after which a client acts again.
    std::size_t open = clients.size();
    for (std::size_t step = 0; open && step < 1000 + 10 * clients.size(); ++step)
    {
        for (auto &client : clients)
        {
            const auto id = client.request.id;
            if (static_cast<std::size_t>(client.starts) == step)
            {
                EXPECT_NE(session.submit(client.request, error), ServingSubmissionOutcome::Refused) << error;
                wanted[id] = 0;
            }
            if (static_cast<std::size_t>(client.starts) > step || !client.request.paced || outcomes[id].finish != ServingFinishReason::None ||
                outcomes[id].tokens.size() < wanted[id])
                continue;
            const int turn = client.turns.empty() ? kContext : client.turns.front();
            if (!client.turns.empty()) client.turns.pop_front();
            if (turn > 0) session.grant(id, turn);
            else session.force(id, -turn - 1);
            wanted[id] += turn > 0 ? static_cast<std::size_t>(turn) : 1;
        }
        for (auto &event : session.step())
        {
            auto &outcome = outcomes[event.id];
            outcome.tokens.insert(outcome.tokens.end(), event.tokens.begin(), event.tokens.end());
            outcome.digests.insert(outcome.digests.end(), event.logit_digests.begin(), event.logit_digests.end());
            EXPECT_EQ(event.mtp.has_value(), event.finished() && model.servingMTP());
            if (!event.finished()) continue;
            outcome.finish = event.finish;
            outcome.mtp = event.mtp;
            outcome.error = event.error;
            EXPECT_EQ(event.completion_tokens, static_cast<int>(outcome.tokens.size()));
            --open;
        }
    }
    EXPECT_EQ(open, 0u) << "every request ends";
    session.end();
    return outcomes;
}

MTPDepthPolicyConfig fixedDepth() { return {}; }
MTPDepthPolicyConfig dynamicDepth(int min = 1)
{
    MTPRuntimeConfig config;
    config.enabled = true;
    config.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    config.depth_policy.backend = MTPDepthPolicyBackend::CPU;
    config.depth_policy.min_depth = min;
    return resolveMTPDepthPolicyConfig(config);
}
} // namespace

/**
 * @test Random clients with every kind of request state: sampling with penalties,
 * stops, budgets, a full context, pacing and forced tokens, alone and together.
 * MTP never changes what a greedy or seeded request says.
 */
TEST(ServingMTPWindow, RoundsGiveTheTokensOfPlainDecoding)
{
    std::size_t accepted = 0, rejected = 0, shortened = 0, stops = 0, calls = 0, rounds = 0, uneven = 0;
    for (unsigned seed = 1; seed <= 200; ++seed)
    {
        std::mt19937 random(seed);
        const auto pick = [&](int count) { return static_cast<int>(random() % static_cast<unsigned>(count)); };
        std::vector<Client> clients;
        for (int i = 0; i < 6; ++i)
        {
            Client client;
            auto &request = client.request;
            request.id = static_cast<std::uint64_t>(i + 1);
            for (int token = pick(20); token >= 0; --token) request.prompt.push_back(pick(kVocab));
            request.max_new_tokens = 1 + pick(60);
            request.record_logit_digests = true;
            if (pick(2)) request.stop_tokens = {pick(kVocab)};
            auto &sampling = request.sampling;
            sampling.seed = 1 + static_cast<unsigned>(pick(1000));
            sampling.temperature = pick(2) ? 0.0f : 0.8f;
            sampling.top_k = sampling.temperature == 0.0f ? 1 : pick(2) ? 5 : 0;
            sampling.top_p = pick(2) ? 1.0f : 0.9f;
            if (pick(3) == 0) sampling.repetition_penalty = 1.3f;
            if (pick(3) == 0) sampling.frequency_penalty = 0.4f;
            client.starts = pick(12);
            request.paced = pick(3) == 0;
            for (int turn = request.paced ? 4 : 0; turn > 0; --turn) client.turns.push_back(pick(3) ? 1 + pick(6) : -1 - pick(kVocab));
            clients.push_back(client);
        }
        HashModel plain(std::nullopt, 0.0f);
        const auto expected = serve(plain, clients);
        for (const auto &[name, policy] : std::map<std::string, MTPDepthPolicyConfig>{
                 {"fixed", fixedDepth()}, {"dynamic", dynamicDepth()}, {"from zero", dynamicDepth(0)}})
            for (const float noise : {0.0f, 0.3f, 2.0f})
            for (const bool row_list : {false, true})
            {
                SCOPED_TRACE("seed " + std::to_string(seed) + " " + name + " noise " + std::to_string(noise) + (row_list ? " row list" : " equal rows"));
                HashModel model(policy, noise);
                model.row_list = row_list;
                const auto got = serve(model, clients);
                std::uint64_t runs = 0, drafts = 0;
                for (const auto &[id, outcome] : got)
                {
                    SCOPED_TRACE(id);
                    EXPECT_EQ(outcome.tokens, expected.at(id).tokens);
                    EXPECT_EQ(outcome.digests, expected.at(id).digests);
                    EXPECT_EQ(outcome.finish, expected.at(id).finish) << outcome.error;
                    stops += outcome.finish == ServingFinishReason::Stop;
                    const auto &[summary, verifier_runs, verifier_tokens] = outcome.mtp.value();
                    EXPECT_TRUE(summary.enabled);
                    EXPECT_EQ(verifier_tokens, summary.draft_steps + verifier_runs);
                    EXPECT_LE(summary.accepted_tokens, summary.draft_steps);
                    EXPECT_LE(summary.rejected_tokens, verifier_runs);
                    runs += verifier_runs;
                    drafts += summary.draft_steps;
                    accepted += summary.accepted_tokens;
                    rejected += summary.rejected_tokens;
                }
                EXPECT_EQ(runs, model.verifiers);
                EXPECT_EQ(drafts, model.drafts);
                if (row_list) EXPECT_EQ(model.verifier_calls, model.draft_calls) << "one verifier per step";
                else
                {
                    calls += model.verifier_calls;
                    rounds += model.verifiers;
                }
                uneven += model.uneven;
                if (name != "dynamic") EXPECT_EQ(model.shortened, 0u) << "only the dynamic policy ends a chain";
                shortened += model.shortened;
                if (testing::Test::HasFailure()) return;
            }
    }
    EXPECT_GT(accepted, 10000u);
    EXPECT_GT(rejected, 5000u);
    EXPECT_GT(shortened, 1000u);
    EXPECT_GT(stops, 100u);
    EXPECT_LT(calls * 5, rounds * 4) << "requests share verifiers";
    EXPECT_GT(uneven, 1000u);
}

/**
 * @test Requests without a seed use probability-ratio acceptance. Whatever the
 * predictor proposes, each token must keep the distribution that the model gives it.
 */
TEST(ServingMTPWindow, UnseededRequestsKeepTheDistributionOfTheModel)
{
    constexpr int kRequests = 24000;
    HashModel model(fixedDepth(), 1.0f);
    std::vector<Client> clients(kRequests);
    for (int i = 0; i < kRequests; ++i)
    {
        auto &request = clients[static_cast<std::size_t>(i)].request;
        request.id = static_cast<std::uint64_t>(i + 1);
        request.prompt = {1, 2, 3};
        request.max_new_tokens = 4;
        request.sampling.temperature = 0.9f;
        request.sampling.top_k = 0;
        request.sampling.top_p = 1.0f;
        request.sampling.seed = 0;
    }
    const auto outcomes = serve(model, clients, 64);
    std::uint64_t tests = 0, accepts = 0, residuals = 0;
    std::map<Tokens, std::vector<int>> next; // By history: how often each token followed.
    for (const auto &[id, outcome] : outcomes)
    {
        ASSERT_EQ(outcome.tokens.size(), 4u);
        Tokens history{1, 2, 3};
        for (std::size_t i = 0; i < 3; ++i)
        {
            auto &counts = next[history];
            counts.resize(kVocab);
            ++counts[static_cast<std::size_t>(outcome.tokens[i])];
            history.push_back(outcome.tokens[i]);
        }
        tests += outcome.mtp->summary.stochastic_accept_tests;
        accepts += outcome.mtp->summary.stochastic_accepts;
        residuals += outcome.mtp->summary.stochastic_residual_samples;
    }
    EXPECT_EQ(tests, accepts + residuals);
    EXPECT_GT(accepts, tests / 5);
    EXPECT_GT(residuals, tests / 5);
    double statistic = 0, degrees = 0;
    for (const auto &[history, counts] : next)
    {
        int total = 0;
        for (const int count : counts) total += count;
        Sampler sampler(1);
        const auto &sampling = clients.front().request.sampling;
        const auto logits = logitsAfter(history);
        for (const auto &entry : sampler.compute_distribution(logits.data(), kVocab, sampling))
        {
            const double expected = total * static_cast<double>(entry.probability);
            const double difference = counts[static_cast<std::size_t>(entry.token_id)] - expected;
            statistic += difference * difference / expected;
            degrees += 1;
        }
        degrees -= 1;
    }
    EXPECT_GT(degrees, 1000);
    EXPECT_LT(std::abs(statistic - degrees) / std::sqrt(2 * degrees), 6.0) << statistic << " for " << degrees;
}

/** @test Requests with drafts of equal number go through one draft call and one verifier per step. */
TEST(ServingMTPWindow, EqualRequestsShareEveryForward)
{
    std::vector<Client> clients(4);
    for (int i = 0; i < 4; ++i)
    {
        auto &request = clients[static_cast<std::size_t>(i)].request;
        request.id = static_cast<std::uint64_t>(i + 1);
        request.prompt = {i, 2, 3};
        request.max_new_tokens = 21;
        request.sampling.temperature = 0.0f;
    }
    HashModel model(fixedDepth(), 0.0f); // Every draft is right, so all stay in step.
    const auto outcomes = serve(model, clients, 4);
    for (const auto &[id, outcome] : outcomes) EXPECT_EQ(outcome.tokens.size(), 21u);
    // One prompt enters per step, so the five rounds of four requests overlap in eight steps.
    EXPECT_EQ(model.verifiers, 20u);
    EXPECT_EQ(model.verifier_calls, 8u);
    EXPECT_EQ(model.draft_calls, 8u);
}

/** @test A verifier that finds no room ends only its own request. */
TEST(ServingMTPWindow, RefusedVerifierEndsOnlyItsRequest)
{
    std::vector<Client> clients(3);
    for (int i = 0; i < 3; ++i)
    {
        auto &request = clients[static_cast<std::size_t>(i)].request;
        request.id = static_cast<std::uint64_t>(i + 1);
        request.prompt = {i, 2, 3};
        request.max_new_tokens = 9;
        request.sampling.temperature = 0.0f;
    }
    HashModel plain(std::nullopt, 0.0f), model(fixedDepth(), 0.5f);
    model.refused_slot = 1;
    const auto expected = serve(plain, clients);
    const auto got = serve(model, clients);
    for (const auto &[id, outcome] : got)
        if (id == 2) EXPECT_EQ(outcome.finish, ServingFinishReason::Error);
        else EXPECT_EQ(outcome.tokens, expected.at(id).tokens);
}
