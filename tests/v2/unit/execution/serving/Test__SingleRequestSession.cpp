/**
 * @file Test__SingleRequestSession.cpp
 * @brief A runner that holds one request at a time serves many, one after the other.
 *
 * The runner here is a script: its tokens are a hash of the prompt and of the
 * tokens so far, it can return several tokens per step like MTP does, and it
 * fails the test when a request finds the state of another one.
 *
 * Device-free; no model.
 */
#include "MockOrchestrationRunner.h"
#include "execution/PromptEmbeddingRows.h"
#include "execution/serving/SingleRequestSession.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <random>
#include <stdexcept>
#include <vector>

namespace llaminar2
{
namespace
{
constexpr int32_t kStop = 7;

class ScriptedRunner : public testing::NiceMock<test::MockOrchestrationRunner>
{
public:
    int burst = 1;               ///< Tokens of one decode step.
    bool refuse_prefill = false; ///< Applies once.
    bool throw_in_decode = false;
    bool fail_release = false;
    bool fail_maintenance = false; ///< Applies once.
    int releases = 0;
    std::uint64_t maintained = 0; ///< Committed tokens that maintenance has seen.
    std::vector<std::vector<int32_t>> prefills;
    std::shared_ptr<const PromptEmbeddingRows> staged, used;

    void setSamplingParams(const SamplingParams &params) override
    {
        if (params.dry_multiplier != 0.0f) throw std::invalid_argument("unsupported law");
        seed_ = params.seed;
    }
    void setStopTokens(const std::vector<int32_t> &tokens) override { stop_ = tokens; }
    bool setNextPromptEmbeddingRows(std::shared_ptr<const PromptEmbeddingRows> rows) override
    {
        staged = std::move(rows);
        return true;
    }
    bool prefill(const std::vector<int32_t> &tokens) override
    {
        EXPECT_TRUE(history_.empty()) << "the request before this one was not released";
        used = std::exchange(staged, nullptr);
        prefills.push_back(tokens);
        history_ = tokens;
        return !std::exchange(refuse_prefill, false);
    }
    std::vector<DecodeStepBudget> decode_budgets;
    void setDecodeStepTokenBudget(int tokens) override { budget_ = tokens; }
    void setDecodeStepBudget(DecodeStepBudget budget) override
    {
        decode_budgets.push_back(budget);
        budget_ = budget.tokens();
    }
    GenerationResult decodeStep() override
    {
        if (std::exchange(throw_in_decode, false)) throw std::runtime_error("the forward broke");
        EXPECT_FALSE(history_.empty()) << "nothing was prefilled";
        GenerationResult result;
        for (int i = 0; i < std::min(burst, budget_) && !result.is_complete; ++i)
        {
            result.tokens.push_back(next());
            result.is_complete = std::find(stop_.begin(), stop_.end(), result.tokens.back()) != stop_.end();
            if (!result.is_complete) history_.push_back(result.tokens.back());
        }
        return result;
    }
    GenerationResult forceDecodeToken(int32_t token) override
    {
        history_.push_back(token);
        return {.tokens = {token}};
    }
    RequestRuntimeSummary requestRuntimeSummary() const override
    {
        RequestRuntimeSummary summary;
        EXPECT_FALSE(history_.empty()) << "a report about no request";
        summary.prefix_request.requested_tokens = static_cast<int>(prefills.back().size());
        return summary;
    }
    bool maybeApplyMoERebalance(std::uint64_t tokens) override
    {
        EXPECT_FALSE(history_.empty()) << "maintenance belongs before the release of the request";
        maintained += tokens;
        return !std::exchange(fail_maintenance, false);
    }
    void clearCache() override
    {
        ++releases;
        if (fail_release) throw std::runtime_error("the device is gone");
        history_.clear();
    }
    const std::string &lastError() const override { return error_; }

private:
    int32_t next() const
    {
        std::uint64_t hash = 1469598103934665603ull + seed_;
        for (const auto token : history_) hash = (hash ^ static_cast<std::uint32_t>(token)) * 1099511628211ull;
        return 8 + static_cast<int32_t>((hash >> 20) % 90);
    }
    std::vector<int32_t> history_, stop_;
    unsigned int seed_ = 0;
    int budget_ = 0;
    std::string error_ = "scripted refusal";
};

ServingBatchRequest makeRequest(std::uint64_t id, int prompt, int output)
{
    ServingBatchRequest request{.id = id, .max_new_tokens = output, .stop_tokens = {kStop}};
    for (int i = 0; i < prompt; ++i) request.prompt.push_back(static_cast<int32_t>(100 * id + i));
    request.sampling.seed = static_cast<unsigned int>(id);
    return request;
}

struct Outcome
{
    std::vector<int32_t> tokens;
    ServingFinishReason finish = ServingFinishReason::None;
    std::string error;
    bool summarized = false;
};

class SingleRequestSessionTest : public testing::Test
{
protected:
    ScriptedRunner runner;
    SingleRequestSession session{runner, 64, 3};
    std::map<std::uint64_t, Outcome> outcomes;
    std::vector<std::uint64_t> finished; ///< In order.

    void submit(ServingBatchRequest request)
    {
        std::string error;
        ASSERT_NE(session.submit(std::move(request), error), ServingSubmissionOutcome::Refused) << error;
    }
    void step()
    {
        for (const auto &event : session.step())
        {
            auto &outcome = outcomes[event.id];
            EXPECT_TRUE(event.started_at || event.finished());
            EXPECT_TRUE(event.prompt_ready_at || event.tokens.empty());
            EXPECT_EQ(outcome.finish, ServingFinishReason::None) << "output after the end of request " << event.id;
            outcome.tokens.insert(outcome.tokens.end(), event.tokens.begin(), event.tokens.end());
            EXPECT_EQ(event.completion_tokens, static_cast<int>(outcome.tokens.size()));
            if (!event.finished()) continue;
            outcome.finish = event.finish;
            outcome.error = event.error;
            outcome.summarized = event.runtime.has_value();
            finished.push_back(event.id);
        }
    }
    void run()
    {
        for (int i = 0; i < 500 && session.hasRunnableWork(); ++i) step();
    }
    /** @brief The tokens of a request that has the runner for itself. */
    static std::vector<int32_t> alone(const ServingBatchRequest &request)
    {
        ScriptedRunner own;
        own.setSamplingParams(request.sampling);
        own.setStopTokens(request.stop_tokens);
        EXPECT_TRUE(own.prefill(request.prompt));
        std::vector<int32_t> tokens;
        for (bool complete = false; !complete && static_cast<int>(tokens.size()) < request.max_new_tokens;)
        {
            own.setDecodeStepTokenBudget(1);
            const auto result = own.decodeStep();
            tokens.insert(tokens.end(), result.tokens.begin(), result.tokens.end());
            complete = result.is_complete;
        }
        return tokens;
    }
};

/** @test Requests run in arrival order, each with the output it has alone, also with several tokens per step. */
TEST_F(SingleRequestSessionTest, RunsOneRequestAfterTheOther)
{
    for (const int burst : {1, 3})
    {
        runner.burst = burst;
        outcomes.clear();
        finished.clear();
        std::vector<ServingBatchRequest> requests{makeRequest(1, 5, 9), makeRequest(2, 3, 4), makeRequest(3, 8, 11)};
        for (const auto &request : requests) submit(request);
        EXPECT_EQ(session.occupancy().queued, 3);
        step();
        EXPECT_EQ(session.occupancy().resident, 1);
        run();
        EXPECT_EQ(finished, (std::vector<std::uint64_t>{1, 2, 3}));
        for (const auto &request : requests)
        {
            const auto &outcome = outcomes.at(request.id);
            EXPECT_EQ(outcome.tokens, alone(request)) << request.id;
            EXPECT_EQ(outcome.finish, ServingFinishReason::Length);
            EXPECT_TRUE(outcome.summarized);
        }
        EXPECT_TRUE(session.idle());
    }
}

/** @test A stop token ends the request and is part of its output. */
TEST_F(SingleRequestSessionTest, StopTokenEndsTheRequest)
{
    auto request = makeRequest(1, 4, 20);
    request.stop_tokens = {alone(request).at(5)};
    const auto expected = alone(request);
    ASSERT_LT(expected.size(), 20u);
    submit(request);
    run();
    EXPECT_EQ(outcomes.at(1).finish, ServingFinishReason::Stop);
    EXPECT_EQ(outcomes.at(1).tokens, expected);
}

/** @test A paced request computes its prompt at once and then waits for grants. A step never exceeds a grant. */
TEST_F(SingleRequestSessionTest, PacedRequestProducesOnlyGrantedTokens)
{
    runner.burst = 4;
    auto request = makeRequest(1, 5, 10);
    request.paced = true;
    const auto expected = alone(request);
    submit(request);
    run();
    EXPECT_EQ(runner.prefills.size(), 1u);
    EXPECT_TRUE(outcomes.at(1).tokens.empty());
    session.grant(1, 3);
    run();
    EXPECT_EQ(outcomes.at(1).tokens.size(), 3u);
    ASSERT_FALSE(runner.decode_budgets.empty());
    EXPECT_EQ(runner.decode_budgets.back().tokens(), 3);
    EXPECT_EQ(runner.decode_budgets.back().boundary(), DecodeStepBudgetBoundary::PublicationWindow);
    session.force(1, 55);
    run();
    ASSERT_EQ(outcomes.at(1).tokens.size(), 4u);
    EXPECT_EQ(outcomes.at(1).tokens.back(), 55);
    session.grant(1, 100);
    run();
    EXPECT_EQ(outcomes.at(1).tokens.size(), 10u);
    EXPECT_EQ(outcomes.at(1).finish, ServingFinishReason::Length);
    EXPECT_EQ(runner.decode_budgets.back().boundary(), DecodeStepBudgetBoundary::RequestHardLimit);
    EXPECT_TRUE(std::equal(expected.begin(), expected.begin() + 3, outcomes.at(1).tokens.begin()));
}

/** @test Grants and forced tokens that arrive while a request waits are not lost. */
TEST_F(SingleRequestSessionTest, CommandsForAWaitingRequestApplyWhenItStarts)
{
    auto first = makeRequest(1, 5, 2), second = makeRequest(2, 5, 3);
    second.paced = true;
    submit(first);
    submit(second);
    session.force(2, 41);
    session.grant(2, 2);
    run();
    ASSERT_EQ(outcomes.at(2).tokens.size(), 3u);
    EXPECT_EQ(outcomes.at(2).tokens.front(), 41);
}

/** @test Cancelling frees the runner, or the place in the queue, and the others go on. */
TEST_F(SingleRequestSessionTest, CancelledRequestsLeaveTheOthersAlone)
{
    for (std::uint64_t id = 1; id <= 3; ++id) submit(makeRequest(id, 5, 6));
    for (int i = 0; i < 3; ++i) step(); // It starts, computes its prompt, and produces one token.
    session.cancel(1);
    session.cancel(2);
    session.cancel(99);
    run();
    EXPECT_EQ(outcomes.at(1).finish, ServingFinishReason::Cancelled);
    EXPECT_EQ(outcomes.at(1).tokens.size(), 1u);
    EXPECT_EQ(outcomes.at(2).finish, ServingFinishReason::Cancelled);
    EXPECT_EQ(outcomes.at(3).tokens, alone(makeRequest(3, 5, 6)));
    EXPECT_EQ(runner.prefills.size(), 2u) << "a request that was cancelled in the queue computed its prompt";
}

/** @test Whatever goes wrong for one request ends that request, with the reason. */
TEST_F(SingleRequestSessionTest, AFailureEndsOneRequest)
{
    auto refused_law = makeRequest(1, 5, 4);
    refused_law.sampling.dry_multiplier = 1.0f;
    submit(refused_law);
    run();
    EXPECT_NE(outcomes.at(1).error.find("unsupported law"), std::string::npos);
    runner.refuse_prefill = true;
    submit(makeRequest(2, 5, 4));
    run();
    EXPECT_NE(outcomes.at(2).error.find("scripted refusal"), std::string::npos);
    runner.throw_in_decode = true;
    submit(makeRequest(3, 5, 4));
    submit(makeRequest(4, 5, 4));
    run();
    EXPECT_NE(outcomes.at(3).error.find("the forward broke"), std::string::npos);
    EXPECT_EQ(outcomes.at(4).tokens, alone(makeRequest(4, 5, 4)));
    runner.fail_maintenance = true;
    submit(makeRequest(5, 5, 4));
    submit(makeRequest(6, 5, 4));
    run();
    EXPECT_NE(outcomes.at(5).error.find("maintenance"), std::string::npos) << outcomes.at(5).error;
    EXPECT_EQ(outcomes.at(6).tokens, alone(makeRequest(6, 5, 4)));
    EXPECT_TRUE(session.failure().empty());
}

/** @test Every committed token reaches the maintenance of the runner while the request still has its state. */
TEST_F(SingleRequestSessionTest, MaintenanceSeesEveryTokenBeforeTheRelease)
{
    runner.burst = 3;
    submit(makeRequest(1, 5, 7));
    submit(makeRequest(2, 5, 1));
    run();
    EXPECT_EQ(runner.maintained, outcomes.at(1).tokens.size() + outcomes.at(2).tokens.size());
    EXPECT_EQ(runner.releases, 2);
}

/** @test When the runner cannot let go of a request, no other one starts on its state. */
TEST_F(SingleRequestSessionTest, AnUnreleasedRunnerEndsTheSession)
{
    submit(makeRequest(1, 5, 1));
    submit(makeRequest(2, 5, 1));
    runner.fail_release = true;
    run();
    EXPECT_EQ(outcomes.at(1).finish, ServingFinishReason::Length);
    EXPECT_EQ(outcomes.at(2).finish, ServingFinishReason::Error);
    EXPECT_NE(session.failure().find("the device is gone"), std::string::npos);
    std::string error;
    EXPECT_EQ(session.submit(makeRequest(3, 5, 1), error), ServingSubmissionOutcome::Refused);
    EXPECT_NE(error.find("the device is gone"), std::string::npos);
}

/** @test Requests that cannot run are refused at once, and so is one more than may wait. */
TEST_F(SingleRequestSessionTest, RefusesWhatItCannotServe)
{
    std::string error;
    const auto refused = [&](ServingBatchRequest request) {
        return session.submit(std::move(request), error) == ServingSubmissionOutcome::Refused;
    };
    EXPECT_TRUE(refused(makeRequest(1, 0, 4)));
    EXPECT_TRUE(refused(makeRequest(1, 5, 0)));
    EXPECT_TRUE(refused(makeRequest(1, 65, 4)));
    EXPECT_EQ(session.submit(makeRequest(1, 5, 4), error), ServingSubmissionOutcome::Direct);
    EXPECT_TRUE(refused(makeRequest(1, 5, 4))) << "the id is live";
    for (std::uint64_t id = 2; id <= 4; ++id)
        EXPECT_EQ(session.submit(makeRequest(id, 5, 4), error), ServingSubmissionOutcome::Queued);
    EXPECT_TRUE(refused(makeRequest(5, 5, 4)));
    EXPECT_NE(error.find("queue is full"), std::string::npos);
}

/** @test The rows of an image belong to the request that brought them. */
TEST_F(SingleRequestSessionTest, ImageRowsStayWithTheirRequest)
{
    auto rows = std::make_shared<PromptEmbeddingRows>();
    submit(makeRequest(1, 5, 1));
    auto with_image = makeRequest(2, 5, 1);
    with_image.prompt_rows = rows;
    submit(with_image);
    for (int i = 0; i < 9 && runner.prefills.size() < 1; ++i) step();
    EXPECT_EQ(runner.used, nullptr);
    for (int i = 0; i < 9 && runner.prefills.size() < 2; ++i) step();
    EXPECT_EQ(runner.used, rows);
    run();
    submit(makeRequest(3, 5, 1));
    run();
    EXPECT_EQ(runner.used, nullptr);
}

/** @test Random submissions, grants and cancellations: whoever finishes has the output of a run alone. */
TEST_F(SingleRequestSessionTest, RandomTraffic)
{
    std::mt19937 random(5);
    std::map<std::uint64_t, ServingBatchRequest> requests;
    std::uint64_t next = 1;
    for (int round = 0; round < 4000; ++round)
    {
        runner.burst = 1 + static_cast<int>(random() % 4);
        switch (random() % 6)
        {
        case 0:
        {
            auto request = makeRequest(next, 1 + static_cast<int>(random() % 20), 1 + static_cast<int>(random() % 12));
            request.paced = random() % 2;
            std::string error;
            if (session.submit(request, error) != ServingSubmissionOutcome::Refused) requests[next++] = request;
            break;
        }
        case 1:
            if (next > 1 && random() % 4 == 0) session.cancel(next - 1 - random() % std::min<std::uint64_t>(next - 1, 3));
            break;
        case 2:
            for (auto id = next > 5 ? next - 5 : 1; id < next; ++id) session.grant(id, 1 + static_cast<int>(random() % 5));
            break;
        default:
            if (session.hasRunnableWork()) step();
        }
    }
    for (std::uint64_t id = 1; id < next; ++id) session.grant(id, 100);
    run();
    EXPECT_TRUE(session.idle());
    ASSERT_GT(requests.size(), 100u);
    int cancelled = 0;
    for (const auto &[id, request] : requests)
    {
        const auto expected = alone(request);
        const auto &outcome = outcomes.at(id);
        if (outcome.finish == ServingFinishReason::Cancelled)
        {
            ++cancelled;
            ASSERT_LE(outcome.tokens.size(), expected.size());
            EXPECT_TRUE(std::equal(outcome.tokens.begin(), outcome.tokens.end(), expected.begin())) << id;
        }
        else
            EXPECT_EQ(outcome.tokens, expected) << id;
    }
    EXPECT_GT(cancelled, 5);
    EXPECT_EQ(runner.releases, static_cast<int>(runner.prefills.size())) << "every prompt is released once";
}
} // namespace
} // namespace llaminar2
