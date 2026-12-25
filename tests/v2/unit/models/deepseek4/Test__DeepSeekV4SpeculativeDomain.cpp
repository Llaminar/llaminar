/**
 * @file Test__DeepSeekV4SpeculativeDomain.cpp
 * @brief Drive one speculative request over a tensor-parallel domain of recorded members.
 *
 * The real members meet in captured sums. The recorded ones meet in a barrier
 * instead, so a driver that awaits one member before it starts the next fails
 * here with a timeout and not on a GPU with a deadlock.
 */
#include "execution/local_execution/orchestrators/ISpeculativeCUDAContinuation.h"
#include "execution/local_execution/orchestrators/RankOrchestrator.h"
#include "execution/local_execution/orchestrators/SpeculativeDomainFinish.h"
#include "../../../mocks/MockModelContext.h"
#include "../../../mocks/MockRankOrchestrator.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAGeneration.h"

#include <gtest/gtest.h>

#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace llaminar2::test
{
namespace
{
using Window = deepseek4::DSparkCUDAWindowResult;

/** @brief Stand-in for the captured sums: nobody leaves before all members arrived. */
class Rendezvous
{
public:
    explicit Rendezvous(int members) : members_(members) {}
    void meet()
    {
        std::unique_lock lock(mutex_);
        const int round = round_;
        if (++arrived_ == members_) { arrived_ = 0; ++round_; changed_.notify_all(); return; }
        if (!changed_.wait_for(lock, std::chrono::seconds(10), [&] { return round_ != round; }))
            throw std::runtime_error("a member waited alone");
    }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    int members_, arrived_ = 0, round_ = 0;
};

/** @brief One member that replays recorded windows. */
class RecordedMember final : public MockDeviceRunner, public ISpeculativeCUDAContinuation
{
public:
    RecordedMember(int index, Rendezvous &sums, std::vector<std::int32_t> tokens, int accepted)
        : device_(DeviceId::cuda(index)), sums_(sums), tokens_(std::move(tokens)), accepted_(accepted) {}
    DeviceId primaryDeviceId() const override { return device_; }
    bool hasPreparedDSparkCUDAProgram() const noexcept override { return prepared; }
    bool hasAdmittedDSparkCUDARequest() const noexcept override { return admitted; }
    int committedDSparkCUDAFrontier() const override { return position; }
    void admitDSparkCUDARequest(deepseek4::DSparkCUDAGenerationRequest request) override
    {
        comparisons = request.comparisons;
        admitted = true;
    }
    Window decodeDSparkCUDAWindow(DecodeStepBudget) override
    {
        if (fails) throw std::runtime_error("recorded member failure");
        sums_.meet();
        const auto emitted = static_cast<int>(tokens_.size());
        position += emitted;
        return {.tokens = tokens_, .committed = emitted, .transactions = 1, .attempted = 2, .accepted = accepted_,
            .rejectedTransactions = accepted_ < 2, .verifierRows = 3, .lastDepth = 2, .lastEmitted = emitted,
            .paused = true, .stopped = false, .contextExhausted = false};
    }
    int get_position() const override { return position; }

    bool prepared = true, admitted = false, fails = false;
    int comparisons = 0, position = 17;

private:
    DeviceId device_;
    Rendezvous &sums_;
    std::vector<std::int32_t> tokens_;
    int accepted_;
};

/** @brief A domain of two recorded members with the given outputs. */
struct Domain
{
    explicit Domain(std::vector<std::int32_t> second = {5, 6, 7}, int secondAccepted = 2) : sums(2)
    {
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        for (int i = 0; i < 2; ++i)
        {
            auto member = std::make_unique<RecordedMember>(i, sums, i ? second : std::vector<std::int32_t>{5, 6, 7}, i ? secondAccepted : 2);
            members[i] = member.get();
            runners.push_back(std::move(member));
        }
        RankOrchestrator::Config config;
        config.mode = RankOrchestrator::ParallelismMode::TP;
        MockLocalTPContext::Config collective;
        config.devices = collective.devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
        config.weights = collective.weights = {0.5f, 0.5f};
        rank = RankOrchestrator::createForTest(MockModelContext::createMinimal(), std::move(runners),
            std::make_unique<MockLocalTPContext>(collective), config);
    }
    Rendezvous sums;
    RecordedMember *members[2]{};
    std::unique_ptr<RankOrchestrator> rank;
};
constexpr auto kWindow = 16;
} // namespace

/** @test Both members run together, and the domain reports one result. */
TEST(DeepSeekV4SpeculativeDomain, MembersRunTogetherAndReportOnce)
{
    Domain domain;
    ASSERT_TRUE(domain.rank->hasPreparedDSparkCUDAProgram());
    EXPECT_FALSE(domain.rank->hasAdmittedDSparkCUDARequest());
    domain.rank->admitDSparkCUDARequest({.sampling = deepseek4::DSparkCUDAGreedyRequest{}, .comparisons = 2, .seed = 0, .stops = {}});
    EXPECT_TRUE(domain.rank->hasAdmittedDSparkCUDARequest());
    for (const auto *member : domain.members) EXPECT_EQ(member->comparisons, 2);
    for (int window = 1; window <= 20; ++window)
    {
        const auto result = domain.rank->decodeDSparkCUDAWindow(DecodeStepBudget::window(kWindow));
        EXPECT_EQ(std::vector(result.tokens.begin(), result.tokens.end()), (std::vector<std::int32_t>{5, 6, 7}));
        EXPECT_EQ(result.accepted, 2);
        EXPECT_EQ(domain.rank->get_position(), 17 + 3 * window);
    }
}

/** @test Members that emit other tokens, or the same tokens by other decisions, are never reconciled. */
TEST(DeepSeekV4SpeculativeDomain, DivergenceIsFatal)
{
    for (auto &&[tokens, accepted] : {std::pair{std::vector<std::int32_t>{5, 6, 8}, 2}, {std::vector<std::int32_t>{5, 6}, 2},
             {std::vector<std::int32_t>{5, 6, 7}, 1}})
    {
        Domain domain(tokens, accepted);
        EXPECT_THROW((void)domain.rank->decodeDSparkCUDAWindow(DecodeStepBudget::window(kWindow)), std::runtime_error);
    }
    Domain moved;
    moved.members[1]->position = 18;
    EXPECT_THROW((void)moved.rank->decodeDSparkCUDAWindow(DecodeStepBudget::window(kWindow)), std::runtime_error);
}

/** @test A member that fails before the sums reports its own reason, and an unprepared one admits nothing. */
TEST(DeepSeekV4SpeculativeDomain, FailuresKeepTheirReason)
{
    Domain failed;
    for (auto *member : failed.members) member->fails = true;
    try
    {
        (void)failed.rank->decodeDSparkCUDAWindow(DecodeStepBudget::window(kWindow));
        FAIL() << "a failed member must end the window";
    }
    catch (const std::runtime_error &error) { EXPECT_STREQ(error.what(), "recorded member failure"); }
    Domain cold;
    cold.members[1]->prepared = false;
    EXPECT_FALSE(cold.rank->hasPreparedDSparkCUDAProgram());
    EXPECT_THROW(cold.rank->admitDSparkCUDARequest({.sampling = deepseek4::DSparkCUDAGreedyRequest{}, .comparisons = 2,
        .seed = 0, .stops = {}}), std::logic_error);
    EXPECT_FALSE(cold.members[0]->admitted) << "admission is all or none";
}

/** @test A member that never finishes ends the wait of its sibling, and a failure ends it at once. */
TEST(DeepSeekV4SpeculativeDomain, FinishedMembersWaitOnlyForALimitedTime)
{
    using namespace std::chrono_literals;
    SpeculativeDomainFinish lonely(2, 20ms);
    EXPECT_THROW(lonely.run([] {}), std::runtime_error);

    SpeculativeDomainFinish together(2, 10s);
    std::thread sibling([&] { EXPECT_NO_THROW(together.run([] {})); });
    EXPECT_NO_THROW(together.run([] {}));
    sibling.join();

    SpeculativeDomainFinish broken(2, 10s);
    const auto start = std::chrono::steady_clock::now();
    std::thread failing([&] {
        EXPECT_THROW(broken.run([] { throw std::invalid_argument("cause"); }), std::invalid_argument);
    });
    EXPECT_NO_THROW(broken.run([] {})) << "the failed member reports the reason";
    failing.join();
    EXPECT_LT(std::chrono::steady_clock::now() - start, 5s);
}
} // namespace llaminar2::test
