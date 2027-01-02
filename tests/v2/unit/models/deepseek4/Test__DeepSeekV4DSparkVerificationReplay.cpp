/**
 * @file Test__DeepSeekV4DSparkVerificationReplay.cpp
 * @brief Replay recorded probabilities and draws through the DSpark row law and publication planner.
 *
 * This fixes the compact/dense residual contract and publication boundary,
 * without claiming that the fixture ran a target forward or updated a cache.
 */
#include "DeepSeekV4DSparkVerificationReplay.generated.h"
#include "../../../utils/DeepSeekV4DSparkDecisionReplay.h"
#include "kernels/deepseek4/DeepSeekV4DSparkDepthPolicy.h"
#include "kernels/deepseek4/DeepSeekV4DSparkVerification.h"
#include "kernels/deepseek4/DeepSeekV4DSparkVerifierRandom.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUTargetSampler.h"
#include "models/deepseek4/DeepSeekV4SpeculativePrice.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <utility>
#include <random>
#include <cmath>
#include <vector>

namespace llaminar2::test
{
namespace
{
using namespace deepseek4;
using Json = nlohmann::json;

/** @return Assert the exact chosen token/decision and independently evaluated acceptance ratio. */
DSparkVerificationRow replay(const Json &r, int vocab, bool dense = false)
{
    const auto t = r.at("target_ids").get<std::vector<std::int32_t>>();
    const auto p = r.at("target_probs").get<std::vector<float>>();
    const auto d = r.at("draft_ids").get<std::vector<std::int32_t>>();
    const auto q = r.at("draft_probs").get<std::vector<float>>();
    if (t.size() != p.size() || d.size() != q.size()) throw std::invalid_argument("verification replay extent mismatch");
    std::vector<float> denseMass(static_cast<std::size_t>(vocab), 0.0f);
    for (std::size_t i = 0; i < p.size(); ++i)
    {
        if (t[i] < 0) continue;
        denseMass.at(t[i]) = p[i];
    }
    const auto target = dense ? DSparkProbabilityRow::dense(denseMass.data(), vocab)
                              : DSparkProbabilityRow::compact(t.data(), p.data(), static_cast<int>(t.size()), vocab);
    const auto draft = DSparkProbabilityRow::compact(d.data(), q.data(), static_cast<int>(d.size()), vocab);
    const auto result = verifyDSparkProbabilityRow(target, draft, r.at("proposal"),
                                                   {r.at("accept_draw"), r.at("residual_draw")});
    const auto &want = r.at(dense ? "dense_expected" : "expected");
    EXPECT_EQ(result.token, want.at("token"));
    EXPECT_EQ(result.decision, want.at("accepted").get<bool>() ? DSparkVerificationDecision::Accepted
                                                              : DSparkVerificationDecision::Corrected);
    EXPECT_DOUBLE_EQ(result.acceptProbability, want.at("acceptance").get<double>());
    return result;
}
} // namespace

/** @test Independent rational arithmetic exactly explains outcomes and live state commit boundaries. */
TEST(DeepSeekV4DSparkVerificationReplay, PositiveResidualAndEveryPublicationBoundary)
{
    const auto source = Json::parse(dsv4::kDSparkVerificationReplay);
    ASSERT_EQ(source.at("schema"), "llaminar.deepseek4.dspark.verification.v1");
    const int vocab = source.at("vocab");
    const std::int32_t eos = source.at("eos");
    const auto bonusIds = source.at("bonus_ids").get<std::vector<std::int32_t>>();
    const auto bonusProbs = source.at("bonus_probs").get<std::vector<float>>();
    ASSERT_EQ(bonusIds.size(), bonusProbs.size());
    for (const auto &row : source.at("rows"))
    {
        replay(row, vocab);
        replay(row, vocab, true);
    }
    for (const auto &transaction : source.at("transactions"))
    {
        SCOPED_TRACE(transaction.at("name").get<std::string>());
        std::vector<DSparkVerificationRow> decisions;
        for (const auto &row : transaction.at("rows")) decisions.push_back(replay(row, vocab));
        const bool carried = transaction.at("carried");
        const DSparkPublicationBounds in{.anchor = transaction.at("anchor"),
            .anchorVisibility = carried ? DSparkAnchorVisibility::AlreadyEmitted : DSparkAnchorVisibility::PendingOutput,
            .remainingOutputs = transaction.at("remaining"), .remainingContext = transaction.at("remaining_context"),
            .vocab = vocab, .proposals = static_cast<int>(decisions.size()), .stopTokens = &eos, .stopCount = 1};
        const auto plan = planDSparkPublication(in, DSparkStochasticPublicationRows{decisions.data()});
        ASSERT_NE(plan.end, DSparkPublicationEnd::Invalid);
        const auto &want = transaction.at("expected");
        EXPECT_EQ(plan.targetRowsToCommit, want.at("committed"));
        EXPECT_EQ(plan.accepted, plan.targetRowsToCommit - 1);
        EXPECT_EQ(plan.correction, want.at("correction"));
        std::vector<int> published;
        if (!carried) published.push_back(in.anchor);
        for (int i = 0; i < plan.consumedDecisions; ++i) published.push_back(decisions[i].token);
        EXPECT_EQ(published, want.at("output").get<std::vector<int>>());
        EXPECT_EQ(plan.emitted, published.size());
        if (want.at("finished").get<bool>()) EXPECT_EQ(plan.end, DSparkPublicationEnd::Terminal);
        else if (plan.correction >= 0) EXPECT_EQ(plan.end, DSparkPublicationEnd::CorrectionPending);
        else
        {
            EXPECT_EQ(plan.end, DSparkPublicationEnd::BonusRequired);
            EXPECT_EQ(sampleDSparkProbabilityRow(DSparkProbabilityRow::compact(bonusIds.data(), bonusProbs.data(),
                      static_cast<int>(bonusIds.size()), vocab), source.at("bonus_draw")), want.at("ready"));
        }
        // Force every unconsumed slot invalid, including the original large
        // depth after smaller budget or EOS; it may not affect publication.
        for (int j = plan.consumedDecisions; j < in.proposals; ++j) decisions[j] = {};
        const auto repeat = planDSparkPublication(in, DSparkStochasticPublicationRows{decisions.data()});
        EXPECT_EQ(repeat.end, plan.end);
        EXPECT_EQ(repeat.emitted, plan.emitted);
        EXPECT_EQ(repeat.targetRowsToCommit, plan.targetRowsToCommit);
        EXPECT_EQ(repeat.correction, plan.correction);

        auto argmax = transaction.at("target_argmax").get<std::vector<std::int32_t>>();
        ASSERT_EQ(argmax.size(), decisions.size());
        std::vector<std::int32_t> proposals;
        for (const auto &row : transaction.at("rows")) proposals.push_back(row.at("proposal"));
        const auto greed = planDSparkPublication(in, DSparkGreedyPublicationRows{argmax.data(), proposals.data()});
        const auto &wantGreedy = transaction.at("greedy_expected");
        EXPECT_EQ(greed.targetRowsToCommit, wantGreedy.at("committed"));
        EXPECT_EQ(greed.accepted, greed.targetRowsToCommit - 1);
        EXPECT_EQ(greed.correction, wantGreedy.at("correction"));
        const auto end = wantGreedy.at("finished").get<bool>() ? DSparkPublicationEnd::Terminal
            : greed.correction >= 0 ? DSparkPublicationEnd::CorrectionPending : DSparkPublicationEnd::BonusRequired;
        EXPECT_EQ(greed.end, end);
        std::vector<int> greedyTokens;
        if (!carried) greedyTokens.push_back(in.anchor);
        for (int i = 0; i < greed.consumedDecisions; ++i) greedyTokens.push_back(argmax.at(i));
        EXPECT_EQ(greedyTokens, wantGreedy.at("output").get<std::vector<int>>());
        for (int i = greed.consumedDecisions; i < in.proposals; ++i) argmax[i] = -1;
        const auto greedRepeat = planDSparkPublication(in, DSparkGreedyPublicationRows{argmax.data(), proposals.data()});
        EXPECT_EQ(greedRepeat.end, greed.end);
        EXPECT_EQ(greedRepeat.targetRowsToCommit, greed.targetRowsToCommit);
    }
}

/** @test A producer error is not permission to accept a zero-support proposal or sample a substitute law. */
TEST(DeepSeekV4DSparkVerificationContract, InvalidProbabilityFailsClosed)
{
    constexpr std::array<float, 2> q{0.0f, 1.0f}, p{0.25f, 0.75f};
    const auto draft = DSparkProbabilityRow::dense(q.data(), 2), target = DSparkProbabilityRow::dense(p.data(), 2);
    EXPECT_EQ(verifyDSparkProbabilityRow(target, draft, 0, {0.0f, 0.0f}).decision, DSparkVerificationDecision::Invalid);
    EXPECT_EQ(verifyDSparkProbabilityRow(target, draft, 1, {1.0f, 0.0f}).decision, DSparkVerificationDecision::Invalid);
    EXPECT_EQ(sampleDSparkProbabilityRow(draft, 0.0f), 1);
    EXPECT_EQ(verifyDSparkGreedyRow(1, 1, 2).decision, DSparkVerificationDecision::Accepted);
    const auto corrected = verifyDSparkGreedyRow(0, 1, 2);
    EXPECT_EQ(corrected.decision, DSparkVerificationDecision::Corrected);
    EXPECT_EQ(corrected.token, 0);
    EXPECT_EQ(verifyDSparkGreedyRow(2, 1, 2).decision, DSparkVerificationDecision::Invalid);
}

/** @test Position-keyed acceptance, residual and boundary streams against a separately recorded SplitMix64 tape. */
TEST(DeepSeekV4DSparkVerificationReplay, SeededVerifierDrawsAndRationalDecisions)
{
    const auto full = Json::parse(dsv4::kDSparkVerificationReplay);
    const auto &source = full.at("seeded_verifier");
    ASSERT_EQ(source.at("schema"), "llaminar.deepseek4.dspark.seeded_verifier.v1");
    const auto &rows = full.at("rows");
    const int vocab = full.at("vocab");
    for (const auto &scenario : source.at("cases"))
    {
        const auto seed = scenario.at("seed").get<std::uint64_t>();
        const int frontier = scenario.at("frontier");
        SCOPED_TRACE(::testing::Message() << seed << ':' << frontier);
        ASSERT_EQ(scenario.at("draws").size(), rows.size());
        EXPECT_EQ(dsparkVerifierUniform(seed, frontier, DSparkVerifierDrawPurpose::BoundarySample),
                  scenario.at("boundary_draw").get<float>());
        for (std::size_t i = 0; i < rows.size(); ++i)
        {
            const auto native = dsparkVerifierDraws(seed, frontier, static_cast<int>(i));
            EXPECT_EQ(native.accept, scenario.at("draws").at(i).at(0).get<float>());
            EXPECT_EQ(native.residual, scenario.at("draws").at(i).at(1).get<float>());
            auto row = rows.at(i);
            row["accept_draw"] = native.accept;
            row["residual_draw"] = native.residual;
            row["expected"] = scenario.at("expected").at(i);
            replay(row, vocab);
        }
    }
    EXPECT_LT(dsparkVerifierDraws(0, -1, 0).accept, 0.0f);
    EXPECT_LT(dsparkVerifierDraws(0, std::numeric_limits<int>::max(), 1).residual, 0.0f);
}

/** @test Exact native CPU target sampling replays independently recorded sorted p, q and boundary outcomes. */
TEST(DeepSeekV4DSparkCPUTargetSamplerReplay, OriginalLogitsProduceIndependentCompactDecisions)
{
    const auto full = Json::parse(dsv4::kDSparkVerificationReplay);
    const auto &trace = full.at("cpu_sampler");
    ASSERT_EQ(trace.at("schema"), "llaminar.deepseek4.dspark.cpu_target_sampler.v1");
    const int vocab = full.at("vocab"), eos = full.at("eos");
    constexpr int maxRows = 4, targetK = 3, draftK = 2;
    std::array<std::int32_t, maxRows * targetK> ids;
    std::array<float, maxRows * targetK> p;
    std::array<float, 2 * targetK> scratch;
    std::array<DSparkVerificationRow, maxRows - 1> compared;
    std::array<std::int32_t, (maxRows - 1) * draftK> qIds;
    std::array<float, (maxRows - 1) * draftK> q;
    for (const int pass : {0, 1})
    {
        SCOPED_TRACE(pass);
        for (const auto &row : trace.at("cases"))
        {
            SCOPED_TRACE(row.at("name").get<std::string>());
            const auto logits = row.at("logits").get<std::vector<float>>();
            const auto input = row.at("inputs").get<std::vector<std::int32_t>>();
            const auto wantIds = row.at("target_ids").get<std::vector<std::int32_t>>();
            const auto wantP = row.at("target_probs").get<std::vector<float>>();
            const auto draftIds = row.at("draft_ids").get<std::vector<std::int32_t>>();
            const auto draft = row.at("draft_probs").get<std::vector<float>>();
            ASSERT_EQ(row.at("top_k"), targetK);
            ASSERT_GT(input.size(), 0u);
            ASSERT_LE(input.size(), maxRows);
            const int live = static_cast<int>(input.size()), frontier = row.at("frontier");
            ASSERT_EQ(logits.size(), input.size() * vocab);
            ASSERT_EQ(wantIds.size(), input.size() * targetK);
            ASSERT_EQ(wantP.size(), wantIds.size());
            ASSERT_EQ(draft.size(), (input.size() - 1) * draftK);
            ASSERT_EQ(draftIds.size(), draft.size());
            ids.fill(-431); p.fill(-431.f); qIds.fill(-431); q.fill(-431.f); compared.fill({});
            std::ranges::copy(draftIds, qIds.begin());
            std::ranges::copy(draft, q.begin());
            const auto qIdsBefore = qIds;
            const auto qBefore = q;
            const auto seed = row.at("seed").get<std::uint64_t>();
            const DSparkCPUCompactTarget law{.topK = targetK, .topP = row.at("top_p"), .temperature = row.at("temperature"),
                .seed = &seed, .draft = {qIds, q, draftK}, .ids = ids, .mass = p, .scratch = scratch, .comparisons = compared};
            const DSparkCPUTargetSampler sampler(vocab, maxRows, law);
            EXPECT_EQ(sampler.first(std::span(logits).first(vocab), frontier), row.at("first"));
            const DSparkPublicationBounds bounds{.anchor = input.front(), .anchorVisibility = DSparkAnchorVisibility::PendingOutput,
                .remainingOutputs = row.at("remaining"), .remainingContext = 32 - frontier, .vocab = vocab,
                .proposals = live - 1, .stopTokens = &eos, .stopCount = 1};
            const DSparkDecisionInputs actualInput{input.data(), live, frontier};
            EXPECT_FALSE(sampler.decide(std::span(logits).first(logits.size() - 1), bounds, actualInput).valid());
            const auto decision = sampler.decide(logits, bounds, actualInput);
            ASSERT_TRUE(decision.valid());
            const auto &want = row.at("expected");
            const auto next = want.at("next").get<std::string>();
            EXPECT_EQ(decision.next(), next == "bonus" ? DSparkNextCondition::FreshBonus :
                (next == "correction" ? DSparkNextCondition::CarriedCorrection : DSparkNextCondition::Terminal));
            EXPECT_EQ(decision.nextToken(), want.at("token"));
            EXPECT_EQ(decision.stoppedOnToken(), want.at("stopped").get<bool>());
            const auto prefix = decision.prefix();
            EXPECT_EQ(prefix.targetRowsToCommit, want.at("committed"));
            EXPECT_EQ(prefix.correction, want.at("correction"));
            std::vector<std::int32_t> published(input.begin(), input.begin() + prefix.targetRowsToCommit);
            if (prefix.correction >= 0) published.push_back(prefix.correction);
            EXPECT_EQ(published, want.at("output").get<std::vector<std::int32_t>>());
            for (std::size_t i = 0; i < wantIds.size(); ++i)
            {
                EXPECT_EQ(ids[i], wantIds[i]);
                EXPECT_NEAR(p[i], wantP[i], 1e-6f);
            }
            for (int i = 0; i < live - 1; ++i)
            {
                const auto &wantRow = row.at("decisions").at(i);
                EXPECT_EQ(compared[i].token, wantRow.at("token"));
                EXPECT_EQ(compared[i].decision, wantRow.at("accepted").get<bool>() ?
                    DSparkVerificationDecision::Accepted : DSparkVerificationDecision::Corrected);
                EXPECT_NEAR(compared[i].acceptProbability, wantRow.at("acceptance").get<double>(), 1e-6);
            }
            EXPECT_TRUE(std::ranges::all_of(std::span(ids).subspan(wantIds.size()), [](int id) { return id == -431; }));
            EXPECT_TRUE(std::ranges::all_of(std::span(p).subspan(wantP.size()), [](float mass) { return mass == -431.f; }));
            EXPECT_EQ(q, qBefore);
            EXPECT_EQ(qIds, qIdsBefore);
            auto foreign = law;
            foreign.draft.mass = p; // Actual overlapping p/q storage must never select an ersatz law.
            EXPECT_THROW((void)DSparkCPUTargetSampler(vocab, maxRows, foreign), std::invalid_argument);

            std::array<std::int32_t, maxRows> greedyIds;
            std::array<float, 1> value;
            const DSparkCPUTargetSampler greedy(vocab, maxRows, DSparkCPUGreedyTarget{greedyIds, value});
            EXPECT_EQ(greedy.first(std::span(logits).first(vocab), frontier), wantIds.front());
            ASSERT_TRUE(greedy.decide(logits, bounds, actualInput).valid());
            for (int i = 0; i < live; ++i) EXPECT_EQ(greedyIds[i], wantIds[i * targetK]);
        }
    }
}

/** @test Stateful progress may precede the next bonus without emitting duplicate response bytes. */
TEST(DeepSeekV4DSparkVerificationReplay, AcceptedPrefixAndSeededBonusShareOneDecision)
{
    const auto full = Json::parse(dsv4::kDSparkVerificationReplay);
    const auto &tape = full.at("generation_decision");
    ASSERT_EQ(tape.at("schema"), "llaminar.deepseek4.dspark.generation_decision.v2");
    int pausedBonuses = 0, pausedCorrections = 0, earlyPauses = 0;
    for (const auto &entry : tape.at("cases"))
    {
        SCOPED_TRACE(entry.at("name").get<std::string>());
        DeepSeekV4DSparkDecisionReplayCase t(full, entry);
        const DSparkPublicationBounds bounds{.anchor = t.input.front(),
            .anchorVisibility = t.carried ? DSparkAnchorVisibility::AlreadyEmitted : DSparkAnchorVisibility::PendingOutput,
            .remainingOutputs = t.remaining, .remainingContext = t.context - t.frontier, .vocab = t.vocab,
            .proposals = t.width() - 1, .stopTokens = &t.eos, .stopCount = 1};
        const DSparkDecisionInputs input{t.input.data(), t.width(), t.frontier};
        const DSparkStochasticPublicationRows compared{t.decisions.data()};
        const DSparkGreedyPublicationRows greedy{t.argmax.data(), t.input.data() + 1};
        constexpr int support = DeepSeekV4DSparkDecisionReplayCase::support;
        const DSparkSeededCompactBoundary stochasticBoundary{t.targetIds.data(), t.targetProbabilities.data(), &t.seed,
            support, support, t.width()};
        const DSparkGreedyBoundary greedyBoundary{t.argmax.data(), t.width()};
        const auto stochastic = DSparkGenerationDecision::resolve(bounds, input, compared, stochasticBoundary);
        t.check(stochastic, entry.at("stochastic"));
        const auto deterministic = DSparkGenerationDecision::resolve(bounds, input, greedy, greedyBoundary);
        t.check(deterministic, entry.at("greedy"));
        for (const bool useGreedy : {false, true})
        {
            const auto &decision = useGreedy ? deterministic : stochastic;
            const auto &expected = entry.at(useGreedy ? "greedy" : "stochastic");
            const int accepted = expected.at("committed");
            std::int32_t acceptedRows = -1;
            std::vector<std::uint32_t> predicates(t.width() + 2, 0x7B);
            auto want = predicates;
            std::fill_n(want.begin() + 1, t.width(), 0u);
            want[accepted] = 1u;
            EXPECT_TRUE(scheduleDSparkAcceptedState(decision, {&acceptedRows, predicates.data() + 1, t.width()}));
            EXPECT_EQ(acceptedRows, accepted);
            EXPECT_EQ(predicates, want);
            DeepSeekV4DSparkResponseReplayLedger ledger(t, t.remaining + t.carried + 2);
            auto premature = ledger;
            EXPECT_FALSE(finalizeDSparkResponse(decision, input.tokens, t.frontier, premature.view(t.vocab)));
            EXPECT_EQ(premature.response, ledger.response);
            EXPECT_EQ(premature.anchor, ledger.anchor);
            EXPECT_EQ(premature.control[sampling_math::kDeviceGenerationControlTransactionCount], 0);
            ASSERT_TRUE(finalizeDSparkResponse(decision, input.tokens, t.frontier + accepted, ledger.view(t.vocab)));
            ledger.check(t, expected);
            const auto done = ledger;
            EXPECT_FALSE(finalizeDSparkResponse(decision, input.tokens, t.frontier + accepted, ledger.view(t.vocab)));
            EXPECT_EQ(ledger.response, done.response);
            EXPECT_EQ(ledger.anchor, done.anchor);
            EXPECT_EQ(ledger.control[sampling_math::kDeviceGenerationControlTransactionCount], 1);

            auto limited = bounds;
            limited.budgetBoundary = DSparkBudgetBoundary::PublicationWindow;
            const auto &wantWindow = entry.at(useGreedy ? "greedy_window" : "stochastic_window");
            const auto window = useGreedy ? DSparkGenerationDecision::resolve(limited, input, greedy, greedyBoundary)
                                          : DSparkGenerationDecision::resolve(limited, input, compared, stochasticBoundary);
            t.check(window, wantWindow);
            ASSERT_EQ(window.paused(), wantWindow.at("paused").get<bool>());
            DeepSeekV4DSparkResponseReplayLedger paused(t, t.remaining + t.carried + 2);
            ASSERT_TRUE(finalizeDSparkResponse(window, input.tokens, t.frontier + accepted, paused.view(t.vocab)));
            paused.check(t, wantWindow);
            // A window that cannot hold another whole transaction pauses in the same state; a hard limit never does.
            const int unspent = t.remaining - wantWindow.at("output").get<std::vector<std::int32_t>>().size();
            const int fits = unspent + (window.next() == DSparkNextCondition::CarriedCorrection ? 1 : 0);
            if (!window.paused() && window.next() != DSparkNextCondition::Terminal)
                for (const auto boundary : {DSparkBudgetBoundary::PublicationWindow, DSparkBudgetBoundary::Terminal})
                    for (const int outputs : {fits, fits + 1})
                    {
                        const bool ends = boundary == DSparkBudgetBoundary::PublicationWindow && outputs > fits;
                        DeepSeekV4DSparkResponseReplayLedger early(t, t.remaining + t.carried + 2);
                        auto view = early.view(t.vocab);
                        view.boundary = &boundary;
                        view.transactionOutputs = outputs;
                        ASSERT_TRUE(finalizeDSparkResponse(window, input.tokens, t.frontier + accepted, view));
                        EXPECT_EQ(early.response, paused.response);
                        EXPECT_EQ(early.anchor, paused.anchor);
                        EXPECT_EQ(early.control[sampling_math::kDeviceGenerationControlRequestComplete], ends);
                        EXPECT_EQ(early.control[sampling_math::kDeviceGenerationControlRemainingTokenCount], ends ? 0 : unspent);
                        EXPECT_EQ(resumeDSparkPublicationWindow(view, 1), ends);
                        earlyPauses += ends;
                    }
            auto original = paused;
            EXPECT_FALSE(resumeDSparkPublicationWindow(paused.view(t.vocab), 3));
            EXPECT_EQ(paused.control, original.control);
            if (!window.paused())
            {
                EXPECT_FALSE(resumeDSparkPublicationWindow(paused.view(t.vocab), 1));
                continue;
            }
            const bool carry = window.next() == DSparkNextCondition::CarriedCorrection;
            pausedCorrections += carry;
            pausedBonuses += !carry;
            if (carry)
            {
                const int last = paused.control[sampling_math::kDeviceGenerationControlResponseTokenCount] - 1;
                paused.response[last] = -1;
                EXPECT_FALSE(resumeDSparkPublicationWindow(paused.view(t.vocab), 1));
                EXPECT_EQ(paused.control, original.control);
                paused.response[last] = original.response[last];
            }
            ASSERT_TRUE(resumeDSparkPublicationWindow(paused.view(t.vocab), 1));
            EXPECT_EQ(paused.anchor, original.anchor);
            EXPECT_EQ(paused.response, original.response);
            EXPECT_FALSE(resumeDSparkPublicationWindow(paused.view(t.vocab), 1));
            // Commit the paused condition at its original next frontier. A
            // carried correction advances state here, but cannot append again.
            const auto resumeAt = t.frontier + accepted;
            const DSparkPublicationBounds next{paused.anchor,
                carry ? DSparkAnchorVisibility::AlreadyEmitted : DSparkAnchorVisibility::PendingOutput,
                1, t.context - resumeAt, t.vocab, 0, &t.eos, 1};
            const int nextAnchor = paused.anchor;
            const auto joined = DSparkGenerationDecision::resolve(next, {&nextAnchor, 1, resumeAt},
                DSparkGreedyPublicationRows{}, DSparkGreedyBoundary{&t.eos, 1});
            ASSERT_TRUE(finalizeDSparkResponse(joined, &nextAnchor, resumeAt + 1, paused.view(t.vocab)));
            EXPECT_EQ(paused.control[sampling_math::kDeviceGenerationControlLastTransactionEmittedTokenCount], carry ? 0 : 1);
            EXPECT_EQ(paused.control[sampling_math::kDeviceGenerationControlPublishedStateCommitCount], accepted + 1);
        }
        auto corrupted = input;
        --corrupted.liveRows;
        EXPECT_FALSE(DSparkGenerationDecision::resolve(bounds, corrupted, compared, stochasticBoundary).valid());
        if (stochastic.next() != DSparkNextCondition::FreshBonus)
        {
            // Correction and terminal branches may never read a bonus law.
            const DSparkSeededCompactBoundary unread{};
            t.check(DSparkGenerationDecision::resolve(bounds, input, compared, unread), entry.at("stochastic"));
        }
        if (stochastic.prefix().accepted > 0)
        {
            t.input[1] = -1;
            EXPECT_FALSE(DSparkGenerationDecision::resolve(bounds, input, compared, stochasticBoundary).valid());
        }
    }
    EXPECT_GT(pausedBonuses, 0);
    EXPECT_GT(pausedCorrections, 0);
    EXPECT_GT(earlyPauses, 0);
}

/** @test Independent survival/cost decisions, inclusive intervals, and budget tails. */
TEST(DeepSeekV4DSparkDepthSelectionReplay, PricedConfidenceAndExactTargetWidth)
{
    const auto full = Json::parse(dsv4::kDSparkVerificationReplay);
    const auto &trace = full.at("depth_selection");
    ASSERT_EQ(trace.at("schema"), "llaminar.deepseek4.dspark.depth_selection.v2");
    const int context = trace.at("context"), draftContext = trace.at("draft_context");
    const int eos = full.at("eos"), vocab = full.at("vocab");
    const auto prices = trace.at("costs_ns").get<std::vector<std::uint64_t>>();
    ASSERT_GE(prices.size(), 2u);
    const int width = static_cast<int>(prices.size()) - 1;
    std::vector<std::int32_t> proposals;
    for (const auto &row : full.at("rows")) proposals.push_back(row.at("proposal"));
    ASSERT_EQ(proposals.size(), static_cast<std::size_t>(width));
    std::vector<DSparkDepthBand> bands;
    for (const auto &row : trace.at("bands"))
    {
        ASSERT_EQ(row.size(), 3u);
        bands.push_back({row.at(0), row.at(1), row.at(2)});
    }
    const DSparkVerificationPrice price{prices.data(), static_cast<int>(prices.size())};
    std::vector<bool> visited(prices.size());
    for (const auto &entry : trace.at("scenarios"))
    {
        SCOPED_TRACE(entry.at("name").get<std::string>());
        const auto confidence = entry.at("confidence").get<std::vector<float>>();
        ASSERT_EQ(confidence.size(), static_cast<std::size_t>(width));
        const int cap = dsparkScheduledDepth(bands.data(), static_cast<int>(bands.size()), entry.at("active"), width);
        const int frontier = entry.at("frontier");
        const auto visibility = entry.at("carried").get<bool>() ? DSparkAnchorVisibility::AlreadyEmitted
                                                               : DSparkAnchorVisibility::PendingOutput;
        const DSparkVerificationDepthInput live{width, cap, context - frontier, entry.at("outputs"),
            visibility, entry.at("anchor").get<int>() == eos, draftContext - frontier};
        const auto adaptive = chooseDSparkVerificationDepth(DSparkVerificationDepthMode::ConfidenceCost, live, confidence.data(), price);
        ASSERT_TRUE(adaptive.valid());
        EXPECT_EQ(adaptive.targetInputRows(), entry.at("expected_adaptive"));
        visited.at(adaptive.proposals) = true;
        const auto fixed = chooseDSparkVerificationDepth(DSparkVerificationDepthMode::Fixed, live, nullptr, {});
        ASSERT_TRUE(fixed.valid());
        EXPECT_EQ(fixed.targetInputRows(), entry.at("expected_fixed"));
        const int anchor = entry.at("anchor");
        for (const auto &[selection, expected] : {std::pair{fixed, entry.at("expected_fixed").get<int>()},
                                                std::pair{adaptive, entry.at("expected_adaptive").get<int>()}})
        {
            ASSERT_GT(expected, 0);
            ASSERT_LE(expected, width + 1);
            auto input = proposals;
            std::fill(input.begin() + expected - 1, input.end(), -431);
            std::vector<std::int32_t> tokens(width + 3, -513), positions(width + 3, -173);
            auto expectedTokens = tokens, expectedPositions = positions;
            expectedTokens[1] = anchor;
            std::copy_n(proposals.begin(), expected - 1, expectedTokens.begin() + 2);
            for (int r = 0; r < expected; ++r) expectedPositions[r + 1] = frontier + r;
            const DSparkTargetInputRows rows{expected == 1 ? nullptr : input.data(), tokens.data() + 1, positions.data() + 1, width + 1};
            EXPECT_TRUE(publishDSparkTargetInputRows(selection, frontier, anchor, context, vocab, rows));
            EXPECT_EQ(tokens, expectedTokens);
            EXPECT_EQ(positions, expectedPositions);
            if (expected > 1)
            {
                input[expected - 2] = vocab;
                EXPECT_FALSE(publishDSparkTargetInputRows(selection, frontier, anchor, context, vocab, rows));
                EXPECT_EQ(tokens, expectedTokens);
                EXPECT_EQ(positions, expectedPositions);
            }
        }
        EXPECT_FALSE(chooseDSparkVerificationDepth(DSparkVerificationDepthMode::ConfidenceCost, live,
                                                   confidence.data(), {}).valid());
    }
    for (const bool seen : visited) EXPECT_TRUE(seen);
    auto gap = bands;
    ++gap.at(1).firstBatch;
    EXPECT_EQ(dsparkScheduledDepth(gap.data(), static_cast<int>(gap.size()), 1, width), -1);
}

/**
 * @test Whether proposal j is verified never depends on a later confidence.
 * @details Confidence j + 1 is computed from the value of proposal j. If it could
 * decide that proposal j is tested, sampled output would no longer follow the target law.
 */
TEST(DeepSeekV4DSparkDepthSelectionReplay, LaterConfidenceCannotDecideWhetherAProposalIsTested)
{
    constexpr int width = 6;
    std::mt19937 random(23);
    std::uniform_real_distribution<float> logit(-4.f, 6.f);
    std::uniform_int_distribution<int> cost(1, 60);
    int shorterThanGlobalOptimum = 0;
    for (int trial = 0; trial < 4000; ++trial)
    {
        std::array<std::uint64_t, width + 1> prices{100};
        for (int k = 1; k <= width; ++k) prices[k] = prices[k - 1] + cost(random);
        std::array<float, width> confidence;
        for (auto &c : confidence) c = logit(random);
        const DSparkVerificationDepthInput live{width, width, 64, 64, DSparkAnchorVisibility::PendingOutput, false, 64};
        const auto choose = [&](const auto &values) {
            const auto depth = chooseDSparkVerificationDepth(DSparkVerificationDepthMode::ConfidenceCost, live, values.data(),
                {prices.data(), width + 1});
            EXPECT_TRUE(depth.valid());
            return depth.proposals;
        };
        const int chosen = choose(confidence);
        for (int j = 0; j < width; ++j)
        {
            auto changed = confidence;
            for (int later = j + 1; later < width; ++later) changed[later] = logit(random);
            EXPECT_EQ(choose(changed) > j, chosen > j) << "trial " << trial << " proposal " << j;
        }
        // The rejected alternative, a maximum over the block, really differs on these inputs.
        double survival = 1, progress = 1, best = 1.0 / prices[0];
        int optimum = 0;
        for (int k = 1; k <= width; ++k)
        {
            progress += survival *= 1 / (1 + std::exp(-static_cast<double>(confidence[k - 1])));
            if (progress / prices[k] > best) { best = progress / prices[k]; optimum = k; }
        }
        shorterThanGlobalOptimum += chosen < optimum;
    }
    EXPECT_GT(shorterThanGlobalOptimum, 0);
}

/**
 * @test Static CPU prices cover every depth, while unmeasured or runtime-calibrated GPU placements have no hardcoded static table.
 */
TEST(DeepSeekV4DSparkDepthSelectionReplay, MeasuredPricesCoverEveryDepth)
{
    for (const auto method : {DrafterMethod::DSparkBlock, DrafterMethod::LearnedNextN})
    {
        EXPECT_TRUE(hasSpeculativeTransactionPrice(method, SpeculativeCostCurve::CPU));
        EXPECT_TRUE(hasSpeculativeTransactionPrice(method, SpeculativeCostCurve::RuntimeCalibrated));
        EXPECT_FALSE(hasSpeculativeTransactionPrice(method, SpeculativeCostCurve::None));

        const auto price = speculativeTransactionPrice(method, SpeculativeCostCurve::CPU);
        ASSERT_EQ(price.entries, kMaxPricedProposals + 1);
        for (int k = 0; k < kMaxPricedProposals; ++k)
            EXPECT_LT(price.transactionNanoseconds[k], price.transactionNanoseconds[k + 1]) << "proposal " << k + 1;
        std::array<float, kMaxPricedProposals> confidence;
        const DSparkVerificationDepthInput live{kMaxPricedProposals, kMaxPricedProposals, 64, 64, DSparkAnchorVisibility::PendingOutput, false, 64};
        for (const auto [logit, depth] : {std::pair{-20.f, 0}, std::pair{20.f, kMaxPricedProposals}})
        {
            confidence.fill(logit);
            const auto chosen = chooseDSparkVerificationDepth(DSparkVerificationDepthMode::ConfidenceCost, live, confidence.data(), price);
            EXPECT_TRUE(chosen.valid());
            EXPECT_EQ(chosen.proposals, depth);
        }
        EXPECT_THROW((void)speculativeTransactionPrice(method, SpeculativeCostCurve::None), std::invalid_argument);
        EXPECT_THROW((void)speculativeTransactionPrice(method, SpeculativeCostCurve::RuntimeCalibrated), std::invalid_argument);
    }
}

/**
 * @test Track 113 dsparkMaxFeasibleDepth is a sound mathematical upper bound on chooseDSparkVerificationDepth.
 * @details Whenever `(j + 1) * cost[j + 1] > (j + 2) * cost[j]`, no finite confidence vector can
 *          ever select depth > j, so terminal-layer trimming to `dsparkMaxFeasibleDepth` is 0-ULP exact.
 */
TEST(DeepSeekV4DSparkDepthSelectionReplay, Track113MaxFeasibleDepthBoundsConfidenceCost)
{
    constexpr int cap = 5;
    // Edge guards: zero capacity, Fixed mode, and missing/short price tables fall back safely.
    const std::array<std::uint64_t, cap + 1> flatPrice{1000, 1050, 1100, 1150, 1200, 1250};
    const DSparkVerificationPrice flatView{flatPrice.data(), cap + 1};
    EXPECT_EQ(dsparkMaxFeasibleDepth(DSparkVerificationDepthMode::ConfidenceCost, 0, flatView), 0);
    EXPECT_EQ(dsparkMaxFeasibleDepth(DSparkVerificationDepthMode::Fixed, cap, flatView), cap);
    EXPECT_EQ(dsparkMaxFeasibleDepth(DSparkVerificationDepthMode::ConfidenceCost, cap, {}), cap);
    EXPECT_EQ(dsparkMaxFeasibleDepth(DSparkVerificationDepthMode::ConfidenceCost, cap, flatView), cap);

    // Steep cost jump after depth 1: 2*c[2] > 3*c[1] => k_feasible == 1.
    const std::array<std::uint64_t, cap + 1> steepAt1{1000, 1100, 2000, 3000, 4000, 5000};
    const DSparkVerificationPrice steep1View{steepAt1.data(), cap + 1};
    EXPECT_EQ(dsparkMaxFeasibleDepth(DSparkVerificationDepthMode::ConfidenceCost, cap, steep1View), 1);

    // Steep cost jump at depth 0: 1*c[1] > 2*c[0] => still returns 1 to preserve confidence[0] finiteness validation.
    const std::array<std::uint64_t, cap + 1> steepAt0{1000, 2500, 5000, 7500, 10000, 12500};
    const DSparkVerificationPrice steep0View{steepAt0.data(), cap + 1};
    EXPECT_EQ(dsparkMaxFeasibleDepth(DSparkVerificationDepthMode::ConfidenceCost, cap, steep0View), 1);

    // Steep cost jump after depth 2: 3*c[3] > 4*c[2] => k_feasible == 2.
    const std::array<std::uint64_t, cap + 1> steepAt2{1000, 1400, 1800, 2600, 3400, 4200};
    const DSparkVerificationPrice steep2View{steepAt2.data(), cap + 1};
    EXPECT_EQ(dsparkMaxFeasibleDepth(DSparkVerificationDepthMode::ConfidenceCost, cap, steep2View), 2);

    // Exhaustive randomized verification: no finite confidence vector (including +30 certainty)
    // can ever cause chooseDSparkVerificationDepth to exceed dsparkMaxFeasibleDepth.
    std::mt19937 rng(113);
    std::uniform_int_distribution<std::uint64_t> step(1, 3000);
    std::uniform_real_distribution<float> extremeLogit(-30.f, 30.f);
    for (int trial = 0; trial < 1000; ++trial)
    {
        std::array<std::uint64_t, cap + 1> prices{};
        prices[0] = 1000;
        for (int k = 1; k <= cap; ++k)
            prices[k] = prices[k - 1] + step(rng);
        const DSparkVerificationPrice view{prices.data(), cap + 1};
        const int feasible = dsparkMaxFeasibleDepth(DSparkVerificationDepthMode::ConfidenceCost, cap, view);
        ASSERT_GE(feasible, 1);
        ASSERT_LE(feasible, cap);

        const DSparkVerificationDepthInput live{cap, cap, 64, 64, DSparkAnchorVisibility::PendingOutput, false, 64};
        std::array<float, cap> certain{};
        certain.fill(30.f);
        const auto maxChosen = chooseDSparkVerificationDepth(
            DSparkVerificationDepthMode::ConfidenceCost, live, certain.data(), view);
        ASSERT_TRUE(maxChosen.valid());
        EXPECT_LE(maxChosen.proposals, feasible) << "trial=" << trial;

        std::array<float, cap> randConf{};
        for (float &c : randConf) c = extremeLogit(rng);
        const auto chosen = chooseDSparkVerificationDepth(
            DSparkVerificationDepthMode::ConfidenceCost, live, randConf.data(), view);
        ASSERT_TRUE(chosen.valid());
        EXPECT_LE(chosen.proposals, feasible) << "trial=" << trial;
    }
}
} // namespace llaminar2::test
