/**
 * @file Test__HostSparseQueryResponseScope.cpp
 * @brief Unit tests for HostSparseQueryResponseScope lifecycle and sparse-query admission proofs.
 *
 * Relocated from the retired Test__MultiDomainOrchestrator suite so the
 * ProductionTestPreflight regression V2_Integration_SparseQueryHostResponseScope
 * tests HostSparseQueryResponseScope directly against an IInferenceRunner.
 */

#include <gtest/gtest.h>
#include "execution/mtp/HostSparseQueryResponseScope.h"
#include "execution/local_execution/orchestrators/IInferenceRunner.h"

#include <optional>
#include <stdexcept>
#include <vector>

using namespace llaminar2;

namespace
{
class SparseQueryObservedRunner final : public IInferenceRunner
{
public:
    SparseQueryObservedRunner() : logits_(32000, 0.0f) {}

    bool forward(const int *tokens, int seq_len) override
    {
        (void)tokens;
        position_ += seq_len;
        return true;
    }

    const float *logits() const override { return logits_.data(); }
    int vocab_size() const override { return static_cast<int>(logits_.size()); }
    void clear_cache() override { position_ = 0; }
    int get_position() const override { return position_; }
    ExecutionPath executionPath() const override { return ExecutionPath::GRAPH; }
    const char *architecture() const override { return "qwen4exp"; }

    bool admitSparseQueryExecutionProgram(const DeviceGenerationAdmissionRequest &request) override
    {
        ++begins;
        if (throw_on_begin)
            throw std::runtime_error("injected participant admission failure");
        if (reject)
            return false;
        program = resolveSparseQueryExecutionProgram(request);
        return true;
    }

    void endSparseQueryExecutionProgram() noexcept override
    {
        ++ends;
        program = SparseQueryExecutionProgram::RankingPossible;
    }

    int begins = 0;
    int ends = 0;
    bool reject = false;
    bool throw_on_begin = false;
    SparseQueryExecutionProgram program = SparseQueryExecutionProgram::RankingPossible;

private:
    int position_ = 0;
    std::vector<float> logits_;
};
} // namespace

/** @test Nested decode borrows once; normal, exception and continuation exits expire only policy. */
TEST(Test__HostSparseQueryResponseScope, SparseQueryHostResponseScopeExpiresAndReissues)
{
    SparseQueryObservedRunner observed;
    std::optional<DeviceGenerationAdmissionRequest> active;
    DeviceGenerationAdmissionRequest request{
        .request_count = 1,
        .max_new_tokens = 256,
        .depth_policy = sampling_math::DeviceGenerationPolicy::ordinary(),
    };
    request.initial_target_counts.emplace(std::vector<int>{512});
    {
        HostSparseQueryResponseScope outer(observed, active, request);
        ASSERT_TRUE(active);
        EXPECT_EQ(observed.begins, 1);
        for (int step = 0; step < 4; ++step)
        {
            HostSparseQueryResponseScope inner(observed, active, std::nullopt);
            EXPECT_EQ(observed.program, SparseQueryExecutionProgram::ProvenNoRanking);
        }
        EXPECT_EQ(observed.ends, 0);
        EXPECT_THROW(HostSparseQueryResponseScope(observed, active, request), std::invalid_argument);
    }
    EXPECT_FALSE(active);
    EXPECT_EQ(observed.ends, 1);
    const int token = 1;
    EXPECT_TRUE(observed.forward(&token, 1));
    EXPECT_EQ(observed.program, SparseQueryExecutionProgram::RankingPossible);
    request.initial_target_counts.emplace(std::vector<int>{2048});
    request.kind = sampling_math::DeviceGenerationAdmissionKind::ContinueResponse;
    try
    {
        HostSparseQueryResponseScope continuation(observed, active, request);
        EXPECT_EQ(observed.program, SparseQueryExecutionProgram::RankingPossible);
        throw std::runtime_error("injected response exception");
    }
    catch (const std::runtime_error &)
    {
    }
    EXPECT_FALSE(active);
    EXPECT_EQ(observed.begins, 2);
    EXPECT_EQ(observed.ends, 2);
    observed.throw_on_begin = true;
    EXPECT_THROW(HostSparseQueryResponseScope(observed, active, request), std::runtime_error);
    EXPECT_FALSE(active);
    EXPECT_EQ(observed.ends, 3);
}

/** @test Existing public CPU command boundaries reseal unchanged conservative remaining work. */
TEST(Test__HostSparseQueryResponseScope, SparseQueryRepeatedCommandAdmissionKeepsCanonicalExtent)
{
    SparseQueryObservedRunner observed;
    std::optional<DeviceGenerationAdmissionRequest> active;
    for (int completed = 0; completed < 8; ++completed)
    {
        DeviceGenerationAdmissionRequest command{
            .request_count = 1,
            .max_new_tokens = 256 - completed,
            .depth_policy = sampling_math::DeviceGenerationPolicy::ordinary(),
        };
        command.initial_target_counts.emplace(std::vector<int>{512 + completed});
        EXPECT_EQ(*deviceGenerationMaximumVisibleTokens(
                      command.initial_target_counts, 1, command.max_new_tokens, command.depth_policy),
                  768);
        {
            HostSparseQueryResponseScope scope(observed, active, command);
            EXPECT_EQ(observed.program, SparseQueryExecutionProgram::ProvenNoRanking);
        }
        EXPECT_FALSE(active);
    }
    EXPECT_EQ(observed.begins, 8);
    EXPECT_EQ(observed.ends, 8);
    DeviceGenerationAdmissionRequest continuation{
        .request_count = 1,
        .max_new_tokens = 256,
        .kind = sampling_math::DeviceGenerationAdmissionKind::ContinueResponse,
        .depth_policy = sampling_math::DeviceGenerationPolicy::ordinary(),
    };
    continuation.initial_target_counts.emplace(std::vector<int>{2048});
    {
        HostSparseQueryResponseScope scope(observed, active, continuation);
        EXPECT_EQ(observed.program, SparseQueryExecutionProgram::RankingPossible);
    }
    continuation.initial_target_counts.emplace(std::vector<int>{-1});
    EXPECT_THROW(HostSparseQueryResponseScope(observed, active, continuation), std::invalid_argument);
    EXPECT_FALSE(active);
    EXPECT_EQ(observed.begins, 9);
    EXPECT_EQ(observed.ends, 9);
}

/** @test Forced one-row proof expires independently and errors never leak active host policy. */
TEST(Test__HostSparseQueryResponseScope, SparseQueryForcedResponseUsesExplicitOneRowProof)
{
    SparseQueryObservedRunner observed;
    std::optional<DeviceGenerationAdmissionRequest> active;
    DeviceGenerationAdmissionRequest forced{
        .request_count = 1,
        .max_new_tokens = 0,
        .depth_policy = sampling_math::DeviceGenerationPolicy::forwardOnly(),
        .initial_leading_row_disposition = sampling_math::DeviceGenerationLeadingRowDisposition::AlreadyEmitted,
    };
    for (int prefix : {512, 2050, 2051})
    {
        forced.initial_target_counts.emplace(std::vector<int>{prefix});
        {
            HostSparseQueryResponseScope scope(observed, active, forced);
            EXPECT_EQ(observed.program,
                      prefix <= 2050 ? SparseQueryExecutionProgram::ProvenNoRanking
                                     : SparseQueryExecutionProgram::RankingPossible);
        }
        EXPECT_FALSE(active);
        EXPECT_EQ(observed.program, SparseQueryExecutionProgram::RankingPossible);
    }
}
