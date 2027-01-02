/**
 * @file MockOrchestrationRunner.h
 * @brief Mock implementation of IOrchestrationRunner for unit testing
 *
 * Terminal-observation methods remain separate from live-state probes so
 * handler tests can reject accidental ledger copies or device inspection.
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#pragma once

#include "execution/runner/IOrchestrationRunner.h"
#include "execution/runner/IOrchestrationRunnerFactory.h"
#include "execution/config/ServingCapacity.h"
#include "execution/serving/SingleRequestSession.h"
#include <gmock/gmock.h>

namespace llaminar2::test
{

    /**
     * @brief Mock implementation of IOrchestrationRunner
     *
     * Use this mock in unit tests to verify code that depends on
     * IOrchestrationRunner without requiring actual model loading
     * or device initialization.
     *
     * Example usage:
     * @code
     * auto mock = std::make_unique<MockOrchestrationRunner>();
     * EXPECT_CALL(*mock, initialize()).WillOnce(testing::Return(true));
     * EXPECT_CALL(*mock, isInitialized()).WillRepeatedly(testing::Return(true));
     *
     * // Inject mock into code under test
     * MyClass obj(std::move(mock));
     * @endcode
     */
    class MockOrchestrationRunner : public IOrchestrationRunner
    {
    public:
        std::shared_ptr<PhysicalMemoryAuthority> physicalMemoryAuthority() const override { return nullptr; }

        MockOrchestrationRunner()
        {
            // Set up default return values
            ON_CALL(*this, isInitialized()).WillByDefault(testing::Return(false));
            ON_CALL(*this, vocabSize()).WillByDefault(testing::Return(32000));
            ON_CALL(*this, currentPosition()).WillByDefault(testing::Return(0));
            ON_CALL(*this, lastLogits()).WillByDefault(testing::Return(nullptr));
            ON_CALL(*this, lastError()).WillByDefault(testing::ReturnRef(empty_error_));
            ON_CALL(*this, executionPlan()).WillByDefault(testing::ReturnRef(default_plan_));
            ON_CALL(*this, config()).WillByDefault(testing::ReturnRef(default_config_));
            ON_CALL(*this, mtpRequestPolicy())
                .WillByDefault(testing::Return(MTPRequestPolicy{}));
            ON_CALL(*this, primaryDeviceId()).WillByDefault(testing::Return(DeviceId::cpu()));
            ON_CALL(*this, moeRuntimeMovementEpoch())
                .WillByDefault(testing::Return(0u));
            ON_CALL(*this, moeOptimizationStatus())
                .WillByDefault(testing::Return(MoEOptimizationStatus{}));
            ON_CALL(*this, supportsPrefillBatch(testing::_)).WillByDefault(testing::Return(false));
            ON_CALL(*this, prefillBatch(testing::_)).WillByDefault(testing::Return(false));
            ON_CALL(*this, supportsDecodeStepBatch(testing::_)).WillByDefault(testing::Return(false));
            ON_CALL(*this, decodeStepBatch(testing::_))
                .WillByDefault(testing::Return(GenerationBatchResult{{}, "decodeStepBatch unsupported"}));
            ON_CALL(*this, forceDecodeToken(testing::_))
                .WillByDefault(testing::Invoke([](int32_t token)
                                               {
                                                   GenerationResult r;
                                                   r.tokens.push_back(token);
                                                   return r;
                                               }));
            ON_CALL(*this, setDecodeStepTokenBudget(testing::_)).WillByDefault(testing::Return());
            ON_CALL(*this, maybeApplyMoERebalance(testing::_))
                .WillByDefault(testing::Return(true));
            ON_CALL(*this, prefixStateProbe(testing::_)).WillByDefault(testing::Return(PrefixRuntimeStateSnapshot{}));
            ON_CALL(*this, purgePrefixCache()).WillByDefault(testing::Return(true));
            ON_CALL(*this, inferenceReadiness())
                .WillByDefault(testing::Return(InferenceReadiness{}));
            ON_CALL(*this, prepareForInference())
                .WillByDefault(testing::Return(true));
            ON_CALL(*this, coordinatedRootRank())
                .WillByDefault(testing::Return(0));
        }

        // Lifecycle
        MOCK_METHOD(bool, initialize, (), (override));
        MOCK_METHOD(bool, initializeForDryRun, (), (override));
        MOCK_METHOD(void, shutdown, (), (override));

        // Inference
        MOCK_METHOD(void, saveSharedBeginningBefore, (int32_t token, int minimumTokens), (override));
        MOCK_METHOD(bool, prefill, (const std::vector<int32_t> &tokens), (override));
        MOCK_METHOD(bool, setNextPromptEmbeddingRows, (std::shared_ptr<const PromptEmbeddingRows> rows), (override));
        MOCK_METHOD(bool, supportsPrefillBatch, (int request_batch), (const, override));
        MOCK_METHOD(bool, prefillBatch,
                    (const std::vector<std::vector<int32_t>> &token_batches), (override));
        MOCK_METHOD(GenerationResult, decodeStep, (), (override));
        MOCK_METHOD(GenerationResult, forceDecodeToken, (int32_t token), (override));
        MOCK_METHOD(bool, supportsDecodeStepBatch, (int request_batch), (const, override));
        MOCK_METHOD(GenerationBatchResult, decodeStepBatch, (int request_batch), (override));
        MOCK_METHOD(GenerationResult, generate,
                    (const std::vector<int32_t> &prompt_tokens,
                     int max_new_tokens,
                     const SamplingParams &sampling),
                    (override));
        MOCK_METHOD(void, setDecodeStepTokenBudget, (int max_tokens), (override));
        MOCK_METHOD(bool, maybeApplyMoERebalance, (uint64_t), (override));

        // Configuration
        MOCK_METHOD(const RankExecutionPlan &, executionPlan, (), (const, override));
        MOCK_METHOD(const OrchestrationConfig &, config, (), (const, override));
        MOCK_METHOD(bool, configureMTPRequestPolicy,
                    (const MTPRequestPolicy &policy), (override));
        MOCK_METHOD(MTPRequestPolicy, mtpRequestPolicy, (), (const, override));

        // Status
        MOCK_METHOD(bool, isInitialized, (), (const, override));
        MOCK_METHOD(const std::string &, lastError, (), (const, override));
        MOCK_METHOD(int, vocabSize, (), (const, override));
        MOCK_METHOD(int, currentPosition, (), (const, override));
        MOCK_METHOD(void, clearCache, (), (override));
        MOCK_METHOD(bool, purgePrefixCache, (), (override));
        MOCK_METHOD(DeviceId, primaryDeviceId, (), (const, override));
        std::string serving_batch_refusal = "unsupported runner"; ///< Empty for a runner that serves requests in a batch.
        std::string servingBatchUnsupportedReason() const override { return serving_batch_refusal; }
        MOCK_METHOD(uint64_t, moeRuntimeMovementEpoch, (), (const, override));
        MOCK_METHOD(MoEOptimizationStatus, moeOptimizationStatus, (), (const, override));
        /** @return Passive completed ledger; expectations distinguish opt-in export from routine logs. */
        MOCK_METHOD(MoEOptimizationMovementLedger, moeOptimizationMovementLedger, (), (const, override));
        MOCK_METHOD(InferenceReadiness, inferenceReadiness, (), (const, override));
        MOCK_METHOD(bool, prepareForInference, (), (override));

        // Advanced
        MOCK_METHOD(const float *, lastLogits, (), (const, override));
        MOCK_METHOD(void, setStopTokens, (const std::vector<int32_t> &stop_tokens), (override));
        MOCK_METHOD(std::shared_ptr<ITokenizer>, tokenizer, (), (const, override));
        MOCK_METHOD(const std::string &, architecture, (), (const, override));

        // Snapshot
        MOCK_METHOD(void, enableSnapshotCapture, (const std::string &output_dir), (override));
        MOCK_METHOD(void, disableSnapshotCapture, (), (override));
        MOCK_METHOD(void, clearSnapshots, (), (override));
        MOCK_METHOD(const float *, getSnapshot, (const std::string &key, size_t &out_size), (const, override));
        MOCK_METHOD(std::vector<std::string>, getSnapshotKeys, (), (const, override));

        // Sampling and profiling
        MOCK_METHOD(void, setSamplingParams, (const SamplingParams &params), (override));
        MOCK_METHOD(SamplingParams, getRecommendedSamplingParams, (ThinkingMode mode), (const, override));
        MOCK_METHOD(ThinkingMode, getDefaultThinkingMode, (), (const, override));
        MOCK_METHOD(void, flushStageTimeline, (), (override));
        MOCK_METHOD(void, setSkipLogitsGatherDecode, (bool skip), (override));
        MOCK_METHOD(void, setSkipLogitsGatherPrefill, (bool skip), (override));
        MOCK_METHOD(std::string, getStopThinkingPrompt, (), (const, override));
        MOCK_METHOD(ToolCallFormat, getToolCallFormat, (), (const, override));
        /** @brief Observe the exact per-cache diagnostic policy sent by callers. */
        MOCK_METHOD(PrefixRuntimeStateSnapshot, prefixStateProbe,
                    (const PrefixProbeCapturePolicy &capture_policy), (const, override));
        MOCK_METHOD(RequestRuntimeSummary, requestRuntimeSummary, (), (const, override));

        // MPI worker coordination
        MOCK_METHOD(void, runMPIWorkerLoop, (), (override));
        MOCK_METHOD(bool, yieldMPIWorkersForRetainedRunner, (), (override));
        MOCK_METHOD(void, shutdownMPIWorkers, (), (override));
        MOCK_METHOD(void, abortMPIWorkers, (const std::string &reason), (override));
        MOCK_METHOD(int, coordinatedRootRank, (), (const, override));
        MOCK_METHOD(void, setMPICoordinatedMode, (bool enabled), (override));

        // =====================================================================
        // Test Helpers
        // =====================================================================

        /**
         * @brief Set up mock to simulate successful initialization
         */
        void simulateInitialized()
        {
            ON_CALL(*this, initialize()).WillByDefault(testing::Return(true));
            ON_CALL(*this, isInitialized()).WillByDefault(testing::Return(true));
        }

        /**
         * @brief Set up mock to simulate failed initialization
         */
        void simulateInitializeFailed(const std::string &error)
        {
            error_ = error;
            ON_CALL(*this, initialize()).WillByDefault(testing::Return(false));
            ON_CALL(*this, isInitialized()).WillByDefault(testing::Return(false));
            ON_CALL(*this, lastError()).WillByDefault(testing::ReturnRef(error_));
        }

        /**
         * @brief Set up mock to return specific generation result
         */
        void setGenerationResult(const GenerationResult &result)
        {
            gen_result_ = result;
            ON_CALL(*this, generate(testing::_, testing::_, testing::_))
                .WillByDefault(testing::Return(gen_result_));
        }

        /**
         * @brief Set execution plan for testing
         */
        void setExecutionPlan(const RankExecutionPlan &plan)
        {
            plan_ = plan;
            ON_CALL(*this, executionPlan()).WillByDefault(testing::ReturnRef(plan_));
        }

        /**
         * @brief Set config for testing
         */
        void setConfig(const OrchestrationConfig &config)
        {
            config_ = config;
            ON_CALL(*this, config()).WillByDefault(testing::ReturnRef(config_));
        }

        MOCK_METHOD(bool, servesFirstTokenAlone, (), (const, override));
        // Serving: this runner holds one request at a time, so the production
        // session for such runners drives the mocked calls.
        using IOrchestrationRunner::beginServingBatch;
        bool beginServingBatch(int, std::shared_ptr<PhysicalMemorySuballocationLease>, std::function<void()>) override
        {
            serving_session_ = std::make_unique<SingleRequestSession>(*this, config().max_seq_len, kServingWaitingRequests);
            return true;
        }
        bool submitServingRequest(ServingBatchRequest request) override
        {
            return serving_session_->submit(std::move(request), serving_error_) != ServingSubmissionOutcome::Refused;
        }
        void cancelServingRequest(std::uint64_t id) override { serving_session_->cancel(id); }
        void grantServingTokens(std::uint64_t id, int tokens) override { serving_session_->grant(id, tokens); }
        void forceServingToken(std::uint64_t id, int32_t token) override { serving_session_->force(id, token); }
        std::vector<ServingBatchEvent> stepServingBatch() override { return serving_session_->step(); }
        std::string servingBatchFailure() const override { return serving_session_->failure(); }
        ServingBatchOccupancy servingBatchOccupancy() const override { return serving_session_->occupancy(); }
        bool servingBatchIdle() const override { return serving_session_->idle(); }
        bool servingBatchHasRunnableWork() const override { return serving_session_->hasRunnableWork(); }
        void endServingBatch() override { serving_session_->end(); }

    private:
        std::unique_ptr<SingleRequestSession> serving_session_;
        std::string serving_error_;
        std::string empty_error_;
        std::string error_;
        RankExecutionPlan default_plan_;
        RankExecutionPlan plan_;
        OrchestrationConfig default_config_;
        OrchestrationConfig config_;
        GenerationResult gen_result_;
    };

    /**
     * @brief Mock implementation of IOrchestrationRunnerFactory
     */
    class MockOrchestrationRunnerFactory : public IOrchestrationRunnerFactory
    {
    public:
        MOCK_METHOD(std::unique_ptr<IOrchestrationRunner>, createFromArgs,
                    (int argc, const char *argv[]), (override));
        MOCK_METHOD(std::unique_ptr<IOrchestrationRunner>, createFromConfig,
                    (const std::string &config_path), (override));
        MOCK_METHOD(std::unique_ptr<IOrchestrationRunner>, createFromOrchestrationConfig,
                    (OrchestrationConfig config), (override));
        MOCK_METHOD(std::unique_ptr<IOrchestrationRunner>, createFromOrchestrationConfig,
                    (OrchestrationConfig config,
                     std::shared_ptr<ModelContext> model_context),
                    (override));
        MOCK_METHOD(std::unique_ptr<IOrchestrationRunner>, createFromOrchestrationConfig,
                    (OrchestrationConfig config,
                     ModelContextReuseContract reuse_contract),
                    (override));
        MOCK_METHOD(std::unique_ptr<IOrchestrationRunner>, createSimple,
                    (const std::string &model_path, const std::string &device_spec), (override));
    };

} // namespace llaminar2::test
