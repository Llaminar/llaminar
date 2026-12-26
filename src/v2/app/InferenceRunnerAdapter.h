/**
 * @file InferenceRunnerAdapter.h
 * @brief IOrchestrationRunner → IInferenceRunner adapter
 *
 * Wraps an IOrchestrationRunner so it can be used by components that
 * expect the IInferenceRunner interface (ChatUI, BenchmarkRunner, etc.).
 */

#pragma once

#include "app/BenchmarkSession.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "execution/local_execution/orchestrators/IInferenceRunner.h"

#include <memory>
#include <vector>

namespace llaminar2
{

    /**
     * @brief Adapts IOrchestrationRunner to IInferenceRunner
     *
     * Replaces the previous duplicate local adapter classes that were
     * defined inside main() (OrchestrationRunnerAdapter, BenchmarkRunnerAdapter).
     * This single adapter is the superset of both.
     */
    class InferenceRunnerAdapter : public IInferenceRunner
    {
    public:
        explicit InferenceRunnerAdapter(IOrchestrationRunner *orch_runner);

        // Core inference
        bool forward(const int *tokens, int seq_len) override;
        bool supportsPrefillBatchForBenchmark(int request_batch) const override;
        bool prefillBatchForBenchmark(
            const std::vector<std::vector<int>> &token_batches) override;
        const float *logits() const override;
        int vocab_size() const override;
        void clear_cache() override;
        bool purgePrefixCache() override;
        /** @copydoc IInferenceRunner::prefixCacheTelemetrySources */
        PrefixCacheTelemetrySources prefixCacheTelemetrySources() const override;
        int get_position() const override;
        DeviceId primaryDeviceId() const override;
        ExecutionPath executionPath() const override;
        const char *architecture() const override;

        // Profiling
        const GraphExecutorStats *executorStats() const override;
        void resetExecutorStats() override;

        // GPU-side sampling
        int sampleGreedyOnDevice() override;
        int sampleOnDevice(const SamplingParams &params) override;
        bool supportsDecodeStep() const override;
        bool supportsDecodeStepBatchForBenchmark(int request_batch) const override;
        void setDecodeSamplingParams(const SamplingParams &params) override;
        void setDecodeStepTokenBudget(int max_tokens) override;
        /** @brief Carry the benchmark's typed output boundary into the orchestration runner. */
        void setDecodeStepBudget(DecodeStepBudget budget) override;
        DecodeStepOutput decodeStepForBenchmark() override;
        DecodeBatchStepOutput decodeBatchStepForBenchmark(int request_batch) override;
        bool maybeApplyDecodeBoundaryMaintenance(
            uint64_t committed_tokens) override;
        void drainCompletedDecodeBoundaryMaintenanceDiagnostics() override;
        bool waitForLastInferenceCompletionForBenchmark() override;
        InferenceReadiness inferenceReadiness() const override;
        void setSkipLogitsGatherDecode(bool skip) override;
        void setSkipLogitsGatherPrefill(bool skip) override;
        void setSuppressTimeline(bool suppress) override;
        void setAccumulatePrefill(bool accumulate) override;
        void flushStageTimeline() override;
        /**
         * @brief Observe runtime state without transferring execution authority.
         * @param capture_policy Exact diagnostic ranges, forwarded unchanged to participants.
         * @return Immutable combined cache and terminal-state evidence.
         */
        PrefixRuntimeStateSnapshot prefixStateProbe(
            const PrefixProbeCapturePolicy &capture_policy = PrefixProbeCapturePolicy::fromEnvironment()) const override;
        uint64_t moeRuntimeMovementEpoch() const override;
        MoEOptimizationStatus moeOptimizationStatus() const override;
        /**
         * @brief Admit stop tokens through the orchestration ownership layer.
         *
         * The adapter does not own graph state.  It forwards the complete
         * request policy to IOrchestrationRunner, whose concrete implementation
         * publishes it to the underlying graph owners before prefill.
         */
        bool configureMTPRequestStopTokens(
            const std::vector<int32_t> &stop_tokens) override;
        /**
         * @brief Admit MTP penalties through orchestration sampling policy.
         */
        bool configureMTPRequestPenaltyPolicy(
            const MTPRequestPenaltyPolicy &policy) override;

    private:
        IOrchestrationRunner *orch_runner_;
        /** Present when the runner serves from a page pool. Other runners are driven call by call. */
        std::unique_ptr<BenchmarkSession> session_;
        std::vector<int32_t> stop_tokens_;
        int budget_ = 0; ///< Tokens that the next decode step may return per request; zero for no limit.
        int position_;
        SamplingParams sampling_params_{};
    };

} // namespace llaminar2
