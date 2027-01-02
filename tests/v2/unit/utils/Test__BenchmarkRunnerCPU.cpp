/**
 * @file Test__BenchmarkRunnerCPU.cpp
 * @brief Unit tests verifying BenchmarkRunner handles CPU devices correctly
 *
 * Regression tests for:
 * - setSkipLogitsGatherDecode must NOT be enabled on CPU devices
 * - CPU decode samples from host logits as the CPU implementation
 * - GPU decode must fail hard when device sampling fails
 * - Exported hardware defaults and explicit policy intent match the runtime
 * - Serial and speculative benchmarks deliver the same requested sampling law
 * - Result-owned setup arithmetic observations survive resets without entering measured counters
 * - Exact tagged physical expert selections survive as setup metadata without warmup movement
 * - Opt-in terminal eligible-window counters serialize after the real measured reset
 * - Existing immutable-source and native submission counters retain measured-only scope
 * - Exact immutable lookup capacity observations survive without retaining warmup activity
 */

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <string>
#include <thread>
#include <utility>

#include "utils/BenchmarkRunner.h"
#include "utils/MTPDepthTransactionTracePerfStats.h"
#include "utils/MTPDepthTransactionTraceCPU.h"
#include "execution/runner/OrchestrationRunner.h"
#include "utils/BenchmarkCampaign.h"
#include "config/ConfigValidator.h"
#include "config/OrchestrationConfigParser.h"
#include "config/OrchestrationConfigDocument.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"
#include "execution/local_execution/graph/RetainedStoragePerfStats.h"
#include "app/InferenceRunnerAdapter.h"
#include "config/OrchestrationConfig.h"
#include "backends/DeviceId.h"
#include "mocks/MockOrchestrationRunner.h"
#include "mocks/MockTokenizer.h"
#include "nlohmann/json.hpp"

using namespace llaminar2;
using namespace llaminar2::test;
using ::testing::_;
using ::testing::Invoke;
using ::testing::Return;

namespace
{
    class ScopedEnv
    {
    public:
        ScopedEnv(const char *name, const char *value)
            : name_(name),
              had_previous_(std::getenv(name) != nullptr),
              previous_(had_previous_ ? std::getenv(name) : "")
        {
            if (value)
                setenv(name, value, 1);
            else
                unsetenv(name);
        }

        ~ScopedEnv()
        {
            if (had_previous_)
                setenv(name_.c_str(), previous_.c_str(), 1);
            else
                unsetenv(name_.c_str());
        }

        ScopedEnv(const ScopedEnv &) = delete;
        ScopedEnv &operator=(const ScopedEnv &) = delete;

    private:
        std::string name_;
        bool had_previous_ = false;
        std::string previous_;
    };

    /**
     * @brief Mock inference runner that simulates CPU-only execution.
     *
     * - primaryDeviceId() returns CPU
     * - sampleGreedyOnDevice() returns -1 (no GPU argmax)
     * - logits() returns a deterministic distribution
     * - Tracks whether setSkipLogitsGatherDecode was called with true
     */
    class MockCPUInferenceRunner : public IInferenceRunner
    {
    public:
        static constexpr int VOCAB = 100;
        static constexpr int ARGMAX_TOKEN = 42; ///< Token with highest logit

        MockCPUInferenceRunner()
        {
            logits_.assign(VOCAB, -5.0f);
            logits_[ARGMAX_TOKEN] = 10.0f;
        }

        // Core API
        bool forward(const int *tokens, int seq_len) override
        {
            (void)tokens;
            (void)seq_len;
            forward_count_++;
            return true;
        }

        const float *logits() const override { return logits_.data(); }
        int vocab_size() const override { return VOCAB; }
        void clear_cache() override { clear_count_++; }

        // CPU device — no GPU argmax available
        DeviceId primaryDeviceId() const override { return DeviceId::cpu(); }
        int sampleGreedyOnDevice() override { return -1; }

        // Track the skip-logits-gather flag
        void setSkipLogitsGatherDecode(bool skip) override
        {
            skip_logits_gather_decode_ = skip;
            skip_logits_gather_decode_called_ = true;
        }

        void setSkipLogitsGatherPrefill(bool skip) override
        {
            skip_logits_gather_prefill_ = skip;
            skip_logits_gather_prefill_called_ = true;
        }
        void setSuppressTimeline(bool) override {}
        void setAccumulatePrefill(bool) override {}

        ExecutionPath executionPath() const override { return ExecutionPath::GRAPH; }
        const char *architecture() const override { return "mock_cpu"; }
        int get_position() const override { return 0; }

        // Test inspection
        bool skipLogitsGatherDecodeWasEnabled() const { return skip_logits_gather_decode_; }
        bool skipLogitsGatherDecodeWasCalled() const { return skip_logits_gather_decode_called_; }
        bool skipLogitsGatherPrefillWasEnabled() const { return skip_logits_gather_prefill_; }
        bool skipLogitsGatherPrefillWasCalled() const { return skip_logits_gather_prefill_called_; }
        int forwardCount() const { return forward_count_; }

    private:
        std::vector<float> logits_;
        int forward_count_ = 0;
        int clear_count_ = 0;
        bool skip_logits_gather_decode_ = false;
        bool skip_logits_gather_decode_called_ = false;
        bool skip_logits_gather_prefill_ = false;
        bool skip_logits_gather_prefill_called_ = false;
    };

    /** @brief Generic application-readiness fixture with no subsystem details. */
    class MockInferenceReadinessRunner : public MockCPUInferenceRunner
    {
    public:
        explicit MockInferenceReadinessRunner(
            InferenceReadinessState state,
            std::string diagnostic = {})
            : state_(state), diagnostic_(std::move(diagnostic))
        {
        }

        InferenceReadiness inferenceReadiness() const override
        {
            return {
                .state = state_,
                .diagnostic = diagnostic_,
            };
        }

    private:
        InferenceReadinessState state_;
        std::string diagnostic_;
    };

    /**
     * @brief Mock inference runner that simulates GPU execution.
     *
     * - primaryDeviceId() returns CUDA:0
     * - sampleGreedyOnDevice() returns a deterministic token
     * - Tracks whether setSkipLogitsGatherDecode was called with true
     */
    class MockGPUInferenceRunner : public IInferenceRunner
    {
    public:
        static constexpr int VOCAB = 100;
        static constexpr int GPU_ARGMAX_TOKEN = 77;

        MockGPUInferenceRunner()
        {
            logits_.assign(VOCAB, -5.0f);
            logits_[GPU_ARGMAX_TOKEN] = 10.0f;
        }

        bool forward(const int *tokens, int seq_len) override
        {
            (void)tokens;
            (void)seq_len;
            ++prefill_forward_count_;
            if (emulate_persistent_prefix_archive_ &&
                persistent_prefix_archive_populated_)
            {
                /*
                 * A complete prefix restore produces a valid asynchronous
                 * request completion but submits no prefill graph. This is the
                 * production failure mode the benchmark regression exercises.
                 */
                forward_pending_ = true;
                return true;
            }
            if (advance_prefill_graph_on_forward_ &&
                !snapshot_.prefill_graphs.empty())
            {
                for (auto &graph : snapshot_.prefill_graphs)
                {
                    /*
                     * A production probe includes inactive forward-cache
                     * signatures. Only the graph selected for this request is
                     * submitted; cold entries remain historical diagnostics.
                     */
                    if (graph.phase == "cold")
                        continue;
                    graph.phase = "ready";
                    if (prefill_forward_count_ == capture_on_forward_)
                    {
                        ++graph.capture_count;
                        graph.capture_phase = "capture";
                    }
                    else
                    {
                        ++graph.replay_count;
                        graph.capture_phase = "replay";
                    }
                }
            }
            persistent_prefix_archive_populated_ =
                emulate_persistent_prefix_archive_;
            forward_pending_ = true;
            return true;
        }

        bool waitForLastInferenceCompletionForBenchmark() override
        {
            if (!forward_pending_)
            {
                completion_order_valid_ = false;
                return false;
            }
            std::this_thread::sleep_for(completion_delay_);
            forward_pending_ = false;
            ++completion_wait_count_;
            return true;
        }

        const float *logits() const override { return logits_.data(); }
        int vocab_size() const override { return VOCAB; }
        void clear_cache() override {}
        bool purgePrefixCache() override
        {
            ++prefix_purge_count_;
            persistent_prefix_archive_populated_ = false;
            return true;
        }

        // GPU device — GPU argmax available
        DeviceId primaryDeviceId() const override { return DeviceId::cuda(0); }
        int sampleGreedyOnDevice() override
        {
            return device_argmax_available_ ? GPU_ARGMAX_TOKEN : -1;
        }

        void setDeviceArgmaxAvailable(bool available)
        {
            device_argmax_available_ = available;
        }

        void setSkipLogitsGatherDecode(bool skip) override
        {
            skip_logits_gather_decode_ = skip;
        }

        void setSkipLogitsGatherPrefill(bool skip) override
        {
            skip_logits_gather_prefill_ = skip;
        }
        void setSuppressTimeline(bool) override {}
        void setAccumulatePrefill(bool) override {}

        bool configureMTPRequestStopTokens(
            const std::vector<int32_t> &stop_tokens) override
        {
            configured_stop_tokens_ = stop_tokens;
            ++stop_policy_publication_count_;
            return true;
        }

        ExecutionPath executionPath() const override { return ExecutionPath::GRAPH; }
        const char *architecture() const override { return "mock_gpu"; }
        int get_position() const override { return 0; }
        PrefixRuntimeStateSnapshot prefixStateProbe(
            const PrefixProbeCapturePolicy &capture_policy = PrefixProbeCapturePolicy::fromEnvironment()) const override { return snapshot_; }

        void setPrefixRuntimeState(PrefixRuntimeStateSnapshot snapshot)
        {
            snapshot_ = std::move(snapshot);
        }

        void setAdvancePrefillGraphOnForward(bool enabled)
        {
            advance_prefill_graph_on_forward_ = enabled;
        }

        void setCaptureOnForward(int forward_count)
        {
            capture_on_forward_ = forward_count;
        }

        void setEmulatePersistentPrefixArchive(bool enabled)
        {
            emulate_persistent_prefix_archive_ = enabled;
            persistent_prefix_archive_populated_ = false;
        }

        bool skipLogitsGatherDecodeWasEnabled() const { return skip_logits_gather_decode_; }
        bool skipLogitsGatherPrefillWasEnabled() const { return skip_logits_gather_prefill_; }
        int stopPolicyPublicationCount() const { return stop_policy_publication_count_; }
        const std::vector<int32_t> &configuredStopTokens() const
        {
            return configured_stop_tokens_;
        }
        int completionWaitCount() const { return completion_wait_count_; }
        int prefillForwardCount() const { return prefill_forward_count_; }
        int prefixPurgeCount() const { return prefix_purge_count_; }
        bool completionOrderValid() const { return completion_order_valid_; }
        void setCompletionDelay(std::chrono::milliseconds delay)
        {
            completion_delay_ = delay;
        }

    private:
        std::vector<float> logits_;
        std::vector<int32_t> configured_stop_tokens_;
        PrefixRuntimeStateSnapshot snapshot_;
        bool skip_logits_gather_decode_ = false;
        bool skip_logits_gather_prefill_ = false;
        bool device_argmax_available_ = true;
        bool forward_pending_ = false;
        bool completion_order_valid_ = true;
        int completion_wait_count_ = 0;
        int prefill_forward_count_ = 0;
        int capture_on_forward_ = -1;
        bool advance_prefill_graph_on_forward_ = false;
        bool emulate_persistent_prefix_archive_ = false;
        bool persistent_prefix_archive_populated_ = false;
        std::chrono::milliseconds completion_delay_{0};
        int stop_policy_publication_count_ = 0;
        int prefix_purge_count_ = 0;
    };

    class MockStatsInferenceRunner : public MockCPUInferenceRunner
    {
    public:
        PrefixRuntimeStateSnapshot prefixStateProbe(
            const PrefixProbeCapturePolicy &capture_policy = PrefixProbeCapturePolicy::fromEnvironment()) const override
        {
            return snapshot;
        }

        PrefixRuntimeStateSnapshot snapshot;
    };

    class MockOrchestratedDecodeRunner : public MockCPUInferenceRunner
    {
    public:
        bool supportsDecodeStep() const override { return true; }

        /** @brief Select a reported endpoint without initializing any device. */
        void setDevice(DeviceId device) { device_ = device; }
        /** @return The endpoint used to test backend-neutral request admission. */
        DeviceId primaryDeviceId() const override { return device_; }
        /** @brief Record whether admission already owned the request policy. */
        bool forward(const int *tokens, int seq_len) override
        {
            prefills_owned_sampling_ = prefills_owned_sampling_ && sampling_params_set_;
            return MockCPUInferenceRunner::forward(tokens, seq_len);
        }
        /** @return True because this device-free fixture completes synchronously. */
        bool waitForLastInferenceCompletionForBenchmark() override { return true; }
        /** @return Whether every prefill observed an already-published policy. */
        bool prefillsOwnedSampling() const { return prefills_owned_sampling_; }

        bool configureMTPRequestStopTokens(
            const std::vector<int32_t> &stop_tokens) override
        {
            configured_stop_tokens_ = stop_tokens;
            return true;
        }

        void setDecodeSamplingParams(const SamplingParams &params) override
        {
            sampling_params_set_ = true;
            last_sampling_params_ = params;
        }

        void setDecodeStepTokenBudget(int max_tokens) override
        {
            decode_step_budget_ = max_tokens;
        }

        DecodeStepOutput decodeStepForBenchmark() override
        {
            ++decode_step_calls_;
            const int remaining = decode_step_budget_ > 0 ? decode_step_budget_ : 1;
            const int accepted = std::min(remaining, 2);
            DecodeStepOutput output;
            output.tokens.reserve(static_cast<size_t>(accepted));
            for (int i = 0; i < accepted; ++i)
            {
                output.tokens.push_back(10 + ((emitted_tokens_ + i) % 5));
            }
            emitted_tokens_ += accepted;
            decoded_tokens_returned_ += output.tokens.size();
            return output;
        }

        bool maybeApplyDecodeBoundaryMaintenance(
            uint64_t committed_tokens) override
        {
            maintenance_tokens_ += committed_tokens;
            ++maintenance_calls_;
            return true;
        }

        int sampleGreedyOnDevice() override
        {
            ++sample_greedy_calls_;
            return MockCPUInferenceRunner::sampleGreedyOnDevice();
        }

        int decodeStepCalls() const { return decode_step_calls_; }
        int maintenanceCalls() const { return maintenance_calls_; }
        uint64_t maintenanceTokens() const { return maintenance_tokens_; }
        uint64_t decodedTokensReturned() const
        {
            return decoded_tokens_returned_;
        }
        int sampleGreedyCalls() const { return sample_greedy_calls_; }
        bool samplingParamsSet() const { return sampling_params_set_; }
        float lastTemperature() const { return last_sampling_params_.temperature; }
        const SamplingParams &lastSamplingParams() const { return last_sampling_params_; }
        const std::vector<int32_t> &configuredStopTokens() const
        {
            return configured_stop_tokens_;
        }

    private:
        DeviceId device_ = DeviceId::cpu();
        bool prefills_owned_sampling_ = true;
        std::vector<int32_t> configured_stop_tokens_;
        int decode_step_budget_ = 0;
        int decode_step_calls_ = 0;
        int maintenance_calls_ = 0;
        uint64_t maintenance_tokens_ = 0u;
        uint64_t decoded_tokens_returned_ = 0u;
        int sample_greedy_calls_ = 0;
        int emitted_tokens_ = 0;
        bool sampling_params_set_ = false;
        SamplingParams last_sampling_params_;
    };

    class MockBenchmarkEventOrderRunner : public MockOrchestratedDecodeRunner
    {
    public:
        DeviceId primaryDeviceId() const override { return DeviceId::cuda(0); }

        bool forward(const int *tokens, int seq_len) override
        {
            events_.push_back(seq_len > 1 ? "prefill" : "forward");
            return MockOrchestratedDecodeRunner::forward(tokens, seq_len);
        }

        bool waitForLastInferenceCompletionForBenchmark() override
        {
            events_.push_back("prefill_completion");
            return true;
        }

        void clear_cache() override
        {
            events_.push_back("clear");
            MockOrchestratedDecodeRunner::clear_cache();
        }

        DecodeStepOutput decodeStepForBenchmark() override
        {
            events_.push_back("decode");
            return MockOrchestratedDecodeRunner::decodeStepForBenchmark();
        }

        void resetExecutorStats() override
        {
            events_.push_back("reset_stats");
            MockOrchestratedDecodeRunner::resetExecutorStats();
        }

        void recordCallback()
        {
            events_.push_back("callback");
        }

        const std::vector<std::string> &events() const { return events_; }

    private:
        std::vector<std::string> events_;
    };

    /** @brief Restore environment-owned collection after every test scope has unwound. */
    struct TerminalEvidencePolicyRestore
    {
        /** @brief Clear fixture counters and republish the restored caller environment. */
        ~TerminalEvidencePolicyRestore()
        {
            mutableDebugEnv().reload();
            PerfStatsCollector::reset();
        }
    };

    /** @brief Explicit passive opt-in with all stage clocks disabled and no output file. */
    class ScopedTerminalEvidenceCollection
    {
    public:
        /** @param enabled Whether terminal counters may be collected in this fixture. */
        explicit ScopedTerminalEvidenceCollection(bool enabled)
            : summary_("LLAMINAR_PERF_STATS_SUMMARY", enabled ? "1" : "0")
        {
            mutableDebugEnv().reload();
            PerfStatsCollector::reset();
        }
    private:
        TerminalEvidencePolicyRestore restore_;
        ScopedEnv json_{"LLAMINAR_PERF_STATS_JSON", "0"};
        ScopedEnv csv_{"LLAMINAR_PERF_STATS_CSV", "0"};
        ScopedEnv table_{"LLAMINAR_PERF_STATS_TABLE", "0"};
        ScopedEnv summary_;
        ScopedEnv filter_{"LLAMINAR_PERF_STATS_FILTER", ""};
        ScopedEnv legacy_{"LLAMINAR_PROFILING", "0"};
        ScopedEnv kernels_{"LLAMINAR_PROFILE_KERNELS", "0"};
        ScopedEnv cpu_{"LLAMINAR_PERF_STATS_CPU_STAGE_TIMING", "0"};
        ScopedEnv gpu_{"LLAMINAR_PERF_STATS_GPU_STAGE_TIMING", "0"};
        ScopedEnv stage_{"LLAMINAR_GPU_STAGE_TIMING", "0"};
        ScopedEnv detail_{"LLAMINAR_GPU_STAGE_TIMING_DETAIL", "0"};
    };

    /** @return Distinct eligible terminal counts, not physical draft/rejection work. */
    PerfStatsCollector::Tags terminalWindowFixtureTags(const char *observation)
    {
        return {{"observation", observation}, {"request", "0"}, {"mode", "1"},
                {"minimum_depth", "1"}, {"maximum_depth", "15"}, {"final_depth", "5"},
                {"window_size", "1024"}, {"minimum_samples", "1024"},
                {"pending_window_runs", "3"}, {"pending_window_tokens", "15"},
                {"pending_window_accepted_tokens", "7"}, {"pending_window_rejected_tokens", "8"},
                {"pending_window_full_accepts", "1"}, {"pending_window_zero_accepts", "1"},
                {"pending_window_rollbacks", "2"}, {"evaluated_windows", "0"},
                {"learned_matched_windows", "0"}};
    }

    /** @brief Emit passive terminal observations from the existing device-free decode owner. */
    class MockTerminalWindowEvidenceRunner final : public MockOrchestratedDecodeRunner
    {
    public:
        /** @brief Mark the real post-warmup boundary without bypassing its subsequent reset. */
        void beginMeasuredObservations() { measured_ = true; }
        /** @param max_tokens Remaining request budget owned by the benchmark loop. */
        void setDecodeStepTokenBudget(int max_tokens) override
        {
            MockOrchestratedDecodeRunner::setDecodeStepTokenBudget(max_tokens);
            remaining_request_tokens_ = max_tokens;
        }
        /** @return The ordinary mock tokens with one immutable terminal observation attached. */
        DecodeStepOutput decodeStepForBenchmark() override
        {
            auto output = MockOrchestratedDecodeRunner::decodeStepForBenchmark();
            // The mock returns at most two tokens per transaction. Publication
            // belongs to request completion even when several transactions run.
            if (remaining_request_tokens_ > 0 &&
                output.tokens.size() == static_cast<size_t>(remaining_request_tokens_))
            {
                PerfStatsCollector::addCounter("mtp", "device_generation_terminal_depth_policy_state", 1.0,
                    "decode", "ROCm:0", terminalWindowFixtureTags(measured_ ? "measured" : "warmup"));
            }
            PerfStatsCollector::addCounter("mtp", "unrelated_transaction_submission", 1.0,
                "decode", "ROCm:0");
            return output;
        }
    private:
        bool measured_ = false;
        int remaining_request_tokens_ = 0;
    };

    /**
     * @brief Replay completed source observations through the real terminal emitter.
     * @details This device-free benchmark fixture proves serialization/reset,
     *          not GPU lookup, transport execution or cache performance.
     */
    class MockImmutableLookupEvidenceRunner final : public MockOrchestratedDecodeRunner
    {
    public:
        /** @brief Mark the actual post-warmup callback before the measured reset. */
        void beginMeasuredObservations() { measured_ = true; }
        /** @param max_tokens Original request's remaining benchmark token budget. */
        void setDecodeStepTokenBudget(int max_tokens) override
        {
            MockOrchestratedDecodeRunner::setDecodeStepTokenBudget(max_tokens);
            remaining_ = max_tokens;
        }
        /** @return Original mock output, with passive observations on terminal completion only. */
        DecodeStepOutput decodeStepForBenchmark() override
        {
            auto output = MockOrchestratedDecodeRunner::decodeStepForBenchmark();
            if (remaining_ <= 0 || output.tokens.size() != static_cast<std::size_t>(remaining_))
                return output;
            const std::uint64_t rows = measured_ ? 2 : 101;
            RetainedStorageCounters counters{
                .requests=1, .ids=rows, .idBytes=rows*sizeof(std::uint64_t),
                .nativeBytes=rows*90, .metadataBytes=32,
                .acknowledgementBytes=8, .terminalBytes=24};
            counters.adaptiveBatches=1;
            counters.sourceRows=rows;
            auto observation=RetainedStorageTerminalObservation::between(
                ++generation_, HostImmutableRowMode::AdaptiveFullRAM, {}, counters);
            observation.transport=RetainedStorageTransport::PooledSubordinate;
            source_.publish(observation,"ROCm:0");
            PerfStatsCollector::addCounter("immutable_lookup","adaptive_cache_hit_rows",
                static_cast<double>(rows),"generation_terminal","ROCm:0",
                {{"storage","vram"},{"transport","pooled_subordinate"},
                 {"authority","terminal_device_generation_control"},{"request","0"}});
            // Preserve submission units; these are not cache hits or wire bytes.
            PerfStatsCollector::addCounter("ngram_lookup","retained_remote_native_enqueues",
                measured_ ? 1.0 : 101.0,"hosted_transaction","ROCm:0",{{"policy","retained_hosted"}});
            return output;
        }
    private:
        RetainedStoragePerfStats source_; ///< Original freshness guard survives collector reset.
        std::uint64_t generation_=0;
        int remaining_=0;
        bool measured_=false;
    };

    class MockPerfStatsMaintenanceRunner : public MockOrchestratedDecodeRunner
    {
    public:
        bool maybeApplyDecodeBoundaryMaintenance(
            uint64_t committed_tokens) override
        {
            maintenance_tokens_ += committed_tokens;
            ++maintenance_calls_;
            PerfStatsCollector::addCounter(
                "moe_rebalance",
                "measured_decode_maintenance_marker",
                1.0,
                "decode",
                "cpu");
            return true;
        }

        void drainCompletedDecodeBoundaryMaintenanceDiagnostics() override
        {
            ++drain_calls_;
            PerfStatsCollector::addCounter(
                "moe_rebalance",
                "epilogue_drain_marker",
                1.0,
                "decode",
                "cpu");
        }

        int maintenanceCalls() const { return maintenance_calls_; }
        uint64_t maintenanceTokens() const { return maintenance_tokens_; }
        int drainCalls() const { return drain_calls_; }

    private:
        int maintenance_calls_ = 0;
        uint64_t maintenance_tokens_ = 0u;
        int drain_calls_ = 0;
    };

    /** Runtime owner whose typed totals deliberately disagree with telemetry. */
    class MockTypedOptimizationStatusRunner final
        : public MockOrchestratedDecodeRunner
    {
    public:
        bool maybeApplyDecodeBoundaryMaintenance(
            uint64_t committed_tokens) override
        {
            if (!MockOrchestratedDecodeRunner::
                    maybeApplyDecodeBoundaryMaintenance(committed_tokens))
            {
                return false;
            }
            ++status_.published_movement_waves;
            ++status_.completed_movement.transactions;
            status_.completed_movement.commands += 2u;
            status_.completed_movement.physical_bytes += 64u;
            ++status_.completed_movement.promotions;
            ++status_.completed_movement.demotions;

            /* If BenchmarkRunner regresses to ledger authority, this inflated
             * value makes the focused assertion fail unambiguously. */
            PerfStatsCollector::addCounter(
                "moe_overlay_controller",
                "dynamic_movement_transactions",
                100.0,
                "maintenance",
                "cpu");
            return true;
        }

        uint64_t moeRuntimeMovementEpoch() const override
        {
            return status_.published_movement_waves;
        }

        MoEOptimizationStatus moeOptimizationStatus() const override
        {
            return status_;
        }

    private:
        MoEOptimizationStatus status_{
            .authority = MoEOptimizationAuthority::Host,
            .state = MoEOptimizationLifecycleState::Active,
        };
    };

    class MockBatchedOrchestratedDecodeRunner : public MockCPUInferenceRunner
    {
    public:
        bool supportsDecodeStep() const override { return true; }

        bool supportsPrefillBatchForBenchmark(int request_batch) const override
        {
            return request_batch > 1 && request_batch <= max_request_batch_;
        }

        bool prefillBatchForBenchmark(
            const std::vector<std::vector<int>> &token_batches) override
        {
            prefills_owned_sampling_ = prefills_owned_sampling_ && sampling_params_set_;
            ++batch_prefill_calls_;
            last_prefill_batch_ = static_cast<int>(token_batches.size());
            return !token_batches.empty();
        }

        bool supportsDecodeStepBatchForBenchmark(int request_batch) const override
        {
            return request_batch > 1 && request_batch <= max_request_batch_;
        }

        void setDecodeSamplingParams(const SamplingParams &params) override
        {
            sampling_params_set_ = true;
            last_sampling_params_ = params;
        }

        void setDecodeStepTokenBudget(int max_tokens) override
        {
            decode_step_budget_ = max_tokens;
        }

        DecodeStepOutput decodeStepForBenchmark() override
        {
            ++single_decode_step_calls_;
            return DecodeStepOutput{{}, false, "single-request decode should not be used"};
        }

        DecodeBatchStepOutput decodeBatchStepForBenchmark(int request_batch) override
        {
            ++batch_decode_step_calls_;
            last_request_batch_ = request_batch;
            emitted_by_request_.resize(static_cast<size_t>(request_batch), 0);

            const int per_request_emit =
                decode_step_budget_ > 0 ? std::min(decode_step_budget_, 1) : 1;

            DecodeBatchStepOutput output;
            output.tokens_by_request.resize(static_cast<size_t>(request_batch));
            output.is_complete_by_request.assign(static_cast<size_t>(request_batch), false);

            for (int request = 0; request < request_batch; ++request)
            {
                const size_t request_index = static_cast<size_t>(request);
                for (int i = 0; i < per_request_emit; ++i)
                {
                    output.tokens_by_request[request_index].push_back(
                        100 + request * 10 + emitted_by_request_[request_index]);
                    ++emitted_by_request_[request_index];
                }
            }

            for (const auto &request_tokens : output.tokens_by_request)
                decoded_tokens_returned_ += request_tokens.size();

            return output;
        }

        bool maybeApplyDecodeBoundaryMaintenance(
            uint64_t committed_tokens) override
        {
            maintenance_tokens_ += committed_tokens;
            ++maintenance_calls_;
            return true;
        }

        void clear_cache() override
        {
            MockCPUInferenceRunner::clear_cache();
            std::fill(emitted_by_request_.begin(), emitted_by_request_.end(), 0);
        }

        int singleDecodeStepCalls() const { return single_decode_step_calls_; }
        int batchPrefillCalls() const { return batch_prefill_calls_; }
        int batchDecodeStepCalls() const { return batch_decode_step_calls_; }
        int maintenanceCalls() const { return maintenance_calls_; }
        uint64_t maintenanceTokens() const { return maintenance_tokens_; }
        uint64_t decodedTokensReturned() const
        {
            return decoded_tokens_returned_;
        }
        int lastPrefillBatch() const { return last_prefill_batch_; }
        int lastRequestBatch() const { return last_request_batch_; }
        bool samplingParamsSet() const { return sampling_params_set_; }
        const SamplingParams &lastSamplingParams() const { return last_sampling_params_; }
        /** @return Whether every batched prefill saw its sampling policy. */
        bool prefillsOwnedSampling() const { return prefills_owned_sampling_; }

    private:
        static constexpr int max_request_batch_ = 8;
        bool prefills_owned_sampling_ = true;
        int decode_step_budget_ = 0;
        int batch_prefill_calls_ = 0;
        int single_decode_step_calls_ = 0;
        int batch_decode_step_calls_ = 0;
        int maintenance_calls_ = 0;
        uint64_t maintenance_tokens_ = 0u;
        uint64_t decoded_tokens_returned_ = 0u;
        int last_prefill_batch_ = 0;
        int last_request_batch_ = 0;
        std::vector<int> emitted_by_request_;
        bool sampling_params_set_ = false;
        SamplingParams last_sampling_params_;
    };

    class MockBatchPrefillOnlyRunner : public MockOrchestratedDecodeRunner
    {
    public:
        bool supportsPrefillBatchForBenchmark(int request_batch) const override
        {
            return request_batch > 1 && request_batch <= max_request_batch_;
        }

        bool prefillBatchForBenchmark(
            const std::vector<std::vector<int>> &token_batches) override
        {
            ++batch_prefill_calls_;
            last_prefill_batch_ = static_cast<int>(token_batches.size());
            return !token_batches.empty();
        }

        int batchPrefillCalls() const { return batch_prefill_calls_; }
        int lastPrefillBatch() const { return last_prefill_batch_; }

    private:
        static constexpr int max_request_batch_ = 8;
        int batch_prefill_calls_ = 0;
        int last_prefill_batch_ = 0;
    };

    class MockMeasuredMTPStatsRunner : public MockOrchestratedDecodeRunner
    {
    public:
        PrefixRuntimeStateSnapshot prefixStateProbe(
            const PrefixProbeCapturePolicy &capture_policy = PrefixProbeCapturePolicy::fromEnvironment()) const override
        {
            ++probe_count_;
            PrefixRuntimeStateSnapshot snapshot;
            snapshot.initialized = true;
            snapshot.architecture = "mock_cpu";
            snapshot.execution_path = "graph";
            snapshot.primary_device = DeviceId::cpu();
            snapshot.mtp_config_enabled = true;
            snapshot.mtp_current_depth = static_cast<int>(probe_count_);
            snapshot.mtp_min_depth = 1;
            snapshot.mtp_max_depth = 3;

            /*
             * Use non-identical per-request counters so the test below proves
             * benchmark reporting is an aggregate over the measured iterations,
             * not a final live snapshot.
             */
            snapshot.mtp_draft_steps = probe_count_ * 20;
            snapshot.mtp_accepted_tokens = probe_count_ * 10;
            snapshot.mtp_rejected_tokens = probe_count_;
            snapshot.mtp_rollbacks = probe_count_ * 2;
            snapshot.mtp_bypasses = probe_count_ % 2;
            snapshot.mtp_verifier_runs = probe_count_ * 3;
            snapshot.mtp_verifier_token_count = probe_count_ * 4;
            snapshot.mtp_stochastic_accept_tests = probe_count_ * 5;
            snapshot.mtp_stochastic_accepts = probe_count_ * 4;
            snapshot.mtp_stochastic_residual_samples = probe_count_;
            snapshot.mtp_stochastic_terminal_samples = probe_count_ * 2;
            snapshot.mtp_transaction_commits = probe_count_;
            snapshot.mtp_transaction_rollbacks = probe_count_ + 1;
            snapshot.mtp_transaction_validation_failures = probe_count_ + 2;
            snapshot.mtp_unsafe_verifier_state_rejections = probe_count_ + 3;
            snapshot.mtp_depth_policy_windows = probe_count_ * 6;
            snapshot.mtp_depth_policy_updates = probe_count_;
            snapshot.mtp_depth_policy_promotions = probe_count_ + 4;
            snapshot.mtp_depth_policy_demotions = probe_count_ + 5;
            snapshot.mtp_depth_policy_observe_recommendations = probe_count_ + 6;

            snapshot.mtp_request.enabled = true;
            snapshot.mtp_request.verify_mode = "speculative-sampling";
            snapshot.mtp_request.stochastic_verify = true;
            snapshot.mtp_request.adaptive_depth_enabled = true;
            snapshot.mtp_request.depth_policy_mode = "dynamic";
            snapshot.mtp_request.current_depth = snapshot.mtp_current_depth;
            snapshot.mtp_request.min_depth = snapshot.mtp_min_depth;
            snapshot.mtp_request.max_depth = snapshot.mtp_max_depth;
            snapshot.mtp_request.depth_policy_updates = snapshot.mtp_depth_policy_updates;
            snapshot.mtp_request.last_depth_policy_reason =
                "probe_" + std::to_string(probe_count_);
            snapshot.mtp_request.draft_steps = snapshot.mtp_draft_steps;
            snapshot.mtp_request.accepted_tokens = snapshot.mtp_accepted_tokens;
            snapshot.mtp_request.rejected_tokens = snapshot.mtp_rejected_tokens;
            snapshot.mtp_request.rollbacks = snapshot.mtp_rollbacks;
            snapshot.mtp_request.acceptance_rate =
                static_cast<double>(snapshot.mtp_accepted_tokens) /
                static_cast<double>(snapshot.mtp_draft_steps);
            snapshot.mtp_request.stochastic_accept_tests =
                snapshot.mtp_stochastic_accept_tests;
            snapshot.mtp_request.stochastic_accepts = snapshot.mtp_stochastic_accepts;
            snapshot.mtp_request.stochastic_residual_samples =
                snapshot.mtp_stochastic_residual_samples;
            snapshot.mtp_request.stochastic_terminal_samples =
                snapshot.mtp_stochastic_terminal_samples;
            snapshot.mtp_request.stochastic_acceptance_rate =
                static_cast<double>(snapshot.mtp_stochastic_accepts) /
                static_cast<double>(snapshot.mtp_stochastic_accept_tests);
            return snapshot;
        }

        int probeCount() const { return static_cast<int>(probe_count_); }

    private:
        mutable uint64_t probe_count_ = 0;
    };

    /**
     * @brief Helper to create a MockTokenizer with standard expectations.
     *
     * Encodes any prompt to a short token sequence and marks token 99 as stop.
     */
    std::shared_ptr<MockTokenizer> createMockTokenizer()
    {
        auto tok = std::make_shared<MockTokenizer>();

        // encode() returns a short token sequence
        ON_CALL(*tok, encode(_, _, _))
            .WillByDefault(Return(std::vector<int>{1, 2, 3, 4, 5}));

        // decode_token() returns a placeholder string
        ON_CALL(*tok, decode_token(_))
            .WillByDefault(Return(std::string("x")));

        // Stop token detection: token 99 is stop, everything else is not
        ON_CALL(*tok, is_stop_token(_))
            .WillByDefault(Return(false));
        ON_CALL(*tok, is_stop_token(99))
            .WillByDefault(Return(true));
        ON_CALL(*tok, stop_tokens())
            .WillByDefault(Return(std::vector<int>{99}));

        ON_CALL(*tok, vocab_size())
            .WillByDefault(Return(100));

        return tok;
    }

    class ScopedGpuGraphsSetting
    {
    public:
        explicit ScopedGpuGraphsSetting(bool enabled)
            : previous_(mutableDebugEnv().execution.gpu_graphs)
        {
            mutableDebugEnv().execution.gpu_graphs = enabled;
        }

        ~ScopedGpuGraphsSetting()
        {
            mutableDebugEnv().execution.gpu_graphs = previous_;
        }

    private:
        bool previous_ = false;
    };

    class ScopedPrefillGraphRequiredSetting
    {
    public:
        explicit ScopedPrefillGraphRequiredSetting(bool required)
            : previous_(mutableDebugEnv().execution.prefill_graph_required)
        {
            mutableDebugEnv().execution.prefill_graph_required = required;
        }

        ~ScopedPrefillGraphRequiredSetting()
        {
            mutableDebugEnv().execution.prefill_graph_required = previous_;
        }

    private:
        bool previous_ = false;
    };

    std::filesystem::path uniqueBenchmarkPromptPath()
    {
        static std::atomic<uint64_t> sequence{0};
        return std::filesystem::temp_directory_path() /
               ("llaminar_benchmark_prompt_" +
                std::to_string(sequence.fetch_add(1, std::memory_order_relaxed)) +
                ".txt");
    }

    /**
     * @brief RAII owner for one exact-byte benchmark prompt fixture.
     */
    class ScopedBenchmarkPromptFile
    {
    public:
        explicit ScopedBenchmarkPromptFile(const std::string &bytes)
            : path_(uniqueBenchmarkPromptPath())
        {
            std::ofstream output(path_, std::ios::binary | std::ios::trunc);
            if (!output)
                throw std::runtime_error("unable to create benchmark prompt fixture");
            output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            if (!output)
                throw std::runtime_error("unable to write benchmark prompt fixture");
        }

        ~ScopedBenchmarkPromptFile()
        {
            std::error_code error;
            std::filesystem::remove(path_, error);
        }

        const std::filesystem::path &path() const noexcept { return path_; }

    private:
        std::filesystem::path path_;
    };

} // namespace

// =============================================================================
// Tests
// =============================================================================

TEST(Test__BenchmarkRunnerCPU, ResolvesInlinePromptWithoutLegacySentinelSubstitution)
{
    OrchestrationConfig config;
    config.prompt = "Hello, my name is";

    const auto resolved = resolveBenchmarkPrompt(config);

    EXPECT_EQ(resolved.source, BenchmarkPromptSource::Inline);
    EXPECT_EQ(resolved.text, "Hello, my name is");
    EXPECT_TRUE(resolved.file_path.empty());
    EXPECT_EQ(resolved.sha256.size(), 64u);
}

TEST(Test__BenchmarkRunnerCPU, ResolvesPromptFileAsExactBytes)
{
    const std::string exact_prompt = "First line\nSecond line\n";
    ScopedBenchmarkPromptFile prompt_file(exact_prompt);

    OrchestrationConfig file_config;
    file_config.benchmark_prompt_file_path = prompt_file.path().string();
    const auto from_file = resolveBenchmarkPrompt(file_config);

    OrchestrationConfig inline_config;
    inline_config.prompt = exact_prompt;
    const auto from_inline = resolveBenchmarkPrompt(inline_config);

    EXPECT_EQ(from_file.source, BenchmarkPromptSource::File);
    EXPECT_EQ(from_file.text, exact_prompt);
    EXPECT_EQ(from_file.file_path, prompt_file.path().string());
    EXPECT_EQ(from_file.sha256, from_inline.sha256)
        << "Equal prompt bytes must have one source-independent benchmark identity";
}

TEST(Test__BenchmarkRunnerCPU, RejectsAmbiguousOrInvalidPromptFiles)
{
    OrchestrationConfig ambiguous;
    ambiguous.prompt = "inline";
    ambiguous.benchmark_prompt_file_path = "/tmp/prompt.txt";
    EXPECT_THROW((void)resolveBenchmarkPrompt(ambiguous), std::invalid_argument);

    ScopedBenchmarkPromptFile empty_file("");
    OrchestrationConfig empty;
    empty.benchmark_prompt_file_path = empty_file.path().string();
    EXPECT_THROW((void)resolveBenchmarkPrompt(empty), std::invalid_argument);

    OrchestrationConfig missing;
    missing.benchmark_prompt_file_path = uniqueBenchmarkPromptPath().string();
    EXPECT_THROW((void)resolveBenchmarkPrompt(missing), std::runtime_error);
}

TEST(Test__BenchmarkRunnerCPU,
     PreparingRunnerCannotLeakSubsystemWorkIntoBenchmark)
{
    {
        ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
        ScopedEnv warmups(
            "LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "0");
        mutableDebugEnv().runtime_debug.reload();

        auto runner =
            std::make_shared<MockInferenceReadinessRunner>(
                InferenceReadinessState::Preparing);
        BenchmarkRunner benchmark(runner, createMockTokenizer());

        OrchestrationConfig config;
        config.prompt = "Hello world";
        config.n_predict = 0;

        const BenchmarkResult result = benchmark.run(config);

        EXPECT_FALSE(result.success);
        EXPECT_NE(
            result.failure_reason.find("not ready"),
            std::string::npos)
            << result.failure_reason;
        EXPECT_EQ(runner->forwardCount(), 0)
            << "BenchmarkRunner must never drive preparation workloads";
    }
    mutableDebugEnv().runtime_debug.reload();
}

TEST(Test__BenchmarkRunnerCPU,
     FailedProductionPreparationCannotFallThroughIntoMeasurement)
{
    {
        ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
        ScopedEnv warmups(
            "LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "0");
        mutableDebugEnv().runtime_debug.reload();

        auto runner = std::make_shared<MockInferenceReadinessRunner>(
            InferenceReadinessState::Failed,
            "injected preparation failure");
        BenchmarkRunner benchmark(runner, createMockTokenizer());

        OrchestrationConfig config;
        config.prompt = "Hello world";
        config.n_predict = 0;

        const BenchmarkResult result = benchmark.run(config);

        EXPECT_FALSE(result.success);
        EXPECT_NE(
            result.failure_reason.find("injected preparation failure"),
            std::string::npos)
            << result.failure_reason;
        EXPECT_EQ(runner->forwardCount(), 0)
            << "A failed readiness contract must abort before timed inference";
    }
    mutableDebugEnv().runtime_debug.reload();
}

/**
 * @brief Verify that CPU benchmark does NOT enable skip-logits-gather.
 *
 * Regression test: BenchmarkRunner previously unconditionally called
 * setSkipLogitsGatherDecode(true), which broke CPU benchmarks because
 * CPU has no GPU-side argmax and logits must be gathered to host.
 */
TEST(Test__BenchmarkRunnerCPU, DoesNotSkipLogitsGatherOnCPU)
{
    auto runner = std::make_shared<MockCPUInferenceRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.temperature = 0.0f; // This low-level fixture deliberately measures argmax.
    config.prompt = "Hello world";
    config.n_predict = 3;

    auto result = bench.run(config);

    // The flag must have been set to false (not true) for CPU
    EXPECT_TRUE(runner->skipLogitsGatherDecodeWasCalled())
        << "BenchmarkRunner must call setSkipLogitsGatherDecode";
    EXPECT_FALSE(runner->skipLogitsGatherDecodeWasEnabled())
        << "CPU device must NOT enable skip-logits-gather (no GPU argmax available)";
    EXPECT_TRUE(runner->skipLogitsGatherPrefillWasCalled())
        << "BenchmarkRunner must configure prefill gather policy";
    EXPECT_FALSE(runner->skipLogitsGatherPrefillWasEnabled())
        << "CPU device must keep prefill logits visible to host-side CPU sampling";
}

/**
 * @brief A CPU runner with decode steps of its own gets no word about decode logits.
 *
 * "Do not skip" would make its greedy steps compute logits that nobody reads, and "skip"
 * would take them from its own sampler.
 */
TEST(Test__BenchmarkRunnerCPU, LeavesDecodeLogitsToARunnerThatSamplesItself)
{
    auto runner = std::make_shared<MockOrchestratedDecodeRunner>();
    ASSERT_TRUE(runner->primaryDeviceId().is_cpu());
    BenchmarkRunner bench(runner, createMockTokenizer());
    OrchestrationConfig config;
    config.temperature = 0.0f;
    config.prompt = "Hello world";
    config.n_predict = 3;
    (void)bench.run(config);
    EXPECT_GT(runner->decodeStepCalls(), 0);
    EXPECT_FALSE(runner->skipLogitsGatherDecodeWasCalled());
}

/**
 * @brief Verify that GPU benchmark DOES enable skip-logits-gather.
 *
 * Ensures the GPU optimization path is preserved.
 */
TEST(Test__BenchmarkRunnerCPU, EnablesSkipLogitsGatherOnGPU)
{
    auto runner = std::make_shared<MockGPUInferenceRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.temperature = 0.0f; // Explicit greedy probe, not production sampled decode.
    config.prompt = "Hello world";
    config.n_predict = 3;

    auto result = bench.run(config);

    // GPU runner should have skip-logits-gather enabled
    EXPECT_TRUE(runner->skipLogitsGatherDecodeWasEnabled())
        << "GPU device must enable skip-logits-gather for performance";
    EXPECT_TRUE(runner->skipLogitsGatherPrefillWasEnabled())
        << "GPU device must skip prefill logits gather when benchmark sampling stays device-side";
    EXPECT_GT(runner->stopPolicyPublicationCount(), 0)
        << "Every GPU benchmark request must publish its fixed-length stop policy before prefill";
    EXPECT_TRUE(runner->configuredStopTokens().empty())
        << "A fixed-token throughput benchmark must disable stop tokens on the device as well as in the host decode loop";
}

/**
 * @brief GPU prefill timing must include the complete asynchronous transaction.
 *
 * The mock returns immediately from forward() and models the durable event wait
 * with a short delay. MTP is enabled so this contract includes shifted sidecar
 * KV population, not merely the earlier main graph output. A regression that
 * stops the clock at graph submission either omits the wait entirely or reports
 * less than the injected latency.
 */
TEST(Test__BenchmarkRunnerCPU, GPUPrefillTimingWaitsForDurableTerminalEvent)
{
    auto runner = std::make_shared<MockGPUInferenceRunner>();
    runner->setCompletionDelay(std::chrono::milliseconds(5));
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 0;
    config.mtp.enabled = true;

    const auto result = bench.run(config);

    EXPECT_TRUE(result.success) << result.failure_reason;
    EXPECT_TRUE(runner->completionOrderValid());
    EXPECT_GT(runner->completionWaitCount(), 0);
    EXPECT_GE(result.prefill_time_ms, 4.0)
        << "GPU prefill timing stopped before the terminal event wait completed";
}

/**
 * @brief Verify CPU decode uses host-side argmax and succeeds.
 *
 * Regression test: BenchmarkRunner previously treated sampleGreedyOnDevice() == -1
 * as a hard error for CPU. CPU decode should instead use logits() + CPU argmax.
 */
TEST(Test__BenchmarkRunnerCPU, CPUDecodeSucceedsWithHostArgmax)
{
    auto runner = std::make_shared<MockCPUInferenceRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.temperature = 0.0f;
    config.prompt = "Hello world";
    config.n_predict = 5;

    auto result = bench.run(config);

    // Benchmark must succeed — CPU decode via host argmax should work
    EXPECT_TRUE(result.success)
        << "CPU benchmark must succeed using host-side argmax";
    EXPECT_TRUE(result.decode_success)
        << "CPU decode phase must succeed";
    EXPECT_EQ(result.decode_tokens, 5)
        << "All requested decode tokens should be generated";
}

/**
 * @brief Verify GPU decode succeeds via sampleGreedyOnDevice().
 */
TEST(Test__BenchmarkRunnerCPU, GPUDecodeSucceedsWithDeviceArgmax)
{
    auto runner = std::make_shared<MockGPUInferenceRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.temperature = 0.0f;
    config.prompt = "Hello world";
    config.n_predict = 5;

    auto result = bench.run(config);

    EXPECT_TRUE(result.success)
        << "GPU benchmark must succeed using device-side argmax";
    EXPECT_TRUE(result.decode_success)
        << "GPU decode phase must succeed";
}

TEST(Test__BenchmarkRunnerCPU, RequiredPrefillGraphCaptureFailsWhenProbeNeverCaptures)
{
    ScopedGpuGraphsSetting force_gpu_graphs(true);
    ScopedPrefillGraphRequiredSetting require_prefill_graph(true);
    auto runner = std::make_shared<MockGPUInferenceRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 0;

    auto result = bench.run(config);

    EXPECT_FALSE(result.success);
    EXPECT_NE(result.failure_reason.find("required prefill graph capture/replay was not observed"),
              std::string::npos);
}

TEST(Test__BenchmarkRunnerCPU, RequiredPrefillGraphCaptureAcceptsCapturedProbe)
{
    ScopedGpuGraphsSetting force_gpu_graphs(true);
    ScopedPrefillGraphRequiredSetting require_prefill_graph(true);
    auto runner = std::make_shared<MockGPUInferenceRunner>();
    PrefixRuntimeStateSnapshot snapshot;
    PrefillGraphRuntimeProbe graph;
    graph.phase = "ready";
    graph.capture_phase = "capture";
    graph.capture_count = 1;
    graph.node_count = 42;
    graph.domain_id = "mock_tp";
    snapshot.prefill_graphs.push_back(graph);
    runner->setPrefixRuntimeState(snapshot);
    runner->setAdvancePrefillGraphOnForward(true);

    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 0;

    auto result = bench.run(config);

    EXPECT_TRUE(result.success) << result.failure_reason;
    ASSERT_EQ(result.prefix_state.prefill_graphs.size(), 1u);
    EXPECT_EQ(result.prefix_state.prefill_graphs[0].capture_count, 1u);
    EXPECT_EQ(result.prefix_state.prefill_graphs[0].domain_id, "mock_tp");
}

/**
 * @brief Repeated throughput samples must execute prefill despite prefix reuse.
 *
 * Request reset intentionally preserves the production prefix archive. An
 * identical warmup prompt can therefore satisfy the measured request without
 * submitting its retained prefill graph unless benchmark mode also invokes
 * the explicit archive-purge boundary before each full-prefill sample.
 */
TEST(
    Test__BenchmarkRunnerCPU,
    FullPrefillSamplesPurgeReusablePrefixArchiveOutsideMeasurement)
{
    {
        ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
        ScopedEnv warmups(
            "LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "1");
        mutableDebugEnv().runtime_debug.reload();
        ScopedGpuGraphsSetting force_gpu_graphs(true);
        ScopedPrefillGraphRequiredSetting require_prefill_graph(true);

        auto runner = std::make_shared<MockGPUInferenceRunner>();
        PrefixRuntimeStateSnapshot snapshot;
        PrefillGraphRuntimeProbe graph;
        graph.phase = "ready";
        graph.capture_phase = "capture";
        graph.capture_count = 1;
        graph.node_count = 42;
        graph.domain_id = "persistent_prefix_regression";
        snapshot.prefill_graphs.push_back(graph);
        runner->setPrefixRuntimeState(snapshot);
        runner->setAdvancePrefillGraphOnForward(true);
        runner->setEmulatePersistentPrefixArchive(true);

        BenchmarkRunner bench(runner, createMockTokenizer());
        OrchestrationConfig config;
        config.prompt = "Hello world";
        config.n_predict = 0;

        const auto result = bench.run(config);
        ASSERT_TRUE(result.success) << result.failure_reason;
        EXPECT_EQ(runner->prefillForwardCount(), 3)
            << "One graph-readiness replay, one ordinary warmup, and one measured "
               "prefill are required";
        EXPECT_GE(runner->prefixPurgeCount(), 3)
            << "Graph preparation, warmup, and measurement must each begin with "
               "an empty reusable archive";
        ASSERT_EQ(result.prefix_state.prefill_graphs.size(), 1u);
        EXPECT_EQ(result.prefix_state.prefill_graphs[0].replay_count, 3u)
            << "Every full-prefill submission must replay the retained graph";
    }
    mutableDebugEnv().runtime_debug.reload();
}

TEST(
    Test__BenchmarkRunnerCPU,
    PrefillGraphPreparationStopsAtFirstReplayReadyState)
{
    {
        ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
        ScopedEnv warmups(
            "LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "0");
        mutableDebugEnv().runtime_debug.reload();
        ScopedGpuGraphsSetting force_gpu_graphs(true);
        ScopedPrefillGraphRequiredSetting require_prefill_graph(true);

        auto runner = std::make_shared<MockGPUInferenceRunner>();
        PrefixRuntimeStateSnapshot snapshot;
        PrefillGraphRuntimeProbe graph;
        graph.phase = "ready";
        graph.capture_phase = "capture";
        graph.capture_count = 1;
        graph.node_count = 42;
        graph.domain_id = "state_driven";
        snapshot.prefill_graphs.push_back(graph);
        runner->setPrefixRuntimeState(snapshot);
        runner->setAdvancePrefillGraphOnForward(true);

        BenchmarkRunner bench(runner, createMockTokenizer());
        OrchestrationConfig config;
        config.prompt = "Hello world";
        config.n_predict = 0;

        const auto result = bench.run(config);
        EXPECT_TRUE(result.success) << result.failure_reason;
        EXPECT_EQ(runner->prefillForwardCount(), 2)
            << "One preparation replay plus one measured replay is sufficient; "
               "fixed repeated full-prompt warmups are forbidden.";
    }
    mutableDebugEnv().runtime_debug.reload();
}

TEST(
    Test__BenchmarkRunnerCPU,
    RequiredPrefillGraphCaptureRejectsStaleColdReplayObservation)
{
    ScopedGpuGraphsSetting force_gpu_graphs(true);
    ScopedPrefillGraphRequiredSetting require_prefill_graph(true);
    auto runner = std::make_shared<MockGPUInferenceRunner>();
    PrefixRuntimeStateSnapshot snapshot;
    PrefillGraphRuntimeProbe graph;
    graph.phase = "cold";
    graph.capture_phase = "replay";
    graph.capture_count = 1;
    graph.replay_count = 4;
    graph.node_count = 42;
    graph.domain_id = "stale_domain";
    snapshot.prefill_graphs.push_back(graph);
    runner->setPrefixRuntimeState(snapshot);

    BenchmarkRunner bench(runner, createMockTokenizer());
    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 0;

    const auto result = bench.run(config);
    EXPECT_FALSE(result.success);
    EXPECT_NE(
        result.failure_reason.find(
            "required prefill graph capture/replay was not observed"),
        std::string::npos)
        << result.failure_reason;
}

TEST(
    Test__BenchmarkRunnerCPU,
    RequiredPrefillGraphReplayIgnoresInactiveColdCacheEntries)
{
    ScopedGpuGraphsSetting force_gpu_graphs(true);
    ScopedPrefillGraphRequiredSetting require_prefill_graph(true);
    auto runner = std::make_shared<MockGPUInferenceRunner>();
    PrefixRuntimeStateSnapshot snapshot;

    PrefillGraphRuntimeProbe active;
    active.phase = "ready";
    active.capture_phase = "capture";
    active.capture_count = 1;
    active.node_count = 42;
    active.domain_id = "active_domain";
    active.participant_id = 0;
    active.bucket_seq_len = 512;
    snapshot.prefill_graphs.push_back(active);

    PrefillGraphRuntimeProbe inactive;
    inactive.phase = "cold";
    inactive.capture_phase = "unknown";
    inactive.domain_id = "";
    inactive.bucket_seq_len = 256;
    snapshot.prefill_graphs.push_back(inactive);

    runner->setPrefixRuntimeState(snapshot);
    runner->setAdvancePrefillGraphOnForward(true);

    BenchmarkRunner bench(runner, createMockTokenizer());
    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 0;

    const auto result = bench.run(config);
    EXPECT_TRUE(result.success) << result.failure_reason;
    ASSERT_EQ(result.prefix_state.prefill_graphs.size(), 2u);
    EXPECT_GT(result.prefix_state.prefill_graphs[0].replay_count, 0);
    EXPECT_EQ(result.prefix_state.prefill_graphs[1].replay_count, 0);
    EXPECT_EQ(result.prefix_state.prefill_graphs[1].phase, "cold");
}

/**
 * @brief A padded active graph must not alias its full-width cache template.
 *
 * Padded prompts and eagerly materialized bucket templates legitimately share
 * domain, participant, chunk, and physical bucket coordinates. The real token
 * count is part of PrefillGraphCacheKey and must therefore participate in the
 * benchmark proof identity as well. Otherwise the first cold template can
 * hide a replay by the active one-token graph.
 */
TEST(
    Test__BenchmarkRunnerCPU,
    RequiredPrefillGraphReplayDistinguishesPaddedRealTokenCount)
{
    ScopedGpuGraphsSetting force_gpu_graphs(true);
    ScopedPrefillGraphRequiredSetting require_prefill_graph(true);
    auto runner = std::make_shared<MockGPUInferenceRunner>();
    PrefixRuntimeStateSnapshot snapshot;

    PrefillGraphRuntimeProbe full_bucket_template;
    full_bucket_template.phase = "cold";
    full_bucket_template.capture_phase = "materialized_without_launch";
    full_bucket_template.capture_count = 1;
    full_bucket_template.node_count = 43;
    full_bucket_template.domain_id = "padded_domain";
    full_bucket_template.participant_id = 0;
    full_bucket_template.chunk_index = 0;
    full_bucket_template.bucket_seq_len = 256;
    full_bucket_template.real_token_count = 256;
    snapshot.prefill_graphs.push_back(full_bucket_template);

    PrefillGraphRuntimeProbe active_padded_graph = full_bucket_template;
    active_padded_graph.phase = "ready";
    active_padded_graph.capture_phase = "replay";
    active_padded_graph.replay_count = 1;
    active_padded_graph.node_count = 42;
    active_padded_graph.real_token_count = 1;
    snapshot.prefill_graphs.push_back(active_padded_graph);

    runner->setPrefixRuntimeState(snapshot);
    runner->setAdvancePrefillGraphOnForward(true);

    BenchmarkRunner bench(runner, createMockTokenizer());
    OrchestrationConfig config;
    config.prompt = "Hello";
    config.n_predict = 0;

    const auto result = bench.run(config);
    EXPECT_TRUE(result.success) << result.failure_reason;
    ASSERT_EQ(result.prefix_state.prefill_graphs.size(), 2u);
    EXPECT_EQ(result.prefix_state.prefill_graphs[0].replay_count, 0);
    EXPECT_GT(result.prefix_state.prefill_graphs[1].replay_count, 1);
}

/**
 * @brief A measured prefill sample must never perform graph capture.
 *
 * State-driven preparation uses forward 1 to reach replay-ready, forward 2 is
 * the configured ordinary warmup, and forward 3 is the first measured sample.
 * The mock deliberately reports a new capture on that sample; accepting it
 * would mix setup work into the production replay speedometer.
 */
TEST(Test__BenchmarkRunnerCPU, RequiredPrefillGraphReplayRejectsMeasuredCapture)
{
    ScopedGpuGraphsSetting force_gpu_graphs(true);
    ScopedPrefillGraphRequiredSetting require_prefill_graph(true);
    auto runner = std::make_shared<MockGPUInferenceRunner>();
    PrefixRuntimeStateSnapshot snapshot;
    PrefillGraphRuntimeProbe graph;
    graph.phase = "ready";
    graph.capture_phase = "capture";
    graph.capture_count = 1;
    graph.node_count = 42;
    graph.domain_id = "mock_tp";
    graph.participant_id = 0;
    graph.bucket_seq_len = 2;
    snapshot.prefill_graphs.push_back(graph);
    runner->setPrefixRuntimeState(snapshot);
    runner->setAdvancePrefillGraphOnForward(true);
    runner->setCaptureOnForward(3);

    auto tokenizer = createMockTokenizer();
    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 0;

    const auto result = bench.run(config);

    EXPECT_FALSE(result.success);
    EXPECT_NE(
        result.failure_reason.find("captured during measurement"),
        std::string::npos)
        << result.failure_reason;
}

TEST(Test__BenchmarkRunnerCPU, GPUDecodeFailsHardWhenDeviceArgmaxFails)
{
    auto runner = std::make_shared<MockGPUInferenceRunner>();
    runner->setDeviceArgmaxAvailable(false);
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.temperature = 0.0f;
    config.prompt = "Hello world";
    config.n_predict = 5;

    auto result = bench.run(config);

    EXPECT_FALSE(result.success);
    EXPECT_FALSE(result.decode_success);
    EXPECT_NE(result.failure_reason.find("GPU device sampling failed"),
              std::string::npos);
    EXPECT_NE(result.failure_reason.find("host logits sampling is CPU-only"),
              std::string::npos);
}

TEST(Test__BenchmarkRunnerCPU, FailsBeforePrefillWhenPromptExceedsContext)
{
    auto runner = std::make_shared<MockCPUInferenceRunner>();
    auto tokenizer = createMockTokenizer();
    ON_CALL(*tokenizer, encode(_, _, _))
        .WillByDefault(Return(std::vector<int>{1, 2, 3, 4, 5, 6}));

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "This prompt intentionally does not fit";
    config.max_seq_len = 4;
    config.n_predict = 1;

    auto result = bench.run(config);

    EXPECT_FALSE(result.success);
    EXPECT_FALSE(result.prefill_success);
    EXPECT_EQ(result.prefill_tokens, 6);
    EXPECT_EQ(runner->forwardCount(), 0)
        << "BenchmarkRunner must reject an oversized prompt before prefill";
    EXPECT_NE(result.failure_reason.find("benchmark prompt has 6 tokens"), std::string::npos);
    EXPECT_NE(result.failure_reason.find("context length is 4"), std::string::npos);
}

TEST(Test__BenchmarkRunnerCPU, FailsBeforePrefillWhenPromptPlusDecodeExceedsContext)
{
    auto runner = std::make_shared<MockCPUInferenceRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Prompt fits, decode does not";
    config.max_seq_len = 8;
    config.n_predict = 4;

    auto result = bench.run(config);

    EXPECT_FALSE(result.success);
    EXPECT_FALSE(result.prefill_success);
    EXPECT_EQ(result.prefill_tokens, 5);
    EXPECT_EQ(runner->forwardCount(), 0)
        << "BenchmarkRunner must reject prompt+decode context overflow before prefill";
    EXPECT_NE(result.failure_reason.find("benchmark request needs 9 total tokens"), std::string::npos);
    EXPECT_NE(result.failure_reason.find("5 prompt + 4 decode"), std::string::npos);
    EXPECT_NE(result.failure_reason.find("context length is 8"), std::string::npos);
}

TEST(Test__BenchmarkRunnerCPU, UsesOrchestratedDecodeStepWhenAvailable)
{
    auto runner = std::make_shared<MockOrchestratedDecodeRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 3;
    config.mtp.enabled = true;
    // The runner must preserve the caller's sampling policy, not force greedy
    // sampling merely because grouped MTP decode is available.
    config.temperature = 0.37f;

    auto result = bench.run(config);

    ASSERT_TRUE(result.success);
    EXPECT_TRUE(result.decode_success);
    EXPECT_EQ(result.decode_tokens, 3);
    EXPECT_EQ(result.decode_after_prefill_tokens, 2)
        << "The first emitted token is sampled from terminal prefill logits";
    EXPECT_GT(result.decode_after_prefill_tokens_per_sec, 0.0);
    EXPECT_LT(
        result.decode_after_prefill_tokens_per_sec,
        result.decode_tokens_per_sec)
        << "Short-run headline throughput must remain distinguishable from "
           "post-prefill decode work";
    EXPECT_THAT(result.generated_token_ids, ::testing::ElementsAre(14, 10, 11))
        << "Benchmark JSON should report the final measured iteration, not warmup output";
    EXPECT_TRUE(runner->samplingParamsSet());
    EXPECT_EQ(runner->lastTemperature(), config.temperature);
    EXPECT_GT(runner->decodeStepCalls(), 0);
    EXPECT_GT(runner->maintenanceCalls(), 0);
    EXPECT_EQ(runner->maintenanceTokens(), runner->decodedTokensReturned())
        << "Every grouped decode transaction must retire exactly the logical "
           "tokens it returned, including warmup and measured iterations.";
    EXPECT_EQ(runner->sampleGreedyCalls(), 0)
        << "BenchmarkRunner must not bypass orchestration decodeStep when it is available";
    EXPECT_TRUE(runner->configuredStopTokens().empty())
        << "Orchestrated MTP must receive the same ignore-stop policy as the benchmark host loop";
}

/**
 * @brief Prove the deprecated unified profiler measures orchestrated MTP through PerfStats.
 *
 * MTP returns from the orchestrated decode-step branch before the legacy
 * token-by-token sampler loop.  This regression prevents the profiling
 * migration from silently reporting no host transaction timing for the
 * production MTP path.
 */
TEST(Test__BenchmarkRunnerCPU, DeprecatedProfilerRecordsOrchestratedDecodeStepPerfStats)
{
    ScopedEnv deprecated_profiling("LLAMINAR_PROFILING", "1");
    PerfStatsCollector::reset();

    auto runner = std::make_shared<MockOrchestratedDecodeRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 3;
    config.mtp.enabled = true;

    const auto result = bench.run(config);
    ASSERT_TRUE(result.success) << result.failure_reason;

    const auto records = PerfStatsCollector::snapshot({"decode_loop"});
    const auto has_record = [&records](const std::string &name)
    {
        return std::any_of(
            records.begin(),
            records.end(),
            [&name](const PerfStatRecord &record)
            {
                return record.domain == "decode_loop" &&
                       record.name == name &&
                       record.kind == PerfStatRecord::Kind::Timer &&
                       record.count > 0;
            });
    };

    EXPECT_TRUE(has_record("orchestrated_step"));
    EXPECT_TRUE(has_record("orchestrated_maintenance"));
    PerfStatsCollector::reset();
}

TEST(Test__BenchmarkRunnerCPU, PostWarmupCallbackSeesDecodeHistogramBeforePrefillCaptureClearsState)
{
    ScopedGpuGraphsSetting force_gpu_graph_warmup(true);
    auto runner = std::make_shared<MockBenchmarkEventOrderRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);
    bench.setPostWarmupCallback([runner]() {
        runner->recordCallback();
    });

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 3;
    config.mtp.enabled = true;

    auto result = bench.run(config);

    ASSERT_TRUE(result.success) << result.failure_reason;

    const auto &events = runner->events();
    const auto callback_it = std::find(events.begin(), events.end(), "callback");
    ASSERT_NE(callback_it, events.end()) << ::testing::PrintToString(events);

    const size_t callback_index = static_cast<size_t>(callback_it - events.begin());
    size_t last_decode_before_callback = events.size();
    size_t last_clear_before_callback = events.size();
    size_t prefill_count_before_callback = 0;

    for (size_t i = 0; i < callback_index; ++i)
    {
        if (events[i] == "decode")
            last_decode_before_callback = i;
        if (events[i] == "clear")
            last_clear_before_callback = i;
        if (events[i] == "prefill")
            ++prefill_count_before_callback;
    }

    ASSERT_NE(last_decode_before_callback, events.size())
        << "Warmup decode must run before the post-warmup callback: "
        << ::testing::PrintToString(events);
    ASSERT_NE(last_clear_before_callback, events.size())
        << "Benchmark should have reset state before warmup: "
        << ::testing::PrintToString(events);
    EXPECT_LT(last_clear_before_callback, last_decode_before_callback)
        << "Prefill graph warmup must not clear the decode histogram before rebalance: "
        << ::testing::PrintToString(events);
    EXPECT_GE(prefill_count_before_callback, 2u)
        << "State-driven graph preparation and the ordinary warmup prefill must "
           "both precede post-warmup rebalance."
        << ::testing::PrintToString(events);
}

/** @test Actual benchmark JSON retains only measured terminal windows, with collection still passive. */
TEST(Test__BenchmarkRunnerCPU, TerminalDepthWindowEvidenceSurvivesMeasuredSerializationAndDropsWarmup)
{
    ScopedTerminalEvidenceCollection collection(true);
    ScopedPrefillGraphRequiredSetting not_required(false);
    ASSERT_TRUE(PerfStatsCollector::isEnabled());
    EXPECT_FALSE(PerfStatsCollector::cpuStageTimingEnabled());
    EXPECT_FALSE(PerfStatsCollector::gpuStageEventTimingEnabled());
    auto runner = std::make_shared<MockTerminalWindowEvidenceRunner>();
    BenchmarkRunner benchmark(runner, createMockTokenizer());
    benchmark.setPostWarmupCallback([&]()
    {
        // This genuine warmup/setup record must be removed by BenchmarkRunner's
        // existing measured reset, not hidden by an artificial test reset.
        PerfStatsCollector::addCounter("mtp", "device_generation_terminal_depth_policy_state", 1.0,
            "decode", "ROCm:0", terminalWindowFixtureTags("post_warmup"));
        runner->beginMeasuredObservations();
    });
    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 3;
    config.mtp.enabled = true;
    const auto result = benchmark.run(config);
    ASSERT_TRUE(result.success) << result.failure_reason;
    const auto document = nlohmann::json::parse(benchmarkResultToJsonString(result, &config));
    const auto &stats = document.at("perf_stats");
    EXPECT_TRUE(stats.at("enabled").get<bool>());
    const auto &filters = stats.at("filters");
    EXPECT_NE(std::find(filters.begin(), filters.end(), "mtp.device_generation_terminal_depth_policy_state"), filters.end());
    EXPECT_EQ(std::find(filters.begin(), filters.end(), "mtp"), filters.end());
    std::size_t terminals = 0;
    for (const auto &row : stats.at("records"))
    {
        if (row.at("domain") != "mtp") continue;
        ++terminals;
        EXPECT_EQ(row.at("name"), "device_generation_terminal_depth_policy_state");
        EXPECT_EQ(row.at("kind"), "counter");
        EXPECT_EQ(row.at("phase"), "decode");
        EXPECT_EQ(row.at("device"), "ROCm:0");
        EXPECT_EQ(row.at("tags").get<PerfStatsCollector::Tags>(), terminalWindowFixtureTags("measured"));
        EXPECT_EQ(row.at("count").get<uint64_t>(), static_cast<uint64_t>(result.measurement_iterations));
        EXPECT_EQ(row.at("value").get<double>(), static_cast<double>(result.measurement_iterations));
    }
    EXPECT_EQ(terminals, 1u);
    const auto collected = PerfStatsCollector::snapshot({"mtp"});
    EXPECT_TRUE(std::any_of(collected.begin(), collected.end(), [](const auto &row)
    { return row.name == "unrelated_transaction_submission"; }))
        << "The unrelated record must be filtered by the real serializer, not absent from the fixture";
    for (const auto &row : collected)
        if (row.name == "device_generation_terminal_depth_policy_state")
            EXPECT_EQ(row.tags.at("observation"), "measured");
}

/** @test Adding an export family cannot turn disabled collection into inference instrumentation. */
TEST(Test__BenchmarkRunnerCPU, TerminalDepthWindowEvidenceRemainsOptIn)
{
    ScopedTerminalEvidenceCollection collection(false);
    ASSERT_FALSE(PerfStatsCollector::isEnabled());
    PerfStatsCollector::addCounter("mtp", "device_generation_terminal_depth_policy_state", 1.0,
        "decode", "ROCm:0", terminalWindowFixtureTags("disabled"));
    BenchmarkResult result;
    const auto document = nlohmann::json::parse(benchmarkResultToJsonString(result));
    EXPECT_FALSE(document.at("perf_stats").at("enabled").get<bool>());
    EXPECT_TRUE(document.at("perf_stats").at("records").empty());
    EXPECT_TRUE(PerfStatsCollector::snapshot().empty());
    EXPECT_FALSE(PerfStatsCollector::cpuStageTimingEnabled());
    EXPECT_FALSE(PerfStatsCollector::gpuStageEventTimingEnabled());
}

/** @test Actual source emitter and benchmark reset retain exact measured lookup counters and units. */
TEST(Test__BenchmarkRunnerCPU, ImmutableLookupEvidenceSurvivesMeasuredSerializationAndDropsWarmup)
{
    ScopedTerminalEvidenceCollection collection(true);
    ScopedPrefillGraphRequiredSetting not_required(false);
    auto runner=std::make_shared<MockImmutableLookupEvidenceRunner>();
    BenchmarkRunner benchmark(runner,createMockTokenizer());
    benchmark.setPostWarmupCallback([&] {
        PerfStatsCollector::addCounter("ngram_lookup","post_warmup_only",999.0,"warmup");
        runner->beginMeasuredObservations();
    });
    OrchestrationConfig config;
    config.prompt="Hello world";
    config.n_predict=3;
    config.mtp.enabled=true;
    const auto result=benchmark.run(config);
    ASSERT_TRUE(result.success)<<result.failure_reason;
    const auto doc=nlohmann::json::parse(benchmarkResultToJsonString(result,&config));
    const auto& stats=doc.at("perf_stats");
    std::size_t sourceRecords=0,gpuRecords=0,submissionRecords=0;
    for(const auto& row:stats.at("records")) {
        const auto domain=row.at("domain").get<std::string>();
        if(domain!="immutable_lookup" && domain!="ngram_lookup")continue;
        EXPECT_EQ(row.at("kind"),"counter");
        EXPECT_EQ(row.at("count").get<std::uint64_t>(),static_cast<std::uint64_t>(result.measurement_iterations));
        EXPECT_EQ(row.at("device"),"ROCm:0");
        const auto name=row.at("name").get<std::string>();
        if(domain=="ngram_lookup") {
            ++submissionRecords;
            EXPECT_EQ(name,"retained_remote_native_enqueues");
            EXPECT_EQ(row.at("phase"),"hosted_transaction");
            EXPECT_EQ(row.at("tags").at("policy"),"retained_hosted");
            EXPECT_EQ(row.at("value").get<double>(),result.measurement_iterations);
        } else if(row.at("tags").at("storage")=="vram") {
            ++gpuRecords;
            EXPECT_EQ(name,"adaptive_cache_hit_rows");
            EXPECT_EQ(row.at("tags").at("authority"),"terminal_device_generation_control");
            EXPECT_EQ(row.at("value").get<double>(),2.0*result.measurement_iterations);
        } else {
            ++sourceRecords;
            EXPECT_EQ(row.at("phase"),"generation_terminal");
            EXPECT_EQ(row.at("tags").at("storage"),"gpu_subordinate_full_ram");
            EXPECT_EQ(row.at("tags").at("transport"),"pooled_subordinate");
            if(name=="source_rows")EXPECT_EQ(row.at("value").get<double>(),2.0*result.measurement_iterations);
            if(name=="native_bytes")EXPECT_EQ(row.at("value").get<double>(),180.0*result.measurement_iterations);
            if(name=="ram_rows" || name=="ready_rows" || name=="waited_rows" || name.starts_with("cache_"))
                EXPECT_EQ(row.at("value").get<double>(),0.0);
        }
    }
    EXPECT_EQ(sourceRecords,19u);
    EXPECT_EQ(gpuRecords,1u);
    EXPECT_EQ(submissionRecords,1u);
    EXPECT_FALSE(PerfStatsCollector::cpuStageTimingEnabled());
    EXPECT_FALSE(PerfStatsCollector::gpuStageEventTimingEnabled());
}

/** @test Original admitted capacity survives once while unrelated preparation work resets. */
TEST(Test__BenchmarkRunnerCPU, ImmutableLookupSetupRetainsOnlyOriginalAdmittedOwners)
{
    ScopedTerminalEvidenceCollection collection(true);
    ScopedPrefillGraphRequiredSetting not_required(false);
    auto runner=std::make_shared<MockOrchestratedDecodeRunner>();
    BenchmarkRunner benchmark(runner,createMockTokenizer());
    const PerfStatsCollector::Tags original{
        {"world_rank","0"},{"role","gpu_cache"},{"admitted_slots","8"},
        {"payload_bytes","720"},{"metadata_bytes","304"},
        {"table_storage_bytes","1024"},{"lookup_staging_bytes","128"},
        {"backing","ram"}};
    benchmark.setPostWarmupCallback([&] {
        // This replay supplies an already validated immutable setup observation.
        // Owner/lease validation is exercised by the observation owner's tests.
        PerfStatsCollector::addCounter("immutable_lookup_setup","admitted_owner",1,
            "setup","CUDA:0",original);
        PerfStatsCollector::addCounter("immutable_lookup_setup","preparation_rows",777,
            "warmup","CUDA:0");
    });
    OrchestrationConfig config;
    config.prompt="Hello world";config.n_predict=3;config.mtp.enabled=true;
    const auto result=benchmark.run(config);
    ASSERT_TRUE(result.success)<<result.failure_reason;
    const auto doc=nlohmann::json::parse(benchmarkResultToJsonString(result,&config));
    std::size_t records=0;
    for(const auto& row:doc.at("perf_stats").at("records")) {
        if(row.at("domain")!="immutable_lookup_setup")continue;
        ++records;
        EXPECT_EQ(row.at("name"),"admitted_owner");
        EXPECT_EQ(row.at("phase"),"setup");
        EXPECT_EQ(row.at("device"),"CUDA:0");
        EXPECT_EQ(row.at("count"),1u);
        EXPECT_EQ(row.at("value"),1.0);
        EXPECT_EQ(row.at("tags"),nlohmann::json(original));
    }
    EXPECT_EQ(records,1u);
    EXPECT_FALSE(PerfStatsCollector::cpuStageTimingEnabled());
    EXPECT_FALSE(PerfStatsCollector::gpuStageEventTimingEnabled());
}

/** @test Exporting lookup domains does not activate instrumentation when collection is disabled. */
TEST(Test__BenchmarkRunnerCPU, ImmutableLookupEvidenceRemainsOptIn)
{
    ScopedTerminalEvidenceCollection collection(false);
    ScopedPrefillGraphRequiredSetting not_required(false);
    auto runner=std::make_shared<MockImmutableLookupEvidenceRunner>();
    BenchmarkRunner benchmark(runner,createMockTokenizer());
    benchmark.setPostWarmupCallback([&] { runner->beginMeasuredObservations(); });
    OrchestrationConfig config;
    config.prompt="Hello world";
    config.n_predict=3;
    config.mtp.enabled=true;
    const auto result=benchmark.run(config);
    ASSERT_TRUE(result.success)<<result.failure_reason;
    const auto doc=nlohmann::json::parse(benchmarkResultToJsonString(result,&config));
    EXPECT_FALSE(doc.at("perf_stats").at("enabled").get<bool>());
    EXPECT_TRUE(doc.at("perf_stats").at("records").empty());
    EXPECT_FALSE(PerfStatsCollector::cpuStageTimingEnabled());
    EXPECT_FALSE(PerfStatsCollector::gpuStageEventTimingEnabled());
}

TEST(Test__BenchmarkRunnerCPU, PerfStatsResetDropsPostWarmupMoEStatsBeforeMeasuredIterations)
{
    ScopedEnv perf_stats_enabled("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    auto runner = std::make_shared<MockPerfStatsMaintenanceRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);
    bench.setPostWarmupCallback([]() {
        PerfStatsCollector::addCounter(
            "moe_rebalance",
            "post_warmup_setup_marker",
            1.0,
            "warmup",
            "cpu");
    });

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 3;
    config.mtp.enabled = true;

    auto result = bench.run(config);

    ASSERT_TRUE(result.success) << result.failure_reason;
    EXPECT_GT(runner->maintenanceCalls(), 0);
    EXPECT_EQ(runner->maintenanceTokens(), runner->decodedTokensReturned())
        << "The measured maintenance path must preserve exact logical-token "
           "accounting while exporting diagnostics.";
    EXPECT_GT(runner->drainCalls(), 0);

    const auto records = PerfStatsCollector::snapshot({"moe_rebalance"});
    bool saw_post_warmup_marker = false;
    bool saw_measured_maintenance_marker = false;
    bool saw_epilogue_drain_marker = false;
    for (const auto &record : records)
    {
        if (record.name == "post_warmup_setup_marker")
            saw_post_warmup_marker = true;
        if (record.name == "measured_decode_maintenance_marker")
            saw_measured_maintenance_marker = true;
        if (record.name == "epilogue_drain_marker")
            saw_epilogue_drain_marker = true;
    }

    EXPECT_FALSE(saw_post_warmup_marker)
        << "MoE setup/warmup counters should not pollute measured benchmark perfstats.";
    EXPECT_TRUE(saw_measured_maintenance_marker)
        << "Measured decode maintenance counters should remain after the pre-iteration reset.";
    EXPECT_TRUE(saw_epilogue_drain_marker)
        << "Benchmark epilogue should drain completed async maintenance diagnostics before JSON export.";

    PerfStatsCollector::reset();
}

TEST(Test__BenchmarkRunnerCPU,
     MovementAttributionUsesTypedOwnerInsteadOfPerfStatsLedger)
{
    ScopedEnv perf_stats_enabled("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();
    auto runner = std::make_shared<MockTypedOptimizationStatusRunner>();
    BenchmarkRunner benchmark(runner, createMockTokenizer());

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 4;
    config.mtp.enabled = true;

    const auto result = benchmark.run(config);
    ASSERT_TRUE(result.success) << result.failure_reason;
    ASSERT_FALSE(result.iterations.empty());
    for (const auto &iteration : result.iterations)
    {
        EXPECT_GT(iteration.dynamic_movement_transactions, 0u);
        EXPECT_LT(iteration.dynamic_movement_transactions, 100u)
            << "Inflated PerfStats telemetry became benchmark authority";
        EXPECT_EQ(
            iteration.dynamic_movement_commands,
            iteration.dynamic_movement_transactions * 2u);
        EXPECT_EQ(
            iteration.dynamic_physical_bytes,
            iteration.dynamic_movement_transactions * 64u);
        EXPECT_EQ(
            iteration.dynamic_promotions,
            iteration.dynamic_movement_transactions);
        EXPECT_EQ(
            iteration.dynamic_demotions,
            iteration.dynamic_movement_transactions);
        EXPECT_EQ(iteration.dynamic_same_priority_moves, 0u);
        EXPECT_GT(
            iteration.moe_runtime_movement_epoch,
            iteration.moe_runtime_movement_epoch_start);
    }
    PerfStatsCollector::reset();
}

TEST(Test__BenchmarkRunnerCPU, StaticWarmupRearmsPrefillGraphAfterDecodeWorkspaceGrowth)
{
    ScopedGpuGraphsSetting force_gpu_graph_warmup(true);
    auto runner = std::make_shared<MockBenchmarkEventOrderRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 3;
    config.mtp.enabled = true;

    auto result = bench.run(config);

    ASSERT_TRUE(result.success) << result.failure_reason;

    const auto &events = runner->events();
    const auto reset_it = std::find(events.begin(), events.end(), "reset_stats");
    ASSERT_NE(reset_it, events.end()) << ::testing::PrintToString(events);

    size_t last_decode_before_reset = events.size();
    for (auto it = events.begin(); it != reset_it; ++it)
    {
        if (*it == "decode")
            last_decode_before_reset = static_cast<size_t>(it - events.begin());
    }
    ASSERT_NE(last_decode_before_reset, events.size())
        << "Warmup decode must run before executor stats reset: "
        << ::testing::PrintToString(events);

    size_t prefill_after_decode_before_reset = 0;
    for (size_t i = last_decode_before_reset + 1;
         i < static_cast<size_t>(reset_it - events.begin());
         ++i)
    {
        if (events[i] == "prefill")
            ++prefill_after_decode_before_reset;
    }

    EXPECT_GE(prefill_after_decode_before_reset, 1u)
        << "Static benchmark setup must re-check graph readiness after warmup decode "
           "without unconditionally replaying the prompt three times."
        << ::testing::PrintToString(events);
}

TEST(Test__BenchmarkRunnerCPU, PrefillOnlyBenchmarkSkipsDecodeHistogramCallback)
{
    ScopedGpuGraphsSetting force_gpu_graph_warmup(true);
    auto runner = std::make_shared<MockBenchmarkEventOrderRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);
    bench.setPostWarmupCallback([runner]() {
        runner->recordCallback();
    });

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 0;

    auto result = bench.run(config);

    ASSERT_TRUE(result.success) << result.failure_reason;
    EXPECT_TRUE(result.prefill_success);
    EXPECT_EQ(result.decode_tokens, 0);

    const auto &events = runner->events();
    EXPECT_EQ(std::find(events.begin(), events.end(), "callback"), events.end())
        << "MoE post-warmup rebalance callbacks require a decode histogram producer stream; "
           "prefill-only benchmark runs must skip them."
        << ::testing::PrintToString(events);
    EXPECT_EQ(std::find(events.begin(), events.end(), "decode"), events.end())
        << "n_predict=0 should remain prefill-only."
        << ::testing::PrintToString(events);
}

TEST(Test__BenchmarkRunnerCPU, UsesRequestBatchedDecodeStepWhenMTPBatchRequested)
{
    auto runner = std::make_shared<MockBatchedOrchestratedDecodeRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 3;
    config.mtp.enabled = true;
    config.parallel = 2;
    config.mtp.verify_mode = MTPVerifyMode::SpeculativeSampling;
    config.temperature = 0.7f;
    config.top_k = 32;
    config.top_p = 0.9f;

    auto result = bench.run(config);

    ASSERT_TRUE(result.success) << result.failure_reason;
    EXPECT_TRUE(result.decode_success);
    EXPECT_EQ(result.decode_tokens, 6)
        << "Request-batched decode reports aggregate generated tokens across requests";
    EXPECT_THAT(result.generated_token_ids, ::testing::ElementsAre(100, 101, 102))
        << "Human-readable generated tokens stay request-0 only";
    ASSERT_EQ(result.generated_token_ids_by_request.size(), 2u)
        << "Batched benchmark must retain emitted token ids for every active slot";
    EXPECT_THAT(result.generated_token_ids_by_request[0], ::testing::ElementsAre(100, 101, 102));
    EXPECT_THAT(result.generated_token_ids_by_request[1], ::testing::ElementsAre(110, 111, 112));
    EXPECT_EQ(runner->lastPrefillBatch(), 2);
    EXPECT_EQ(runner->lastRequestBatch(), 2);
    EXPECT_GT(runner->batchPrefillCalls(), 0);
    EXPECT_GT(runner->batchDecodeStepCalls(), 0);
    EXPECT_GT(runner->maintenanceCalls(), 0);
    EXPECT_EQ(runner->maintenanceTokens(), runner->decodedTokensReturned())
        << "Request-batched maintenance must account for every logical token "
           "across all request rows, not merely one host boundary.";
    EXPECT_EQ(runner->forwardCount(), 0)
        << "Request-batched benchmark must not prefill only request 0";
    EXPECT_EQ(runner->singleDecodeStepCalls(), 0)
        << "--parallel above 1 must not silently fall through to single-request decode";
    ASSERT_TRUE(runner->samplingParamsSet());
    EXPECT_TRUE(runner->prefillsOwnedSampling());
    EXPECT_EQ(runner->lastSamplingParams().temperature, 0.7f);
    EXPECT_EQ(runner->lastSamplingParams().top_k, 32);
    EXPECT_EQ(runner->lastSamplingParams().top_p, 0.9f);
}

/**
 * @brief Prove request-batched MTP exposes its distinct host transaction timing.
 */
TEST(Test__BenchmarkRunnerCPU, DeprecatedProfilerRecordsRequestBatchedDecodePerfStats)
{
    ScopedEnv deprecated_profiling("LLAMINAR_PROFILING", "1");
    PerfStatsCollector::reset();

    auto runner = std::make_shared<MockBatchedOrchestratedDecodeRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 3;
    config.mtp.enabled = true;
    config.parallel = 2;
    config.mtp.verify_mode = MTPVerifyMode::SpeculativeSampling;

    const auto result = bench.run(config);
    ASSERT_TRUE(result.success) << result.failure_reason;

    const auto records = PerfStatsCollector::snapshot({"decode_loop"});
    const auto has_record = [&records](const std::string &name)
    {
        return std::any_of(
            records.begin(),
            records.end(),
            [&name](const PerfStatRecord &record)
            {
                return record.domain == "decode_loop" &&
                       record.name == name &&
                       record.kind == PerfStatRecord::Kind::Timer &&
                       record.count > 0;
            });
    };

    EXPECT_TRUE(has_record("request_batch_step"));
    EXPECT_TRUE(has_record("request_batch_maintenance"));
    PerfStatsCollector::reset();
}

TEST(Test__BenchmarkRunnerCPU, FailsRequestBatchedPrefillWhenRunnerDoesNotOptIn)
{
    auto runner = std::make_shared<MockOrchestratedDecodeRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 2;
    config.mtp.enabled = true;
    config.parallel = 2;

    auto result = bench.run(config);

    EXPECT_FALSE(result.success);
    EXPECT_FALSE(result.prefill_success);
    EXPECT_FALSE(result.decode_success);
    EXPECT_NE(result.failure_reason.find("cannot benchmark 2 concurrent prompts"),
              std::string::npos);
    EXPECT_EQ(runner->forwardCount(), 0)
        << "Unsupported request batching must hard-fail before single-request prefill";
    EXPECT_EQ(runner->decodeStepCalls(), 0)
        << "Unsupported request batching must fail before decode starts";
}

TEST(Test__BenchmarkRunnerCPU, FailsRequestBatchedDecodeWhenRunnerDoesNotOptIn)
{
    auto runner = std::make_shared<MockBatchPrefillOnlyRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 2;
    config.mtp.enabled = true;
    config.parallel = 2;

    auto result = bench.run(config);

    EXPECT_FALSE(result.success);
    EXPECT_FALSE(result.decode_success);
    EXPECT_NE(result.failure_reason.find("cannot decode 2 concurrent requests"),
              std::string::npos);
    EXPECT_GT(runner->batchPrefillCalls(), 0);
    EXPECT_EQ(runner->lastPrefillBatch(), 2);
    EXPECT_EQ(runner->decodeStepCalls(), 0)
        << "Unsupported request batching must hard-fail instead of measuring request-count one";
}

TEST(Test__BenchmarkRunnerCPU, AdapterForwardsRequestBatchedDecodeContract)
{
    MockOrchestrationRunner orch;
    InferenceRunnerAdapter adapter(&orch);

    const std::vector<int32_t> stop_tokens = {7, 11};
    EXPECT_CALL(orch, setStopTokens(stop_tokens));
    EXPECT_TRUE(adapter.configureMTPRequestStopTokens(stop_tokens));

    EXPECT_CALL(orch, setSamplingParams(_))
        .WillOnce(Invoke([](const SamplingParams &params) {
            EXPECT_FLOAT_EQ(params.presence_penalty, 0.5f);
            EXPECT_FLOAT_EQ(params.frequency_penalty, 0.25f);
        }));
    EXPECT_TRUE(adapter.configureMTPRequestPenaltyPolicy(
        MTPRequestPenaltyPolicy{
            .presence_penalty = 0.5f,
            .frequency_penalty = 0.25f,
        }));

    EXPECT_CALL(orch, primaryDeviceId())
        .WillOnce(::testing::Return(DeviceId::cuda(1)));
    EXPECT_EQ(adapter.primaryDeviceId(), DeviceId::cuda(1))
        << "BenchmarkRunner relies on the adapter preserving GPU identity to skip full logits gathers";

    EXPECT_CALL(orch, moeRuntimeMovementEpoch())
        .WillOnce(::testing::Return(7u));
    EXPECT_EQ(adapter.moeRuntimeMovementEpoch(), 7u);
    const MoEOptimizationStatus optimization{
        .authority = MoEOptimizationAuthority::Device,
        .state = MoEOptimizationLifecycleState::Active,
        .published_movement_waves = 5u,
        .completed_movement = {
            .transactions = 5u,
            .commands = 11u,
            .physical_bytes = 4096u,
            .promotions = 2u,
            .demotions = 2u,
            .same_priority_moves = 7u,
        },
    };
    EXPECT_CALL(orch, moeOptimizationStatus())
        .WillOnce(::testing::Return(optimization));
    const auto adapted_optimization = adapter.moeOptimizationStatus();
    EXPECT_EQ(
        adapted_optimization.authority,
        MoEOptimizationAuthority::Device);
    EXPECT_EQ(adapted_optimization.published_movement_waves, 5u);
    EXPECT_EQ(adapted_optimization.completed_movement.commands, 11u);

    EXPECT_CALL(orch, supportsDecodeStepBatch(3))
        .WillOnce(::testing::Return(true));
    EXPECT_TRUE(adapter.supportsDecodeStepBatchForBenchmark(3));

    EXPECT_CALL(orch, supportsPrefillBatch(2))
        .WillOnce(::testing::Return(true));
    EXPECT_TRUE(adapter.supportsPrefillBatchForBenchmark(2));

    EXPECT_CALL(orch, prefillBatch(_))
        .WillOnce(Invoke([](const std::vector<std::vector<int32_t>> &token_batches) {
            EXPECT_THAT(token_batches, ::testing::ElementsAre(
                                          ::testing::ElementsAre(1, 2),
                                          ::testing::ElementsAre(3, 4)));
            return true;
        }));
    EXPECT_TRUE(adapter.prefillBatchForBenchmark({{1, 2}, {3, 4}}));

    GenerationResult first;
    first.tokens = {11, 12};
    first.is_complete = false;
    GenerationResult second;
    second.tokens = {21};
    second.is_complete = true;

    GenerationBatchResult batch;
    batch.requests = {first, second};

    EXPECT_CALL(orch, decodeStepBatch(2))
        .WillOnce(::testing::Return(batch));

    DecodeBatchStepOutput output = adapter.decodeBatchStepForBenchmark(2);

    EXPECT_TRUE(output.error.empty());
    ASSERT_EQ(output.tokens_by_request.size(), 2u);
    EXPECT_THAT(output.tokens_by_request[0], ::testing::ElementsAre(11, 12));
    EXPECT_THAT(output.tokens_by_request[1], ::testing::ElementsAre(21));
    EXPECT_THAT(output.is_complete_by_request, ::testing::ElementsAre(false, true));
}

TEST(Test__BenchmarkRunnerCPU, UsesRequestedSamplingParamsForSpeculativeMTPBenchmark)
{
    auto runner = std::make_shared<MockOrchestratedDecodeRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 3;
    config.seed = 123;
    config.temperature = 0.6f;
    config.top_k = 20;
    config.top_p = 0.95f;
    config.mtp.enabled = true;
    config.mtp.verify_mode = MTPVerifyMode::SpeculativeSampling;

    auto result = bench.run(config);

    ASSERT_TRUE(result.success);
    ASSERT_TRUE(runner->samplingParamsSet());
    const SamplingParams &params = runner->lastSamplingParams();
    EXPECT_EQ(params.temperature, 0.6f);
    EXPECT_EQ(params.top_k, 20);
    EXPECT_EQ(params.top_p, 0.95f);
    EXPECT_EQ(params.seed, 123u);
}

/**
 * @test An MTP toggle or backend must not silently change the sampling law.
 *
 * The serial control used to force temperature zero while exporting the
 * requested nonzero temperature. That made a matched benchmark look like a
 * verifier parity failure. Inspect the request delivered to the production
 * decode surface, not just the configuration echoed into the JSON artifact.
 */
TEST(Test__BenchmarkRunnerCPU, SerialAndMTPSamplingMatchRequestedPolicyOnEveryBackend)
{
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    for (const bool mtp_enabled : {false, true})
    for (const auto verify : {MTPVerifyMode::Greedy, MTPVerifyMode::SpeculativeSampling})
    for (const float temperature : {0.0f, 0.6f})
    {
        SCOPED_TRACE(::testing::Message() << device.to_string()
            << " mtp=" << mtp_enabled << " verify=" << static_cast<int>(verify)
            << " temperature=" << temperature);
        auto runner = std::make_shared<MockOrchestratedDecodeRunner>();
        runner->setDevice(device);
        BenchmarkRunner benchmark(runner, createMockTokenizer());
        OrchestrationConfig config;
        config.prompt = "Explicit sampling policy";
        config.n_predict = 3;
        config.seed = 123;
        config.temperature = temperature;
        config.top_k = 20;
        config.top_p = 0.95f;
        config.mtp.enabled = mtp_enabled;
        config.mtp.verify_mode = verify;

        const auto result = benchmark.run(config);
        ASSERT_TRUE(result.success) << result.failure_reason;
        ASSERT_TRUE(runner->samplingParamsSet());
        EXPECT_TRUE(runner->prefillsOwnedSampling());
        const auto &actual = runner->lastSamplingParams();
        EXPECT_FLOAT_EQ(actual.temperature, config.temperature);
        EXPECT_EQ(actual.top_k, config.top_k);
        EXPECT_FLOAT_EQ(actual.top_p, config.top_p);
        EXPECT_EQ(actual.seed, static_cast<unsigned int>(config.seed));

        const auto document = nlohmann::json::parse(
            benchmarkResultToJsonString(result, &config));
        const auto &reported = document.at("config").at("sampling");
        EXPECT_EQ(reported.at("temperature").get<float>(), actual.temperature);
        EXPECT_EQ(reported.at("top_k").get<int>(), actual.top_k);
        EXPECT_EQ(reported.at("top_p").get<float>(), actual.top_p);
        EXPECT_EQ(reported.at("seed").get<unsigned int>(), actual.seed);
    }
}

/** @test A low-level greedy probe cannot stand in for stochastic inference. */
TEST(Test__BenchmarkRunnerCPU, NonOrchestratedStochasticRunnerFailsBeforePrefill)
{
    for (const bool gpu : {false, true})
    {
        SCOPED_TRACE(gpu);
        const std::shared_ptr<IInferenceRunner> runner = gpu
            ? std::static_pointer_cast<IInferenceRunner>(std::make_shared<MockGPUInferenceRunner>())
            : std::static_pointer_cast<IInferenceRunner>(std::make_shared<MockCPUInferenceRunner>());
        BenchmarkRunner benchmark(runner, createMockTokenizer());
        OrchestrationConfig config;
        config.prompt = "Requested stochastic generation";
        config.n_predict = 3;
        config.temperature = 0.6f;
        const auto result = benchmark.run(config);
        EXPECT_FALSE(result.success);
        EXPECT_FALSE(result.prefill_success);
        EXPECT_EQ(result.decode_tokens, 0);
        EXPECT_NE(result.failure_reason.find("requires the production decode-step surface"),
                  std::string::npos) << result.failure_reason;
    }
}

TEST(Test__BenchmarkRunnerCPU, AggregatesMeasuredIterationMTPStats)
{
    auto runner = std::make_shared<MockMeasuredMTPStatsRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 3;
    config.mtp.enabled = true;
    config.mtp.verify_mode = MTPVerifyMode::SpeculativeSampling;
    config.mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;

    auto result = bench.run(config);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(runner->probeCount(), 3)
        << "Only measured iterations should be probed for aggregate reporting";

    EXPECT_EQ(result.prefix_state.mtp_draft_steps, 120u);
    EXPECT_EQ(result.prefix_state.mtp_accepted_tokens, 60u);
    EXPECT_EQ(result.prefix_state.mtp_rejected_tokens, 6u);
    EXPECT_EQ(result.prefix_state.mtp_rollbacks, 12u);
    EXPECT_EQ(result.prefix_state.mtp_bypasses, 2u);
    EXPECT_EQ(result.prefix_state.mtp_verifier_runs, 18u);
    EXPECT_EQ(result.prefix_state.mtp_verifier_token_count, 24u);
    EXPECT_EQ(result.prefix_state.mtp_stochastic_accept_tests, 30u);
    EXPECT_EQ(result.prefix_state.mtp_stochastic_accepts, 24u);
    EXPECT_EQ(result.prefix_state.mtp_stochastic_residual_samples, 6u);
    EXPECT_EQ(result.prefix_state.mtp_stochastic_terminal_samples, 12u);
    EXPECT_EQ(result.prefix_state.mtp_transaction_commits, 6u);
    EXPECT_EQ(result.prefix_state.mtp_transaction_rollbacks, 9u);
    EXPECT_EQ(result.prefix_state.mtp_transaction_validation_failures, 12u);
    EXPECT_EQ(result.prefix_state.mtp_unsafe_verifier_state_rejections, 15u);
    EXPECT_EQ(result.prefix_state.mtp_depth_policy_windows, 36u);
    EXPECT_EQ(result.prefix_state.mtp_depth_policy_updates, 6u);
    EXPECT_EQ(result.prefix_state.mtp_depth_policy_promotions, 18u);
    EXPECT_EQ(result.prefix_state.mtp_depth_policy_demotions, 21u);
    EXPECT_EQ(result.prefix_state.mtp_depth_policy_observe_recommendations, 24u);

    EXPECT_EQ(result.prefix_state.mtp_current_depth, 3)
        << "Current depth remains the latest measured request's diagnostic value";
    EXPECT_EQ(result.prefix_state.mtp_request.current_depth, 3);
    EXPECT_EQ(result.prefix_state.mtp_request.last_depth_policy_reason, "probe_3");
    EXPECT_EQ(result.prefix_state.mtp_request.accepted_tokens, 60u);
    EXPECT_EQ(result.prefix_state.mtp_request.rejected_tokens, 6u);
    EXPECT_DOUBLE_EQ(result.prefix_state.mtp_request.acceptance_rate, 0.5);
    EXPECT_EQ(result.prefix_state.mtp_request.stochastic_accept_tests, 30u);
    EXPECT_EQ(result.prefix_state.mtp_request.stochastic_accepts, 24u);
    EXPECT_DOUBLE_EQ(result.prefix_state.mtp_request.stochastic_acceptance_rate, 0.8);

    const auto doc = nlohmann::json::parse(benchmarkResultToJsonString(result, &config));
    EXPECT_EQ(doc.at("mtp").at("accepted_tokens"), 60);
    EXPECT_EQ(doc.at("mtp").at("rejected_tokens"), 6);
    EXPECT_DOUBLE_EQ(doc.at("mtp").at("acceptance_rate").get<double>(), 0.5);
    EXPECT_EQ(doc.at("mtp").at("request").at("stochastic_accepts"), 24);
    EXPECT_DOUBLE_EQ(doc.at("mtp").at("request").at("stochastic_acceptance_rate").get<double>(),
                     0.8);
}

/**
 * @brief Verify benchmark captures prefix-cache and MTP observability.
 */
TEST(Test__BenchmarkRunnerCPU, CapturesPrefixAndMTPStats)
{
    auto runner = std::make_shared<MockStatsInferenceRunner>();
    runner->snapshot.prefix_cache_config_enabled = true;
    runner->snapshot.prefix_cache_ready = true;
    runner->snapshot.prefix_cache_bypassed = true;
    runner->snapshot.prefix_cache_bypass_reason = "RAM budget cannot hold one complete prefix block";
    runner->snapshot.prefix_cache_lookups = 4;
    runner->snapshot.prefix_cache_hits = 2;
    runner->snapshot.prefix_cache_partial_hits = 1;
    runner->snapshot.prefix_cache_misses = 1;
    runner->snapshot.prefix_cache_matched_blocks = 3;
    runner->snapshot.prefix_cache_matched_tokens = 6;
    runner->snapshot.prefix_cache_stores = 5;
    runner->snapshot.prefix_cache_ram_bytes = 4096;
    runner->snapshot.prefix_cache_terminal_state_hits = 2;
    runner->snapshot.prefix_cache_bypasses = 1;
    runner->snapshot.prefix_cache_unsupported_backend_bypasses = 0;
    runner->snapshot.prefix_cache_fingerprint_bypasses = 0;
    runner->snapshot.prefix_cache_terminal_state_bypasses = 0;
    runner->snapshot.prefix_request.enabled = true;
    runner->snapshot.prefix_request.partial_hit = true;
    runner->snapshot.prefix_request.requested_tokens = 10;
    runner->snapshot.prefix_request.matched_tokens = 6;
    runner->snapshot.prefix_request.matched_blocks = 3;
    runner->snapshot.prefix_request.storage_tier = "ram";
    runner->snapshot.mtp_draft_steps = 3;
    runner->snapshot.mtp_accepted_tokens = 2;
    runner->snapshot.mtp_rejected_tokens = 1;
    runner->snapshot.mtp_rollbacks = 3;
    runner->snapshot.mtp_config_enabled = true;
    runner->snapshot.mtp_bypassed = true;
    runner->snapshot.mtp_bypass_reason = "sampling is not greedy";
    runner->snapshot.mtp_bypasses = 1;
    runner->snapshot.mtp_verifier_runs = 4;
    runner->snapshot.mtp_verifier_token_count = 8;
    runner->snapshot.mtp_stochastic_accept_tests = 3;
    runner->snapshot.mtp_stochastic_accepts = 2;
    runner->snapshot.mtp_stochastic_residual_samples = 1;
    runner->snapshot.mtp_stochastic_terminal_samples = 1;
    runner->snapshot.mtp_depth_policy_windows = 2;
    runner->snapshot.mtp_depth_policy_updates = 1;
    runner->snapshot.mtp_depth_policy_demotions = 1;
    runner->snapshot.mtp_current_depth = 1;
    runner->snapshot.mtp_min_depth = 1;
    runner->snapshot.mtp_max_depth = 3;
    runner->snapshot.mtp_request.enabled = true;
    runner->snapshot.mtp_request.bypassed = true;
    runner->snapshot.mtp_request.bypass_reason = "sampling is not greedy";
    runner->snapshot.mtp_request.verify_mode = "speculative-sampling";
    runner->snapshot.mtp_request.stochastic_verify = true;
    runner->snapshot.mtp_request.adaptive_depth_enabled = true;
    runner->snapshot.mtp_request.depth_policy_mode = "dynamic";
    runner->snapshot.mtp_request.current_depth = 1;
    runner->snapshot.mtp_request.min_depth = 1;
    runner->snapshot.mtp_request.max_depth = 3;
    runner->snapshot.mtp_request.depth_policy_updates = 1;
    runner->snapshot.mtp_request.last_depth_policy_reason = "demote_zero_accept_rate";
    runner->snapshot.mtp_request.draft_steps = 3;
    runner->snapshot.mtp_request.accepted_tokens = 2;
    runner->snapshot.mtp_request.rejected_tokens = 1;
    runner->snapshot.mtp_request.rollbacks = 3;
    runner->snapshot.mtp_request.acceptance_rate = 2.0 / 3.0;
    runner->snapshot.mtp_request.stochastic_accept_tests = 3;
    runner->snapshot.mtp_request.stochastic_accepts = 2;
    runner->snapshot.mtp_request.stochastic_residual_samples = 1;
    runner->snapshot.mtp_request.stochastic_terminal_samples = 1;
    runner->snapshot.mtp_request.stochastic_acceptance_rate = 2.0 / 3.0;
    runner->snapshot.prefill_chunk_schedules = 2;
    runner->snapshot.prefill_chunk_successful_schedules = 1;
    runner->snapshot.prefill_chunks = 3;
    runner->snapshot.prefill_chunk_real_tokens = 512;
    runner->snapshot.prefill_chunk_padded_tokens = 32;
    runner->snapshot.prefill_chunk_failures = 1;

    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.temperature = 0.0f;
    config.prompt = "Hello world";
    config.n_predict = 1;

    auto result = bench.run(config);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(result.prefix_state.prefix_cache_lookups, 4u);
    EXPECT_EQ(result.prefix_state.prefix_cache_hits, 2u);
    EXPECT_EQ(result.prefix_state.prefix_cache_partial_hits, 1u);
    EXPECT_EQ(result.prefix_state.prefix_cache_matched_tokens, 6u);
    EXPECT_EQ(result.prefix_state.prefix_cache_terminal_state_hits, 2u);
    EXPECT_TRUE(result.prefix_state.prefix_cache_bypassed);
    EXPECT_EQ(result.prefix_state.prefix_cache_bypasses, 1u);
    EXPECT_TRUE(result.prefix_state.prefix_request.partial_hit);
    EXPECT_EQ(result.prefix_state.prefix_request.matched_tokens, 6);
    EXPECT_EQ(result.prefix_state.mtp_draft_steps, 9u);
    EXPECT_EQ(result.prefix_state.mtp_rejected_tokens, 3u);
    EXPECT_TRUE(result.prefix_state.mtp_bypassed);
    EXPECT_EQ(result.prefix_state.mtp_bypasses, 3u);
    EXPECT_EQ(result.prefix_state.mtp_request.accepted_tokens, 6u);
    EXPECT_DOUBLE_EQ(result.prefix_state.mtp_request.acceptance_rate, 2.0 / 3.0);
    EXPECT_EQ(result.prefix_state.mtp_request.verify_mode, "speculative-sampling");
    EXPECT_EQ(result.prefix_state.mtp_request.stochastic_residual_samples, 3u);
    EXPECT_EQ(result.prefix_state.mtp_verifier_runs, 12u);
    EXPECT_EQ(result.prefix_state.mtp_verifier_token_count, 24u);
    EXPECT_EQ(result.prefix_state.mtp_stochastic_accept_tests, 9u);
    EXPECT_EQ(result.prefix_state.mtp_depth_policy_updates, 3u);
    EXPECT_EQ(result.prefix_state.mtp_current_depth, 1);
    EXPECT_EQ(result.prefix_state.mtp_max_depth, 3);
    EXPECT_EQ(result.prefix_state.prefill_chunk_schedules, 2u);
    EXPECT_EQ(result.prefix_state.prefill_chunk_successful_schedules, 1u);
    EXPECT_EQ(result.prefix_state.prefill_chunks, 3u);
    EXPECT_EQ(result.prefix_state.prefill_chunk_real_tokens, 512u);
    EXPECT_EQ(result.prefix_state.prefill_chunk_padded_tokens, 32u);
    EXPECT_EQ(result.prefix_state.prefill_chunk_failures, 1u);

    testing::internal::CaptureStdout();
    bench.printResults(result);
    const std::string output = testing::internal::GetCapturedStdout();

    EXPECT_NE(output.find("PREFIX / MTP STATE"), std::string::npos);
    EXPECT_NE(output.find("Lookup results"), std::string::npos);
    EXPECT_NE(output.find("Prefix request"), std::string::npos);
    EXPECT_NE(output.find("partial-hit"), std::string::npos);
    EXPECT_NE(output.find("Bypasses"), std::string::npos);
    EXPECT_NE(output.find("RAM budget cannot hold one complete prefix block"), std::string::npos);
    EXPECT_NE(output.find("sampling is not greedy"), std::string::npos);
    EXPECT_NE(output.find("MTP request"), std::string::npos);
    EXPECT_NE(output.find("66.67% acceptance"), std::string::npos);
    EXPECT_NE(output.find("depth_policy=dynamic"), std::string::npos);
    EXPECT_NE(output.find("updates=3"), std::string::npos);
    EXPECT_NE(output.find("MTP decode"), std::string::npos);
    EXPECT_NE(output.find("Prefill chunks"), std::string::npos);
    EXPECT_NE(output.find("1/2 schedules"), std::string::npos);
}

/**
 * @brief Verify benchmark JSON carries Phase 14 counters without log parsing.
 */
TEST(Test__BenchmarkRunnerCPU, SerializesMachineReadableBenchmarkJson)
{
    ScopedPrefillGraphRequiredSetting prefill_graph_not_required(false);
    ScopedEnv perf_stats_enabled("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();
    PerfStatsCollector::addCounter(
        "moe_rebalance",
        "gpu_direct_transfer_count",
        4.0,
        "rebalance",
        "cuda:1",
        {{"layer", "3"}, {"src", "cuda:0"}, {"dst", "cuda:1"}});
    PerfStatsCollector::recordTimingNs(
        "forward_graph",
        "full_graph_replay",
        2000,
        "decode",
        "cuda:0",
        {{"sync_scope", "explicit_stream"}});
    PerfStatsCollector::addCounter(
        "kernel",
        "rocm_moe_grouped_prefill_batch_invariant_calls",
        1.0,
        "moe",
        "rocm:0",
        {{"gateup_codebook_mask", "0x00000028"},
         {"down_codebook_mask", "0x00000008"},
         {"policy_source", "generic_mixed_codebooks"}});
    PerfStatsCollector::addCounter(
        "kernel",
        "cuda_moe_grouped_prefill_swiglu_path_calls",
        1.0,
        "moe",
        "cuda:0",
        {{"gateup_geometry_contract", "tensor_core_imma"},
         {"work_scheduler", "compact_directory_grid"},
         {"policy_source", "tensor_core_imma_prefill"}});
    PerfStatsCollector::addCounter("mtp", "draft_steps", 1.0, "decode");
    PerfStatsCollector::addCounter(
        "moe_overlay_controller",
        "dynamic_movement_transactions",
        2.0,
        "maintenance",
        "cuda:0",
        {{"policy_owner", "device"}});

    BenchmarkResult result;
    result.prefill_tokens = 10;
    result.prefill_time_ms = 4.0;
    result.prefill_tokens_per_sec = 2500.0;
    result.prefill_success = true;
    result.decode_tokens = 2;
    result.decode_time_ms = 2.0;
    result.decode_tokens_per_sec = 1000.0;
    result.decode_after_prefill_tokens = 1;
    result.decode_after_prefill_tokens_per_sec = 500.0;
    result.decode_token_latencies_ms = {0.9, 1.1};
    result.decode_latency_mean_ms = 1.0;
    result.decode_latency_p50_ms = 1.0;
    result.decode_latency_p90_ms = 1.08;
    result.decode_success = true;
    result.total_time_ms = 6.0;
    result.success = true;
    result.generated_text = "xy";
    result.generated_token_ids = {77, 88};
    result.prompt_source = BenchmarkPromptSource::File;
    result.prompt_file_path = "/tmp/fixed-prompt.txt";
    result.prompt_bytes = 22;
    result.prompt_sha256 =
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    result.iterations.push_back(BenchmarkIterationResult{
        .iteration = 1,
        .prefill_tokens = 10,
        .prefill_time_ms = 4.5,
        .prefill_tokens_per_sec = 2222.222222222222,
        .decode_tokens = 2,
        .decode_time_ms = 2.2,
        .decode_tokens_per_sec = 909.090909090909,
        .decode_after_prefill_tokens = 1,
        .decode_after_prefill_tokens_per_sec = 454.5454545454545,
        .generated_token_ids = {77, 88},
        .moe_runtime_movement_epoch_start = 5,
        .moe_runtime_movement_epoch = 7,
        .dynamic_movement_transactions = 2,
        .dynamic_movement_commands = 9,
        .dynamic_physical_bytes = 4096,
        .dynamic_promotions = 3,
        .dynamic_demotions = 3,
        .dynamic_same_priority_moves = 3,
        .mtp_draft_steps = 4,
        .mtp_accepted_tokens = 3,
        .mtp_rejected_tokens = 1,
        .mtp_verifier_runs = 2,
        .mtp_verifier_token_count = 5,
        .decode_windows = {
            BenchmarkDecodeWindowResult{
                .start_token = 0,
                .token_count = 2,
                .time_ms = 2.2,
                .tokens_per_sec = 909.090909090909,
            }},
    });

    auto &snapshot = result.prefix_state;
    snapshot.initialized = true;
    snapshot.architecture = "mock_cpu";
    snapshot.execution_path = "GRAPH";
    snapshot.primary_device = DeviceId::cpu();
    snapshot.current_position = 12;
    snapshot.moe_runtime_movement_epoch = PrefixMovementEpochSnapshot::leaf(7);
    snapshot.prefix_cache_config_enabled = true;
    snapshot.prefix_cache_ready = true;
    snapshot.prefix_cache_lookups = 3;
    snapshot.prefix_cache_hits = 1;
    snapshot.prefix_cache_partial_hits = 1;
    snapshot.prefix_cache_misses = 1;
    snapshot.prefix_cache_matched_blocks = 2;
    snapshot.prefix_cache_matched_tokens = 8;
    snapshot.prefix_cache_stores = 4;
    snapshot.prefix_cache_ram_bytes = 8192;
    snapshot.prefix_cache_device_bytes = 4096;
    snapshot.prefix_cache_disk_bytes = 2048;
    snapshot.prefix_cache_hybrid_state_bytes = 128;
    snapshot.prefix_cache_mtp_state_bytes = 256;
    snapshot.prefix_cache_bypasses = 1;
    snapshot.prefix_cache_unsupported_backend_bypasses = 1;
    snapshot.prefix_request.enabled = true;
    snapshot.prefix_request.partial_hit = true;
    snapshot.prefix_request.requested_tokens = 10;
    snapshot.prefix_request.matched_tokens = 8;
    snapshot.prefix_request.matched_blocks = 2;
    snapshot.prefix_request.terminal_logits_restored = true;
    snapshot.prefix_request.storage_tier = "ram";
    snapshot.mtp_config_enabled = true;
    snapshot.mtp_draft_steps = 4;
    snapshot.mtp_accepted_tokens = 3;
    snapshot.mtp_rejected_tokens = 1;
    snapshot.mtp_rollbacks = 1;
    snapshot.mtp_verifier_runs = 2;
    snapshot.mtp_verifier_token_count = 5;
    snapshot.mtp_depth_policy_windows = 2;
    snapshot.mtp_depth_policy_updates = 1;
    snapshot.mtp_depth_policy_promotions = 1;
    snapshot.mtp_current_depth = 2;
    snapshot.mtp_min_depth = 1;
    snapshot.mtp_max_depth = 3;
    snapshot.mtp_stochastic_accept_tests = 4;
    snapshot.mtp_stochastic_accepts = 3;
    snapshot.mtp_stochastic_residual_samples = 1;
    snapshot.mtp_stochastic_terminal_samples = 2;
    snapshot.mtp_request.enabled = true;
    snapshot.mtp_request.verify_mode = "speculative-sampling";
    snapshot.mtp_request.stochastic_verify = true;
    snapshot.mtp_request.adaptive_depth_enabled = true;
    snapshot.mtp_request.depth_policy_mode = "dynamic";
    snapshot.mtp_request.current_depth = 2;
    snapshot.mtp_request.min_depth = 1;
    snapshot.mtp_request.max_depth = 3;
    snapshot.mtp_request.depth_policy_updates = 1;
    snapshot.mtp_request.last_depth_policy_reason = "promote_full_accept_rate";
    snapshot.mtp_request.draft_steps = 4;
    snapshot.mtp_request.accepted_tokens = 3;
    snapshot.mtp_request.rejected_tokens = 1;
    snapshot.mtp_request.rollbacks = 1;
    snapshot.mtp_request.acceptance_rate = 0.75;
    snapshot.mtp_request.stochastic_accept_tests = 4;
    snapshot.mtp_request.stochastic_accepts = 3;
    snapshot.mtp_request.stochastic_residual_samples = 1;
    snapshot.mtp_request.stochastic_terminal_samples = 2;
    snapshot.mtp_request.stochastic_acceptance_rate = 0.75;
    snapshot.prefill_chunk_schedules = 2;
    snapshot.prefill_chunk_successful_schedules = 2;
    snapshot.prefill_chunks = 5;
    snapshot.prefill_chunk_real_tokens = 1024;
    snapshot.prefill_chunk_padded_tokens = 64;
    PrefillGraphRuntimeProbe prefill_graph;
    prefill_graph.forward_cache_valid = true;
    prefill_graph.prefill_cache_initialized = true;
    prefill_graph.phase = "ready";
    prefill_graph.cache_size = 1;
    prefill_graph.node_count = 1234;
    prefill_graph.replay_count = 2;
    prefill_graph.warmup_count = 3;
    prefill_graph.capture_count = 1;
    prefill_graph.observation_valid = true;
    prefill_graph.bucket_seq_len = 1024;
    prefill_graph.real_token_count = 1000;
    prefill_graph.domain_id = "qwen36_moe_cuda_hot";
    prefill_graph.participant_id = 1;
    prefill_graph.capture_phase = "replay";
    prefill_graph.recapture_reason = "none";
    snapshot.prefill_graphs.push_back(prefill_graph);

    OrchestrationConfig config;
    config.benchmark_mode = true;
    config.model_path = "model.gguf";
    config.n_predict = 2;
    config.prefix_cache.enabled = true;
    config.mtp.enabled = true;
    config.mtp.draft_tokens = 3;
    config.mtp.graph_capacity_draft_tokens = 15;
    config.parallel = 4;
    config.mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
    config.mtp.depth_policy.max_depth = 3;
    config.mtp.depth_policy.window_size = 8;
    config.benchmark_json_output_path = "/tmp/bench.json";

    const auto doc = nlohmann::json::parse(benchmarkResultToJsonString(result, &config));

    EXPECT_EQ(doc.at("schema"), "llaminar.benchmark.v1");
    EXPECT_TRUE(doc.at("success").get<bool>());
    EXPECT_EQ(doc.at("measurement_iterations"), 3);
    EXPECT_EQ(doc.at("warmup_iterations"), 1);
    EXPECT_EQ(doc.at("prompt").at("source"), "file");
    EXPECT_EQ(doc.at("prompt").at("file_path"), "/tmp/fixed-prompt.txt");
    EXPECT_EQ(doc.at("prompt").at("bytes"), 22);
    EXPECT_EQ(
        doc.at("prompt").at("sha256"),
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
    EXPECT_EQ(doc.at("tokens").at("prefill"), 10);
    EXPECT_EQ(doc.at("tokens").at("decode"), 2);
    EXPECT_EQ(doc.at("tokens").at("decode_after_prefill"), 1);
    EXPECT_DOUBLE_EQ(doc.at("timing_ms").at("total").get<double>(), 6.0);
    EXPECT_DOUBLE_EQ(doc.at("throughput_tokens_per_sec").at("overall").get<double>(), 2000.0);
    EXPECT_DOUBLE_EQ(
        doc.at("throughput_tokens_per_sec")
            .at("decode_after_prefill")
            .get<double>(),
        500.0);
    EXPECT_DOUBLE_EQ(doc.at("decode_latency_ms").at("mean").get<double>(), 1.0);
    EXPECT_DOUBLE_EQ(doc.at("decode_latency_ms").at("p50").get<double>(), 1.0);
    EXPECT_DOUBLE_EQ(doc.at("decode_latency_ms").at("p90").get<double>(), 1.08);
    EXPECT_EQ(doc.at("decode_latency_ms").at("samples"), 2);
    EXPECT_EQ(doc.at("generated_text_bytes"), 2);
    EXPECT_EQ(doc.at("generated_token_ids"), nlohmann::json::array({77, 88}));
    ASSERT_EQ(doc.at("iterations").size(), 1u);
    const auto &iteration = doc.at("iterations").front();
    EXPECT_EQ(iteration.at("iteration"), 1);
    EXPECT_DOUBLE_EQ(
        iteration.at("throughput_tokens_per_sec").at("decode").get<double>(),
        909.090909090909);
    EXPECT_DOUBLE_EQ(
        iteration.at("throughput_tokens_per_sec")
            .at("decode_after_prefill")
            .get<double>(),
        454.5454545454545);
    EXPECT_EQ(
        iteration.at("generated_token_ids"),
        nlohmann::json::array({77, 88}));
    EXPECT_EQ(iteration.at("moe_runtime_movement_epoch_start"), 5);
    EXPECT_EQ(iteration.at("moe_runtime_movement_epoch"), 7);
    EXPECT_EQ(
        iteration.at("completed_dynamic_movement").at("transactions"), 2);
    EXPECT_EQ(
        iteration.at("completed_dynamic_movement").at("commands"), 9);
    EXPECT_EQ(
        iteration.at("completed_dynamic_movement").at("promotions"), 3);
    EXPECT_EQ(
        iteration.at("completed_dynamic_movement").at("same_priority_moves"),
        3);
    EXPECT_EQ(iteration.at("mtp").at("draft_steps"), 4);
    EXPECT_EQ(iteration.at("mtp").at("accepted_tokens"), 3);
    EXPECT_EQ(iteration.at("mtp").at("rejected_tokens"), 1);
    EXPECT_EQ(iteration.at("mtp").at("verifier_runs"), 2);
    EXPECT_EQ(iteration.at("mtp").at("verifier_token_count"), 5);
    EXPECT_DOUBLE_EQ(
        iteration.at("mtp").at("acceptance_rate").get<double>(), 0.75);
    ASSERT_EQ(iteration.at("decode_windows").size(), 1u);
    EXPECT_EQ(iteration.at("decode_windows").front().at("start_token"), 0);
    EXPECT_EQ(iteration.at("decode_windows").front().at("token_count"), 2);
    EXPECT_EQ(doc.at("runtime_state").at("moe_runtime_movement_epoch"), 7);
    const auto &perf_records = doc.at("perf_stats").at("records");
    EXPECT_TRUE(std::any_of(
        perf_records.begin(),
        perf_records.end(),
        [](const auto &record)
        {
            return record.at("domain") == "moe_overlay_controller" &&
                   record.at("name") == "dynamic_movement_transactions" &&
                   record.at("value") == 2.0;
        })) << "Machine-readable benchmark evidence omitted completed "
               "device-owned movement";

    const auto &prefix = doc.at("prefix_cache");
    EXPECT_TRUE(prefix.at("config_enabled").get<bool>());
    EXPECT_EQ(prefix.at("lookups"), 3);
    EXPECT_EQ(prefix.at("matched_tokens"), 8);
    EXPECT_EQ(prefix.at("ram_bytes"), 8192);
    EXPECT_EQ(prefix.at("device_bytes"), 4096);
    EXPECT_EQ(prefix.at("request").at("storage_tier"), "ram");
    EXPECT_TRUE(prefix.at("request").at("partial_hit").get<bool>());
    EXPECT_TRUE(prefix.at("request").at("terminal_logits_restored").get<bool>());

    const auto &mtp = doc.at("mtp");
    EXPECT_EQ(mtp.at("draft_steps"), 4);
    EXPECT_EQ(mtp.at("accepted_tokens"), 3);
    EXPECT_DOUBLE_EQ(mtp.at("acceptance_rate").get<double>(), 0.75);
    EXPECT_EQ(mtp.at("stochastic_accept_tests"), 4);
    EXPECT_EQ(mtp.at("stochastic_accepts"), 3);
    EXPECT_EQ(mtp.at("stochastic_residual_samples"), 1);
    EXPECT_EQ(mtp.at("stochastic_terminal_samples"), 2);
    EXPECT_EQ(mtp.at("current_depth"), 2);
    EXPECT_EQ(mtp.at("max_depth"), 3);
    EXPECT_EQ(mtp.at("depth_policy_updates"), 1);
    EXPECT_EQ(mtp.at("depth_policy_promotions"), 1);
    EXPECT_TRUE(mtp.at("request").at("adaptive_depth_enabled").get<bool>());
    EXPECT_EQ(mtp.at("request").at("verify_mode"), "speculative-sampling");
    EXPECT_TRUE(mtp.at("request").at("stochastic_verify").get<bool>());
    EXPECT_EQ(mtp.at("request").at("depth_policy_mode"), "dynamic");
    EXPECT_EQ(mtp.at("request").at("last_depth_policy_reason"), "promote_full_accept_rate");
    EXPECT_EQ(mtp.at("request").at("accepted_tokens"), 3);
    EXPECT_EQ(mtp.at("request").at("stochastic_accept_tests"), 4);
    EXPECT_EQ(mtp.at("request").at("stochastic_residual_samples"), 1);
    EXPECT_DOUBLE_EQ(mtp.at("request").at("stochastic_acceptance_rate").get<double>(), 0.75);

    EXPECT_EQ(doc.at("prefill_chunks").at("chunks"), 5);
    EXPECT_EQ(doc.at("prefill_chunks").at("padded_tokens"), 64);
    const auto &prefill_graphs = doc.at("prefill_graphs");
    EXPECT_FALSE(prefill_graphs.at("required").get<bool>());
    EXPECT_TRUE(prefill_graphs.at("captured_or_replayed").get<bool>());
    EXPECT_EQ(prefill_graphs.at("entries"), 1);
    EXPECT_EQ(prefill_graphs.at("ready_entries"), 1);
    EXPECT_EQ(prefill_graphs.at("warmups"), 3);
    EXPECT_EQ(prefill_graphs.at("captures"), 1);
    EXPECT_EQ(prefill_graphs.at("replays"), 2);
    ASSERT_EQ(prefill_graphs.at("probes").size(), 1u);
    EXPECT_EQ(prefill_graphs.at("probes")[0].at("domain_id"), "qwen36_moe_cuda_hot");
    EXPECT_EQ(prefill_graphs.at("probes")[0].at("capture_phase"), "replay");
    EXPECT_EQ(prefill_graphs.at("probes")[0].at("node_count"), 1234);
    EXPECT_TRUE(doc.at("config").at("prefix_cache_enabled").get<bool>());
    EXPECT_TRUE(doc.at("config").at("mtp_enabled").get<bool>());
    EXPECT_EQ(doc.at("config").at("mtp_draft_tokens"), 3);
    EXPECT_EQ(doc.at("config").at("mtp_graph_capacity_draft_tokens"), 15);
    EXPECT_EQ(doc.at("config").at("parallel"), 4);
    EXPECT_EQ(doc.at("config").at("mtp_depth_policy"), "dynamic");
    EXPECT_EQ(doc.at("config").at("mtp_max_draft_tokens"), 3);
    EXPECT_EQ(doc.at("config").at("mtp_depth_window"), 8);
    EXPECT_EQ(doc.at("config").at("mtp_depth_promote_windows"), 3);
    EXPECT_EQ(doc.at("config").at("benchmark_json_output_path"), "/tmp/bench.json");

    const auto &perf_stats = doc.at("perf_stats");
    EXPECT_EQ(perf_stats.at("schema"), "llaminar.perf_stats.v1");
    EXPECT_TRUE(perf_stats.at("enabled").get<bool>());
    EXPECT_NE(std::find(perf_stats.at("filters").begin(),
                        perf_stats.at("filters").end(),
                        "moe_rebalance"),
              perf_stats.at("filters").end());
    EXPECT_NE(std::find(perf_stats.at("filters").begin(),
                        perf_stats.at("filters").end(),
                        "forward_graph"),
              perf_stats.at("filters").end());
    EXPECT_NE(std::find(perf_stats.at("filters").begin(),
                        perf_stats.at("filters").end(),
                        "kernel"),
              perf_stats.at("filters").end());

    bool saw_gpu_direct_transfer = false;
    bool saw_full_graph_replay = false;
    bool saw_mixed_moe_kernel_route = false;
    bool saw_filtered_mtp = false;
    for (const auto &record : perf_stats.at("records"))
    {
        const std::string domain = record.at("domain").get<std::string>();
        const std::string name = record.at("name").get<std::string>();
        if (domain == "moe_rebalance" && name == "gpu_direct_transfer_count")
        {
            saw_gpu_direct_transfer = true;
            EXPECT_EQ(record.at("kind"), "counter");
            EXPECT_EQ(record.at("phase"), "rebalance");
            EXPECT_EQ(record.at("device"), "cuda:1");
            EXPECT_EQ(record.at("count"), 1);
            EXPECT_DOUBLE_EQ(record.at("value").get<double>(), 4.0);
            EXPECT_EQ(record.at("tags").at("src"), "cuda:0");
            EXPECT_EQ(record.at("tags").at("dst"), "cuda:1");
        }
        if (domain == "forward_graph" && name == "full_graph_replay")
        {
            saw_full_graph_replay = true;
            EXPECT_EQ(record.at("kind"), "timer");
            EXPECT_EQ(record.at("phase"), "decode");
            EXPECT_EQ(record.at("device"), "cuda:0");
            EXPECT_EQ(record.at("total_ns"), 2000);
            EXPECT_DOUBLE_EQ(record.at("total_ms").get<double>(), 0.002);
            EXPECT_DOUBLE_EQ(record.at("avg_us").get<double>(), 2.0);
        }
        if (domain == "kernel" &&
            name == "rocm_moe_grouped_prefill_batch_invariant_calls")
        {
            saw_mixed_moe_kernel_route = true;
            EXPECT_EQ(record.at("phase"), "moe");
            EXPECT_EQ(record.at("device"), "rocm:0");
            EXPECT_EQ(record.at("tags").at("gateup_codebook_mask"),
                      "0x00000028");
            EXPECT_EQ(record.at("tags").at("down_codebook_mask"),
                      "0x00000008");
            EXPECT_EQ(record.at("tags").at("policy_source"),
                      "generic_mixed_codebooks");
        }
        if (domain == "mtp")
            saw_filtered_mtp = true;
    }

    EXPECT_TRUE(saw_gpu_direct_transfer);
    EXPECT_TRUE(saw_full_graph_replay);
    EXPECT_TRUE(saw_mixed_moe_kernel_route);
    EXPECT_FALSE(saw_filtered_mtp);
    PerfStatsCollector::reset();
}

TEST(Test__BenchmarkRunnerCPU, ExportsResolvedMTPHardwareDefaultsAndOverrideProvenance)
{
    BenchmarkResult result;
    OrchestrationConfig config;
    config.mtp.depth_defaults_profile = MTPDepthDefaultsProfile::ROCmMI50;
    auto doc = nlohmann::json::parse(benchmarkResultToJsonString(result, &config));
    EXPECT_EQ(doc.at("config").at("mtp_depth_defaults_profile"), "rocm-mi50");
    EXPECT_EQ(doc.at("config").at("mtp_depth_demote_zero_accept"), 0.45);
    EXPECT_EQ(doc.at("config").at("mtp_depth_demote_zero_accept_source"), "hardware_default");
    config.mtp.depth_policy.demote_zero_accept_rate = 0.30;
    doc = nlohmann::json::parse(benchmarkResultToJsonString(result, &config));
    EXPECT_EQ(doc.at("config").at("mtp_depth_defaults_profile"), "rocm-mi50");
    EXPECT_EQ(doc.at("config").at("mtp_depth_demote_zero_accept"), 0.30);
    EXPECT_EQ(doc.at("config").at("mtp_depth_demote_zero_accept_source"), "explicit");
}

TEST(Test__BenchmarkRunnerCPU, RuntimeDebugParsesBenchmarkIterationOverrides)
{
    {
        ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
        ScopedEnv warmups("LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "0");
        ScopedEnv profiler_exit("LLAMINAR_PROFILER_NORMAL_EXIT", "1");
        mutableDebugEnv().runtime_debug.reload();

        EXPECT_EQ(debugEnv().runtime_debug.benchmark_iterations, 1);
        EXPECT_EQ(debugEnv().runtime_debug.benchmark_warmup_iterations, 0);
        EXPECT_TRUE(debugEnv().runtime_debug.profiler_normal_exit);
    }
    mutableDebugEnv().runtime_debug.reload();
    EXPECT_EQ(debugEnv().runtime_debug.benchmark_iterations, 3);
    EXPECT_EQ(debugEnv().runtime_debug.benchmark_warmup_iterations, 1);
    EXPECT_FALSE(debugEnv().runtime_debug.profiler_normal_exit);
}

TEST(Test__BenchmarkRunnerCPU, PreservesImmutableSetupEvidenceAcrossMeasuredReset)
{
    ScopedEnv perf_stats_enabled("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();
    PerfStatsCollector::addCounter(
        "memory",
        "workspace_block_bytes",
        4096.0,
        "allocate",
        "cuda:0",
        {{"buffer_count", "2"}});
    PerfStatsCollector::addCounter(
        "weight_loading",
        "graph_build_ms",
        125.0,
        "model_setup",
        "cuda:0",
        {{"source", "weight_loading_profiler"}});
    PerfStatsCollector::addCounter(
        "gpu_graph_inventory",
        "fragment_kernel_nodes",
        17.0,
        "setup",
        "cuda:0",
        {{"fragment", "all-position verifier forward"}});
    PerfStatsCollector::addCounter(
        "tp_allreduce_bom",
        "stages",
        1.0,
        "graph_setup",
        "cuda:0",
        {{"stage", "layer_0_gdn_wo_allreduce"},
         {"elements", "2048"}});
    PerfStatsCollector::addCounter(
        "tp_rooted_collective_bom",
        "calls",
        1.0,
        "graph_setup",
        "cuda:0",
        {{"stage", "layer_0_moe_canonical_routes_reduce_to_root"},
         {"operation", "reduce_sum"}});
    PerfStatsCollector::addCounter(
        "kernel",
        "rocm_moe_grouped_prefill_batch_invariant_calls",
        1.0,
        "moe",
        "rocm:0",
        {{"seq_len", "512"},
         {"gateup_codebook_mask", "0x00000028"},
         {"down_codebook_mask", "0x00000008"},
         {"policy_source", "generic_mixed_codebooks"}});
    PerfStatsCollector::addCounter(
        "kernel",
        "cuda_moe_grouped_prefill_swiglu_path_calls",
        1.0,
        "moe",
        "cuda:0",
        {{"gateup_geometry_contract", "tensor_core_imma"},
         {"work_scheduler", "compact_directory_grid"},
         {"policy_source", "tensor_core_imma_prefill"}});
    PerfStatsCollector::addCounter(
        "kernel",
        "cuda_fused_projection_stream_pool_calls",
        1.0,
        "gemm",
        "cuda:0",
        {{"mode", "decode"},
         {"m", "1"},
         {"projections", "3"},
         {"streams", "3"}});
    PerfStatsCollector::addCounter(
        "kernel",
        "cuda_native_quantised_small_m_fused_projection_calls",
        1.0,
        "gemm",
        "cuda:0",
        {{"m", "4"},
         {"projections", "2"},
         {"projection_schedule", "concurrent"}});
    PerfStatsCollector::addCounter(
        "kernel",
        "unrelated_warmup_kernel",
        1.0,
        "warmup",
        "rocm:0");
    PerfStatsCollector::addCounter("mtp", "draft_steps", 1.0, "decode");

    auto runner = std::make_shared<MockCPUInferenceRunner>();
    auto tokenizer = createMockTokenizer();

    BenchmarkRunner bench(runner, tokenizer);

    OrchestrationConfig config;
    config.temperature = 0.0f;
    config.prompt = "Hello world";
    config.n_predict = 1;

    auto result = bench.run(config);
    ASSERT_TRUE(result.success);

    const auto records = PerfStatsCollector::snapshot();
    const auto has_record = [&](const char *domain, const char *name)
    {
        return std::any_of(records.begin(), records.end(),
                           [&](const PerfStatRecord &record)
                           {
                               return record.domain == domain && record.name == name;
                           });
    };
    EXPECT_TRUE(has_record("memory", "workspace_block_bytes"))
        << "Benchmark JSON diagnostics need the allocation BOM after warmup reset";
    EXPECT_TRUE(has_record("weight_loading", "graph_build_ms"))
        << "Startup and eager graph-family costs must remain attributable in the benchmark artifact";
    EXPECT_TRUE(has_record("gpu_graph_inventory", "fragment_kernel_nodes"))
        << "Captured graph metadata is emitted during warmup and must survive into the benchmark artifact";
    EXPECT_TRUE(has_record("tp_allreduce_bom", "stages"))
        << "Captured allreduce stage/payload evidence must survive the measured reset";
    EXPECT_TRUE(has_record("tp_rooted_collective_bom", "calls"))
        << "Captured rooted-collective stage/payload evidence must survive the measured reset";
    EXPECT_TRUE(has_record(
        "kernel", "rocm_moe_grouped_prefill_batch_invariant_calls"))
        << "A captured MoE graph must retain its exact launch-policy identity";
    EXPECT_TRUE(has_record(
        "kernel", "cuda_moe_grouped_prefill_swiglu_path_calls"))
        << "A captured CUDA MoE graph must retain its persistent IMMA policy identity";
    EXPECT_TRUE(has_record(
        "kernel", "cuda_fused_projection_stream_pool_calls"))
        << "M=1 retained graphs must preserve their fused side-stream schedule evidence";
    EXPECT_TRUE(has_record(
        "kernel", "cuda_native_quantised_small_m_fused_projection_calls"))
        << "Grouped verifier graphs must preserve their fused side-stream schedule evidence";
    EXPECT_FALSE(has_record("kernel", "unrelated_warmup_kernel"))
        << "Retaining one immutable kernel route must not retain the whole noisy domain";
    EXPECT_FALSE(has_record("mtp", "draft_steps"))
        << "Non-preserved warmup counters should still be cleared before measurement";
    PerfStatsCollector::reset();
}

namespace
{
    /** @return Recognizable exact tagged producer records; no native execution is simulated or claimed. */
    std::vector<PerfStatRecord> arithmeticSetupFixture()
    {
        const auto counter = [](const char *domain, const char *name, const char *phase,
                                const char *device, PerfStatsCollector::Tags tags)
        {
            PerfStatRecord record;
            record.kind = PerfStatRecord::Kind::Counter;
            record.domain = domain;
            record.name = name;
            record.phase = phase;
            record.device = device;
            record.tags = std::move(tags);
            record.count = 1;
            record.value = 1.0;
            return record;
        };
        std::vector<PerfStatRecord> records{
            counter("kernel", "gdn_projection_route", "capture", "rocm:1",
                {{"route", "homogeneous_full"}, {"m", "512"}, {"k", "2560"},
                 {"projections", "4"}, {"names", "qkv+z+alpha+beta"},
                 {"n", "10240+6144+48+48"}, {"codebooks", "none+none+none+none"}}),
            counter("kernel", "rocm_grouped_ffn_frontier_calls", "moe", "ROCm:1",
                {{"physical_rows", "4"}, {"routed_width", "256"}, {"shared_width", "160"},
                 {"verifier_dispatch_table", "gfx906-mi50"}, {"route_authority", "gate_original"}}),
            counter("gdn_output", "normalization_submission", "gemm", "rocm:1",
                {{"preparation","fused_single_q8"},{"m","1"},{"n","2560"},{"k","1536"},
                 {"norm_dim","128"},{"normalized_fp32","retained"},{"codebook","19"},
                 {"source_codebook","19"},{"activation","2"}}),
            counter("weight_loading", "gdn_projection_arithmetic_prepared_weight", "materialize", "rocm:1",
                {{"canonical_name", "blk.0.attn_qkv.weight"}, {"weight_role", "FusedQKV"},
                 {"policy", "fp16"}, {"source_format", "Q8_0"}, {"prepared_format", "FP16"},
                 {"source_path", "source_decoded_half_rne"}, {"source_bytes", "27852800"}, {"prepared_bytes", "52428800"}}),
            counter("weight_loading", "moe_router_arithmetic_prepared_weight", "materialize", "cpu",
                {{"canonical_name", "blk.0.ffn_gate_inp.weight"}, {"weight_role", "MoERouter"},
                 {"policy", "fp16"}, {"source_format", "FP32"}, {"prepared_format", "FP16"},
                 {"activation_operand", "half_rne"}, {"accumulation", "fp32"}}),
            counter("kernel", "cpu_moe_fp16_operand_router_calls", "router", "cpu",
                {{"rows", "9"}, {"hidden_operand", "half_rne"}, {"gate_weights", "fp16"},
                 {"accumulation", "fp32"}, {"expert_q8_source", "original_fp32_hidden"}, {"reduction", "fixed_256_lane_tree"}}),
            counter("kernel", "cpu_moe_grouped_router_calls", "verifier", "cpu",
                {{"rows", "4"}, {"arithmetic_order", "serial_decode_per_row"}}),
            counter("cuda_moe", "router_fp16_operands", "capture", "cuda:0", {{"operand", "half_rne"}}),
            counter("cuda_moe", "router_fp16_owned_operands", "capture", "cuda:0", {{"owner", "original_gate"}}),
            counter("cuda_moe", "router_fp16_grouped_operands", "capture", "cuda:0", {{"rows", "4"}}),
            counter("kernel", "rocm_moe_router_fp16_operand_calls", "router", "rocm:1",
                {{"activation", "fp16_rne"}, {"weight", "fp16"}, {"accumulation", "fp32"}, {"route", "serial_fixed"}}),
            counter("kernel", "rocm_moe_batch_invariant_prefill_router_calls", "moe", "rocm:1",
                {{"seq_len", "512"}, {"route", "grouped_fp16"}}),
            counter("kernel", "rocm_moe_decode_equivalent_runtime_m_router_calls", "capture", "rocm:1",
                {{"seq_len", "4"}, {"route", "grouped_decode_equivalent_fp16"}}),
        };
        // Synthetic passive records test projection only; no backend execution is claimed.
        for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
            for (const char *policy : {"single_q8", "two_term_q8"})
                records.push_back(counter("kernel", "hc_up_projection_submissions", "submission", device.toString().c_str(),
                    {{"operand_precision", policy}, {"canonical_name", "blk.2.hc_ffn_up.weight"},
                     {"weight_role", "HyperConnectionProjection"}, {"source_format", "Q8_0"},
                     {"operation", std::string(policy)=="single_q8"?"ordinary":"q8_residual_corrected"},
                     {"observation", "host_execute_or_capture"}, {"m", "64"}, {"n", "10240"}, {"k", "320"},
                     {"row_binding", std::string(policy)=="single_q8"?"fully_active":"counted_prefix"},
                     {"count_capacity", "64"}, {"first_physical_row", "0"},
                     {"physical_rows", "64"}, {"row_schema_version", "2"},
                     {"repeats_per_row", "1"}, {"verifier_requested", "false"}}));
        records.front().count = 2;
        records.front().value = 4.0;
        return records;
    }

    /** @brief Publish passive tagged records through the real collector from the mock setup callback. */
    void emitArithmeticSetupFixture(const std::vector<PerfStatRecord> &records)
    {
        for (const auto &record : records)
            for (std::uint64_t i = 0; i < record.count; ++i)
                PerfStatsCollector::addCounter(record.domain, record.name,
                    record.value / static_cast<double>(record.count), record.phase, record.device, record.tags);
    }
}

/** @test The real runner owns exact setup records without leaking them into measured runtime counters. */
TEST(Test__BenchmarkRunnerCPU, RetainsSetupArithmeticObservationSeparatelyFromMeasuredStats)
{
    ScopedEnv enabled("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnv filter("LLAMINAR_PERF_STATS_FILTER", "");
    ScopedPrefillGraphRequiredSetting not_required(false);
    PerfStatsCollector::reset();
    const auto expected = arithmeticSetupFixture();
    auto runner = std::make_shared<MockCPUInferenceRunner>();
    BenchmarkRunner benchmark(runner, createMockTokenizer());
    benchmark.setPostWarmupCallback([&]()
    {
        emitArithmeticSetupFixture(expected);
        PerfStatsCollector::addCounter("gdn_output", "normalization_submission.unrelated", 97.0);
        PerfStatsCollector::addCounter("kernel", "gdn_projection_route.unrelated", 99.0);
        PerfStatsCollector::addCounter("kernel", "hc_up_projection_submissions.unrelated", 103.0);
        PerfStatsCollector::addCounter("kernel", "unrelated_setup_counter", 101.0);
    });
    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 1;
    config.temperature = 0.0f;
    const auto result = benchmark.run(config);
    ASSERT_TRUE(result.success) << result.failure_reason;
    ASSERT_TRUE(result.setup_warmup_arithmetic.observed_before_measurement);
    ASSERT_TRUE(result.setup_warmup_arithmetic.collection_enabled);
    ASSERT_EQ(result.setup_warmup_arithmetic.records.size(), expected.size());
    for (const auto &wanted : expected)
    {
        const auto &records = result.setup_warmup_arithmetic.records;
        const auto found = std::find_if(records.begin(), records.end(), [&](const auto &record)
        { return record.domain == wanted.domain && record.name == wanted.name &&
                 record.device == wanted.device && record.phase == wanted.phase && record.tags == wanted.tags; });
        ASSERT_NE(found, records.end()) << wanted.domain << '.' << wanted.name;
        EXPECT_EQ(found->kind, PerfStatRecord::Kind::Counter);
        EXPECT_EQ(found->phase, wanted.phase);
        EXPECT_EQ(found->device, wanted.device);
        EXPECT_EQ(found->tags, wanted.tags);
        EXPECT_EQ(found->count, wanted.count);
        EXPECT_DOUBLE_EQ(found->value, wanted.value);
    }
    const auto doc = nlohmann::json::parse(benchmarkResultToJsonString(result));
    const auto saved = doc.at("setup_warmup_arithmetic");
    EXPECT_EQ(saved.at("scope"), "retained_process_setup_and_warmup_before_measured_reset");
    EXPECT_EQ(saved.at("count_semantics"), "host_recording_or_submission_observations_not_graph_replays_or_tokens");
    EXPECT_EQ(saved.at("records").size(), expected.size());
    for (const auto &record : doc.at("perf_stats").at("records"))
    {
        const auto domain = record.at("domain").get<std::string>();
        const auto name = record.at("name").get<std::string>();
        EXPECT_FALSE(std::any_of(expected.begin(), expected.end(), [&](const auto &wanted)
        { return domain == wanted.domain && name == wanted.name; }));
        EXPECT_NE(name, "unrelated_setup_counter");
    }
    // Existing weight_loading setup retention is unchanged. Runtime kernel and
    // router records still disappear at the measured reset, with no reinsertion.
    for (const auto &record : PerfStatsCollector::snapshot({"kernel", "cuda_moe"}))
    {
        EXPECT_FALSE(std::any_of(expected.begin(), expected.end(), [&](const auto &wanted)
        { return record.domain == wanted.domain && record.name == wanted.name; }));
    }
    PerfStatsCollector::reset();
    PerfStatsCollector::addCounter("kernel", "gdn_projection_route", 999.0, "later", "cpu", {{"route", "different"}});
    const auto later = nlohmann::json::parse(benchmarkResultToJsonString(result));
    EXPECT_EQ(later.at("setup_warmup_arithmetic"), saved)
        << "Serialization must use the result-owned value after the collector resets/changes";
    PerfStatsCollector::reset();
}

/** @test Disabled collection reports an observed empty boundary rather than copying old retained setup records. */
TEST(Test__BenchmarkRunnerCPU, DisabledSetupArithmeticObservationDoesNotCopyStaleRecords)
{
    ScopedEnv initially_enabled("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnv filter("LLAMINAR_PERF_STATS_FILTER", "");
    ScopedPrefillGraphRequiredSetting not_required(false);
    PerfStatsCollector::reset();
    PerfStatsCollector::addCounter("weight_loading", "gdn_projection_arithmetic_prepared_weight", 7.0,
        "stale_setup", "cpu", {{"policy", "fp16"}});
    {
        ScopedEnv json("LLAMINAR_PERF_STATS_JSON", "0");
        ScopedEnv csv("LLAMINAR_PERF_STATS_CSV", "0");
        ScopedEnv table("LLAMINAR_PERF_STATS_TABLE", "0");
        ScopedEnv summary("LLAMINAR_PERF_STATS_SUMMARY", "0");
        ScopedEnv legacy("LLAMINAR_PROFILING", "0");
        ScopedEnv cpu_timing("LLAMINAR_PERF_STATS_CPU_STAGE_TIMING", "0");
        ScopedEnv gpu_timing("LLAMINAR_PERF_STATS_GPU_STAGE_TIMING", "0");
        ScopedEnv gpu_stage("LLAMINAR_GPU_STAGE_TIMING", "0");
        ScopedEnv gpu_detail("LLAMINAR_GPU_STAGE_TIMING_DETAIL", "0");
        PerfStatsCollector::reloadConfigurationFromEnvironment();
        ASSERT_FALSE(PerfStatsCollector::isEnabled());
        ASSERT_FALSE(PerfStatsCollector::snapshot({"weight_loading"}).empty());
        auto runner = std::make_shared<MockCPUInferenceRunner>();
        BenchmarkRunner benchmark(runner, createMockTokenizer());
        OrchestrationConfig config;
        config.prompt = "Hello world";
        config.n_predict = 1;
        config.temperature = 0.0f;
        const auto result = benchmark.run(config);
        ASSERT_TRUE(result.success) << result.failure_reason;
        EXPECT_TRUE(result.setup_warmup_arithmetic.observed_before_measurement);
        EXPECT_FALSE(result.setup_warmup_arithmetic.collection_enabled);
        EXPECT_TRUE(result.setup_warmup_arithmetic.records.empty());
        const auto observation = nlohmann::json::parse(benchmarkResultToJsonString(result)).at("setup_warmup_arithmetic");
        EXPECT_TRUE(observation.at("observed_before_measurement").get<bool>());
        EXPECT_FALSE(observation.at("collection_enabled").get<bool>());
        EXPECT_TRUE(observation.at("records").empty());
    }
    PerfStatsCollector::reset();
}

/** @test A preparation failure cannot masquerade as an observed setup/warmup boundary. */
TEST(Test__BenchmarkRunnerCPU, IncompleteRunDoesNotClaimSetupArithmeticObservation)
{
    ScopedEnv enabled("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();
    PerfStatsCollector::addCounter("kernel", "gdn_projection_route", 1.0, "earlier_setup");
    auto runner = std::make_shared<MockInferenceReadinessRunner>(InferenceReadinessState::Preparing);
    BenchmarkRunner benchmark(runner, createMockTokenizer());
    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 1;
    const auto result = benchmark.run(config);
    EXPECT_FALSE(result.success);
    EXPECT_FALSE(result.setup_warmup_arithmetic.observed_before_measurement);
    EXPECT_TRUE(result.setup_warmup_arithmetic.records.empty());
    EXPECT_EQ(runner->forwardCount(), 0);
    PerfStatsCollector::reset();
}

/**
 * @test Preserve exact per-layer bank observations through the actual runner reset and JSON export.
 *
 * The device-free callback models only passive producer records, not physical
 * admission or a native placement proof. Distinct layer/device/participant tags
 * and values survive intact. An adjacent dotted family and unrelated placement
 * and movement work must still disappear at the pre-measurement reset.
 */
TEST(Test__BenchmarkRunnerCPU, RetainsExactTaggedPhysicalPlacementSetupAcrossMeasuredReset)
{
    ScopedEnv enabled("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnv filter("LLAMINAR_PERF_STATS_FILTER", "");
    ScopedPrefillGraphRequiredSetting not_required(false);
    PerfStatsCollector::reset();
    std::vector<PerfStatRecord> expected;
    for (const int layer : {0, 47})
    {
        for (const bool gpu : {true, false})
        {
            PerfStatRecord record;
            record.domain = "moe_placement";
            record.name = "routed_expert_weight_selection";
            record.phase = "model_setup";
            record.device = gpu ? "cuda:0" : "cpu:0";
            record.tags = {{"layer", std::to_string(layer)},
                           {"owner_order", "ordinal"},
                           {"participant", gpu ? "0" : "1"},
                           {"tier", gpu ? "0" : "1"},
                           {"tier_participant_count", "1"},
                           {"selection_layout", "contiguous"},
                           {"frozen_owner_map_match", "true"},
                           {"publication", "initial_epoch_bank"},
                           {"layer_role", "main_transformer"}};
            record.count = 1;
            record.value = gpu ? 8.0 : 504.0;
            expected.push_back(std::move(record));
        }
    }
    auto runner = std::make_shared<MockCPUInferenceRunner>();
    BenchmarkRunner benchmark(runner, createMockTokenizer());
    benchmark.setPostWarmupCallback([&]()
    {
        emitArithmeticSetupFixture(expected);
        PerfStatsCollector::addCounter("moe_placement", "routed_expert_weight_selection.unrelated", 91.0);
        PerfStatsCollector::addCounter("moe_placement", "unrelated_runtime_placement", 92.0);
        PerfStatsCollector::addCounter("moe_rebalance", "unrelated_warmup_movement", 93.0);
    });
    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 1;
    config.temperature = 0.0f;
    const auto result = benchmark.run(config);
    ASSERT_TRUE(result.success) << result.failure_reason;
    const auto retained = PerfStatsCollector::snapshot({"moe_placement"});
    ASSERT_EQ(retained.size(), expected.size());
    for (const auto &wanted : expected)
    {
        const auto found = std::find_if(retained.begin(), retained.end(), [&](const auto &record)
        {
            return record.device == wanted.device && record.tags == wanted.tags;
        });
        ASSERT_NE(found, retained.end());
        EXPECT_EQ(found->kind, wanted.kind);
        EXPECT_EQ(found->domain, wanted.domain);
        EXPECT_EQ(found->name, wanted.name);
        EXPECT_EQ(found->phase, wanted.phase);
        EXPECT_EQ(found->count, wanted.count);
        EXPECT_DOUBLE_EQ(found->value, wanted.value);
    }
    EXPECT_TRUE(PerfStatsCollector::snapshot({"moe_rebalance"}).empty());
    const auto doc = nlohmann::json::parse(benchmarkResultToJsonString(result));
    const auto &records = doc.at("perf_stats").at("records");
    std::size_t serialized = 0;
    for (const auto &record : records)
    {
        const auto name = record.at("name").get<std::string>();
        EXPECT_NE(name, "routed_expert_weight_selection.unrelated");
        EXPECT_NE(name, "unrelated_runtime_placement");
        EXPECT_NE(name, "unrelated_warmup_movement");
        if (record.at("domain") != "moe_placement")
            continue;
        ++serialized;
        ASSERT_EQ(name, "routed_expert_weight_selection");
        const auto tags = record.at("tags").get<PerfStatsCollector::Tags>();
        const auto device = record.at("device").get<std::string>();
        const auto wanted = std::find_if(expected.begin(), expected.end(), [&](const auto &entry)
        {
            return entry.device == device && entry.tags == tags;
        });
        ASSERT_NE(wanted, expected.end());
        EXPECT_EQ(record.at("kind"), "counter");
        EXPECT_EQ(record.at("phase"), wanted->phase);
        EXPECT_EQ(record.at("count"), wanted->count);
        EXPECT_EQ(record.at("value"), wanted->value);
    }
    EXPECT_EQ(serialized, expected.size())
        << "The benchmark JSON must retain every actual tagged setup selection";
    for (const auto &record : doc.at("setup_warmup_arithmetic").at("records"))
    {
        EXPECT_NE(record.at("domain"), "moe_placement")
            << "Placement metadata must not broaden the arithmetic snapshot";
    }
    PerfStatsCollector::reset();
}

namespace
{
/** @brief Command-only policy mock; benchmark inference remains the existing CPU fixture. */
class CampaignPolicyAuthority final : public MockOrchestrationRunner
{
public:
    OrchestrationConfig retained;
    MTPRequestPolicy installed;
    int resets = 0;
    int publications = 0;
    int fail_publication = -1;
    bool idle = false;
    bool generic_scope = false;
    std::string error = "authored policy rejection";
    std::string arch = "mock_cpu";
    /** @brief Model a real reset-before-publication lifecycle without devices. */
    void clearCache() override { ++resets; idle = true; }
    /** @brief Publish exactly one request policy after an explicit reset. */
    bool configureMTPRequestPolicy(const MTPRequestPolicy &policy) override
    {
        if (!idle) return false;
        idle = false;
        ++publications;
        if (publications == fail_publication) return false;
        installed = policy;
        return true;
    }
    /** @return The actual installed mock request policy. */
    MTPRequestPolicy mtpRequestPolicy() const override { return installed; }
    /** @return One immutable startup physical envelope. */
    const OrchestrationConfig &config() const override { return retained; }
    /** @return Precise authored failure without a fallback request. */
    const std::string &lastError() const override { return error; }
    /** @return Explicit model-free mock architecture. */
    const std::string &architecture() const override { return arch; }
    /** @return Complete mock geometry solely for device-free interface coverage. */
    MTPDepthPolicyScope mtpDepthPolicyScope() const override
    {
        MTPDepthPolicyScope result;
        if (generic_scope) return result;
        result.verifier_width_policy = MTPVerifierPhysicalWidthPolicy::BoundedLogicalBucket;
        result.tp_width = 1; result.pp_stages = 1; result.retained_depth = 15;
        result.hidden_dim = 64; result.main_layers = 1;
        result.compute_capability_major = 90; result.compute_capability_minor = 6;
        return result;
    }
};
/** @brief Isolate temporary campaign metadata and remove it after its assertions. */
class CampaignFiles final
{
public:
    std::filesystem::path directory = uniqueBenchmarkPromptPath().string() + ".campaign." +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    CampaignFiles() { std::filesystem::create_directory(directory); }
    ~CampaignFiles() { std::error_code error; std::filesystem::remove_all(directory, error); }
    /** @return A tiny, explicit complete fixed-depth sweep over one natural prompt. */
    nlohmann::json document() const
    {
        using Json = nlohmann::json;
        Json result{{"schema", "llaminar.benchmark-campaign.v1"}, {"output_directory", (directory / "results").string()},
            {"sampling", {{"temperature", 0}, {"top_k", 1}, {"top_p", 1}, {"seed", 42}}},
            {"prompts", Json::array({{{"id", "natural"}, {"partition", "train"}, {"text", "Natural input stays intact.\n"}}})},
            {"cells", Json::array({{{"id", "off"}, {"prompt_id", "natural"}, {"mtp", {{"mode", "off"}}}}})}};
        for (int depth = 1; depth <= 15; ++depth)
            result["cells"].push_back({{"id", "fixed" + std::to_string(depth)}, {"prompt_id", "natural"},
                {"mtp", {{"mode", "fixed"}, {"depth", depth}}}});
        result["cells"].push_back({{"id", "dynamic"}, {"prompt_id", "natural"}, {"mtp", {
            {"mode", "dynamic"}, {"minimum_depth", 1}, {"maximum_depth", 15}, {"initial_depth", 3}}}});
        return result;
    }
    /** @brief Persist only the tiny authored input document used by the parser. */
    OrchestrationConfig write(const nlohmann::json &document) const
    {
        OrchestrationConfig config;
        config.benchmark_mode = true;
        config.benchmark_campaign_path = (directory / "campaign.json").string();
        config.max_seq_len = 64; config.n_predict = 3;
        config.temperature = 0; config.top_k = 1; config.top_p = 1; config.seed = 42;
        config.mtp.enabled = true; config.mtp.draft_tokens = 15;
        config.mtp.graph_capacity_draft_tokens = 15;
        config.mtp.verify_mode = MTPVerifyMode::Greedy;
        config.mtp.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
        std::ofstream out(config.benchmark_campaign_path);
        out << document.dump();
        return config;
    }
};
}

/** @brief Every policy uses the existing timing implementation, with one tokenization. */
TEST(Test__BenchmarkRunnerCPU, CampaignReusesOneTokenizedPromptAcrossOffFixedSweepAndDynamic)
{
    ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
    ScopedEnv warmups("LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "0");
    auto inference = std::make_shared<MockOrchestratedDecodeRunner>();
    auto tokenizer = createMockTokenizer();
    EXPECT_CALL(*tokenizer, encode("Natural input stays intact.\n", false, false))
        .Times(1).WillOnce(Return(std::vector<int>{1, 2, 3, 4, 5}));
    BenchmarkRunner benchmark(inference, tokenizer);
    CampaignFiles files;
    const auto config = files.write(files.document());
    const auto campaign = prepareBenchmarkCampaign(config, benchmark);
    CampaignPolicyAuthority authority;
    authority.retained = config;
    auto launch = config;
    launch.model_path = "/original/model.gguf";
    const auto result = runBenchmarkCampaign(campaign, authority, benchmark, &launch);
    ASSERT_TRUE(result.success) << result.failure_reason;
    EXPECT_EQ(result.completed_cells, 17u);
    EXPECT_EQ(authority.resets, 17);
    EXPECT_EQ(authority.publications, 17);
    EXPECT_GT(inference->forwardCount(), 0);
    for (const auto &cell : campaign.cells())
    {
        std::ifstream input(campaign.outputDirectory() / (cell.id + ".json"));
        nlohmann::json record; input >> record;
        EXPECT_TRUE(record.at("success").get<bool>());
        EXPECT_EQ(record.at("prompt").at("token_ids"), nlohmann::json::array({1, 2, 3, 4, 5}));
        EXPECT_EQ(record.at("config").at("mtp_graph_capacity_draft_tokens"), 15);
        EXPECT_EQ(record.at("campaign").at("prompt_id"), "natural");
        EXPECT_EQ(record.at("launch_configuration"), nlohmann::json::parse(serializeOrchestrationConfig(launch)));
        if (cell.id == "off") EXPECT_EQ(record.at("request_policy").at("mode"), "off");
        else if (cell.id == "dynamic") EXPECT_EQ(record.at("request_policy").at("resolved_initial_depth"), 3);
        else EXPECT_EQ(record.at("config").at("mtp_draft_tokens"), cell.policy.draft_tokens);
    }
    std::ifstream terminal(campaign.outputDirectory() / "summary.json");
    nlohmann::json summary; terminal >> summary;
    EXPECT_TRUE(summary.at("complete").get<bool>()); EXPECT_TRUE(summary.at("success").get<bool>());
    EXPECT_EQ(summary.at("completed_cells"), 17);
}

/** @brief A bad later cell never executes or creates partial campaign output. */
TEST(Test__BenchmarkRunnerCPU, CampaignValidatesAllInputsBeforeFirstRequest)
{
    const std::vector<std::string> faults{"unknown", "fixed0", "fixed16", "capacity", "cohort", "context", "partition", "path"};
    for (const auto &fault : faults)
    {
        SCOPED_TRACE(fault);
        CampaignFiles files;
        auto document = files.document();
        if (fault == "unknown") document["cells"].back()["mtp"]["surprise"] = true;
        if (fault == "fixed0") document["cells"][1]["mtp"]["depth"] = 0;
        if (fault == "fixed16") document["cells"][1]["mtp"]["depth"] = 16;
        if (fault == "cohort") document["sampling"]["temperature"] = 0.7;
        if (fault == "partition") document["prompts"].push_back({{"id", "alias"}, {"partition", "holdout"}, {"text", "same native tokens"}});
        if (fault == "path") document["cells"].back()["id"] = "../escape";
        auto config = files.write(document);
        if (fault == "capacity") config.mtp.graph_capacity_draft_tokens = 3, config.mtp.draft_tokens = 3, config.mtp.depth_policy.max_depth = 3;
        if (fault == "context") config.max_seq_len = 7;
        auto inference = std::make_shared<MockOrchestratedDecodeRunner>();
        BenchmarkRunner benchmark(inference, createMockTokenizer());
        EXPECT_THROW((void)prepareBenchmarkCampaign(config, benchmark), std::invalid_argument);
        EXPECT_EQ(inference->forwardCount(), 0);
        EXPECT_FALSE(std::filesystem::exists(files.directory / "results"));
    }
}

/** @brief A rejected policy stops the campaign and preserves its successful prefix. */
TEST(Test__BenchmarkRunnerCPU, CampaignPreservesCompletedFilesAndConcreteTerminalFailure)
{
    ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
    ScopedEnv warmups("LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "0");
    CampaignFiles files;
    const auto config = files.write(files.document());
    BenchmarkRunner benchmark(std::make_shared<MockOrchestratedDecodeRunner>(), createMockTokenizer());
    const auto campaign = prepareBenchmarkCampaign(config, benchmark);
    CampaignPolicyAuthority authority;
    authority.retained = config; authority.fail_publication = 2;
    const auto result = runBenchmarkCampaign(campaign, authority, benchmark);
    EXPECT_FALSE(result.success); EXPECT_EQ(result.completed_cells, 1u);
    EXPECT_EQ(authority.publications, 2);
    EXPECT_EQ(authority.resets, 2);
    EXPECT_NE(result.failure_reason.find("fixed1"), std::string::npos);
    EXPECT_NE(result.failure_reason.find("authored policy rejection"), std::string::npos);
    EXPECT_TRUE(std::filesystem::is_regular_file(campaign.outputDirectory() / "off.json"));
    EXPECT_TRUE(std::filesystem::is_regular_file(campaign.outputDirectory() / "fixed1.json"));
    EXPECT_FALSE(std::filesystem::exists(campaign.outputDirectory() / "fixed2.json"));
    std::ifstream terminal(campaign.outputDirectory() / "summary.json");
    nlohmann::json summary; terminal >> summary;
    EXPECT_TRUE(summary.at("complete").get<bool>()); EXPECT_FALSE(summary.at("success").get<bool>());
    EXPECT_EQ(summary.at("cells").size(), 2u); EXPECT_EQ(summary.at("completed_cells"), 1);
}

/** @brief CLI scope and lossless public configuration keep campaign authoring explicit. */
TEST(Test__BenchmarkRunnerCPU, CampaignCLIRejectsSingularInputConflictsAndPreservesDocument)
{
    OrchestrationConfigParser parser;
    // SubcommandRouter removes the subcommand before BenchmarkCommand parses
    // flags; the command then selects benchmark mode before validation.
    std::string program = "llaminar2", flag = "--benchmark-campaign", path = "/tmp/authored.json";
    char *argv[]{program.data(), flag.data(), path.data()};
    auto config = parser.parseArgs(3, argv);
    config.benchmark_mode = true;
    EXPECT_EQ(config.benchmark_campaign_path, path);
    EXPECT_NE(OrchestrationConfigParser::getHelpText().find("--benchmark-campaign"), std::string::npos);
    EXPECT_TRUE(config.benchmark_campaign_was_provided);
    const auto document = serializeOrchestrationConfig(config);
    EXPECT_EQ(serializeOrchestrationConfig(deserializeOrchestrationConfig(document)), document);
    auto older = nlohmann::json::parse(document);
    older["schema_version"] = kOrchestrationConfigDocumentSchemaVersion - 1;
    EXPECT_THROW((void)deserializeOrchestrationConfig(older.dump()), std::invalid_argument);
    const auto validator = ConfigValidator::createStandard();
    const auto invalid = [&](const OrchestrationConfig &candidate) {
        const auto errors = validator.validate(candidate);
        return std::any_of(errors.begin(), errors.end(), [](const auto &error) { return error.rule_id == "benchmark-campaign-scope"; });
    };
    EXPECT_FALSE(invalid(config));
    auto conflict = config; conflict.prompt = "singular"; EXPECT_TRUE(invalid(conflict));
    conflict = config; conflict.benchmark_json_output_path = "/tmp/singular.json"; EXPECT_TRUE(invalid(conflict));
    conflict = config; conflict.benchmark_mode = false; EXPECT_TRUE(invalid(conflict));
    conflict = config; conflict.benchmark_campaign_path.clear(); EXPECT_TRUE(invalid(conflict));
}

/** @brief Observe requests retain authored bounds and serialize their actual mode across resets. */
TEST(Test__BenchmarkRunnerCPU, CampaignObserveReusesResetPolicyAndSerializesItsOwnMode)
{
    ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
    ScopedEnv warmups("LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "0");
    CampaignFiles files;
    auto document = files.document();
    const auto observe = [](const char *id, int initial) {
        return nlohmann::json{{"id", id}, {"prompt_id", "natural"}, {"mtp", {
            {"mode", "observe"}, {"minimum_depth", 1}, {"maximum_depth", 15}, {"initial_depth", initial}}}};
    };
    auto dynamic = document["cells"].back();
    dynamic["mtp"]["initial_depth"] = 7;
    document["cells"] = nlohmann::json::array({document["cells"][0], observe("observe3", 3),
        dynamic, observe("observe5", 5), observe("observe-auto", 0), document["cells"][2]});
    auto config = files.write(document);
    // Controller geometry is inherited from startup, not a new per-cell override.
    config.mtp.depth_policy.window_size = 1024;
    config.mtp.depth_policy.min_samples = 1024;
    auto inference = std::make_shared<MockOrchestratedDecodeRunner>();
    auto tokenizer = createMockTokenizer();
    EXPECT_CALL(*tokenizer, encode("Natural input stays intact.\n", false, false))
        .Times(1).WillOnce(Return(std::vector<int>{1, 2, 3, 4, 5}));
    BenchmarkRunner benchmark(inference, tokenizer);
    const auto campaign = prepareBenchmarkCampaign(config, benchmark);
    ASSERT_EQ(campaign.cells().size(), 6u);
    for (const auto index : {1u, 3u, 4u})
    {
        const auto &policy = campaign.cells()[index].policy;
        EXPECT_EQ(policy.depth_policy.mode, MTPDepthPolicyMode::Observe);
        EXPECT_EQ(policy.depth_policy.window_size, 1024);
        EXPECT_EQ(policy.depth_policy.min_samples, 1024);
        EXPECT_EQ(policy.depth_policy.min_depth, 1);
        EXPECT_EQ(policy.depth_policy.max_depth, 15);
        EXPECT_EQ(policy.draft_tokens, 15);
    }
    CampaignPolicyAuthority authority;
    authority.retained = config;
    const auto result = runBenchmarkCampaign(campaign, authority, benchmark);
    ASSERT_TRUE(result.success) << result.failure_reason;
    EXPECT_EQ(result.completed_cells, 6u);
    EXPECT_EQ(authority.resets, 6);
    EXPECT_EQ(authority.publications, 6);
    EXPECT_EQ(authority.installed.depth_policy.mode, MTPDepthPolicyMode::Fixed);
    EXPECT_EQ(authority.installed.draft_tokens, 2);
    for (const auto index : {1u, 3u, 4u})
    {
        const auto &cell = campaign.cells()[index];
        std::ifstream input(campaign.outputDirectory() / (cell.id + ".json"));
        nlohmann::json record; input >> record;
        const auto &policy = record.at("request_policy");
        EXPECT_EQ(policy.at("mode"), "observe");
        EXPECT_TRUE(policy.at("enabled").get<bool>());
        EXPECT_EQ(policy.at("draft_tokens"), 15);
        EXPECT_EQ(policy.at("minimum_depth"), 1);
        EXPECT_EQ(policy.at("maximum_depth"), 15);
        EXPECT_EQ(policy.at("initial_depth"), cell.policy.depth_policy.initial_depth);
        EXPECT_EQ(policy.at("resolved_initial_depth"), index == 4u ? 2 : cell.policy.depth_policy.initial_depth);
        EXPECT_EQ(record.at("config").at("mtp_depth_policy"), "observe");
        EXPECT_EQ(record.at("config").at("mtp_initial_draft_tokens"), cell.policy.depth_policy.initial_depth);
        EXPECT_EQ(record.at("config").at("mtp_graph_capacity_draft_tokens"), 15);
        EXPECT_EQ(record.at("prompt").at("token_ids"), nlohmann::json::array({1, 2, 3, 4, 5}));
    }
    std::ifstream dynamic_input(campaign.outputDirectory() / "dynamic.json");
    nlohmann::json dynamic_record; dynamic_input >> dynamic_record;
    EXPECT_EQ(dynamic_record.at("request_policy").at("mode"), "dynamic");
    EXPECT_EQ(dynamic_record.at("request_policy").at("resolved_initial_depth"), 7);
    EXPECT_NE(OrchestrationConfigParser::getHelpText().find("off/fixed/observe/dynamic"), std::string::npos);
}

/** @brief Malformed Observe geometry fails canonical admission before any request/reset. */
TEST(Test__BenchmarkRunnerCPU, CampaignObserveRejectsMalformedOrUnadmittedBoundsBeforeRequest)
{
    for (const std::string fault : {"unknown", "missing", "zero-min", "reversed", "max16", "initial16",
                                   "below-min", "bool", "fraction", "string", "capacity", "window"})
    {
        SCOPED_TRACE(fault);
        CampaignFiles files;
        auto document = files.document();
        document["cells"].back()["mtp"] = {{"mode", "observe"}, {"minimum_depth", 1},
            {"maximum_depth", 15}, {"initial_depth", 3}};
        auto &mtp = document["cells"].back()["mtp"];
        if (fault == "unknown") mtp["depth"] = 3;
        if (fault == "missing") mtp.erase("initial_depth");
        if (fault == "zero-min") mtp["minimum_depth"] = 0;
        if (fault == "reversed") mtp["minimum_depth"] = 15, mtp["maximum_depth"] = 3;
        if (fault == "max16") mtp["maximum_depth"] = 16;
        if (fault == "initial16") mtp["initial_depth"] = 16;
        if (fault == "below-min") mtp["minimum_depth"] = 4;
        if (fault == "bool") mtp["initial_depth"] = true;
        if (fault == "fraction") mtp["initial_depth"] = 3.5;
        if (fault == "string") mtp["initial_depth"] = "3";
        auto config = files.write(document);
        if (fault == "capacity")
        {
            // Earlier cells are valid; only the later Observe ceiling exceeds admission.
            document["cells"] = nlohmann::json::array({document["cells"][0], document["cells"].back()});
            config = files.write(document);
            config.mtp.graph_capacity_draft_tokens = 3;
            config.mtp.draft_tokens = 3;
            config.mtp.depth_policy.max_depth = 3;
        }
        if (fault == "window") config.mtp.depth_policy.window_size = 0;
        auto inference = std::make_shared<MockOrchestratedDecodeRunner>();
        BenchmarkRunner benchmark(inference, createMockTokenizer());
        CampaignPolicyAuthority authority;
        EXPECT_THROW((void)prepareBenchmarkCampaign(config, benchmark), std::invalid_argument);
        EXPECT_EQ(authority.resets, 0);
        EXPECT_EQ(authority.publications, 0);
        EXPECT_EQ(inference->forwardCount(), 0);
        EXPECT_FALSE(std::filesystem::exists(files.directory / "results"));
    }
}

/** @brief Default stochastic capability specializes greedy law; real conflicts remain fatal. */
TEST(Test__BenchmarkRunnerCPU, CampaignUsesCanonicalSamplingSpecializationAndAllowsGenericScope)
{
    ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
    ScopedEnv warmups("LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "0");
    CampaignFiles files;
    auto document = files.document();
    document["cells"] = nlohmann::json::array({document["cells"][0], document["cells"][1]});
    auto config = files.write(document);
    config.mtp.verify_mode = MTPVerifyMode::SpeculativeSampling;
    BenchmarkRunner benchmark(std::make_shared<MockOrchestratedDecodeRunner>(), createMockTokenizer());
    const auto campaign = prepareBenchmarkCampaign(config, benchmark);
    CampaignPolicyAuthority authority;
    authority.retained = config; authority.generic_scope = true;
    const auto result = runBenchmarkCampaign(campaign, authority, benchmark);
    ASSERT_TRUE(result.success) << result.failure_reason;
    std::ifstream input(campaign.outputDirectory() / "off.json");
    nlohmann::json observed; input >> observed;
    EXPECT_EQ(observed.at("request_policy").at("verify_mode"), "greedy");
    EXPECT_EQ(observed.at("training_scope").at("tp_width"), 0);
    EXPECT_EQ(observed.at("training_scope_generic_reason"), "model_free");
    // A greedy-only capability may not be silently upgraded for stochastic MTP.
    CampaignFiles conflict;
    auto invalid = conflict.document();
    invalid["sampling"]["temperature"] = 0.7;
    invalid["sampling"]["top_k"] = 40;
    auto incompatible = conflict.write(invalid);
    incompatible.temperature = 0.7f; incompatible.top_k = 40;
    EXPECT_THROW((void)prepareBenchmarkCampaign(incompatible, benchmark), std::invalid_argument);
}

/** @brief Nested duplicate keys and typed scalar errors never launch a request. */
TEST(Test__BenchmarkRunnerCPU, CampaignRejectsDuplicateAndMalformedDocumentsBeforeRequest)
{
    CampaignFiles files;
    auto config = files.write(files.document());
    BenchmarkRunner benchmark(std::make_shared<MockOrchestratedDecodeRunner>(), createMockTokenizer());
    for (const std::string bytes : {std::string("{\"schema\":1,\"schema\":2}"), std::string("{")})
    {
        std::ofstream output(config.benchmark_campaign_path); output << bytes; output.close();
        EXPECT_THROW((void)prepareBenchmarkCampaign(config, benchmark), std::invalid_argument);
    }
    for (const auto &bad : {nlohmann::json(true), nlohmann::json(1.5), nlohmann::json("1")})
    {
        auto document = files.document(); document["cells"][1]["mtp"]["depth"] = bad;
        config = files.write(document);
        EXPECT_THROW((void)prepareBenchmarkCampaign(config, benchmark), std::invalid_argument);
    }
    EXPECT_FALSE(std::filesystem::exists(files.directory / "results"));
}

/** @test A rejected transaction cannot stand for its entire unaccepted draft suffix. */
TEST(Test__BenchmarkRunnerCPU, DraftAcceptanceUsesAttemptedTokensAcrossMeasuredJSON)
{
    auto runner = std::make_shared<MockStatsInferenceRunner>();
    // Four depth-five verifications accept5,5,1,1 drafts: twelve of twenty
    // attempts are accepted, while only two transactions reject a suffix.
    runner->snapshot.mtp_config_enabled = true;
    runner->snapshot.mtp_draft_steps = 20;
    runner->snapshot.mtp_accepted_tokens = 12;
    runner->snapshot.mtp_rejected_tokens = 2;
    runner->snapshot.mtp_verifier_runs = 4;
    runner->snapshot.mtp_verifier_token_count = 24;
    auto &request = runner->snapshot.mtp_request;
    request.enabled = true;
    request.draft_steps = 20;
    request.accepted_tokens = 12;
    request.rejected_tokens = 2;
    request.acceptance_rate = 0.6;
    BenchmarkRunner benchmark(runner, createMockTokenizer());
    OrchestrationConfig config;
    config.prompt = "Natural arithmetic evidence";
    config.n_predict = 1;
    config.temperature = 0;
    const auto result = benchmark.run(config);
    ASSERT_TRUE(result.success) << result.failure_reason;
    const auto document = nlohmann::json::parse(benchmarkResultToJsonString(result, &config));
    EXPECT_DOUBLE_EQ(document.at("mtp").at("acceptance_rate").get<double>(), 0.6);
    EXPECT_DOUBLE_EQ(document.at("mtp").at("request").at("acceptance_rate").get<double>(), 0.6);
    for (const auto &iteration : document.at("iterations"))
    {
        EXPECT_EQ(iteration.at("mtp").at("draft_steps"), 20);
        EXPECT_EQ(iteration.at("mtp").at("accepted_tokens"), 12);
        EXPECT_EQ(iteration.at("mtp").at("rejected_tokens"), 2);
        EXPECT_DOUBLE_EQ(iteration.at("mtp").at("acceptance_rate").get<double>(), 0.6);
    }
    BenchmarkResult ordinary;
    const auto zero = nlohmann::json::parse(benchmarkResultToJsonString(ordinary));
    EXPECT_DOUBLE_EQ(zero.at("mtp").at("acceptance_rate").get<double>(), 0.0);
}

namespace
{
    /** @return One legitimate finite scalar diagnostic request, with no model payload. */
    OrchestrationConfig traceBenchmarkConfig()
    {
        OrchestrationConfig config;
        config.benchmark_mode = true; config.prompt = "Hello world"; config.n_predict = 3;
        config.parallel = 1; config.mtp.enabled = true;
        config.mtp.depth_policy.min_samples = 4;
        return config;
    }

    /** @return A complete immutable serializer fixture, distinct from live controller proof. */
    sampling_math::MTPDepthTransactionTraceRecord traceSerializationFixture()
    {
        // Authored O3/L0/P2/Y3 at d3,A1: raw outgoing debt1, no stop.
        return {3u|(1u<<4)|(3u<<8)|(3u<<14)|(3u<<19)|(1u<<24)|(3u<<25)|(1u<<30),3,0};
    }

    /** @brief Reuse ordinary mock decode and publish exactly once at its terminal boundary. */
    class MockDepthTransactionTraceRunner final : public MockOrchestratedDecodeRunner
    {
    public:
        /** @param tokens Actual remaining request budget supplied by BenchmarkRunner. */
        void setDecodeStepTokenBudget(int tokens) override
        {
            MockOrchestratedDecodeRunner::setDecodeStepTokenBudget(tokens);
            remaining_ = tokens;
        }
        /** @return Ordinary mock output; journal is immutable terminal evidence only. */
        DecodeStepOutput decodeStepForBenchmark() override
        {
            auto result = MockOrchestratedDecodeRunner::decodeStepForBenchmark();
            if (remaining_ > 0 && result.tokens.size() == static_cast<std::size_t>(remaining_))
            {
                MTPDepthPolicyConfig policy;
                policy.mode = MTPDepthPolicyMode::Dynamic; policy.min_depth = 1; policy.max_depth = 5;
                policy.initial_depth = 3; policy.window_size = 4; policy.min_samples = 4;
                policy.cooldown_steps = 0; policy.promote_consecutive_windows = 1; policy.use_generated_policy = false;
                MTPDepthController owner(policy, 3);
                MTPPublicationWitness publication;
                if(!MTPPublicationWitness::fromCounts(3,0,2,false,&publication))
                    throw std::logic_error("Invalid authored serializer publication");
                publishCPUDepthTransactionTraceInitial(owner,3,publication,"CPU","measured");
                publishMTPDepthTransactionRecord(traceSerializationFixture(), 1, "CPU", "measured", "cpu_host");
                PerfStatsCollector::addCounter("mtp","grouped_outcome_host_state_publications",1.0,"decode",{},
                    {{"request_count","1"},{"accepted_state_count","2"},{"stopped_on_output","false"}});
                terminal_published_=true;
                PerfStatsCollector::addCounter("mtp", "output_tokens", 3.0, "decode", {},
                    {{"source", "committed_host_mtp_transaction"}});
                // A distinct direct-emission event belongs to general output
                // totals but has no verifier transaction/trace record.
                PerfStatsCollector::addCounter("mtp", "output_tokens", 2.0, "decode");
            }
            PerfStatsCollector::addCounter("mtp","grouped_outcome_host_state_publications.neighbor",99.0,"decode");
            PerfStatsCollector::addCounter("mtp","grouped_outcome_host_state_publications_neighbor",99.0,"decode");
            PerfStatsCollector::addCounter("mtp", "output_tokens.neighbor", 99.0, "decode");
            PerfStatsCollector::addCounter("mtp", "unrelated_journal_transaction", 1.0, "decode", "CPU");
            PerfStatsCollector::addCounter("mtp", "depth_transaction_trace.record.neighbor", 1.0, "decode", "CPU");
            return result;
        }
        /** @return Independently authored terminal snapshot, never summed from trace rows. */
        PrefixRuntimeStateSnapshot prefixStateProbe(
            const PrefixProbeCapturePolicy & = PrefixProbeCapturePolicy::fromEnvironment()) const override
        {
            PrefixRuntimeStateSnapshot value;value.initialized=true;value.primary_device=DeviceId::cpu();
            value.mtp_config_enabled=true;value.mtp_current_depth=3;value.mtp_min_depth=1;value.mtp_max_depth=5;
            value.mtp_verifier_runs=terminal_published_?1:0;value.mtp_draft_steps=terminal_published_?3:0;
            value.mtp_accepted_tokens=terminal_published_?1:0;value.mtp_rejected_tokens=terminal_published_?1:0;
            value.mtp_verifier_token_count=terminal_published_?4:0;return value;
        }
        /** @brief Reset mock request state while the real benchmark owns collector reset. */
        void clear_cache() override
        { MockOrchestratedDecodeRunner::clear_cache();terminal_published_=false; }
    private:
        int remaining_ = 0;
        bool terminal_published_ = false;
    };
}

/** @test Raw scope declarations fail before any prefill or decode request can execute. */
TEST(Test__BenchmarkRunnerCPU, DepthTransactionTraceRejectsNonFiniteOrBatchedRequestsBeforeExecution)
{
    for (int invalid_case = 0; invalid_case < 16; ++invalid_case)
    {
        SCOPED_TRACE(invalid_case);
        TerminalEvidencePolicyRestore restore;
        ScopedEnv journal("LLAMINAR_MTP_DEPTH_TRANSACTION_TRACE", "1");
        ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", invalid_case == 0 ? "2" : invalid_case == 1 ? "0" : "1");
        ScopedEnv warmups("LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", invalid_case == 2 ? "1" : invalid_case == 3 ? "-1" : "0");
        ScopedTerminalEvidenceCollection collection(true);
        auto config = traceBenchmarkConfig();
        if (invalid_case == 4) config.benchmark_mode = false;
        if (invalid_case == 5) config.serve_mode = true;
        if (invalid_case == 6) config.parallel = 2;
        if (invalid_case == 7) config.mtp.max_request_batch = 2;
        if (invalid_case == 8) config.n_predict = 0;
        if (invalid_case == 9) config.n_predict = 257;
        if (invalid_case == 10) config.mtp.enabled = false;
        if (invalid_case == 11) config.mtp.depth_policy.min_depth = 0;
        if (invalid_case == 12) config.mtp.draft_tokens = 16;
        if (invalid_case == 13) config.mtp.verify_mode = static_cast<MTPVerifyMode>(99);
        if (invalid_case == 14) config.mtp.depth_policy.mode = static_cast<MTPDepthPolicyMode>(99);
        if (invalid_case == 15) config.mtp.depth_policy.min_samples = 0;
        auto runner = std::make_shared<MockOrchestratedDecodeRunner>();
        BenchmarkRunner benchmark(runner, createMockTokenizer());
        const auto result = benchmark.run(config);
        EXPECT_FALSE(result.success);
        EXPECT_NE(result.failure_reason.find("fresh scalar bounded benchmark"), std::string::npos);
        EXPECT_EQ(runner->forwardCount(), 0); EXPECT_EQ(runner->decodeStepCalls(), 0);
    }
}

/** @test A journal cannot silently run without its required passive collector domain. */
TEST(Test__BenchmarkRunnerCPU, DepthTransactionTraceRequiresEnabledMTPCollectionBeforeExecution)
{
    for (const bool enabled : {false, true})
    {
        TerminalEvidencePolicyRestore restore;
        ScopedEnv journal("LLAMINAR_MTP_DEPTH_TRANSACTION_TRACE", "1");
        ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
        ScopedEnv warmups("LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "0");
        ScopedTerminalEvidenceCollection collection(enabled);
        ScopedEnv filter("LLAMINAR_PERF_STATS_FILTER", enabled ? "kernel" : "");
        mutableDebugEnv().reload();
        PerfStatsCollector::reloadConfigurationFromEnvironment(); // Environment mutation must republish the immutable collector policy.
        ASSERT_FALSE(PerfStatsCollector::isDomainEnabled("mtp"));
        auto runner = std::make_shared<MockOrchestratedDecodeRunner>();
        BenchmarkRunner benchmark(runner, createMockTokenizer());
        const auto result = benchmark.run(traceBenchmarkConfig());
        EXPECT_FALSE(result.success);
        EXPECT_NE(result.failure_reason.find("MTP depth-transaction trace"), std::string::npos);
        EXPECT_EQ(runner->forwardCount(), 0); EXPECT_EQ(runner->decodeStepCalls(), 0);
    }
}

/** @test The real measured reset and exact serializer own one journal request and no neighbors. */
TEST(Test__BenchmarkRunnerCPU, DepthTransactionTraceKeepsExactMeasuredRecordsAndDropsStaleNeighbors)
{
    TerminalEvidencePolicyRestore restore;
    ScopedEnv journal("LLAMINAR_MTP_DEPTH_TRANSACTION_TRACE", "1");
    ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
    ScopedEnv warmups("LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "0");
    ScopedTerminalEvidenceCollection collection(true);
    ScopedPrefillGraphRequiredSetting not_required(false);
    publishMTPDepthTransactionRecord(traceSerializationFixture(), 1, "CPU", "stale_before_measured_reset", "cpu_host");
    PerfStatsCollector::addCounter("mtp", "output_tokens", 99.0, "decode");
    PerfStatsCollector::addCounter("mtp","grouped_outcome_host_state_publications",99.0,"decode",{},
        {{"request_count","1"},{"accepted_state_count","15"},{"stopped_on_output","true"}});
    auto runner = std::make_shared<MockDepthTransactionTraceRunner>();
    BenchmarkRunner benchmark(runner, createMockTokenizer());
    auto config = traceBenchmarkConfig();config.n_predict=3;
    const auto result = benchmark.run(config);
    ASSERT_TRUE(result.success) << result.failure_reason;
    ASSERT_EQ(result.measurement_iterations, 1); ASSERT_EQ(result.warmup_iterations, 0);
    const auto document = nlohmann::json::parse(benchmarkResultToJsonString(result, &config));
    const auto &stats = document.at("perf_stats");
    EXPECT_NE(std::find(stats.at("filters").begin(), stats.at("filters").end(),
        "mtp.depth_transaction_trace.record"), stats.at("filters").end());
    EXPECT_EQ(std::find(stats.at("filters").begin(), stats.at("filters").end(), "mtp"), stats.at("filters").end());
    int records = 0;
    for (const auto &row : stats.at("records"))
    {
        if (row.at("domain") != "mtp") continue;
        ++records;
        if(row.at("name")=="grouped_outcome_host_state_publications")
        {
            EXPECT_EQ(row.at("count"),1);EXPECT_EQ(row.at("value"),1.0);
            EXPECT_EQ(row.at("tags").at("request_count"),"1");
            EXPECT_EQ(row.at("tags").at("accepted_state_count"),"2");
            EXPECT_EQ(row.at("tags").at("stopped_on_output"),"false");
            continue; // Independent publisher ledger, never inferred from the trace.
        }
        if (row.at("name") == "output_tokens")
        {
            EXPECT_EQ(row.at("count"), 1);
            const auto tags=row.at("tags").get<PerfStatsCollector::Tags>();
            EXPECT_EQ(row.at("value"), tags.empty() ? 2.0 : 3.0);
            if (!tags.empty()) EXPECT_EQ(tags.at("source"), "committed_host_mtp_transaction");
            continue; // Both real metric groups survive; only tagged work is a trace witness.
        }
        EXPECT_EQ(row.at("count"), 1); EXPECT_EQ(row.at("value"), 1.0);
        const auto &tags = row.at("tags");
        EXPECT_EQ(tags.at("observation_identity"), "measured");
        EXPECT_EQ(tags.at("authority"), "cpu_host");
        if (row.at("name") == "depth_transaction_trace.initial")
        {
            const auto policy = nlohmann::json::parse(tags.at("policy_json").get<std::string>());
            EXPECT_EQ(policy.at("schema"), "llaminar.mtp.cpu_depth_transaction_trace_initial.v3");
            EXPECT_FALSE(policy.at("initial_incoming_debt").get<bool>());
            EXPECT_EQ(policy.at("initial_depth"), 3);
        }
        else
        {
            EXPECT_EQ(row.at("name"), "depth_transaction_trace.record");
            EXPECT_EQ(tags.at("transaction_count"), "1");
            EXPECT_EQ(tags.at("accepted_prefix"), "1"); EXPECT_EQ(tags.at("post_depth"), "3");
            EXPECT_EQ(tags.at("incoming_debt"),"false");EXPECT_EQ(tags.at("outgoing_debt"),"true");
            EXPECT_EQ(tags.at("model_stopped"),"false");
            EXPECT_EQ(tags.at("response_token_count"), "-1");
            EXPECT_EQ(tags.at("response_token_count_valid"), "false");
            EXPECT_EQ(tags.at("token_witness"), "3");
            EXPECT_EQ(tags.at("token_witness_scope"), "cpu_transaction_emitted");
        }
    }
    EXPECT_EQ(records,5);
    EXPECT_NE(std::find(stats.at("filters").begin(),stats.at("filters").end(),
        "mtp.grouped_outcome_host_state_publications"),stats.at("filters").end());
    for(const auto &entry:stats.at("records"))
        EXPECT_TRUE(entry.at("name").get<std::string>().find("neighbor")==std::string::npos);
    const auto raw = PerfStatsCollector::snapshot({"mtp"});
    EXPECT_TRUE(std::any_of(raw.begin(), raw.end(), [](const auto &row)
        { return row.name == "depth_transaction_trace.record.neighbor"; }));
    EXPECT_TRUE(std::any_of(raw.begin(), raw.end(), [](const auto &row)
        { return row.name == "unrelated_journal_transaction"; }));
}

/** @test Direct decode refuses an unbounded journal before initialization or model work. */
TEST(Test__BenchmarkRunnerCPU, DepthTransactionTraceDirectDecodeRequiresActualRemainingBudget)
{
    TerminalEvidencePolicyRestore restore;
    ScopedEnv journal("LLAMINAR_MTP_DEPTH_TRANSACTION_TRACE", "1");
    mutableDebugEnv().reload();
    OrchestrationRunner runner(traceBenchmarkConfig(), nullptr);
    for (int budget : {-1, 0, 257})
    {
        runner.setDecodeStepTokenBudget(budget);
        const auto result = runner.decodeStep();
        EXPECT_NE(result.error.find("explicit remaining token budget1..256"), std::string::npos);
    }
    for (int budget : {1, 256})
    {
        runner.setDecodeStepTokenBudget(budget);
        EXPECT_EQ(runner.decodeStep().error, "Runner not initialized");
    }
}

/** @test Actual canonical benchmark JSON preserves independent utility event totals. */
TEST(Test__BenchmarkRunnerCPU, UtilityProbeCountersSurviveCanonicalJSON)
{
    BenchmarkResult result;
    result.prefix_state.mtp_depth_policy_utility_probes=7;
    result.prefix_state.mtp_depth_policy_utility_keeps=3;
    result.prefix_state.mtp_depth_policy_utility_returns=2;
    const auto doc=nlohmann::json::parse(benchmarkResultToJsonString(result));
    EXPECT_EQ(doc.at("mtp").at("depth_policy_utility_probes"),7);
    EXPECT_EQ(doc.at("mtp").at("depth_policy_utility_keeps"),3);
    EXPECT_EQ(doc.at("mtp").at("depth_policy_utility_returns"),2);
}

/** @test A committed verifier witness cannot absorb untraced direct output. */
TEST(Test__BenchmarkRunnerCPU, PublicationV3CPUWitnessSeparatesVerifierProgressAndDirectOutputs)
{
    TerminalEvidencePolicyRestore restore;
    ScopedEnv trace("LLAMINAR_MTP_DEPTH_TRANSACTION_TRACE", "1");
    ScopedEnv iterations("LLAMINAR_BENCHMARK_ITERATIONS", "1");
    ScopedEnv warmups("LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", "0");
    ScopedTerminalEvidenceCollection collection(true);
    ScopedPrefillGraphRequiredSetting not_required(false);
    auto runner=std::make_shared<MockDepthTransactionTraceRunner>();
    BenchmarkRunner benchmark(runner,createMockTokenizer());
    auto config=traceBenchmarkConfig();config.n_predict=3;
    const auto result=benchmark.run(config);ASSERT_TRUE(result.success)<<result.failure_reason;
    const auto doc=nlohmann::json::parse(benchmarkResultToJsonString(result,&config));
    double general_output=0,verifier_output=0;std::uint64_t verifier_events=0,published_states=0,publication_events=0;
    for(const auto &row:doc.at("perf_stats").at("records"))
    {
        if(row.at("domain")!="mtp")continue;
        if(row.at("name")=="grouped_outcome_host_state_publications")
        {
            EXPECT_EQ(row.at("value"),row.at("count"));
            EXPECT_EQ(row.at("tags").at("request_count"),"1");
            EXPECT_EQ(row.at("tags").at("stopped_on_output"),"false");
            const auto count=row.at("count").get<std::uint64_t>();
            publication_events+=count;
            published_states+=count*std::stoull(row.at("tags").at("accepted_state_count").get<std::string>());
            continue;
        }
        if(row.at("name")!="output_tokens")continue;
        general_output+=row.at("value").get<double>();
        if(row.at("tags").value("source",std::string{})=="committed_host_mtp_transaction")
        {
            verifier_output+=row.at("value").get<double>();
            verifier_events+=row.at("count").get<std::uint64_t>();
        }
    }
    EXPECT_EQ(general_output,5); // General physical metric is unchanged.
    EXPECT_EQ(verifier_output,3);EXPECT_EQ(verifier_events,1u);
    EXPECT_EQ(published_states,2u);EXPECT_EQ(publication_events,1u);
    EXPECT_EQ(doc.at("mtp").at("verifier_runs"),publication_events);
    EXPECT_EQ(publication_events,verifier_events);EXPECT_NE(verifier_output,published_states);
    EXPECT_NE(general_output,verifier_output); // Only this tagged value can author CPU terminal.emitted_tokens.
}

/** @test Benchmark JSON retains the same complete original resolved configuration, not a sampling-only projection. */
TEST(Test__BenchmarkRunnerCPU, RuntimeConfigurationUsesOriginalCanonicalSerializer)
{
    llaminar2::OrchestrationConfig config;
    config.model_path="/original/model.gguf";
    config.mtp.graph_capacity_draft_tokens=15;
    config.ngram_table_policy.storage=ImmutableRowStoragePreference::AdaptiveVRAMRAMSSD;
    config.benchmark_mode=true;
    const llaminar2::BenchmarkResult result{};
    const auto document=nlohmann::json::parse(llaminar2::benchmarkResultToJsonString(result,&config));
    EXPECT_EQ(document.at("runtime_configuration"),
        nlohmann::json::parse(llaminar2::serializeOrchestrationConfig(config)));
    EXPECT_FALSE(nlohmann::json::parse(llaminar2::benchmarkResultToJsonString(result)).contains("runtime_configuration"));
}

/** @test `--config` restores the original input from a report, without the state the runner resolved from it. */
TEST(Test__BenchmarkRunnerCPU, LaunchConfigurationRestoresTheOriginalInputThroughConfigOption)
{
    const auto parse = [](std::vector<std::string> arguments) {
        arguments.insert(arguments.begin(), "llaminar2");
        std::vector<char *> argv;
        for (auto &argument : arguments) argv.push_back(argument.data());
        return OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
    };
    auto launch = parse({"-m", "/original/model.gguf", "-c", "4096", "-n", "256", "-t", "0", "-s", "42",
        "--expert-tier", "native=rocm:0,rocm:1,rocm:2,rocm:3;priority=0;scope=rank_local;expert_compute=tensor-sharded",
        "--mtp", "--mtp-depth-policy", "dynamic"});
    launch.benchmark_mode = launch.local_requests = true;
    auto resolved = launch;
    auto plan = std::make_shared<MoERoutedExpertPlacementPlan>(*launch.moe_routed_expert_plan);
    plan->observed_route_transport = MoEOverlayNodeLocalRouteTransportPolicy{
        .ordinary_prefill = MoEOverlayNodeLocalRouteTransport::MappedSparse,
        .decode = MoEOverlayNodeLocalRouteTransport::MappedSparse};
    resolved.moe_routed_expert_plan = std::move(plan);

    const auto report = nlohmann::json::parse(benchmarkResultToJsonString(BenchmarkResult{}, &resolved, &launch));
    EXPECT_EQ(report.at("runtime_configuration"), nlohmann::json::parse(serializeOrchestrationConfig(resolved)));
    CampaignFiles files;
    const auto path = (files.directory / "launch.json").string();
    std::ofstream(path) << report.at("launch_configuration").dump();
    auto replay = parse({"--config", path});
    EXPECT_EQ(replay.config_file_path, path);
    replay.config_file_path = launch.config_file_path;
    EXPECT_EQ(serializeOrchestrationConfig(replay), serializeOrchestrationConfig(launch));
    EXPECT_FALSE(replay.moe_routed_expert_plan->observed_route_transport);
}

/** @brief Original frozen natural text is tokenized once and reused by repeated requests. */
TEST(Test__BenchmarkRunnerCPU, CampaignFrozenHistoryPreservesExactNaturalTokens)
{
    CampaignFiles files;
    auto document = files.document();
    document["prompts"][0]["frozen_history"] = {
        {"schema", "llaminar.benchmark-frozen-history.v1"}, {"corpus_manifest_digest", std::string(64, 'a')},
        {"source_digest", std::string(64, 'b')}, {"canonical_cell", "original.ProductionParity/Off"},
        {"history_id", "original-nine"}, {"context_group", "short"}, {"prompt_ids", {1, 2, 3, 4, 5}}};
    auto inference = std::make_shared<MockOrchestratedDecodeRunner>();
    auto tokenizer = createMockTokenizer();
    EXPECT_CALL(*tokenizer, encode("Natural input stays intact.\n", false, false))
        .Times(1).WillOnce(Return(std::vector<int>{1, 2, 3, 4, 5}));
    BenchmarkRunner benchmark(inference, tokenizer);
    const auto campaign = prepareBenchmarkCampaign(files.write(document), benchmark);
    EXPECT_EQ(campaign.prompts().size(), 1u);
    EXPECT_EQ(campaign.cells().size(), 17u);
    EXPECT_EQ(inference->forwardCount(), 0);
}

/** @brief Provenance/token errors reject the complete campaign before any request or output. */
TEST(Test__BenchmarkRunnerCPU, CampaignFrozenHistoryRejectsMismatchesAndUnknownProvenance)
{
    for (const auto *fault : {"tokens", "schema", "unknown", "digest", "duplicate", "source", "partial"})
    {
        SCOPED_TRACE(fault);
        CampaignFiles files;
        auto document = files.document();
        document["prompts"][0]["frozen_history"] = {
            {"schema", "llaminar.benchmark-frozen-history.v1"}, {"corpus_manifest_digest", std::string(64, 'a')},
            {"source_digest", std::string(64, 'b')}, {"canonical_cell", "original.ProductionParity/Off"},
            {"history_id", "original-nine"}, {"context_group", "short"}, {"prompt_ids", {1, 2, 3, 4, 5}}};
        auto &provenance = document["prompts"][0]["frozen_history"];
        const std::string reason(fault);
        if (reason == "tokens") provenance["prompt_ids"][0] = 99;
        if (reason == "schema") provenance["schema"] = "future";
        if (reason == "unknown") provenance["invented"] = true;
        if (reason == "digest") provenance["source_digest"] = "bad";
        if (reason == "duplicate" || reason == "source" || reason == "partial")
        {
            auto alias = document["prompts"][0];
            alias["id"] = "alias";
            if (reason == "source") alias["frozen_history"]["canonical_cell"] = "foreign.ProductionParity/Off";
            if (reason == "partial") alias.erase("frozen_history");
            document["prompts"].push_back(alias);
        }
        auto inference = std::make_shared<MockOrchestratedDecodeRunner>();
        BenchmarkRunner benchmark(inference, createMockTokenizer());
        EXPECT_THROW((void)prepareBenchmarkCampaign(files.write(document), benchmark), std::invalid_argument);
        EXPECT_EQ(inference->forwardCount(), 0);
        EXPECT_FALSE(std::filesystem::exists(files.directory / "results"));
    }
}

/** @brief Actual terminal snapshots retain distinct native windows and never infer differences. */
TEST(Test__BenchmarkRunnerCPU, CampaignLookupTerminalBracketsPreserveOriginalScopes)
{
    ScopedTerminalEvidenceCollection collection(true);
    ScopedPrefillGraphRequiredSetting not_required(false);
    auto runner = std::make_shared<MockImmutableLookupEvidenceRunner>();
    BenchmarkRunner benchmark(runner, createMockTokenizer());
    benchmark.setPostWarmupCallback([&] { runner->beginMeasuredObservations(); });
    OrchestrationConfig config;
    config.prompt = "Hello world";
    config.n_predict = 3;
    config.mtp.enabled = true;
    auto result = benchmark.run(config);
    ASSERT_TRUE(result.success) << result.failure_reason;
    ASSERT_FALSE(result.iterations.empty());
    const auto document = nlohmann::json::parse(benchmarkResultToJsonString(result, &config));
    for (const auto &iteration : document.at("iterations"))
    {
        const auto &observation = iteration.at("lookup_terminal_observation");
        EXPECT_EQ(observation.at("schema"), "llaminar.benchmark.lookup-terminal-bracket.v1");
        EXPECT_FALSE(observation.at("counter_delta_inferred").get<bool>());
        EXPECT_TRUE(observation.at("collection_enabled").get<bool>());
        ASSERT_FALSE(observation.at("after_request").empty());
        for (const auto &row : observation.at("after_request"))
        {
            EXPECT_EQ(row.at("phase"), "generation_terminal");
            EXPECT_NE(row.at("name"), "retained_remote_native_enqueues");
            EXPECT_TRUE(row.contains("tags"));
            EXPECT_TRUE(row.contains("count"));
            EXPECT_TRUE(row.contains("sequence_minimum_words"));
        }
    }
    // A serializer control preserves exact local authority/window/sequence even
    // when the next native observation has a smaller value. It grants no native
    // execution proof and must not subtract service/controller/local windows.
    PerfStatRecord local;
    local.domain = "ngram_lookup"; local.name = "local_read_original_ids";
    local.phase = "generation_terminal"; local.device = "ROCm:1";
    local.tags = {{"authority", "completed_local_hot_terminal"}, {"storage_identity", "42"},
        {"window", "lifetime_delta"}, {"unit", "original_ids"}};
    local.count = 7; local.value = 100; local.sequence_word_count = 2;
    local.sequence_digest_lo = 123; local.sequence_digest_hi = 456;
    local.sequence_minimum_words = {3, 4}; local.sequence_maximum_words = {5, 6};
    auto &bracket = result.iterations.front().lookup_terminal;
    bracket.before_request = {local};
    local.value = 2; local.count = 1;
    bracket.after_request = {local};
    const auto retained = nlohmann::json::parse(benchmarkResultToJsonString(result, &config))
        .at("iterations")[0].at("lookup_terminal_observation");
    EXPECT_EQ(retained.at("before_request")[0].at("value"), 100);
    EXPECT_EQ(retained.at("after_request")[0].at("value"), 2);
    EXPECT_EQ(retained.at("after_request")[0].at("tags"), nlohmann::json(local.tags));
    EXPECT_EQ(retained.at("after_request")[0].at("sequence_digest_lo"), 123);
    EXPECT_EQ(retained.at("after_request")[0].at("sequence_minimum_words"), nlohmann::json::array({3, 4}));
}

namespace
{
    /**
     * @brief Deterministic mock runner exercising B = 1..8 permuted slots,
     * staggered arrivals/finishes, unequal acceptance depths, and timed bursts.
     */
    class MockStaggeredBurstyDecodeRunner : public MockCPUInferenceRunner
    {
    public:
        struct ScriptedStep
        {
            std::vector<std::vector<int32_t>> tokens_by_request;
            std::vector<bool> complete_by_request;
            int sleep_ms = 0;
        };

        explicit MockStaggeredBurstyDecodeRunner(
            int batch_size,
            std::vector<ScriptedStep> script)
            : batch_size_(batch_size), script_(std::move(script))
        {
        }

        bool supportsDecodeStep() const override { return true; }

        bool supportsPrefillBatchForBenchmark(int request_batch) const override
        {
            return request_batch > 1 && request_batch == batch_size_;
        }

        bool prefillBatchForBenchmark(
            const std::vector<std::vector<int>> &token_batches) override
        {
            return static_cast<int>(token_batches.size()) == batch_size_;
        }

        bool supportsDecodeStepBatchForBenchmark(int request_batch) const override
        {
            return request_batch > 1 && request_batch == batch_size_;
        }

        void setDecodeSamplingParams(const SamplingParams &) override {}
        void setDecodeStepTokenBudget(int max_tokens) override { budget_ = max_tokens; }

        DecodeStepOutput decodeStepForBenchmark() override
        {
            if (batch_size_ != 1)
                return DecodeStepOutput{{}, false, "unexpected scalar step for batched runner"};
            if (step_index_ >= script_.size())
                return DecodeStepOutput{{}, true, ""};
            const auto &step = script_[step_index_++];
            if (step.sleep_ms > 0)
                std::this_thread::sleep_for(std::chrono::milliseconds(step.sleep_ms));
            const bool done = !step.complete_by_request.empty() && step.complete_by_request[0];
            return DecodeStepOutput{step.tokens_by_request[0], done, ""};
        }

        DecodeBatchStepOutput decodeBatchStepForBenchmark(int request_batch) override
        {
            if (request_batch != batch_size_)
                return DecodeBatchStepOutput{{}, {}, "unexpected batch width"};
            if (step_index_ >= script_.size())
            {
                return DecodeBatchStepOutput{
                    std::vector<std::vector<int32_t>>(static_cast<size_t>(batch_size_)),
                    std::vector<bool>(static_cast<size_t>(batch_size_), true),
                    ""};
            }
            const auto &step = script_[step_index_++];
            if (step.sleep_ms > 0)
                std::this_thread::sleep_for(std::chrono::milliseconds(step.sleep_ms));
            return DecodeBatchStepOutput{
                step.tokens_by_request,
                step.complete_by_request,
                ""};
        }

        bool maybeApplyDecodeBoundaryMaintenance(uint64_t) override { return true; }

        void clear_cache() override
        {
            MockCPUInferenceRunner::clear_cache();
            step_index_ = 0;
        }

    private:
        int batch_size_ = 1;
        int budget_ = 0;
        size_t step_index_ = 0;
        std::vector<ScriptedStep> script_;
    };
    struct ScopedRuntimeDebugIterations
    {
        std::optional<ScopedEnv> warmup_env;
        std::optional<ScopedEnv> iter_env;
        ScopedRuntimeDebugIterations(const char *warmups, const char *iters)
        {
            warmup_env.emplace("LLAMINAR_BENCHMARK_WARMUP_ITERATIONS", warmups);
            iter_env.emplace("LLAMINAR_BENCHMARK_ITERATIONS", iters);
            mutableDebugEnv().runtime_debug.reload();
        }
        ~ScopedRuntimeDebugIterations()
        {
            iter_env.reset();
            warmup_env.reset();
            mutableDebugEnv().runtime_debug.reload();
        }
    };
} // namespace

TEST(Test__BenchmarkRunnerCPU, RetainsAllActiveSlotTokensAcrossB1To8WithPermutedStaggeredUnequalDepths)
{
    ScopedRuntimeDebugIterations iter_guard("0", "2");

    for (int B = 1; B <= 8; ++B)
    {
        // Build a permuted slot identity mapping so slot indices != logical ids.
        std::vector<int> slot_identity(static_cast<size_t>(B), 0);
        for (int r = 0; r < B; ++r)
            slot_identity[static_cast<size_t>(r)] = (B - 1 - r) * 100 + 17;

        std::vector<std::vector<int32_t>> expected_by_slot(static_cast<size_t>(B));
        std::vector<MockStaggeredBurstyDecodeRunner::ScriptedStep> script;
        constexpr int kSteps = 4;
        for (int s = 0; s < kSteps; ++s)
        {
            MockStaggeredBurstyDecodeRunner::ScriptedStep step;
            step.tokens_by_request.resize(static_cast<size_t>(B));
            step.complete_by_request.assign(static_cast<size_t>(B), false);
            for (int r = 0; r < B; ++r)
            {
                const size_t idx = static_cast<size_t>(r);
                // Staggered arrival on odd slots (emit 0 on step 0), unequal
                // acceptance depths (1..4), and staggered early completion on
                // slot B-1 at step 2 when B > 1.
                const bool delayed_arrival = (B > 1 && (r % 2 == 1) && s == 0);
                const bool already_finished = (B > 1 && r == B - 1 && s > 2);
                const bool finish_now = (B > 1 && r == B - 1 && s == 2);
                if (delayed_arrival || already_finished)
                    continue;

                const int depth = 1 + ((r + s) % 4);
                for (int k = 0; k < depth; ++k)
                {
                    const int32_t tok = static_cast<int32_t>(
                        slot_identity[idx] + static_cast<int>(expected_by_slot[idx].size()));
                    step.tokens_by_request[idx].push_back(tok);
                    expected_by_slot[idx].push_back(tok);
                }
                if (finish_now)
                    step.complete_by_request[idx] = true;
            }
            script.push_back(std::move(step));
        }

        // Request budget large enough for every scripted slot sequence.
        int max_slot_tokens = 0;
        int total_expected_tokens = 0;
        for (const auto &seq : expected_by_slot)
        {
            max_slot_tokens = std::max(max_slot_tokens, static_cast<int>(seq.size()));
            total_expected_tokens += static_cast<int>(seq.size());
        }
        // Final completion step for slots that haven't hit n_predict yet.
        MockStaggeredBurstyDecodeRunner::ScriptedStep tail_complete;
        tail_complete.tokens_by_request.resize(static_cast<size_t>(B));
        tail_complete.complete_by_request.assign(static_cast<size_t>(B), true);
        script.push_back(std::move(tail_complete));

        auto runner = std::make_shared<MockStaggeredBurstyDecodeRunner>(B, std::move(script));
        BenchmarkRunner benchmark(runner, createMockTokenizer());

        OrchestrationConfig config;
        config.prompt = "Hello world";
        config.n_predict = max_slot_tokens;
        config.mtp.enabled = true;
        config.parallel = B;

        const BenchmarkResult result = benchmark.run(config);
        ASSERT_TRUE(result.success) << "B=" << B << ": " << result.failure_reason;
        EXPECT_EQ(result.decode_tokens, total_expected_tokens) << "B=" << B;
        ASSERT_EQ(result.generated_token_ids_by_request.size(), static_cast<size_t>(B));
        EXPECT_EQ(result.generated_token_ids, expected_by_slot[0]);
        for (int r = 0; r < B; ++r)
        {
            EXPECT_EQ(
                result.generated_token_ids_by_request[static_cast<size_t>(r)],
                expected_by_slot[static_cast<size_t>(r)])
                << "B=" << B << " slot=" << r;
        }

        ASSERT_EQ(result.iterations.size(), 2u);
        const auto doc = nlohmann::json::parse(benchmarkResultToJsonString(result, &config));
        ASSERT_EQ(doc.at("generated_token_ids_by_request").size(), static_cast<size_t>(B));
        for (int r = 0; r < B; ++r)
        {
            EXPECT_EQ(
                doc.at("generated_token_ids_by_request")[static_cast<size_t>(r)]
                    .get<std::vector<int32_t>>(),
                expected_by_slot[static_cast<size_t>(r)]);
        }
        for (const auto &iter_json : doc.at("iterations"))
        {
            ASSERT_EQ(
                iter_json.at("generated_token_ids_by_request").size(),
                static_cast<size_t>(B));
            for (int r = 0; r < B; ++r)
            {
                EXPECT_EQ(
                    iter_json.at("generated_token_ids_by_request")[static_cast<size_t>(r)]
                        .get<std::vector<int32_t>>(),
                    expected_by_slot[static_cast<size_t>(r)]);
            }
        }
    }
}

TEST(Test__BenchmarkRunnerCPU, SeparatesVisibleEmissionITLFromPerRequestTPOTUnderBurstyAndStaggeredSteps)
{
    ScopedRuntimeDebugIterations iter_guard("0", "1");

    // 1. Scalar bursty MTP (B = 1): 4 tokens emitted together after an 8 ms step,
    //    then 1 token after a 2 ms step. ITL must report 2 visible emissions
    //    (max >= 7 ms), NEVER smeared to 8/4 = 2 ms, while TPOT reports 5
    //    per-token amortized samples (~2 ms mean).
    {
        std::vector<MockStaggeredBurstyDecodeRunner::ScriptedStep> scalar_script = {
            {{{10, 11, 12, 13}}, {false}, /*sleep_ms=*/8},
            {{{14}}, {true}, /*sleep_ms=*/2},
        };
        auto runner = std::make_shared<MockStaggeredBurstyDecodeRunner>(1, std::move(scalar_script));
        BenchmarkRunner benchmark(runner, createMockTokenizer());

        OrchestrationConfig config;
        config.prompt = "Hello world";
        config.n_predict = 5;
        config.mtp.enabled = true;
        config.parallel = 1;

        const BenchmarkResult result = benchmark.run(config);
        ASSERT_TRUE(result.success) << result.failure_reason;
        EXPECT_EQ(result.decode_inter_token_latency_ms.samples, 2u)
            << "ITL must count visible emission steps, not smear across burst tokens";
        EXPECT_EQ(result.decode_tpot_ms.samples, 5u)
            << "TPOT must cover every emitted token";
        EXPECT_GT(result.decode_inter_token_latency_ms.max_ms,
                  result.decode_tpot_ms.mean_ms * 2.5)
            << "Burst step wait (~8 ms) must remain visible in ITL rather than smeared to TPOT (~2 ms)";
        ASSERT_EQ(result.decode_tpot_by_request_ms.size(), 1u);
        EXPECT_NEAR(result.decode_tpot_by_request_ms[0], result.decode_tpot_ms.mean_ms, 0.25);

        const auto doc = nlohmann::json::parse(benchmarkResultToJsonString(result, &config));
        EXPECT_EQ(doc.at("inter_token_latency_ms").at("samples"), 2u);
        EXPECT_EQ(doc.at("tpot_ms").at("samples"), 5u);
        EXPECT_GT(doc.at("inter_token_latency_ms").at("max").get<double>(),
                  doc.at("tpot_ms").at("mean").get<double>() * 2.5);
    }

    // 2. Batched staggered & unequal acceptance depths (B = 3):
    //    Step 1 (6 ms): slot 0 emits 4 tokens, slot 1 emits 0 (staggered), slot 2 emits 1.
    //    Step 2 (6 ms): slot 0 emits 1 token,  slot 1 emits 2 tokens,     slot 2 finishes (0).
    //    - Slot 1 waits across BOTH steps (~12 ms) before its first visible emission.
    //    - Per-request TPOT must NOT divide by aggregate batch tokens (5 + 3 = 8):
    //      slot 0 (~12/5 = 2.4 ms), slot 1 (~12/2 = 6.0 ms), slot 2 (~6/1 = 6.0 ms).
    {
        std::vector<MockStaggeredBurstyDecodeRunner::ScriptedStep> batch_script = {
            {{{100, 101, 102, 103}, {}, {300}}, {false, false, true}, /*sleep_ms=*/6},
            {{{104}, {200, 201}, {}}, {true, true, true}, /*sleep_ms=*/6},
        };
        auto runner = std::make_shared<MockStaggeredBurstyDecodeRunner>(3, std::move(batch_script));
        BenchmarkRunner benchmark(runner, createMockTokenizer());

        OrchestrationConfig config;
        config.prompt = "Hello world";
        config.n_predict = 5;
        config.mtp.enabled = true;
        config.parallel = 3;

        const BenchmarkResult result = benchmark.run(config);
        ASSERT_TRUE(result.success) << result.failure_reason;
        // 4 visible emissions across slots: slot0@step1, slot2@step1, slot0@step2, slot1@step2.
        EXPECT_EQ(result.decode_inter_token_latency_ms.samples, 4u);
        EXPECT_EQ(result.decode_tpot_ms.samples, 8u);
        // Slot 1 waited through both ~6 ms steps (~12 ms), exceeding a single step.
        EXPECT_GT(result.decode_inter_token_latency_ms.max_ms, 10.0);
        ASSERT_EQ(result.decode_tpot_by_request_ms.size(), 3u);
        // Slot 0 emitted 5 tokens over ~12 ms (~2.4 ms/tok); slot 1 emitted 2 over ~12 ms (~6 ms/tok).
        EXPECT_LT(result.decode_tpot_by_request_ms[0], result.decode_tpot_by_request_ms[1] * 0.65);
        // Legacy aggregate decode_latency_mean_ms divides step by total batch tokens (~12/8 = 1.5 ms),
        // strictly smaller than true per-request TPOT (~3.75 ms) and visible ITL (~7.5 ms).
        EXPECT_GT(result.decode_tpot_ms.mean_ms, result.decode_latency_mean_ms * 1.5);
        EXPECT_GT(result.decode_inter_token_latency_ms.mean_ms, result.decode_tpot_ms.mean_ms * 1.5);

        const auto doc = nlohmann::json::parse(benchmarkResultToJsonString(result, &config));
        ASSERT_EQ(doc.at("tpot_ms").at("by_request").size(), 3u);
        ASSERT_EQ(doc.at("generated_token_ids_by_request").size(), 3u);
        EXPECT_EQ(doc.at("generated_token_ids_by_request")[0],
                  nlohmann::json::array({100, 101, 102, 103, 104}));
        EXPECT_EQ(doc.at("generated_token_ids_by_request")[1],
                  nlohmann::json::array({200, 201}));
        EXPECT_EQ(doc.at("generated_token_ids_by_request")[2],
                  nlohmann::json::array({300}));
    }
}
