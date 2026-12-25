/**
 * @file Test__RankOrchestrator.cpp
 * @brief Unit tests for RankOrchestrator mocks and interface contract
 * @author David Sanftenberg
 * @date January 2026
 *
 * Tests the mock implementations used for testing RankOrchestrator
 * coordination logic. The mocks enable testing LOCAL tensor parallelism
 * coordination without real devices.
 *
 * The actual RankOrchestrator is exercised with injected participant runners,
 * including prefix admission/restore, MTP, and collective ownership contracts.
 * Snapshot regressions check producer-owned column partitions and complete
 * publications independently of a model schema's default partial-sum layout.
 * Main host output capacity is checked independently of context length; the
 * all-position verifier owns a separate, explicitly requested output surface.
 * Explicit query-KV regressions use real passive DGO graph configuration and
 * retained mock publications to verify original-head subset assembly for1..8.
 * Resident-condition regressions also prove that diagnostic host logits belong
 * to the completed forward, while device-only execution performs no gather.
 * Global pipeline completion replay proves failed native family construction
 * or stage ownership cannot publish the shared model gate or release sources.
 */

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "../../../SourceShardReader.h"
#include "execution/local_execution/orchestrators/IInferenceRunner.h"
#include "execution/local_execution/orchestrators/RankOrchestrator.h"
#include "execution/debug/TPSnapshot.h"
#include "execution/local_execution/orchestrators/DeviceGraphOrchestrator.h"
#include "models/qwen/QwenStandardGraph.h"
#include "execution/config/KVHeadConsumerGeometry.h"
#include "execution/moe/MoEOverlayInferenceTransactionService.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"
#include "execution/mtp/MTPSpecStateContract.h"
#include "collective/ILocalTPContext.h"
#include "backends/GlobalDeviceAddress.h"
#include "config/OrchestrationConfig.h"
#include "tensors/Tensors.h"
#include "loaders/PreparedWeightStore.h"
#include "execution/runner/PreparedPipelineGraphMaterialization.h"
#include "mocks/MockModelLoader.h"
#include "utils/DebugEnv.h"
#include "mocks/MockModelContext.h"
#include "utils/TestTensorFactory.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <set>
#include <optional>
#include <thread>
#include <unordered_map>
#include <vector>
#include <memory>
#include <stdexcept>
#include <utility>
#include <type_traits>

using namespace llaminar2;

/** @test Native rank addresses stay stable while unique ownership remains transferable. */
TEST(RankOrchestratorOwnershipContract, NativeOwnerHasStableAddress)
{
    static_assert(!std::is_copy_constructible_v<RankOrchestrator>);
    static_assert(!std::is_copy_assignable_v<RankOrchestrator>);
    static_assert(!std::is_move_constructible_v<RankOrchestrator>);
    static_assert(!std::is_move_assignable_v<RankOrchestrator>);
    static_assert(std::is_move_constructible_v<std::unique_ptr<RankOrchestrator>>);
    static_assert(std::is_move_assignable_v<std::unique_ptr<RankOrchestrator>>);
    EXPECT_FALSE(std::is_move_constructible_v<RankOrchestrator>);
    EXPECT_FALSE(std::is_move_assignable_v<RankOrchestrator>);
    EXPECT_TRUE(std::is_move_constructible_v<std::unique_ptr<RankOrchestrator>>);
    EXPECT_TRUE(std::is_move_assignable_v<std::unique_ptr<RankOrchestrator>>);
}

struct ForwardMTPRendezvous
{
    explicit ForwardMTPRendezvous(int expected_) : expected(expected_) {}

    int expected = 0;
    std::atomic<int> arrivals{0};
    std::mutex mutex;
    std::condition_variable cv;
};

struct MTPPublicationRendezvous
{
    explicit MTPPublicationRendezvous(int expected_) : expected(expected_) {}

    int expected = 0;
    std::atomic<int> arrivals{0};
    std::mutex mutex;
    std::condition_variable cv;
};

struct ChainedMTPRendezvous
{
    explicit ChainedMTPRendezvous(int expected_) : expected(expected_) {}

    int expected = 0;
    std::atomic<int> arrivals{0};
    std::mutex mutex;
    std::condition_variable cv;
};

/**
 * @brief Shared observation of the rank-hosted MoE ticket protocol.
 *
 * Participant mocks run on the persistent LocalTP worker pool.  Atomics let
 * the test prove that every observation finished before any participant was
 * permitted to submit its captured maintenance or acknowledgement graph.
 */
struct DeviceMoETicketProtocolProbe
{
    explicit DeviceMoETicketProtocolProbe(uint32_t expected_participants_)
        : expected_participants(expected_participants_)
    {
    }

    uint32_t expected_participants = 0;
    std::atomic<uint32_t> observations{0};
    std::atomic<uint32_t> submissions{0};
    std::atomic<bool> submission_preceded_full_observation{false};
};

/**
 * @brief Read a policy source relative to CTest's canonical repository root.
 * @param path Repository-relative source path, independent of checkout location.
 * @return Source text, or an empty string for the assertion to reject on failure.
 */
std::string readSourceFileForRankOrchestratorTest(const std::string &path)
{
    return llaminar2::test_support::readSourceFileOrFamily(path);
}

// =============================================================================
// MockDeviceGraphOrchestrator - Mock for per-device runners
// =============================================================================

/**
 * @brief Mock inference runner for per-device testing
 *
 * Tracks method calls and provides configurable return values for testing
 * the RankOrchestrator coordination logic.
 */
class MockDeviceGraphOrchestrator : public IInferenceRunner
{
public:
    struct Config
    {
        int vocab_size = 32000;
        bool forward_should_fail = false;
        std::string architecture = "mock_qwen2";
        int forward_sleep_ms = 0;
    };

    MockDeviceGraphOrchestrator() : MockDeviceGraphOrchestrator(Config{}) {}

    explicit MockDeviceGraphOrchestrator(const Config &config)
        : config_(config), position_(0)
    {
        logits_.resize(static_cast<size_t>(config_.vocab_size), 0.0f);
    }

    // =====================================================================
    // IInferenceRunner Implementation
    // =====================================================================

    bool forward(const int *tokens, int seq_len) override
    {
        (void)tokens;
        forward_calls_.fetch_add(1, std::memory_order_relaxed);
        if (config_.forward_sleep_ms > 0)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(config_.forward_sleep_ms));
        }
        if (config_.forward_should_fail)
        {
            return false;
        }
        position_ += seq_len;
        return true;
    }

    const float *logits() const override
    {
        return logits_.data();
    }

    PrefixRuntimeStateSnapshot prefixStateProbe(
        const PrefixProbeCapturePolicy &capture_policy = PrefixProbeCapturePolicy::fromEnvironment()) const override
    {
        observed_prefix_probe_policy_ = capture_policy;
        if (!prefix_probe_position_override_)
            return {};

        PrefixRuntimeStateSnapshot snapshot;
        snapshot.initialized = true;
        snapshot.architecture = config_.architecture;
        snapshot.execution_path = "mock-device-graph";
        snapshot.primary_device = device_id_;
        snapshot.moe_runtime_movement_epoch = PrefixMovementEpochSnapshot::leaf(moe_placement_epoch_);
        snapshot.current_position = *prefix_probe_position_override_;
        snapshot.positions = {*prefix_probe_position_override_};
        snapshot.sequence_lengths = {*prefix_probe_position_override_};
        snapshot.mtp_observed_verifier_condition_token = prefix_probe_verifier_condition_token_;
        snapshot.mtp_observed_verifier_draft_tokens =
            prefix_probe_verifier_draft_tokens_;
        if (!prefix_probe_verifier_draft_tokens_.empty())
        {
            snapshot.mtp_observed_verifier_transaction_count = 1;
            snapshot.mtp_observed_verifier_draft_depth =
                static_cast<int>(
                    prefix_probe_verifier_draft_tokens_.size());
        }
        return snapshot;
    }

    bool forwardMTP(int32_t draft_condition_token) override
    {
        forward_mtp_calls_.fetch_add(1, std::memory_order_relaxed);
        last_mtp_condition_token_ = draft_condition_token;
        if (forward_mtp_rendezvous_)
        {
            std::unique_lock<std::mutex> lock(forward_mtp_rendezvous_->mutex);
            forward_mtp_rendezvous_->arrivals.fetch_add(1, std::memory_order_acq_rel);
            forward_mtp_rendezvous_->cv.notify_all();
            const bool all_arrived = forward_mtp_rendezvous_->cv.wait_for(
                lock,
                std::chrono::milliseconds(500),
                [barrier = forward_mtp_rendezvous_]()
                {
                    return barrier->arrivals.load(std::memory_order_acquire) >= barrier->expected;
                });
            if (!all_arrived)
                return false;
        }
        return forward_mtp_ok_;
    }

    bool supportsChainedMTPDrafts() const override
    {
        return supports_chained_mtp_drafts_;
    }

    bool forwardMTPFromLastDraft(
        int32_t draft_condition_token,
        int position_id) override
    {
        forward_mtp_from_last_draft_calls_.fetch_add(1, std::memory_order_relaxed);
        last_chained_mtp_condition_token_ = draft_condition_token;
        last_chained_mtp_position_id_ = position_id;
        if (chained_mtp_rendezvous_)
        {
            std::unique_lock<std::mutex> lock(chained_mtp_rendezvous_->mutex);
            chained_mtp_rendezvous_->arrivals.fetch_add(1, std::memory_order_acq_rel);
            chained_mtp_rendezvous_->cv.notify_all();
            const bool all_arrived = chained_mtp_rendezvous_->cv.wait_for(
                lock,
                std::chrono::milliseconds(500),
                [barrier = chained_mtp_rendezvous_]()
                {
                    return barrier->arrivals.load(std::memory_order_acquire) >= barrier->expected;
                });
            if (!all_arrived)
                return false;
        }
        return forward_mtp_from_last_draft_ok_;
    }

    bool forwardMTPFromDeviceDraftAtLivePositionForDeviceSampling(
        int draft_sample_slot,
        int position_offset) override
    {
        ++forward_mtp_from_device_draft_calls_;
        last_device_draft_sample_slot_ = draft_sample_slot;
        last_device_token_sidecar_position_id_ = position_offset;
        return stochastic_device_ops_ok_ &&
               supports_mtp_device_draft_token_input_ &&
               draft_sample_slot >= 0 &&
               position_offset >= 0;
    }

    bool forwardMTPFromDeviceTargetAtLivePositionForDeviceSampling(
        int target_sample_slot) override
    {
        ++forward_mtp_from_device_target_calls_;
        last_device_target_sample_slot_ = target_sample_slot;
        last_device_token_sidecar_position_id_ = 0;
        return stochastic_device_ops_ok_ &&
               supports_mtp_device_draft_token_input_ &&
               target_sample_slot >= 0;
    }

    bool supportsMTPSpecStatePublication() const override
    {
        return supports_mtp_spec_state_publication_;
    }

    bool supportsDeviceResidentMTPSpecStatePublication() const override
    {
        return supports_device_resident_mtp_spec_state_publication_;
    }

    bool publishesFullVocabularyMTPLogits() const override
    {
        return uses_mirrored_localtp_mtp_head_for_verifier_;
    }

    MTPVerifierRowCapability mtpVerifierRowCapability() const override
    {
        return mtp_verifier_row_capability_;
    }

    bool publishAcceptedMTPSpecState(
        const MTPSpecStepPlan &plan,
        std::string *error = nullptr) override
    {
        publish_mtp_spec_state_calls_.fetch_add(1, std::memory_order_relaxed);
        last_mtp_spec_state_plan_ = plan;
        if (mtp_publication_rendezvous_)
        {
            std::unique_lock<std::mutex> lock(mtp_publication_rendezvous_->mutex);
            mtp_publication_rendezvous_->arrivals.fetch_add(1, std::memory_order_acq_rel);
            mtp_publication_rendezvous_->cv.notify_all();
            const bool all_arrived = mtp_publication_rendezvous_->cv.wait_for(
                lock,
                std::chrono::milliseconds(500),
                [barrier = mtp_publication_rendezvous_]()
                {
                    return barrier->arrivals.load(std::memory_order_acquire) >= barrier->expected;
                });
            if (!all_arrived)
            {
                if (error)
                    *error = "mock MTP spec-state publication rendezvous timed out";
                return false;
            }
        }
        if (!supports_mtp_spec_state_publication_)
        {
            if (error)
                *error = "mock MTP spec-state publication disabled";
            return false;
        }
        if (!publish_mtp_spec_state_ok_)
        {
            if (error)
                *error = "mock MTP spec-state publication failed";
            return false;
        }
        position_ = plan.target_cached_tokens;
        return true;
    }

    bool publishAcceptedMTPSpecStateBatch(
        const MTPSpecStepPlanBatch &plans,
        std::string *error = nullptr) override
    {
        publish_mtp_spec_state_batch_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
        last_mtp_spec_state_batch_ = plans;
        if (mtp_publication_rendezvous_)
        {
            std::unique_lock<std::mutex> lock(mtp_publication_rendezvous_->mutex);
            mtp_publication_rendezvous_->arrivals.fetch_add(1, std::memory_order_acq_rel);
            mtp_publication_rendezvous_->cv.notify_all();
            const bool all_arrived = mtp_publication_rendezvous_->cv.wait_for(
                lock,
                std::chrono::milliseconds(500),
                [barrier = mtp_publication_rendezvous_]()
                {
                    return barrier->arrivals.load(std::memory_order_acquire) >= barrier->expected;
                });
            if (!all_arrived)
            {
                if (error)
                    *error = "mock MTP spec-state batch publication rendezvous timed out";
                return false;
            }
        }
        if (!supports_mtp_spec_state_publication_)
        {
            if (error)
                *error = "mock MTP spec-state batch publication disabled";
            return false;
        }
        if (!publish_mtp_spec_state_ok_)
        {
            if (error)
                *error = "mock MTP spec-state batch publication failed";
            return false;
        }
        if (!plans.ok ||
            plans.request_count <= 0 ||
            static_cast<int>(plans.steps.size()) != plans.request_count)
        {
            if (error)
                *error = "mock MTP spec-state batch publication received invalid plans";
            return false;
        }

        /*
         * The mock owns one scalar position rather than per-request state.
         * Store the highest target count so tests can still tell that the
         * published batch, not the stale single-step path, mutated state.
         */
        int max_target_cached_tokens = 0;
        for (const MTPSpecStepPlan &step : plans.steps)
            max_target_cached_tokens =
                std::max(max_target_cached_tokens, step.target_cached_tokens);
        position_ = max_target_cached_tokens;
        return true;
    }

    bool publishGroupedDecodeEquivalentMTPSpecStateBatch(
        const MTPSpecStepPlanBatch &plans,
        std::string *error = nullptr) override
    {
        publish_grouped_decode_equivalent_mtp_spec_state_batch_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
        last_mtp_spec_state_batch_ = plans;
        if (mtp_publication_rendezvous_)
        {
            std::unique_lock<std::mutex> lock(mtp_publication_rendezvous_->mutex);
            mtp_publication_rendezvous_->arrivals.fetch_add(1, std::memory_order_acq_rel);
            mtp_publication_rendezvous_->cv.notify_all();
            const bool all_arrived = mtp_publication_rendezvous_->cv.wait_for(
                lock,
                std::chrono::milliseconds(500),
                [barrier = mtp_publication_rendezvous_]()
                {
                    return barrier->arrivals.load(std::memory_order_acquire) >= barrier->expected;
                });
            if (!all_arrived)
            {
                if (error)
                    *error = "mock grouped decode-equivalent MTP publication rendezvous timed out";
                return false;
            }
        }
        if (!publish_mtp_spec_state_ok_)
        {
            if (error)
                *error = "mock grouped decode-equivalent MTP publication failed";
            return false;
        }
        if (!plans.ok ||
            plans.request_count <= 0 ||
            static_cast<int>(plans.steps.size()) != plans.request_count)
        {
            if (error)
                *error = "mock grouped decode-equivalent MTP publication received invalid plans";
            return false;
        }

        resident_target_positions_.assign(
            static_cast<size_t>(plans.request_count),
            0);
        resident_target_sequence_lengths_.assign(
            static_cast<size_t>(plans.request_count),
            0);
        resident_accepted_state_counts_.assign(
            static_cast<size_t>(plans.request_count),
            0);
        resident_next_condition_tokens_.assign(
            static_cast<size_t>(plans.request_count),
            kMTPSpecDecodeInvalidToken);
        resident_all_drafts_accepted_flags_.assign(
            static_cast<size_t>(plans.request_count),
            0);
        resident_stopped_flags_.assign(
            static_cast<size_t>(plans.request_count),
            0);
        resident_publication_ok_flags_.assign(
            static_cast<size_t>(plans.request_count),
            0);
        resident_logical_state_valid_ = false;
        resident_logical_state_request_count_ = 0;

        int max_target_cached_tokens = 0;
        std::vector<bool> seen_request(
            static_cast<size_t>(plans.request_count),
            false);
        for (const MTPSpecStepPlan &step : plans.steps)
        {
            if (step.request_index < 0 ||
                step.request_index >= plans.request_count)
            {
                if (error)
                    *error = "mock grouped decode-equivalent MTP publication received an out-of-range request index";
                return false;
            }
            const size_t idx = static_cast<size_t>(step.request_index);
            if (seen_request[idx])
            {
                if (error)
                    *error = "mock grouped decode-equivalent MTP publication received a duplicate request index";
                return false;
            }
            seen_request[idx] = true;
            max_target_cached_tokens =
                std::max(max_target_cached_tokens, step.target_cached_tokens);
            resident_target_positions_[idx] = step.target_cached_tokens;
            resident_target_sequence_lengths_[idx] = step.target_cached_tokens;
            resident_accepted_state_counts_[idx] = step.accepted_count;
            resident_next_condition_tokens_[idx] = step.next_condition_token;
            resident_all_drafts_accepted_flags_[idx] =
                step.all_drafts_accepted ? 1 : 0;
            resident_stopped_flags_[idx] = step.stopped ? 1 : 0;
            resident_publication_ok_flags_[idx] = 1;
        }
        for (bool seen : seen_request)
        {
            if (!seen)
            {
                if (error)
                    *error = "mock grouped decode-equivalent MTP publication missed a request index";
                return false;
            }
        }
        position_ = max_target_cached_tokens;
        resident_logical_state_request_count_ = plans.request_count;
        resident_logical_state_valid_ = true;
        return true;
    }

    bool copyDeviceSpeculativeOutcomesToHostForDiagnostics(
        const DeviceSpeculativeOutcomeHandle &handle,
        DeviceSpeculativeVerifyBatchOutcome *outcomes) override
    {
        using namespace sampling_math;
        if (!handle.valid() ||
            !outcomes ||
            handle.device != device_id_ ||
            handle.output_token_stride != kSpeculativeBatchMaxOutputTokens ||
            handle.meta_stride != kSpeculativeBatchMetaCount ||
            handle.request_count <= 0 ||
            handle.request_count > kMockResidentOutcomeRequestCapacity)
        {
            return false;
        }

        const auto *output_tokens =
            static_cast<const int32_t *>(handle.output_tokens_device);
        const auto *meta = static_cast<const int *>(handle.meta_device);
        for (int request_index = 0;
             request_index < handle.request_count;
             ++request_index)
        {
            const size_t token_base =
                static_cast<size_t>(request_index) *
                static_cast<size_t>(handle.output_token_stride);
            const size_t meta_base =
                static_cast<size_t>(request_index) *
                static_cast<size_t>(handle.meta_stride);
            const int *row_meta = meta + meta_base;
            if (row_meta[kSpecBatchMetaOk] == 0)
                return false;

            DeviceSpeculativeVerifyBatchOutcome &out = outcomes[request_index];
            out = DeviceSpeculativeVerifyBatchOutcome{};
            out.ok = true;
            for (int i = 0; i < row_meta[kSpecBatchMetaOutputCount]; ++i)
            {
                out.output_tokens[static_cast<size_t>(i)] =
                    output_tokens[token_base + static_cast<size_t>(i)];
            }
            out.output_token_count = row_meta[kSpecBatchMetaOutputCount];
            out.accepted_speculative_prefix =
                row_meta[kSpecBatchMetaAcceptedSpeculativePrefix];
            out.target_verifier_state_commit_count =
                row_meta[kSpecBatchMetaTargetVerifierStateCommitCount];
            out.ready_token = row_meta[kSpecBatchMetaReadyToken];
            out.rejected_verified_token =
                row_meta[kSpecBatchMetaRejectedVerifiedToken];
            out.stopped_on_output =
                row_meta[kSpecBatchMetaStoppedOnOutput] != 0;
            out.all_speculative_accepted =
                row_meta[kSpecBatchMetaAllSpeculativeAccepted] != 0;
            out.consumed_verifier_rows =
                row_meta[kSpecBatchMetaConsumedVerifierRows];
            out.sampled_terminal =
                row_meta[kSpecBatchMetaSampledTerminal] != 0;
        }
        return true;
    }

    bool publishAcceptedMTPSpecStateBatchFromDeviceOutcome(
        const DeviceSpeculativePublicationRequest &request,
        std::string *error = nullptr) override
    {
        using namespace sampling_math;
        publish_device_resident_mtp_spec_state_batch_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
        if (!supports_device_resident_mtp_spec_state_publication_)
        {
            if (error)
                *error = "mock device-resident MTP publication disabled";
            return false;
        }
        if (!publish_mtp_spec_state_ok_)
        {
            if (error)
                *error = "mock device-resident MTP publication failed";
            return false;
        }
        if (!request.valid() ||
            request.requestCount() <= 0 ||
            request.requestCount() > kMockResidentOutcomeRequestCapacity)
        {
            if (error)
                *error = "mock device-resident MTP publication received invalid request";
            return false;
        }

        resident_target_positions_.assign(
            static_cast<size_t>(request.requestCount()),
            0);
        resident_target_sequence_lengths_.assign(
            static_cast<size_t>(request.requestCount()),
            0);
        resident_accepted_state_counts_.assign(
            static_cast<size_t>(request.requestCount()),
            0);
        resident_next_condition_tokens_.assign(
            static_cast<size_t>(request.requestCount()),
            kMTPSpecDecodeInvalidToken);
        resident_all_drafts_accepted_flags_.assign(
            static_cast<size_t>(request.requestCount()),
            0);
        resident_stopped_flags_.assign(
            static_cast<size_t>(request.requestCount()),
            0);
        resident_publication_ok_flags_.assign(
            static_cast<size_t>(request.requestCount()),
            0);

        int max_target_cached_tokens = 0;
        for (int request_index = 0;
             request_index < request.requestCount();
             ++request_index)
        {
            const size_t meta_base =
                static_cast<size_t>(request_index) *
                static_cast<size_t>(request.outcome.meta_stride);
            const int *row_meta = request.outcome.meta_device + meta_base;
            if (row_meta[kSpecBatchMetaOk] == 0)
            {
                if (error)
                    *error = "mock device-resident MTP publication row is invalid";
                return false;
            }

            /*
             * Production snapshots the pre-verifier cache length into its
             * persistent device metadata before verifier replay.  The mock's
             * `position_` is that resident scalar.  Deliberately do not accept
             * a value through DeviceSpeculativePublicationRequest: doing so
             * would teach this unit fixture the host-mirror contract that the
             * GPU API has retired.
             */
            const int base_cached_tokens = position_;
            const int accepted_count =
                row_meta[kSpecBatchMetaTargetVerifierStateCommitCount];
            const int target_cached_tokens =
                base_cached_tokens + accepted_count;

            int publication_ok = 0;
            int32_t next_condition_token = kMTPSpecDecodeInvalidToken;
            int all_drafts_accepted = 0;
            int stopped = 0;
            derive_speculative_publication_metadata(
                request.outcome.meta_device,
                request.outcome.meta_stride,
                request_index,
                request.physicalVerifierRowsPerRequest(),
                base_cached_tokens,
                request.max_state_commit_rows,
                nullptr,
                nullptr,
                nullptr,
                &publication_ok,
                request.outcome.output_tokens_device,
                request.outcome.output_token_stride,
                &next_condition_token,
                &all_drafts_accepted,
                &stopped);
            if (publication_ok == 0)
            {
                if (error)
                    *error = "mock device-resident MTP metadata derivation failed";
                return false;
            }

            const size_t idx = static_cast<size_t>(request_index);
            resident_target_positions_[idx] = target_cached_tokens;
            resident_target_sequence_lengths_[idx] = target_cached_tokens;
            resident_accepted_state_counts_[idx] = accepted_count;
            resident_next_condition_tokens_[idx] = next_condition_token;
            resident_all_drafts_accepted_flags_[idx] =
                all_drafts_accepted != 0 ? 1 : 0;
            resident_stopped_flags_[idx] = stopped != 0 ? 1 : 0;
            resident_publication_ok_flags_[idx] = 1;
            max_target_cached_tokens =
                std::max(max_target_cached_tokens, target_cached_tokens);
        }

        position_ = max_target_cached_tokens;
        resident_logical_state_request_count_ = request.requestCount();
        resident_logical_state_valid_ = true;
        return true;
    }

    DeviceResidentLogicalSequenceStateHandle deviceResidentLogicalSequenceState() const override
    {
        if (!resident_logical_state_valid_)
            return {};

        DeviceResidentLogicalSequenceStateHandle handle;
        handle.target_positions_device = resident_target_positions_.data();
        handle.target_sequence_lengths_device =
            resident_target_sequence_lengths_.data();
        handle.accepted_state_counts_device =
            resident_accepted_state_counts_.data();
        handle.next_condition_tokens_device =
            resident_next_condition_tokens_.data();
        handle.all_drafts_accepted_flags_device =
            resident_all_drafts_accepted_flags_.data();
        handle.stopped_flags_device = resident_stopped_flags_.data();
        handle.publication_ok_flags_device =
            resident_publication_ok_flags_.data();
        handle.request_count = resident_logical_state_request_count_;
        handle.device = device_id_;
        handle.stream = const_cast<int *>(&resident_stream_token_);
        handle.ready_event = const_cast<int *>(&resident_ready_event_token_);
        handle.live_state_epoch = 1;
        handle.publication_generation = 1;
        handle.mtp_transaction.state = resident_mtp_transaction_state_;
        return handle;
    }

    bool observeDeviceResidentNextConditionTokens(
        const DeviceResidentLogicalSequenceStateHandle &logical_state,
        int request_count,
        int32_t *out_tokens) override
    {
        const DeviceResidentLogicalSequenceStateHandle current =
            deviceResidentLogicalSequenceState();
        if (!out_tokens ||
            request_count <= 0 ||
            request_count > resident_logical_state_request_count_ ||
            !logical_state.sameMailboxAs(current))
        {
            return false;
        }
        std::copy_n(
            resident_next_condition_tokens_.data(),
            request_count,
            out_tokens);
        return true;
    }

    bool forwardMTPFromDeviceResidentLogicalStateForDeviceSampling(
        const DeviceResidentLogicalSequenceStateHandle &logical_state,
        int request_index = 0) override
    {
        ++forward_mtp_from_resident_logical_state_calls_;
        if (!logical_state.sameMailboxAs(deviceResidentLogicalSequenceState()) ||
            request_index < 0 ||
            request_index >= resident_logical_state_request_count_)
        {
            return false;
        }
        last_resident_logical_state_request_index_ = request_index;
        return forward_mtp_ok_;
    }

    const float *mtpLogits() const override
    {
        return mtp_logits_.empty() ? logits_.data() : mtp_logits_.data();
    }

    int sampleGreedyFromMTPLogitsOnDevice() override
    {
        ++sample_mtp_logits_calls_;
        const float *values = mtpLogits();
        if (!values || config_.vocab_size <= 0)
            return -1;

        int best = 0;
        float best_value = values[0];
        for (int i = 1; i < config_.vocab_size; ++i)
        {
            if (values[i] > best_value)
            {
                best = i;
                best_value = values[i];
            }
        }
        return best;
    }

    int sampleGreedyOnDevice() override
    {
        ++sample_greedy_on_device_calls_;
        if (logits_.empty())
            return -1;
        return static_cast<int>(
            std::distance(logits_.begin(),
                          std::max_element(logits_.begin(), logits_.end())));
    }

    bool consumeUnusedReplicatedMainLogitsPublication() override
    {
        ++consume_unused_replicated_main_logits_publication_calls_;
        return consume_unused_replicated_main_logits_publication_ok_;
    }

    bool sampleGreedyFromMainLogitsToDeviceTargetSlot(
        int target_sample_slot,
        int32_t *out_token) override
    {
        ++sample_greedy_main_target_slot_calls_;
        if (target_sample_slot < 0 ||
            target_sample_slot >=
                static_cast<int>(target_sample_tokens_.size()) ||
            logits_.empty())
        {
            return false;
        }
        const int32_t token = static_cast<int32_t>(
            std::distance(
                logits_.begin(),
                std::max_element(logits_.begin(), logits_.end())));
        target_sample_tokens_[static_cast<size_t>(target_sample_slot)] = token;
        target_sample_slot_ready_[static_cast<size_t>(target_sample_slot)] = true;
        if (out_token)
            *out_token = token;
        return true;
    }

    int sampleOnDevice(const SamplingParams &params) override
    {
        ++sample_on_device_calls_;
        if (params.is_greedy())
            return sampleGreedyOnDevice();
        return stochastic_sample_token_;
    }

    int sampleOnDeviceAtLogicalPosition(
        const SamplingParams &params,
        int logical_position) override
    {
        (void)logical_position;
        return sampleOnDevice(params);
    }

    bool commitMTPShiftedRowsFromPartialForward(
        const int32_t *tokens,
        int token_count,
        int already_appended_tokens,
        int main_forward_token_count,
        bool allow_speculative_discard = false,
        int position_offset_override = -1,
        int already_appended_shifted_kv_tokens = -1) override
    {
        (void)already_appended_shifted_kv_tokens;
        ++commit_mtp_shifted_rows_calls_;
        last_commit_mtp_already_appended_ = already_appended_tokens;
        last_commit_mtp_main_forward_token_count_ = main_forward_token_count;
        last_commit_mtp_allow_speculative_discard_ = allow_speculative_discard;
        last_commit_mtp_position_offset_override_ = position_offset_override;
        last_commit_mtp_tokens_.clear();
        if (tokens && token_count > 0)
            last_commit_mtp_tokens_.assign(tokens, tokens + token_count);
        return commit_mtp_shifted_rows_ok_;
    }

    bool commitMTPShiftedRowFromCurrentTerminalHidden(
        int32_t token,
        int already_appended_tokens,
        bool allow_speculative_discard = false,
        int position_offset_override = -1) override
    {
        const int32_t one_token = token;
        return commitMTPShiftedRowsFromPartialForward(
            &one_token,
            1,
            already_appended_tokens,
            /*main_forward_token_count=*/0,
            allow_speculative_discard,
            position_offset_override);
    }

    /**
     * @brief Record device-target shifted-row commits for LocalTP fanout tests.
     *
     * Production LocalTP resolves the target token into a child-owned device
     * sample slot before the shifted MTP KV append.  The mock captures the slot
     * and publication boundary metadata so tests can prove the rank asks every
     * participant to run the real device-slot commit instead of stopping at a
     * rank-level unsupported path.
     */
    bool commitMTPShiftedRowFromDeviceTargetSample(
        int target_sample_slot,
        int already_appended_tokens,
        bool allow_speculative_discard = false) override
    {
        ++commit_mtp_device_target_sample_calls_;
        last_commit_mtp_device_target_sample_slot_ = target_sample_slot;
        last_commit_mtp_already_appended_ = already_appended_tokens;
        last_commit_mtp_main_forward_token_count_ = 0;
        last_commit_mtp_allow_speculative_discard_ =
            allow_speculative_discard;
        last_commit_mtp_tokens_.clear();
        return commit_mtp_shifted_rows_ok_ &&
               target_sample_slot >= 0 &&
               already_appended_tokens >= 0;
    }

    /**
     * @brief Record checkpoint-backed shifted-row repairs for LocalTP fanout tests.
     *
     * The production LocalTP path uses this method when grouped verifier
     * publication needs to append the first shifted MTP row from the verifier
     * base terminal hidden state.  The mock keeps the checkpoint metadata
     * visible so tests can prove the rank sends a valid logical checkpoint to
     * every participant instead of accidentally taking the older partial-forward
     * row-list path.
     */
    bool commitMTPShiftedRowFromCheckpointTerminalHidden(
        const PrefixStateSnapshot &checkpoint,
        int32_t token,
        int already_appended_tokens,
        bool allow_speculative_discard = false,
        int position_offset_override = -1) override
    {
        ++commit_mtp_checkpoint_terminal_hidden_calls_;
        last_commit_mtp_already_appended_ = already_appended_tokens;
        last_commit_mtp_main_forward_token_count_ = 0;
        last_commit_mtp_allow_speculative_discard_ = allow_speculative_discard;
        last_commit_mtp_position_offset_override_ = position_offset_override;
        last_commit_mtp_tokens_.assign(1, token);
        last_commit_mtp_checkpoint_valid_ = checkpoint.valid;
        last_commit_mtp_checkpoint_logical_ = checkpoint.logical_checkpoint;
        last_commit_mtp_checkpoint_cached_tokens_ = checkpoint.cached_tokens;
        last_commit_mtp_checkpoint_provenance_ = checkpoint.provenance;
        if (!commit_mtp_checkpoint_terminal_hidden_ok_ ||
            !checkpoint.valid ||
            already_appended_tokens < 0)
        {
            return false;
        }
        if (position_offset_override >= 0 &&
            position_offset_override != checkpoint.cached_tokens)
        {
            return false;
        }
        return true;
    }

    bool commitMTPShiftedRowsFromCheckpointAndPartialForward(
        const PrefixStateSnapshot &checkpoint,
        const int32_t *tokens,
        int token_count,
        int main_forward_token_count,
        bool allow_speculative_discard = false,
        int position_offset_override = -1) override
    {
        if (!tokens || token_count <= 0)
            return false;
        if (!commitMTPShiftedRowFromCheckpointTerminalHidden(
                checkpoint,
                tokens[0],
                /*already_appended_tokens=*/0,
                allow_speculative_discard,
                position_offset_override))
        {
            return false;
        }
        if (token_count <= 1)
            return true;
        return commitMTPShiftedRowsFromPartialForward(
            tokens,
            token_count,
            /*already_appended_tokens=*/1,
            main_forward_token_count,
            allow_speculative_discard,
            position_offset_override,
            /*already_appended_shifted_kv_tokens=*/1);
    }

    bool commitMTPInitialShiftedRowFromDeviceOutcome(
        const PrefixStateSnapshot &checkpoint,
        const DeviceSpeculativeOutcomeHandle &outcome,
        int request_index,
        bool allow_speculative_discard = false) override
    {
        using namespace sampling_math;
        ++commit_mtp_initial_device_outcome_calls_;
        last_commit_mtp_already_appended_ = 0;
        last_commit_mtp_allow_speculative_discard_ = allow_speculative_discard;
        last_commit_mtp_position_offset_override_ = checkpoint.cached_tokens;
        last_commit_mtp_checkpoint_valid_ = checkpoint.valid;
        last_commit_mtp_checkpoint_logical_ = checkpoint.logical_checkpoint;
        last_commit_mtp_checkpoint_cached_tokens_ = checkpoint.cached_tokens;
        last_commit_mtp_checkpoint_provenance_ = checkpoint.provenance;
        last_commit_mtp_tokens_.clear();
        if (!checkpoint.valid ||
            !outcome.valid() ||
            outcome.device != device_id_ ||
            request_index < 0 ||
            request_index >= outcome.request_count ||
            outcome.meta_stride < kSpeculativeBatchMetaCount ||
            outcome.output_token_stride < kSpeculativeBatchMaxOutputTokens)
        {
            return false;
        }
        const int *meta =
            static_cast<const int *>(outcome.meta_device) +
            static_cast<size_t>(request_index) *
                static_cast<size_t>(outcome.meta_stride);
        const int32_t *tokens =
            static_cast<const int32_t *>(outcome.output_tokens_device) +
            static_cast<size_t>(request_index) *
                static_cast<size_t>(outcome.output_token_stride);
        if (meta[kSpecBatchMetaOk] == 0)
            return false;
        const int output_count = meta[kSpecBatchMetaOutputCount];
        last_commit_mtp_tokens_.assign(1, output_count > 0 ? tokens[0] : 0);
        return true;
    }

    bool ensureMTPCheckpointTerminalHidden() override
    {
        ++ensure_mtp_checkpoint_terminal_hidden_calls_;
        return ensure_mtp_checkpoint_terminal_hidden_ok_;
    }

    bool hasLogitsLocal() const override
    {
        return logits_local_ != nullptr;
    }

    LogitsLocalInfo getLogitsLocalInfo() const override
    {
        get_logits_local_info_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
        if (!logits_local_)
            return {};
        const auto &shape = logits_local_->shape();
        return LogitsLocalInfo{
            nullptr,
            std::nullopt,
            shape.size() >= 2 ? shape[1] : 0,
            0,
            logits_local_.get(),
            nullptr,
            nullptr,
            nullptr,
            0};
    }

    LogitsLocalInfo consumeLogitsLocalInfoForSampling() override
    {
        consume_logits_local_info_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
        return getLogitsLocalInfo();
    }

    bool hasMTPLogitsLocal() const override
    {
        return mtp_logits_local_ != nullptr;
    }

    LogitsLocalInfo getMTPLogitsLocalInfo() const override
    {
        get_mtp_logits_local_info_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
        if (!mtp_logits_local_)
            return {};
        const auto &shape = mtp_logits_local_->shape();
        return LogitsLocalInfo{
            nullptr,
            std::nullopt,
            shape.size() >= 2 ? shape[1] : 0,
            0,
            mtp_logits_local_.get(),
            nullptr,
            nullptr,
            nullptr,
            0};
    }

    LogitsLocalInfo consumeMTPLogitsLocalInfoForSampling() override
    {
        consume_mtp_logits_local_info_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
        return makeMTPLocalInfo();
    }

    LogitsLocalInfo makeMTPLocalInfo() const
    {
        if (!mtp_logits_local_)
            return {};
        const auto &shape = mtp_logits_local_->shape();
        return LogitsLocalInfo{
            nullptr,
            std::nullopt,
            shape.size() >= 2 ? shape[1] : 0,
            0,
            mtp_logits_local_.get(),
            nullptr,
            nullptr,
            nullptr,
            0};
    }

    bool setComputeAllPositionLogits(bool enabled) override
    {
        set_all_position_logits_calls_.fetch_add(1, std::memory_order_relaxed);
        compute_all_position_logits_ = enabled;
        return set_all_position_logits_ok_;
    }

    bool setComputeRowIndexedAllPositionLogits(bool enabled, int row_count) override
    {
        set_row_indexed_all_position_logits_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
        compute_row_indexed_all_position_logits_ = enabled;
        row_indexed_all_position_logit_rows_ = enabled ? row_count : 0;
        return set_row_indexed_all_position_logits_ok_;
    }

    bool setMTPSpecVerifierInputPlan(
        const MTPSpecDecodeVerifierInputPlan &plan) override
    {
        set_mtp_spec_verifier_input_plan_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
        last_mtp_spec_verifier_input_plan_ = plan;
        return set_mtp_spec_verifier_input_plan_ok_;
    }

    void clearMTPSpecVerifierInputPlan() override
    {
        clear_mtp_spec_verifier_input_plan_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
    }

    const float *getAllPositionLogits() const override
    {
        return all_position_logits_.empty() ? logits_.data() : all_position_logits_.data();
    }

    bool hasAllPositionLogitsLocal() const override
    {
        return !uses_mirrored_localtp_mtp_head_for_verifier_ &&
               all_position_logits_local_ != nullptr;
    }

    LogitsLocalInfo getAllPositionLogitsLocalInfo() const override
    {
        get_all_position_logits_local_info_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
        if (!all_position_logits_local_)
            return {};
        return makeAllPositionLocalInfo();
    }

    LogitsLocalInfo consumeAllPositionLogitsLocalInfoForSampling() override
    {
        consume_all_position_logits_local_info_calls_.fetch_add(
            1,
            std::memory_order_relaxed);
        if (!all_position_logits_local_)
            return {};
        return makeAllPositionLocalInfo();
    }

    LogitsLocalInfo makeAllPositionLocalInfo() const
    {
        const auto &shape = all_position_logits_local_->shape();
        return LogitsLocalInfo{
            nullptr,
            std::nullopt,
            shape.size() >= 2 ? shape[1] : 0,
            0,
            all_position_logits_local_.get(),
            nullptr,
            nullptr,
            nullptr,
            0};
    }

    std::string mtpDecodeUnsupportedReason() const override
    {
        return mtp_unsupported_reason_;
    }

    DeviceId primaryDeviceId() const override
    {
        return device_id_;
    }

    ServingGraphPreparationKind
    servingGraphPreparationKind() const noexcept override
    {
        return device_id_.is_gpu()
                   ? ServingGraphPreparationKind::
                         NativeDeviceExecutableFamily
                   : ServingGraphPreparationKind::EagerHostGraph;
    }

    int vocab_size() const override
    {
        return config_.vocab_size;
    }

    bool supportsMTPSidecarLogitsStreamHandoff() const override
    {
        return supports_mtp_sidecar_logits_stream_handoff_;
    }

    bool supportsMTPDeviceDraftTokenInput() const override
    {
        return supports_mtp_device_draft_token_input_;
    }

    bool supportsMTPSidecarPreservesMainState() const override
    {
        return supports_mtp_sidecar_preserves_main_state_;
    }

    bool supportsMTPShiftedRowReuseFromSidecar() const override
    {
        return supports_mtp_shifted_row_reuse_from_sidecar_;
    }

    bool applyPenaltiesOnDevice(
        const LogitPenaltyBatch &penalties,
        int vocab_size) override
    {
        ++apply_penalties_on_device_calls_;
        last_penalty_count_ = penalties.size();
        last_penalty_vocab_size_ = vocab_size;
        return apply_penalties_on_device_ok_;
    }

    bool applyPenaltiesToMTPLogitsOnDevice(
        const LogitPenaltyBatch &penalties,
        int vocab_size) override
    {
        ++apply_penalties_to_mtp_logits_calls_;
        last_penalty_count_ = penalties.size();
        last_penalty_vocab_size_ = vocab_size;
        return apply_penalties_to_mtp_logits_ok_;
    }

    bool applyPenaltiesToAllPositionLogitsOnDeviceRow(
        int row,
        const LogitPenaltyBatch &penalties,
        int vocab_size) override
    {
        ++apply_penalties_to_all_position_row_calls_;
        last_all_position_penalty_row_ = row;
        last_penalty_count_ = penalties.size();
        last_penalty_vocab_size_ = vocab_size;
        return apply_penalties_to_all_position_row_ok_;
    }

    void setSkipLogitsGatherDecode(bool skip) override
    {
        ++set_skip_decode_calls_;
        skip_logits_gather_decode_ = skip;
    }

    void setSkipLogitsGatherPrefill(bool skip) override
    {
        ++set_skip_prefill_calls_;
        skip_logits_gather_prefill_ = skip;
    }

    void setMTPAllPositionVerifierSyncDeferralEnabled(bool enabled) override
    {
        ++set_all_position_sync_deferral_calls_;
        all_position_sync_deferral_enabled_ = enabled;
    }

    void setMTPMainDecodeSyncDeferralEnabled(bool enabled) override
    {
        ++set_main_decode_sync_deferral_calls_;
        main_decode_sync_deferral_enabled_ = enabled;
    }

    bool verifyGreedyAllPositionBatchOutcomeOnDevice(
        const int32_t *draft_tokens,
        int draft_token_count,
        const int32_t *stop_tokens,
        int stop_token_count,
        DeviceSpeculativeVerifyBatchOutcome *out) override
    {
        using namespace sampling_math;
        ++verify_greedy_all_position_batch_outcome_calls_;
        last_stochastic_row_count_ = draft_token_count;
        last_stop_token_count_ = stop_token_count;
        if (!out ||
            !draft_tokens ||
            draft_token_count <= 0 ||
            draft_token_count > kSpeculativeBatchMaxOutputTokens ||
            stop_token_count < 0 ||
            stop_token_count > kSpeculativeBatchMaxStopTokens ||
            (stop_token_count > 0 && !stop_tokens))
        {
            return false;
        }
        if (!verify_greedy_all_position_batch_outcome_ok_)
            return false;

        std::array<int32_t, kSpeculativeBatchMaxOutputTokens> verify_tokens =
            {-1, -1, -1, -1, -1};
        if (!sampleMockAllPositionRows(
                0,
                draft_token_count,
                verify_tokens.data()))
        {
            return false;
        }

        const int compare_rows = draft_token_count - 1;
        std::array<int, kSpeculativeBatchMaxRows> sampled_tokens =
            {-1, -1, -1, -1};
        std::array<int, kSpeculativeBatchMaxRows> accepted =
            {0, 0, 0, 0};
        for (int row = 0; row < compare_rows; ++row)
        {
            const int32_t expected_draft =
                draft_tokens[static_cast<size_t>(row + 1)] >= 0
                    ? draft_tokens[static_cast<size_t>(row + 1)]
                    : verifier_device_tokens_[static_cast<size_t>(row + 1)];
            sampled_tokens[static_cast<size_t>(row)] =
                verify_tokens[static_cast<size_t>(row)];
            accepted[static_cast<size_t>(row)] =
                verify_tokens[static_cast<size_t>(row)] == expected_draft
                    ? 1
                    : 0;
        }

        std::array<int, kSpeculativeBatchMaxStopTokens> packed_stop_tokens =
            {-1, -1, -1, -1, -1, -1, -1, -1};
        for (int i = 0; i < stop_token_count; ++i)
            packed_stop_tokens[static_cast<size_t>(i)] = stop_tokens[i];

        std::array<int, kSpeculativeBatchMaxOutputTokens> output_tokens =
            {-1, -1, -1, -1, -1};
        std::array<int, kSpeculativeBatchMetaCount> meta = {};
        const int ready_token =
            verify_tokens[static_cast<size_t>(compare_rows)];
        const int first_token =
            draft_tokens[0] >= 0
                ? draft_tokens[0]
                : verifier_device_tokens_[0];
        summarize_speculative_verify_batch(
            first_token,
            sampled_tokens.data(),
            accepted.data(),
            compare_rows,
            packed_stop_tokens.data(),
            stop_token_count,
            ready_token,
            1,
            output_tokens.data(),
            static_cast<int>(output_tokens.size()),
            meta.data());
        if (meta[kSpecBatchMetaOk] == 0)
            return false;

        if (out)
        {
            *out = DeviceSpeculativeVerifyBatchOutcome{};
            out->ok = true;
            for (size_t i = 0; i < out->output_tokens.size(); ++i)
                out->output_tokens[i] = output_tokens[i];
            out->output_token_count = meta[kSpecBatchMetaOutputCount];
            out->accepted_speculative_prefix =
                meta[kSpecBatchMetaAcceptedSpeculativePrefix];
            out->target_verifier_state_commit_count =
                meta[kSpecBatchMetaTargetVerifierStateCommitCount];
            out->ready_token = meta[kSpecBatchMetaReadyToken];
            out->rejected_verified_token =
                meta[kSpecBatchMetaRejectedVerifiedToken];
            out->stopped_on_output =
                meta[kSpecBatchMetaStoppedOnOutput] != 0;
            out->all_speculative_accepted =
                meta[kSpecBatchMetaAllSpeculativeAccepted] != 0;
            out->consumed_verifier_rows =
                meta[kSpecBatchMetaConsumedVerifierRows];
            out->sampled_terminal =
                meta[kSpecBatchMetaSampledTerminal] != 0;
        }
        return true;
    }

    bool verifyGreedyAllPositionBatchOutcomeOnDeviceResident(
        const int32_t *draft_tokens,
        int draft_token_count,
        const int32_t *stop_tokens,
        int stop_token_count,
        DeviceSpeculativeOutcomeHandle *out_handle) override
    {
        using namespace sampling_math;
        if (out_handle)
            *out_handle = DeviceSpeculativeOutcomeHandle{};
        if (!out_handle ||
            !supports_device_resident_mtp_spec_state_publication_)
        {
            return false;
        }

        DeviceSpeculativeVerifyBatchOutcome outcome;
        if (!verifyGreedyAllPositionBatchOutcomeOnDevice(
                draft_tokens,
                draft_token_count,
                stop_tokens,
                stop_token_count,
                &outcome))
        {
            return false;
        }

        staged_resident_output_tokens_.fill(-1);
        staged_resident_meta_.fill(0);
        writeResidentOutcomeRow(/*request_index=*/0, outcome);

        out_handle->output_tokens_device =
            staged_resident_output_tokens_.data();
        out_handle->meta_device = staged_resident_meta_.data();
        out_handle->request_count = 1;
        out_handle->logical_verifier_rows_per_request = draft_token_count;
        out_handle->physical_verifier_rows_per_request = draft_token_count;
        out_handle->output_token_stride = kSpeculativeBatchMaxOutputTokens;
        out_handle->meta_stride = kSpeculativeBatchMetaCount;
        out_handle->device = device_id_;
        out_handle->stream = &resident_stream_token_;
        out_handle->response_ready_event =
            std::shared_ptr<void>(
                &resident_outcome_ready_event_token_,
                [](void *) {});
        out_handle->sampling_mode = DeviceGenerationSamplingMode::Greedy;
        out_handle->local_tp_participant_complete =
            uses_mirrored_localtp_mtp_head_for_verifier_;
        attachMockResidentMTPTransaction(out_handle, /*request_count=*/1);
        return out_handle->valid();
    }

    bool supportsGreedyAllPositionBatchOutcomeOnDevice() const override
    {
        return supports_greedy_all_position_batch_outcome_;
    }

    bool supportsDeviceStochasticMTPVerification() const override
    {
        return supports_device_stochastic_mtp_verification_;
    }

    bool buildStochasticDistributionOnDevice(
        DeviceLogitsSource source,
        int row,
        DeviceDistributionBuffer buffer,
        int slot,
        const SamplingParams &params,
        int vocab_size) override
    {
        (void)source;
        (void)buffer;
        (void)params;
        ++build_stochastic_distribution_calls_;
        last_stochastic_row_ = row;
        last_stochastic_slot_ = slot;
        last_stochastic_vocab_size_ = vocab_size;
        return stochastic_device_ops_ok_;
    }

    bool buildStochasticDistributionsOnDevice(
        DeviceLogitsSource source,
        int first_row,
        DeviceDistributionBuffer buffer,
        int first_slot,
        int row_count,
        const SamplingParams &params,
        int vocab_size) override
    {
        (void)source;
        (void)buffer;
        (void)params;
        ++build_stochastic_distributions_calls_;
        last_stochastic_row_ = first_row;
        last_stochastic_slot_ = first_slot;
        last_stochastic_row_count_ = row_count;
        last_stochastic_vocab_size_ = vocab_size;
        return stochastic_device_ops_ok_;
    }

    bool buildStochasticProcessedLogitRowsOnDevice(
        DeviceLogitsSource source,
        int first_row,
        DeviceDistributionBuffer buffer,
        int first_slot,
        int row_count,
        const SamplingParams &params,
        int vocab_size) override
    {
        (void)source;
        (void)buffer;
        (void)params;
        ++build_stochastic_processed_rows_calls_;
        last_stochastic_row_ = first_row;
        last_stochastic_slot_ = first_slot;
        last_stochastic_row_count_ = row_count;
        last_stochastic_vocab_size_ = vocab_size;
        return stochastic_device_ops_ok_;
    }

    int sampleStochasticDraftProposalOnDevice(
        DeviceLogitsSource source,
        int row,
        int slot,
        const SamplingParams &params,
        int vocab_size,
        float threshold) override
    {
        (void)source;
        (void)params;
        ++sample_stochastic_draft_proposal_calls_;
        last_stochastic_row_ = row;
        last_stochastic_slot_ = slot;
        last_stochastic_vocab_size_ = vocab_size;
        last_stochastic_threshold_ = threshold;
        if (slot >= 0 &&
            slot < static_cast<int>(draft_sample_tokens_.size()))
        {
            draft_sample_tokens_[static_cast<size_t>(slot)] =
                stochastic_sample_token_;
            draft_sample_slot_ready_[static_cast<size_t>(slot)] = true;
        }
        return stochastic_sample_token_;
    }

    bool sampleStochasticDraftProposalOnDeviceDeferred(
        DeviceLogitsSource source,
        int row,
        int slot,
        const SamplingParams &params,
        int vocab_size,
        float threshold) override
    {
        return sampleStochasticDraftProposalOnDevice(
                   source,
                   row,
                   slot,
                   params,
                   vocab_size,
                   threshold) >= 0;
    }

    DeviceStochasticTargetSampleSlotHandle
    deviceStochasticTargetSampleProducerSlot(int slot) override
    {
        ++target_sample_producer_slot_acquisitions_;
        if (slot < 0 ||
            slot >= static_cast<int>(target_sample_tokens_.size()) ||
            !target_sample_slot_ready_[static_cast<size_t>(slot)])
        {
            return {};
        }

        DeviceStochasticTargetSampleSlotHandle handle;
        handle.token_device =
            target_sample_tokens_.data() + static_cast<size_t>(slot);
        handle.slot = slot;
        handle.device = device_id_;
        handle.stream =
            target_sample_stream_tokens_.data() + static_cast<size_t>(slot);
        return handle;
    }

    DeviceStochasticTargetSampleSlotHandle
    deviceStochasticTargetSampleBroadcastDestinationSlot(int slot) override
    {
        ++target_sample_destination_slot_acquisitions_;
        if (slot < 0 ||
            slot >= static_cast<int>(target_sample_tokens_.size()))
        {
            return {};
        }

        DeviceStochasticTargetSampleSlotHandle handle;
        handle.token_device =
            target_sample_tokens_.data() + static_cast<size_t>(slot);
        handle.slot = slot;
        handle.device = device_id_;
        handle.stream =
            target_sample_stream_tokens_.data() + static_cast<size_t>(slot);
        return handle;
    }

    bool recordStochasticTargetSampleSlotReadyFromDevice(
        int slot,
        void *producer_stream,
        bool verifier_consumer_pending = true) override
    {
        (void)verifier_consumer_pending;
        if (slot < 0 ||
            slot >= static_cast<int>(target_sample_tokens_.size()) ||
            producer_stream == nullptr)
        {
            return false;
        }
        ++record_target_sample_slot_ready_calls_;
        last_recorded_target_sample_slot_ = slot;
        target_sample_slot_ready_[static_cast<size_t>(slot)] = true;
        return true;
    }

    int sampleStochasticDistributionOnDevice(
        DeviceDistributionBuffer buffer,
        int slot,
        float threshold) override
    {
        ++sample_stochastic_distribution_calls_;
        last_stochastic_slot_ = slot;
        last_stochastic_threshold_ = threshold;
        if (buffer == DeviceDistributionBuffer::Target &&
            slot >= 0 &&
            slot < static_cast<int>(target_sample_tokens_.size()))
        {
            target_sample_tokens_[static_cast<size_t>(slot)] =
                stochastic_sample_token_;
            target_sample_slot_ready_[static_cast<size_t>(slot)] = true;
        }
        return stochastic_sample_token_;
    }

    bool sampleStochasticDistributionOnDeviceDeferred(
        DeviceDistributionBuffer buffer,
        int slot,
        float threshold) override
    {
        return sampleStochasticDistributionOnDevice(buffer, slot, threshold) >= 0;
    }

    const void *prepareMTPVerifierInputTokensOnDevice(
        int32_t first_token,
        int first_draft_slot,
        int draft_token_count,
        int total_verifier_input_tokens) override
    {
        ++prepare_mtp_verifier_input_tokens_calls_;
        last_verifier_first_token_ = first_token;
        last_verifier_first_draft_slot_ = first_draft_slot;
        last_verifier_draft_token_count_ = draft_token_count;
        last_verifier_total_input_tokens_ = total_verifier_input_tokens;
        if (!stochastic_device_ops_ok_)
            return nullptr;

        verifier_device_tokens_[0] = first_token;
        return verifier_device_tokens_.data();
    }

    const void *prepareMTPVerifierInputTokensOnDeviceFromDeviceFirstToken(
        int first_target_sample_slot,
        int first_draft_slot,
        int draft_token_count,
        int total_verifier_input_tokens) override
    {
        ++prepare_mtp_verifier_input_tokens_from_device_calls_;
        last_verifier_first_target_sample_slot_ = first_target_sample_slot;
        last_verifier_first_draft_slot_ = first_draft_slot;
        last_verifier_draft_token_count_ = draft_token_count;
        last_verifier_total_input_tokens_ = total_verifier_input_tokens;
        if (!stochastic_device_ops_ok_)
            return nullptr;

        return verifier_device_tokens_from_device_first_.data();
    }

    const void *prepareMTPVerifierInputTokensOnDeviceFromHostRow(
        const int32_t *verifier_tokens,
        int total_verifier_input_tokens,
        int draft_token_count) override
    {
        ++prepare_mtp_verifier_input_tokens_from_host_row_calls_;
        last_verifier_draft_token_count_ = draft_token_count;
        last_verifier_total_input_tokens_ = total_verifier_input_tokens;
        last_verifier_host_row_tokens_.clear();
        if (!stochastic_device_ops_ok_ ||
            !verifier_tokens ||
            total_verifier_input_tokens <= 0 ||
            draft_token_count < 0)
        {
            return nullptr;
        }

        last_verifier_host_row_tokens_.assign(
            verifier_tokens,
            verifier_tokens + total_verifier_input_tokens);
        for (int i = 0; i < total_verifier_input_tokens &&
                        i < static_cast<int>(verifier_device_tokens_from_host_row_.size());
             ++i)
        {
            verifier_device_tokens_from_host_row_[static_cast<size_t>(i)] =
                verifier_tokens[i];
        }
        return verifier_device_tokens_from_host_row_.data();
    }

    bool stageStochasticDraftTokensForDeviceVerification(
        const int32_t *draft_tokens,
        int draft_token_count,
        int first_draft_slot = 0) override
    {
        ++stage_stochastic_draft_tokens_calls_;
        last_staged_first_draft_slot_ = first_draft_slot;
        last_staged_draft_tokens_.clear();
        if (!stochastic_device_ops_ok_ ||
            !draft_tokens ||
            draft_token_count <= 0 ||
            first_draft_slot < 0)
        {
            return false;
        }
        last_staged_draft_tokens_.assign(
            draft_tokens,
            draft_tokens + draft_token_count);
        for (int i = 0; i < draft_token_count; ++i)
        {
            const int slot = first_draft_slot + i;
            if (slot >= 0 &&
                slot < static_cast<int>(draft_sample_tokens_.size()))
            {
                draft_sample_tokens_[static_cast<size_t>(slot)] =
                    draft_tokens[i];
                draft_sample_slot_ready_[static_cast<size_t>(slot)] = true;
            }
        }
        return true;
    }

    bool stageStochasticTargetTokenForDeviceSampling(
        int32_t target_token,
        int target_sample_slot = 0) override
    {
        ++stage_stochastic_target_token_calls_;
        last_staged_target_token_ = target_token;
        last_staged_target_sample_slot_ = target_sample_slot;
        return stochastic_device_ops_ok_ &&
               target_token >= 0 &&
               target_sample_slot >= 0;
    }

    bool verifyStochasticDistributionsBatchOutcomeOnDevice(
        int first_target_slot,
        int first_draft_slot,
        const int32_t *draft_tokens,
        const float *accept_thresholds,
        const float *residual_thresholds,
        int row_count,
        int32_t first_token,
        const int32_t *stop_tokens,
        int stop_token_count,
        int bonus_target_slot,
        float bonus_threshold,
        DeviceSpeculativeVerifyBatchOutcome *out,
        uint64_t inverse_sample_seed = 0,
        int inverse_sample_first_logical_position = 0,
        bool use_vllm_probability_rejection = false) override
    {
        (void)first_target_slot;
        (void)first_draft_slot;
        (void)draft_tokens;
        (void)accept_thresholds;
        (void)residual_thresholds;
        (void)first_token;
        (void)stop_tokens;
        (void)bonus_target_slot;
        (void)bonus_threshold;
        (void)inverse_sample_seed;
        (void)inverse_sample_first_logical_position;
        ++verify_stochastic_batch_outcome_calls_;
        last_stochastic_row_count_ = row_count;
        last_stop_token_count_ = stop_token_count;
        last_use_vllm_probability_rejection_ = use_vllm_probability_rejection;
        if (out)
        {
            *out = DeviceSpeculativeVerifyBatchOutcome{};
            out->accepted_speculative_prefix = row_count;
            out->consumed_verifier_rows = row_count;
        }
        return stochastic_device_ops_ok_;
    }

    bool verifyStochasticDistributionsRequestBatchOutcomesOnDeviceResident(
        const DeviceStochasticBatchOutcomeRequest *requests,
        int request_count,
        DeviceSpeculativeOutcomeHandle *out_handle) override
    {
        using namespace sampling_math;
        ++verify_stochastic_request_batch_outcome_calls_;
        if (out_handle)
            *out_handle = DeviceSpeculativeOutcomeHandle{};
        if (!supports_device_stochastic_mtp_verification_ ||
            !supports_device_resident_mtp_spec_state_publication_ ||
            !stochastic_device_ops_ok_ ||
            !requests ||
            !out_handle ||
            request_count <= 0 ||
            request_count > kMockResidentOutcomeRequestCapacity)
        {
            return false;
        }

        staged_resident_output_tokens_.fill(-1);
        staged_resident_meta_.fill(0);
        int logical_verifier_rows_per_request = 0;
        for (int request_index = 0; request_index < request_count; ++request_index)
        {
            const DeviceStochasticBatchOutcomeRequest &request =
                requests[request_index];
            if (request.row_count <= 0 ||
                request.row_count > kSpeculativeBatchMaxRows)
            {
                return false;
            }
            logical_verifier_rows_per_request = std::max(
                logical_verifier_rows_per_request,
                request.row_count + 1);

            std::array<int, kSpeculativeBatchMaxRows> row_tokens{};
            std::array<int, kSpeculativeBatchMaxRows> row_accepted{};
            std::array<int, kSpeculativeBatchMaxStopTokens> stop_tokens{};
            std::array<int, kSpeculativeBatchMaxOutputTokens> output_tokens{};
            std::array<int, kSpeculativeBatchMetaCount> meta{};
            row_tokens.fill(-1);
            row_accepted.fill(0);
            stop_tokens.fill(-1);
            output_tokens.fill(-1);
            meta.fill(0);

            for (int row = 0; row < request.row_count; ++row)
            {
                const int32_t draft_token =
                    request.use_device_draft_tokens
                        ? (row < static_cast<int>(last_staged_draft_tokens_.size())
                               ? last_staged_draft_tokens_[static_cast<size_t>(row)]
                               : stochastic_sample_token_)
                        : request.draft_tokens[static_cast<size_t>(row)];
                row_tokens[static_cast<size_t>(row)] = draft_token;
                row_accepted[static_cast<size_t>(row)] = 1;
            }
            for (int i = 0; i < request.stop_token_count; ++i)
            {
                stop_tokens[static_cast<size_t>(i)] =
                    request.stop_tokens[static_cast<size_t>(i)];
            }

            const int first_token =
                request.first_token_from_device
                    ? last_staged_target_token_
                    : request.first_token;
            const int has_bonus =
                request.bonus_target_slot >= 0 ? 1 : 0;
            const int bonus_token =
                has_bonus ? stochastic_sample_token_ : -1;
            summarize_speculative_verify_batch(
                first_token,
                row_tokens.data(),
                row_accepted.data(),
                request.row_count,
                request.stop_token_count > 0 ? stop_tokens.data() : nullptr,
                request.stop_token_count,
                bonus_token,
                has_bonus,
                output_tokens.data(),
                static_cast<int>(output_tokens.size()),
                meta.data());
            if (meta[kSpecBatchMetaOk] == 0)
                return false;

            DeviceSpeculativeVerifyBatchOutcome outcome;
            outcome.ok = true;
            for (size_t token_index = 0;
                 token_index < outcome.output_tokens.size();
                 ++token_index)
            {
                outcome.output_tokens[token_index] =
                    output_tokens[token_index];
            }
            outcome.output_token_count =
                meta[kSpecBatchMetaOutputCount];
            outcome.accepted_speculative_prefix =
                meta[kSpecBatchMetaAcceptedSpeculativePrefix];
            outcome.target_verifier_state_commit_count =
                meta[kSpecBatchMetaTargetVerifierStateCommitCount];
            outcome.ready_token = meta[kSpecBatchMetaReadyToken];
            outcome.rejected_verified_token =
                meta[kSpecBatchMetaRejectedVerifiedToken];
            outcome.stopped_on_output =
                meta[kSpecBatchMetaStoppedOnOutput] != 0;
            outcome.all_speculative_accepted =
                meta[kSpecBatchMetaAllSpeculativeAccepted] != 0;
            outcome.consumed_verifier_rows =
                meta[kSpecBatchMetaConsumedVerifierRows];
            outcome.sampled_terminal =
                meta[kSpecBatchMetaSampledTerminal] != 0;
            writeResidentOutcomeRow(request_index, outcome);
        }

        out_handle->output_tokens_device =
            staged_resident_output_tokens_.data();
        out_handle->meta_device = staged_resident_meta_.data();
        out_handle->request_count = request_count;
        out_handle->logical_verifier_rows_per_request =
            logical_verifier_rows_per_request;
        out_handle->physical_verifier_rows_per_request =
            logical_verifier_rows_per_request;
        out_handle->output_token_stride = kSpeculativeBatchMaxOutputTokens;
        out_handle->meta_stride = kSpeculativeBatchMetaCount;
        out_handle->device = device_id_;
        out_handle->stream = &resident_stream_token_;
        out_handle->response_ready_event =
            std::shared_ptr<void>(
                &resident_outcome_ready_event_token_,
                [](void *) {});
        out_handle->sampling_mode = DeviceGenerationSamplingMode::Stochastic;
        out_handle->local_tp_participant_complete =
            uses_mirrored_localtp_mtp_head_for_verifier_;
        attachMockResidentMTPTransaction(out_handle, request_count);
        return out_handle->valid();
    }

    DeviceMoERebalanceMaintenanceExecutionPolicy
    deviceMoERebalanceMaintenanceExecutionPolicy()
        const noexcept override
    {
        return device_moe_ticket_policy_;
    }

    DeviceMoERebalanceHostedObservationSchedule
    deviceMoERebalanceHostedObservationSchedule()
        const noexcept override
    {
        return device_moe_observation_schedule_;
    }

    bool submitHostScheduledDeviceMoERebalanceKnownNonDueBoundary()
        override
    {
        device_moe_known_non_due_boundary_calls_.fetch_add(
            1u,
            std::memory_order_relaxed);
        return device_moe_known_non_due_boundary_ok_;
    }

    bool observeDeviceMoERebalanceDispatchTicket(
        DeviceMoERebalanceDispatchTicket *out_ticket) override
    {
        device_moe_ticket_observation_calls_.fetch_add(
            1u,
            std::memory_order_relaxed);
        if (!out_ticket || !device_moe_ticket_observation_ok_)
            return false;

        *out_ticket = device_moe_dispatch_ticket_;
        if (device_moe_ticket_protocol_probe_)
        {
            device_moe_ticket_protocol_probe_->observations.fetch_add(
                1u,
                std::memory_order_release);
        }
        return true;
    }

    bool submitHostScheduledDeviceMoERebalanceMaintenance(
        const DeviceMoERebalanceDispatchTicket &ticket) override
    {
        device_moe_ticket_submission_calls_.fetch_add(
            1u,
            std::memory_order_relaxed);
        last_submitted_device_moe_ticket_ = ticket;
        if (device_moe_ticket_protocol_probe_)
        {
            /* Rank orchestration must complete and validate phase one for the
             * whole LocalTP domain before phase two can launch a collective. */
            if (device_moe_ticket_protocol_probe_->observations.load(
                    std::memory_order_acquire) !=
                device_moe_ticket_protocol_probe_->expected_participants)
            {
                device_moe_ticket_protocol_probe_
                    ->submission_preceded_full_observation.store(
                        true,
                        std::memory_order_release);
            }
            device_moe_ticket_protocol_probe_->submissions.fetch_add(
                1u,
                std::memory_order_release);
        }
        return device_moe_ticket_submission_ok_ &&
               ticket.hasSameDispatchDecision(device_moe_dispatch_ticket_);
    }

    void clear_cache() override
    {
        clear_cache_calls_.fetch_add(1, std::memory_order_relaxed);
        position_ = 0;
        resident_mtp_transaction_state_.reset();
    }

    int get_position() const override
    {
        return position_;
    }

    ExecutionPath executionPath() const override
    {
        return ExecutionPath::GRAPH;
    }

    const char *architecture() const override
    {
        return config_.architecture.c_str();
    }

    const float *getSnapshot(const std::string &key, size_t &out_size) const override
    {
        auto it = snapshots_.find(key);
        if (it == snapshots_.end())
        {
            out_size = 0;
            return nullptr;
        }
        out_size = it->second.size();
        return it->second.data();
    }

    SnapshotInfo getSnapshotWithShape(const std::string &key) const override
    {
        auto it = snapshots_.find(key);
        if (it == snapshots_.end())
            return {};

        const auto shape_it = snapshot_shapes_.find(key);
        if (shape_it == snapshot_shapes_.end())
            return {};

        return SnapshotInfo{
            .data = it->second.data(),
            .size = it->second.size(),
            .rows = shape_it->second.first,
            .cols = shape_it->second.second,
            .publication = snapshot_publications_.at(key)};
    }

    std::vector<std::string> getSnapshotKeys() const override
    {
        std::vector<std::string> keys;
        keys.reserve(snapshots_.size());
        for (const auto &entry : snapshots_)
            keys.push_back(entry.first);
        std::sort(keys.begin(), keys.end());
        return keys;
    }

    uint64_t moePlacementEpoch() const override
    {
        return moe_placement_epoch_;
    }

    std::vector<MoERebalanceController *> moeRebalanceControllers() const override
    {
        if (!moe_rebalance_controller_)
            return {};
        return {moe_rebalance_controller_.get()};
    }

    MoERebalanceController *moeRebalanceControllerForDomain(
        const std::string &domain_id) const override
    {
        if (!moe_rebalance_controller_)
            return nullptr;
        return moe_rebalance_controller_->domainId() == domain_id
                   ? moe_rebalance_controller_.get()
                   : nullptr;
    }

    PrefixLookupResult lookupPrefix(const std::vector<int32_t> &tokens) override
    {
        ++prefix_lookup_calls_;
        prefix_lookup_tokens_ = tokens;
        return prefix_lookup_result_;
    }

    /** @brief Retain the participant identity received by early archive preparation. */
    bool preparePrefixHarvest(
        const PrefixLookupResult &admission,
        const std::vector<int32_t> &tokens,
        const PrefixHarvestSchedule &schedule) override
    {
        prepared_prefix_fingerprint_ = admission.fingerprint_key;
        prepared_prefix_tokens_ = tokens;
        prepared_prefix_checkpoints_ = schedule.reusableCheckpoints();
        prepared_prefix_block_count_ = admission.blocks.size();
        return true;
    }

    bool populatePrefix(const PrefixLookupResult &hit, int seq_idx = 0) override
    {
        (void)seq_idx;
        ++prefix_populate_calls_;
        populated_prefix_tokens_.push_back(hit.cached_tokens);
        populated_prefix_restore_model_runtime_state_.push_back(hit.restore_model_runtime_state);
        if (prefix_populate_ok_)
        {
            position_ = hit.cached_tokens;
            if (prefix_populate_invalidates_resident_logical_state_)
            {
                resident_logical_state_valid_ = false;
                resident_logical_state_request_count_ = 0;
            }
        }
        return prefix_populate_ok_;
    }

    bool harvestPrefix(
        const PrefixLookupResult &admission,
        const std::vector<int32_t> &tokens,
        int prompt_token_count) override
    {
        ++prefix_harvest_calls_;
        harvested_prefix_admission_fingerprint_ = admission.fingerprint_key;
        harvested_prefix_tokens_ = tokens;
        harvested_prompt_token_count_ = prompt_token_count;
        return prefix_harvest_ok_;
    }

    bool restorePrefixTerminalState(const PrefixLookupResult &hit) override
    {
        ++prefix_terminal_restore_calls_;
        terminal_restored_tokens_.push_back(hit.cached_tokens);
        if (prefix_terminal_restore_requires_blocks_ && hit.blocks.empty())
            return false;
        return prefix_terminal_restore_ok_;
    }

    PrefixStateSnapshot captureLivePrefixState(int seq_idx = 0) const override
    {
        (void)seq_idx;
        prefix_live_capture_calls_.fetch_add(1, std::memory_order_relaxed);
        PrefixStateSnapshot snapshot;
        if (!prefix_live_capture_ok_)
            return snapshot;
        snapshot.valid = true;
        snapshot.cached_tokens = position_;
        return snapshot;
    }

    PrefixStateSnapshot captureLivePrefixCheckpoint(
        const PrefixCheckpointCaptureRequest &request) const override
    {
        prefix_live_capture_calls_.fetch_add(1, std::memory_order_relaxed);
        PrefixStateSnapshot snapshot;
        if (!prefix_live_capture_ok_ || !request.valid())
            return snapshot;
        snapshot.valid = true;
        snapshot.logical_checkpoint = true;
        snapshot.cached_tokens = request.logical_cached_tokens;
        return snapshot;
    }

    bool restoreLivePrefixState(const PrefixStateSnapshot &snapshot, int seq_idx = 0) override
    {
        (void)seq_idx;
        prefix_live_restore_calls_.fetch_add(1, std::memory_order_relaxed);
        if (!prefix_live_restore_ok_ || !snapshot.valid)
            return false;
        position_ = snapshot.cached_tokens;
        return true;
    }

    bool truncateLivePrefixState(int cached_tokens, int seq_idx = 0) override
    {
        (void)seq_idx;
        prefix_live_truncate_calls_.fetch_add(1, std::memory_order_relaxed);
        if (!prefix_live_truncate_ok_ || cached_tokens < 0)
            return false;
        position_ = cached_tokens;
        return true;
    }

    // =====================================================================
    // Test Utilities
    // =====================================================================

    size_t forward_call_count() const
    {
        return forward_calls_.load(std::memory_order_relaxed);
    }

    size_t clear_cache_call_count() const
    {
        return clear_cache_calls_.load(std::memory_order_relaxed);
    }

    void set_forward_fails(bool fails) { config_.forward_should_fail = fails; }
    void set_forward_sleep_ms(int ms) { config_.forward_sleep_ms = ms; }

    void set_mock_logits(const std::vector<float> &logits)
    {
        logits_ = logits;
        config_.vocab_size = static_cast<int>(logits.size());
    }

    void set_mock_mtp_logits(const std::vector<float> &logits)
    {
        mtp_logits_ = logits;
    }

    void set_mock_logits_local(int local_vocab, const std::vector<float> &logits)
    {
        logits_local_ = std::make_shared<FP32Tensor>(
            std::vector<size_t>{1, static_cast<size_t>(local_vocab)},
            DeviceId::cpu());
        std::memcpy(logits_local_->mutable_data(), logits.data(),
                    logits.size() * sizeof(float));
    }

    void set_mock_mtp_logits_local(int local_vocab, const std::vector<float> &logits)
    {
        mtp_logits_local_ = std::make_shared<FP32Tensor>(
            std::vector<size_t>{1, static_cast<size_t>(local_vocab)},
            DeviceId::cpu());
        std::memcpy(mtp_logits_local_->mutable_data(), logits.data(),
                    logits.size() * sizeof(float));
    }

    void set_mock_all_position_logits(const std::vector<float> &logits)
    {
        all_position_logits_ = logits;
    }

    void set_mock_all_position_logits_local(int rows, int local_vocab, const std::vector<float> &logits)
    {
        all_position_logits_local_ = std::make_shared<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(rows), static_cast<size_t>(local_vocab)},
            DeviceId::cpu());
        std::memcpy(all_position_logits_local_->mutable_data(), logits.data(),
                    logits.size() * sizeof(float));
    }

    void set_mock_snapshot(
        const std::string &key,
        size_t rows,
        size_t cols,
        std::vector<float> data,
        SnapshotPublication publication = SnapshotPublication::SchemaPartition)
    {
        if (data.size() != rows * cols)
            throw std::invalid_argument("mock snapshot size does not match rows*cols");
        snapshots_[key] = std::move(data);
        snapshot_shapes_[key] = {rows, cols};
        snapshot_publications_[key] = publication;
    }

    void set_vocab_size(int size)
    {
        config_.vocab_size = size;
        logits_.resize(static_cast<size_t>(size), 0.0f);
    }

    void set_prefix_lookup_result(PrefixLookupResult result)
    {
        prefix_lookup_result_ = std::move(result);
    }

    void set_prefix_populate_ok(bool ok) { prefix_populate_ok_ = ok; }
    void set_prefix_populate_invalidates_resident_logical_state(bool invalidates)
    {
        prefix_populate_invalidates_resident_logical_state_ = invalidates;
    }
    void set_prefix_terminal_restore_requires_blocks(bool required) { prefix_terminal_restore_requires_blocks_ = required; }
    void set_forward_mtp_ok(bool ok) { forward_mtp_ok_ = ok; }
    void set_supports_chained_mtp_drafts(bool supported) { supports_chained_mtp_drafts_ = supported; }
    void set_forward_mtp_from_last_draft_ok(bool ok) { forward_mtp_from_last_draft_ok_ = ok; }
    void set_commit_mtp_shifted_rows_ok(bool ok) { commit_mtp_shifted_rows_ok_ = ok; }
    void set_commit_mtp_checkpoint_terminal_hidden_ok(bool ok)
    {
        commit_mtp_checkpoint_terminal_hidden_ok_ = ok;
    }
    void set_ensure_mtp_checkpoint_terminal_hidden_ok(bool ok)
    {
        ensure_mtp_checkpoint_terminal_hidden_ok_ = ok;
    }
    void set_supports_mtp_spec_state_publication(bool supported) { supports_mtp_spec_state_publication_ = supported; }
    void set_supports_device_resident_mtp_spec_state_publication(bool supported)
    {
        supports_device_resident_mtp_spec_state_publication_ = supported;
    }
    void set_uses_mirrored_localtp_mtp_head_for_verifier(bool mirrored)
    {
        uses_mirrored_localtp_mtp_head_for_verifier_ = mirrored;
    }
    void set_mtp_verifier_row_capability(MTPVerifierRowCapability capability)
    {
        mtp_verifier_row_capability_ = capability;
    }
    void set_publish_mtp_spec_state_ok(bool ok) { publish_mtp_spec_state_ok_ = ok; }
    void set_all_position_logits_ok(bool ok) { set_all_position_logits_ok_ = ok; }
    void set_mtp_unsupported_reason(std::string reason) { mtp_unsupported_reason_ = std::move(reason); }
    void set_primary_device_id(DeviceId device_id) { device_id_ = device_id; }
    void set_device_moe_ticket_policy(
        DeviceMoERebalanceMaintenanceExecutionPolicy policy)
    {
        device_moe_ticket_policy_ = policy;
    }
    void set_device_moe_dispatch_ticket(
        DeviceMoERebalanceDispatchTicket ticket)
    {
        device_moe_dispatch_ticket_ = ticket;
    }
    void set_device_moe_observation_schedule(
        DeviceMoERebalanceHostedObservationSchedule schedule)
    {
        device_moe_observation_schedule_ = schedule;
    }
    void set_device_moe_ticket_protocol_probe(
        std::shared_ptr<DeviceMoETicketProtocolProbe> probe)
    {
        device_moe_ticket_protocol_probe_ = std::move(probe);
    }
    size_t device_moe_ticket_observation_call_count() const
    {
        return device_moe_ticket_observation_calls_.load(
            std::memory_order_relaxed);
    }
    size_t device_moe_ticket_submission_call_count() const
    {
        return device_moe_ticket_submission_calls_.load(
            std::memory_order_relaxed);
    }
    size_t device_moe_known_non_due_boundary_call_count() const
    {
        return device_moe_known_non_due_boundary_calls_.load(
            std::memory_order_relaxed);
    }
    const DeviceMoERebalanceDispatchTicket &
    last_submitted_device_moe_ticket() const
    {
        return last_submitted_device_moe_ticket_;
    }
    void set_prefix_probe_position_override(int position)
    {
        prefix_probe_position_override_ = position;
    }
    /** @return Exact diagnostic policy last received from the parent runner. */
    const PrefixProbeCapturePolicy &observedPrefixProbePolicy() const
    {
        return observed_prefix_probe_policy_;
    }
    /**
     * @brief Install the mock's committed grouped-verifier proposal identity.
     * @param tokens Draft portion of the stable `[target, drafts...]` row.
     */
    void set_prefix_probe_verifier_draft_tokens(std::vector<int32_t> tokens)
    {
        prefix_probe_verifier_draft_tokens_ = std::move(tokens);
        prefix_probe_verifier_condition_token_ = prefix_probe_verifier_draft_tokens_.empty()
            ? std::nullopt : std::optional<int32_t>{17};
    }
    /** @brief Override the observed condition for malformed/mirrored trace tests.
     * @param token Recorded condition or absence for an incomplete observation. */
    void set_prefix_probe_verifier_condition(std::optional<int32_t> token)
    {
        prefix_probe_verifier_condition_token_ = token;
    }
    /**
     * @brief Seed the mock's device-owned pre-verifier sequence position.
     *
     * This is test setup for the resident cache-count snapshot.  It must not be
     * copied into a publication request, because the production GPU publisher
     * obtains the same value from persistent device metadata.
     */
    void set_mock_device_position(int position) { position_ = position; }
    void set_supports_mtp_sidecar_preserves_main_state(bool supported) { supports_mtp_sidecar_preserves_main_state_ = supported; }
    void set_supports_mtp_sidecar_logits_stream_handoff(bool supported) { supports_mtp_sidecar_logits_stream_handoff_ = supported; }
    void set_supports_mtp_device_draft_token_input(bool supported) { supports_mtp_device_draft_token_input_ = supported; }
    void set_supports_mtp_shifted_row_reuse_from_sidecar(bool supported) { supports_mtp_shifted_row_reuse_from_sidecar_ = supported; }
    void set_supports_device_stochastic_mtp_verification(bool supported) { supports_device_stochastic_mtp_verification_ = supported; }
    void set_stochastic_sample_token(int token) { stochastic_sample_token_ = token; }
    void set_consume_unused_replicated_main_logits_publication_ok(bool ok)
    {
        consume_unused_replicated_main_logits_publication_ok_ = ok;
    }
    void set_prefix_live_capture_ok(bool ok) { prefix_live_capture_ok_ = ok; }
    void set_prefix_live_restore_ok(bool ok) { prefix_live_restore_ok_ = ok; }
    void set_prefix_live_truncate_ok(bool ok) { prefix_live_truncate_ok_ = ok; }
    void set_moe_placement_epoch(uint64_t epoch) { moe_placement_epoch_ = epoch; }
    void set_moe_rebalance_controller(std::unique_ptr<MoERebalanceController> controller)
    {
        moe_rebalance_controller_ = std::move(controller);
    }
    void set_forward_mtp_rendezvous(std::shared_ptr<ForwardMTPRendezvous> rendezvous)
    {
        forward_mtp_rendezvous_ = std::move(rendezvous);
    }
    void set_mtp_publication_rendezvous(std::shared_ptr<MTPPublicationRendezvous> rendezvous)
    {
        mtp_publication_rendezvous_ = std::move(rendezvous);
    }
    void set_chained_mtp_rendezvous(std::shared_ptr<ChainedMTPRendezvous> rendezvous)
    {
        chained_mtp_rendezvous_ = std::move(rendezvous);
    }

    size_t prefix_lookup_call_count() const { return prefix_lookup_calls_; }
    size_t prefix_populate_call_count() const { return prefix_populate_calls_; }
    size_t prefix_harvest_call_count() const { return prefix_harvest_calls_; }
    size_t prefix_terminal_restore_call_count() const { return prefix_terminal_restore_calls_; }
    const std::vector<int> &populated_prefix_tokens() const { return populated_prefix_tokens_; }
    const std::vector<bool> &populated_prefix_restore_model_runtime_state() const
    {
        return populated_prefix_restore_model_runtime_state_;
    }
    const std::vector<int> &terminal_restored_tokens() const { return terminal_restored_tokens_; }
    const std::vector<int32_t> &prefix_lookup_tokens() const { return prefix_lookup_tokens_; }
    /** @return Child-owned identity authenticated by early archive preparation. */
    uint64_t prepared_prefix_fingerprint() const { return prepared_prefix_fingerprint_; }
    /** @return Prompt payload received by the prepared child, excluding padding. */
    const std::vector<int32_t> &prepared_prefix_tokens() const { return prepared_prefix_tokens_; }
    /** @return The coordinated recurrent boundary forwarded without recomputation. */
    std::vector<int> prepared_prefix_checkpoints() const { return prepared_prefix_checkpoints_; }
    /** @return Archive owners forwarded after the restoration frontier. */
    size_t prepared_prefix_block_count() const { return prepared_prefix_block_count_; }
    const std::vector<int32_t> &harvested_prefix_tokens() const { return harvested_prefix_tokens_; }
    int harvested_prompt_token_count() const { return harvested_prompt_token_count_; }
    size_t forward_mtp_call_count() const { return forward_mtp_calls_.load(std::memory_order_relaxed); }
    size_t forward_mtp_from_last_draft_call_count() const { return forward_mtp_from_last_draft_calls_.load(std::memory_order_relaxed); }
    size_t sample_mtp_logits_call_count() const { return sample_mtp_logits_calls_; }
    size_t sample_greedy_on_device_call_count() const { return sample_greedy_on_device_calls_; }
    size_t sample_greedy_main_target_slot_call_count() const
    {
        return sample_greedy_main_target_slot_calls_;
    }
    size_t sample_on_device_call_count() const { return sample_on_device_calls_; }
    size_t consume_unused_replicated_main_logits_publication_call_count() const
    {
        return consume_unused_replicated_main_logits_publication_calls_;
    }
    size_t get_logits_local_info_call_count() const { return get_logits_local_info_calls_.load(std::memory_order_relaxed); }
    size_t consume_logits_local_info_call_count() const { return consume_logits_local_info_calls_.load(std::memory_order_relaxed); }
    size_t get_mtp_logits_local_info_call_count() const { return get_mtp_logits_local_info_calls_.load(std::memory_order_relaxed); }
    size_t consume_mtp_logits_local_info_call_count() const { return consume_mtp_logits_local_info_calls_.load(std::memory_order_relaxed); }
    size_t commit_mtp_shifted_rows_call_count() const { return commit_mtp_shifted_rows_calls_; }
    size_t commit_mtp_checkpoint_terminal_hidden_call_count() const
    {
        return commit_mtp_checkpoint_terminal_hidden_calls_;
    }
    size_t commit_mtp_initial_device_outcome_call_count() const
    {
        return commit_mtp_initial_device_outcome_calls_;
    }
    size_t ensure_mtp_checkpoint_terminal_hidden_call_count() const
    {
        return ensure_mtp_checkpoint_terminal_hidden_calls_;
    }
    size_t publish_mtp_spec_state_call_count() const { return publish_mtp_spec_state_calls_.load(std::memory_order_relaxed); }
    size_t publish_mtp_spec_state_batch_call_count() const { return publish_mtp_spec_state_batch_calls_.load(std::memory_order_relaxed); }
    size_t publish_grouped_decode_equivalent_mtp_spec_state_batch_call_count() const
    {
        return publish_grouped_decode_equivalent_mtp_spec_state_batch_calls_.load(
            std::memory_order_relaxed);
    }
    size_t publish_device_resident_mtp_spec_state_batch_call_count() const
    {
        return publish_device_resident_mtp_spec_state_batch_calls_.load(
            std::memory_order_relaxed);
    }
    int32_t last_mtp_condition_token() const { return last_mtp_condition_token_; }
    int32_t last_chained_mtp_condition_token() const { return last_chained_mtp_condition_token_; }
    int last_chained_mtp_position_id() const { return last_chained_mtp_position_id_; }
    size_t forward_mtp_from_device_draft_call_count() const { return forward_mtp_from_device_draft_calls_; }
    size_t forward_mtp_from_device_target_call_count() const { return forward_mtp_from_device_target_calls_; }
    int last_device_draft_sample_slot() const { return last_device_draft_sample_slot_; }
    int last_device_target_sample_slot() const { return last_device_target_sample_slot_; }
    int last_device_token_sidecar_position_id() const { return last_device_token_sidecar_position_id_; }
    size_t commit_mtp_device_target_sample_call_count() const
    {
        return commit_mtp_device_target_sample_calls_;
    }
    int last_commit_mtp_device_target_sample_slot() const
    {
        return last_commit_mtp_device_target_sample_slot_;
    }
    int last_commit_mtp_already_appended() const { return last_commit_mtp_already_appended_; }
    int last_commit_mtp_main_forward_token_count() const { return last_commit_mtp_main_forward_token_count_; }
    bool last_commit_mtp_allow_speculative_discard() const { return last_commit_mtp_allow_speculative_discard_; }
    int last_commit_mtp_position_offset_override() const { return last_commit_mtp_position_offset_override_; }
    const std::vector<int32_t> &last_commit_mtp_tokens() const { return last_commit_mtp_tokens_; }
    bool last_commit_mtp_checkpoint_valid() const { return last_commit_mtp_checkpoint_valid_; }
    bool last_commit_mtp_checkpoint_logical() const { return last_commit_mtp_checkpoint_logical_; }
    int last_commit_mtp_checkpoint_cached_tokens() const { return last_commit_mtp_checkpoint_cached_tokens_; }
    PrefixStateProvenance last_commit_mtp_checkpoint_provenance() const
    {
        return last_commit_mtp_checkpoint_provenance_;
    }
    const MTPSpecStepPlan &last_mtp_spec_state_plan() const { return last_mtp_spec_state_plan_; }
    const MTPSpecStepPlanBatch &last_mtp_spec_state_batch() const { return last_mtp_spec_state_batch_; }
    size_t set_all_position_logits_call_count() const { return set_all_position_logits_calls_.load(std::memory_order_relaxed); }
    size_t set_row_indexed_all_position_logits_call_count() const { return set_row_indexed_all_position_logits_calls_.load(std::memory_order_relaxed); }
    size_t set_mtp_spec_verifier_input_plan_call_count() const { return set_mtp_spec_verifier_input_plan_calls_.load(std::memory_order_relaxed); }
    size_t clear_mtp_spec_verifier_input_plan_call_count() const { return clear_mtp_spec_verifier_input_plan_calls_.load(std::memory_order_relaxed); }
    size_t apply_penalties_on_device_call_count() const { return apply_penalties_on_device_calls_; }
    size_t apply_penalties_to_mtp_logits_call_count() const { return apply_penalties_to_mtp_logits_calls_; }
    size_t get_all_position_logits_local_info_call_count() const { return get_all_position_logits_local_info_calls_.load(std::memory_order_relaxed); }
    size_t consume_all_position_logits_local_info_call_count() const { return consume_all_position_logits_local_info_calls_.load(std::memory_order_relaxed); }
    bool compute_all_position_logits() const { return compute_all_position_logits_; }
    bool compute_row_indexed_all_position_logits() const { return compute_row_indexed_all_position_logits_; }
    int row_indexed_all_position_logit_rows() const { return row_indexed_all_position_logit_rows_; }
    size_t apply_penalties_to_all_position_row_call_count() const { return apply_penalties_to_all_position_row_calls_; }
    size_t set_skip_decode_call_count() const { return set_skip_decode_calls_; }
    size_t set_skip_prefill_call_count() const { return set_skip_prefill_calls_; }
    bool skip_logits_gather_decode() const { return skip_logits_gather_decode_; }
    bool skip_logits_gather_prefill() const { return skip_logits_gather_prefill_; }
    size_t set_all_position_sync_deferral_call_count() const { return set_all_position_sync_deferral_calls_; }
    size_t set_main_decode_sync_deferral_call_count() const { return set_main_decode_sync_deferral_calls_; }
    bool all_position_sync_deferral_enabled() const { return all_position_sync_deferral_enabled_; }
    bool main_decode_sync_deferral_enabled() const { return main_decode_sync_deferral_enabled_; }
    size_t build_stochastic_processed_rows_call_count() const { return build_stochastic_processed_rows_calls_; }
    size_t sample_stochastic_draft_proposal_call_count() const { return sample_stochastic_draft_proposal_calls_; }
    size_t sample_stochastic_distribution_call_count() const { return sample_stochastic_distribution_calls_; }
    size_t build_stochastic_distributions_call_count() const
    {
        return build_stochastic_distributions_calls_;
    }
    size_t build_stochastic_distribution_call_count() const
    {
        return build_stochastic_distribution_calls_;
    }
    size_t prepare_mtp_verifier_input_tokens_call_count() const
    {
        return prepare_mtp_verifier_input_tokens_calls_;
    }
    size_t prepare_mtp_verifier_input_tokens_from_device_call_count() const
    {
        return prepare_mtp_verifier_input_tokens_from_device_calls_;
    }
    size_t prepare_mtp_verifier_input_tokens_from_host_row_call_count() const
    {
        return prepare_mtp_verifier_input_tokens_from_host_row_calls_;
    }
    const std::vector<int32_t> &last_verifier_host_row_tokens() const
    {
        return last_verifier_host_row_tokens_;
    }
    size_t stage_stochastic_draft_tokens_call_count() const
    {
        return stage_stochastic_draft_tokens_calls_;
    }
    size_t record_target_sample_slot_ready_call_count() const
    {
        return record_target_sample_slot_ready_calls_;
    }
    size_t target_sample_producer_slot_acquisition_count() const
    {
        return target_sample_producer_slot_acquisitions_;
    }
    size_t target_sample_destination_slot_acquisition_count() const
    {
        return target_sample_destination_slot_acquisitions_;
    }
    int last_recorded_target_sample_slot() const
    {
        return last_recorded_target_sample_slot_;
    }
    int32_t draft_sample_token(int slot) const
    {
        if (slot < 0 ||
            slot >= static_cast<int>(draft_sample_tokens_.size()))
            return -1;
        return draft_sample_tokens_[static_cast<size_t>(slot)];
    }
    bool draft_sample_slot_ready(int slot) const
    {
        if (slot < 0 ||
            slot >= static_cast<int>(draft_sample_slot_ready_.size()))
            return false;
        return draft_sample_slot_ready_[static_cast<size_t>(slot)];
    }
    int32_t target_sample_token(int slot) const
    {
        if (slot < 0 ||
            slot >= static_cast<int>(target_sample_tokens_.size()))
            return -1;
        return target_sample_tokens_[static_cast<size_t>(slot)];
    }
    bool target_sample_slot_ready(int slot) const
    {
        if (slot < 0 ||
            slot >= static_cast<int>(target_sample_slot_ready_.size()))
            return false;
        return target_sample_slot_ready_[static_cast<size_t>(slot)];
    }
    size_t stage_stochastic_target_token_call_count() const
    {
        return stage_stochastic_target_token_calls_;
    }
    size_t verify_stochastic_batch_outcome_call_count() const { return verify_stochastic_batch_outcome_calls_; }
    size_t verify_stochastic_request_batch_outcome_call_count() const { return verify_stochastic_request_batch_outcome_calls_; }
    size_t verify_greedy_all_position_batch_outcome_call_count() const { return verify_greedy_all_position_batch_outcome_calls_; }
    size_t forward_mtp_from_resident_logical_state_call_count() const
    {
        return forward_mtp_from_resident_logical_state_calls_;
    }
    int last_resident_logical_state_request_index() const
    {
        return last_resident_logical_state_request_index_;
    }
    int32_t last_verifier_first_token() const { return last_verifier_first_token_; }
    int last_verifier_first_target_sample_slot() const { return last_verifier_first_target_sample_slot_; }
    int last_verifier_first_draft_slot() const { return last_verifier_first_draft_slot_; }
    int last_verifier_draft_token_count() const { return last_verifier_draft_token_count_; }
    int last_verifier_total_input_tokens() const { return last_verifier_total_input_tokens_; }
    int last_staged_first_draft_slot() const { return last_staged_first_draft_slot_; }
    int last_staged_target_sample_slot() const { return last_staged_target_sample_slot_; }
    int32_t last_staged_target_token() const { return last_staged_target_token_; }
    const std::vector<int32_t> &last_staged_draft_tokens() const
    {
        return last_staged_draft_tokens_;
    }
    int last_stochastic_row_count() const { return last_stochastic_row_count_; }
    bool last_use_vllm_probability_rejection() const { return last_use_vllm_probability_rejection_; }
    size_t prefix_live_capture_call_count() const { return prefix_live_capture_calls_.load(std::memory_order_relaxed); }
    size_t prefix_live_restore_call_count() const { return prefix_live_restore_calls_.load(std::memory_order_relaxed); }
    size_t prefix_live_truncate_call_count() const { return prefix_live_truncate_calls_.load(std::memory_order_relaxed); }

    void reset_call_counts()
    {
        forward_calls_.store(0, std::memory_order_relaxed);
        clear_cache_calls_.store(0, std::memory_order_relaxed);
        forward_mtp_calls_.store(0, std::memory_order_relaxed);
        forward_mtp_from_last_draft_calls_.store(0, std::memory_order_relaxed);
        sample_mtp_logits_calls_ = 0;
        sample_greedy_on_device_calls_ = 0;
        sample_on_device_calls_ = 0;
        commit_mtp_shifted_rows_calls_ = 0;
        ensure_mtp_checkpoint_terminal_hidden_calls_ = 0;
        publish_mtp_spec_state_calls_.store(0, std::memory_order_relaxed);
        set_all_position_logits_calls_.store(0, std::memory_order_relaxed);
        set_row_indexed_all_position_logits_calls_.store(0, std::memory_order_relaxed);
        set_mtp_spec_verifier_input_plan_calls_.store(0, std::memory_order_relaxed);
        clear_mtp_spec_verifier_input_plan_calls_.store(0, std::memory_order_relaxed);
        get_logits_local_info_calls_.store(0, std::memory_order_relaxed);
        consume_logits_local_info_calls_.store(0, std::memory_order_relaxed);
        get_mtp_logits_local_info_calls_.store(0, std::memory_order_relaxed);
        consume_mtp_logits_local_info_calls_.store(0, std::memory_order_relaxed);
        get_all_position_logits_local_info_calls_.store(0, std::memory_order_relaxed);
        consume_all_position_logits_local_info_calls_.store(0, std::memory_order_relaxed);
        prefix_live_capture_calls_.store(0, std::memory_order_relaxed);
        prefix_live_restore_calls_.store(0, std::memory_order_relaxed);
        prefix_live_truncate_calls_.store(0, std::memory_order_relaxed);
        set_skip_decode_calls_ = 0;
        set_skip_prefill_calls_ = 0;
        set_all_position_sync_deferral_calls_ = 0;
        set_main_decode_sync_deferral_calls_ = 0;
        prepare_mtp_verifier_input_tokens_calls_ = 0;
        prepare_mtp_verifier_input_tokens_from_device_calls_ = 0;
        prepare_mtp_verifier_input_tokens_from_host_row_calls_ = 0;
        stage_stochastic_draft_tokens_calls_ = 0;
        stage_stochastic_target_token_calls_ = 0;
        forward_mtp_from_device_draft_calls_ = 0;
        forward_mtp_from_device_target_calls_ = 0;
        record_target_sample_slot_ready_calls_ = 0;
        target_sample_producer_slot_acquisitions_ = 0;
        target_sample_destination_slot_acquisitions_ = 0;
        last_recorded_target_sample_slot_ = -1;
        last_verifier_host_row_tokens_.clear();
        last_staged_draft_tokens_.clear();
        draft_sample_slot_ready_.fill(false);
    }

private:
    /**
     * @brief Attach a request-scoped shifted-cache ownership lease to an outcome.
     *
     * Real GPU runners expose canonical per-depth cache-count device pointers
     * and an event fence owned by the active MTP session.  These unit tests use
     * ordinary process memory as their fake device address space, but retain
     * the same pointer, stream, event, and generation lifetime so RankOrchestrator
     * exercises the production ownership checks rather than a weaker mock ABI.
     */
    void attachMockResidentMTPTransaction(
        DeviceSpeculativeOutcomeHandle *out_handle,
        int request_count)
    {
        if (!out_handle || request_count <= 0 ||
            request_count > kMockResidentOutcomeRequestCapacity)
        {
            return;
        }

        std::fill(
            resident_shifted_cached_tokens_.begin(),
            resident_shifted_cached_tokens_.end(),
            position_);
        auto state = std::make_shared<DeviceResidentMTPTransactionState>();
        state->device = device_id_;
        state->request_count = request_count;
        state->shifted_cached_tokens_device_by_depth = {
            resident_shifted_cached_tokens_.data()};
        state->producer_stream = &resident_stream_token_;
        state->ready_event = std::shared_ptr<void>(
            &resident_mtp_transaction_ready_event_token_,
            [](void *) {});
        state->session_epoch = 1;
        state->mutation_generation = ++resident_mtp_transaction_generation_;
        resident_mtp_transaction_state_ = std::move(state);
        out_handle->mtp_transaction.state = resident_mtp_transaction_state_;
    }

    bool sampleMockAllPositionRows(
        int start_row,
        int row_count,
        int32_t *out_tokens) const
    {
        if (start_row < 0 ||
            row_count <= 0 ||
            !out_tokens ||
            config_.vocab_size <= 0 ||
            all_position_logits_.empty())
        {
            return false;
        }

        const size_t vocab = static_cast<size_t>(config_.vocab_size);
        for (int i = 0; i < row_count; ++i)
        {
            const size_t row =
                static_cast<size_t>(start_row + i);
            const size_t offset = row * vocab;
            if (offset + vocab > all_position_logits_.size())
                return false;

            const float *row_logits =
                all_position_logits_.data() + offset;
            int best = 0;
            float best_value = row_logits[0];
            for (int token = 1; token < config_.vocab_size; ++token)
            {
                const float value = row_logits[static_cast<size_t>(token)];
                if (value > best_value)
                {
                    best = token;
                    best_value = value;
                }
            }
            out_tokens[static_cast<size_t>(i)] =
                static_cast<int32_t>(best);
        }
        return true;
    }

    void writeResidentOutcomeRow(
        int request_index,
        const DeviceSpeculativeVerifyBatchOutcome &outcome)
    {
        using namespace sampling_math;
        const size_t token_base =
            static_cast<size_t>(request_index) *
            static_cast<size_t>(kSpeculativeBatchMaxOutputTokens);
        const size_t meta_base =
            static_cast<size_t>(request_index) *
            static_cast<size_t>(kSpeculativeBatchMetaCount);

        for (int i = 0; i < kSpeculativeBatchMaxOutputTokens; ++i)
        {
            staged_resident_output_tokens_[token_base + static_cast<size_t>(i)] =
                outcome.output_tokens[static_cast<size_t>(i)];
        }

        int *meta = staged_resident_meta_.data() + meta_base;
        std::fill(meta, meta + kSpeculativeBatchMetaCount, 0);
        meta[kSpecBatchMetaOk] = outcome.ok ? 1 : 0;
        meta[kSpecBatchMetaOutputCount] = outcome.output_token_count;
        meta[kSpecBatchMetaAcceptedSpeculativePrefix] =
            outcome.accepted_speculative_prefix;
        meta[kSpecBatchMetaTargetVerifierStateCommitCount] =
            outcome.target_verifier_state_commit_count;
        meta[kSpecBatchMetaReadyToken] = outcome.ready_token;
        meta[kSpecBatchMetaRejectedVerifiedToken] =
            outcome.rejected_verified_token;
        meta[kSpecBatchMetaStoppedOnOutput] =
            outcome.stopped_on_output ? 1 : 0;
        meta[kSpecBatchMetaAllSpeculativeAccepted] =
            outcome.all_speculative_accepted ? 1 : 0;
        meta[kSpecBatchMetaConsumedVerifierRows] =
            outcome.consumed_verifier_rows;
        meta[kSpecBatchMetaSampledTerminal] =
            outcome.sampled_terminal ? 1 : 0;
    }

    Config config_;
    int position_;
    std::vector<float> logits_;
    std::vector<float> mtp_logits_;
    std::vector<float> all_position_logits_;
    std::unordered_map<std::string, std::vector<float>> snapshots_;
    std::unordered_map<std::string, std::pair<size_t, size_t>> snapshot_shapes_;
    std::unordered_map<std::string, SnapshotPublication> snapshot_publications_;
    std::shared_ptr<FP32Tensor> logits_local_;
    std::shared_ptr<FP32Tensor> mtp_logits_local_;
    std::shared_ptr<FP32Tensor> all_position_logits_local_;
    std::shared_ptr<ForwardMTPRendezvous> forward_mtp_rendezvous_;
    std::shared_ptr<MTPPublicationRendezvous> mtp_publication_rendezvous_;
    std::shared_ptr<ChainedMTPRendezvous> chained_mtp_rendezvous_;
    PrefixLookupResult prefix_lookup_result_;
    uint64_t prepared_prefix_fingerprint_ = 0u;
    std::vector<int32_t> prepared_prefix_tokens_;
    std::vector<int> prepared_prefix_checkpoints_;
    size_t prepared_prefix_block_count_ = 0u;
    DeviceId device_id_ = DeviceId::cpu();
    DeviceMoERebalanceMaintenanceExecutionPolicy device_moe_ticket_policy_ =
        DeviceMoERebalanceMaintenanceExecutionPolicy::Inactive;
    DeviceMoERebalanceHostedObservationSchedule
        device_moe_observation_schedule_{1u, 1u, 1u};
    DeviceMoERebalanceDispatchTicket device_moe_dispatch_ticket_{};
    DeviceMoERebalanceDispatchTicket last_submitted_device_moe_ticket_{};
    std::shared_ptr<DeviceMoETicketProtocolProbe>
        device_moe_ticket_protocol_probe_;
    std::atomic<size_t> device_moe_ticket_observation_calls_{0};
    std::atomic<size_t> device_moe_ticket_submission_calls_{0};
    std::atomic<size_t> device_moe_known_non_due_boundary_calls_{0};
    bool device_moe_ticket_observation_ok_ = true;
    bool device_moe_ticket_submission_ok_ = true;
    bool device_moe_known_non_due_boundary_ok_ = true;
    std::optional<int> prefix_probe_position_override_;
    mutable PrefixProbeCapturePolicy observed_prefix_probe_policy_;
    std::vector<int32_t> prefix_probe_verifier_draft_tokens_;
    std::optional<int32_t> prefix_probe_verifier_condition_token_;
    bool prefix_populate_ok_ = true;
    bool prefix_harvest_ok_ = true;
    bool prefix_terminal_restore_ok_ = true;
    bool prefix_terminal_restore_requires_blocks_ = false;
    bool prefix_populate_invalidates_resident_logical_state_ = false;
    bool forward_mtp_ok_ = true;
    bool supports_chained_mtp_drafts_ = false;
    bool forward_mtp_from_last_draft_ok_ = true;
    bool commit_mtp_shifted_rows_ok_ = true;
    bool commit_mtp_checkpoint_terminal_hidden_ok_ = true;
    bool ensure_mtp_checkpoint_terminal_hidden_ok_ = true;
    bool supports_mtp_spec_state_publication_ = false;
    bool supports_device_resident_mtp_spec_state_publication_ = false;
    bool uses_mirrored_localtp_mtp_head_for_verifier_ = false;
    MTPVerifierRowCapability mtp_verifier_row_capability_;
    bool supports_greedy_all_position_batch_outcome_ = true;
    bool publish_mtp_spec_state_ok_ = true;
    bool set_all_position_logits_ok_ = true;
    bool set_row_indexed_all_position_logits_ok_ = true;
    bool set_mtp_spec_verifier_input_plan_ok_ = true;
    bool compute_all_position_logits_ = false;
    bool compute_row_indexed_all_position_logits_ = false;
    int row_indexed_all_position_logit_rows_ = 0;
    std::string mtp_unsupported_reason_;
    std::unique_ptr<MoERebalanceController> moe_rebalance_controller_;
    bool supports_mtp_sidecar_logits_stream_handoff_ = false;
    bool supports_mtp_device_draft_token_input_ = false;
    bool supports_mtp_sidecar_preserves_main_state_ = false;
    bool supports_mtp_shifted_row_reuse_from_sidecar_ = false;
    bool supports_device_stochastic_mtp_verification_ = false;
    bool apply_penalties_on_device_ok_ = true;
    bool apply_penalties_to_mtp_logits_ok_ = true;
    bool apply_penalties_to_all_position_row_ok_ = true;
    bool verify_greedy_all_position_batch_outcome_ok_ = true;
    bool stochastic_device_ops_ok_ = true;
    bool skip_logits_gather_decode_ = false;
    bool skip_logits_gather_prefill_ = false;
    bool all_position_sync_deferral_enabled_ = false;
    bool main_decode_sync_deferral_enabled_ = false;
    bool consume_unused_replicated_main_logits_publication_ok_ = true;
    bool resident_logical_state_valid_ = false;
    int resident_logical_state_request_count_ = 0;
    mutable int resident_stream_token_ = 0;
    mutable int resident_ready_event_token_ = 0;
    int stochastic_sample_token_ = 17;
    bool prefix_live_capture_ok_ = true;
    bool prefix_live_restore_ok_ = true;
    bool prefix_live_truncate_ok_ = true;
    uint64_t moe_placement_epoch_ = 0;
    int32_t last_mtp_condition_token_ = -1;
    int32_t last_chained_mtp_condition_token_ = -1;
    int last_chained_mtp_position_id_ = -1;
    size_t forward_mtp_from_device_draft_calls_ = 0;
    size_t forward_mtp_from_device_target_calls_ = 0;
    size_t commit_mtp_device_target_sample_calls_ = 0;
    int last_device_draft_sample_slot_ = -1;
    int last_device_target_sample_slot_ = -1;
    int last_device_token_sidecar_position_id_ = -1;
    int last_commit_mtp_device_target_sample_slot_ = -1;
    int last_commit_mtp_already_appended_ = 0;
    int last_commit_mtp_main_forward_token_count_ = 0;
    int last_commit_mtp_position_offset_override_ = -1;
    int last_commit_mtp_checkpoint_cached_tokens_ = -1;
    size_t ensure_mtp_checkpoint_terminal_hidden_calls_ = 0;
    bool last_commit_mtp_allow_speculative_discard_ = false;
    bool last_commit_mtp_checkpoint_valid_ = false;
    bool last_commit_mtp_checkpoint_logical_ = false;
    PrefixStateProvenance last_commit_mtp_checkpoint_provenance_ =
        PrefixStateProvenance::Unknown;
    MTPSpecStepPlan last_mtp_spec_state_plan_;
    MTPSpecStepPlanBatch last_mtp_spec_state_batch_;
    MTPSpecDecodeVerifierInputPlan last_mtp_spec_verifier_input_plan_;
    size_t sample_mtp_logits_calls_ = 0;
    size_t sample_greedy_on_device_calls_ = 0;
    size_t sample_greedy_main_target_slot_calls_ = 0;
    size_t sample_on_device_calls_ = 0;
    size_t consume_unused_replicated_main_logits_publication_calls_ = 0;
    size_t commit_mtp_shifted_rows_calls_ = 0;
    size_t commit_mtp_checkpoint_terminal_hidden_calls_ = 0;
    size_t commit_mtp_initial_device_outcome_calls_ = 0;
    size_t apply_penalties_on_device_calls_ = 0;
    size_t apply_penalties_to_mtp_logits_calls_ = 0;
    size_t apply_penalties_to_all_position_row_calls_ = 0;
    size_t build_stochastic_distribution_calls_ = 0;
    size_t build_stochastic_distributions_calls_ = 0;
    size_t build_stochastic_processed_rows_calls_ = 0;
    size_t sample_stochastic_draft_proposal_calls_ = 0;
    size_t sample_stochastic_distribution_calls_ = 0;
    size_t set_skip_decode_calls_ = 0;
    size_t set_skip_prefill_calls_ = 0;
    size_t set_all_position_sync_deferral_calls_ = 0;
    size_t set_main_decode_sync_deferral_calls_ = 0;
    size_t prepare_mtp_verifier_input_tokens_calls_ = 0;
    size_t prepare_mtp_verifier_input_tokens_from_device_calls_ = 0;
    size_t prepare_mtp_verifier_input_tokens_from_host_row_calls_ = 0;
    size_t stage_stochastic_draft_tokens_calls_ = 0;
    size_t stage_stochastic_target_token_calls_ = 0;
    size_t verify_stochastic_batch_outcome_calls_ = 0;
    size_t verify_stochastic_request_batch_outcome_calls_ = 0;
    size_t verify_greedy_all_position_batch_outcome_calls_ = 0;
    size_t forward_mtp_from_resident_logical_state_calls_ = 0;
    size_t last_penalty_count_ = 0;
    int last_penalty_vocab_size_ = 0;
    int last_all_position_penalty_row_ = -1;
    int last_stochastic_row_ = -1;
    int last_stochastic_slot_ = -1;
    int last_stochastic_row_count_ = 0;
    int last_stochastic_vocab_size_ = 0;
    int last_stop_token_count_ = 0;
    int32_t last_verifier_first_token_ = -1;
    int last_verifier_first_target_sample_slot_ = -1;
    int last_verifier_first_draft_slot_ = -1;
    int last_verifier_draft_token_count_ = 0;
    int last_verifier_total_input_tokens_ = 0;
    int last_staged_first_draft_slot_ = -1;
    int last_staged_target_sample_slot_ = -1;
    int32_t last_staged_target_token_ = -1;
    size_t record_target_sample_slot_ready_calls_ = 0;
    int last_recorded_target_sample_slot_ = -1;
    size_t target_sample_producer_slot_acquisitions_ = 0;
    size_t target_sample_destination_slot_acquisitions_ = 0;
    int last_resident_logical_state_request_index_ = -1;
    float last_stochastic_threshold_ = 0.0f;
    bool last_use_vllm_probability_rejection_ = false;
    std::vector<int32_t> resident_target_positions_;
    std::vector<int32_t> resident_target_sequence_lengths_;
    std::vector<int32_t> resident_accepted_state_counts_;
    std::vector<int32_t> resident_next_condition_tokens_;
    std::vector<int32_t> resident_all_drafts_accepted_flags_;
    std::vector<int32_t> resident_stopped_flags_;
    std::vector<int32_t> resident_publication_ok_flags_;
    std::array<int32_t, 8> verifier_device_tokens_{};
    std::array<int32_t, 8> verifier_device_tokens_from_device_first_{};
    std::array<int32_t, 8> verifier_device_tokens_from_host_row_{};
    std::vector<int32_t> last_verifier_host_row_tokens_;
    std::vector<int32_t> last_staged_draft_tokens_;
    std::array<int32_t, sampling_math::kSpeculativeBatchMaxRows>
        draft_sample_tokens_{};
    std::array<bool, sampling_math::kSpeculativeBatchMaxRows>
        draft_sample_slot_ready_{};
    std::array<int32_t, sampling_math::kSpeculativeBatchMaxRows>
        target_sample_tokens_{};
    std::array<bool, sampling_math::kSpeculativeBatchMaxRows>
        target_sample_slot_ready_{};
    std::array<int, sampling_math::kSpeculativeBatchMaxRows>
        target_sample_stream_tokens_{};
    size_t prefix_lookup_calls_ = 0;
    size_t prefix_populate_calls_ = 0;
    size_t prefix_harvest_calls_ = 0;
    size_t prefix_terminal_restore_calls_ = 0;
    int harvested_prompt_token_count_ = 0;
    uint64_t harvested_prefix_admission_fingerprint_ = 0;
    std::vector<int> populated_prefix_tokens_;
    std::vector<bool> populated_prefix_restore_model_runtime_state_;
    std::vector<int> terminal_restored_tokens_;
    std::vector<int32_t> prefix_lookup_tokens_;
    std::vector<int32_t> harvested_prefix_tokens_;
    std::vector<int32_t> last_commit_mtp_tokens_;
    mutable std::atomic<size_t> forward_calls_{0};
    mutable std::atomic<size_t> clear_cache_calls_{0};
    mutable std::atomic<size_t> forward_mtp_calls_{0};
    mutable std::atomic<size_t> forward_mtp_from_last_draft_calls_{0};
    mutable std::atomic<size_t> publish_mtp_spec_state_calls_{0};
    mutable std::atomic<size_t> publish_mtp_spec_state_batch_calls_{0};
    mutable std::atomic<size_t>
        publish_grouped_decode_equivalent_mtp_spec_state_batch_calls_{0};
    mutable std::atomic<size_t>
        publish_device_resident_mtp_spec_state_batch_calls_{0};
    mutable std::atomic<size_t> set_all_position_logits_calls_{0};
    mutable std::atomic<size_t> set_row_indexed_all_position_logits_calls_{0};
    mutable std::atomic<size_t> set_mtp_spec_verifier_input_plan_calls_{0};
    mutable std::atomic<size_t> clear_mtp_spec_verifier_input_plan_calls_{0};
    mutable std::atomic<size_t> get_logits_local_info_calls_{0};
    mutable std::atomic<size_t> consume_logits_local_info_calls_{0};
    mutable std::atomic<size_t> get_mtp_logits_local_info_calls_{0};
    mutable std::atomic<size_t> consume_mtp_logits_local_info_calls_{0};
    mutable std::atomic<size_t> get_all_position_logits_local_info_calls_{0};
    mutable std::atomic<size_t> consume_all_position_logits_local_info_calls_{0};
    mutable std::atomic<size_t> prefix_live_capture_calls_{0};
    mutable std::atomic<size_t> prefix_live_restore_calls_{0};
    mutable std::atomic<size_t> prefix_live_truncate_calls_{0};
    static constexpr int kMockResidentOutcomeRequestCapacity = 4;
    std::array<int32_t,
               sampling_math::kSpeculativeBatchMaxOutputTokens *
                   kMockResidentOutcomeRequestCapacity>
        staged_resident_output_tokens_{};
    std::array<int,
               sampling_math::kSpeculativeBatchMetaCount *
                   kMockResidentOutcomeRequestCapacity>
        staged_resident_meta_{};
    mutable int resident_outcome_ready_event_token_ = 0;
    mutable int resident_mtp_transaction_ready_event_token_ = 0;
    uint64_t resident_mtp_transaction_generation_ = 0;
    std::array<int, kMockResidentOutcomeRequestCapacity>
        resident_shifted_cached_tokens_{};
    std::shared_ptr<DeviceResidentMTPTransactionState>
        resident_mtp_transaction_state_;
};

// =============================================================================
// MockLocalTPContext - Mock for LOCAL TP context
// =============================================================================

/**
 * @brief Mock LOCAL TP context for testing collective operations
 *
 * Tracks synchronization calls and provides configurable devices/weights.
 */
class MockLocalTPContext : public ILocalTPContext
{
public:
    struct Config
    {
        std::vector<GlobalDeviceAddress> devices;
        std::vector<float> weights;
        CollectiveBackendType backend = CollectiveBackendType::HOST;
        bool allreduce_should_fail = false;
        bool allgather_should_fail = false;
        bool sideband_should_fail = false;
    };

    MockLocalTPContext() : MockLocalTPContext(Config{}) {}

    explicit MockLocalTPContext(const Config &config)
        : config_(config)
    {
        // Default to 2 CPU devices if none specified
        if (config_.devices.empty())
        {
            config_.devices.push_back(GlobalDeviceAddress::cpu());
            config_.devices.push_back(GlobalDeviceAddress::cpu());
        }
        // Default to equal weights
        if (config_.weights.empty())
        {
            float equal = 1.0f / static_cast<float>(config_.devices.size());
            config_.weights.resize(config_.devices.size(), equal);
        }
    }

    // =====================================================================
    // ILocalTPContext Configuration API
    // =====================================================================

    const std::vector<GlobalDeviceAddress> &devices() const override
    {
        return config_.devices;
    }

    const std::vector<float> &weights() const override
    {
        return config_.weights;
    }

    CollectiveBackendType backend() const override
    {
        return config_.backend;
    }

    int degree() const override
    {
        return static_cast<int>(config_.devices.size());
    }

    int myIndex() const override { return 0; }

    // =====================================================================
    // ILocalTPContext Collective Operations
    // =====================================================================

    bool allreduce(TensorBase * /*tensor*/) override
    {
        allreduce_calls_.fetch_add(1, std::memory_order_relaxed);
        return !config_.allreduce_should_fail;
    }

    bool allreduce(TensorBase *tensor, const std::string & /*stage_name*/, size_t /*count*/ = 0) override
    {
        return allreduce(tensor);
    }

    bool allreduce(const TensorBase * /*input*/, TensorBase * /*output*/) override
    {
        allreduce_calls_.fetch_add(1, std::memory_order_relaxed);
        return !config_.allreduce_should_fail;
    }

    bool allgather(const TensorBase * /*local_shard*/, TensorBase * /*global_tensor*/) override
    {
        allgather_calls_.fetch_add(1, std::memory_order_relaxed);
        return !config_.allgather_should_fail;
    }

    bool gatherFromDevices(
        const std::vector<const TensorBase *> &shards,
        TensorBase *output) override
    {
        gather_from_devices_calls_.fetch_add(1, std::memory_order_relaxed);

        // Simple mock implementation: copy data from shards to output
        if (shards.empty() || !output)
        {
            return false;
        }

        float *dst = output->mutable_data();
        size_t offset = 0;
        for (const auto *shard : shards)
        {
            if (shard)
            {
                const float *src = shard->data();
                size_t count = shard->numel();
                std::memcpy(dst + offset, src, count * sizeof(float));
                offset += count;
            }
        }
        return !config_.allgather_should_fail;
    }

    bool reduceScatter(const TensorBase * /*input*/, TensorBase * /*output_shard*/) override
    {
        reduce_scatter_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    // =====================================================================
    // ILocalTPContext Synchronization
    // =====================================================================

    void synchronize() override
    {
        synchronize_calls_.fetch_add(1, std::memory_order_relaxed);
    }

    // =====================================================================
    // ILocalTPContext Device Management
    // =====================================================================

    int indexForDevice(const GlobalDeviceAddress &device) const override
    {
        for (size_t i = 0; i < config_.devices.size(); ++i)
        {
            if (config_.devices[i] == device)
            {
                return static_cast<int>(i);
            }
        }
        return -1;
    }

    const GlobalDeviceAddress &deviceAt(int index) const override
    {
        if (index < 0 || index >= static_cast<int>(config_.devices.size()))
        {
            throw std::out_of_range("MockLocalTPContext::deviceAt: index out of range");
        }
        return config_.devices[static_cast<size_t>(index)];
    }

    float weightForDevice(const GlobalDeviceAddress &device) const override
    {
        int idx = indexForDevice(device);
        return (idx >= 0) ? config_.weights[static_cast<size_t>(idx)] : 0.0f;
    }

    // =====================================================================
    // ILocalTPContext Sharding Utilities
    // =====================================================================

    int headsForDevice(const GlobalDeviceAddress &device, int total_heads) const override
    {
        float w = weightForDevice(device);
        return static_cast<int>(w * static_cast<float>(total_heads) + 0.5f);
    }

    std::pair<int, int> rowRangeForDevice(
        const GlobalDeviceAddress &device, int total_rows) const override
    {
        int idx = indexForDevice(device);
        if (idx < 0)
            return {0, 0};

        float cumulative = 0.0f;
        for (int i = 0; i < idx; ++i)
        {
            cumulative += config_.weights[static_cast<size_t>(i)];
        }
        int start = static_cast<int>(cumulative * static_cast<float>(total_rows));
        int end = static_cast<int>((cumulative + config_.weights[static_cast<size_t>(idx)]) * static_cast<float>(total_rows));
        return {start, end};
    }

    std::pair<int, int> colRangeForDevice(
        const GlobalDeviceAddress &device, int total_cols) const override
    {
        return rowRangeForDevice(device, total_cols);
    }

    // =====================================================================
    // ILocalTPContext BAR Registry (no-ops for tests)
    // =====================================================================

    void registerBARBackedOutput(
        const std::string & /*stage_name*/,
        const GlobalDeviceAddress & /*device*/,
        TensorBase * /*tensor*/) override
    {
        // No-op for unit tests
    }

    bool hasBARBackedOutputs(const std::string & /*stage_name*/) const override { return false; }
    void clearBARBackedOutputs() override {}
    bool reserveCollectiveResources(
        size_t /*bytes*/,
        size_t /*fp16_scratch_elements*/,
        const std::shared_ptr<PhysicalMemoryAuthority> & /*memory_authority*/) override { return true; }

    // =====================================================================
    // ILocalTPContext Broadcast (no-op)
    // =====================================================================
    bool broadcast(TensorBase * /*tensor*/, int /*source_device_index*/ = 0) override
    {
        broadcast_calls_.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    bool collectiveSidebandOnStream(
        const std::vector<LocalTPCollectiveSidebandBuffer> &sidebands,
        int device_index,
        void *producer_stream,
        const std::string & /*anchor_stage_name*/) override
    {
        if (!producer_stream)
            throw std::invalid_argument("MockLocalTPContext::collectiveSidebandOnStream requires a non-null stream");

        collective_sideband_calls_.fetch_add(1, std::memory_order_relaxed);
        if (config_.sideband_should_fail)
            return false;

        const int degree_count = degree();
        if (device_index < 0 || device_index >= degree_count)
            return false;
        if (degree_count <= 1 || sidebands.empty())
            return true;

        std::unique_lock<std::mutex> lock(sideband_mutex_);
        const int generation = sideband_generation_;
        if (sideband_generation_sidebands_.empty())
            sideband_generation_sidebands_.resize(static_cast<size_t>(degree_count));
        if (!sideband_generation_sidebands_[static_cast<size_t>(device_index)].empty())
            return false;

        sideband_generation_sidebands_[static_cast<size_t>(device_index)] =
            sidebands;
        ++sideband_arrivals_;
        if (sideband_arrivals_ == degree_count)
        {
            const bool ok = completeMockSidebandGenerationLocked();
            sideband_generation_result_ = ok;
            sideband_arrivals_ = 0;
            sideband_generation_sidebands_.clear();
            ++sideband_generation_;
            lock.unlock();
            sideband_cv_.notify_all();
            return ok;
        }

        const bool completed = sideband_cv_.wait_for(
            lock,
            std::chrono::milliseconds(500),
            [this, generation]()
            {
                return sideband_generation_ != generation;
            });
        return completed && sideband_generation_result_;
    }

    bool collectiveSidebandsMultiOnStreams(
        const std::vector<std::vector<LocalTPCollectiveSidebandBuffer>>
            &participant_sidebands,
        const std::vector<void *> &producer_streams,
        const std::string & /*publication_name*/) override
    {
        collective_sideband_calls_.fetch_add(1, std::memory_order_relaxed);
        if (config_.sideband_should_fail ||
            participant_sidebands.size() != static_cast<size_t>(degree()) ||
            producer_streams.size() != static_cast<size_t>(degree()))
        {
            return false;
        }
        for (void *stream : producer_streams)
        {
            if (!stream)
            {
                throw std::invalid_argument(
                    "MockLocalTPContext::collectiveSidebandsMultiOnStreams requires non-null streams");
            }
        }

        std::lock_guard<std::mutex> lock(sideband_mutex_);
        sideband_generation_sidebands_ = participant_sidebands;
        const bool result = completeMockSidebandGenerationLocked();
        sideband_generation_sidebands_.clear();
        return result;
    }

    void requestAbort() override {}
    bool isAbortRequested() const override { return false; }

    // =====================================================================
    // Test Utilities
    // =====================================================================

    size_t synchronize_call_count() const
    {
        return synchronize_calls_.load(std::memory_order_relaxed);
    }

    size_t allreduce_call_count() const
    {
        return allreduce_calls_.load(std::memory_order_relaxed);
    }

    size_t allgather_call_count() const
    {
        return allgather_calls_.load(std::memory_order_relaxed);
    }

    size_t broadcast_call_count() const
    {
        return broadcast_calls_.load(std::memory_order_relaxed);
    }

    size_t gather_from_devices_call_count() const
    {
        return gather_from_devices_calls_.load(std::memory_order_relaxed);
    }

    size_t collective_sideband_call_count() const
    {
        return collective_sideband_calls_.load(std::memory_order_relaxed);
    }

    size_t collective_sideband_broadcast_count() const
    {
        return collective_sideband_broadcasts_.load(std::memory_order_relaxed);
    }

    void reset_call_counts()
    {
        synchronize_calls_.store(0, std::memory_order_relaxed);
        allreduce_calls_.store(0, std::memory_order_relaxed);
        allgather_calls_.store(0, std::memory_order_relaxed);
        gather_from_devices_calls_.store(0, std::memory_order_relaxed);
        reduce_scatter_calls_.store(0, std::memory_order_relaxed);
        collective_sideband_calls_.store(0, std::memory_order_relaxed);
        collective_sideband_broadcasts_.store(0, std::memory_order_relaxed);
    }

    void set_allreduce_fails(bool fails) { config_.allreduce_should_fail = fails; }
    void set_allgather_fails(bool fails) { config_.allgather_should_fail = fails; }
    void set_sideband_fails(bool fails) { config_.sideband_should_fail = fails; }

private:
    static size_t mockCollectiveDataTypeBytes(CollectiveDataType dtype)
    {
        switch (dtype)
        {
        case CollectiveDataType::FLOAT32:
        case CollectiveDataType::INT32:
            return sizeof(std::uint32_t);
        case CollectiveDataType::FLOAT16:
        case CollectiveDataType::BFLOAT16:
            return sizeof(std::uint16_t);
        case CollectiveDataType::INT8:
            return sizeof(std::uint8_t);
        }
        return 0;
    }

    bool completeMockSidebandGenerationLocked()
    {
        const int degree_count = degree();
        if (static_cast<int>(sideband_generation_sidebands_.size()) != degree_count ||
            sideband_generation_sidebands_.empty())
        {
            return false;
        }

        const size_t sideband_count = sideband_generation_sidebands_.front().size();
        for (const auto &participant_sidebands : sideband_generation_sidebands_)
        {
            if (participant_sidebands.size() != sideband_count)
                return false;
        }

        for (size_t sideband_index = 0;
             sideband_index < sideband_count;
             ++sideband_index)
        {
            const auto &reference =
                sideband_generation_sidebands_.front()[sideband_index];
            if (reference.root_device_index < 0 ||
                reference.root_device_index >= degree_count ||
                reference.element_count == 0)
            {
                return false;
            }

            for (int participant = 0; participant < degree_count; ++participant)
            {
                const auto &sideband =
                    sideband_generation_sidebands_[static_cast<size_t>(participant)][sideband_index];
                if (sideband.kind != reference.kind ||
                    sideband.element_count != reference.element_count ||
                    sideband.dtype != reference.dtype ||
                    sideband.root_device_index != reference.root_device_index)
                {
                    return false;
                }
            }

            if (reference.kind != LocalTPCollectiveSidebandKind::Broadcast)
                continue;

            const auto &root_sideband =
                sideband_generation_sidebands_[static_cast<size_t>(reference.root_device_index)][sideband_index];
            const void *src =
                root_sideband.send_buffer ? root_sideband.send_buffer : root_sideband.recv_buffer;
            const size_t bytes =
                reference.element_count * mockCollectiveDataTypeBytes(reference.dtype);
            if (!src || bytes == 0)
                return false;

            for (int participant = 0; participant < degree_count; ++participant)
            {
                auto &sideband =
                    sideband_generation_sidebands_[static_cast<size_t>(participant)][sideband_index];
                if (!sideband.recv_buffer)
                    return false;
                std::memcpy(sideband.recv_buffer, src, bytes);
                collective_sideband_broadcasts_.fetch_add(
                    1,
                    std::memory_order_relaxed);
            }
        }
        return true;
    }

    Config config_;
    std::mutex sideband_mutex_;
    std::condition_variable sideband_cv_;
    int sideband_generation_ = 0;
    int sideband_arrivals_ = 0;
    bool sideband_generation_result_ = true;
    std::vector<std::vector<LocalTPCollectiveSidebandBuffer>>
        sideband_generation_sidebands_;
    mutable std::atomic<size_t> synchronize_calls_{0};
    mutable std::atomic<size_t> allreduce_calls_{0};
    mutable std::atomic<size_t> allgather_calls_{0};
    mutable std::atomic<size_t> broadcast_calls_{0};
    mutable std::atomic<size_t> gather_from_devices_calls_{0};
    mutable std::atomic<size_t> reduce_scatter_calls_{0};
    mutable std::atomic<size_t> collective_sideband_calls_{0};
    mutable std::atomic<size_t> collective_sideband_broadcasts_{0};
};

// =============================================================================
// Test Fixture
// =============================================================================

/**
 * @brief Test fixture for RankOrchestrator tests
 *
 * Provides helper methods to create mock orchestrators with different
 * configurations.
 */
class Test__RankOrchestrator : public ::testing::Test
{
protected:
    void SetUp() override
    {
        // Default setup: 2 device runners
        mock_runners_.clear();
        mock_runners_.push_back(std::make_unique<MockDeviceGraphOrchestrator>());
        mock_runners_.push_back(std::make_unique<MockDeviceGraphOrchestrator>());

        // Create mock TP context with 2 devices
        MockLocalTPContext::Config tp_config;
        tp_config.devices = {GlobalDeviceAddress::cpu(), GlobalDeviceAddress::cpu()};
        tp_config.weights = {0.5f, 0.5f};
        mock_tp_ctx_ = std::make_unique<MockLocalTPContext>(tp_config);
    }

    // Store raw pointers to mock runners for call verification
    std::vector<MockDeviceGraphOrchestrator *> getRawMockRunners()
    {
        std::vector<MockDeviceGraphOrchestrator *> result;
        for (auto &runner : mock_runners_)
        {
            result.push_back(runner.get());
        }
        return result;
    }

    std::vector<std::unique_ptr<MockDeviceGraphOrchestrator>> mock_runners_;
    std::unique_ptr<MockLocalTPContext> mock_tp_ctx_;
};

static PrefixLookupResult makePrefixHit(int cached_tokens,
                                        bool terminal_logits = false,
                                        bool supported = true,
                                        bool include_blocks = false,
                                        bool include_mtp_state = false,
                                        bool requires_terminal_logits = true,
                                        bool requires_terminal_hidden = true)
{
    PrefixLookupResult hit;
    hit.cache_enabled = true;
    hit.supported = supported;
    hit.block_size = 2;
    hit.cached_tokens = cached_tokens;
    hit.requires_terminal_hidden = requires_terminal_hidden;
    hit.requires_terminal_logits = requires_terminal_logits;
    hit.has_terminal_hidden = terminal_logits;
    hit.has_terminal_logits = terminal_logits;
    if (include_blocks)
    {
        for (int start = 0; start < cached_tokens; start += hit.block_size)
        {
            PrefixBlockHandle handle;
            handle.key.token_start = start;
            handle.key.token_count = std::min(hit.block_size, cached_tokens - start);
            const bool terminal_block = start + handle.key.token_count == cached_tokens;
            handle.has_terminal_hidden = terminal_logits && terminal_block;
            handle.has_terminal_logits = terminal_logits && terminal_block;
            if (include_mtp_state)
            {
                handle.layout.includes_mtp_state = true;
                handle.mtp_storage = std::make_shared<std::vector<uint8_t>>(8, 0x5a);
                handle.mtp_payload = handle.mtp_storage->data();
            }
            hit.blocks.push_back(handle);
        }
    }
    return hit;
}

static std::unique_ptr<MoERebalanceController> makeDomainController(
    const std::string &domain_id)
{
    MoERebalanceController::Config cfg;
    cfg.domain_id = domain_id;
    cfg.mode = MoERebalanceMode::OBSERVE;
    cfg.num_layers = 1;
    cfg.num_experts = 2;
    cfg.top_k = 1;
    cfg.window_size = 4;
    cfg.sockets = {DeviceId(DeviceType::CPU, 0), DeviceId(DeviceType::CPU, 1)};
    cfg.initial_ownership = MoELayeredExpertOwnership::uniform(
        1, 2, {0, 1});
    return std::make_unique<MoERebalanceController>(std::move(cfg));
}

static std::unique_ptr<MockLocalTPContext> makeTPContextForRunnerCount(int count)
{
    MockLocalTPContext::Config tp_config;
    for (int i = 0; i < count; ++i)
    {
        tp_config.devices.push_back(GlobalDeviceAddress::cpu());
        tp_config.weights.push_back(1.0f / static_cast<float>(count));
    }
    return std::make_unique<MockLocalTPContext>(tp_config);
}

static RankOrchestrator::Config makeRankConfigForRunnerCount(int count)
{
    RankOrchestrator::Config config;
    config.mode = RankOrchestrator::ParallelismMode::TP;
    for (int i = 0; i < count; ++i)
    {
        config.devices.push_back(GlobalDeviceAddress::cpu());
        config.weights.push_back(1.0f / static_cast<float>(count));
    }
    config.prefix_cache.enabled = true;
    config.prefix_cache.storage_mode = PrefixCacheStorageMode::Ram;
    config.prefix_cache.block_size = 2;
    return config;
}

/** @brief Rendezvous proving hosted ticket observation enters every TP worker. */
struct HostedTicketObservationRendezvous
{
    explicit HostedTicketObservationRendezvous(int expected_participants)
        : expected(expected_participants)
    {
    }

    int expected = 0;
    std::atomic<int> arrivals{0};
    std::mutex mutex;
    std::condition_variable cv;
};

/** @brief Closed host rendezvous for actual Rank admission fan-out, without native permits. */
struct RankAdmissionFanoutReplay final
{
    explicit RankAdmissionFanoutReplay(int participants) : expected(participants) {}
    int expected;
    int arrived=0;
    std::atomic<int> completed{0};
    std::mutex mutex;
    std::condition_variable ready;
    /** @return True only when every original callback has entered before any can finish. */
    bool enter()
    {
        std::unique_lock lock(mutex);
        ++arrived;
        ready.notify_all();
        return ready.wait_for(lock,std::chrono::seconds(2),[&]{return arrived==expected;});
    }
};

/** @brief Existing runner spy exercising only the original Rank host admission boundary. */
class RankAdmissionFanoutParticipant final : public MockDeviceGraphOrchestrator
{
public:
    enum class Result {Success,Reject,Throw};
    /** @brief Retain the same closed host callback rendezvous and one authored result. */
    RankAdmissionFanoutParticipant(std::shared_ptr<RankAdmissionFanoutReplay> replay,Result result)
        :replay_(std::move(replay)),result_(result){}
    /** @brief Model a peer setup enqueue that cannot complete before all peers enter.
     * @param request The unchanged production admission request.
     * @return Authored success/rejection after every callback has entered.
     * @throws std::runtime_error For the deliberate originating participant failure.
     */
    bool beginDeviceResidentGeneration(const DeviceGenerationAdmissionRequest& request)override
    {
        const bool all_entered=request.valid() && replay_->enter();
        ++replay_->completed;
        if(!all_entered)return false;
        if(result_==Result::Throw)throw std::runtime_error("original admission enqueue failed");
        return result_==Result::Success;
    }
private:
    std::shared_ptr<RankAdmissionFanoutReplay> replay_;
    Result result_;
};

/** @test Full-prefix-hit admission fans out ordinary and fixed1 without relying on earlier main-forward callbacks. */
TEST(Test__RankOrchestratorDeviceGeneration, AdmissionEntersAllOriginalParticipantsBeforeJoiningReplay)
{
    for(const auto backend:{DeviceType::CUDA,DeviceType::ROCm})
        for(const int count:{1,2,4,8})
            for(const bool speculative:{false,true})
                for(int replay=0;replay<20;++replay) {
                    SCOPED_TRACE(::testing::Message()<<"backend="<<int(backend)<<" count="<<count<<" speculative="<<speculative<<" replay="<<replay);
                    auto shared=std::make_shared<RankAdmissionFanoutReplay>(count);
                    std::vector<std::unique_ptr<IInferenceRunner>> runners;
                    for(int i=0;i<count;++i) {
                        auto runner=std::make_unique<RankAdmissionFanoutParticipant>(shared,RankAdmissionFanoutParticipant::Result::Success);
                        runner->set_primary_device_id(DeviceId{backend,i});
                        runners.push_back(std::move(runner));
                    }
                    auto rank=RankOrchestrator::createForTest(llaminar2::test::MockModelContext::createMinimal(),
                        std::move(runners),makeTPContextForRunnerCount(count),makeRankConfigForRunnerCount(count));
                    ASSERT_TRUE(rank);
                    DeviceGenerationAdmissionRequest request;
                    request.request_count=1;request.max_new_tokens=3;
                    request.depth_policy=speculative?sampling_math::DeviceGenerationPolicy::fixed(1):sampling_math::DeviceGenerationPolicy::ordinary();
                    request.initial_leading_row_disposition=sampling_math::DeviceGenerationLeadingRowDisposition::AlreadyEmitted;
                    ASSERT_TRUE(request.valid());
                    ASSERT_TRUE(rank->beginDeviceResidentGeneration(request));
                    EXPECT_EQ(shared->arrived,count);EXPECT_EQ(shared->completed.load(),count);
                }
}

/** @test Every entered callback drains before rejection/primary exception can unwind original source admission. */
TEST(Test__RankOrchestratorDeviceGeneration, AdmissionDrainsAllCallbacksBeforeFailureReplay)
{
    for(const auto result:{RankAdmissionFanoutParticipant::Result::Reject,RankAdmissionFanoutParticipant::Result::Throw})
        for(int replay=0;replay<20;++replay) {
            auto shared=std::make_shared<RankAdmissionFanoutReplay>(2);
            std::vector<std::unique_ptr<IInferenceRunner>> runners;
            for(int i=0;i<2;++i) {
                auto runner=std::make_unique<RankAdmissionFanoutParticipant>(shared,
                    i==0?result:RankAdmissionFanoutParticipant::Result::Success);
                runner->set_primary_device_id(DeviceId::cuda(i));runners.push_back(std::move(runner));
            }
            auto rank=RankOrchestrator::createForTest(llaminar2::test::MockModelContext::createMinimal(),
                std::move(runners),makeTPContextForRunnerCount(2),makeRankConfigForRunnerCount(2));
            ASSERT_TRUE(rank);
            DeviceGenerationAdmissionRequest request;request.request_count=1;request.max_new_tokens=3;
            request.depth_policy=sampling_math::DeviceGenerationPolicy::ordinary();
            if(result==RankAdmissionFanoutParticipant::Result::Reject)EXPECT_FALSE(rank->beginDeviceResidentGeneration(request));
            else {
                try {rank->beginDeviceResidentGeneration(request);FAIL()<<"Original participant error was lost";}
                catch(const std::runtime_error& error){EXPECT_STREQ(error.what(),"original admission enqueue failed");}
            }
            EXPECT_EQ(shared->arrived,2);EXPECT_EQ(shared->completed.load(),2);
        }
}

/**
 * @brief Device-free publisher supporting rank-level overlay admission tests.
 *
 * The regression stops before a remote graph ticket is published; this owner
 * nevertheless implements the complete interface so the real coordinator can
 * validate its global topology and command lifecycle.
 */
class RankHostedTestPublisher final
    : public IMoEOverlayInferenceTransactionPublisher
{
public:
    RankHostedTestPublisher()
        : topology_{
              .workspace_generation = 71,
              .topology_fingerprint_low = 0x1122334455667788ULL,
              .topology_fingerprint_high = 0x8877665544332211ULL,
              .source_world_rank = 0,
              .target_world_rank = 1}
    {
    }

    /** @inheritdoc IMoEOverlayInferenceTransactionPublisher */
    bool beginCommand(
        const MoEOverlayInferenceCommandIdentity &command,
        std::string *error) override
    {
        if (error)
            error->clear();
        if (active_ || !command.valid())
            return false;
        active_ = true;
        return true;
    }

    /** @inheritdoc IMoEOverlayInferenceTransactionPublisher */
    MoEOverlayPublishedInferenceTransaction publish(
        const MoEOverlayInferenceExecutionDescriptor &) override
    {
        return {.error = "rank hosted regression does not publish a graph"};
    }

    /** @inheritdoc IMoEOverlayInferenceTransactionPublisher */
    bool retire(
        const MoEOverlayPublishedInferenceTransaction &,
        std::string *) override
    {
        return false;
    }

    /** @inheritdoc IMoEOverlayInferenceTransactionPublisher */
    bool complete(std::uint64_t, std::uint64_t, std::string *) override
    {
        active_ = false;
        return true;
    }

    /** @inheritdoc IMoEOverlayInferenceTransactionPublisher */
    bool abort(std::uint64_t, int, std::string *) override
    {
        active_ = false;
        return true;
    }

    /** @inheritdoc IMoEOverlayInferenceTransactionPublisher */
    const MoEOverlayInferenceTopologyIdentity &topologyIdentity()
        const noexcept override
    {
        return topology_;
    }

private:
    MoEOverlayInferenceTopologyIdentity topology_;
    bool active_ = false;
};

/** @brief Build the exact two-participant continuation/follower test plan. */
static MoEOverlayInferenceCoordinatorGraphPlan rankHostedGraphPlan()
{
    return MoEOverlayInferenceCoordinatorGraphPlan::
        sealAfterSynchronizedMaterialization(
            /*graph_family_generation=*/71,
            {{.role = MoEOverlayInferenceCoordinatorSegmentRole::Continuation,
              .materialization =
                  MoEOverlayInferenceSegmentMaterializationKind::
                      NativeDeviceExecutable,
              .world_rank = 0,
              .local_participant_count = 2},
             {.role =
                  MoEOverlayInferenceCoordinatorSegmentRole::ExpertFollower,
              .materialization =
                  MoEOverlayInferenceSegmentMaterializationKind::
                      EagerHostGraph,
              .world_rank = 1,
              .local_participant_count = 1}});
}

/**
 * @brief Hosted participant that rejects serialized observation or a missing
 *        initial overlay graph-sequence admission.
 */
class HostedOrdinaryContinuationParticipant final
    : public MockDeviceGraphOrchestrator
{
public:
    explicit HostedOrdinaryContinuationParticipant(
        std::shared_ptr<HostedTicketObservationRendezvous> rendezvous)
        : rendezvous_(std::move(rendezvous))
    {
    }

    /** @inheritdoc IInferenceRunner */
    bool setMoEOverlayInferenceTransactionCoordinator(
        std::shared_ptr<MoEOverlayInferenceTransactionCoordinator> coordinator,
        int participant_index) override
    {
        if (!coordinator || participant_index < 0 || participant_index >= 2)
            return false;
        coordinator_ = std::move(coordinator);
        participant_index_ = participant_index;
        return true;
    }

    /** @inheritdoc IInferenceRunner */
    bool beginDeviceResidentGeneration(
        const DeviceGenerationAdmissionRequest &request) override
    {
        return request.valid() && request.depth_policy.isOrdinary() &&
            request.initial_leading_row_disposition ==
                sampling_math::DeviceGenerationLeadingRowDisposition::
                    AlreadyEmitted;
    }

    /** @inheritdoc IInferenceRunner */
    DeviceGenerationExecutionPolicy deviceGenerationExecutionPolicy(
        DeviceGenerationLoopTopology) const noexcept override
    {
        return DeviceGenerationExecutionPolicy::
            HostScheduledCapturedTransactions;
    }

    /** @inheritdoc IInferenceRunner */
    bool materializeDeviceResidentGeneration(
        int request_count,
        int draft_depth,
        DeviceGenerationLoopTopology,
        DeviceGenerationSamplingMode) override
    {
        return request_count == 1 && draft_depth == 0;
    }

    /** @inheritdoc IInferenceRunner */
    bool observeDeviceGenerationDispatchTicket(
        sampling_math::DeviceGenerationDispatchTicket *out_ticket) override
    {
        if (!out_ticket || !coordinator_ || participant_index_ < 0 ||
            coordinator_->activeMTPDraftDepth() != 0)
        {
            return false;
        }

        std::unique_lock lock(rendezvous_->mutex);
        rendezvous_->arrivals.fetch_add(1, std::memory_order_acq_rel);
        rendezvous_->cv.notify_all();
        const bool symmetric_entry = rendezvous_->cv.wait_for(
            lock,
            std::chrono::milliseconds(500),
            [this]
            {
                return rendezvous_->arrivals.load(
                           std::memory_order_acquire) >= rendezvous_->expected;
            });
        if (!symmetric_entry)
            return false;

        out_ticket->healthy = 1;
        out_ticket->complete = 1;
        out_ticket->transaction_count = 1;
        out_ticket->next_draft_depth = 0;
        out_ticket->committed_output_tokens = 1;
        return true;
    }

private:
    std::shared_ptr<HostedTicketObservationRendezvous> rendezvous_;
    std::shared_ptr<MoEOverlayInferenceTransactionCoordinator> coordinator_;
    int participant_index_ = -1;
};

/**
 * @brief A bounded HTTP continuation opens and enters one sparse transaction.
 *
 * The first device-generation window leaves an already-emitted leading token.
 * Its successor must have one rank-admitted depth-zero graph sequence before
 * both LocalTP participants replay and wait for ticket one. The rendezvous
 * makes the old sequential observation implementation fail deterministically.
 */
TEST(Test__RankOrchestratorDeviceGeneration,
     HostedOrdinaryContinuationAdmitsOverlaySequenceAndObservesConcurrently)
{
    auto rendezvous =
        std::make_shared<HostedTicketObservationRendezvous>(2);
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    for (int participant = 0; participant < 2; ++participant)
    {
        auto runner =
            std::make_unique<HostedOrdinaryContinuationParticipant>(
                rendezvous);
        runner->set_primary_device_id(DeviceId::cuda(participant));
        runners.push_back(std::move(runner));
    }

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));
    ASSERT_NE(orchestrator, nullptr);

    auto publisher = std::make_shared<RankHostedTestPublisher>();
    auto coordinator =
        std::make_shared<MoEOverlayInferenceTransactionCoordinator>(
            MoEOverlayInferenceTransactionCoordinator::Config{
                .publishers = {publisher},
                .graph_plan = rankHostedGraphPlan(),
                .continuation_participant_count = 2,
                .ticket_authority_participant_index = 0,
                .participant_completion_boundaries = {
                    MoEOverlayInferenceCompletionBoundaryKind::
                        HostSynchronous,
                    MoEOverlayInferenceCompletionBoundaryKind::
                        HostSynchronous},
                .max_transactions_per_command = 1,
                .max_mtp_draft_depth = 0});
    ASSERT_TRUE(coordinator->beginCommand({
        .request_generation = 9,
        .command_id = 3,
        .initial_placement_epoch = 41}));
    ASSERT_TRUE(orchestrator->setMoEOverlayInferenceTransactionCoordinator(
        coordinator, /*continuation_participant_index=*/0));

    DeviceGenerationAdmissionRequest admission;
    admission.request_count = 1;
    admission.max_new_tokens = 16;
    admission.depth_policy =
        sampling_math::DeviceGenerationPolicy::ordinary();
    admission.initial_leading_row_disposition =
        sampling_math::DeviceGenerationLeadingRowDisposition::AlreadyEmitted;
    ASSERT_TRUE(orchestrator->beginDeviceResidentGeneration(admission));
    ASSERT_TRUE(orchestrator->materializeDeviceResidentGeneration(
        1,
        0,
        DeviceGenerationLoopTopology::FixedDepth,
        DeviceGenerationSamplingMode::Greedy));

    sampling_math::DeviceGenerationDispatchTicket ticket;
    EXPECT_TRUE(orchestrator->observeDeviceGenerationDispatchTicket(&ticket));
    EXPECT_EQ(rendezvous->arrivals.load(std::memory_order_acquire), 2);
    EXPECT_EQ(coordinator->activeMTPDraftDepth(), 0);
    EXPECT_EQ(ticket.transaction_count, 1);
    EXPECT_TRUE(coordinator->abortCommand(41, 7));
}

/**
 * @brief Device-generation participant that records the rank materialization
 *        contract without requiring a real accelerator.
 *
 * The production rank coordinator must allow the explicitly typed Ordinary
 * policy to use draft depth zero.  This mock makes that boundary observable
 * while retaining the same multi-participant worker-pool route as a TP rank.
 */
class OrdinaryDeviceGenerationParticipant final : public MockDeviceGraphOrchestrator
{
public:
    /**
     * @brief Admit one ordinary request and publish its initial mailbox identity.
     * @param request Immutable ordinary request geometry.
     * @return True for a valid ordinary request.
     */
    bool beginDeviceResidentGeneration(
        const DeviceGenerationAdmissionRequest &request) override
    {
        if (!request.valid() || !request.depth_policy.isOrdinary())
            return false;
        mailbox_generation_ = 1;
        mailbox_live_ = true;
        return true;
    }

    /**
     * @brief Advertise one complete captured-parent policy for the test GPU.
     * @param topology Requested captured-loop topology.
     * @return Native conditional policy for fixed-depth generation only.
     */
    DeviceGenerationExecutionPolicy deviceGenerationExecutionPolicy(
        DeviceGenerationLoopTopology topology) const noexcept override
    {
        return topology == DeviceGenerationLoopTopology::FixedDepth
                   ? DeviceGenerationExecutionPolicy::NativeConditionalGraph
                   : DeviceGenerationExecutionPolicy::Unsupported;
    }

    /**
     * @brief Record the ordinary materialization geometry accepted by the rank.
     * @param request_count Number of device-owned request rows.
     * @param draft_depth Zero for the typed ordinary algorithm.
     * @param topology Fixed parent topology.
     * @param sampling_mode Immutable sampler graph mode.
     * @return True only for the valid ordinary captured-parent contract.
     */
    bool materializeDeviceResidentGeneration(
        int request_count,
        int draft_depth,
        DeviceGenerationLoopTopology topology,
        DeviceGenerationSamplingMode sampling_mode) override
    {
        ++materialization_count_;
        last_draft_depth_ = draft_depth;
        return request_count == 1 && draft_depth == 0 &&
               topology == DeviceGenerationLoopTopology::FixedDepth &&
               isValidDeviceGenerationSamplingMode(sampling_mode);
    }

    /** @brief Accept the already materialized mock parent launch. */
    bool launchDeviceResidentGeneration() override
    {
        return mailbox_live_ && materialization_count_ == 1;
    }

    /**
     * @brief Publish a fresh terminal mailbox and one non-stopped response.
     * @param out_result Destination terminal ledger.
     * @return True after the terminal mailbox generation advances.
     */
    bool finishDeviceResidentGeneration(
        DeviceGenerationTerminalResult *out_result) override
    {
        if (!out_result || !mailbox_live_)
            return false;
        ++mailbox_generation_;
        terminal_position_ = 2;
        terminal_condition_ = 17;
        terminal_publication_ok_ = 1;

        DeviceGenerationTerminalRequestResult row;
        row.tokens = {terminal_condition_};
        row.next_leading_row_disposition =
            sampling_math::DeviceGenerationLeadingRowDisposition::
                AlreadyEmitted;
        row.transaction_count = 1;
        out_result->device = primaryDeviceId();
        out_result->requests = {std::move(row)};
        return true;
    }

    /**
     * @brief Expose the participant-local terminal mailbox identity.
     * @return Complete handle whose generation changes at terminal publication.
     */
    DeviceResidentLogicalSequenceStateHandle
    deviceResidentLogicalSequenceState() const override
    {
        if (!mailbox_live_ || mailbox_generation_ == 0)
            return {};
        DeviceResidentLogicalSequenceStateHandle handle;
        handle.target_positions_device = &terminal_position_;
        handle.target_sequence_lengths_device = &terminal_position_;
        handle.accepted_state_counts_device = &terminal_accepted_count_;
        handle.next_condition_tokens_device = &terminal_condition_;
        handle.all_drafts_accepted_flags_device = &terminal_flag_;
        handle.stopped_flags_device = &terminal_flag_;
        handle.publication_ok_flags_device = &terminal_publication_ok_;
        handle.request_count = 1;
        handle.device = primaryDeviceId();
        handle.stream = const_cast<int *>(&mailbox_stream_token_);
        handle.ready_event = const_cast<int *>(&mailbox_event_token_);
        handle.live_state_epoch = 1;
        handle.publication_generation = mailbox_generation_;
        return handle;
    }

    /** @brief Return how many rank-worker materialization calls arrived. */
    int materializationCount() const noexcept { return materialization_count_; }

    /** @brief Return the immutable ordinary depth passed by the rank. */
    int lastDraftDepth() const noexcept { return last_draft_depth_; }

private:
    int materialization_count_{0};
    int last_draft_depth_{-1};
    mutable int32_t terminal_position_{1};
    mutable int32_t terminal_accepted_count_{0};
    mutable int32_t terminal_condition_{11};
    mutable int32_t terminal_flag_{0};
    mutable int32_t terminal_publication_ok_{1};
    mutable int mailbox_stream_token_{0};
    mutable int mailbox_event_token_{0};
    uint64_t mailbox_generation_{0};
    bool mailbox_live_{false};
};

/**
 * @brief Ordinary GPU generation composes a captured parent with zero drafts.
 *
 * A rank-level ``draft_depth <= 0`` check previously rejected this valid
 * contract before participant graph composition.  Exercise two participants
 * so the regression includes the persistent TP worker-pool dispatch path.
 */
TEST(Test__RankOrchestratorDeviceGeneration,
     MaterializesOrdinaryParentWithZeroDraftDepthAcrossParticipants)
{
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    std::array<OrdinaryDeviceGenerationParticipant *, 2> participants{};
    for (int participant = 0; participant < 2; ++participant)
    {
        auto runner = std::make_unique<OrdinaryDeviceGenerationParticipant>();
        participants[static_cast<size_t>(participant)] = runner.get();
        runner->set_primary_device_id(DeviceId::cuda(participant));
        runners.push_back(std::move(runner));
    }

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));
    ASSERT_NE(orchestrator, nullptr);

    DeviceGenerationAdmissionRequest admission;
    admission.request_count = 1;
    admission.max_new_tokens = 1;
    admission.depth_policy = sampling_math::DeviceGenerationPolicy::ordinary();
    ASSERT_TRUE(admission.valid());
    ASSERT_TRUE(orchestrator->beginDeviceResidentGeneration(admission));
    EXPECT_TRUE(orchestrator->materializeDeviceResidentGeneration(
        1,
        0,
        DeviceGenerationLoopTopology::FixedDepth,
        DeviceGenerationSamplingMode::Greedy));

    for (const auto *participant : participants)
    {
        ASSERT_NE(participant, nullptr);
        EXPECT_EQ(participant->materializationCount(), 1);
        EXPECT_EQ(participant->lastDraftDepth(), 0);
    }
}

/**
 * @brief Rank completion adopts the terminal mailbox from every LocalTP child.
 *
 * Each participant advances its mailbox publication generation while finishing
 * the captured request.  The rank must replace any pre-launch aggregate before
 * returning the terminal ledger, otherwise a continuation observes a stale or
 * absent rank mailbox even though both device-local publications are live.
 */
TEST(Test__RankOrchestratorDeviceGeneration,
     TerminalOrdinaryGenerationAdoptsFreshChildMailboxes)
{
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    std::array<OrdinaryDeviceGenerationParticipant *, 2> participants{};
    for (int participant = 0; participant < 2; ++participant)
    {
        auto runner =
            std::make_unique<OrdinaryDeviceGenerationParticipant>();
        participants[static_cast<size_t>(participant)] = runner.get();
        runner->set_primary_device_id(DeviceId::cuda(participant));
        runners.push_back(std::move(runner));
    }

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));
    ASSERT_NE(orchestrator, nullptr);

    DeviceGenerationAdmissionRequest admission;
    admission.request_count = 1;
    admission.max_new_tokens = 1;
    admission.depth_policy = sampling_math::DeviceGenerationPolicy::ordinary();
    ASSERT_TRUE(orchestrator->beginDeviceResidentGeneration(admission));
    ASSERT_TRUE(orchestrator->materializeDeviceResidentGeneration(
        1,
        0,
        DeviceGenerationLoopTopology::FixedDepth,
        DeviceGenerationSamplingMode::Greedy));
    ASSERT_TRUE(orchestrator->launchDeviceResidentGeneration());

    DeviceGenerationTerminalResult terminal;
    ASSERT_TRUE(orchestrator->finishDeviceResidentGeneration(&terminal));
    ASSERT_TRUE(terminal.valid());
    ASSERT_EQ(terminal.requests.size(), 1u);
    EXPECT_FALSE(terminal.requests.front().model_stopped);

    for (const auto *participant : participants)
    {
        ASSERT_NE(participant, nullptr);
        const auto child_mailbox =
            participant->deviceResidentLogicalSequenceState();
        ASSERT_TRUE(child_mailbox.valid());
        EXPECT_EQ(child_mailbox.publication_generation, 2u);
    }
    const auto rank_mailbox =
        orchestrator->deviceResidentLogicalSequenceState();
    EXPECT_TRUE(rank_mailbox.valid());
    EXPECT_TRUE(rank_mailbox.coversRequest(0));
}

/**
 * @brief Certified reuse is unrepresentable without its exact model store.
 *
 * Memory admission and rank materialization deliberately share the same typed
 * policy. The validation boundary must reject a caller that asks to suppress
 * packing without also supplying the authority that owns every prepared
 * handle.
 */
TEST(Test__RankOrchestratorConfig,
     CertifiedPreparedWeightReuseRequiresModelOwnedStore)
{
    auto config = makeRankConfigForRunnerCount(2);
    config.prepared_weight_admission =
        PreparedWeightAdmission::ReuseCertifiedCompleteSet;

    EXPECT_FALSE(config.validate());

    config.prepared_weight_store =
        std::make_shared<PreparedWeightStore>(ModelContextId{77});
    EXPECT_TRUE(config.validate());
}

static DeviceMoERebalanceDispatchTicket makeDeviceMoEDispatchTicket(
    uint32_t participant_id,
    uint32_t participant_count,
    uint32_t committed_rounds,
    bool maintenance_due)
{
    DeviceMoERebalanceDispatchTicket ticket;
    ticket.magic = DeviceMoERebalanceDispatchTicket::kMagic;
    ticket.abi_version = DeviceMoERebalanceDispatchTicket::kABIVersion;
    ticket.session_epoch_low = 7u;
    ticket.workspace_generation_low = 13u;
    ticket.participant_id = participant_id;
    ticket.participant_count = participant_count;
    ticket.healthy = 1u;
    ticket.controller_version = moe_rebalance_abi::kVersion;
    ticket.decode_rounds_committed = committed_rounds;
    ticket.decode_rounds_until_maintenance = maintenance_due ? 0u : 3u;
    ticket.maintenance_due = maintenance_due ? 1u : 0u;
    ticket.decode_boundary_advanced = 1u;
    return ticket;
}

TEST_F(
    Test__RankOrchestrator,
    HostScheduledDeviceMoEMaintenanceObservesEveryParticipantBeforeSubmission)
{
    for (const bool maintenance_due : {false, true})
    {
        SCOPED_TRACE(
            maintenance_due ? "due maintenance graph"
                            : "non-due acknowledgement graph");
        auto probe = std::make_shared<DeviceMoETicketProtocolProbe>(2u);
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        std::array<MockDeviceGraphOrchestrator *, 2> runner_ptrs{};
        for (uint32_t participant = 0; participant < 2u; ++participant)
        {
            auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
            runner_ptrs[participant] = runner.get();
            runner->set_primary_device_id(
                DeviceId::rocm(static_cast<int>(participant)));
            runner->set_device_moe_ticket_policy(
                DeviceMoERebalanceMaintenanceExecutionPolicy::
                    HostScheduledCapturedMaintenance);
            runner->set_device_moe_dispatch_ticket(
                makeDeviceMoEDispatchTicket(
                    participant,
                    2u,
                    maintenance_due ? 64u : 1u,
                    maintenance_due));
            runner->set_device_moe_ticket_protocol_probe(probe);
            runners.push_back(std::move(runner));
        }

        auto orchestrator = RankOrchestrator::createForTest(
            llaminar2::test::MockModelContext::createMinimal(),
            std::move(runners),
            makeTPContextForRunnerCount(2),
            makeRankConfigForRunnerCount(2));

        ASSERT_EQ(
            orchestrator->deviceMoERebalanceMaintenanceExecutionPolicy(),
            DeviceMoERebalanceMaintenanceExecutionPolicy::
                HostScheduledCapturedMaintenance);
        ASSERT_TRUE(orchestrator->maybeApplyDecodeBoundaryMaintenance(1u));
        EXPECT_EQ(probe->observations.load(std::memory_order_acquire), 2u);
        EXPECT_EQ(probe->submissions.load(std::memory_order_acquire), 2u);
        EXPECT_FALSE(
            probe->submission_preceded_full_observation.load(
                std::memory_order_acquire));
        for (uint32_t participant = 0; participant < 2u; ++participant)
        {
            ASSERT_NE(runner_ptrs[participant], nullptr);
            EXPECT_EQ(
                runner_ptrs[participant]
                    ->device_moe_ticket_observation_call_count(),
                1u);
            EXPECT_EQ(
                runner_ptrs[participant]
                    ->device_moe_ticket_submission_call_count(),
                1u);
            EXPECT_EQ(
                runner_ptrs[participant]
                    ->last_submitted_device_moe_ticket()
                    .participant_id,
                participant);
            EXPECT_EQ(
                runner_ptrs[participant]
                    ->last_submitted_device_moe_ticket()
                    .maintenance_due,
                maintenance_due ? 1u : 0u);
        }
    }
}

TEST_F(
    Test__RankOrchestrator,
    HostScheduledDeviceMoEMaintenanceRejectsDivergentTicketsBeforeSubmission)
{
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    for (uint32_t participant = 0; participant < 2u; ++participant)
    {
        auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
        runner->set_primary_device_id(
            DeviceId::rocm(static_cast<int>(participant)));
        runner->set_device_moe_ticket_policy(
            DeviceMoERebalanceMaintenanceExecutionPolicy::
                HostScheduledCapturedMaintenance);
        runner->set_device_moe_dispatch_ticket(
            makeDeviceMoEDispatchTicket(
                participant,
                2u,
                participant == 0u ? 64u : 65u,
                true));
        runners.push_back(std::move(runner));
    }

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_DEATH(
        {
            DeviceMoERebalanceDispatchTicket ticket;
            (void)orchestrator->observeDeviceMoERebalanceDispatchTicket(
                &ticket);
        },
        "divergent maintenance decisions");
}

TEST_F(
    Test__RankOrchestrator,
    HostScheduledDeviceMoECadenceElidesTicketsUntilMaintenanceCanBeDue)
{
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    std::array<MockDeviceGraphOrchestrator *, 2> runner_ptrs{};
    for (uint32_t participant = 0; participant < 2u; ++participant)
    {
        auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
        runner_ptrs[participant] = runner.get();
        runner->set_primary_device_id(
            DeviceId::rocm(static_cast<int>(participant)));
        runner->set_device_moe_ticket_policy(
            DeviceMoERebalanceMaintenanceExecutionPolicy::
                HostScheduledCapturedMaintenance);
        runner->set_device_moe_observation_schedule({64u, 64u, 1u});
        runner->set_device_moe_dispatch_ticket(
            makeDeviceMoEDispatchTicket(
                participant,
                2u,
                64u,
                true));
        runners.push_back(std::move(runner));
    }

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    for (uint32_t boundary = 1u; boundary < 64u; ++boundary)
        ASSERT_TRUE(orchestrator->maybeApplyDecodeBoundaryMaintenance(1u));
    for (const auto *runner : runner_ptrs)
    {
        ASSERT_NE(runner, nullptr);
        EXPECT_EQ(
            runner->device_moe_known_non_due_boundary_call_count(),
            63u);
        EXPECT_EQ(runner->device_moe_ticket_observation_call_count(), 0u);
        EXPECT_EQ(runner->device_moe_ticket_submission_call_count(), 0u);
    }

    ASSERT_TRUE(orchestrator->maybeApplyDecodeBoundaryMaintenance(1u));
    for (const auto *runner : runner_ptrs)
    {
        EXPECT_EQ(
            runner->device_moe_known_non_due_boundary_call_count(),
            63u);
        EXPECT_EQ(runner->device_moe_ticket_observation_call_count(), 1u);
        EXPECT_EQ(runner->device_moe_ticket_submission_call_count(), 1u);
    }
}

TEST_F(
    Test__RankOrchestrator,
    HostScheduledDeviceMoEMTPCadenceUsesMaximumCommitBoundAndTicketRemaining)
{
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    std::array<MockDeviceGraphOrchestrator *, 2> runner_ptrs{};
    for (uint32_t participant = 0; participant < 2u; ++participant)
    {
        auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
        runner_ptrs[participant] = runner.get();
        runner->set_primary_device_id(
            DeviceId::rocm(static_cast<int>(participant)));
        runner->set_device_moe_ticket_policy(
            DeviceMoERebalanceMaintenanceExecutionPolicy::
                HostScheduledCapturedMaintenance);
        /* Two depth-3 MTP transactions can commit at most eight rounds. */
        runner->set_device_moe_observation_schedule({8u, 8u, 4u});
        runner->set_device_moe_dispatch_ticket(
            makeDeviceMoEDispatchTicket(
                participant,
                2u,
                5u,
                false));
        runners.push_back(std::move(runner));
    }

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    ASSERT_TRUE(orchestrator->maybeApplyDecodeBoundaryMaintenance(4u));
    ASSERT_TRUE(orchestrator->maybeApplyDecodeBoundaryMaintenance(4u));
    for (const auto *runner : runner_ptrs)
    {
        ASSERT_NE(runner, nullptr);
        EXPECT_EQ(
            runner->device_moe_known_non_due_boundary_call_count(),
            1u);
        EXPECT_EQ(runner->device_moe_ticket_observation_call_count(), 1u);
    }

    /* The authenticated non-due ticket reports five exact rounds remaining.
     * A four-token MTP commit leaves one round, so the following one-token
     * transaction reaches the next authenticated observation precisely. */
    ASSERT_TRUE(orchestrator->maybeApplyDecodeBoundaryMaintenance(4u));
    ASSERT_TRUE(orchestrator->maybeApplyDecodeBoundaryMaintenance(1u));
    for (const auto *runner : runner_ptrs)
        EXPECT_EQ(runner->device_moe_ticket_observation_call_count(), 2u);
}

static MTPSpecStepPlan makeMTPSpecPublicationPlan(
    int accepted_count,
    int draft_count = 3)
{
    MTPSpecStepPlan plan;
    plan.request_id = 11;
    plan.draft_count = draft_count;
    plan.target_rows = draft_count + 1;
    plan.valid_sampled_count = draft_count + 1;
    plan.committed_output_count = draft_count;
    plan.accepted_count = accepted_count;
    plan.base_cached_tokens = 64;
    plan.target_cached_tokens = plan.base_cached_tokens + accepted_count;
    plan.accepted_state_slot_index =
        accepted_count > 0 ? accepted_count - 1 : kMTPSpecDecodeInvalidToken;
    plan.next_condition_token = 123;
    plan.all_drafts_accepted = accepted_count == draft_count;
    if (plan.all_drafts_accepted)
    {
        plan.bonus_ready_token_row = draft_count;
        plan.bonus_ready_token_index = draft_count;
        plan.bonus_ready_state_slot_index = draft_count;
    }
    return plan;
}

static MTPSpecStepPlanBatch makeMTPSpecPublicationBatch()
{
    MTPSpecStepPlanBatch batch;
    batch.ok = true;
    batch.shape.max_requests = 2;
    batch.shape.max_draft_tokens = 3;
    batch.request_count = 2;

    MTPSpecStepPlan first =
        makeMTPSpecPublicationPlan(/*accepted_count=*/2, /*draft_count=*/3);
    first.request_index = 0;
    first.request_id = 101;
    first.base_cached_tokens = 64;
    first.target_cached_tokens = 66;
    first.accepted_state_slot_index = 1;

    MTPSpecStepPlan second =
        makeMTPSpecPublicationPlan(/*accepted_count=*/1, /*draft_count=*/2);
    second.request_index = 1;
    second.request_id = 102;
    second.base_cached_tokens = 80;
    second.target_cached_tokens = 81;
    second.accepted_state_slot_index = 4;

    batch.steps = {first, second};
    return batch;
}

// =============================================================================
// Construction Tests
// =============================================================================

TEST_F(Test__RankOrchestrator, ConstructsWithValidConfig)
{
    // Verify mock setup is valid
    ASSERT_EQ(mock_runners_.size(), 2u);
    ASSERT_NE(mock_tp_ctx_, nullptr);
    EXPECT_EQ(mock_tp_ctx_->degree(), 2);
}

TEST_F(Test__RankOrchestrator, MockTPContextDegreeMatchesDevices)
{
    // Create TP context with 3 devices
    MockLocalTPContext::Config tp_config;
    tp_config.devices = {
        GlobalDeviceAddress::cpu(),
        GlobalDeviceAddress::cpu(),
        GlobalDeviceAddress::cpu()};
    auto tp_ctx = std::make_unique<MockLocalTPContext>(tp_config);

    EXPECT_EQ(tp_ctx->degree(), 3);
    EXPECT_EQ(tp_ctx->devices().size(), 3u);
}

// =============================================================================
// Mock Device Runner Tests
// =============================================================================

TEST_F(Test__RankOrchestrator, MockDeviceRunnerForwardTracksCallCount)
{
    auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
    int tokens[] = {1, 2, 3};

    EXPECT_EQ(runner->forward_call_count(), 0u);

    bool result = runner->forward(tokens, 3);
    EXPECT_TRUE(result);
    EXPECT_EQ(runner->forward_call_count(), 1u);

    result = runner->forward(tokens, 3);
    EXPECT_TRUE(result);
    EXPECT_EQ(runner->forward_call_count(), 2u);
}

TEST_F(Test__RankOrchestrator, MockDeviceRunnerClearCacheTracksCallCount)
{
    auto runner = std::make_unique<MockDeviceGraphOrchestrator>();

    EXPECT_EQ(runner->clear_cache_call_count(), 0u);

    runner->clear_cache();
    EXPECT_EQ(runner->clear_cache_call_count(), 1u);

    runner->clear_cache();
    EXPECT_EQ(runner->clear_cache_call_count(), 2u);
}

TEST_F(Test__RankOrchestrator, MockDeviceRunnerReturnsConfiguredVocabSize)
{
    MockDeviceGraphOrchestrator::Config config;
    config.vocab_size = 50000;
    auto runner = std::make_unique<MockDeviceGraphOrchestrator>(config);

    EXPECT_EQ(runner->vocab_size(), 50000);
}

TEST_F(Test__RankOrchestrator, MockDeviceRunnerForwardCanFail)
{
    auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
    runner->set_forward_fails(true);

    int tokens[] = {1, 2, 3};
    bool result = runner->forward(tokens, 3);

    EXPECT_FALSE(result);
    EXPECT_EQ(runner->forward_call_count(), 1u); // Still tracked
}

TEST_F(Test__RankOrchestrator, MockDeviceRunnerReturnsLogits)
{
    auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
    runner->set_mock_logits({1.0f, 2.0f, 3.0f, 4.0f, 5.0f});

    const float *logits = runner->logits();
    ASSERT_NE(logits, nullptr);
    EXPECT_FLOAT_EQ(logits[0], 1.0f);
    EXPECT_FLOAT_EQ(logits[4], 5.0f);
}

TEST_F(Test__RankOrchestrator, MockDeviceRunnerReturnsArchitecture)
{
    MockDeviceGraphOrchestrator::Config config;
    config.architecture = "test_arch";
    auto runner = std::make_unique<MockDeviceGraphOrchestrator>(config);

    EXPECT_STREQ(runner->architecture(), "test_arch");
}

TEST_F(Test__RankOrchestrator, MockDeviceRunnerReturnsGraphExecutionPath)
{
    auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
    EXPECT_EQ(runner->executionPath(), ExecutionPath::GRAPH);
}

// =============================================================================
// Mock TP Context Tests
// =============================================================================

TEST_F(Test__RankOrchestrator, MockTPContextReturnsConfiguredDevices)
{
    MockLocalTPContext::Config config;
    config.devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
    auto ctx = std::make_unique<MockLocalTPContext>(config);

    EXPECT_EQ(ctx->devices().size(), 2u);
    EXPECT_EQ(ctx->devices()[0], GlobalDeviceAddress::cuda(0));
    EXPECT_EQ(ctx->devices()[1], GlobalDeviceAddress::cuda(1));
}

TEST_F(Test__RankOrchestrator, MockTPContextReturnsConfiguredWeights)
{
    MockLocalTPContext::Config config;
    config.devices = {GlobalDeviceAddress::cpu(), GlobalDeviceAddress::cpu()};
    config.weights = {0.7f, 0.3f};
    auto ctx = std::make_unique<MockLocalTPContext>(config);

    EXPECT_EQ(ctx->weights().size(), 2u);
    EXPECT_FLOAT_EQ(ctx->weights()[0], 0.7f);
    EXPECT_FLOAT_EQ(ctx->weights()[1], 0.3f);
}

TEST_F(Test__RankOrchestrator, MockTPContextSynchronizeTracksCallCount)
{
    auto ctx = std::make_unique<MockLocalTPContext>();

    EXPECT_EQ(ctx->synchronize_call_count(), 0u);

    ctx->synchronize();
    EXPECT_EQ(ctx->synchronize_call_count(), 1u);

    ctx->synchronize();
    ctx->synchronize();
    EXPECT_EQ(ctx->synchronize_call_count(), 3u);
}

TEST_F(Test__RankOrchestrator, MockTPContextAllreduceReturnsTrue)
{
    auto ctx = std::make_unique<MockLocalTPContext>();

    bool result = ctx->allreduce(static_cast<TensorBase *>(nullptr));
    EXPECT_TRUE(result);
    EXPECT_EQ(ctx->allreduce_call_count(), 1u);
}

TEST_F(Test__RankOrchestrator, MockTPContextAllreduceCanFail)
{
    auto ctx = std::make_unique<MockLocalTPContext>();
    ctx->set_allreduce_fails(true);

    bool result = ctx->allreduce(static_cast<TensorBase *>(nullptr));
    EXPECT_FALSE(result);
    EXPECT_EQ(ctx->allreduce_call_count(), 1u); // Still tracked
}

TEST_F(Test__RankOrchestrator, MockTPContextAllgatherReturnsTrue)
{
    auto ctx = std::make_unique<MockLocalTPContext>();

    bool result = ctx->allgather(nullptr, nullptr);
    EXPECT_TRUE(result);
    EXPECT_EQ(ctx->allgather_call_count(), 1u);
}

TEST_F(Test__RankOrchestrator, MockTPContextDeviceIndexing)
{
    MockLocalTPContext::Config config;
    config.devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::rocm(1)};
    auto ctx = std::make_unique<MockLocalTPContext>(config);

    EXPECT_EQ(ctx->indexForDevice(GlobalDeviceAddress::cuda(0)), 0);
    EXPECT_EQ(ctx->indexForDevice(GlobalDeviceAddress::rocm(1)), 1);
    EXPECT_EQ(ctx->indexForDevice(GlobalDeviceAddress::cpu()), -1); // Not found
}

TEST_F(Test__RankOrchestrator, MockTPContextDeviceAtReturnsCorrectDevice)
{
    MockLocalTPContext::Config config;
    config.devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
    auto ctx = std::make_unique<MockLocalTPContext>(config);

    EXPECT_EQ(ctx->deviceAt(0), GlobalDeviceAddress::cuda(0));
    EXPECT_EQ(ctx->deviceAt(1), GlobalDeviceAddress::cuda(1));
}

TEST_F(Test__RankOrchestrator, MockTPContextDeviceAtThrowsForInvalidIndex)
{
    auto ctx = std::make_unique<MockLocalTPContext>();

    EXPECT_THROW(ctx->deviceAt(-1), std::out_of_range);
    EXPECT_THROW(ctx->deviceAt(99), std::out_of_range);
}

TEST_F(Test__RankOrchestrator, MockTPContextWeightForDevice)
{
    MockLocalTPContext::Config config;
    config.devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
    config.weights = {0.6f, 0.4f};
    auto ctx = std::make_unique<MockLocalTPContext>(config);

    EXPECT_FLOAT_EQ(ctx->weightForDevice(GlobalDeviceAddress::cuda(0)), 0.6f);
    EXPECT_FLOAT_EQ(ctx->weightForDevice(GlobalDeviceAddress::cuda(1)), 0.4f);
    EXPECT_FLOAT_EQ(ctx->weightForDevice(GlobalDeviceAddress::cpu()), 0.0f); // Not found
}

TEST_F(Test__RankOrchestrator, MockTPContextHeadsForDevice)
{
    MockLocalTPContext::Config config;
    config.devices = {GlobalDeviceAddress::cpu(), GlobalDeviceAddress::cpu()};
    config.weights = {0.5f, 0.5f};
    auto ctx = std::make_unique<MockLocalTPContext>(config);

    // 16 total heads with 50/50 weights = 8 each
    EXPECT_EQ(ctx->headsForDevice(config.devices[0], 16), 8);
    EXPECT_EQ(ctx->headsForDevice(config.devices[1], 16), 8);
}

// =============================================================================
// Integration: Multi-Runner Coordination Tests
// =============================================================================

TEST_F(Test__RankOrchestrator, AllDevicesReadyWhenAllHaveVocabSize)
{
    // Verify that when all mock runners have valid vocab_size, allDevicesReady would return true
    // (Testing the mock behavior that the real orchestrator uses)
    for (auto &runner : mock_runners_)
    {
        EXPECT_GT(runner->vocab_size(), 0);
    }
    EXPECT_EQ(mock_runners_.size(), 2u);
}

TEST_F(Test__RankOrchestrator, MultipleRunnersCanBeCalledInParallel)
{
    // Simulate what RankOrchestrator does: call forward on all runners
    int tokens[] = {1, 2, 3};

    // Call forward on all mock runners
    bool all_success = true;
    for (auto &runner : mock_runners_)
    {
        if (!runner->forward(tokens, 3))
        {
            all_success = false;
        }
    }

    EXPECT_TRUE(all_success);
    for (auto &runner : mock_runners_)
    {
        EXPECT_EQ(runner->forward_call_count(), 1u);
    }
}

TEST_F(Test__RankOrchestrator, ForwardFailsIfAnyDeviceFails)
{
    // Set one runner to fail
    mock_runners_[1]->set_forward_fails(true);

    int tokens[] = {1, 2, 3};

    // Simulate RankOrchestrator::forward
    bool all_success = true;
    for (auto &runner : mock_runners_)
    {
        if (!runner->forward(tokens, 3))
        {
            all_success = false;
        }
    }

    EXPECT_FALSE(all_success);
    // Both should have been called
    EXPECT_EQ(mock_runners_[0]->forward_call_count(), 1u);
    EXPECT_EQ(mock_runners_[1]->forward_call_count(), 1u);
}

TEST_F(Test__RankOrchestrator, ForwardTPWorkerJoinWaitsForSlowForward)
{
    struct ScopedCollectTimeoutEnv
    {
        ScopedCollectTimeoutEnv()
        {
            const char *old_value = std::getenv("LLAMINAR_TP_COLLECT_TIMEOUT_MS");
            had_old_value = old_value != nullptr;
            if (old_value)
                previous_value = old_value;
            setenv("LLAMINAR_TP_COLLECT_TIMEOUT_MS", "10", 1);
            mutableDebugEnv().reload();
        }

        ~ScopedCollectTimeoutEnv()
        {
            if (had_old_value)
                setenv("LLAMINAR_TP_COLLECT_TIMEOUT_MS", previous_value.c_str(), 1);
            else
                unsetenv("LLAMINAR_TP_COLLECT_TIMEOUT_MS");
            mutableDebugEnv().reload();
        }

        bool had_old_value = false;
        std::string previous_value;
    } collect_timeout_env;

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    auto slow_runner = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *slow_runner_ptr = slow_runner.get();
    runners.push_back(std::move(slow_runner));
    runners.push_back(std::make_unique<MockDeviceGraphOrchestrator>());

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    int tokens[] = {1};
    ASSERT_TRUE(orchestrator->forward(tokens, 1));
    slow_runner_ptr->set_forward_sleep_ms(250);
    EXPECT_TRUE(orchestrator->forward(tokens, 1))
        << "LLAMINAR_TP_COLLECT_TIMEOUT_MS is a collective rendezvous timeout, "
           "not a wall-clock worker-join timeout for arbitrary host-side work.";
}

/**
 * @brief A TP rank nested in a non-terminal PP stage never gathers logits.
 *
 * Both child graphs expose mock local-logits storage so an untyped TP forward
 * would gather it. The nested PP stage contract owns hidden activations only;
 * therefore a successful forward must leave every local-logits consumer
 * untouched and reject direct host logits observation. This is the focused
 * regression for heterogeneous HybridPP+TP stage zero attempting D2H logits
 * observation after its production graph had correctly omitted LM_HEAD.
 */
TEST_F(Test__RankOrchestrator, NestedNonHeadTPStageDoesNotGatherOrExposeLogits)
{
    MockDeviceGraphOrchestrator::Config child_config;
    child_config.vocab_size = 4;

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>(child_config);
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_mock_logits_local(/*local_vocab=*/2, {1.0f, 2.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>(child_config);
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_mock_logits_local(/*local_vocab=*/2, {3.0f, 4.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto config = makeRankConfigForRunnerCount(2);
    FactoryPPStageConfig stage;
    stage.first_layer = 0;
    stage.last_layer = 1;
    stage.has_embedding = true;
    stage.has_lm_head = false;
    config.nested_pp_stage_config = stage;

    auto model_ctx = llaminar2::test::MockModelContextBuilder()
                         .usePreset(llaminar2::test::ModelPreset::MINIMAL)
                         .setVocabSize(4)
                         .build();
    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        config);

    const int32_t token = 17;
    ASSERT_TRUE(orchestrator->forward(&token, 1));
    EXPECT_EQ(runner0_ptr->get_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->get_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->consume_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->consume_logits_local_info_call_count(), 0u);
    EXPECT_THROW(static_cast<void>(orchestrator->logits()), std::logic_error);
}

TEST_F(Test__RankOrchestrator, ClearCacheClearsAllDevices)
{
    // Simulate RankOrchestrator::clear_cache
    for (auto &runner : mock_runners_)
    {
        runner->clear_cache();
    }

    for (auto &runner : mock_runners_)
    {
        EXPECT_EQ(runner->clear_cache_call_count(), 1u);
    }
}

TEST_F(Test__RankOrchestrator, LogitsReturnsFromPrimaryDevice)
{
    // Set different logits on each runner
    mock_runners_[0]->set_mock_logits({10.0f, 20.0f, 30.0f});
    mock_runners_[1]->set_mock_logits({1.0f, 2.0f, 3.0f});

    // Simulate RankOrchestrator::logits (returns from primary device)
    const float *logits = mock_runners_[0]->logits();

    ASSERT_NE(logits, nullptr);
    EXPECT_FLOAT_EQ(logits[0], 10.0f);
    EXPECT_FLOAT_EQ(logits[1], 20.0f);
    EXPECT_FLOAT_EQ(logits[2], 30.0f);
}

TEST_F(Test__RankOrchestrator, VocabSizeFromPrimaryDevice)
{
    mock_runners_[0]->set_vocab_size(50000);
    mock_runners_[1]->set_vocab_size(32000);

    // Simulate RankOrchestrator::vocab_size (returns from primary device)
    int vocab = mock_runners_[0]->vocab_size();

    EXPECT_EQ(vocab, 50000);
}

TEST_F(Test__RankOrchestrator, SynchronizeDevicesCallsTPContext)
{
    // Simulate RankOrchestrator::synchronizeDevices
    mock_tp_ctx_->synchronize();

    EXPECT_EQ(mock_tp_ctx_->synchronize_call_count(), 1u);
}

TEST_F(Test__RankOrchestrator, DeviceCountMatchesTPDegree)
{
    // Verify TP context degree matches expected device count
    EXPECT_EQ(mock_tp_ctx_->degree(), static_cast<int>(mock_runners_.size()));
}

TEST_F(Test__RankOrchestrator, LocalTPContextReturnsContext)
{
    // Verify mock TP context is valid
    ASSERT_NE(mock_tp_ctx_, nullptr);
    EXPECT_EQ(mock_tp_ctx_->degree(), 2);
    EXPECT_EQ(mock_tp_ctx_->backend(), CollectiveBackendType::HOST);
}

TEST_F(Test__RankOrchestrator, MoERebalanceControllersAreLookupByDomain)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_moe_rebalance_controller(makeDomainController("hot_rocm"));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_moe_rebalance_controller(makeDomainController("cold_cpu"));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    auto controllers = orchestrator->moeRebalanceControllers();
    ASSERT_EQ(controllers.size(), 2u);
    EXPECT_EQ(controllers[0]->domainId(), "hot_rocm");
    EXPECT_EQ(controllers[1]->domainId(), "cold_cpu");

    EXPECT_EQ(orchestrator->moeRebalanceController(), controllers[0])
        << "Compatibility lookup remains first-controller only";
    EXPECT_EQ(orchestrator->moeRebalanceControllerForDomain("hot_rocm"), controllers[0]);
    EXPECT_EQ(orchestrator->moeRebalanceControllerForDomain("cold_cpu"), controllers[1]);
    EXPECT_EQ(orchestrator->moeRebalanceControllerForDomain("missing"), nullptr);
}

TEST_F(Test__RankOrchestrator, LocalTPActiveMoEHistogramSyncMergesSameDomainSiblings)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_moe_rebalance_controller(makeDomainController("gpu_domain"));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_moe_rebalance_controller(makeDomainController("gpu_domain"));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    auto controllers = orchestrator->moeRebalanceControllers();
    ASSERT_EQ(controllers.size(), 2u);
    auto *active = orchestrator->moeRebalanceController();
    ASSERT_NE(active, nullptr);
    auto *sibling = controllers[0] == active ? controllers[1] : controllers[0];
    ASSERT_NE(sibling, nullptr);

    int sibling_sync_calls = 0;
    sibling->histogram()->registerRuntimeHistogramSync([&]()
    {
        const int hot_expert = 1;
        const float weight = 1.0f;
        sibling->histogram()->record(0, &hot_expert, &weight, 1);
        ++sibling_sync_calls;
        return true;
    });

    ASSERT_TRUE(active->histogram()->syncRuntimeHistograms());

    EXPECT_EQ(sibling_sync_calls, 1);
    EXPECT_EQ(active->histogram()->activationCount(0, 1), 1u);
    EXPECT_EQ(sibling->histogram()->activationCount(0, 1), 0u)
        << "Sibling counts must reset after the root histogram consumes them";
    EXPECT_EQ(active->histogram()->windowTokenCount(), 0u)
        << "Sibling participants contribute load distribution, not extra rank decode tokens";
}

TEST_F(Test__RankOrchestrator, SameBackendGpuExpertTransferIsDirectOnly)
{
    using rank_orchestrator_detail::sameBackendGpuExpertTransferIsDirectOnly;

    EXPECT_TRUE(sameBackendGpuExpertTransferIsDirectOnly(DeviceId::cuda(0), DeviceId::cuda(1)));
    EXPECT_TRUE(sameBackendGpuExpertTransferIsDirectOnly(DeviceId::rocm(0), DeviceId::rocm(1)));

    EXPECT_FALSE(sameBackendGpuExpertTransferIsDirectOnly(DeviceId::cuda(0), DeviceId::rocm(0)));
    EXPECT_FALSE(sameBackendGpuExpertTransferIsDirectOnly(DeviceId::cuda(0), DeviceId::cpu()));
    EXPECT_FALSE(sameBackendGpuExpertTransferIsDirectOnly(DeviceId::cpu(), DeviceId::cuda(0)));
}

TEST_F(Test__RankOrchestrator, SameBackendGpuExpertTransferStagesAsyncAndPublishesLater)
{
    const std::string rank_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/local_execution/orchestrators/RankOrchestrator.cpp");
    const std::string dgo_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    ASSERT_FALSE(rank_source.empty());
    ASSERT_FALSE(dgo_source.empty());

    const auto prepare_pos =
        rank_source.find("prepareExpertWeightsDirectForMasksFrom");
    const auto target_masks_pos =
        rank_source.find("const std::vector<std::vector<bool>> &target_masks");
    const auto transfer_masks_pos =
        rank_source.find("const std::vector<std::vector<bool>> &transfer_masks");
    const auto direct_remaining_pos =
        rank_source.find("direct_remaining_masks = transfer_masks");
    const auto serialized_remaining_pos =
        rank_source.find("serialized_remaining_masks = transfer_masks");
    const auto direct_mask_call_pos =
        rank_source.find("prepareExpertWeightsDirectForMasksFrom");
    const auto serialized_mask_call_pos =
        rank_source.find("collectExpertWeightsForMasks");
    const auto publish_pos =
        rank_source.find("bool RankOrchestrator::publishPreparedMoEExpertMasksForAllDevices");
    const auto pending_publish_pos =
        rank_source.find("activatePendingGpuDirectExpertTransfers", publish_pos);
    const auto apply_pos =
        rank_source.find("applyExpertMasksForDomain", publish_pos);
    const auto abort_pos =
        rank_source.find("incomplete_gpu_direct_prepare", publish_pos);
    const auto deferred_activation_pos =
        dgo_source.find("activation is deferred until publish");
    const auto pending_arrival_pos =
        dgo_source.find("pending_gpu_direct_transfer_slot_arrivals_.push_back");
    const auto stage_capacity_pos =
        dgo_source.find("staging_pool_capacity");
    const auto direct_prepare_fn_pos =
        dgo_source.find("prepareExpertWeightsDirectForMasksFrom");
    const auto direct_publish_fn_pos =
        dgo_source.find("bool DeviceGraphOrchestrator::activatePreparedGpuDirectExpertTransfers");
    const auto direct_publish_fn_end =
        dgo_source.find("void DeviceGraphOrchestrator::clearPendingGpuDirectExpertTransfers",
                        direct_publish_fn_pos);
    const auto activation_completion_store_pos =
        dgo_source.find("pending_gpu_direct_activation_completions_.push_back", direct_publish_fn_pos);
    const auto retain_stage_pending_false_pos =
        dgo_source.find("!graph_stable_gpu_rebalance", direct_publish_fn_pos);
    const auto retire_before_prepare_pos =
        dgo_source.find("retireCompletedGpuDirectActivationCompletions();", direct_prepare_fn_pos);
    const auto retire_fn_pos =
        dgo_source.find("void DeviceGraphOrchestrator::retireCompletedGpuDirectActivationCompletions");
    const auto nonblocking_query_pos =
        dgo_source.find("queryEventChecked", retire_fn_pos);
    const auto missing_arrivals_pos =
        dgo_source.find("missingPreparedExpertIds(expert_ids)", direct_prepare_fn_pos);
    const auto active_arrival_capacity_pos =
        dgo_source.find("active_arrival_capacity", missing_arrivals_pos);
    const auto staged_prepare_pos =
        dgo_source.find("stageExpertsGPUDirectToTransferSlotsFrom", active_arrival_capacity_pos);
    const auto host_wait_in_prepare_pos =
        dgo_source.find("waitForEvent", direct_prepare_fn_pos);
    const auto activate_in_prepare_pos =
        dgo_source.find("activateGpuDirectTransferSlotArrivals", direct_prepare_fn_pos);
    const auto apply_masks_pos =
        dgo_source.find("void DeviceGraphOrchestrator::applyExpertMasksForDomain");
    const auto release_departed_pos =
        dgo_source.find("releaseDepartedExperts(masks[layer])", apply_masks_pos);
    const auto rolling_retry_pos =
        dgo_source.find("while (!stage_pending.empty())");
    const auto requested_arrival_entries_pos =
        dgo_source.find("requested_arrival_entries", direct_prepare_fn_pos);

    ASSERT_NE(prepare_pos, std::string::npos)
        << "same-backend GPU rebalance must prepare direct transfers before publish";
    ASSERT_NE(target_masks_pos, std::string::npos);
    ASSERT_NE(transfer_masks_pos, std::string::npos);
    ASSERT_NE(direct_remaining_pos, std::string::npos)
        << "same-backend GPU-direct prepare must verify only logical arrival deltas";
    ASSERT_NE(serialized_remaining_pos, std::string::npos)
        << "serialized fallback should still use the smaller transfer delta";
    ASSERT_NE(direct_mask_call_pos, std::string::npos);
    ASSERT_NE(serialized_mask_call_pos, std::string::npos);
    EXPECT_LT(direct_remaining_pos, direct_mask_call_pos);
    EXPECT_LT(serialized_remaining_pos, serialized_mask_call_pos);
    ASSERT_NE(publish_pos, std::string::npos);
    ASSERT_NE(pending_publish_pos, std::string::npos)
        << "rank publish must activate prepared GPU-direct transfer-slot arrivals";
    ASSERT_NE(abort_pos, std::string::npos)
        << "incomplete same-backend GPU prepare must abort the whole mask publish";
    ASSERT_NE(deferred_activation_pos, std::string::npos)
        << "GPU-direct prepare must leave activation for the publish phase";
    ASSERT_NE(pending_arrival_pos, std::string::npos)
        << "prepared transfer-slot arrivals must be retained for publish";
    ASSERT_NE(stage_capacity_pos, std::string::npos)
        << "rolling staging capacity must be explicit and bounded";
    ASSERT_NE(direct_prepare_fn_pos, std::string::npos);
    ASSERT_NE(direct_publish_fn_pos, std::string::npos);
    ASSERT_NE(direct_publish_fn_end, std::string::npos);
    ASSERT_NE(activation_completion_store_pos, std::string::npos)
        << "graph-stable publish must retain activation completions on the DGO, not on cached stages";
    ASSERT_NE(retain_stage_pending_false_pos, std::string::npos)
        << "graph-stable replay cannot drain MoEExpertComputeStage pending completions after capture";
    ASSERT_NE(retire_before_prepare_pos, std::string::npos)
        << "completed activation events must release transfer staging slots before the next prepare wave";
    ASSERT_NE(retire_fn_pos, std::string::npos);
    ASSERT_NE(nonblocking_query_pos, std::string::npos)
        << "retiring graph-stable activation completions should be nonblocking";
    ASSERT_NE(missing_arrivals_pos, std::string::npos)
        << "active arrival capacity must be based on missing experts, not the whole target mask";
    ASSERT_NE(active_arrival_capacity_pos, std::string::npos);
    ASSERT_NE(staged_prepare_pos, std::string::npos);
    ASSERT_NE(requested_arrival_entries_pos, std::string::npos)
        << "async prepare must reserve enough transfer-slot staging for the pending publication";
    ASSERT_NE(apply_masks_pos, std::string::npos);
    ASSERT_NE(release_departed_pos, std::string::npos)
        << "departed experts must still be released during mask application after direct prepares";
    ASSERT_NE(rolling_retry_pos, std::string::npos)
        << "rolling transfer staging must retry pending experts after reduced-capacity waves";
    ASSERT_NE(apply_pos, std::string::npos);
    EXPECT_LT(missing_arrivals_pos, staged_prepare_pos);
    EXPECT_TRUE(host_wait_in_prepare_pos == std::string::npos ||
                host_wait_in_prepare_pos > direct_publish_fn_pos)
        << "same-backend GPU prepare must not CPU-wait for transfer or activation events";
    EXPECT_TRUE(activate_in_prepare_pos == std::string::npos ||
                activate_in_prepare_pos > direct_publish_fn_pos)
        << "same-backend GPU prepare must not publish active GEMM tables";
    EXPECT_LT(retire_before_prepare_pos, staged_prepare_pos);
    EXPECT_LT(activation_completion_store_pos, direct_publish_fn_end);
    const auto host_wait_in_publish_pos =
        dgo_source.find("waitForEvent", direct_publish_fn_pos);
    EXPECT_TRUE(host_wait_in_publish_pos == std::string::npos ||
                host_wait_in_publish_pos > direct_publish_fn_end)
        << "GPU transfer-slot publish must chain events on streams, not CPU-wait before activation";
    EXPECT_LT(abort_pos, apply_pos)
        << "mask publish must be all-or-nothing when GPU-direct prepare is incomplete";
    EXPECT_LT(pending_publish_pos, apply_pos)
        << "activation must be enqueued before masks can expose the arrived experts";
}

TEST_F(Test__RankOrchestrator, GpuDynamicMoERebalanceRefreshesStableGraphTables)
{
    const std::string dgo_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    const std::string stage_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.cpp");
    const std::string stage_header =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/compute_stages/stages/MoEExpertComputeStage.h");
    const std::string forward_engine_header =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/local_execution/engine/ForwardExecutionEngine.h");
    const std::string forward_engine_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/local_execution/engine/ForwardExecutionEngine.cpp");
    const std::string kernel_iface =
        readSourceFileForRankOrchestratorTest(
            "src/v2/kernels/IMoEKernel.h");
    const std::string cuda_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/kernels/cuda/moe/CUDAMoEKernel.cpp");
    const std::string rocm_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/kernels/rocm/moe/ROCmMoEKernel.cpp");
    ASSERT_FALSE(dgo_source.empty());
    ASSERT_FALSE(stage_source.empty());
    ASSERT_FALSE(stage_header.empty());
    ASSERT_FALSE(forward_engine_header.empty());
    ASSERT_FALSE(forward_engine_source.empty());
    ASSERT_FALSE(kernel_iface.empty());
    ASSERT_FALSE(cuda_source.empty());
    ASSERT_FALSE(rocm_source.empty());

    const auto epoch_fn_pos =
        dgo_source.find("uint64_t DeviceGraphOrchestrator::moePlacementEpoch() const");
    const auto gpu_stable_guard_pos =
        dgo_source.find("usesGraphStableMoEOverlayResidency()", epoch_fn_pos);
    const auto gpu_stable_return_pos =
        dgo_source.find("return 0;", gpu_stable_guard_pos);
    const auto mask_epoch_pos =
        dgo_source.find("current_expert_mask_epoch_", epoch_fn_pos);
    ASSERT_NE(epoch_fn_pos, std::string::npos);
    ASSERT_NE(gpu_stable_guard_pos, std::string::npos)
        << "GPU dynamic MoE placement must be graph-table data, not a forward graph key";
    ASSERT_NE(gpu_stable_return_pos, std::string::npos);
    ASSERT_NE(mask_epoch_pos, std::string::npos);
    EXPECT_LT(gpu_stable_return_pos, mask_epoch_pos)
        << "GPU dynamic MoE must bypass placement epochs before graph-cache signature materialization";

    const auto stable_predicate_pos =
        dgo_source.find("bool DeviceGraphOrchestrator::usesGraphStableMoEOverlayResidency() const");
    ASSERT_NE(stable_predicate_pos, std::string::npos);
    const auto stable_predicate_end =
        dgo_source.find("uint64_t DeviceGraphOrchestrator::moePlacementEpoch() const", stable_predicate_pos);
    ASSERT_NE(stable_predicate_end, std::string::npos);
    const std::string stable_predicate_body =
        dgo_source.substr(stable_predicate_pos, stable_predicate_end - stable_predicate_pos);
    EXPECT_NE(
        stable_predicate_body.find(
            "usesExpertOverlayDurableResidencyAuthority()"),
        std::string::npos);
    EXPECT_NE(
        stable_predicate_body.find(
            "MoEOverlayAuthorityExecutionKind::Unresolved"),
        std::string::npos)
        << "Graph stability must follow the topology-frozen ExpertOverlay "
           "authority contract, not reconstruct device topology in the runner.";
    EXPECT_EQ(stable_predicate_body.find("resolveCap("), std::string::npos);
    EXPECT_EQ(
        stable_predicate_body.find("debugEnv()"),
        std::string::npos);

    const auto prepare_direct_pos =
        dgo_source.find("DeviceGraphOrchestrator::prepareExpertWeightsDirectForMasksFrom");
    const auto activate_direct_pos =
        dgo_source.find("bool DeviceGraphOrchestrator::activatePreparedGpuDirectExpertTransfers", prepare_direct_pos);
    ASSERT_NE(prepare_direct_pos, std::string::npos);
    ASSERT_NE(activate_direct_pos, std::string::npos);
    const std::string prepare_direct_body =
        dgo_source.substr(prepare_direct_pos, activate_direct_pos - prepare_direct_pos);
    const auto missing_prepared_pos =
        prepare_direct_body.find("missingPreparedExpertIds");
    const auto already_resident_count_pos =
        prepare_direct_body.find("std::find(stage_pending.begin()", missing_prepared_pos);
    const auto no_transfer_needed_pos =
        prepare_direct_body.find("if (stage_pending.empty())", already_resident_count_pos);
    ASSERT_NE(missing_prepared_pos, std::string::npos);
    ASSERT_NE(already_resident_count_pos, std::string::npos);
    ASSERT_NE(no_transfer_needed_pos, std::string::npos);
    EXPECT_LT(already_resident_count_pos, no_transfer_needed_pos)
        << "Already-resident arrivals must be counted before skipping an empty transfer wave";
    EXPECT_NE(prepare_direct_body.find("select_rebalance_destination_stages"), std::string::npos)
        << "GPU-direct prepare must use the same destination stage class that mask publication updates";
    EXPECT_NE(prepare_direct_body.find("usesGraphStableMoEPlacement"), std::string::npos)
        << "Graph-stable GPU rebalancing must target stages that can consume placement by data mutation";
    EXPECT_NE(prepare_direct_body.find("required_stage_count"), std::string::npos)
        << "Arrival mask bits may only clear after every selected destination stage is satisfied";
    EXPECT_NE(prepare_direct_body.find(">= required_stage_count"), std::string::npos);

    const auto apply_masks_pos =
        dgo_source.find("void DeviceGraphOrchestrator::applyExpertMasksForDomain");
    const auto collect_weights_pos =
        dgo_source.find("ReceivedWeightsMap DeviceGraphOrchestrator::collectExpertWeightsForMasks",
                        apply_masks_pos);
    ASSERT_NE(apply_masks_pos, std::string::npos);
    ASSERT_NE(collect_weights_pos, std::string::npos);
    const std::string apply_masks_body =
        dgo_source.substr(apply_masks_pos, collect_weights_pos - apply_masks_pos);
    EXPECT_NE(apply_masks_body.find("invalidateMoEPlacementSensitiveGraphsForStablePlacement"),
              std::string::npos)
        << "Stable rebalance must not leave placement-sensitive verifier/multi-token graphs reusable";
    EXPECT_NE(apply_masks_body.find("usesGraphStableMoEPlacement"), std::string::npos)
        << "Mask publication must be scoped to graph-stable MoE stages in GPU mode";
    EXPECT_NE(apply_masks_body.find("requires cached graph-stable MoE stages"), std::string::npos)
        << "Graph-stable GPU rebalance should fail fast when no runtime decode stage can be updated";
    EXPECT_NE(apply_masks_body.find("moe_expert_mask_publish"), std::string::npos)
        << "Mask publication must acquire an explicit non-null stream outside normal stage execution";
    EXPECT_NE(apply_masks_body.find("expert_runtime_movement_epoch"), std::string::npos)
        << "Graph-stable GPU mask publication must advance the prefix-cache runtime movement epoch; "
           "otherwise prefix-cache restore can reuse KV/logits produced under stale expert residency.";
    const auto mask_publish_stream_bind_pos =
        apply_masks_body.find("stage->setGPUStream(publication_stream)");
    EXPECT_NE(mask_publish_stream_bind_pos, std::string::npos)
        << "Mask publication must bind the explicit stream before graph-stable descriptor refresh";
    const auto pre_adopt_release_guard_pos =
        apply_masks_body.find("if (!graph_stable_gpu_rebalance)");
    const auto register_prepare_pos =
        apply_masks_body.find("registerAndPrepareNewExperts");
    const auto post_adopt_release_guard_pos =
        apply_masks_body.find("if (graph_stable_gpu_rebalance)", register_prepare_pos);
    ASSERT_NE(pre_adopt_release_guard_pos, std::string::npos);
    ASSERT_NE(register_prepare_pos, std::string::npos);
    ASSERT_NE(post_adopt_release_guard_pos, std::string::npos);
    ASSERT_NE(mask_publish_stream_bind_pos, std::string::npos);
    EXPECT_LT(mask_publish_stream_bind_pos, register_prepare_pos)
        << "Newly prepared expert engines must not be rebound to a null stream";
    EXPECT_LT(pre_adopt_release_guard_pos, register_prepare_pos)
        << "Legacy rebalance should still release departures before heavy prepare";
    EXPECT_LT(register_prepare_pos, post_adopt_release_guard_pos)
        << "Graph-stable GPU rebalance must adopt GPU-direct arrivals before releasing shared store departures";

    EXPECT_NE(stage_header.find("usesGraphStableRuntimeDecodePlacement"), std::string::npos);
    EXPECT_NE(stage_header.find("usesGraphStableFixedTopologyPrefillPlacement"), std::string::npos);
    EXPECT_NE(stage_header.find("usesGraphStableMoEPlacement"), std::string::npos);
    EXPECT_NE(stage_source.find("bool MoEExpertComputeStage::usesGraphStableRuntimeDecodePlacement() const"),
              std::string::npos);
    EXPECT_NE(stage_source.find("bool MoEExpertComputeStage::usesGraphStableFixedTopologyPrefillPlacement() const"),
              std::string::npos);
    EXPECT_NE(stage_source.find("bool MoEExpertComputeStage::refreshFixedTopologyGroupedPrefillPlacement()"),
              std::string::npos);
    EXPECT_NE(stage_source.find("!params_.force_grouped_verifier_prefill_for_decode"), std::string::npos)
        << "Verifier replay stages are not the graph-stable placement owner";
    EXPECT_NE(stage_source.find("updateGroupedPrefillExpertMask"), std::string::npos)
        << "Fixed-topology prefill must refresh the persistent device mask instead of recapturing";
    EXPECT_NE(forward_engine_header.find("invalidateMoEPlacementSensitiveGraphsForStablePlacement"),
              std::string::npos);
    EXPECT_NE(forward_engine_source.find("ForwardExecutionEngine::invalidateMoEPlacementSensitiveGraphsForStablePlacement"),
              std::string::npos);
    EXPECT_NE(forward_engine_source.find("signature.decode"), std::string::npos);
    EXPECT_NE(forward_engine_source.find("!signature.all_position_logits"), std::string::npos);
    EXPECT_NE(forward_engine_source.find("signature.seq_len == 1"), std::string::npos);
    EXPECT_NE(forward_engine_source.find("graph_stable_fixed_prefill"), std::string::npos);
    EXPECT_NE(forward_engine_source.find("cache.markGPUStreamBindingsDirty()"), std::string::npos)
        << "Preserved decode graphs must still rebind explicit streams after transfer publication";

    const auto apply_mask_pos =
        stage_source.find("void MoEExpertComputeStage::applyExpertMask");
    const auto build_context_pos =
        stage_source.find("MoEWeightContext MoEExpertComputeStage::buildWeightContext", apply_mask_pos);
    ASSERT_NE(apply_mask_pos, std::string::npos);
    ASSERT_NE(build_context_pos, std::string::npos);
    const std::string apply_mask_body =
        stage_source.substr(apply_mask_pos, build_context_pos - apply_mask_pos);
    EXPECT_EQ(apply_mask_body.find("grouped_gateup_desc_table_id_ = -1"), std::string::npos)
        << "Mask publish must not destroy captured descriptor table identity";
    EXPECT_EQ(apply_mask_body.find("grouped_down_desc_table_id_ = -1"), std::string::npos)
        << "Mask publish must not destroy captured descriptor table identity";
    EXPECT_NE(apply_mask_body.find("grouped_gateup_desc_table_dirty_ = true"), std::string::npos);
    EXPECT_NE(apply_mask_body.find("refreshGraphStablePlacement"), std::string::npos);
    EXPECT_NE(apply_mask_body.find("throw std::runtime_error"), std::string::npos)
        << "Graph-stable placement refresh failures must fail fast";

    EXPECT_NE(kernel_iface.find("updateGroupedExpertGateUpDescriptorTables"), std::string::npos);
    EXPECT_NE(kernel_iface.find("updateGroupedExpertDownDescriptorTable"), std::string::npos);
    EXPECT_NE(kernel_iface.find("updateGroupedPrefillExpertMask"), std::string::npos);
    EXPECT_NE(cuda_source.find("CUDAMoEKernel::updateGroupedExpertGateUpDescriptorTables"), std::string::npos);
    EXPECT_NE(cuda_source.find("CUDAMoEKernel::updateGroupedExpertDownDescriptorTable"), std::string::npos);
    EXPECT_NE(cuda_source.find("CUDAMoEKernel::updateGroupedPrefillExpertMask"), std::string::npos);
    EXPECT_NE(rocm_source.find("ROCmMoEKernel::updateGroupedExpertGateUpDescriptorTables"), std::string::npos);
    EXPECT_NE(rocm_source.find("ROCmMoEKernel::updateGroupedExpertDownDescriptorTable"), std::string::npos);
    EXPECT_NE(rocm_source.find("ROCmMoEKernel::updateGroupedPrefillExpertMask"), std::string::npos);

    const auto replica_publish_pos =
        dgo_source.find("void DeviceGraphOrchestrator::setExpertReplicaSetForParticipant");
    const auto release_raw_pos =
        dgo_source.find("size_t DeviceGraphOrchestrator::releaseRawExpertWeights", replica_publish_pos);
    ASSERT_NE(replica_publish_pos, std::string::npos);
    ASSERT_NE(release_raw_pos, std::string::npos);
    const std::string replica_publish_body =
        dgo_source.substr(replica_publish_pos, release_raw_pos - replica_publish_pos);
    EXPECT_NE(replica_publish_body.find("moe_replica_set_publish"), std::string::npos)
        << "Hot-replica publication uses the same graph-stable refresh path as masks";
    const auto replica_stream_bind_pos =
        replica_publish_body.find("moe->setGPUStream(ensure_replica_publication_stream())");
    const auto replica_set_call_pos =
        replica_publish_body.find("moe->setReplicaSet(normalized_replicas, participant_id)");
    ASSERT_NE(replica_stream_bind_pos, std::string::npos);
    ASSERT_NE(replica_set_call_pos, std::string::npos);
    EXPECT_LT(replica_stream_bind_pos, replica_set_call_pos)
        << "Replica publication must bind an explicit stream before refreshing GPU placement tables";
}

TEST_F(Test__RankOrchestrator, TopLevelRunnerCannotPublishLegacyMoEPlacement)
{
    const std::string runner_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/runner/OrchestrationRunner.cpp");
    ASSERT_FALSE(runner_source.empty());

    ASSERT_EQ(runner_source.find("std::async("), std::string::npos)
        << "GPU transfer staging must not call CUDA/HIP from a separate host worker while graphs/collectives replay";
    for (const char *retired_writer : {
             "pending_moe_rebalance_prepare_",
             "publishPendingMoERebalanceUpdate",
             "applyMoERebalanceWithReplicas",
             "applyMoEExpertMasksForAllLocalDevices",
             "setExpertReplicaSet(",
         })
    {
        EXPECT_EQ(runner_source.find(retired_writer), std::string::npos)
            << retired_writer
            << " would reintroduce a durable writer beside ExpertOverlay";
    }
    EXPECT_NE(
        runner_source.find("moe_expert_overlay_maintenance_service_"),
        std::string::npos);
}

/**
 * @brief Request-hot LocalTP fan-out must not create allocator-owning threads.
 *
 * A long-running HTTP server previously used `std::async` for the first
 * mirrored MTP publication and host-token batch forwarding. glibc retained an
 * allocator arena for those short-lived participant threads, so host RSS grew
 * with request count even though request state was correctly destroyed. The
 * rank already owns one persistent participant worker per device; all request
 * fan-out must use that bounded lifetime.
 */
TEST_F(Test__RankOrchestrator,
       RequestHotParticipantFanoutUsesOnlyPersistentWorkers)
{
    const std::string source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/local_execution/orchestrators/RankOrchestrator.cpp");
    ASSERT_FALSE(source.empty());

    const auto require_persistent_fanout = [&source](
        const char *begin_marker,
        const char *end_marker)
    {
        const size_t begin = source.find(begin_marker);
        ASSERT_NE(begin, std::string::npos) << begin_marker;
        const size_t end = source.find(end_marker, begin + 1u);
        ASSERT_NE(end, std::string::npos) << end_marker;
        const std::string body = source.substr(begin, end - begin);
        EXPECT_EQ(body.find("std::async("), std::string::npos);
        EXPECT_EQ(body.find("std::launch::async"), std::string::npos);
        EXPECT_NE(body.find("tp_worker_pool_->dispatch("), std::string::npos);
        EXPECT_NE(body.find("tp_worker_pool_->collectAll("), std::string::npos);
        EXPECT_NE(body.find("effectiveTPWorkerJoinTimeoutMs()"),
                  std::string::npos);
    };

    require_persistent_fanout(
        "bool RankOrchestrator::publishMainLogitsBatchSamplesToDeviceResidentState(",
        "bool RankOrchestrator::requiresMPICoordinatedDecodeSampling(");
    require_persistent_fanout(
        "bool RankOrchestrator::forwardHostTokenBatchAcrossDevices(",
        "const float *RankOrchestrator::getLogits(");
}

/**
 * @brief Rank-local ExpertOverlay seals the same serving graph family as MPI.
 *
 * ExpertOverlay is the topology authority even when its entire domain lives in
 * one process. A world-size guard here used to skip setup-only bucket capture,
 * causing the first production request to execute an eager warmup and making a
 * one-token prefix suffix permanently uncapturable.
 */
TEST_F(
    Test__RankOrchestrator,
    RankLocalExpertOverlayCannotSkipServingFamilyMaterialization)
{
    const std::string source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/runner/OrchestrationRunner.cpp");
    ASSERT_FALSE(source.empty());

    const auto begin = source.find(
        "bool OrchestrationRunner::\n"
        "        bindMoEOverlayTransferProgressAndMaterializeServingGraphFamily()");
    const auto end = source.find(
        "bool OrchestrationRunner::initializeMoEOverlayInferenceTransactions()",
        begin);
    ASSERT_NE(begin, std::string::npos);
    ASSERT_NE(end, std::string::npos);
    const std::string method = source.substr(begin, end - begin);

    EXPECT_EQ(method.find("world_size() <= 1"), std::string::npos)
        << "Rank-local overlay must not bypass its native graph lifecycle.";
    EXPECT_NE(
        method.find("runner_->materializeServingGraphFamilyWithoutLaunch"),
        std::string::npos);
    EXPECT_EQ(
        method.find(
            "preparation_kind ==\n"
            "                ServingGraphPreparationKind::NativeDeviceExecutableFamily &&"),
        std::string::npos)
        << "Preparation kind selects runner-owned work; it must not bypass the common serving-family admission transition.";
    EXPECT_NE(
        method.find(
            "if (!runner_->materializeServingGraphFamilyWithoutLaunch(family_plan))"),
        std::string::npos)
        << "Both eager CPU followers and native GPU runners must seal their serving family before ticket admission.";
    EXPECT_NE(method.find("\"rank_local\""), std::string::npos)
        << "PerfStats must identify the rank-local setup path.";
}

/**
 * @brief Rank-local sparse participants share a typed request identity.
 *
 * A one-rank heterogeneous overlay still crosses manual GPU/CPU sparse graph
 * boundaries. Skipping generation publication for MPI world size one leaves
 * those production stages without execution semantics during first capture.
 */
TEST_F(
    Test__RankOrchestrator,
    RankLocalExpertOverlayPublishesCollectiveRequestGeneration)
{
    const std::string source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/runner/OrchestrationRunner.cpp");
    ASSERT_FALSE(source.empty());

    const auto begin = source.find(
        "bool OrchestrationRunner::publishMoEOverlayCollectiveRequestGeneration");
    const auto end = source.find(
        "bool OrchestrationRunner::advanceMoEOverlayCollectiveRequestGeneration",
        begin);
    ASSERT_NE(begin, std::string::npos);
    ASSERT_NE(end, std::string::npos);
    const std::string method = source.substr(begin, end - begin);

    EXPECT_EQ(method.find("world_size() <= 1"), std::string::npos)
        << "Rank-local ExpertOverlay must publish the same typed generation as a distributed overlay.";
    EXPECT_NE(
        method.find("runner_->setMoEOverlayCollectiveRequestGeneration"),
        std::string::npos);
    EXPECT_NE(
        method.find("rank_local_continuation_runner"),
        std::string::npos)
        << "PerfStats must identify the rank-local generation authority.";
    EXPECT_NE(
        method.find("if (overlay_context->world_size() > 1)"),
        std::string::npos)
        << "Only cross-rank publication should enter the MPI broadcast.";
}

TEST_F(Test__RankOrchestrator, RequestResetCannotPublishOrDiscardExpertPlacement)
{
    const std::string runner_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/runner/OrchestrationRunner.cpp");
    ASSERT_FALSE(runner_source.empty());

    const auto clear_pos = runner_source.find("void OrchestrationRunner::clearCache()");
    ASSERT_NE(clear_pos, std::string::npos);
    const auto clear_end = runner_source.find("PrefixRuntimeStateSnapshot OrchestrationRunner::prefixStateProbe", clear_pos);
    ASSERT_NE(clear_end, std::string::npos);
    const std::string clear_body = runner_source.substr(clear_pos, clear_end - clear_pos);

    const auto request_reset_pos =
        clear_body.find("resetUnderlyingRunnerRequestState(\"request-clear-cache\")");
    ASSERT_NE(request_reset_pos, std::string::npos)
        << "request/session reset must use the typed request-state helper";
    EXPECT_EQ(clear_body.find("runner_->clear_cache()"), std::string::npos)
        << "request reset must use the explicit reset contract";

    const auto helper_fn = runner_source.find(
        "void OrchestrationRunner::resetUnderlyingRunnerRequestState");
    ASSERT_NE(helper_fn, std::string::npos);
    const auto helper_end = runner_source.find(
        "bool OrchestrationRunner::publishMoEOverlayCollectiveRequestGeneration",
        helper_fn);
    ASSERT_NE(helper_end, std::string::npos);
    const std::string helper_body =
        runner_source.substr(helper_fn, helper_end - helper_fn);
    const auto runner_reset_pos = helper_body.find("runner_->resetInferenceState(");
    ASSERT_NE(runner_reset_pos, std::string::npos);
    for (const char *forbidden_mutation : {
             "publishPendingMoERebalance",
             "applyMoEExpertMasks",
             "clearPendingGpuDirectExpertTransfers",
             "setExpertReplicaSet",
         })
    {
        EXPECT_EQ(helper_body.find(forbidden_mutation), std::string::npos)
            << forbidden_mutation;
    }
    for (const char *reason : {
             "shutdown",
             "prefix-cache-initial-reset",
             "request-clear-cache",
         })
    {
        EXPECT_NE(runner_source.find(std::string("resetUnderlyingRunnerRequestState(\"") +
                                     reason + "\")"),
                  std::string::npos)
            << "Missing typed request reset reason " << reason;
    }
}

TEST_F(Test__RankOrchestrator,
       ShutdownUsesParticipantEventRetirementWithoutDeviceWideDrain)
{
    const std::string runner_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/runner/OrchestrationRunner.cpp");
    ASSERT_FALSE(runner_source.empty());
    const std::string device_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestrator.cpp");
    ASSERT_FALSE(device_source.empty());

    const auto shutdown_begin =
        runner_source.find("void OrchestrationRunner::shutdown()");
    const auto shutdown_end = runner_source.find(
        "bool OrchestrationRunner::leastLoadedCurrentBatchPrefillUsesStableWindows() const",
        shutdown_begin);
    ASSERT_NE(shutdown_begin, std::string::npos);
    ASSERT_NE(shutdown_end, std::string::npos);
    const std::string shutdown = runner_source.substr(
        shutdown_begin, shutdown_end - shutdown_begin);

    const auto request_reset =
        shutdown.find("resetUnderlyingRunnerRequestState(\"shutdown\")");
    const auto continuation_retirement =
        shutdown.find("retireMTPRequestContinuationState();");
    const auto runner_release = shutdown.find("runner_.reset();");
    ASSERT_NE(request_reset, std::string::npos);
    ASSERT_NE(continuation_retirement, std::string::npos);
    ASSERT_NE(runner_release, std::string::npos);
    EXPECT_LT(request_reset, runner_release)
        << "Shutdown must publish the terminal reset before participant RAII retirement.";
    EXPECT_LT(request_reset, continuation_retirement)
        << "The participant must first drain/reset the producer named by each resident MTP lease.";
    EXPECT_LT(continuation_retirement, runner_release)
        << "Orchestration-owned MTP leases must destroy their CUDA/HIP events while the participant backend is alive.";

    const auto continuation_begin = runner_source.find(
        "void OrchestrationRunner::retireMTPRequestContinuationState()");
    const auto continuation_end = runner_source.find(
        "bool OrchestrationRunner::publishMoEOverlayCollectiveRequestGeneration",
        continuation_begin);
    ASSERT_NE(continuation_begin, std::string::npos);
    ASSERT_NE(continuation_end, std::string::npos);
    const std::string continuation = runner_source.substr(
        continuation_begin, continuation_end - continuation_begin);
    for (const char *lease_owner : {
             "ready_mtp_condition_.reset();",
             "pending_mtp_condition_resident_state_.reset();",
             "prelaunched_mtp_first_sidecar_resident_state_.reset();",
         })
    {
        EXPECT_NE(continuation.find(lease_owner), std::string::npos)
            << "The terminal MTP retirement transition omitted " << lease_owner;
    }
    for (const char *forbidden_drain : {
             "synchronizeRunnerDevicesBeforeRelease",
             "synchronizeDevices()",
             "backend->synchronize(",
             "getBackendFor(",
         })
    {
        EXPECT_EQ(shutdown.find(forbidden_drain), std::string::npos)
            << "Runner shutdown must not broaden typed participant events into "
               "a device-wide drain: "
            << forbidden_drain;
    }

    const auto destructor_begin = device_source.find(
        "DeviceGraphOrchestrator::~DeviceGraphOrchestrator()");
    const auto retirement_begin = device_source.find(
        "void DeviceGraphOrchestrator::retirePublishedDeviceWorkBeforeArenaRelease()",
        destructor_begin);
    const auto retirement_end = device_source.find(
        "void DeviceGraphOrchestrator::destroyCapturedExecutionTopologyBeforeArenaRelease()",
        retirement_begin);
    ASSERT_NE(destructor_begin, std::string::npos);
    ASSERT_NE(retirement_begin, std::string::npos);
    ASSERT_NE(retirement_end, std::string::npos);
    const std::string destructor = device_source.substr(
        destructor_begin, retirement_begin - destructor_begin);
    const std::string retirement = device_source.substr(
        retirement_begin, retirement_end - retirement_begin);
    EXPECT_NE(
        destructor.find("retirePublishedDeviceWorkBeforeArenaRelease();"),
        std::string::npos);
    EXPECT_NE(retirement.find("backend->waitForEvent("), std::string::npos)
        << "Each participant must close its exact producer events at the RAII boundary.";
    EXPECT_EQ(retirement.find("backend->synchronize("), std::string::npos);
    EXPECT_EQ(retirement.find("backend->synchronizeStream("), std::string::npos);
}

TEST_F(Test__RankOrchestrator, DeviceResidentExpertOverlaySkipsHostRuntimeHistogramBridge)
{
    const std::string source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/local_execution/orchestrators/RankOrchestrator.cpp");
    ASSERT_FALSE(source.empty());

    const auto wire_pos = source.find("void RankOrchestrator::wireLocalTPMoERuntimeHistogramSyncs()");
    ASSERT_NE(wire_pos, std::string::npos);
    const auto device_side_gate_pos =
        source.find("moeOverlayAuthorityExecution()", wire_pos);
    const auto register_pos =
        source.find("active_histogram->registerRuntimeHistogramSync", wire_pos);
    ASSERT_NE(device_side_gate_pos, std::string::npos)
        << "Device-resident ExpertOverlay gathers histograms on-device and must not wire host sync callbacks.";
    ASSERT_NE(register_pos, std::string::npos);
    EXPECT_LT(device_side_gate_pos, register_pos)
        << "The host runtime histogram bridge must be bypassed before callback registration in device-side mode.";
    EXPECT_NE(
        source.find(
            "device-resident ExpertOverlay authority owns histogram allgather"),
        std::string::npos);
}

TEST_F(Test__RankOrchestrator, ProductionDecodeBoundaryCannotEnterLegacyLocalTPPublisher)
{
    const std::string runner_source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/runner/OrchestrationRunner.cpp");
    ASSERT_FALSE(runner_source.empty());

    const auto maybe_pos = runner_source.find(
        "bool OrchestrationRunner::maybeApplyMoERebalance(");
    ASSERT_NE(maybe_pos, std::string::npos);
    const auto maybe_end = runner_source.find(
        "// =========================================================================",
        maybe_pos);
    ASSERT_NE(maybe_end, std::string::npos);
    const std::string maybe_body =
        runner_source.substr(maybe_pos, maybe_end - maybe_pos);
    EXPECT_NE(maybe_body.find("moe_expert_overlay_maintenance_service_"),
              std::string::npos);
    EXPECT_NE(
        maybe_body.find("notifyHostMoEOverlayInferenceProgress("),
        std::string::npos)
        << "Host-coordinated ExpertOverlay must publish the exact committed "
           "token cadence to its non-blocking maintenance worker";
    EXPECT_NE(maybe_body.find("committed_tokens"), std::string::npos);
    EXPECT_EQ(maybe_body.find("notifyMaintenanceProgress()"),
              std::string::npos)
        << "A wake without typed inference progress can deadlock a "
           "device-owned histogram below the host window gate";
    for (const char *retired_entry : {
             "publishPendingMoERebalanceUpdate()",
             "moeRebalanceController()",
             "usesDeviceSideMoERebalanceController()",
             "controller->rebalanceDecision()",
             "applyMoERebalanceWithReplicas()",
         })
    {
        EXPECT_EQ(maybe_body.find(retired_entry), std::string::npos)
            << retired_entry;
    }

    const auto decode_pos = runner_source.find("GenerationResult OrchestrationRunner::decodeStep()");
    const auto decode_forward_pos = runner_source.find("runner_->forward(&last_token_, 1)", decode_pos);
    ASSERT_NE(decode_pos, std::string::npos);
    ASSERT_NE(decode_forward_pos, std::string::npos);
    EXPECT_EQ(
        runner_source.find(
            "publishPendingMoERebalanceBeforeForward(\"decode_step\")",
            decode_pos),
        std::string::npos);

    const auto force_pos = runner_source.find("GenerationResult OrchestrationRunner::forceDecodeToken");
    const auto force_forward_pos = runner_source.find("runner_->forward(&last_token_, 1)", force_pos);
    ASSERT_NE(force_pos, std::string::npos);
    ASSERT_NE(force_forward_pos, std::string::npos);
    EXPECT_EQ(
        runner_source.find(
            "publishPendingMoERebalanceBeforeForward(\"force_decode_token\")",
            force_pos),
        std::string::npos);
}

TEST_F(Test__RankOrchestrator, PreparedMoEExpertMaskUpdateSnapshotsMasksForDelayedPublish)
{
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::make_unique<MockDeviceGraphOrchestrator>());
    runners.push_back(std::make_unique<MockDeviceGraphOrchestrator>());

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    std::vector<std::vector<std::vector<bool>>> masks(
        2,
        std::vector<std::vector<bool>>(
            2,
            std::vector<bool>(3, false)));
    masks[0][0][0] = true;
    masks[0][1][1] = true;
    masks[1][0][2] = true;
    masks[1][1][0] = true;

    auto prepared = orchestrator->prepareMoEExpertMaskTransfersForAllDevices(
        masks,
        "gpu_domain");

    masks[0][0][0] = false;
    masks[1][1][0] = false;

    ASSERT_FALSE(prepared.empty());
    EXPECT_EQ(prepared.domain_id, "gpu_domain");
    ASSERT_EQ(prepared.received_by_device.size(), 2u);
    EXPECT_TRUE(prepared.received_by_device[0].empty());
    EXPECT_TRUE(prepared.received_by_device[1].empty());
    ASSERT_EQ(prepared.gpu_direct_prepare_ok_by_device.size(), 2u);
    EXPECT_TRUE(prepared.gpu_direct_prepare_ok_by_device[0]);
    EXPECT_TRUE(prepared.gpu_direct_prepare_ok_by_device[1]);
    EXPECT_TRUE(prepared.masks_by_participant[0][0][0])
        << "prepared rebalance publication must own a stable mask snapshot";
    EXPECT_TRUE(prepared.masks_by_participant[1][1][0])
        << "callers may keep decoding on the old masks while a prepared update is pending";

    orchestrator->publishPreparedMoEExpertMasksForAllDevices(prepared);
}

TEST_F(Test__RankOrchestrator, PreparedMoEExpertMaskUpdateKeepsTransferMaskSeparateFromPublishMask)
{
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::make_unique<MockDeviceGraphOrchestrator>());
    runners.push_back(std::make_unique<MockDeviceGraphOrchestrator>());

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    std::vector<std::vector<std::vector<bool>>> publish_masks(
        2,
        std::vector<std::vector<bool>>(
            1,
            std::vector<bool>(4, false)));
    publish_masks[0][0][0] = true;
    publish_masks[0][0][1] = true;
    publish_masks[1][0][2] = true;
    publish_masks[1][0][3] = true;

    std::vector<std::vector<std::vector<bool>>> transfer_masks(
        2,
        std::vector<std::vector<bool>>(
            1,
            std::vector<bool>(4, false)));
    transfer_masks[0][0][1] = true;
    transfer_masks[1][0][2] = true;

    auto prepared = orchestrator->prepareMoEExpertMaskTransfersForAllDevices(
        publish_masks,
        "gpu_domain",
        &transfer_masks);

    transfer_masks[0][0][1] = false;
    publish_masks[1][0][3] = false;

    ASSERT_EQ(prepared.masks_by_participant.size(), 2u);
    EXPECT_TRUE(prepared.masks_by_participant[0][0][0]);
    EXPECT_TRUE(prepared.masks_by_participant[0][0][1]);
    EXPECT_TRUE(prepared.masks_by_participant[1][0][2]);
    EXPECT_TRUE(prepared.masks_by_participant[1][0][3])
        << "transfer masks restrict only what gets copied; they must not narrow the published active set";
}

TEST_F(Test__RankOrchestrator, ReplicaArrivalTransferMasksCopyOnlyToNonOwners)
{
    MoERebalanceController::Config cfg;
    cfg.domain_id = "gpu";
    cfg.mode = MoERebalanceMode::OBSERVE;
    cfg.num_layers = 2;
    cfg.num_experts = 4;
    cfg.top_k = 1;
    cfg.window_size = 4;
    cfg.sockets = {
        DeviceId(DeviceType::CPU, 0),
        DeviceId(DeviceType::CPU, 1),
        DeviceId(DeviceType::CPU, 2)};
    cfg.initial_ownership = MoELayeredExpertOwnership::uniform(
        2, 3, {0, 1, 0, 2});
    MoERebalanceController controller(std::move(cfg));

    ExpertReplicaSet arrivals;
    arrivals.domain_id = "gpu";
    arrivals.base_ownership = controller.currentOwnership();
    arrivals.replica_participants_by_layer.assign(
        2,
        std::vector<std::vector<bool>>(4, std::vector<bool>(3, false)));
    for (int layer = 0; layer < 2; ++layer)
    {
        arrivals.setReplicaOnParticipant(layer, 1, 0);
        arrivals.setReplicaOnParticipant(layer, 1, 2);
        arrivals.setReplicaOnParticipant(layer, 2, 1);
        arrivals.setReplicaOnParticipant(layer, 2, 2);
    }
    arrivals.rebuildAggregateReplicaFlags();

    auto masks = rank_orchestrator_detail::buildReplicaArrivalTransferMasks(controller, arrivals);
    ASSERT_EQ(masks.size(), 3u);
    for (const auto &participant_masks : masks)
    {
        ASSERT_EQ(participant_masks.size(), 2u);
        for (const auto &layer_mask : participant_masks)
            ASSERT_EQ(layer_mask.size(), 4u);
    }

    for (int layer = 0; layer < 2; ++layer)
    {
        EXPECT_TRUE(masks[0][layer][1]);
        EXPECT_FALSE(masks[1][layer][1])
            << "participant 1 owns expert 1 and must not copy its own replica arrival";
        EXPECT_TRUE(masks[2][layer][1]);

        EXPECT_FALSE(masks[0][layer][2])
            << "participant 0 owns expert 2 and must not copy its own replica arrival";
        EXPECT_TRUE(masks[1][layer][2]);
        EXPECT_TRUE(masks[2][layer][2]);

        EXPECT_FALSE(masks[0][layer][0]);
        EXPECT_FALSE(masks[1][layer][0]);
        EXPECT_FALSE(masks[2][layer][0]);
        EXPECT_FALSE(masks[0][layer][3]);
        EXPECT_FALSE(masks[1][layer][3]);
        EXPECT_FALSE(masks[2][layer][3]);
    }
}

TEST_F(Test__RankOrchestrator, ReplicaArrivalTransferMasksUseLayerParticipantResidency)
{
    MoERebalanceController::Config cfg;
    cfg.domain_id = "gpu";
    cfg.mode = MoERebalanceMode::OBSERVE;
    cfg.num_layers = 3;
    cfg.num_experts = 4;
    cfg.top_k = 1;
    cfg.window_size = 4;
    cfg.sockets = {
        DeviceId(DeviceType::CPU, 0),
        DeviceId(DeviceType::CPU, 1),
        DeviceId(DeviceType::CPU, 2)};
    cfg.initial_ownership = MoELayeredExpertOwnership::uniform(
        3, 3, {0, 1, 2, 0});
    MoERebalanceController controller(std::move(cfg));

    ExpertReplicaSet arrivals;
    arrivals.domain_id = "gpu";
    arrivals.base_ownership = controller.currentOwnership();
    arrivals.replica_participants_by_layer.assign(
        3,
        std::vector<std::vector<bool>>(4, std::vector<bool>(3, false)));
    arrivals.setReplicaOnParticipant(0, 1, 0);
    arrivals.setReplicaOnParticipant(2, 2, 1);
    arrivals.rebuildAggregateReplicaFlags();
    ASSERT_EQ(arrivals.num_replicated, 2);

    auto masks = rank_orchestrator_detail::buildReplicaArrivalTransferMasks(controller, arrivals);
    ASSERT_EQ(masks.size(), 3u);
    for (const auto &participant_masks : masks)
    {
        ASSERT_EQ(participant_masks.size(), 3u);
        for (const auto &layer_mask : participant_masks)
            ASSERT_EQ(layer_mask.size(), 4u);
    }

    EXPECT_TRUE(masks[0][0][1]);
    EXPECT_FALSE(masks[1][0][1])
        << "participant 1 owns expert 1 and must not copy its own replica arrival";
    EXPECT_FALSE(masks[2][0][1])
        << "only the resident target participant should copy this arrival";
    EXPECT_FALSE(masks[0][1][1])
        << "arrival transfer must stay scoped to the layer that changed";

    EXPECT_FALSE(masks[0][2][2]);
    EXPECT_TRUE(masks[1][2][2]);
    EXPECT_FALSE(masks[2][2][2])
        << "participant 2 owns expert 2 and must not copy its own replica arrival";
    EXPECT_FALSE(masks[1][0][2])
        << "arrival transfer must not expand a layer-2 slot to layer 0";
}

TEST_F(Test__RankOrchestrator, EmptyReplicaArrivalTransferMasksSuppressCopies)
{
    MoERebalanceController::Config cfg;
    cfg.domain_id = "gpu";
    cfg.mode = MoERebalanceMode::OBSERVE;
    cfg.num_layers = 2;
    cfg.num_experts = 2;
    cfg.top_k = 1;
    cfg.window_size = 4;
    cfg.sockets = {DeviceId(DeviceType::CPU, 0), DeviceId(DeviceType::CPU, 1)};
    cfg.initial_ownership = MoELayeredExpertOwnership::uniform(
        2, 2, {0, 1});
    MoERebalanceController controller(std::move(cfg));

    ExpertReplicaSet arrivals;
    arrivals.domain_id = "gpu";
    arrivals.base_ownership = controller.currentOwnership();
    arrivals.replica_participants_by_layer.assign(
        2,
        std::vector<std::vector<bool>>(2, std::vector<bool>(2, false)));
    arrivals.rebuildAggregateReplicaFlags();

    const auto full_mask0 = controller.computeExpertMasksForParticipant(0);
    ASSERT_EQ(full_mask0.size(), 2u);
    ASSERT_EQ(full_mask0[0].size(), 2u);
    EXPECT_TRUE(full_mask0[0][0])
        << "full compute masks still contain owned experts";

    auto transfer_masks = rank_orchestrator_detail::buildReplicaArrivalTransferMasks(
        controller,
        arrivals);
    ASSERT_EQ(transfer_masks.size(), 2u);
    for (const auto &participant_masks : transfer_masks)
    {
        ASSERT_EQ(participant_masks.size(), 2u);
        for (const auto &layer_mask : participant_masks)
        {
            ASSERT_EQ(layer_mask.size(), 2u);
            EXPECT_FALSE(layer_mask[0]);
            EXPECT_FALSE(layer_mask[1]);
        }
    }
}

TEST_F(Test__RankOrchestrator, OwnershipArrivalTransferMasksCopyOnlyNewOwners)
{
    MoERebalanceController::Config cfg;
    cfg.domain_id = "gpu";
    cfg.mode = MoERebalanceMode::OBSERVE;
    cfg.num_layers = 2;
    cfg.num_experts = 4;
    cfg.top_k = 1;
    cfg.window_size = 4;
    cfg.sockets = {
        DeviceId(DeviceType::CPU, 0),
        DeviceId(DeviceType::CPU, 1),
        DeviceId(DeviceType::CPU, 2)};
    cfg.initial_ownership = MoELayeredExpertOwnership(
        3,
        {
            {0, 1, 2, 0},
            {1, 1, 0, 2},
        });
    MoERebalanceController controller(std::move(cfg));

    const auto previous_ownership = MoELayeredExpertOwnership::uniform(
        2, 3, {0, 1, 2, 0});
    auto masks = rank_orchestrator_detail::buildOwnershipArrivalTransferMasks(
        controller,
        previous_ownership);

    ASSERT_EQ(masks.size(), 3u);
    for (const auto &participant_masks : masks)
    {
        ASSERT_EQ(participant_masks.size(), 2u);
        for (const auto &layer_mask : participant_masks)
            ASSERT_EQ(layer_mask.size(), 4u);
    }

    for (int participant = 0; participant < 3; ++participant)
    {
        for (int expert = 0; expert < 4; ++expert)
        {
            EXPECT_FALSE(masks[participant][0][expert])
                << "unchanged layer zero must not receive expert " << expert;
        }
    }

    const int layer = 1;
    {
        EXPECT_TRUE(masks[1][layer][0])
            << "expert 0 moved from participant 0 to participant 1";
        EXPECT_FALSE(masks[0][layer][0]);
        EXPECT_FALSE(masks[2][layer][0]);

        EXPECT_FALSE(masks[0][layer][1]);
        EXPECT_FALSE(masks[1][layer][1])
            << "unchanged ownership must not trigger an arrival transfer";
        EXPECT_FALSE(masks[2][layer][1]);

        EXPECT_TRUE(masks[0][layer][2])
            << "expert 2 moved from participant 2 to participant 0";
        EXPECT_FALSE(masks[1][layer][2]);
        EXPECT_FALSE(masks[2][layer][2]);

        EXPECT_TRUE(masks[2][layer][3])
            << "expert 3 moved from participant 0 to participant 2";
        EXPECT_FALSE(masks[0][layer][3]);
        EXPECT_FALSE(masks[1][layer][3]);
    }
}

TEST_F(Test__RankOrchestrator, OwnershipArrivalSnapshotKeepsTransferMaskSeparateFromPublishMask)
{
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::make_unique<MockDeviceGraphOrchestrator>());
    runners.push_back(std::make_unique<MockDeviceGraphOrchestrator>());

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    MoERebalanceController::Config cfg;
    cfg.domain_id = "gpu";
    cfg.mode = MoERebalanceMode::OBSERVE;
    cfg.num_layers = 1;
    cfg.num_experts = 4;
    cfg.top_k = 1;
    cfg.window_size = 4;
    cfg.sockets = {DeviceId(DeviceType::CPU, 0), DeviceId(DeviceType::CPU, 1)};
    cfg.initial_ownership = MoELayeredExpertOwnership::uniform(
        1, 2, {0, 0, 1, 1});
    MoERebalanceController controller(std::move(cfg));

    const auto previous_ownership = MoELayeredExpertOwnership::uniform(
        1, 2, {0, 1, 1, 0});
    auto snapshot = orchestrator->snapshotMoEExpertMasksForAllDevices(
        controller,
        nullptr,
        &previous_ownership);

    ASSERT_EQ(snapshot.masks_by_participant.size(), 2u);
    ASSERT_EQ(snapshot.masks_by_participant[0].size(), 1u);
    ASSERT_EQ(snapshot.masks_by_participant[1].size(), 1u);
    EXPECT_TRUE(snapshot.masks_by_participant[0][0][0]);
    EXPECT_TRUE(snapshot.masks_by_participant[0][0][1])
        << "publish masks contain the full active owner set for participant 0";
    EXPECT_TRUE(snapshot.masks_by_participant[1][0][2]);
    EXPECT_TRUE(snapshot.masks_by_participant[1][0][3])
        << "publish masks contain the full active owner set for participant 1";

    ASSERT_NE(snapshot.transferMasks(), nullptr);
    const auto &transfer_masks = *snapshot.transferMasks();
    ASSERT_EQ(transfer_masks.size(), 2u);
    EXPECT_FALSE(transfer_masks[0][0][0])
        << "unchanged expert 0 is already resident and must not be transferred";
    EXPECT_TRUE(transfer_masks[0][0][1])
        << "expert 1 moved from participant 1 to participant 0";
    EXPECT_FALSE(transfer_masks[1][0][2])
        << "unchanged expert 2 is already resident and must not be transferred";
    EXPECT_TRUE(transfer_masks[1][0][3])
        << "expert 3 moved from participant 0 to participant 1";
}

/** @brief TP inside PP retains every leaf publisher; enumeration never collapses to the primary device. */
TEST_F(Test__RankOrchestrator, PrefixTelemetryEnumeratesNestedTPAndPP)
{
    class ObservedParticipant final : public MockDeviceGraphOrchestrator
    {
    public:
        std::shared_ptr<PrefixCacheTelemetry> publisher = std::make_shared<PrefixCacheTelemetry>();
        /** @return One stable metadata publisher, with no fake device execution. */
        PrefixCacheTelemetrySources prefixCacheTelemetrySources() const override
        {
            return {{.participant = "fixture", .ram_enabled = true, .ram_capacity_bytes = 100,
                     .publisher = publisher}};
        }
    };
    std::vector<std::shared_ptr<PrefixCacheTelemetry>> expected;
    const auto participant = [&]() -> std::unique_ptr<IInferenceRunner> {
        auto runner = std::make_unique<ObservedParticipant>();
        expected.push_back(runner->publisher);
        return runner;
    };
    std::vector<std::unique_ptr<IInferenceRunner>> children;
    children.push_back(participant());
    children.push_back(participant());
    auto tp = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(), std::move(children),
        makeTPContextForRunnerCount(2), makeRankConfigForRunnerCount(2));
    const auto tp_sources = tp->prefixCacheTelemetrySources();
    ASSERT_EQ(tp_sources.size(), 2u);
    std::vector<std::unique_ptr<IInferenceRunner>> stages;
    stages.push_back(std::move(tp));
    stages.push_back(participant());
    auto pp = RankOrchestrator::createForTestWithPipelineStages(
        llaminar2::test::MockModelContext::createMinimal(), std::move(stages), makeRankConfigForRunnerCount(2));
    const auto sources = pp->prefixCacheTelemetrySources();
    ASSERT_EQ(sources.size(), 3u);
    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_EQ(sources[i].publisher, expected[i]);
    auto ram = std::make_shared<PrefixCacheTierTelemetry>(100);
    expected[2]->bind(ram, nullptr);
    ram->publishUsage(37, 1);
    EXPECT_EQ(sources[2].publisher->sources().ram->snapshot().used_bytes, 37u);
}

/**
 * @brief Clamp payload coverage while retaining the epochs actually looked up.
 *
 * Both live participants have advanced after their lookups. Coordination must
 * carry the admitted epochs, not use those later values to relabel the cache.
 */
TEST_F(Test__RankOrchestrator, PrefixLookupClampsToCommonLocalTPMinimum)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    auto lookup0 = makePrefixHit(/*cached_tokens=*/4, /*terminal_logits=*/true);
    lookup0.fingerprint_key = 101u;
    lookup0.checkpoint_policy = PrefixCheckpointPolicy::ReusableBoundary;
    lookup0.placement_epochs = PrefixPlacementEpochSpan::at(7);
    runner0_ptr->set_prefix_lookup_result(lookup0);
    runner0_ptr->set_moe_placement_epoch(77);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    auto lookup1 = makePrefixHit(/*cached_tokens=*/2, /*terminal_logits=*/false);
    lookup1.fingerprint_key = 202u;
    lookup1.placement_epochs = PrefixPlacementEpochSpan::at(19);
    runner1_ptr->set_prefix_lookup_result(lookup1);
    runner1_ptr->set_moe_placement_epoch(99);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    const std::vector<int32_t> prompt = {1, 2, 3, 4};
    PrefixLookupResult hit = orchestrator->lookupPrefix(prompt);
    EXPECT_TRUE(hit.cache_enabled);
    EXPECT_TRUE(hit.supported);
    EXPECT_EQ(hit.cached_tokens, 2);
    EXPECT_EQ(hit.placement_epochs, PrefixPlacementEpochSpan::covering(7, 19));
    EXPECT_EQ(orchestrator->moePlacementEpoch(), 99u);
    EXPECT_FALSE(hit.has_terminal_logits)
        << "Rank-level terminal state is usable only when all children have it";
    EXPECT_EQ(runner0_ptr->prefix_lookup_tokens(), prompt);
    EXPECT_EQ(runner1_ptr->prefix_lookup_tokens(), prompt);

    ASSERT_TRUE(orchestrator->populatePrefix(hit));
    EXPECT_EQ(runner0_ptr->populated_prefix_tokens(), std::vector<int>({2}));
    EXPECT_EQ(runner1_ptr->populated_prefix_tokens(), std::vector<int>({2}));
    const auto schedule = PrefixHarvestSchedule::forPrefill(hit, 4, 2);
    ASSERT_TRUE(orchestrator->preparePrefixHarvest(hit, prompt, schedule));
    EXPECT_EQ(runner0_ptr->prepared_prefix_fingerprint(), 101u);
    EXPECT_EQ(runner1_ptr->prepared_prefix_fingerprint(), 202u);
    EXPECT_EQ(runner0_ptr->prepared_prefix_tokens(), prompt);
    EXPECT_EQ(runner1_ptr->prepared_prefix_tokens(), prompt);
    EXPECT_EQ(runner0_ptr->prepared_prefix_checkpoints(), schedule.reusableCheckpoints());
    EXPECT_EQ(runner1_ptr->prepared_prefix_checkpoints(), schedule.reusableCheckpoints());

    auto history = prompt;
    history.resize(8193, 3);
    const auto longer_hit = orchestrator->lookupPrefix(history);
    const auto sparse = PrefixHarvestSchedule::forPrefill(longer_hit, history.size(), 2);
    ASSERT_EQ(sparse.reusableCheckpoints(), std::vector<int>({4096, 8192}));
    ASSERT_TRUE(orchestrator->preparePrefixHarvest(longer_hit, history, sparse));
    EXPECT_EQ(runner0_ptr->prepared_prefix_checkpoints(), sparse.reusableCheckpoints());
    EXPECT_EQ(runner1_ptr->prepared_prefix_checkpoints(), sparse.reusableCheckpoints());

}

TEST_F(Test__RankOrchestrator, PopulatePrefixPropagatesModelRuntimeRestorePolicyToChildren)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4,
                                                        /*terminal_logits=*/true,
                                                        /*supported=*/true,
                                                        /*include_blocks=*/true));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4,
                                                        /*terminal_logits=*/true,
                                                        /*supported=*/true,
                                                        /*include_blocks=*/true));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixLookupResult hit = orchestrator->lookupPrefix({1, 2, 3, 4});
    ASSERT_TRUE(hit.supported);
    ASSERT_EQ(hit.cached_tokens, 4);

    hit.restore_model_runtime_state = false;
    ASSERT_TRUE(orchestrator->populatePrefix(hit));

    EXPECT_EQ(runner0_ptr->populated_prefix_restore_model_runtime_state(),
              std::vector<bool>({false}));
    EXPECT_EQ(runner1_ptr->populated_prefix_restore_model_runtime_state(),
              std::vector<bool>({false}));
}

TEST_F(Test__RankOrchestrator, PopulatePrefixResetsAggregateSequenceState)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4,
                                                        /*terminal_logits=*/true,
                                                        /*supported=*/true,
                                                        /*include_blocks=*/true));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4,
                                                        /*terminal_logits=*/true,
                                                        /*supported=*/true,
                                                        /*include_blocks=*/true));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    int stale_request_tokens[] = {10, 11, 12, 13, 14, 15, 16};
    ASSERT_TRUE(orchestrator->forward(stale_request_tokens, 7));
    EXPECT_THAT(orchestrator->sequence_lengths(), ::testing::ElementsAre(7));

    PrefixLookupResult hit = orchestrator->lookupPrefix({1, 2, 3, 4, 5, 6});
    ASSERT_TRUE(hit.supported);
    ASSERT_EQ(hit.cached_tokens, 4);

    ASSERT_TRUE(orchestrator->populatePrefix(hit));
    EXPECT_EQ(orchestrator->get_position(), 4);
    EXPECT_EQ(orchestrator->padded_seq_len(), 0);
    EXPECT_THAT(orchestrator->sequence_lengths(), ::testing::ElementsAre(4));

    int suffix_tokens[] = {5, 6};
    ASSERT_TRUE(orchestrator->forwardPrefill(suffix_tokens, 2));
    EXPECT_THAT(orchestrator->sequence_lengths(), ::testing::ElementsAre(6));

    orchestrator->clear_cache();
    EXPECT_EQ(orchestrator->get_position(), 0);
    EXPECT_EQ(orchestrator->padded_seq_len(), 0);
    EXPECT_THAT(orchestrator->sequence_lengths(), ::testing::ElementsAre(0));
}

TEST_F(Test__RankOrchestrator, PrefixLookupAllowsParticipantLocalFingerprintsForLocalTPSlices)
{
    PrefixLookupResult shard0_hit = makePrefixHit(/*cached_tokens=*/4,
                                                  /*terminal_logits=*/true,
                                                  /*supported=*/true,
                                                  /*include_blocks=*/true,
                                                  /*include_mtp_state=*/true);
    shard0_hit.fingerprint_key = 0x1000;

    PrefixLookupResult shard1_hit = makePrefixHit(/*cached_tokens=*/4,
                                                  /*terminal_logits=*/true,
                                                  /*supported=*/true,
                                                  /*include_blocks=*/true,
                                                  /*include_mtp_state=*/true);
    shard1_hit.fingerprint_key = 0x2000;

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_prefix_lookup_result(std::move(shard0_hit));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_prefix_lookup_result(std::move(shard1_hit));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixLookupResult hit = orchestrator->lookupPrefix({1, 2, 3, 4});
    EXPECT_TRUE(hit.cache_enabled);
    EXPECT_TRUE(hit.supported);
    EXPECT_EQ(hit.cached_tokens, 4);
    EXPECT_EQ(hit.fingerprint_key, 0u)
        << "Rank-level fingerprints remain participant-local for sharded TP payloads";
    EXPECT_TRUE(hit.has_terminal_logits);
    EXPECT_TRUE(hit.has_terminal_hidden);
    ASSERT_EQ(hit.blocks.size(), 2u);
    EXPECT_NE(hit.blocks.back().mtp_payload, nullptr);

    ASSERT_TRUE(orchestrator->populatePrefix(hit));
    EXPECT_EQ(runner0_ptr->populated_prefix_tokens(), std::vector<int>({4}));
    EXPECT_EQ(runner1_ptr->populated_prefix_tokens(), std::vector<int>({4}));

    ASSERT_TRUE(orchestrator->restorePrefixTerminalState(hit));
    EXPECT_EQ(runner0_ptr->terminal_restored_tokens(), std::vector<int>({4}));
    EXPECT_EQ(runner1_ptr->terminal_restored_tokens(), std::vector<int>({4}));
}

TEST_F(Test__RankOrchestrator, PrefixLookupAllowsTerminalLogitsOnOnlyOwningPPStage)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4,
                                                        /*terminal_logits=*/false,
                                                        /*supported=*/true,
                                                        /*include_blocks=*/false,
                                                        /*include_mtp_state=*/false,
                                                        /*requires_terminal_logits=*/false,
                                                        /*requires_terminal_hidden=*/false));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4,
                                                        /*terminal_logits=*/true,
                                                        /*supported=*/true,
                                                        /*include_blocks=*/false,
                                                        /*include_mtp_state=*/false,
                                                        /*requires_terminal_logits=*/true,
                                                        /*requires_terminal_hidden=*/true));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixLookupResult hit = orchestrator->lookupPrefix({1, 2, 3, 4});
    EXPECT_TRUE(hit.has_terminal_logits);
    EXPECT_TRUE(hit.has_terminal_hidden);
    ASSERT_TRUE(orchestrator->restorePrefixTerminalState(hit));
    EXPECT_EQ(runner0_ptr->terminal_restored_tokens(), std::vector<int>({4}));
    EXPECT_EQ(runner1_ptr->terminal_restored_tokens(), std::vector<int>({4}));
}

TEST_F(Test__RankOrchestrator,
       PrefixTerminalRestoreAllowsNestedNonHeadTPPipelineStage)
{
    auto shard0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *shard0_ptr = shard0.get();
    shard0_ptr->set_prefix_lookup_result(makePrefixHit(
        /*cached_tokens=*/4,
        /*terminal_logits=*/false,
        /*supported=*/true,
        /*include_blocks=*/false,
        /*include_mtp_state=*/false,
        /*requires_terminal_logits=*/false,
        /*requires_terminal_hidden=*/false));

    auto shard1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *shard1_ptr = shard1.get();
    shard1_ptr->set_prefix_lookup_result(makePrefixHit(
        /*cached_tokens=*/4,
        /*terminal_logits=*/false,
        /*supported=*/true,
        /*include_blocks=*/false,
        /*include_mtp_state=*/false,
        /*requires_terminal_logits=*/false,
        /*requires_terminal_hidden=*/false));

    std::vector<std::unique_ptr<IInferenceRunner>> shards;
    shards.push_back(std::move(shard0));
    shards.push_back(std::move(shard1));
    auto non_head_tp_stage = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(shards),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    auto final_stage = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *final_stage_ptr = final_stage.get();
    final_stage_ptr->set_prefix_lookup_result(makePrefixHit(
        /*cached_tokens=*/4,
        /*terminal_logits=*/true,
        /*supported=*/true,
        /*include_blocks=*/false,
        /*include_mtp_state=*/false,
        /*requires_terminal_logits=*/true,
        /*requires_terminal_hidden=*/false));

    std::vector<std::unique_ptr<IInferenceRunner>> stages;
    stages.push_back(std::move(non_head_tp_stage));
    stages.push_back(std::move(final_stage));
    auto pipeline = RankOrchestrator::createForTestWithPipelineStages(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(stages),
        makeRankConfigForRunnerCount(2));

    const PrefixLookupResult hit =
        pipeline->lookupPrefix({1, 2, 3, 4});
    ASSERT_TRUE(hit.has_terminal_logits);
    ASSERT_TRUE(pipeline->restorePrefixTerminalState(hit));
    EXPECT_EQ(shard0_ptr->terminal_restored_tokens(),
              std::vector<int>({4}));
    EXPECT_EQ(shard1_ptr->terminal_restored_tokens(),
              std::vector<int>({4}));
    EXPECT_EQ(final_stage_ptr->terminal_restored_tokens(),
              std::vector<int>({4}));
}

TEST_F(Test__RankOrchestrator, PrefixLookupChildMissClampsAllChildrenToZero)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4, /*terminal_logits=*/true));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/0,
                                                    /*terminal_logits=*/false,
                                                    /*supported=*/false));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixLookupResult hit = orchestrator->lookupPrefix({1, 2, 3, 4});
    EXPECT_FALSE(hit.supported);
    EXPECT_EQ(hit.cached_tokens, 0);
    EXPECT_EQ(runner1_ptr->prefix_lookup_call_count(), 1u);
}

/** @test Harvest retains only the selected terminal owner after a complete TP or PP restore. */
TEST_F(Test__RankOrchestrator, PrefixHarvestReleasesRestoredBlockChain)
{
    for (const bool pipeline : {false, true})
        for (const int blocks : {2, 17, 256})
        {
            std::vector<std::unique_ptr<IInferenceRunner>> children;
            std::vector<MockDeviceGraphOrchestrator *> observed;
            for (int participant = 0; participant < 2; ++participant)
            {
                auto child = std::make_unique<MockDeviceGraphOrchestrator>();
                child->set_prefix_lookup_result(makePrefixHit(blocks * 2, true, true, true));
                observed.push_back(child.get());
                children.push_back(std::move(child));
            }
            auto model = llaminar2::test::MockModelContext::createMinimal();
            auto orchestrator = pipeline
                ? RankOrchestrator::createForTestWithPipelineStages(
                    std::move(model), std::move(children), makeRankConfigForRunnerCount(2))
                : RankOrchestrator::createForTest(std::move(model), std::move(children),
                    makeTPContextForRunnerCount(2), makeRankConfigForRunnerCount(2));
            const std::vector<int32_t> tokens(blocks * 2, 1);
            const auto admission = orchestrator->lookupPrefix(tokens);
            ASSERT_TRUE(orchestrator->populatePrefix(admission));
            const auto schedule = PrefixHarvestSchedule::forPrefill(admission, blocks * 2, blocks * 2);
            ASSERT_TRUE(orchestrator->preparePrefixHarvest(admission, tokens, schedule));
            for (const auto *child : observed)
            {
                EXPECT_EQ(child->populated_prefix_tokens(), std::vector<int>({blocks * 2}));
                EXPECT_EQ(child->prepared_prefix_block_count(), 1u);
            }
            EXPECT_TRUE(orchestrator->restorePrefixTerminalState(admission));
        }
}

TEST_F(Test__RankOrchestrator, PrefixTerminalRestoreRunsOnAllChildrenAtCommonLength)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4, /*terminal_logits=*/true));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4, /*terminal_logits=*/true));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixLookupResult hit = orchestrator->lookupPrefix({1, 2, 3, 4});
    ASSERT_TRUE(hit.has_terminal_logits);
    ASSERT_TRUE(orchestrator->restorePrefixTerminalState(hit));

    EXPECT_EQ(runner0_ptr->terminal_restored_tokens(), std::vector<int>({4}));
    EXPECT_EQ(runner1_ptr->terminal_restored_tokens(), std::vector<int>({4}));
}

/**
 * @brief PP restore retains device-owned GPU logits and refreshes the CPU mirror.
 *
 * Only host-owning inference needs a rank-level copy of the terminal row.
 * CUDA and ROCm are typed mock identities here, not initialized devices.
 */
TEST_F(Test__RankOrchestrator, PrefixTerminalRestoreHonorsPipelineLogitsOwnership)
{
    /** @brief Observe host reads without allocating or invoking a GPU backend. */
    class ObservedTerminalRunner final : public MockDeviceGraphOrchestrator
    {
    public:
        /** @brief Construct the ordinary device-free participant with four logits. */
        ObservedTerminalRunner() : MockDeviceGraphOrchestrator([] {
            Config config;
            config.vocab_size = 4;
            return config;
        }()) {}

        /** @return Host logits, recording whether the parent requested a mirror. */
        const float *logits() const override
        {
            ++host_reads;
            return MockDeviceGraphOrchestrator::logits();
        }
        mutable int host_reads = 0; ///< Observation only, never runtime authority.
    };

    for (const DeviceId device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        SCOPED_TRACE(device.toString());
        auto first = std::make_unique<MockDeviceGraphOrchestrator>();
        first->set_prefix_lookup_result(makePrefixHit(
            4, false, true, false, false, false, false));
        auto terminal = std::make_unique<ObservedTerminalRunner>();
        auto *observed = terminal.get();
        terminal->set_primary_device_id(device);
        terminal->set_mock_logits({1.0f, 2.0f, 3.0f, 4.0f});
        terminal->set_prefix_lookup_result(makePrefixHit(
            4, true, true, false, false, true, false));
        std::vector<std::unique_ptr<IInferenceRunner>> stages;
        stages.push_back(std::move(first));
        stages.push_back(std::move(terminal));
        auto pipeline = RankOrchestrator::createForTestWithPipelineStages(
            llaminar2::test::MockModelContextBuilder()
                .usePreset(llaminar2::test::ModelPreset::MINIMAL)
                .setVocabSize(4).build(),
            std::move(stages), makeRankConfigForRunnerCount(2));
        pipeline->setSkipLogitsGatherPrefill(device.is_gpu());
        pipeline->setSkipLogitsGatherDecode(device.is_gpu());
        const auto hit = pipeline->lookupPrefix({1, 2, 3, 4});
        ASSERT_TRUE(hit.has_terminal_logits);
        ASSERT_TRUE(pipeline->restorePrefixTerminalState(hit));
        EXPECT_EQ(observed->host_reads, device.is_gpu() ? 0 : 1);
        EXPECT_EQ(observed->terminal_restored_tokens(), std::vector<int>({4}));
        if (device.is_cpu())
        {
            const float *logits = pipeline->logits();
            ASSERT_NE(logits, nullptr);
            EXPECT_THAT(std::vector<float>(logits, logits + 4),
                        ::testing::ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
        }
    }
}

/**
 * @brief A CPU TP prefix restore cannot expose the previous request's logits.
 *
 * Children restore column-parallel rows; the rank must refresh its separate
 * CPU sampling aggregate in the same transaction before it can be sampled.
 */
TEST_F(Test__RankOrchestrator, PrefixTerminalRestoreRefreshesCPUTPLogitsAggregate)
{
    MockDeviceGraphOrchestrator::Config child_config;
    child_config.vocab_size = 4;

    auto runner0 =
        std::make_unique<MockDeviceGraphOrchestrator>(child_config);
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_mock_logits_local(
        /*local_vocab=*/2,
        {10.0f, 11.0f});
    runner0_ptr->set_prefix_lookup_result(
        makePrefixHit(/*cached_tokens=*/4, /*terminal_logits=*/true));

    auto runner1 =
        std::make_unique<MockDeviceGraphOrchestrator>(child_config);
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_mock_logits_local(
        /*local_vocab=*/2,
        {12.0f, 13.0f});
    runner1_ptr->set_prefix_lookup_result(
        makePrefixHit(/*cached_tokens=*/4, /*terminal_logits=*/true));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContextBuilder()
                         .usePreset(llaminar2::test::ModelPreset::MINIMAL)
                         .setVocabSize(4)
                         .build();
    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    int32_t token = 1;
    ASSERT_TRUE(orchestrator->forward(&token, 1));
    const float *stale_aggregate = orchestrator->logits();
    ASSERT_NE(stale_aggregate, nullptr);
    EXPECT_THAT(
        std::vector<float>(stale_aggregate, stale_aggregate + 4),
        ::testing::ElementsAre(10.0f, 11.0f, 12.0f, 13.0f));

    /*
     * Model the child terminal-state import by replacing each local shard
     * before RankOrchestrator completes the aggregate restore transaction.
     */
    runner0_ptr->set_mock_logits_local(
        /*local_vocab=*/2,
        {20.0f, 21.0f});
    runner1_ptr->set_mock_logits_local(
        /*local_vocab=*/2,
        {22.0f, 23.0f});

    const PrefixLookupResult hit = orchestrator->lookupPrefix({1, 2, 3, 4});
    ASSERT_TRUE(hit.has_terminal_logits);
    ASSERT_TRUE(orchestrator->restorePrefixTerminalState(hit));

    const float *restored_aggregate = orchestrator->logits();
    ASSERT_NE(restored_aggregate, nullptr);
    EXPECT_THAT(
        std::vector<float>(restored_aggregate, restored_aggregate + 4),
        ::testing::ElementsAre(20.0f, 21.0f, 22.0f, 23.0f));
}

TEST_F(Test__RankOrchestrator, PrefixTerminalRestoreSurvivesLiveCacheClearAfterLookup)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4,
                                                        /*terminal_logits=*/true,
                                                        /*supported=*/true,
                                                        /*include_blocks=*/true));
    runner0_ptr->set_prefix_terminal_restore_requires_blocks(true);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4,
                                                        /*terminal_logits=*/true,
                                                        /*supported=*/true,
                                                        /*include_blocks=*/true));
    runner1_ptr->set_prefix_terminal_restore_requires_blocks(true);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixLookupResult hit = orchestrator->lookupPrefix({1, 2, 3, 4});
    ASSERT_TRUE(hit.has_terminal_logits);

    orchestrator->clear_cache();
    ASSERT_TRUE(orchestrator->restorePrefixTerminalState(hit))
        << "OrchestrationRunner clears live KV between lookup and restore; "
           "RankOrchestrator must keep pending child prefix handles for that request.";

    EXPECT_EQ(runner0_ptr->clear_cache_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->clear_cache_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->terminal_restored_tokens(), std::vector<int>({4}));
    EXPECT_EQ(runner1_ptr->terminal_restored_tokens(), std::vector<int>({4}));
}

TEST_F(Test__RankOrchestrator, PrefixLookupCarriesRepresentativeMTPBlocksForSummaries)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4,
                                                    /*terminal_logits=*/true,
                                                    /*supported=*/true,
                                                    /*include_blocks=*/true,
                                                    /*include_mtp_state=*/true));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner1->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4,
                                                    /*terminal_logits=*/true,
                                                    /*supported=*/true,
                                                    /*include_blocks=*/true,
                                                    /*include_mtp_state=*/true));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixLookupResult hit = orchestrator->lookupPrefix({1, 2, 3, 4});
    ASSERT_TRUE(hit.supported);
    ASSERT_EQ(hit.cached_tokens, 4);
    ASSERT_EQ(hit.blocks.size(), 2u);
    EXPECT_NE(hit.blocks.front().mtp_payload, nullptr);
}

TEST_F(Test__RankOrchestrator, PrefixTerminalRestoreSkipsWhenAggregateTerminalUnavailable)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4, /*terminal_logits=*/true));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4, /*terminal_logits=*/false));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixLookupResult hit = orchestrator->lookupPrefix({1, 2, 3, 4});
    ASSERT_FALSE(hit.has_terminal_logits);
    EXPECT_FALSE(orchestrator->restorePrefixTerminalState(hit));
    EXPECT_EQ(runner0_ptr->prefix_terminal_restore_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->prefix_terminal_restore_call_count(), 0u);
}

TEST_F(Test__RankOrchestrator, PrefixPopulateFailureClearsAllChildren)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4, /*terminal_logits=*/true));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/4, /*terminal_logits=*/true));
    runner1_ptr->set_prefix_populate_ok(false);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixLookupResult hit = orchestrator->lookupPrefix({1, 2, 3, 4});
    ASSERT_FALSE(orchestrator->populatePrefix(hit));

    EXPECT_EQ(runner0_ptr->populated_prefix_tokens(), std::vector<int>({4}));
    EXPECT_EQ(runner1_ptr->populated_prefix_tokens(), std::vector<int>({4}));
    EXPECT_EQ(runner0_ptr->clear_cache_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->clear_cache_call_count(), 1u);
}

TEST_F(Test__RankOrchestrator, PrefixLookupPipelineStageMissClampsWholePipeline)
{
    auto stage0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage0_ptr = stage0.get();
    stage0_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/6, /*terminal_logits=*/true));

    auto stage1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage1_ptr = stage1.get();
    stage1_ptr->set_prefix_lookup_result(makePrefixHit(/*cached_tokens=*/2, /*terminal_logits=*/false));

    std::vector<std::unique_ptr<IInferenceRunner>> stages;
    stages.push_back(std::move(stage0));
    stages.push_back(std::move(stage1));

    auto orchestrator = RankOrchestrator::createForTestWithPipelineStages(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(stages),
        makeRankConfigForRunnerCount(2));

    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6};
    PrefixLookupResult hit = orchestrator->lookupPrefix(prompt);

    EXPECT_TRUE(hit.cache_enabled);
    EXPECT_TRUE(hit.supported);
    EXPECT_EQ(hit.cached_tokens, 2);
    EXPECT_FALSE(hit.has_terminal_logits)
        << "Pipeline terminal state is usable only when every stage has it";
    EXPECT_EQ(stage0_ptr->prefix_lookup_tokens(), prompt);
    EXPECT_EQ(stage1_ptr->prefix_lookup_tokens(), prompt);

    ASSERT_TRUE(orchestrator->populatePrefix(hit));
    EXPECT_EQ(stage0_ptr->populated_prefix_tokens(), std::vector<int>({2}));
    EXPECT_EQ(stage1_ptr->populated_prefix_tokens(), std::vector<int>({2}));
}

/** @test A stable leader cannot conceal drift in another TP member before graph setup. */
TEST_F(Test__RankOrchestrator, PipelinePreparationAuthenticatesEveryTPMember)
{
    /** @brief Setup witness; no device work is permitted after membership changes. */
    class Participant final : public MockDeviceGraphOrchestrator
    {
    public:
        /** @brief Record whether invalid membership reached a child materializer. */
        bool materializeServingGraphFamilyWithoutLaunch(
            const ServingGraphFamilyMaterializationPlan &plan) override
        {
            ++calls;
            return plan.valid();
        }
        int calls = 0;
    };
    std::vector<std::unique_ptr<IInferenceRunner>> members;
    std::vector<Participant *> observed;
    for (int index = 0; index < 2; ++index)
    {
        auto member = std::make_unique<Participant>();
        observed.push_back(member.get());
        members.push_back(std::move(member));
    }
    auto domain = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(), std::move(members),
        makeTPContextForRunnerCount(2), makeRankConfigForRunnerCount(2));
    std::vector<std::unique_ptr<IInferenceRunner>> stages;
    stages.push_back(std::move(domain));
    stages.push_back(std::make_unique<MockDeviceGraphOrchestrator>());
    auto pipeline = RankOrchestrator::createForTestWithPipelineStages(
        llaminar2::test::MockModelContext::createMinimal(), std::move(stages),
        makeRankConfigForRunnerCount(2));

    // The frozen domain still has its original CPU leader. Replacing only its
    // second execution identity must fail before visiting either materializer.
    observed[1]->set_primary_device_id(DeviceId::rocm(7));
    EXPECT_FALSE(pipeline->materializeServingGraphFamilyWithoutLaunch({
        .prefill_bucket_rows = {32},
        .main_decode_graph = ServingMainDecodeGraphKind::HistoryBearingSerial}));
    EXPECT_EQ(observed[0]->calls, 0);
    EXPECT_EQ(observed[1]->calls, 0);
    observed[1]->set_primary_device_id(DeviceId::cpu());
}

/** @test Every CPU PP stage receives its exact ingress before workspace declaration. */
TEST_F(Test__RankOrchestrator, PipelinePreparationBindsAndSealsHostStages)
{
    /** @brief Passive setup witness with a stable participant-owned hidden bank. */
    class Participant final : public MockDeviceGraphOrchestrator
    {
    public:
        /** @return The bank borrowed by the next pipeline stage. */
        TensorBase *getHiddenState() override { return hidden.get(); }
        /** @brief Observe the real composer's input binding without executing inference. */
        bool materializeServingGraphFamilyWithoutLaunch(
            const ServingGraphFamilyMaterializationPlan &plan) override
        {
            ++calls;
            ingress = plan.pipeline_hidden_input;
            return plan.valid();
        }
        std::shared_ptr<TensorBase> hidden =
            llaminar2::test::TestTensorFactory::createFP32({32, 32});
        TensorBase *ingress = nullptr;
        int calls = 0;
    };
    std::vector<std::unique_ptr<IInferenceRunner>> stages;
    std::vector<Participant *> participants;
    for (int i = 0; i < 3; ++i)
    {
        auto stage = std::make_unique<Participant>();
        participants.push_back(stage.get());
        stages.push_back(std::move(stage));
    }
    auto pipeline = RankOrchestrator::createForTestWithPipelineStages(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(stages), makeRankConfigForRunnerCount(3));
    ASSERT_TRUE(pipeline->materializeServingGraphFamilyWithoutLaunch({
        .prefill_bucket_rows = {32},
        .main_decode_graph = ServingMainDecodeGraphKind::HistoryBearingSerial}));
    for (size_t i = 0; i < participants.size(); ++i)
    {
        EXPECT_EQ(participants[i]->calls, 1);
        EXPECT_EQ(participants[i]->ingress,
            i == 0 ? nullptr : participants[i - 1]->hidden.get());
    }
}

TEST_F(Test__RankOrchestrator, LocalPPSidecarMethodsDelegateOnlyToFinalStage)
{
    auto stage0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage0_ptr = stage0.get();
    stage0_ptr->set_forward_mtp_ok(false);
    stage0_ptr->set_mock_mtp_logits({10.0f, 0.0f, 0.0f});

    auto stage1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage1_ptr = stage1.get();
    stage1_ptr->set_vocab_size(3);
    stage1_ptr->set_mock_mtp_logits({0.0f, 1.0f, 9.0f});
    stage1_ptr->set_supports_chained_mtp_drafts(true);

    std::vector<std::unique_ptr<IInferenceRunner>> stages;
    stages.push_back(std::move(stage0));
    stages.push_back(std::move(stage1));

    auto orchestrator = RankOrchestrator::createForTestWithPipelineStages(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(stages),
        makeRankConfigForRunnerCount(2));

    /*
     * LocalPP MTP does not treat stages as TP participants.  The normal
     * verifier still runs through forwardPP(), but sidecar-only operations are
     * owned by the pipeline tail because that is where terminal hidden, final
     * norm, LM head, and MTP logits live.
     */
    EXPECT_TRUE(orchestrator->mtpDecodeUnsupportedReason().empty());
    EXPECT_TRUE(orchestrator->forwardMTP(42));
    EXPECT_EQ(stage0_ptr->forward_mtp_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->forward_mtp_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->last_mtp_condition_token(), 42);

    EXPECT_TRUE(orchestrator->supportsChainedMTPDrafts());
    EXPECT_TRUE(orchestrator->forwardMTPFromLastDraft(77, 13));
    EXPECT_EQ(stage0_ptr->forward_mtp_from_last_draft_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->forward_mtp_from_last_draft_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->last_chained_mtp_condition_token(), 77);
    EXPECT_EQ(stage1_ptr->last_chained_mtp_position_id(), 13);

    ASSERT_NE(orchestrator->mtpLogits(), nullptr);
    EXPECT_FLOAT_EQ(orchestrator->mtpLogits()[2], 9.0f);
    EXPECT_EQ(orchestrator->sampleGreedyFromMTPLogitsOnDevice(), 2);
    EXPECT_EQ(stage0_ptr->sample_mtp_logits_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->sample_mtp_logits_call_count(), 1u);

    const int32_t accepted_tokens[] = {5, 6};
    EXPECT_TRUE(orchestrator->commitMTPShiftedRowsFromPartialForward(
        accepted_tokens,
        2,
        1,
        2,
        /*allow_speculative_discard=*/true,
        /*position_offset_override=*/99));
    EXPECT_EQ(stage0_ptr->commit_mtp_shifted_rows_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->commit_mtp_shifted_rows_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->last_commit_mtp_already_appended(), 1);
    EXPECT_EQ(stage1_ptr->last_commit_mtp_main_forward_token_count(), 2);
    EXPECT_TRUE(stage1_ptr->last_commit_mtp_allow_speculative_discard());
    EXPECT_EQ(stage1_ptr->last_commit_mtp_position_offset_override(), 99);
    EXPECT_EQ(stage1_ptr->last_commit_mtp_tokens(),
              std::vector<int32_t>({5, 6}));

    EXPECT_FALSE(orchestrator->supportsMTPSpecStatePublication())
        << "PP all-position publication must remain disabled until every "
           "stage can publish its own accepted verifier row state.";
}

TEST_F(Test__RankOrchestrator, LocalPPCheckpointTerminalHiddenDelegatesOnlyToFinalStage)
{
    auto stage0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage0_ptr = stage0.get();
    stage0_ptr->set_ensure_mtp_checkpoint_terminal_hidden_ok(false);

    auto stage1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage1_ptr = stage1.get();
    stage1_ptr->set_ensure_mtp_checkpoint_terminal_hidden_ok(true);

    std::vector<std::unique_ptr<IInferenceRunner>> stages;
    stages.push_back(std::move(stage0));
    stages.push_back(std::move(stage1));

    auto orchestrator = RankOrchestrator::createForTestWithPipelineStages(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(stages),
        makeRankConfigForRunnerCount(2));

    /*
     * ensureMTPCheckpointTerminalHidden() materializes the stable terminal row
     * used by MTP sidecar replay.  In LocalPP that row exists only on the final
     * pipeline stage.  Earlier stages still checkpoint their KV/GDN state through
     * captureLivePrefixState(), but they must not row-select from activation
     * tensors that have already been handed to the next stage.
     */
    EXPECT_TRUE(orchestrator->ensureMTPCheckpointTerminalHidden());
    EXPECT_EQ(stage0_ptr->ensure_mtp_checkpoint_terminal_hidden_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->ensure_mtp_checkpoint_terminal_hidden_call_count(), 1u);
}

/**
 * @brief LocalTP fans out logical verifier-base terminal-hidden repairs.
 *
 * Grouped LocalTP MTP publication may synthesize a logical verifier-base
 * checkpoint when every participant advertises that token-count checkpoints
 * are sufficient.  That shared logical checkpoint still has to reach every TP
 * participant so each shard appends its own shifted MTP row from the same
 * serial-decode boundary.  This is the focused regression for a bug where the
 * rank worker path accepted only aggregate participant snapshots and skipped
 * valid logical checkpoints before child runners could commit the repair.
 */
TEST_F(Test__RankOrchestrator,
       LocalTPCheckpointTerminalHiddenFansOutSharedLogicalCheckpoint)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixStateSnapshot checkpoint;
    checkpoint.valid = true;
    checkpoint.logical_checkpoint = true;
    checkpoint.provenance = PrefixStateProvenance::LogicalCheckpoint;
    checkpoint.cached_tokens = 5;
    checkpoint.mtp_cached_tokens = {4};

    EXPECT_TRUE(orchestrator->commitMTPShiftedRowFromCheckpointTerminalHidden(
        checkpoint,
        /*token=*/123,
        /*already_appended_tokens=*/0,
        /*allow_speculative_discard=*/true,
        /*position_offset_override=*/5));

    for (MockDeviceGraphOrchestrator *child : {runner0_ptr, runner1_ptr})
    {
        EXPECT_EQ(child->commit_mtp_checkpoint_terminal_hidden_call_count(), 1u);
        EXPECT_EQ(child->commit_mtp_shifted_rows_call_count(), 0u)
            << "The checkpoint-terminal-hidden repair is a distinct grouped "
               "publication operation, not a partial-forward row replay.";
        EXPECT_TRUE(child->last_commit_mtp_checkpoint_valid());
        EXPECT_TRUE(child->last_commit_mtp_checkpoint_logical());
        EXPECT_EQ(child->last_commit_mtp_checkpoint_provenance(),
                  PrefixStateProvenance::LogicalCheckpoint);
        EXPECT_EQ(child->last_commit_mtp_checkpoint_cached_tokens(), 5);
        EXPECT_EQ(child->last_commit_mtp_tokens(),
                  std::vector<int32_t>({123}));
        EXPECT_TRUE(child->last_commit_mtp_allow_speculative_discard());
        EXPECT_EQ(child->last_commit_mtp_position_offset_override(), 5);
    }
}

TEST_F(Test__RankOrchestrator, LocalPPAllPositionPublicationRunsOnEveryStage)
{
    auto stage0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage0_ptr = stage0.get();
    stage0_ptr->set_supports_mtp_spec_state_publication(true);

    auto stage1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage1_ptr = stage1.get();
    stage1_ptr->set_supports_mtp_spec_state_publication(true);
    stage1_ptr->set_mock_all_position_logits({1.0f, 3.0f, 2.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> stages;
    stages.push_back(std::move(stage0));
    stages.push_back(std::move(stage1));

    auto orchestrator = RankOrchestrator::createForTestWithPipelineStages(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(stages),
        makeRankConfigForRunnerCount(2));

    EXPECT_TRUE(orchestrator->supportsMTPSpecStatePublication());
    EXPECT_TRUE(orchestrator->setComputeAllPositionLogits(true));
    EXPECT_TRUE(orchestrator->setComputeRowIndexedAllPositionLogits(true, 2));

    MTPSpecDecodeVerifierInputPlan verifier_plan;
    verifier_plan.ok = true;
    verifier_plan.compact_logit_row_count = 2;
    verifier_plan.verifier_logit_rows = {0, 1};
    EXPECT_TRUE(orchestrator->setMTPSpecVerifierInputPlan(verifier_plan));
    orchestrator->clearMTPSpecVerifierInputPlan();

    EXPECT_EQ(stage0_ptr->set_all_position_logits_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->set_all_position_logits_call_count(), 1u);
    EXPECT_EQ(stage0_ptr->set_row_indexed_all_position_logits_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->set_row_indexed_all_position_logits_call_count(), 1u);
    EXPECT_TRUE(stage0_ptr->compute_row_indexed_all_position_logits());
    EXPECT_TRUE(stage1_ptr->compute_row_indexed_all_position_logits());
    EXPECT_EQ(stage0_ptr->row_indexed_all_position_logit_rows(), 2);
    EXPECT_EQ(stage1_ptr->row_indexed_all_position_logit_rows(), 2);
    EXPECT_EQ(stage0_ptr->set_mtp_spec_verifier_input_plan_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->set_mtp_spec_verifier_input_plan_call_count(), 1u);
    EXPECT_EQ(stage0_ptr->clear_mtp_spec_verifier_input_plan_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->clear_mtp_spec_verifier_input_plan_call_count(), 1u);

    std::string error;
    EXPECT_TRUE(orchestrator->publishAcceptedMTPSpecState(
        makeMTPSpecPublicationPlan(/*accepted_count=*/2),
        &error))
        << error;
    EXPECT_EQ(stage0_ptr->publish_mtp_spec_state_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->publish_mtp_spec_state_call_count(), 1u);
    EXPECT_EQ(stage0_ptr->last_mtp_spec_state_plan().accepted_count, 2);
    EXPECT_EQ(stage1_ptr->last_mtp_spec_state_plan().accepted_count, 2);
    EXPECT_FALSE(stage0_ptr->last_mtp_spec_state_plan().publish_mtp_shifted_kv);
    EXPECT_TRUE(stage1_ptr->last_mtp_spec_state_plan().publish_mtp_shifted_kv);
    ASSERT_NE(orchestrator->getAllPositionLogits(), nullptr);
    EXPECT_FLOAT_EQ(orchestrator->getAllPositionLogits()[1], 3.0f);
}

TEST_F(Test__RankOrchestrator, LocalPPBatchPublicationRunsOnEveryStageWithFinalShiftedKV)
{
    auto stage0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage0_ptr = stage0.get();
    stage0_ptr->set_supports_mtp_spec_state_publication(true);

    auto stage1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage1_ptr = stage1.get();
    stage1_ptr->set_supports_mtp_spec_state_publication(true);

    std::vector<std::unique_ptr<IInferenceRunner>> stages;
    stages.push_back(std::move(stage0));
    stages.push_back(std::move(stage1));

    auto orchestrator = RankOrchestrator::createForTestWithPipelineStages(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(stages),
        makeRankConfigForRunnerCount(2));

    MTPSpecStepPlanBatch batch = makeMTPSpecPublicationBatch();
    std::string error;
    EXPECT_TRUE(orchestrator->publishAcceptedMTPSpecStateBatch(batch, &error))
        << error;

    ASSERT_THAT(stage0_ptr->last_mtp_spec_state_batch().steps, ::testing::SizeIs(2));
    ASSERT_THAT(stage1_ptr->last_mtp_spec_state_batch().steps, ::testing::SizeIs(2));
    EXPECT_EQ(stage0_ptr->publish_mtp_spec_state_batch_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->publish_mtp_spec_state_batch_call_count(), 1u);

    /*
     * Pipeline stages all publish their local verifier-captured state, but
     * only the final stage owns the shifted MTP sidecar KV cache.
     */
    EXPECT_FALSE(stage0_ptr->last_mtp_spec_state_batch().steps[0].publish_mtp_shifted_kv);
    EXPECT_FALSE(stage0_ptr->last_mtp_spec_state_batch().steps[1].publish_mtp_shifted_kv);
    EXPECT_TRUE(stage1_ptr->last_mtp_spec_state_batch().steps[0].publish_mtp_shifted_kv);
    EXPECT_TRUE(stage1_ptr->last_mtp_spec_state_batch().steps[1].publish_mtp_shifted_kv);
}

TEST_F(Test__RankOrchestrator, LocalPPStochasticDeviceHooksDelegateOnlyToFinalStage)
{
    auto stage0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage0_ptr = stage0.get();
    stage0_ptr->set_primary_device_id(DeviceId::rocm(0));

    auto stage1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *stage1_ptr = stage1.get();
    stage1_ptr->set_primary_device_id(DeviceId::rocm(1));
    stage1_ptr->set_supports_device_stochastic_mtp_verification(true);
    stage1_ptr->set_supports_mtp_sidecar_preserves_main_state(true);
    stage1_ptr->set_stochastic_sample_token(23);

    std::vector<std::unique_ptr<IInferenceRunner>> stages;
    stages.push_back(std::move(stage0));
    stages.push_back(std::move(stage1));

    auto orchestrator = RankOrchestrator::createForTestWithPipelineStages(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(stages),
        makeRankConfigForRunnerCount(2));

    EXPECT_EQ(orchestrator->primaryDeviceId(), DeviceId::rocm(1))
        << "LocalPP MTP device policy follows the logits-owning final stage";
    EXPECT_TRUE(orchestrator->supportsDeviceStochasticMTPVerification());
    EXPECT_TRUE(orchestrator->supportsMTPSidecarPreservesMainState());
    EXPECT_FALSE(orchestrator->supportsMTPSidecarLogitsStreamHandoff())
        << "PP device-token handoff remains gated until token slots have an "
           "explicit pipeline-head ownership contract";
    EXPECT_FALSE(orchestrator->supportsMTPDeviceDraftTokenInput());

    const void *host_first_tokens =
        orchestrator->prepareMTPVerifierInputTokensOnDevice(
            /*first_token=*/11,
            /*first_draft_slot=*/2,
            /*draft_token_count=*/3,
            /*total_verifier_input_tokens=*/4);
    ASSERT_NE(host_first_tokens, nullptr);
    EXPECT_EQ(stage0_ptr->prepare_mtp_verifier_input_tokens_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->prepare_mtp_verifier_input_tokens_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->last_verifier_first_token(), 11);
    EXPECT_EQ(stage1_ptr->last_verifier_first_draft_slot(), 2);
    EXPECT_EQ(stage1_ptr->last_verifier_draft_token_count(), 3);
    EXPECT_EQ(stage1_ptr->last_verifier_total_input_tokens(), 4);

    const void *device_first_tokens =
        orchestrator->prepareMTPVerifierInputTokensOnDeviceFromDeviceFirstToken(
            /*first_target_sample_slot=*/1,
            /*first_draft_slot=*/0,
            /*draft_token_count=*/2,
            /*total_verifier_input_tokens=*/3);
    ASSERT_NE(device_first_tokens, nullptr);
    EXPECT_NE(device_first_tokens, host_first_tokens)
        << "The mock exposes separate stable buffers for host-first and "
           "device-first verifier token rows.";
    EXPECT_EQ(stage0_ptr->prepare_mtp_verifier_input_tokens_from_device_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->prepare_mtp_verifier_input_tokens_from_device_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->last_verifier_first_target_sample_slot(), 1);
    EXPECT_EQ(stage1_ptr->last_verifier_first_draft_slot(), 0);
    EXPECT_EQ(stage1_ptr->last_verifier_draft_token_count(), 2);
    EXPECT_EQ(stage1_ptr->last_verifier_total_input_tokens(), 3);

    const int32_t staged_drafts[] = {19, 23};
    EXPECT_TRUE(orchestrator->stageStochasticDraftTokensForDeviceVerification(
        staged_drafts,
        /*draft_token_count=*/2,
        /*first_draft_slot=*/1));
    EXPECT_EQ(stage0_ptr->stage_stochastic_draft_tokens_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->stage_stochastic_draft_tokens_call_count(), 1u);
    EXPECT_EQ(stage1_ptr->last_staged_first_draft_slot(), 1);
    EXPECT_THAT(
        stage1_ptr->last_staged_draft_tokens(),
        ::testing::ElementsAre(19, 23));

    std::vector<LogitPenalty> penalties;
    penalties.push_back(LogitPenalty{7, -1.0f});
    EXPECT_TRUE(orchestrator->applyPenaltiesToAllPositionLogitsOnDeviceRow(
        /*row=*/1,
        penalties,
        /*vocab_size=*/32));
    EXPECT_EQ(stage0_ptr->apply_penalties_to_all_position_row_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->apply_penalties_to_all_position_row_call_count(), 1u);

    SamplingParams params;
    params.temperature = 0.7f;
    params.top_k = 8;
    EXPECT_TRUE(orchestrator->buildStochasticProcessedLogitRowsOnDevice(
        DeviceLogitsSource::AllPosition,
        /*first_row=*/0,
        DeviceDistributionBuffer::Target,
        /*first_slot=*/0,
        /*row_count=*/2,
        params,
        /*vocab_size=*/32));
    EXPECT_EQ(stage0_ptr->build_stochastic_processed_rows_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->build_stochastic_processed_rows_call_count(), 1u);

    EXPECT_EQ(orchestrator->sampleStochasticDraftProposalOnDevice(
                  DeviceLogitsSource::MTP,
                  /*row=*/0,
                  /*slot=*/1,
                  params,
                  /*vocab_size=*/32,
                  /*threshold=*/0.25f),
              23);
    EXPECT_EQ(stage0_ptr->sample_stochastic_draft_proposal_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->sample_stochastic_draft_proposal_call_count(), 1u);

    DeviceSpeculativeVerifyBatchOutcome outcome;
    EXPECT_TRUE(orchestrator->verifyStochasticDistributionsBatchOutcomeOnDevice(
        /*first_target_slot=*/0,
        /*first_draft_slot=*/0,
        /*draft_tokens=*/nullptr,
        /*accept_thresholds=*/nullptr,
        /*residual_thresholds=*/nullptr,
        /*row_count=*/2,
        /*first_token=*/11,
        /*stop_tokens=*/nullptr,
        /*stop_token_count=*/0,
        /*bonus_target_slot=*/2,
        /*bonus_threshold=*/0.5f,
        &outcome,
        /*inverse_sample_seed=*/123,
        /*inverse_sample_first_logical_position=*/9,
        /*use_vllm_probability_rejection=*/true));
    EXPECT_EQ(stage0_ptr->verify_stochastic_batch_outcome_call_count(), 0u);
    EXPECT_EQ(stage1_ptr->verify_stochastic_batch_outcome_call_count(), 1u);
    EXPECT_TRUE(stage1_ptr->last_use_vllm_probability_rejection());
    EXPECT_EQ(stage1_ptr->last_stochastic_row_count(), 2);
}

TEST_F(Test__RankOrchestrator, ForwardMTPRunsOnEveryLocalTPChild)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_TRUE(orchestrator->forwardMTP(42));
    EXPECT_EQ(runner0_ptr->forward_mtp_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->forward_mtp_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_mtp_condition_token(), 42);
    EXPECT_EQ(runner1_ptr->last_mtp_condition_token(), 42);
}

TEST_F(Test__RankOrchestrator, LocalTPSidecarStateReuseRequiresEveryChildSupport)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_supports_mtp_sidecar_preserves_main_state(true);
    runner0_ptr->set_supports_mtp_shifted_row_reuse_from_sidecar(true);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_supports_mtp_sidecar_preserves_main_state(true);
    runner1_ptr->set_supports_mtp_shifted_row_reuse_from_sidecar(true);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_TRUE(orchestrator->supportsMTPSidecarPreservesMainState())
        << "LocalTP sidecar preservation is a domain-wide all-child capability.";
    EXPECT_TRUE(orchestrator->supportsMTPShiftedRowReuseFromSidecar())
        << "Dense LocalTP may reuse the first shifted row only when every shard can.";

    runner1_ptr->set_supports_mtp_sidecar_preserves_main_state(false);
    EXPECT_FALSE(orchestrator->supportsMTPSidecarPreservesMainState());
    EXPECT_TRUE(orchestrator->supportsMTPShiftedRowReuseFromSidecar())
        << "The reuse predicate is independent so tests can catch either "
           "capability drifting on a child runner.";

    runner1_ptr->set_supports_mtp_sidecar_preserves_main_state(true);
    runner0_ptr->set_supports_mtp_shifted_row_reuse_from_sidecar(false);
    EXPECT_TRUE(orchestrator->supportsMTPSidecarPreservesMainState());
    EXPECT_FALSE(orchestrator->supportsMTPShiftedRowReuseFromSidecar());
}

TEST_F(Test__RankOrchestrator, ForwardMTPEntersLocalTPChildrenConcurrently)
{
    auto rendezvous = std::make_shared<ForwardMTPRendezvous>(2);

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_forward_mtp_rendezvous(rendezvous);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_forward_mtp_rendezvous(rendezvous);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_TRUE(orchestrator->forwardMTP(99));
    EXPECT_EQ(rendezvous->arrivals.load(std::memory_order_acquire), 2);
    EXPECT_EQ(runner0_ptr->forward_mtp_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->forward_mtp_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_mtp_condition_token(), 99);
    EXPECT_EQ(runner1_ptr->last_mtp_condition_token(), 99);
}

TEST_F(Test__RankOrchestrator, ForwardMTPFailureStillAttemptsEveryLocalTPChild)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_forward_mtp_ok(false);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_FALSE(orchestrator->forwardMTP(7));
    EXPECT_EQ(runner0_ptr->forward_mtp_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->forward_mtp_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_mtp_condition_token(), 7);
    EXPECT_EQ(runner1_ptr->last_mtp_condition_token(), 7);
}

TEST_F(Test__RankOrchestrator, ChainedMTPRequiresEveryLocalTPChildSupport)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_supports_chained_mtp_drafts(true);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_FALSE(orchestrator->supportsChainedMTPDrafts());
    EXPECT_FALSE(orchestrator->forwardMTPFromLastDraft(55, 123));
    EXPECT_EQ(runner0_ptr->forward_mtp_from_last_draft_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->forward_mtp_from_last_draft_call_count(), 0u);
}

TEST_F(Test__RankOrchestrator, ChainedMTPRunsOnEveryLocalTPChild)
{
    auto rendezvous = std::make_shared<ChainedMTPRendezvous>(2);

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_supports_chained_mtp_drafts(true);
    runner0_ptr->set_chained_mtp_rendezvous(rendezvous);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_supports_chained_mtp_drafts(true);
    runner1_ptr->set_chained_mtp_rendezvous(rendezvous);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_TRUE(orchestrator->supportsChainedMTPDrafts());
    EXPECT_TRUE(orchestrator->forwardMTPFromLastDraft(56, 124));
    EXPECT_EQ(rendezvous->arrivals.load(std::memory_order_acquire), 2);
    EXPECT_EQ(runner0_ptr->forward_mtp_from_last_draft_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->forward_mtp_from_last_draft_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_chained_mtp_condition_token(), 56);
    EXPECT_EQ(runner1_ptr->last_chained_mtp_condition_token(), 56);
    EXPECT_EQ(runner0_ptr->last_chained_mtp_position_id(), 124);
    EXPECT_EQ(runner1_ptr->last_chained_mtp_position_id(), 124);
}

TEST_F(Test__RankOrchestrator, ChainedMTPFailureStillAttemptsEveryLocalTPChild)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_supports_chained_mtp_drafts(true);
    runner0_ptr->set_forward_mtp_from_last_draft_ok(false);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_supports_chained_mtp_drafts(true);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_FALSE(orchestrator->forwardMTPFromLastDraft(57, 125));
    EXPECT_EQ(runner0_ptr->forward_mtp_from_last_draft_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->forward_mtp_from_last_draft_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_chained_mtp_condition_token(), 57);
    EXPECT_EQ(runner1_ptr->last_chained_mtp_condition_token(), 57);
    EXPECT_EQ(runner0_ptr->last_chained_mtp_position_id(), 125);
    EXPECT_EQ(runner1_ptr->last_chained_mtp_position_id(), 125);
}

TEST_F(Test__RankOrchestrator, DeviceTargetShiftedCommitRunsOnEveryLocalTPChild)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0_ptr->set_supports_mtp_device_draft_token_input(true);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1_ptr->set_supports_mtp_device_draft_token_input(true);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_TRUE(orchestrator->commitMTPShiftedRowFromDeviceTargetSample(
        /*target_sample_slot=*/3,
        /*already_appended_tokens=*/1,
        /*allow_speculative_discard=*/true));

    EXPECT_EQ(runner0_ptr->commit_mtp_device_target_sample_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->commit_mtp_device_target_sample_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_commit_mtp_device_target_sample_slot(), 3);
    EXPECT_EQ(runner1_ptr->last_commit_mtp_device_target_sample_slot(), 3);
    EXPECT_EQ(runner0_ptr->last_commit_mtp_already_appended(), 1);
    EXPECT_EQ(runner1_ptr->last_commit_mtp_already_appended(), 1);
    EXPECT_TRUE(runner0_ptr->last_commit_mtp_allow_speculative_discard());
    EXPECT_TRUE(runner1_ptr->last_commit_mtp_allow_speculative_discard());
}

TEST_F(Test__RankOrchestrator, LocalTPAllPositionRowBatchSamplingConsumesVerifierStreamsOnce)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/3,
        {
            0.0f, 5.0f, 1.0f,
            1.0f, 2.0f, 3.0f,
        });

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/3,
        {
            2.0f, 3.0f, 4.0f,
            9.0f, 0.0f, 0.0f,
        });

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    std::array<int32_t, 2> sampled = {-1, -1};
    ASSERT_TRUE(orchestrator->sampleGreedyFromAllPositionLogitsOnDeviceRows(
        /*start_row=*/0,
        /*row_count=*/static_cast<int>(sampled.size()),
        sampled.data()));

    EXPECT_EQ(sampled[0], 1)
        << "row 0 should choose shard 0 local column 1";
    EXPECT_EQ(sampled[1], 3)
        << "row 1 should choose shard 1 local column 0 with shard offset";
    EXPECT_EQ(runner0_ptr->consume_all_position_logits_local_info_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->consume_all_position_logits_local_info_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->get_all_position_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->get_all_position_logits_local_info_call_count(), 0u);
}

TEST_F(Test__RankOrchestrator, LocalTPRequiresMirroredHeadBeforeAdvertisingResidentMTPOutcome)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0_ptr->set_supports_device_resident_mtp_spec_state_publication(true);
    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1_ptr->set_supports_device_resident_mtp_spec_state_publication(true);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_FALSE(orchestrator->supportsDeviceResidentMTPSpecStatePublication())
        << "GPU LocalTP must not advertise resident MTP publication until every "
           "child owns a mirrored full-vocab verifier head.";
    EXPECT_FALSE(orchestrator->supportsGreedyAllPositionBatchOutcomeOnDevice())
        << "The diagnostic rank compact reducer may still materialize response "
           "tokens, but it must not advertise GPU live-state publication.";
    EXPECT_FALSE(orchestrator->supportsDeviceStochasticMTPVerification())
        << "Stochastic GPU LocalTP must use child-resident mirrored outcomes, "
           "not rank-owned compact top-k summaries.";
}

TEST_F(Test__RankOrchestrator, LocalTPCompactGreedyVerifierOutcomeReducesShardedRows)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/3,
        {
            0.0f, 1.0f, 2.0f,
            0.0f, 1.0f, 12.0f,
        });

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/3,
        {
            0.0f, 10.0f, 1.0f,
            5.0f, 4.0f, 3.0f,
        });

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    const std::array<int32_t, 2> draft_tokens = {10, 4};
    DeviceSpeculativeVerifyBatchOutcome outcome;
    ASSERT_TRUE(orchestrator->verifyGreedyAllPositionBatchOutcomeOnDevice(
        draft_tokens.data(),
        static_cast<int>(draft_tokens.size()),
        /*stop_tokens=*/nullptr,
        /*stop_token_count=*/0,
        &outcome));

    EXPECT_TRUE(outcome.ok);
    EXPECT_EQ(outcome.output_token_count, 2);
    EXPECT_EQ(outcome.output_tokens[0], 10);
    EXPECT_EQ(outcome.output_tokens[1], 4)
        << "row 0 should accept the draft from shard 1";
    EXPECT_EQ(outcome.accepted_speculative_prefix, 1);
    EXPECT_EQ(outcome.target_verifier_state_commit_count, 2);
    EXPECT_EQ(outcome.ready_token, 2)
        << "row 1 bonus token should come from shard 0";
    EXPECT_EQ(outcome.rejected_verified_token, -1);
    EXPECT_TRUE(outcome.all_speculative_accepted);
    EXPECT_EQ(outcome.consumed_verifier_rows, 1);
    EXPECT_TRUE(outcome.sampled_terminal);
    EXPECT_EQ(runner0_ptr->consume_all_position_logits_local_info_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->consume_all_position_logits_local_info_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->verify_greedy_all_position_batch_outcome_call_count(), 0u)
        << "Rank-level LocalTP reducer must not delegate a sharded outcome to "
           "one child.";
    EXPECT_EQ(runner1_ptr->verify_greedy_all_position_batch_outcome_call_count(), 0u);
}

TEST_F(Test__RankOrchestrator, LocalTPCompactGreedyVerifierOutcomeRejectsCrossShardMismatch)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/3,
        {
            0.0f, 1.0f, 2.0f,
            0.0f, 1.0f, 12.0f,
        });

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner1->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/3,
        {
            9.0f, 3.0f, 1.0f,
            5.0f, 4.0f, 3.0f,
        });

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    const std::array<int32_t, 2> draft_tokens = {10, 4};
    DeviceSpeculativeVerifyBatchOutcome outcome;
    ASSERT_TRUE(orchestrator->verifyGreedyAllPositionBatchOutcomeOnDevice(
        draft_tokens.data(),
        static_cast<int>(draft_tokens.size()),
        /*stop_tokens=*/nullptr,
        /*stop_token_count=*/0,
        &outcome));

    EXPECT_TRUE(outcome.ok);
    EXPECT_EQ(outcome.output_token_count, 2);
    EXPECT_EQ(outcome.output_tokens[0], 10);
    EXPECT_EQ(outcome.output_tokens[1], 3)
        << "row 0 should reject with the shard-1 global argmax token";
    EXPECT_EQ(outcome.accepted_speculative_prefix, 0);
    EXPECT_EQ(outcome.target_verifier_state_commit_count, 1);
    EXPECT_EQ(outcome.ready_token, -1);
    EXPECT_EQ(outcome.rejected_verified_token, 3);
    EXPECT_FALSE(outcome.all_speculative_accepted);
    EXPECT_EQ(outcome.consumed_verifier_rows, 1);
    EXPECT_FALSE(outcome.sampled_terminal);
}

TEST_F(Test__RankOrchestrator,
       LocalTPMirroredGreedyOutcomeUsesGraphPublishedCommonResidentOutcome)
{
    auto rendezvous = std::make_shared<MTPPublicationRendezvous>(2);

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0_ptr->set_vocab_size(6);
    runner0_ptr->set_supports_device_resident_mtp_spec_state_publication(true);
    runner0_ptr->set_supports_mtp_sidecar_logits_stream_handoff(true);
    runner0_ptr->set_supports_mtp_device_draft_token_input(true);
    runner0_ptr->set_uses_mirrored_localtp_mtp_head_for_verifier(true);
    runner0_ptr->set_mock_device_position(64);
    runner0_ptr->set_mtp_publication_rendezvous(rendezvous);
    runner0_ptr->set_mock_all_position_logits(
        {
            0.0f, 1.0f, 2.0f, 3.0f, 9.0f, 4.0f,
            0.0f, 1.0f, 8.0f, 3.0f, 2.0f, 4.0f,
        });

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1_ptr->set_vocab_size(6);
    runner1_ptr->set_supports_device_resident_mtp_spec_state_publication(true);
    runner1_ptr->set_supports_mtp_sidecar_logits_stream_handoff(true);
    runner1_ptr->set_supports_mtp_device_draft_token_input(true);
    runner1_ptr->set_uses_mirrored_localtp_mtp_head_for_verifier(true);
    runner1_ptr->set_mock_device_position(64);
    runner1_ptr->set_mtp_publication_rendezvous(rendezvous);
    runner1_ptr->set_mock_all_position_logits(
        {
            0.0f, 1.0f, 2.0f, 3.0f, 9.0f, 4.0f,
            0.0f, 1.0f, 8.0f, 3.0f, 2.0f, 4.0f,
        });

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto tp_ctx = makeTPContextForRunnerCount(2);
    auto *tp_ctx_ptr = tp_ctx.get();
    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        std::move(tp_ctx),
        makeRankConfigForRunnerCount(2));

    ASSERT_TRUE(orchestrator->supportsGreedyAllPositionBatchOutcomeOnDevice());
    ASSERT_TRUE(orchestrator->supportsDeviceResidentMTPSpecStatePublication());
    ASSERT_TRUE(orchestrator->publishesFullVocabularyMTPLogits());

    const std::array<int32_t, 2> draft_tokens = {10, 4};
    DeviceSpeculativeOutcomeHandle handle;
    ASSERT_TRUE(orchestrator->verifyGreedyAllPositionBatchOutcomeOnDeviceResident(
        draft_tokens.data(),
        static_cast<int>(draft_tokens.size()),
        /*stop_tokens=*/nullptr,
        /*stop_token_count=*/0,
        &handle));
    ASSERT_TRUE(handle.valid());
    EXPECT_EQ(tp_ctx_ptr->collective_sideband_call_count(), 0u)
        << "The rank consumer must not enqueue a second compact-outcome "
           "collective after every child reports graph-owned publication.";
    EXPECT_EQ(tp_ctx_ptr->collective_sideband_broadcast_count(), 0u);

    DeviceSpeculativeVerifyBatchOutcome materialized;
    ASSERT_TRUE(orchestrator->copyDeviceSpeculativeOutcomesToHostForDiagnostics(
        handle,
        &materialized));
    EXPECT_TRUE(materialized.ok);
    EXPECT_EQ(materialized.output_token_count, 2);
    EXPECT_EQ(materialized.output_tokens[0], 10);
    EXPECT_EQ(materialized.output_tokens[1], 4);
    EXPECT_EQ(materialized.ready_token, 2);

    PrefixStateSnapshot checkpoint;
    checkpoint.valid = true;
    checkpoint.cached_tokens = 64;
    checkpoint.participant_snapshots.resize(2);
    for (PrefixStateSnapshot &participant : checkpoint.participant_snapshots)
    {
        participant.valid = true;
        participant.cached_tokens = 64;
        participant.provenance = PrefixStateProvenance::PayloadCheckpoint;
    }
    EXPECT_TRUE(orchestrator->commitMTPInitialShiftedRowFromDeviceOutcome(
        checkpoint,
        handle,
        /*request_index=*/0,
        /*allow_speculative_discard=*/true));
    EXPECT_EQ(runner0_ptr->commit_mtp_initial_device_outcome_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->commit_mtp_initial_device_outcome_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->commit_mtp_checkpoint_terminal_hidden_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->commit_mtp_checkpoint_terminal_hidden_call_count(), 0u);
    EXPECT_THAT(runner0_ptr->last_commit_mtp_tokens(),
                ::testing::ElementsAre(10));
    EXPECT_THAT(runner1_ptr->last_commit_mtp_tokens(),
                ::testing::ElementsAre(10));
    EXPECT_EQ(runner0_ptr->last_commit_mtp_checkpoint_cached_tokens(), 64);
    EXPECT_EQ(runner1_ptr->last_commit_mtp_checkpoint_cached_tokens(), 64);

    DeviceSpeculativePublicationRequest request;
    request.outcome = handle;
    request.max_state_commit_rows =
        materialized.target_verifier_state_commit_count;
    request.publish_mtp_shifted_kv = true;

    std::string error;
    EXPECT_TRUE(orchestrator->publishAcceptedMTPSpecStateBatchFromDeviceOutcome(
        request,
        &error))
        << error;

    EXPECT_EQ(rendezvous->arrivals.load(std::memory_order_acquire), 0);
    EXPECT_EQ(runner0_ptr->verify_greedy_all_position_batch_outcome_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->verify_greedy_all_position_batch_outcome_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->publish_device_resident_mtp_spec_state_batch_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->publish_device_resident_mtp_spec_state_batch_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->publish_mtp_spec_state_batch_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->publish_mtp_spec_state_batch_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->publish_grouped_decode_equivalent_mtp_spec_state_batch_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->publish_grouped_decode_equivalent_mtp_spec_state_batch_call_count(), 0u);

    DeviceResidentLogicalSequenceStateHandle resident_state =
        orchestrator->deviceResidentLogicalSequenceState();
    EXPECT_TRUE(resident_state.valid());
    int32_t observed_next_condition = kMTPSpecDecodeInvalidToken;
    EXPECT_TRUE(orchestrator->observeDeviceResidentNextConditionTokens(
        resident_state,
        /*request_count=*/1,
        &observed_next_condition));
    EXPECT_EQ(observed_next_condition, materialized.ready_token)
        << "The aggregate result boundary must observe the authoritative "
           "primary-child mailbox without dereferencing the rank marker.";
    EXPECT_TRUE(orchestrator->forwardMTPFromDeviceResidentLogicalStateForDeviceSampling(
        resident_state,
        /*request_index=*/0))
        << "Mirrored LocalTP publication should expose a rank-owned mailbox "
           "that fans the next first-sidecar prelaunch to child-resident "
           "logical-state handles before the host response bridge.";
    EXPECT_EQ(runner0_ptr->forward_mtp_from_resident_logical_state_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->forward_mtp_from_resident_logical_state_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_resident_logical_state_request_index(), 0);
    EXPECT_EQ(runner1_ptr->last_resident_logical_state_request_index(), 0);

    /*
     * Reproduce the prefix-restore lifetime that originally left a phantom rank
     * mailbox alive. Production child runners clear their logical mailbox when
     * populatePrefix() replaces live request state. The rank must invalidate its
     * aggregate before dispatching that replacement, and an already-issued rank
     * handle must no longer be accepted by a sidecar consumer afterward.
     */
    runner0_ptr->set_prefix_populate_invalidates_resident_logical_state(true);
    runner1_ptr->set_prefix_populate_invalidates_resident_logical_state(true);
    runner0_ptr->set_prefix_lookup_result(
        makePrefixHit(/*cached_tokens=*/4,
                      /*terminal_logits=*/true,
                      /*supported=*/true,
                      /*include_blocks=*/true));
    runner1_ptr->set_prefix_lookup_result(
        makePrefixHit(/*cached_tokens=*/4,
                      /*terminal_logits=*/true,
                      /*supported=*/true,
                      /*include_blocks=*/true));

    const std::vector<int32_t> restored_prompt = {1, 2, 3, 4};
    const PrefixLookupResult prefix_hit =
        orchestrator->lookupPrefix(restored_prompt);
    ASSERT_EQ(prefix_hit.cached_tokens, 4);
    ASSERT_TRUE(orchestrator->populatePrefix(prefix_hit));
    EXPECT_FALSE(orchestrator->deviceResidentLogicalSequenceState().valid())
        << "Prefix replacement must not expose child mailboxes adopted by the "
           "previous request.";
    EXPECT_FALSE(
        orchestrator->forwardMTPFromDeviceResidentLogicalStateForDeviceSampling(
            resident_state,
            /*request_index=*/0))
        << "A rank mailbox issued before prefix restore must fail closed after "
           "the aggregate epoch advances.";
    EXPECT_FALSE(orchestrator->observeDeviceResidentNextConditionTokens(
        resident_state,
        /*request_count=*/1,
        &observed_next_condition))
        << "The result boundary must reject an aggregate mailbox issued before "
           "prefix replacement.";
}

TEST_F(Test__RankOrchestrator,
       MirroredLocalTPOutcomeValidationHasNoTransportOrHostRendezvous)
{
    const std::string source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/local_execution/orchestrators/RankOrchestrator.cpp");
    ASSERT_FALSE(source.empty());

    const size_t begin = source.find(
        "bool RankOrchestrator::validateMirroredLocalTPChildOutcomesComplete(");
    ASSERT_NE(begin, std::string::npos);
    const size_t end = source.find(
        "bool RankOrchestrator::buildRankStochasticDistributionFromLocalTP(",
        begin);
    ASSERT_NE(end, std::string::npos);
    const std::string body = source.substr(begin, end - begin);

    EXPECT_NE(body.find("local_tp_participant_complete"),
              std::string::npos);
    EXPECT_EQ(body.find("collectiveSidebandsMultiOnStreams("),
              std::string::npos);
    EXPECT_EQ(body.find("tp_worker_pool_"), std::string::npos);
    EXPECT_EQ(body.find("TPWorkerPool"), std::string::npos);
    EXPECT_EQ(body.find("dispatch("), std::string::npos);
    EXPECT_EQ(body.find("collectAll("), std::string::npos);
    EXPECT_EQ(
        body.find("effectiveTPWorkerJoinTimeoutMs"),
        std::string::npos);
    EXPECT_EQ(
        body.find("collectiveSidebandOnStream("),
        std::string::npos);
    EXPECT_EQ(body.find("deviceToHost"), std::string::npos);
    EXPECT_EQ(body.find("hostToDevice"), std::string::npos);
}

TEST_F(Test__RankOrchestrator,
       MirroredGreedyConsumerCannotRebroadcastGraphOwnedOutcome)
{
    const std::string source =
        readSourceFileForRankOrchestratorTest(
            "src/v2/execution/local_execution/orchestrators/RankOrchestrator.cpp");
    ASSERT_FALSE(source.empty());

    const size_t begin = source.find(
        "bool RankOrchestrator::verifyGreedyMirroredLocalTPBatchOutcomeOnDeviceResident(");
    ASSERT_NE(begin, std::string::npos);
    const size_t end = source.find(
        "bool RankOrchestrator::verifyGreedyAllPositionRequestBatchOutcomesOnDeviceResident(",
        begin);
    ASSERT_NE(end, std::string::npos);
    const std::string body = source.substr(begin, end - begin);

    EXPECT_NE(
        body.find("local_tp_participant_complete"),
        std::string::npos);
    EXPECT_EQ(
        body.find(
            "validateMirroredLocalTPChildOutcomesComplete("),
        std::string::npos)
        << "Greedy graph publication is already participant-local and complete; "
           "the single-request consumer needs no rank validator or collective.";
    EXPECT_NE(
        body.find("requestAbort()"),
        std::string::npos)
        << "A child missing graph-owned publication must abort the TP domain.";
}

TEST_F(Test__RankOrchestrator, LocalTPResidentCompactGreedyOutcomeResolvesDeferredRankSlots)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_mock_logits_local(
        /*local_vocab=*/3,
        {0.0f, 1.0f, 2.0f});
    runner0_ptr->set_mock_mtp_logits_local(
        /*local_vocab=*/3,
        {0.0f, 1.0f, 2.0f});
    runner0_ptr->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/3,
        {
            0.0f, 1.0f, 2.0f,
            0.0f, 6.0f, 12.0f,
        });

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_mock_logits_local(
        /*local_vocab=*/3,
        {0.0f, 10.0f, 1.0f});
    runner1_ptr->set_mock_mtp_logits_local(
        /*local_vocab=*/3,
        {0.0f, 10.0f, 1.0f});
    runner1_ptr->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/3,
        {
            0.0f, 10.0f, 1.0f,
            5.0f, 4.0f, 3.0f,
        });

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    ASSERT_TRUE(orchestrator->sampleGreedyFromMainLogitsToDeviceTargetSlot(
        /*target_sample_slot=*/0,
        /*out_token=*/nullptr));
    ASSERT_TRUE(orchestrator->sampleGreedyFromMTPLogitsToDeviceDraftSlot(
        /*draft_sample_slot=*/0,
        /*out_token=*/nullptr));

    const std::array<int32_t, 2> deferred_tokens = {-3, -2};
    DeviceSpeculativeOutcomeHandle handle;
    ASSERT_TRUE(orchestrator->verifyGreedyAllPositionBatchOutcomeOnDeviceResident(
        deferred_tokens.data(),
        static_cast<int>(deferred_tokens.size()),
        /*stop_tokens=*/nullptr,
        /*stop_token_count=*/0,
        &handle));
    ASSERT_TRUE(handle.valid());

    DeviceSpeculativeVerifyBatchOutcome materialized;
    ASSERT_TRUE(orchestrator->copyDeviceSpeculativeOutcomesToHostForDiagnostics(
        handle,
        &materialized));
    EXPECT_TRUE(materialized.ok);
    EXPECT_EQ(materialized.output_token_count, 2);
    EXPECT_EQ(materialized.output_tokens[0], 4)
        << "The first-token shadow should resolve from rank target slot zero.";
    EXPECT_EQ(materialized.output_tokens[1], 4)
        << "The draft-token shadow should resolve from rank draft slot zero.";
    EXPECT_EQ(materialized.accepted_speculative_prefix, 1);
    EXPECT_EQ(materialized.target_verifier_state_commit_count, 2);
    EXPECT_EQ(materialized.ready_token, 2);
    EXPECT_EQ(runner0_ptr->consume_all_position_logits_local_info_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->consume_all_position_logits_local_info_call_count(), 1u);
}

TEST_F(Test__RankOrchestrator, LocalTPMirroredStochasticOutcomePublishesEveryParticipantWithoutRankCorrection)
{
    auto rendezvous = std::make_shared<MTPPublicationRendezvous>(2);

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0_ptr->set_supports_device_resident_mtp_spec_state_publication(true);
    runner0_ptr->set_supports_mtp_sidecar_logits_stream_handoff(true);
    runner0_ptr->set_supports_mtp_device_draft_token_input(true);
    runner0_ptr->set_supports_device_stochastic_mtp_verification(true);
    runner0_ptr->set_uses_mirrored_localtp_mtp_head_for_verifier(true);
    runner0_ptr->set_mock_device_position(64);
    runner0_ptr->set_stochastic_sample_token(1);
    runner0_ptr->set_mtp_publication_rendezvous(rendezvous);
    runner0_ptr->set_mock_logits_local(/*local_vocab=*/2, {0.0f, 5.0f});
    runner0_ptr->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/2,
        {
            0.0f, 1.0f,
            0.0f, 6.0f,
        });

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1_ptr->set_supports_device_resident_mtp_spec_state_publication(true);
    runner1_ptr->set_supports_mtp_sidecar_logits_stream_handoff(true);
    runner1_ptr->set_supports_mtp_device_draft_token_input(true);
    runner1_ptr->set_supports_device_stochastic_mtp_verification(true);
    runner1_ptr->set_uses_mirrored_localtp_mtp_head_for_verifier(true);
    runner1_ptr->set_mock_device_position(64);
    runner1_ptr->set_stochastic_sample_token(7);
    runner1_ptr->set_mtp_publication_rendezvous(rendezvous);
    runner1_ptr->set_mock_logits_local(/*local_vocab=*/3, {1.0f, 0.0f, 0.0f});
    runner1_ptr->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/3,
        {
            4.0f, 0.0f, 0.0f,
            1.0f, 0.0f, 0.0f,
        });

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setVocabSize(5);
    auto tp_ctx = makeTPContextForRunnerCount(2);
    auto *tp_ctx_ptr = tp_ctx.get();
    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        std::move(tp_ctx),
        makeRankConfigForRunnerCount(2));

    ASSERT_TRUE(orchestrator->supportsDeviceStochasticMTPVerification())
        << "Mirrored LocalTP stochastic support requires every child to expose "
           "full-vocab resident stochastic verification.";
    ASSERT_TRUE(orchestrator->supportsDeviceResidentMTPSpecStatePublication());
    ASSERT_TRUE(orchestrator->publishesFullVocabularyMTPLogits());
    ASSERT_TRUE(orchestrator->supportsMTPSidecarLogitsStreamHandoff());
    ASSERT_TRUE(orchestrator->supportsMTPDeviceDraftTokenInput());

    SamplingParams params;
    params.temperature = 1.0f;
    params.top_k = 2;
    params.top_p = 1.0f;

    ASSERT_TRUE(orchestrator->buildStochasticDistributionOnDevice(
        DeviceLogitsSource::Main,
        /*row=*/0,
        DeviceDistributionBuffer::Target,
        /*slot=*/0,
        params,
        /*vocab_size=*/5));
    EXPECT_EQ(runner0_ptr->build_stochastic_distribution_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->build_stochastic_distribution_call_count(), 0u)
        << "A mirrored full-vocabulary main head needs one primary compact "
           "distribution, not a rank merge or independently sampled children.";
    EXPECT_EQ(orchestrator->sampleStochasticDistributionOnDevice(
                  DeviceDistributionBuffer::Target,
                  /*slot=*/0,
                  /*threshold=*/0.10f),
              1);
    EXPECT_EQ(runner0_ptr->sample_stochastic_distribution_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->sample_stochastic_distribution_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->record_target_sample_slot_ready_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->record_target_sample_slot_ready_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->target_sample_producer_slot_acquisition_count(), 1u);
    EXPECT_EQ(runner0_ptr->target_sample_destination_slot_acquisition_count(), 0u);
    EXPECT_EQ(runner1_ptr->target_sample_producer_slot_acquisition_count(), 0u);
    EXPECT_EQ(runner1_ptr->target_sample_destination_slot_acquisition_count(), 1u)
        << "A peer target broadcast must acquire a main-forward-ordered "
           "destination instead of an arbitrary operation stream.";
    EXPECT_TRUE(runner0_ptr->target_sample_slot_ready(0));
    EXPECT_TRUE(runner1_ptr->target_sample_slot_ready(0));
    EXPECT_EQ(runner0_ptr->target_sample_token(0), 1);
    EXPECT_EQ(runner1_ptr->target_sample_token(0), 1)
        << "NCCL/RCCL must publish the primary first target into every child slot.";

    const int32_t draft_token =
        orchestrator->sampleStochasticDraftProposalOnDevice(
            DeviceLogitsSource::MTP,
            /*row=*/0,
            /*slot=*/0,
            params,
            /*vocab_size=*/5,
            /*threshold=*/0.25f);
    ASSERT_EQ(draft_token, 1);
    EXPECT_EQ(runner0_ptr->sample_stochastic_draft_proposal_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->sample_stochastic_draft_proposal_call_count(), 1u)
        << "Every mirrored child must produce its own identical device slot.";
    EXPECT_EQ(runner0_ptr->stage_stochastic_draft_tokens_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->stage_stochastic_draft_tokens_call_count(), 0u)
        << "Participant-local sampling must not restage a host token.";

    const void *verifier_tokens =
        orchestrator->prepareMTPVerifierInputTokensOnDevice(
            /*first_token=*/1,
            /*first_draft_slot=*/0,
            /*draft_token_count=*/1,
            /*total_verifier_input_tokens=*/2);
    ASSERT_NE(verifier_tokens, nullptr);
    EXPECT_EQ(runner0_ptr->prepare_mtp_verifier_input_tokens_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->prepare_mtp_verifier_input_tokens_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->prepare_mtp_verifier_input_tokens_from_host_row_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->prepare_mtp_verifier_input_tokens_from_host_row_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->last_verifier_first_token(), 1);
    EXPECT_EQ(runner1_ptr->last_verifier_first_token(), 1);
    EXPECT_EQ(runner0_ptr->last_verifier_first_draft_slot(), 0);
    EXPECT_EQ(runner1_ptr->last_verifier_first_draft_slot(), 0);
    EXPECT_EQ(runner0_ptr->last_verifier_draft_token_count(), 1);
    EXPECT_EQ(runner1_ptr->last_verifier_draft_token_count(), 1);

    ASSERT_TRUE(orchestrator->buildStochasticDistributionsOnDevice(
        DeviceLogitsSource::AllPosition,
        /*first_row=*/0,
        DeviceDistributionBuffer::Target,
        /*first_slot=*/0,
        /*row_count=*/2,
        params,
        /*vocab_size=*/5));

    const std::array<float, 1> accept_thresholds = {0.10f};
    const std::array<float, 1> residual_thresholds = {0.50f};
    DeviceSpeculativeOutcomeHandle handle;
    ASSERT_TRUE(orchestrator->verifyStochasticDistributionsBatchOutcomeOnDeviceResident(
        /*first_target_slot=*/0,
        /*first_draft_slot=*/0,
        /*draft_tokens=*/nullptr,
        accept_thresholds.data(),
        residual_thresholds.data(),
        /*row_count=*/1,
        /*first_token=*/1,
        /*stop_tokens=*/nullptr,
        /*stop_token_count=*/0,
        /*bonus_target_slot=*/1,
        /*bonus_threshold=*/0.10f,
        &handle,
        /*inverse_sample_seed=*/123,
        /*inverse_sample_first_logical_position=*/64,
        /*use_vllm_probability_rejection=*/true));
    ASSERT_TRUE(handle.valid());
    EXPECT_TRUE(handle.local_tp_participant_complete);
    EXPECT_EQ(tp_ctx_ptr->collective_sideband_call_count(), 2u)
        << "The one still-sharded main-target broadcast enters the mock "
           "collective once per participant; draft samples and compact verifier "
           "outcomes add no calls.";
    EXPECT_EQ(tp_ctx_ptr->collective_sideband_broadcast_count(), 2u);

    DeviceSpeculativeVerifyBatchOutcome materialized;
    ASSERT_TRUE(orchestrator->copyDeviceSpeculativeOutcomesToHostForDiagnostics(
        handle,
        &materialized));
    EXPECT_TRUE(materialized.ok);
    EXPECT_EQ(materialized.output_token_count, 2);
    EXPECT_EQ(materialized.output_tokens[0], 1);
    EXPECT_EQ(materialized.output_tokens[1], 1);
    EXPECT_EQ(materialized.accepted_speculative_prefix, 1);
    EXPECT_EQ(materialized.target_verifier_state_commit_count, 2);
    EXPECT_EQ(materialized.ready_token, 1);
    EXPECT_TRUE(materialized.all_speculative_accepted);
    EXPECT_TRUE(materialized.sampled_terminal);

    DeviceSpeculativePublicationRequest request;
    request.outcome = handle;
    request.max_state_commit_rows =
        materialized.target_verifier_state_commit_count;
    request.publish_mtp_shifted_kv = true;

    std::string error;
    EXPECT_TRUE(orchestrator->publishAcceptedMTPSpecStateBatchFromDeviceOutcome(
        request,
        &error))
        << error;

    EXPECT_EQ(rendezvous->arrivals.load(std::memory_order_acquire), 0);
    EXPECT_EQ(runner0_ptr->verify_stochastic_batch_outcome_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->verify_stochastic_batch_outcome_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->verify_stochastic_request_batch_outcome_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->verify_stochastic_request_batch_outcome_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->publish_device_resident_mtp_spec_state_batch_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->publish_device_resident_mtp_spec_state_batch_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->publish_mtp_spec_state_batch_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->publish_mtp_spec_state_batch_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->publish_grouped_decode_equivalent_mtp_spec_state_batch_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->publish_grouped_decode_equivalent_mtp_spec_state_batch_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->consume_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->consume_logits_local_info_call_count(), 0u)
        << "Mirrored main-target sampling must not enter the legacy sharded reducer.";
    EXPECT_EQ(runner0_ptr->consume_mtp_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->consume_mtp_logits_local_info_call_count(), 0u)
        << "Mirrored stochastic MTP must not depend on rank-local shard logits.";
    EXPECT_EQ(runner0_ptr->consume_all_position_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->consume_all_position_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->stage_stochastic_draft_tokens_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->stage_stochastic_draft_tokens_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->build_stochastic_distributions_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->build_stochastic_distributions_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->stage_stochastic_target_token_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->stage_stochastic_target_token_call_count(), 0u)
        << "The first target handoff is a direct device-slot collective, not a "
           "host-token staging call.";

    const DeviceResidentLogicalSequenceStateHandle child0_state =
        runner0_ptr->deviceResidentLogicalSequenceState();
    const DeviceResidentLogicalSequenceStateHandle child1_state =
        runner1_ptr->deviceResidentLogicalSequenceState();
    ASSERT_TRUE(child0_state.valid());
    ASSERT_TRUE(child1_state.valid());
    EXPECT_EQ(child0_state.next_condition_tokens_device[0], materialized.ready_token);
    EXPECT_EQ(child1_state.next_condition_tokens_device[0], 7)
        << "Rank orchestration must not overwrite a participant-local outcome. "
           "Production parity tests, rather than a corrective collective, prove "
           "that real mirrored graph inputs produce identical bytes.";

    DeviceResidentLogicalSequenceStateHandle resident_state =
        orchestrator->deviceResidentLogicalSequenceState();
    EXPECT_TRUE(resident_state.valid());
    EXPECT_TRUE(orchestrator->forwardMTPFromDeviceResidentLogicalStateForDeviceSampling(
        resident_state,
        /*request_index=*/0));
    EXPECT_EQ(runner0_ptr->forward_mtp_from_resident_logical_state_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->forward_mtp_from_resident_logical_state_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_resident_logical_state_request_index(), 0);
    EXPECT_EQ(runner1_ptr->last_resident_logical_state_request_index(), 0);
}

TEST_F(Test__RankOrchestrator, LocalTPMirroredDeferredStochasticDraftSamplesEveryParticipantWithoutCollective)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0_ptr->set_supports_device_resident_mtp_spec_state_publication(true);
    runner0_ptr->set_supports_mtp_sidecar_logits_stream_handoff(true);
    runner0_ptr->set_supports_mtp_device_draft_token_input(true);
    runner0_ptr->set_supports_device_stochastic_mtp_verification(true);
    runner0_ptr->set_uses_mirrored_localtp_mtp_head_for_verifier(true);
    runner0_ptr->set_stochastic_sample_token(7);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1_ptr->set_supports_device_resident_mtp_spec_state_publication(true);
    runner1_ptr->set_supports_mtp_sidecar_logits_stream_handoff(true);
    runner1_ptr->set_supports_mtp_device_draft_token_input(true);
    runner1_ptr->set_supports_device_stochastic_mtp_verification(true);
    runner1_ptr->set_uses_mirrored_localtp_mtp_head_for_verifier(true);
    runner1_ptr->set_stochastic_sample_token(7);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setVocabSize(8);
    auto tp_ctx = makeTPContextForRunnerCount(2);
    auto *tp_ctx_ptr = tp_ctx.get();
    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        std::move(tp_ctx),
        makeRankConfigForRunnerCount(2));

    ASSERT_TRUE(orchestrator->supportsDeviceStochasticMTPVerification());
    ASSERT_TRUE(orchestrator->publishesFullVocabularyMTPLogits());
    ASSERT_TRUE(orchestrator->supportsMTPDeviceDraftTokenInput());

    SamplingParams params;
    params.temperature = 1.0f;
    params.top_k = 2;
    params.top_p = 1.0f;

    ASSERT_TRUE(orchestrator->sampleStochasticDraftProposalOnDeviceDeferred(
        DeviceLogitsSource::MTP,
        /*row=*/0,
        /*slot=*/1,
        params,
        /*vocab_size=*/8,
        /*threshold=*/0.25f));

    EXPECT_EQ(runner0_ptr->sample_stochastic_draft_proposal_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->sample_stochastic_draft_proposal_call_count(), 1u)
        << "Deferred mirrored LocalTP must publish one local sample per child.";
    EXPECT_EQ(runner0_ptr->stage_stochastic_draft_tokens_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->stage_stochastic_draft_tokens_call_count(), 0u)
        << "The deferred path should stay device-resident instead of staging a "
           "host token row into child draft slots.";
    EXPECT_EQ(tp_ctx_ptr->collective_sideband_call_count(), 0u);
    EXPECT_EQ(tp_ctx_ptr->collective_sideband_broadcast_count(), 0u)
        << "Mirrored draft publication must contain no rank collective.";
    EXPECT_TRUE(runner0_ptr->draft_sample_slot_ready(1));
    EXPECT_TRUE(runner1_ptr->draft_sample_slot_ready(1));
    EXPECT_EQ(runner0_ptr->draft_sample_token(1), 7);
    EXPECT_EQ(runner1_ptr->draft_sample_token(1), 7)
        << "Each child must produce the same mirrored draft token locally.";

    const void *verifier_tokens =
        orchestrator->prepareMTPVerifierInputTokensOnDevice(
            /*first_token=*/3,
            /*first_draft_slot=*/1,
            /*draft_token_count=*/1,
            /*total_verifier_input_tokens=*/2);
    ASSERT_NE(verifier_tokens, nullptr);
    EXPECT_EQ(runner0_ptr->prepare_mtp_verifier_input_tokens_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->prepare_mtp_verifier_input_tokens_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_verifier_first_draft_slot(), 1);
    EXPECT_EQ(runner1_ptr->last_verifier_first_draft_slot(), 1);
}

TEST_F(Test__RankOrchestrator, SpecStatePublicationRequiresEveryLocalTPChildSupport)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_supports_mtp_spec_state_publication(true);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_FALSE(orchestrator->supportsMTPSpecStatePublication());

    std::string error;
    EXPECT_FALSE(orchestrator->publishAcceptedMTPSpecState(
        makeMTPSpecPublicationPlan(/*accepted_count=*/2),
        &error));
    EXPECT_NE(error.find("participant 1"), std::string::npos);
    EXPECT_EQ(runner0_ptr->publish_mtp_spec_state_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->publish_mtp_spec_state_call_count(), 0u);
}

TEST_F(Test__RankOrchestrator, VerifierRowCapabilityClampsToWeakestParticipant)
{
    MTPVerifierRowCapability strong;
    strong.dense_decode_equivalent =
        MTPVerifierRowEquivalenceSpec::proven(4);
    strong.dense_direct_all_position =
        MTPVerifierRowEquivalenceSpec::proven(4);
    strong.moe_decode_equivalent =
        MTPVerifierRowEquivalenceSpec::proven(4);
    strong.device_resident_direct_publication = true;

    MTPVerifierRowCapability weak = strong;
    weak.dense_direct_all_position =
        MTPVerifierRowEquivalenceSpec::proven(2);
    weak.moe_decode_equivalent =
        MTPVerifierRowEquivalenceSpec::proven(3);
    weak.device_resident_direct_publication = false;

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_mtp_verifier_row_capability(strong);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner1->set_mtp_verifier_row_capability(weak);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    const MTPVerifierRowCapability capability =
        orchestrator->mtpVerifierRowCapability();
    EXPECT_TRUE(capability.supportsDenseDecodeEquivalentRows(4, true));
    EXPECT_TRUE(capability.supportsDenseDirectAllPositionRows(2, true));
    EXPECT_FALSE(capability.supportsDenseDirectAllPositionRows(3, false))
        << "Rank-level direct publication must clamp to the weakest child.";
    EXPECT_TRUE(capability.supportsMoEDecodeEquivalentRows(3, true));
    EXPECT_FALSE(capability.supportsMoEDecodeEquivalentRows(4, false));
    EXPECT_FALSE(capability.device_resident_direct_publication)
        << "Device-resident publication is an all-participant contract.";
}

TEST_F(Test__RankOrchestrator, SpecStatePublicationRunsOnEveryLocalTPChild)
{
    auto rendezvous = std::make_shared<MTPPublicationRendezvous>(2);

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_supports_mtp_spec_state_publication(true);
    runner0_ptr->set_mtp_publication_rendezvous(rendezvous);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_supports_mtp_spec_state_publication(true);
    runner1_ptr->set_mtp_publication_rendezvous(rendezvous);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    MTPSpecStepPlan plan = makeMTPSpecPublicationPlan(/*accepted_count=*/2);
    std::string error;
    EXPECT_TRUE(orchestrator->supportsMTPSpecStatePublication());
    EXPECT_TRUE(orchestrator->publishAcceptedMTPSpecState(plan, &error))
        << error;

    EXPECT_EQ(rendezvous->arrivals.load(std::memory_order_acquire), 2);
    EXPECT_EQ(runner0_ptr->publish_mtp_spec_state_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->publish_mtp_spec_state_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_mtp_spec_state_plan().accepted_count, 2);
    EXPECT_EQ(runner1_ptr->last_mtp_spec_state_plan().accepted_count, 2);
    EXPECT_EQ(runner0_ptr->get_position(), 66);
    EXPECT_EQ(runner1_ptr->get_position(), 66);
}

TEST_F(Test__RankOrchestrator, SpecStatePublicationFailureStillAttemptsEveryLocalTPChild)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_supports_mtp_spec_state_publication(true);
    runner0_ptr->set_publish_mtp_spec_state_ok(false);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_supports_mtp_spec_state_publication(true);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    std::string error;
    EXPECT_FALSE(orchestrator->publishAcceptedMTPSpecState(
        makeMTPSpecPublicationPlan(/*accepted_count=*/1),
        &error));
    EXPECT_NE(error.find("participant 0"), std::string::npos);
    EXPECT_EQ(runner0_ptr->publish_mtp_spec_state_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->publish_mtp_spec_state_call_count(), 1u);
}

TEST_F(Test__RankOrchestrator, SpecStateBatchPublicationRequiresEveryLocalTPChildSupport)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_supports_mtp_spec_state_publication(true);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    std::string error;
    EXPECT_FALSE(orchestrator->publishAcceptedMTPSpecStateBatch(
        makeMTPSpecPublicationBatch(),
        &error));
    EXPECT_NE(error.find("participant 1"), std::string::npos);
    EXPECT_EQ(runner0_ptr->publish_mtp_spec_state_batch_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->publish_mtp_spec_state_batch_call_count(), 0u);
}

TEST_F(Test__RankOrchestrator, SpecStateBatchPublicationRunsOnEveryLocalTPChild)
{
    auto rendezvous = std::make_shared<MTPPublicationRendezvous>(2);

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_supports_mtp_spec_state_publication(true);
    runner0_ptr->set_mtp_publication_rendezvous(rendezvous);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_supports_mtp_spec_state_publication(true);
    runner1_ptr->set_mtp_publication_rendezvous(rendezvous);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    MTPSpecStepPlanBatch batch = makeMTPSpecPublicationBatch();
    std::string error;
    EXPECT_TRUE(orchestrator->publishAcceptedMTPSpecStateBatch(batch, &error))
        << error;

    EXPECT_EQ(rendezvous->arrivals.load(std::memory_order_acquire), 2);
    EXPECT_EQ(runner0_ptr->publish_mtp_spec_state_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->publish_mtp_spec_state_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->publish_mtp_spec_state_batch_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->publish_mtp_spec_state_batch_call_count(), 1u);
    ASSERT_THAT(runner0_ptr->last_mtp_spec_state_batch().steps, ::testing::SizeIs(2));
    ASSERT_THAT(runner1_ptr->last_mtp_spec_state_batch().steps, ::testing::SizeIs(2));
    EXPECT_EQ(runner0_ptr->last_mtp_spec_state_batch().request_count, 2);
    EXPECT_EQ(runner1_ptr->last_mtp_spec_state_batch().request_count, 2);
    EXPECT_EQ(runner0_ptr->last_mtp_spec_state_batch().steps[0].request_id, 101);
    EXPECT_EQ(runner0_ptr->last_mtp_spec_state_batch().steps[1].request_id, 102);
    EXPECT_EQ(runner1_ptr->last_mtp_spec_state_batch().steps[0].accepted_count, 2);
    EXPECT_EQ(runner1_ptr->last_mtp_spec_state_batch().steps[1].accepted_count, 1);
    EXPECT_EQ(runner0_ptr->get_position(), 81);
    EXPECT_EQ(runner1_ptr->get_position(), 81);
    EXPECT_THAT(orchestrator->sequence_lengths(), ::testing::ElementsAre(81))
        << "Rank-level sequence bookkeeping must adopt the child accepted "
           "boundary after grouped MTP publication, otherwise replay probes can "
           "observe a stale verifier-row length after children have published "
           "only the accepted prefix.";
    EXPECT_THAT(orchestrator->prefixStateProbe().sequence_lengths,
                ::testing::ElementsAre(81));
}

/**
 * @brief Keep canonical child state authoritative after mailbox retirement.
 *
 * Prefix restore retires speculative outcome mailboxes because their token and
 * acceptance fields describe the replaced timeline. Each GPU child can still
 * observe its restored cache-owned sequence count. The rank's scalar position,
 * by contrast, is only a scheduler shadow and may temporarily retain the
 * pre-restore value. This regression makes that disagreement explicit and
 * proves symmetric LocalTP diagnostics adopt the initialized child probes even
 * when no resident outcome mailbox is currently live.
 */
TEST_F(Test__RankOrchestrator,
       PrefixStateProbeAdoptsCanonicalChildPositionWithoutLiveMailbox)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    const int token = 17;
    ASSERT_TRUE(orchestrator->forward(&token, 597));
    ASSERT_EQ(orchestrator->get_position(), 597);
    ASSERT_FALSE(orchestrator->deviceResidentLogicalSequenceState().valid());

    runner0_ptr->set_prefix_probe_position_override(596);
    runner1_ptr->set_prefix_probe_position_override(596);

    PrefixProbeCapturePolicy policy;
    policy.capture_requested_kv_segment_payloads = true;
    policy.kv_continuation_partitions = {
        {.owner = "main", .device = DeviceId::cuda(0), .copied_tokens = 9},
        {.owner = "mtp:0", .device = DeviceId::cuda(0), .copied_tokens = 8},
        {.owner = "main", .device = DeviceId::cuda(1), .copied_tokens = 9},
        {.owner = "mtp:0", .device = DeviceId::cuda(1), .copied_tokens = 8}};
    const PrefixRuntimeStateSnapshot snapshot =
        orchestrator->prefixStateProbe(policy);
    for (const auto *child : {runner0_ptr, runner1_ptr})
    {
        const auto &observed = child->observedPrefixProbePolicy();
        EXPECT_TRUE(observed.capture_requested_kv_segment_payloads);
        ASSERT_EQ(observed.kv_continuation_partitions.size(), 4u);
        for (size_t index = 0; index < 4; ++index)
        {
            EXPECT_EQ(observed.kv_continuation_partitions[index].owner,
                      policy.kv_continuation_partitions[index].owner);
            EXPECT_EQ(observed.kv_continuation_partitions[index].device,
                      policy.kv_continuation_partitions[index].device);
            EXPECT_EQ(observed.kv_continuation_partitions[index].copied_tokens,
                      policy.kv_continuation_partitions[index].copied_tokens);
        }
    }
    EXPECT_TRUE(snapshot.initialized);
    EXPECT_EQ(snapshot.current_position, 596);
    EXPECT_THAT(snapshot.positions, ::testing::ElementsAre(596));
    EXPECT_THAT(snapshot.sequence_lengths, ::testing::ElementsAre(596));
    EXPECT_EQ(orchestrator->get_position(), 597)
        << "Observation must not mutate the scheduler-owned parent cursor.";
}

/** @brief The real PP probe must observe movement below another stage's maximum. */
TEST_F(Test__RankOrchestrator, PipelinePrefixProbeDetectsMovementBelowSiblingMaximum)
{
    auto first = std::make_unique<MockDeviceGraphOrchestrator>();
    first->set_prefix_probe_position_override(7);
    first->set_moe_placement_epoch(100);
    auto second = std::make_unique<MockDeviceGraphOrchestrator>();
    second->set_prefix_probe_position_override(7);
    second->set_moe_placement_epoch(1);
    auto *second_observer = second.get();
    std::vector<std::unique_ptr<IInferenceRunner>> stages;
    stages.push_back(std::move(first));
    stages.push_back(std::move(second));
    auto pipeline = RankOrchestrator::createForTestWithPipelineStages(
        llaminar2::test::MockModelContext::createMinimal(), std::move(stages), makeRankConfigForRunnerCount(2));
    const auto before = pipeline->prefixStateProbe();
    second_observer->set_moe_placement_epoch(2);
    const auto after = pipeline->prefixStateProbe();
    EXPECT_NE(before.moe_runtime_movement_epoch, after.moe_runtime_movement_epoch);
}

/**
 * @brief Aggregate the immutable verifier row instead of proposal scratch.
 *
 * A mirrored participant may recycle or leave its private proposal workspace
 * empty after verifier preparation. The grouped verifier row is nevertheless
 * materialized identically on every participant and is the only valid branch
 * identity for post-transaction parity diagnostics.
 */
TEST_F(Test__RankOrchestrator,
       PrefixStateProbeAggregatesCommittedVerifierDraftIdentity)
{
    const std::vector<int32_t> committed_drafts = {41, 73, 109};

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0_ptr->set_prefix_probe_position_override(64);
    runner0_ptr->set_prefix_probe_verifier_draft_tokens(committed_drafts);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1_ptr->set_prefix_probe_position_override(64);
    runner1_ptr->set_prefix_probe_verifier_draft_tokens(committed_drafts);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));
    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    const PrefixRuntimeStateSnapshot snapshot =
        orchestrator->prefixStateProbe();
    EXPECT_EQ(snapshot.mtp_observed_verifier_condition_token, std::optional<int32_t>{17});
    EXPECT_EQ(
        snapshot.mtp_observed_verifier_draft_tokens,
        committed_drafts);
    runner0_ptr->set_prefix_probe_verifier_draft_tokens({});
    runner1_ptr->set_prefix_probe_verifier_draft_tokens({});
    const auto reset = orchestrator->prefixStateProbe();
    EXPECT_FALSE(reset.mtp_observed_verifier_condition_token);
    EXPECT_TRUE(reset.mtp_observed_verifier_draft_tokens.empty());
    EXPECT_EQ(reset.mtp_observed_verifier_transaction_count, 0);
}

/**
 * @brief Reject different verifier identities from mirrored participants.
 *
 * Unlike absent proposal scratch, different committed verifier rows are a real
 * transaction-coherence failure and must never be silently attributed to one
 * participant.
 */
/** @test Equal draft suffixes cannot hide missing, invalid or divergent original row-zero inputs. */
TEST_F(Test__RankOrchestrator, PrefixStateProbeRejectsMissingOrDivergentVerifierCondition)
{
    auto a = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *first = a.get();
    auto b = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *second = b.get();
    first->set_primary_device_id(DeviceId::cuda(0));
    second->set_primary_device_id(DeviceId::cuda(1));
    for (auto *runner : {first, second})
    {
        runner->set_prefix_probe_position_override(64);
        runner->set_prefix_probe_verifier_draft_tokens({41, 73, 109});
    }
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(a));
    runners.push_back(std::move(b));
    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(), std::move(runners),
        makeTPContextForRunnerCount(2), makeRankConfigForRunnerCount(2));
    for (const auto condition : {std::optional<int32_t>{}, std::optional<int32_t>{-1},
                                 std::optional<int32_t>{19}})
    {
        second->set_prefix_probe_verifier_condition(condition);
        EXPECT_THROW(static_cast<void>(orchestrator->prefixStateProbe()), std::runtime_error);
    }
    second->set_prefix_probe_verifier_condition(17);
    EXPECT_EQ(orchestrator->prefixStateProbe().mtp_observed_verifier_condition_token,
              std::optional<int32_t>{17});
}

TEST_F(Test__RankOrchestrator,
       PrefixStateProbeRejectsDivergentCommittedVerifierDraftIdentity)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0_ptr->set_prefix_probe_position_override(64);
    runner0_ptr->set_prefix_probe_verifier_draft_tokens({41, 73, 109});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1_ptr->set_prefix_probe_position_override(64);
    runner1_ptr->set_prefix_probe_verifier_draft_tokens({41, 74, 109});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));
    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_THROW(
        static_cast<void>(orchestrator->prefixStateProbe()),
        std::runtime_error);
}

TEST_F(Test__RankOrchestrator, SpecStateBatchPublicationFailureStillAttemptsEveryLocalTPChild)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_supports_mtp_spec_state_publication(true);
    runner0_ptr->set_publish_mtp_spec_state_ok(false);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_supports_mtp_spec_state_publication(true);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    std::string error;
    EXPECT_FALSE(orchestrator->publishAcceptedMTPSpecStateBatch(
        makeMTPSpecPublicationBatch(),
        &error));
    EXPECT_NE(error.find("participant 0"), std::string::npos);
    EXPECT_EQ(runner0_ptr->publish_mtp_spec_state_batch_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->publish_mtp_spec_state_batch_call_count(), 1u);
}

/**
 * @brief Regression guard that grouped LocalTP publication uses grouped child APIs.
 *
 * The key safety property is non-promotion: a LocalTP rank may support grouped
 * decode-equivalent publication while still refusing the stronger direct
 * all-position publication capability.  The call below must therefore fan out
 * through publishGroupedDecodeEquivalentMTPSpecStateBatch() on each child and
 * never touch publishAcceptedMTPSpecStateBatch().
 */
TEST_F(Test__RankOrchestrator, GroupedDecodeEquivalentBatchPublicationRunsOnEveryLocalTPChildWithoutPromotingDirectPath)
{
    auto rendezvous = std::make_shared<MTPPublicationRendezvous>(2);

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_mtp_publication_rendezvous(rendezvous);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_mtp_publication_rendezvous(rendezvous);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    MTPSpecStepPlanBatch batch = makeMTPSpecPublicationBatch();
    std::string error;
    EXPECT_FALSE(orchestrator->supportsMTPSpecStatePublication())
        << "The grouped lane must remain separate from direct all-position publication.";
    EXPECT_TRUE(orchestrator->publishGroupedDecodeEquivalentMTPSpecStateBatch(batch, &error))
        << error;

    EXPECT_EQ(rendezvous->arrivals.load(std::memory_order_acquire), 2);
    EXPECT_EQ(runner0_ptr->publish_mtp_spec_state_batch_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->publish_mtp_spec_state_batch_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->publish_grouped_decode_equivalent_mtp_spec_state_batch_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->publish_grouped_decode_equivalent_mtp_spec_state_batch_call_count(), 1u);
    ASSERT_THAT(runner0_ptr->last_mtp_spec_state_batch().steps, ::testing::SizeIs(2));
    ASSERT_THAT(runner1_ptr->last_mtp_spec_state_batch().steps, ::testing::SizeIs(2));
    EXPECT_EQ(runner0_ptr->last_mtp_spec_state_batch().steps[0].accepted_count, 2);
    EXPECT_EQ(runner1_ptr->last_mtp_spec_state_batch().steps[1].accepted_count, 1);
    EXPECT_EQ(runner0_ptr->get_position(), 81);
    EXPECT_EQ(runner1_ptr->get_position(), 81);
}

TEST_F(Test__RankOrchestrator, AllPositionLogitToggleRunsOnEveryLocalTPChild)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_TRUE(orchestrator->setComputeAllPositionLogits(true));
    EXPECT_TRUE(runner0_ptr->compute_all_position_logits());
    EXPECT_TRUE(runner1_ptr->compute_all_position_logits());
    EXPECT_EQ(runner0_ptr->set_all_position_logits_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->set_all_position_logits_call_count(), 1u);

    EXPECT_TRUE(orchestrator->setComputeAllPositionLogits(false));
    EXPECT_FALSE(runner0_ptr->compute_all_position_logits());
    EXPECT_FALSE(runner1_ptr->compute_all_position_logits());
    EXPECT_EQ(runner0_ptr->set_all_position_logits_call_count(), 2u);
    EXPECT_EQ(runner1_ptr->set_all_position_logits_call_count(), 2u);
}

/** @brief Large KV horizons must not allocate a host logit row for every token. */
TEST_F(Test__RankOrchestrator, TerminalHostLogitsStorageIsIndependentOfContext)
{
    for (const DeviceId device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    for (const size_t context : {32u, 32768u, 262144u})
    for (const bool mtp_enabled : {false, true})
    for (const bool pipeline : {false, true})
    {
        SCOPED_TRACE(::testing::Message() << device.toString() << " context=" << context
                     << " mtp=" << mtp_enabled << " pipeline=" << pipeline);
        MockDeviceGraphOrchestrator::Config child_config;
        child_config.vocab_size = 4;
        std::vector<std::unique_ptr<IInferenceRunner>> children;
        for (int participant = 0; participant < 2; ++participant)
        {
            auto child = std::make_unique<MockDeviceGraphOrchestrator>(child_config);
            child->set_primary_device_id(device);
            child->set_mock_logits({1.0f, 2.0f, 3.0f, 4.0f});
            if (!pipeline)
                child->set_mock_logits_local(2, participant == 0
                    ? std::vector<float>{1.0f, 2.0f} : std::vector<float>{3.0f, 4.0f});
            child->set_prefix_lookup_result(makePrefixHit(
                4, true, true, false, false, true, false));
            children.push_back(std::move(child));
        }
        auto model = llaminar2::test::MockModelContextBuilder()
            .usePreset(llaminar2::test::ModelPreset::MINIMAL).setVocabSize(4).build();
        auto config = makeRankConfigForRunnerCount(2);
        config.max_seq_len = context;
        config.resident_graph_rows = static_cast<int>(std::min(context, size_t{256}));
        config.mtp.enabled = mtp_enabled;
        config.mtp.draft_tokens = 15;
        auto rank = pipeline
            ? RankOrchestrator::createForTestWithPipelineStages(
                std::move(model), std::move(children), config)
            : RankOrchestrator::createForTest(
                std::move(model), std::move(children), makeTPContextForRunnerCount(2), config);

        if (pipeline)
        {
            EXPECT_EQ(rank->mainHostLogitsStorageBytes(), 0u);
            const auto hit = rank->lookupPrefix({1, 2, 3, 4});
            ASSERT_TRUE(hit.has_terminal_logits);
            ASSERT_TRUE(rank->restorePrefixTerminalState(hit));
        }
        else
        {
            const int token = 7;
            ASSERT_TRUE(rank->forwardPrefill(&token, 1));
            ASSERT_NE(rank->logits(), nullptr);
            EXPECT_FLOAT_EQ(rank->logits()[3], 4.0f);
            ASSERT_TRUE(rank->forward(&token, 1));
            EXPECT_FLOAT_EQ(rank->logits()[0], 1.0f);
        }
        EXPECT_EQ(rank->mainHostLogitsStorageBytes(), 4u * sizeof(float));
        rank->setSkipLogitsGatherPrefill(true);
        rank->setSkipLogitsGatherDecode(true);
        EXPECT_EQ(rank->mainHostLogitsStorageBytes(), 4u * sizeof(float));
    }
}

TEST_F(Test__RankOrchestrator, LogitsGatherSkipPolicyPropagatesToEveryLocalTPChild)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    runner0_ptr->reset_call_counts();
    runner1_ptr->reset_call_counts();

    orchestrator->setSkipLogitsGatherDecode(true);
    EXPECT_TRUE(runner0_ptr->skip_logits_gather_decode());
    EXPECT_TRUE(runner1_ptr->skip_logits_gather_decode());
    EXPECT_GT(runner0_ptr->set_skip_decode_call_count(), 0u);
    EXPECT_GT(runner1_ptr->set_skip_decode_call_count(), 0u);

    orchestrator->setSkipLogitsGatherPrefill(true);
    EXPECT_TRUE(runner0_ptr->skip_logits_gather_prefill());
    EXPECT_TRUE(runner1_ptr->skip_logits_gather_prefill());
    EXPECT_GT(runner0_ptr->set_skip_prefill_call_count(), 0u);
    EXPECT_GT(runner1_ptr->set_skip_prefill_call_count(), 0u);

    const size_t runner0_decode_calls = runner0_ptr->set_skip_decode_call_count();
    const size_t runner1_decode_calls = runner1_ptr->set_skip_decode_call_count();

    orchestrator->setSkipLogitsGatherDecode(false);
    EXPECT_FALSE(runner0_ptr->skip_logits_gather_decode());
    EXPECT_FALSE(runner1_ptr->skip_logits_gather_decode());
    EXPECT_GT(runner0_ptr->set_skip_decode_call_count(), runner0_decode_calls);
    EXPECT_GT(runner1_ptr->set_skip_decode_call_count(), runner1_decode_calls);
}

/**
 * @brief Prove host-gather policy follows the typed entry point at M=1.
 *
 * A single-row request prefill and a single-row decode have identical tensor
 * geometry, but they are different lifecycle phases. The former must obey the
 * prefill device-ownership policy, invalidate any old host aggregate, and fail
 * an accidental host observation. The subsequent ordinary forward is decode,
 * so explicitly enabling decode observation must gather fresh shards.
 */
TEST_F(Test__RankOrchestrator, OneRowPrefillUsesPrefillHostObservationPolicy)
{
    MockDeviceGraphOrchestrator::Config child_config;
    child_config.vocab_size = 4;

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>(child_config);
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0_ptr->set_mock_logits_local(/*local_vocab=*/2, {1.0f, 2.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>(child_config);
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1_ptr->set_mock_logits_local(/*local_vocab=*/2, {3.0f, 4.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContextBuilder()
                         .usePreset(llaminar2::test::ModelPreset::MINIMAL)
                         .setVocabSize(4)
                         .build();
    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    orchestrator->setSkipLogitsGatherPrefill(true);
    orchestrator->setSkipLogitsGatherDecode(false);
    runner0_ptr->reset_call_counts();
    runner1_ptr->reset_call_counts();

    const int32_t token = 17;
    ASSERT_TRUE(orchestrator->forwardPrefill(&token, 1));
    EXPECT_EQ(runner0_ptr->get_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->get_logits_local_info_call_count(), 0u);
    EXPECT_THROW(static_cast<void>(orchestrator->logits()), std::logic_error);

    ASSERT_TRUE(orchestrator->forward(&token, 1));
    EXPECT_GT(runner0_ptr->get_logits_local_info_call_count(), 0u);
    EXPECT_GT(runner1_ptr->get_logits_local_info_call_count(), 0u);
    const float *fresh_logits = nullptr;
    EXPECT_NO_THROW(fresh_logits = orchestrator->logits());
    ASSERT_NE(fresh_logits, nullptr);
    EXPECT_THAT(
        std::vector<float>(fresh_logits, fresh_logits + 4),
        ::testing::ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
}

/**
 * @brief Prove a skipped GPU forward cannot expose the previous host aggregate.
 */
TEST_F(Test__RankOrchestrator, DeviceOwnedGPUForwardInvalidatesStaleHostLogits)
{
    MockDeviceGraphOrchestrator::Config child_config;
    child_config.vocab_size = 4;

    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>(child_config);
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0_ptr->set_mock_logits_local(/*local_vocab=*/2, {10.0f, 11.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>(child_config);
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1_ptr->set_mock_logits_local(/*local_vocab=*/2, {12.0f, 13.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContextBuilder()
                         .usePreset(llaminar2::test::ModelPreset::MINIMAL)
                         .setVocabSize(4)
                         .build();
    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    orchestrator->setSkipLogitsGatherDecode(false);
    const int32_t token = 23;
    ASSERT_TRUE(orchestrator->forward(&token, 1));
    ASSERT_NE(orchestrator->logits(), nullptr);

    orchestrator->setSkipLogitsGatherDecode(true);
    ASSERT_TRUE(orchestrator->forward(&token, 1));

    EXPECT_THROW(static_cast<void>(orchestrator->logits()), std::logic_error);
}

TEST_F(Test__RankOrchestrator, DecodeSyncDeferralPolicyPropagatesToEveryLocalTPChild)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    runner0_ptr->reset_call_counts();
    runner1_ptr->reset_call_counts();

    orchestrator->setMTPMainDecodeSyncDeferralEnabled(true);
    EXPECT_TRUE(runner0_ptr->main_decode_sync_deferral_enabled());
    EXPECT_TRUE(runner1_ptr->main_decode_sync_deferral_enabled());
    EXPECT_EQ(runner0_ptr->set_main_decode_sync_deferral_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->set_main_decode_sync_deferral_call_count(), 1u);

    orchestrator->setMTPAllPositionVerifierSyncDeferralEnabled(true);
    EXPECT_TRUE(runner0_ptr->all_position_sync_deferral_enabled());
    EXPECT_TRUE(runner1_ptr->all_position_sync_deferral_enabled());
    EXPECT_EQ(runner0_ptr->set_all_position_sync_deferral_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->set_all_position_sync_deferral_call_count(), 1u);

    orchestrator->setMTPMainDecodeSyncDeferralEnabled(false);
    EXPECT_FALSE(runner0_ptr->main_decode_sync_deferral_enabled());
    EXPECT_FALSE(runner1_ptr->main_decode_sync_deferral_enabled());
    EXPECT_EQ(runner0_ptr->set_main_decode_sync_deferral_call_count(), 2u);
    EXPECT_EQ(runner1_ptr->set_main_decode_sync_deferral_call_count(), 2u);
}

TEST_F(Test__RankOrchestrator, MultiChildMTPDecodePropagatesChildTopologyBypass)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_mtp_unsupported_reason("MTP decode all-position logits are not enabled for column-parallel LM head");

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::make_unique<MockDeviceGraphOrchestrator>());

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    const std::string reason = orchestrator->mtpDecodeUnsupportedReason();
    EXPECT_NE(reason.find("column-parallel"), std::string::npos);
}

TEST_F(Test__RankOrchestrator, MultiChildMTPDecodeAllowsReplicatedLogitTopology)
{
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::make_unique<MockDeviceGraphOrchestrator>());
    runners.push_back(std::make_unique<MockDeviceGraphOrchestrator>());

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_TRUE(orchestrator->mtpDecodeUnsupportedReason().empty());
}

TEST_F(Test__RankOrchestrator, MultiChildMainSamplingDelegatesToPrimaryReplicatedLogits)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0->set_mock_logits({0.0f, 1.0f, 9.0f, 2.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1->set_mock_logits({0.0f, 8.0f, 1.0f, 3.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_EQ(orchestrator->sampleGreedyOnDevice(), 2)
        << "Phase-split decode uses replicated full logits, not LOGITS_LOCAL shards.";
    EXPECT_EQ(runner0_ptr->sample_greedy_on_device_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->sample_greedy_on_device_call_count(), 0u);
    EXPECT_EQ(
        runner0_ptr
            ->consume_unused_replicated_main_logits_publication_call_count(),
        0u);
    EXPECT_EQ(
        runner1_ptr
            ->consume_unused_replicated_main_logits_publication_call_count(),
        1u)
        << "The non-primary replicated graph output must close its one-shot "
           "stream publication without launching a duplicate argmax.";
}

/**
 * @brief Replicated sampling fails closed when a non-primary publication leaks.
 *
 * This is the model-free regression for the CUDA2 Dynamic phase-split failure:
 * a second decode graph replay must never replace participant one's still-live
 * main-logits stream handoff. Rank sampling therefore treats inability to close
 * that unused replica as a fatal sampling failure.
 */
TEST_F(Test__RankOrchestrator,
       ReplicatedMainSamplingFailsWhenNonPrimaryPublicationCannotBeConsumed)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0_ptr->set_mock_logits({0.0f, 1.0f, 9.0f, 2.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1_ptr->set_mock_logits({0.0f, 8.0f, 1.0f, 3.0f});
    runner1_ptr->set_consume_unused_replicated_main_logits_publication_ok(false);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_EQ(orchestrator->sampleGreedyOnDevice(), -1);
    EXPECT_EQ(runner0_ptr->sample_greedy_on_device_call_count(), 1u);
    EXPECT_EQ(
        runner1_ptr
            ->consume_unused_replicated_main_logits_publication_call_count(),
        1u);
}

/**
 * @brief Mirrored LocalTP publishes one primary main-target argmax by collective.
 *
 * The first scalar MTP target is sampled from the preceding main terminal row.
 * Once that row is mirrored, consulting `LOGITS_LOCAL` or staging a host token
 * would revive the obsolete sharded path. This regression requires one child
 * argmax, one NCCL/RCCL target-slot broadcast, an explicitly main-forward-
 * ordered peer destination, and a fresh readiness publication on every
 * participant.
 */
TEST_F(Test__RankOrchestrator,
       MirroredLocalTPGreedyMainTargetSlotBroadcastsPrimaryDeviceSample)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0_ptr->set_supports_device_stochastic_mtp_verification(true);
    runner0_ptr->set_uses_mirrored_localtp_mtp_head_for_verifier(true);
    runner0_ptr->set_mock_logits({0.0f, 1.0f, 9.0f, 2.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1_ptr->set_supports_device_stochastic_mtp_verification(true);
    runner1_ptr->set_uses_mirrored_localtp_mtp_head_for_verifier(true);
    runner1_ptr->set_mock_logits({0.0f, 8.0f, 1.0f, 3.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto tp_ctx = makeTPContextForRunnerCount(2);
    auto *tp_ctx_ptr = tp_ctx.get();
    auto rank_config = makeRankConfigForRunnerCount(2);
    rank_config.mtp.enabled = true;
    rank_config.mtp.draft_tokens = 2;
    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        std::move(tp_ctx),
        std::move(rank_config));

    int32_t host_shadow = -1;
    ASSERT_TRUE(orchestrator->sampleGreedyFromMainLogitsToDeviceTargetSlot(
        /*target_sample_slot=*/2,
        &host_shadow));

    EXPECT_EQ(host_shadow, 2);
    EXPECT_EQ(runner0_ptr->sample_greedy_main_target_slot_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->sample_greedy_main_target_slot_call_count(), 0u)
        << "Only the primary mirrored head performs the argmax.";
    EXPECT_EQ(
        runner1_ptr
            ->consume_unused_replicated_main_logits_publication_call_count(),
        0u)
        << "The typed destination acquisition owns the peer main-forward "
           "publication; a separate retirement call would discard that edge.";
    EXPECT_EQ(runner0_ptr->target_sample_producer_slot_acquisition_count(), 1u);
    EXPECT_EQ(runner1_ptr->target_sample_destination_slot_acquisition_count(), 1u);
    EXPECT_EQ(runner0_ptr->consume_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->consume_logits_local_info_call_count(), 0u);
    EXPECT_EQ(tp_ctx_ptr->collective_sideband_call_count(), 2u);
    EXPECT_EQ(tp_ctx_ptr->collective_sideband_broadcast_count(), 2u);
    EXPECT_EQ(runner0_ptr->record_target_sample_slot_ready_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->record_target_sample_slot_ready_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_recorded_target_sample_slot(), 2);
    EXPECT_EQ(runner1_ptr->last_recorded_target_sample_slot(), 2);
    EXPECT_TRUE(runner0_ptr->target_sample_slot_ready(2));
    EXPECT_TRUE(runner1_ptr->target_sample_slot_ready(2));
    EXPECT_EQ(runner0_ptr->target_sample_token(2), 2);
    EXPECT_EQ(runner1_ptr->target_sample_token(2), 2);
}

TEST_F(Test__RankOrchestrator, MultiChildGreedyMainTargetSlotStagesCrossShardWinner)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0->set_mock_logits_local(
        /*local_vocab=*/3,
        {0.5f, 1.0f, 0.25f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1->set_mock_logits_local(
        /*local_vocab=*/3,
        {0.1f, 5.0f, 2.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto rank_config = makeRankConfigForRunnerCount(2);
    rank_config.mtp.enabled = true;
    rank_config.mtp.draft_tokens = 2;
    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        std::move(rank_config));

    int32_t host_token = -1;
    EXPECT_TRUE(orchestrator->sampleGreedyFromMainLogitsToDeviceTargetSlot(
        /*target_sample_slot=*/2,
        &host_token));

    EXPECT_EQ(host_token, 4)
        << "The rank argmax must add each child's vocab offset before staging.";
    EXPECT_EQ(runner0_ptr->consume_logits_local_info_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->consume_logits_local_info_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->stage_stochastic_target_token_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->stage_stochastic_target_token_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_staged_target_token(), 4);
    EXPECT_EQ(runner1_ptr->last_staged_target_token(), 4);
    EXPECT_EQ(runner0_ptr->last_staged_target_sample_slot(), 2);
    EXPECT_EQ(runner1_ptr->last_staged_target_sample_slot(), 2);
}

TEST_F(Test__RankOrchestrator, MultiChildMainStochasticSamplingDelegatesToPrimaryReplicatedLogits)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_primary_device_id(DeviceId::cuda(0));
    runner0->set_stochastic_sample_token(23);

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_primary_device_id(DeviceId::cuda(1));
    runner1->set_stochastic_sample_token(42);

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    SamplingParams params;
    params.temperature = 0.8f;
    params.top_k = 8;
    params.top_p = 0.95f;

    EXPECT_EQ(orchestrator->sampleOnDevice(params), 23);
    EXPECT_EQ(runner0_ptr->sample_on_device_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->sample_on_device_call_count(), 0u);
    EXPECT_EQ(
        runner1_ptr
            ->consume_unused_replicated_main_logits_publication_call_count(),
        1u);
}

TEST_F(Test__RankOrchestrator, MultiChildMTPLogitsRequireMatchingReplicas)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_vocab_size(3);
    runner0_ptr->set_mock_mtp_logits({0.0f, 5.0f, 1.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_vocab_size(3);
    runner1_ptr->set_mock_mtp_logits({0.0f, 5.0f, 1.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    ASSERT_NE(orchestrator->mtpLogits(), nullptr);
    EXPECT_FLOAT_EQ(orchestrator->mtpLogits()[1], 5.0f);

    runner1_ptr->set_mock_mtp_logits({0.0f, 4.0f, 1.0f});
    EXPECT_EQ(orchestrator->mtpLogits(), nullptr);
}

TEST_F(Test__RankOrchestrator, MultiChildMTPLogitsGatherColumnParallelShards)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_mock_mtp_logits_local(2, {0.0f, 5.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner1->set_mock_mtp_logits_local(3, {1.0f, 9.0f, 2.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setVocabSize(5);

    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    const float *logits = orchestrator->mtpLogits();
    ASSERT_NE(logits, nullptr);
    EXPECT_FLOAT_EQ(logits[0], 0.0f);
    EXPECT_FLOAT_EQ(logits[1], 5.0f);
    EXPECT_FLOAT_EQ(logits[2], 1.0f);
    EXPECT_FLOAT_EQ(logits[3], 9.0f);
    EXPECT_FLOAT_EQ(logits[4], 2.0f);
}

TEST_F(Test__RankOrchestrator, MultiChildMTPSamplingUsesColumnParallelShardInfos)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_mock_mtp_logits_local(2, {0.1f, 0.4f});
    auto *runner0_ptr = runner0.get();

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner1->set_mock_mtp_logits_local(3, {0.8f, 0.7f, 0.6f});
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setVocabSize(5);

    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_EQ(orchestrator->sampleGreedyFromMTPLogitsOnDevice(), 2);
    EXPECT_EQ(runner0_ptr->consume_mtp_logits_local_info_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->consume_mtp_logits_local_info_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->get_mtp_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->get_mtp_logits_local_info_call_count(), 0u);
}

TEST_F(Test__RankOrchestrator, MultiChildGreedyMTPDraftSlotStagesCrossShardWinner)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_mock_mtp_logits_local(
        /*local_vocab=*/3,
        {1.0f, 0.0f, 0.5f});
    auto *runner0_ptr = runner0.get();

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner1->set_mock_mtp_logits_local(
        /*local_vocab=*/3,
        {0.25f, 9.0f, 2.0f});
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setVocabSize(6);

    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    int32_t host_token = -1;
    EXPECT_TRUE(orchestrator->sampleGreedyFromMTPLogitsToDeviceDraftSlot(
        /*draft_sample_slot=*/1,
        &host_token));

    EXPECT_EQ(host_token, 4)
        << "The rank argmax must convert the winning local MTP shard index into "
           "the global token before staging draft verifier slots.";
    EXPECT_EQ(runner0_ptr->consume_mtp_logits_local_info_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->consume_mtp_logits_local_info_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->get_mtp_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner1_ptr->get_mtp_logits_local_info_call_count(), 0u);
    EXPECT_EQ(runner0_ptr->stage_stochastic_draft_tokens_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->stage_stochastic_draft_tokens_call_count(), 1u);
    EXPECT_EQ(runner0_ptr->last_staged_first_draft_slot(), 1);
    EXPECT_EQ(runner1_ptr->last_staged_first_draft_slot(), 1);
    EXPECT_EQ(runner0_ptr->last_staged_draft_tokens(),
              std::vector<int32_t>({4}));
    EXPECT_EQ(runner1_ptr->last_staged_draft_tokens(),
              std::vector<int32_t>({4}));
}

TEST_F(Test__RankOrchestrator, MultiChildMTPPenaltyApplicationFansOutToEveryShard)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setVocabSize(5);

    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    const std::vector<LogitPenalty> penalties = {{2, 1.25f}};
    EXPECT_TRUE(orchestrator->applyPenaltiesToMTPLogitsOnDevice(penalties, 5))
        << "LocalTP MTP logits are sharded; rank orchestration must ask every "
           "participant to apply its local slice of the global sparse map.";
    EXPECT_EQ(runner0_ptr->apply_penalties_to_mtp_logits_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->apply_penalties_to_mtp_logits_call_count(), 1u);

    EXPECT_TRUE(orchestrator->applyPenaltiesOnDevice(penalties, 5))
        << "The main LM-head penalty path should mirror MTP so temperature-zero "
           "requests with model-default penalties remain TP-capable.";
    EXPECT_EQ(runner0_ptr->apply_penalties_on_device_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->apply_penalties_on_device_call_count(), 1u);
}

TEST_F(Test__RankOrchestrator, MultiChildMTPLogitsRejectMixedLocalAndReplicatedShards)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_mock_mtp_logits_local(2, {0.0f, 5.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner1->set_vocab_size(3);
    runner1->set_mock_mtp_logits({1.0f, 9.0f, 2.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setVocabSize(5);

    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_EQ(orchestrator->mtpLogits(), nullptr);
}

TEST_F(Test__RankOrchestrator, MultiChildAllPositionLogitsUsePrimaryReplicatedFullVocab)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_vocab_size(3);
    runner0_ptr->set_mock_all_position_logits({1.0f, 2.0f, 3.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_vocab_size(3);
    runner1_ptr->set_mock_all_position_logits({1.0f, 2.0f, 3.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    ASSERT_NE(orchestrator->getAllPositionLogits(), nullptr);
    EXPECT_FLOAT_EQ(orchestrator->getAllPositionLogits()[2], 3.0f);

    runner1_ptr->set_mock_all_position_logits({1.0f, 2.5f, 3.0f});
    const float *logits = orchestrator->getAllPositionLogits();
    ASSERT_NE(logits, nullptr)
        << "Replicated all-position logits must follow ordinary serial TP decode "
           "and publish the primary child instead of requiring every replica to "
           "be bitwise-identical.";
    EXPECT_FLOAT_EQ(logits[0], 1.0f);
    EXPECT_FLOAT_EQ(logits[1], 2.0f);
    EXPECT_FLOAT_EQ(logits[2], 3.0f);
}

TEST_F(Test__RankOrchestrator, MultiChildAllPositionLogitsGatherColumnParallelShards)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/2,
        {10.0f, 20.0f,
         30.0f, 40.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner1->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/3,
        {1.0f, 2.0f, 3.0f,
         4.0f, 5.0f, 6.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setVocabSize(5);

    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    const int tokens[] = {11, 22};
    ASSERT_TRUE(orchestrator->forward(tokens, 2));

    const float *logits = orchestrator->getAllPositionLogits();
    ASSERT_NE(logits, nullptr);
    EXPECT_FLOAT_EQ(logits[0], 10.0f);
    EXPECT_FLOAT_EQ(logits[1], 20.0f);
    EXPECT_FLOAT_EQ(logits[2], 1.0f);
    EXPECT_FLOAT_EQ(logits[3], 2.0f);
    EXPECT_FLOAT_EQ(logits[4], 3.0f);
    EXPECT_FLOAT_EQ(logits[5], 30.0f);
    EXPECT_FLOAT_EQ(logits[6], 40.0f);
    EXPECT_FLOAT_EQ(logits[7], 4.0f);
    EXPECT_FLOAT_EQ(logits[8], 5.0f);
    EXPECT_FLOAT_EQ(logits[9], 6.0f);
}

TEST_F(Test__RankOrchestrator, MultiChildAllPositionSamplingUsesRequestedColumnParallelShardRow)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/2,
        {0.1f, 0.2f,
         0.3f, 6.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner1->set_mock_all_position_logits_local(
        /*rows=*/2,
        /*local_vocab=*/3,
        {0.5f, 0.4f, 0.1f,
         5.0f, 0.1f, 0.2f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setVocabSize(5);

    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_EQ(orchestrator->sampleGreedyFromAllPositionLogitsOnDevice(0), 2);
    EXPECT_EQ(orchestrator->sampleGreedyFromAllPositionLogitsOnDevice(1), 1);
    EXPECT_EQ(orchestrator->sampleGreedyFromAllPositionLogitsOnDevice(2), -1);
}

TEST_F(Test__RankOrchestrator, MultiChildAllPositionLogitsRejectMixedLocalAndReplicatedShards)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner0->set_mock_all_position_logits_local(/*rows=*/1, /*local_vocab=*/2, {10.0f, 20.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    runner1->set_vocab_size(3);
    runner1->set_mock_all_position_logits({1.0f, 2.0f, 3.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setVocabSize(5);

    auto orchestrator = RankOrchestrator::createForTest(
        std::move(model_ctx),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    EXPECT_EQ(orchestrator->getAllPositionLogits(), nullptr);
}

TEST_F(Test__RankOrchestrator, SingleChildMTPDelegatesWithoutTopologyBypass)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_mock_mtp_logits({0.0f, 1.0f});
    runner0_ptr->set_mock_all_position_logits({2.0f, 3.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(1),
        makeRankConfigForRunnerCount(1));

    EXPECT_TRUE(orchestrator->mtpDecodeUnsupportedReason().empty());
    EXPECT_TRUE(orchestrator->forwardMTP(5));
    EXPECT_EQ(runner0_ptr->forward_mtp_call_count(), 1u);
    ASSERT_NE(orchestrator->mtpLogits(), nullptr);
    EXPECT_FLOAT_EQ(orchestrator->mtpLogits()[1], 1.0f);
    EXPECT_TRUE(orchestrator->setComputeAllPositionLogits(true));
    ASSERT_NE(orchestrator->getAllPositionLogits(), nullptr);
    EXPECT_FLOAT_EQ(orchestrator->getAllPositionLogits()[0], 2.0f);
}

TEST_F(Test__RankOrchestrator, LivePrefixCheckpointCapturesTruncatesAndRestoresEveryLocalTPChild)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    int tokens[] = {1, 2, 3};
    ASSERT_TRUE(runner0_ptr->forward(tokens, 3));
    ASSERT_TRUE(runner1_ptr->forward(tokens, 3));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixStateSnapshot snapshot = orchestrator->captureLivePrefixState();
    ASSERT_TRUE(snapshot.valid);
    EXPECT_EQ(snapshot.cached_tokens, 3);
    ASSERT_EQ(snapshot.participant_snapshots.size(), 2u);
    EXPECT_EQ(runner0_ptr->prefix_live_capture_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->prefix_live_capture_call_count(), 1u);

    ASSERT_TRUE(orchestrator->truncateLivePrefixState(1));
    EXPECT_EQ(runner0_ptr->get_position(), 1);
    EXPECT_EQ(runner1_ptr->get_position(), 1);
    EXPECT_EQ(runner0_ptr->prefix_live_truncate_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->prefix_live_truncate_call_count(), 1u);

    ASSERT_TRUE(orchestrator->restoreLivePrefixState(snapshot));
    EXPECT_EQ(runner0_ptr->get_position(), 3);
    EXPECT_EQ(runner1_ptr->get_position(), 3);
    EXPECT_EQ(runner0_ptr->prefix_live_restore_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->prefix_live_restore_call_count(), 1u);
}

TEST_F(Test__RankOrchestrator, LivePrefixCheckpointRejectsDivergentChildPositions)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    int tokens0[] = {1, 2, 3};
    int tokens1[] = {1, 2};
    ASSERT_TRUE(runner0_ptr->forward(tokens0, 3));
    ASSERT_TRUE(runner1_ptr->forward(tokens1, 2));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixStateSnapshot snapshot = orchestrator->captureLivePrefixState();
    EXPECT_FALSE(snapshot.valid);
    EXPECT_TRUE(snapshot.participant_snapshots.empty());
    EXPECT_EQ(runner0_ptr->prefix_live_capture_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->prefix_live_capture_call_count(), 1u);
}

TEST_F(Test__RankOrchestrator, RestoreLivePrefixStateAttemptsEveryChildAndReportsFailure)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();

    int tokens[] = {1, 2, 3};
    ASSERT_TRUE(runner0_ptr->forward(tokens, 3));
    ASSERT_TRUE(runner1_ptr->forward(tokens, 3));

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto orchestrator = RankOrchestrator::createForTest(
        llaminar2::test::MockModelContext::createMinimal(),
        std::move(runners),
        makeTPContextForRunnerCount(2),
        makeRankConfigForRunnerCount(2));

    PrefixStateSnapshot snapshot = orchestrator->captureLivePrefixState();
    ASSERT_TRUE(snapshot.valid);
    runner1_ptr->set_prefix_live_restore_ok(false);

    EXPECT_FALSE(orchestrator->restoreLivePrefixState(snapshot));
    EXPECT_EQ(runner0_ptr->prefix_live_restore_call_count(), 1u);
    EXPECT_EQ(runner1_ptr->prefix_live_restore_call_count(), 1u);
}

// =============================================================================
// Edge Cases and Error Handling
// =============================================================================

TEST_F(Test__RankOrchestrator, EmptyDeviceRunnersReturnsSafeDefaults)
{
    std::vector<std::unique_ptr<MockDeviceGraphOrchestrator>> empty_runners;

    // With no runners, we should handle gracefully
    EXPECT_TRUE(empty_runners.empty());
}

TEST_F(Test__RankOrchestrator, SingleTPContextWithOneDevice)
{
    // Test TP context with single device - should work but is unusual
    MockLocalTPContext::Config config;
    config.devices = {GlobalDeviceAddress::cpu()};
    config.weights = {1.0f};
    auto ctx = std::make_unique<MockLocalTPContext>(config);

    EXPECT_EQ(ctx->degree(), 1);
    EXPECT_FLOAT_EQ(ctx->weights()[0], 1.0f);
}

TEST_F(Test__RankOrchestrator, MockRunnerPositionUpdatesOnForward)
{
    auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
    int tokens[] = {1, 2, 3, 4, 5};

    EXPECT_EQ(runner->get_position(), 0);

    runner->forward(tokens, 5);
    EXPECT_EQ(runner->get_position(), 5);

    runner->forward(tokens, 3);
    EXPECT_EQ(runner->get_position(), 8);
}

TEST_F(Test__RankOrchestrator, MockRunnerClearCacheResetsPosition)
{
    auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
    int tokens[] = {1, 2, 3};

    runner->forward(tokens, 3);
    EXPECT_EQ(runner->get_position(), 3);

    runner->clear_cache();
    EXPECT_EQ(runner->get_position(), 0);
}

TEST_F(Test__RankOrchestrator, MockTPContextRowRangeCalculation)
{
    MockLocalTPContext::Config config;
    // Use distinct devices so indexForDevice can differentiate them
    config.devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
    config.weights = {0.75f, 0.25f};
    auto ctx = std::make_unique<MockLocalTPContext>(config);

    // For 100 total rows with 75/25 split:
    // Device 0: rows 0-74 (75 rows)
    // Device 1: rows 75-99 (25 rows)
    auto [start0, end0] = ctx->rowRangeForDevice(config.devices[0], 100);
    EXPECT_EQ(start0, 0);
    EXPECT_EQ(end0, 75);

    auto [start1, end1] = ctx->rowRangeForDevice(config.devices[1], 100);
    EXPECT_EQ(start1, 75);
    EXPECT_EQ(end1, 100);
}

TEST_F(Test__RankOrchestrator, MockTPContextColRangeMatchesRowRange)
{
    MockLocalTPContext::Config config;
    // Use distinct devices so indexForDevice can differentiate them
    config.devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
    config.weights = {0.6f, 0.4f};
    auto ctx = std::make_unique<MockLocalTPContext>(config);

    auto row_range = ctx->rowRangeForDevice(config.devices[0], 50);
    auto col_range = ctx->colRangeForDevice(config.devices[0], 50);

    EXPECT_EQ(row_range, col_range);
}

TEST_F(Test__RankOrchestrator, ResetCallCountsWorks)
{
    auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
    int tokens[] = {1, 2, 3};

    runner->forward(tokens, 3);
    runner->clear_cache();

    EXPECT_EQ(runner->forward_call_count(), 1u);
    EXPECT_EQ(runner->clear_cache_call_count(), 1u);

    runner->reset_call_counts();

    EXPECT_EQ(runner->forward_call_count(), 0u);
    EXPECT_EQ(runner->clear_cache_call_count(), 0u);
}

TEST_F(Test__RankOrchestrator, MockTPContextResetCallCountsWorks)
{
    mock_tp_ctx_->synchronize();
    mock_tp_ctx_->allreduce(static_cast<TensorBase *>(nullptr));

    EXPECT_EQ(mock_tp_ctx_->synchronize_call_count(), 1u);
    EXPECT_EQ(mock_tp_ctx_->allreduce_call_count(), 1u);

    mock_tp_ctx_->reset_call_counts();

    EXPECT_EQ(mock_tp_ctx_->synchronize_call_count(), 0u);
    EXPECT_EQ(mock_tp_ctx_->allreduce_call_count(), 0u);
}

// =============================================================================
// TPSnapshot Row/Cols Inference Tests
// =============================================================================
// These tests verify that TPSnapshot correctly handles row/cols metadata
// for column-parallel stages. The fix ensures local_cols is properly computed
// from hidden_size/tp_degree rather than using flattened size.

TEST_F(Test__RankOrchestrator, TPSnapshot_ColumnParallel_CorrectRowsColsForSingleRowData)
{
    // Test case: Single-row column-parallel data (typical decode case)
    // hidden_size=896, tp_degree=2, local_cols=448, seq_len=1
    // Each device should have [1, 448] shape

    TPSnapshot snapshot;
    snapshot.key = "layer0_QKV_PROJ";
    snapshot.mode = SnapshotShardingMode::COLUMN_PARALLEL;
    snapshot.tp_degree = 2;

    // Device 0: 448 elements -> should be [1, 448]
    DeviceSnapshotData dev0;
    dev0.device_index = 0;
    dev0.rows = 1;   // Correctly set rows
    dev0.cols = 448; // Correctly set cols (local_cols = 896/2)
    dev0.global_start_col = 0;
    dev0.global_total_cols = 896;
    dev0.data.resize(448, 1.0f);

    // Device 1: 448 elements -> should be [1, 448]
    DeviceSnapshotData dev1;
    dev1.device_index = 1;
    dev1.rows = 1;
    dev1.cols = 448;
    dev1.global_start_col = 448;
    dev1.global_total_cols = 896;
    dev1.data.resize(448, 2.0f);

    snapshot.device_data.push_back(std::move(dev0));
    snapshot.device_data.push_back(std::move(dev1));

    // computeCombined should correctly concatenate columns
    ASSERT_TRUE(snapshot.computeCombined());
    EXPECT_EQ(snapshot.combined_rows, 1);
    EXPECT_EQ(snapshot.combined_cols, 896);
    EXPECT_EQ(snapshot.combined_data.size(), 896);

    // Verify data is correctly concatenated: [1,1,1,...448...,2,2,2,...448...]
    EXPECT_FLOAT_EQ(snapshot.combined_data[0], 1.0f);   // First from device 0
    EXPECT_FLOAT_EQ(snapshot.combined_data[447], 1.0f); // Last from device 0
    EXPECT_FLOAT_EQ(snapshot.combined_data[448], 2.0f); // First from device 1
    EXPECT_FLOAT_EQ(snapshot.combined_data[895], 2.0f); // Last from device 1
}

TEST_F(Test__RankOrchestrator, TPSnapshot_ColumnParallel_CorrectRowsColsForMultiRowData)
{
    // Test case: Multi-row column-parallel data (typical prefill case)
    // hidden_size=896, tp_degree=2, local_cols=448, seq_len=9
    // Each device should have [9, 448] shape (total 4032 elements)

    TPSnapshot snapshot;
    snapshot.key = "layer0_ATTENTION_CONTEXT";
    snapshot.mode = SnapshotShardingMode::COLUMN_PARALLEL;
    snapshot.tp_degree = 2;

    const size_t seq_len = 9;
    const size_t local_cols = 448;
    const size_t total_elements = seq_len * local_cols;

    // Device 0: [9, 448] = 4032 elements
    DeviceSnapshotData dev0;
    dev0.device_index = 0;
    dev0.rows = seq_len;
    dev0.cols = local_cols;
    dev0.global_start_col = 0;
    dev0.global_total_cols = 896;
    dev0.data.resize(total_elements);
    // Fill with row index for verification
    for (size_t r = 0; r < seq_len; ++r)
    {
        for (size_t c = 0; c < local_cols; ++c)
        {
            dev0.data[r * local_cols + c] = static_cast<float>(r * 10 + 0); // Row * 10 + device
        }
    }

    // Device 1: [9, 448] = 4032 elements
    DeviceSnapshotData dev1;
    dev1.device_index = 1;
    dev1.rows = seq_len;
    dev1.cols = local_cols;
    dev1.global_start_col = local_cols;
    dev1.global_total_cols = 896;
    dev1.data.resize(total_elements);
    for (size_t r = 0; r < seq_len; ++r)
    {
        for (size_t c = 0; c < local_cols; ++c)
        {
            dev1.data[r * local_cols + c] = static_cast<float>(r * 10 + 1);
        }
    }

    snapshot.device_data.push_back(std::move(dev0));
    snapshot.device_data.push_back(std::move(dev1));

    // computeCombined should correctly concatenate columns for each row
    ASSERT_TRUE(snapshot.computeCombined());
    EXPECT_EQ(snapshot.combined_rows, seq_len);
    EXPECT_EQ(snapshot.combined_cols, 896);
    EXPECT_EQ(snapshot.combined_data.size(), seq_len * 896);

    // Verify row-by-row concatenation
    // Row 0: [dev0 cols...] [dev1 cols...]
    // Combined row 0, col 0 = dev0 data
    EXPECT_FLOAT_EQ(snapshot.combined_data[0], 0.0f); // Row 0, dev0
    // Combined row 0, col 448 = dev1 data
    EXPECT_FLOAT_EQ(snapshot.combined_data[448], 1.0f); // Row 0, dev1

    // Row 5: should have value 50 (5*10+0) from dev0, 51 (5*10+1) from dev1
    size_t row5_offset = 5 * 896;
    EXPECT_FLOAT_EQ(snapshot.combined_data[row5_offset], 50.0f);       // Row 5, dev0
    EXPECT_FLOAT_EQ(snapshot.combined_data[row5_offset + 448], 51.0f); // Row 5, dev1
}

TEST_F(Test__RankOrchestrator, TPSnapshot_ColumnParallel_WrongColsBreaksCombine)
{
    // Test case: What happens if cols is incorrectly set to flattened size?
    // This was the BUG: cols=4032 instead of cols=448
    // With incorrect cols, row stride calculation breaks

    TPSnapshot snapshot;
    snapshot.key = "layer0_BUG_CASE";
    snapshot.mode = SnapshotShardingMode::COLUMN_PARALLEL;
    snapshot.tp_degree = 2;

    const size_t seq_len = 9;
    const size_t local_cols = 448;
    const size_t total_elements = seq_len * local_cols;

    // Device 0 with CORRECT metadata
    DeviceSnapshotData dev0_correct;
    dev0_correct.device_index = 0;
    dev0_correct.rows = seq_len;
    dev0_correct.cols = local_cols; // CORRECT: 448
    dev0_correct.global_start_col = 0;
    dev0_correct.global_total_cols = 896;
    dev0_correct.data.resize(total_elements, 1.0f);

    // Device 1 with CORRECT metadata
    DeviceSnapshotData dev1_correct;
    dev1_correct.device_index = 1;
    dev1_correct.rows = seq_len;
    dev1_correct.cols = local_cols; // CORRECT: 448
    dev1_correct.global_start_col = local_cols;
    dev1_correct.global_total_cols = 896;
    dev1_correct.data.resize(total_elements, 2.0f);

    snapshot.device_data.push_back(std::move(dev0_correct));
    snapshot.device_data.push_back(std::move(dev1_correct));

    ASSERT_TRUE(snapshot.computeCombined());

    // With correct metadata, combined should have proper dimensions
    EXPECT_EQ(snapshot.combined_rows, seq_len);
    EXPECT_EQ(snapshot.combined_cols, 896);

    // Now test with INCORRECT metadata (the bug case)
    TPSnapshot buggy_snapshot;
    buggy_snapshot.key = "layer0_BUG_CASE";
    buggy_snapshot.mode = SnapshotShardingMode::COLUMN_PARALLEL;
    buggy_snapshot.tp_degree = 2;

    // Device 0 with BUG: cols = flattened size instead of actual cols
    DeviceSnapshotData dev0_buggy;
    dev0_buggy.device_index = 0;
    dev0_buggy.rows = 1;              // BUG: rows=1 because size/cols gives 1 when cols=4032
    dev0_buggy.cols = total_elements; // BUG: cols=4032 (flattened size)
    dev0_buggy.global_start_col = 0;
    dev0_buggy.global_total_cols = total_elements * 2;
    dev0_buggy.data.resize(total_elements, 1.0f);

    DeviceSnapshotData dev1_buggy;
    dev1_buggy.device_index = 1;
    dev1_buggy.rows = 1;
    dev1_buggy.cols = total_elements; // BUG: cols=4032
    dev1_buggy.global_start_col = total_elements;
    dev1_buggy.global_total_cols = total_elements * 2;
    dev1_buggy.data.resize(total_elements, 2.0f);

    buggy_snapshot.device_data.push_back(std::move(dev0_buggy));
    buggy_snapshot.device_data.push_back(std::move(dev1_buggy));

    ASSERT_TRUE(buggy_snapshot.computeCombined());

    // With buggy metadata, combined has WRONG dimensions
    // This would cause comparison against PyTorch (which has [9, 896]) to fail
    EXPECT_EQ(buggy_snapshot.combined_rows, 1);                  // WRONG: should be 9
    EXPECT_EQ(buggy_snapshot.combined_cols, total_elements * 2); // WRONG: should be 896

    // The total data size is the same, but the row/col interpretation is wrong
    // This demonstrates why correct rows/cols metadata is critical
    EXPECT_NE(buggy_snapshot.combined_rows, snapshot.combined_rows);
    EXPECT_NE(buggy_snapshot.combined_cols, snapshot.combined_cols);
}

TEST_F(Test__RankOrchestrator, TPSnapshot_ColumnParallel_ProportionalWeights)
{
    // Test case: Proportional TP with 73%/27% split (heterogeneous GPUs)
    // hidden_size=896, device0 gets 73% = 654 cols, device1 gets 27% = 242 cols

    TPSnapshot snapshot;
    snapshot.key = "layer0_PROPORTIONAL";
    snapshot.mode = SnapshotShardingMode::COLUMN_PARALLEL;
    snapshot.tp_degree = 2;

    const size_t seq_len = 4;
    const size_t dev0_cols = 654; // 73% of 896
    const size_t dev1_cols = 242; // 27% of 896
    const size_t total_cols = dev0_cols + dev1_cols;

    DeviceSnapshotData dev0;
    dev0.device_index = 0;
    dev0.rows = seq_len;
    dev0.cols = dev0_cols;
    dev0.global_start_col = 0;
    dev0.global_total_cols = total_cols;
    dev0.data.resize(seq_len * dev0_cols, 1.0f);

    DeviceSnapshotData dev1;
    dev1.device_index = 1;
    dev1.rows = seq_len;
    dev1.cols = dev1_cols;
    dev1.global_start_col = dev0_cols;
    dev1.global_total_cols = total_cols;
    dev1.data.resize(seq_len * dev1_cols, 2.0f);

    snapshot.device_data.push_back(std::move(dev0));
    snapshot.device_data.push_back(std::move(dev1));

    ASSERT_TRUE(snapshot.computeCombined());
    EXPECT_EQ(snapshot.combined_rows, seq_len);
    EXPECT_EQ(snapshot.combined_cols, total_cols);

    // Verify uneven column concatenation works
    // Row 0: [654 cols from dev0] [242 cols from dev1]
    EXPECT_FLOAT_EQ(snapshot.combined_data[0], 1.0f);              // First col from dev0
    EXPECT_FLOAT_EQ(snapshot.combined_data[653], 1.0f);            // Last col from dev0
    EXPECT_FLOAT_EQ(snapshot.combined_data[654], 2.0f);            // First col from dev1
    EXPECT_FLOAT_EQ(snapshot.combined_data[total_cols - 1], 2.0f); // Last col from dev1
}

TEST_F(Test__RankOrchestrator, TPSnapshot_PackedColumnParallel_ReassemblesSemanticGroups)
{
    TPSnapshot snapshot;
    snapshot.key = "layer0_QKV_PROJECTION";
    snapshot.mode = SnapshotShardingMode::PACKED_COLUMN_PARALLEL;
    snapshot.tp_degree = 2;
    snapshot.column_groups = {
        SnapshotColumnGroup{
            .name = "Q",
            .global_cols = 2,
            .mode = SnapshotColumnGroupMode::PARTITIONED,
            .participant_cols = {1, 1}},
        SnapshotColumnGroup{
            .name = "K",
            .global_cols = 2,
            .mode = SnapshotColumnGroupMode::PARTITIONED,
            .participant_cols = {1, 1}},
        SnapshotColumnGroup{
            .name = "V_REPEAT_0",
            .global_cols = 2,
            .mode = SnapshotColumnGroupMode::PARTITIONED,
            .participant_cols = {1, 1}},
        SnapshotColumnGroup{
            .name = "V_REPEAT_1",
            .global_cols = 2,
            .mode = SnapshotColumnGroupMode::PARTITIONED,
            .participant_cols = {1, 1}},
    };

    DeviceSnapshotData device0;
    device0.device_index = 0;
    device0.rows = 2;
    device0.cols = 4;
    device0.data = {
        10.0f, 20.0f, 30.0f, 40.0f,
        110.0f, 120.0f, 130.0f, 140.0f};

    DeviceSnapshotData device1;
    device1.device_index = 1;
    device1.rows = 2;
    device1.cols = 4;
    device1.data = {
        11.0f, 21.0f, 31.0f, 41.0f,
        111.0f, 121.0f, 131.0f, 141.0f};

    // Deliberately publish in reverse vector order. The typed TP index, not
    // incidental collection order, owns the production concatenation order.
    snapshot.device_data = {device1, device0};

    ASSERT_TRUE(snapshot.computeCombined());
    EXPECT_EQ(snapshot.combined_rows, 2u);
    EXPECT_EQ(snapshot.combined_cols, 8u);
    EXPECT_EQ(
        snapshot.combined_data,
        (std::vector<float>{
            10.0f, 11.0f, 20.0f, 21.0f, 30.0f, 31.0f, 40.0f, 41.0f,
            110.0f, 111.0f, 120.0f, 121.0f, 130.0f, 131.0f, 140.0f, 141.0f}));
}

TEST_F(Test__RankOrchestrator,
       GDNModuloLinkedSnapshotLayoutReassemblesEveryUnevenTPRepeat)
{
    std::string error;
    const std::array<size_t, 3> local_fused_widths = {16u, 8u, 24u};
    const auto groups = resolveModuloLinkedGDNSnapshotColumnGroups(
        local_fused_widths,
        /*global_key_heads=*/6,
        /*global_value_heads=*/12,
        /*state_width=*/2,
        ModuloLinkedGDNSnapshotLayout::FusedQKV,
        &error);

    ASSERT_TRUE(error.empty()) << error;
    ASSERT_EQ(groups.size(), 4u);
    EXPECT_EQ(groups[0].name, "Q");
    EXPECT_EQ(groups[1].name, "K");
    EXPECT_EQ(groups[2].name, "V_REPEAT_0");
    EXPECT_EQ(groups[3].name, "V_REPEAT_1");
    for (const auto &group : groups)
    {
        EXPECT_EQ(group.global_cols, 12u);
        EXPECT_EQ(
            group.participant_cols,
            (std::vector<size_t>{4u, 2u, 6u}));
    }

    TPSnapshot snapshot;
    snapshot.key = "layer0_QKV_PROJECTION";
    snapshot.mode = SnapshotShardingMode::PACKED_COLUMN_PARALLEL;
    snapshot.tp_degree = 3;
    snapshot.column_groups = groups;
    for (int participant = 0; participant < snapshot.tp_degree; ++participant)
    {
        DeviceSnapshotData device;
        device.device_index = participant;
        device.rows = 1;
        device.cols = local_fused_widths[static_cast<size_t>(participant)];
        device.data.resize(device.cols);
        const size_t local_group_cols =
            groups.front().participant_cols[static_cast<size_t>(participant)];
        for (size_t group = 0; group < groups.size(); ++group)
        {
            for (size_t column = 0; column < local_group_cols; ++column)
            {
                device.data[group * local_group_cols + column] =
                    static_cast<float>(100 * group + 10 * participant + column);
            }
        }
        snapshot.device_data.push_back(std::move(device));
    }

    ASSERT_TRUE(snapshot.computeCombined());
    ASSERT_EQ(snapshot.combined_cols, 48u);
    for (size_t group = 0; group < groups.size(); ++group)
    {
        const size_t group_offset = group * groups[group].global_cols;
        EXPECT_FLOAT_EQ(
            snapshot.combined_data[group_offset],
            static_cast<float>(100 * group));
        EXPECT_FLOAT_EQ(
            snapshot.combined_data[group_offset + 4u],
            static_cast<float>(100 * group + 10));
        EXPECT_FLOAT_EQ(
            snapshot.combined_data[group_offset + 6u],
            static_cast<float>(100 * group + 20));
    }
}

TEST_F(Test__RankOrchestrator, TPSnapshot_PackedColumnParallel_VerifiesReplicatedGroups)
{
    TPSnapshot snapshot;
    snapshot.key = "layer0_QKV_PROJECTION";
    snapshot.mode = SnapshotShardingMode::PACKED_COLUMN_PARALLEL;
    snapshot.tp_degree = 2;
    snapshot.column_groups = {
        SnapshotColumnGroup{
            .name = "Q",
            .global_cols = 2,
            .mode = SnapshotColumnGroupMode::REPLICATED,
            .participant_cols = {2, 2}},
        SnapshotColumnGroup{
            .name = "K",
            .global_cols = 2,
            .mode = SnapshotColumnGroupMode::REPLICATED,
            .participant_cols = {2, 2}},
        SnapshotColumnGroup{
            .name = "V",
            .global_cols = 4,
            .mode = SnapshotColumnGroupMode::PARTITIONED,
            .participant_cols = {2, 2}},
    };

    DeviceSnapshotData device0;
    device0.device_index = 0;
    device0.rows = 1;
    device0.cols = 6;
    device0.data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    DeviceSnapshotData device1 = device0;
    device1.device_index = 1;
    device1.data = {1.0f, 2.0f, 3.0f, 4.0f, 7.0f, 8.0f};
    snapshot.device_data = {device0, device1};

    ASSERT_TRUE(snapshot.computeCombined());
    EXPECT_EQ(
        snapshot.combined_data,
        (std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f,
                            5.0f, 6.0f, 7.0f, 8.0f}));

    snapshot.combined_valid = false;
    snapshot.device_data[1].data[0] = 9.0f;
    EXPECT_FALSE(snapshot.computeCombined())
        << "A divergent replicated Q group must never be hidden by rank zero";
}

TEST_F(Test__RankOrchestrator, TPSnapshot_PackedColumnParallel_RejectsIncompleteLayout)
{
    TPSnapshot snapshot;
    snapshot.key = "layer0_GDN_CONV1D_OUTPUT";
    snapshot.mode = SnapshotShardingMode::PACKED_COLUMN_PARALLEL;
    snapshot.tp_degree = 2;
    snapshot.column_groups = {
        SnapshotColumnGroup{
            .name = "Q",
            .global_cols = 2,
            .mode = SnapshotColumnGroupMode::PARTITIONED,
            .participant_cols = {1, 1}},
    };

    DeviceSnapshotData device0;
    device0.device_index = 0;
    device0.rows = 1;
    device0.cols = 2; // One undeclared local column must fail closed.
    device0.data = {1.0f, 2.0f};
    DeviceSnapshotData device1 = device0;
    device1.device_index = 1;
    snapshot.device_data = {device0, device1};

    EXPECT_FALSE(snapshot.computeCombined());
    EXPECT_FALSE(snapshot.combined_valid);
    EXPECT_TRUE(snapshot.combined_data.empty());
}

TEST_F(Test__RankOrchestrator, TPSnapshot_RowParallel_SumsDevicePartials)
{
    TPSnapshot snapshot;
    snapshot.key = "layer0_ATTENTION_OUTPUT";
    snapshot.mode = SnapshotShardingMode::ROW_PARALLEL;
    snapshot.tp_degree = 3;

    DeviceSnapshotData dev0;
    dev0.device_index = 0;
    dev0.rows = 2;
    dev0.cols = 3;
    dev0.data = {1.0f, 2.0f, 3.0f,
                 4.0f, 5.0f, 6.0f};

    DeviceSnapshotData dev1;
    dev1.device_index = 1;
    dev1.rows = 2;
    dev1.cols = 3;
    dev1.data = {10.0f, 20.0f, 30.0f,
                 40.0f, 50.0f, 60.0f};

    DeviceSnapshotData dev2;
    dev2.device_index = 2;
    dev2.rows = 2;
    dev2.cols = 3;
    dev2.data = {100.0f, 200.0f, 300.0f,
                 400.0f, 500.0f, 600.0f};

    snapshot.device_data.push_back(std::move(dev0));
    snapshot.device_data.push_back(std::move(dev1));
    snapshot.device_data.push_back(std::move(dev2));

    ASSERT_TRUE(snapshot.computeCombined());
    EXPECT_EQ(snapshot.combined_rows, 2);
    EXPECT_EQ(snapshot.combined_cols, 3);
    EXPECT_EQ(snapshot.combined_data,
              (std::vector<float>{111.0f, 222.0f, 333.0f,
                                  444.0f, 555.0f, 666.0f}));
}

TEST_F(Test__RankOrchestrator, TPSnapshot_PhaseSplitDecodeTreatsDenseOutputsAsReplicated)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_mock_snapshot(
        "layer0_ATTENTION_OUTPUT",
        1,
        4,
        {1.0f, 2.0f, 3.0f, 4.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_mock_snapshot(
        "layer0_ATTENTION_OUTPUT",
        1,
        4,
        {1.0f, 2.0f, 3.0f, 4.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setArchitecture("qwen35moe");

    auto plan = std::make_shared<MoERoutedExpertPlacementPlan>();
    plan->enabled = true;
    plan->topology = RoutedExpertPlacementTopology::TieredOverlay;
    plan->continuation_domain_spec.dense_tp_enabled = true;
    plan->continuation_domain_spec.dense_decode_replicated = true;
    plan->continuation_domain_spec.refreshDensePolicyFromFlags();

    RankOrchestrator::Config rank_config;
    rank_config.devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
    rank_config.weights = {0.5f, 0.5f};
    rank_config.moe_routed_expert_plan = plan;

    MockLocalTPContext::Config tp_config;
    tp_config.devices = rank_config.devices;
    tp_config.weights = rank_config.weights;

    auto orchestrator = RankOrchestrator::createForTest(
        model_ctx,
        std::move(runners),
        std::make_unique<MockLocalTPContext>(tp_config),
        rank_config);

    int token = 42;
    ASSERT_TRUE(orchestrator->forward(&token, 1));

    auto snapshot = orchestrator->getTPSnapshot("layer0_ATTENTION_OUTPUT");
    EXPECT_EQ(snapshot.mode, SnapshotShardingMode::REPLICATED);
    ASSERT_TRUE(snapshot.computeCombined());
    EXPECT_EQ(snapshot.combined_rows, 1);
    EXPECT_EQ(snapshot.combined_cols, 4);
    EXPECT_EQ(snapshot.combined_data,
              (std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f}));
}

/**
 * @brief Main decode publishes full FA/GDN replicas; explicit prefill remains TP.
 *
 * Every participant and every dense intermediate is observed through production
 * getTPSnapshot/computeCombined. Device identities are inert mock placements:
 * these tests never create CUDA/HIP contexts or execute device work. Identical
 * one-row prefill/decode shapes deliberately require the typed forward phase.
 */
TEST_F(Test__RankOrchestrator, TPSnapshot_PhaseSplitAttentionUsesTypedMainPhase)
{
    struct StageCase
    {
        const char *name;
        size_t columns;
        size_t packed_groups;
    };
    const std::vector<StageCase> stages = {
        {"Q_PROJECTION", 16, 0}, {"K_PROJECTION", 8, 0}, {"V_PROJECTION", 8, 0},
        {"Q_NORM", 8, 0}, {"K_NORM", 8, 0}, {"Q_ROPE", 8, 0}, {"K_ROPE", 8, 0},
        {"FA_GATE", 8, 0}, {"ATTENTION_CONTEXT", 8, 0}, {"ATTENTION_CONTEXT_GATED", 8, 0},
        {"QKV_PROJECTION", 32, 4}, {"GDN_Z_PROJECTION", 16, 2},
        {"GDN_ALPHA", 8, 2}, {"GDN_BETA", 8, 2}, {"GDN_CONV1D_OUTPUT", 32, 4},
        {"GDN_RECURRENCE", 16, 2}, {"GDN_DELTA_RULE_OUTPUT", 16, 2},
        {"GATED_RMSNORM", 16, 2}, {"GDN_NORM_GATE_OUTPUT", 16, 2},
    };
    for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
    for (const int degree : {2, 4})
    for (const bool declared_replication : {false, true})
    {
        SCOPED_TRACE(::testing::Message() << static_cast<int>(backend) << "/TP" << degree
                                         << "/replicated=" << declared_replication);
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        std::vector<MockDeviceGraphOrchestrator *> participants;
        RankOrchestrator::Config config;
        for (int participant = 0; participant < degree; ++participant)
        {
            auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
            participants.push_back(runner.get());
            runners.push_back(std::move(runner));
            config.devices.push_back(backend == DeviceType::CUDA ? GlobalDeviceAddress::cuda(participant) :
                backend == DeviceType::ROCm ? GlobalDeviceAddress::rocm(participant) : GlobalDeviceAddress::cpu(participant));
            config.weights.push_back(1.0f / degree);
        }
        auto model = llaminar2::test::MockModelContext::createMinimal();
        model->setArchitecture("qwen35moe");
        model->setHeadCountKV(4); // No independent replicated-GQA override at TP2/4.
        model->mockLoader().setIntParam("qwen35moe.ssm.group_count", 4);
        model->mockLoader().setIntParam("qwen35moe.ssm.time_step_rank", 8);
        model->mockLoader().setIntParam("qwen35moe.ssm.state_size", 2);
        auto plan = std::make_shared<MoERoutedExpertPlacementPlan>();
        plan->enabled = true;
        plan->topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan->continuation_domain_spec.dense_tp_enabled = true;
        plan->continuation_domain_spec.dense_decode_replicated = declared_replication;
        plan->continuation_domain_spec.refreshDensePolicyFromFlags();
        config.moe_routed_expert_plan = plan;
        config.mtp.enabled = true;
        config.mtp.draft_tokens = 3;
        config.mtp.sidecar_dense_policy = MTPSidecarDensePolicy::TensorParallel;
        MockLocalTPContext::Config tp_config;
        tp_config.devices = config.devices;
        tp_config.weights = config.weights;
        auto rank = RankOrchestrator::createForTest(model, std::move(runners),
            std::make_unique<MockLocalTPContext>(tp_config), config);

        const auto expectedValues = [](const StageCase &stage, size_t rows)
        {
            std::vector<float> expected(rows * stage.columns);
            for (size_t row = 0; row < rows; ++row)
            for (size_t column = 0; column < stage.columns; ++column)
                expected[row * stage.columns + column] = static_cast<float>(1000 * row + column + 1);
            return expected;
        };
        const auto publish = [&](const std::string &prefix, size_t rows, bool replicas)
        {
            for (const auto &stage : stages)
            for (int participant = 0; participant < degree; ++participant)
            {
                const size_t columns = replicas ? stage.columns : stage.columns / degree;
                std::vector<float> values(rows * columns);
                for (size_t row = 0; row < rows; ++row)
                for (size_t column = 0; column < columns; ++column)
                {
                    size_t global_column = column;
                    if (!replicas && stage.packed_groups)
                    {
                        const size_t local_group = columns / stage.packed_groups;
                        global_column = (column / local_group) * (stage.columns / stage.packed_groups) +
                                        participant * local_group + column % local_group;
                    }
                    else if (!replicas)
                        global_column += participant * columns;
                    values[row * columns + column] = static_cast<float>(1000 * row + global_column + 1);
                }
                participants[participant]->set_mock_snapshot(prefix + stage.name, rows, columns, std::move(values));
            }
        };
        const auto verify = [&](const std::string &prefix, size_t rows, bool replicas)
        {
            for (const auto &stage : stages)
            {
                const std::string key = prefix + stage.name;
                SCOPED_TRACE(key);
                auto snapshot = rank->getTPSnapshot(key);
                EXPECT_EQ(snapshot.mode, replicas ? SnapshotShardingMode::REPLICATED :
                    stage.packed_groups ? SnapshotShardingMode::PACKED_COLUMN_PARALLEL : SnapshotShardingMode::COLUMN_PARALLEL);
                EXPECT_EQ(snapshot.device_data.size(), static_cast<size_t>(degree));
                EXPECT_EQ(snapshot.column_groups.empty(), replicas || !stage.packed_groups);
                ASSERT_TRUE(snapshot.computeCombined());
                EXPECT_EQ(snapshot.combined_rows, rows);
                EXPECT_EQ(snapshot.combined_cols, stage.columns);
                EXPECT_EQ(snapshot.combined_data, expectedValues(stage, rows));
            }
        };
        // Same one-row shape first means explicit Prefill, then ordinary Decode.
        // Returning through a multirow prefill also proves no stale decode mode.
        const int tokens[] = {42, 43, 44};
        for (const int transaction : {0, 1, 2, 0, 1})
        {
            const bool decode = transaction == 1;
            const size_t rows = transaction == 2 ? 3 : 1;
            const bool replicas = decode && declared_replication;
            publish("layer0_", rows, replicas);
            if (decode)
                ASSERT_TRUE(rank->forward(tokens, 1));
            else
                ASSERT_TRUE(rank->forwardPrefill(tokens, static_cast<int>(rows)));
            verify("layer0_", rows, replicas);
            // Retained prefill values keep their original sharding even when
            // the most recent transaction switched to replicated decode.
            publish("PREFILL_CHUNK_0_layer0_", 3, false);
            verify("PREFILL_CHUNK_0_layer0_", 3, false);
            for (const std::string stage : {"EMBEDDING", "layer0_ATTENTION_OUTPUT", "layer0_GDN_OUTPUT"})
            {
                const std::string key = "PREFILL_CHUNK_0_" + stage;
                for (auto *participant : participants)
                    participant->set_mock_snapshot(key, 1, 8,
                        std::vector<float>(8, 4.0f / degree));
                auto snapshot = rank->getTPSnapshot(key);
                EXPECT_EQ(snapshot.mode, SnapshotShardingMode::ROW_PARALLEL);
                ASSERT_TRUE(snapshot.computeCombined());
                EXPECT_EQ(snapshot.combined_data, std::vector<float>(8, 4.0f));
            }
            // An explicit complete producer remains authoritative after the
            // scope is resolved; the schema's gathered head is not a shard.
            for (auto *participant : participants)
                participant->set_mock_snapshot("PREFILL_CHUNK_0_LM_HEAD", 1, 8,
                    std::vector<float>(8, 7.0f), SnapshotPublication::CompleteValue);
            auto head = rank->getTPSnapshot("PREFILL_CHUNK_0_LM_HEAD");
            EXPECT_EQ(head.mode, SnapshotShardingMode::REPLICATED);
            ASSERT_TRUE(head.computeCombined());
            EXPECT_EQ(head.combined_data, std::vector<float>(8, 7.0f));
        }
        // A grouped TensorParallel MTP depth retains packed/column assembly.
        publish("MTP0_", 3, false);
        verify("MTP0_", 3, false);
        // Condition scopes retain their schema classifications independently of
        // the latest main phase. Their separate grouped capture/publication
        // plumbing is outside this ordinary-decode assembly regression.
        for (const std::string prefix : {"MTP_SCALAR_CONDITION_layer0_",
                                         "MTP_REQUEST_BATCH_CONDITION_layer0_"})
        {
            publish(prefix, 3, false);
            const auto classified = rank->getSnapshotKeysWithSharding();
            for (const auto &stage : stages)
            {
                const std::string key = prefix + stage.name;
                const auto found = std::find_if(classified.begin(), classified.end(),
                    [&](const auto &entry) { return entry.first == key; });
                ASSERT_NE(found, classified.end());
                EXPECT_EQ(found->second, stage.packed_groups ?
                    SnapshotShardingMode::PACKED_COLUMN_PARALLEL : SnapshotShardingMode::COLUMN_PARALLEL);
            }
        }
        if (declared_replication)
        {
            auto divergent = expectedValues(stages[9], 1);
            divergent.front() += 1.0f;
            participants.back()->set_mock_snapshot("layer0_ATTENTION_CONTEXT_GATED", 1, 8, std::move(divergent));
            auto snapshot = rank->getTPSnapshot("layer0_ATTENTION_CONTEXT_GATED");
            EXPECT_EQ(snapshot.mode, SnapshotShardingMode::REPLICATED);
            EXPECT_FALSE(snapshot.computeCombined())
                << "Every full participant must be compared before selecting the replicated result";
        }
    }
}

/**
 * @brief Actual resident/target transactions publish Decode only on completion.
 *
 * The mocked children expose stable typed device mailbox handles and execute
 * the real rank fan-out, adoption and retirement paths without native work.
 * Pending publication, rejected input, failed fan-out and one-token Prefill
 * cannot masquerade as a completed Decode. Full FA/GDN and row-output replicas
 * are checked through production getTPSnapshot and computeCombined.
 */
TEST_F(Test__RankOrchestrator, TPSnapshot_ResidentMainConditionPublishesDecodePhase)
{
    struct StageCase { const char *name; size_t columns; size_t groups; bool row; };
    const std::vector<StageCase> stages={
        {"Q_PROJECTION",16,0,false},{"K_PROJECTION",8,0,false},{"V_PROJECTION",8,0,false},
        {"Q_NORM",8,0,false},{"K_NORM",8,0,false},{"Q_ROPE",8,0,false},{"K_ROPE",8,0,false},
        {"FA_GATE",8,0,false},{"ATTENTION_CONTEXT",8,0,false},{"ATTENTION_CONTEXT_GATED",8,0,false},
        {"QKV_PROJECTION",32,4,false},{"GDN_Z_PROJECTION",16,2,false},
        {"GDN_ALPHA",8,2,false},{"GDN_BETA",8,2,false},{"GDN_CONV1D_OUTPUT",32,4,false},
        {"GDN_RECURRENCE",16,2,false},{"GDN_DELTA_RULE_OUTPUT",16,2,false},
        {"GATED_RMSNORM",16,2,false},{"GDN_NORM_GATE_OUTPUT",16,2,false},
        {"ATTENTION_OUTPUT",8,0,true},{"FFN_DOWN",8,0,true},{"GDN_OUTPUT",8,0,true},
        {"MOE_SHARED_EXPERT_OUTPUT",8,0,true},{"MOE_SHARED_GATE_OUTPUT",8,0,true}};
    /** @brief Inert mailbox owner whose public advances publish the actual stage values. */
    class Participant final : public MockDeviceGraphOrchestrator
    {
    public:
        /** @brief Bind checked geometry without creating a backend context. */
        Participant(const std::vector<StageCase> &stages,int participant,int degree,bool replicated)
            : stages_(stages),participant_(participant),degree_(degree),replicated_(replicated) {}
        /** @brief Publish the declared sharded or replicated producer bytes. */
        void publishSnapshots(bool decode)
        {
            std::vector<float> logits(8);
            for (size_t column = 0; column < logits.size(); ++column)
                logits[column] = float((decode ? advances * 100 : 0) + column + 1);
            set_mock_logits(logits);
            if (!replicated_)
            {
                const size_t width = logits.size() / degree_;
                set_mock_logits_local(static_cast<int>(width),
                    std::vector<float>(logits.begin() + participant_ * width,
                                       logits.begin() + (participant_ + 1) * width));
            }
            const bool replicas=decode&&replicated_;
            for (const auto &stage:stages_)
            {
                const size_t columns=stage.row||replicas?stage.columns:stage.columns/degree_;
                std::vector<float> values(columns);
                for (size_t column=0;column<columns;++column)
                {
                    size_t global=column;
                    if (!stage.row&&!replicas)
                    {
                        if (stage.groups)
                        {
                            const size_t local_group=columns/stage.groups;
                            global=(column/local_group)*(stage.columns/stage.groups)+
                                participant_*local_group+column%local_group;
                        }
                        else global+=participant_*columns;
                    }
                    values[column]=float(global+1)/(stage.row&&!replicas?degree_:1);
                }
                set_mock_snapshot(std::string("layer0_")+stage.name,1,columns,std::move(values));
            }
        }
        /** @brief Token publication owns a mailbox, but does not forward a row. */
        bool publishForcedDeviceResidentConditionToken(int32_t token,int slot) override
        {
            if (slot<0) return false;
            words_[0]=token;ready_=true;++generation_;return true;
        }
        /** @brief Expose stable typed mock storage; native code never dereferences it. */
        DeviceResidentLogicalSequenceStateHandle deviceResidentLogicalSequenceState() const override
        {
            if (!ready_) return {};
            DeviceResidentLogicalSequenceStateHandle state;
            state.target_positions_device=words_.data();
            state.target_sequence_lengths_device=words_.data()+1;
            state.accepted_state_counts_device=words_.data()+2;
            state.next_condition_tokens_device=words_.data()+3;
            state.all_drafts_accepted_flags_device=words_.data()+4;
            state.stopped_flags_device=words_.data()+5;
            state.publication_ok_flags_device=words_.data()+6;
            state.request_count=1;state.device=primaryDeviceId();
            state.stream=const_cast<int *>(&stream_);state.ready_event=const_cast<int *>(&event_);
            state.live_state_epoch=1;state.publication_generation=generation_;
            return state;
        }
        /** @brief Complete the ordinary main condition using its exact current mailbox. */
        bool advanceOrdinaryMainConditionFromDeviceResidentLogicalState(
            int32_t,const DeviceResidentLogicalSequenceStateHandle &state,int request_index) override
        { return complete(state.sameMailboxAs(deviceResidentLogicalSequenceState())&&request_index==0); }
        /** @brief Complete either explicitly declared MTP main-condition purpose. */
        bool advanceMTPMainConditionFromDeviceResidentLogicalState(
            int32_t,const DeviceResidentLogicalSequenceStateHandle &state,
            MTPConditionForwardPurpose,int request_index) override
        { return complete(state.sameMailboxAs(deviceResidentLogicalSequenceState())&&request_index==0); }
        /** @brief Complete a main condition from an already published target slot. */
        bool advanceMTPMainConditionFromDeviceTargetSample(
            int32_t,int slot,MTPConditionForwardPurpose) override
        { return complete(ready_&&slot==0); }
        /** @brief Count explicit host observations of a replicated vocabulary. */
        const float *logits() const override
        {
            ++host_observations;
            return MockDeviceGraphOrchestrator::logits();
        }
        /** @brief Count explicit host observations of an actual vocabulary shard. */
        LogitsLocalInfo consumeLogitsLocalInfoForHostGather() override
        {
            ++host_observations;
            return getLogitsLocalInfo();
        }
        bool advance_ok=true;
        int advances=0;
        mutable int host_observations=0;
    private:
        /** @brief Publish snapshots only when this real child transaction succeeds. */
        bool complete(bool valid)
        {
            ++advances;
            if (!valid||!advance_ok) return false;
            publishSnapshots(true);ready_=false;return true;
        }
        const std::vector<StageCase> &stages_;
        int participant_,degree_;
        bool replicated_,ready_=false;
        std::array<int32_t,7> words_{};
        int stream_=1,event_=2;
        uint64_t generation_=0;
    };
    for (const auto backend:{DeviceType::CUDA,DeviceType::ROCm})
    for (const int degree:{2,4})
    for (const bool replicated:{false,true})
    for (const int route:{0,1,2,3,4})
    for (const bool observe_decode:{false,true})
    {
        SCOPED_TRACE(::testing::Message()<<static_cast<int>(backend)<<"/TP"<<degree
                     <<"/replicated="<<replicated<<"/route="<<route
                     <<"/observe_decode="<<observe_decode);
        RankOrchestrator::Config config;
        std::vector<std::unique_ptr<IInferenceRunner>> children;
        std::vector<Participant *> participants;
        for (int index=0;index<degree;++index)
        {
            auto child=std::make_unique<Participant>(stages,index,degree,replicated);
            child->set_vocab_size(8);
            child->set_primary_device_id(backend==DeviceType::CUDA?DeviceId::cuda(index):DeviceId::rocm(index));
            participants.push_back(child.get());children.push_back(std::move(child));
            config.devices.push_back(backend==DeviceType::CUDA?GlobalDeviceAddress::cuda(index):GlobalDeviceAddress::rocm(index));
            config.weights.push_back(1.f/degree);
        }
        auto model=llaminar2::test::MockModelContext::createMinimal();
        model->setVocabSize(8);
        model->setArchitecture("qwen35moe");model->setHeadCountKV(4);
        model->mockLoader().setIntParam("qwen35moe.ssm.group_count",4);
        model->mockLoader().setIntParam("qwen35moe.ssm.time_step_rank",8);
        model->mockLoader().setIntParam("qwen35moe.ssm.state_size",2);
        auto plan=std::make_shared<MoERoutedExpertPlacementPlan>();
        plan->enabled=true;plan->topology=RoutedExpertPlacementTopology::TieredOverlay;
        plan->continuation_domain_spec.dense_tp_enabled=true;
        plan->continuation_domain_spec.dense_decode_replicated=replicated;
        plan->continuation_domain_spec.refreshDensePolicyFromFlags();config.moe_routed_expert_plan=plan;
        MockLocalTPContext::Config tp;tp.devices=config.devices;tp.weights=config.weights;
        auto rank=RankOrchestrator::createForTest(model,std::move(children),
            std::make_unique<MockLocalTPContext>(tp),config);
        rank->setSkipLogitsGatherPrefill(false);
        rank->setSkipLogitsGatherDecode(!observe_decode);
        const auto verify_logits = [&](int offset)
        {
            const float *logits = rank->logits();
            ASSERT_NE(logits, nullptr);
            for (int column = 0; column < 8; ++column)
                EXPECT_FLOAT_EQ(logits[column], float(offset + column + 1));
        };
        const auto observation_count = [&]()
        {
            int count = 0;
            for (const auto *child : participants) count += child->host_observations;
            return count;
        };
        const auto verify=[&](bool decode)
        {
            for (const auto &stage:stages)
            {
                auto snap=rank->getTPSnapshot(std::string("layer0_")+stage.name);
                const auto mode=decode&&replicated?SnapshotShardingMode::REPLICATED:
                    stage.row?SnapshotShardingMode::ROW_PARALLEL:
                    stage.groups?SnapshotShardingMode::PACKED_COLUMN_PARALLEL:SnapshotShardingMode::COLUMN_PARALLEL;
                EXPECT_EQ(snap.mode,mode)<<stage.name;
                ASSERT_TRUE(snap.computeCombined())<<stage.name;
                ASSERT_EQ(snap.combined_rows,1u);ASSERT_EQ(snap.combined_cols,stage.columns);
                for (size_t column=0;column<stage.columns;++column)
                    EXPECT_FLOAT_EQ(snap.combined_data[column],float(column+1))<<stage.name;
            }
        };
        const auto advance=[&](int argument)
        {
            const auto state=rank->deviceResidentLogicalSequenceState();
            const auto purpose=route==1||route==3?MTPConditionForwardPurpose::SpeculativeContinuation:
                MTPConditionForwardPurpose::CommittedSerialToken;
            if (route==0) return rank->advanceOrdinaryMainConditionFromDeviceResidentLogicalState(42,state,argument);
            if (route<=2) return rank->advanceMTPMainConditionFromDeviceResidentLogicalState(42,state,purpose,argument);
            return rank->advanceMTPMainConditionFromDeviceTargetSample(42,argument,purpose);
        };
        const int token=42;
        for (auto *child:participants) child->publishSnapshots(false);
        ASSERT_TRUE(rank->forwardPrefill(&token,1));verify(false);verify_logits(0);
        const int prefill_observations = observation_count();
        ASSERT_TRUE(rank->publishForcedDeviceResidentConditionToken(token,0));
        verify(false);verify_logits(0); // Pending input has not forwarded a row.
        ASSERT_FALSE(advance(-1));verify(false);verify_logits(0);
        EXPECT_EQ(observation_count(), prefill_observations);
        for (auto *child:participants) EXPECT_EQ(child->advances,0);
        ASSERT_TRUE(advance(0));verify(true);
        if (observe_decode)
        {
            verify_logits(100);
            EXPECT_EQ(observation_count(), prefill_observations + (replicated ? 1 : degree));
        }
        else
        {
            EXPECT_THROW(rank->logits(), std::logic_error);
            EXPECT_EQ(observation_count(), prefill_observations);
        }
        for (auto *child:participants) EXPECT_EQ(child->advances,1);
        if (replicated)
        {
            // A correct phase never permits silently selecting one full replica.
            participants.back()->set_mock_snapshot("layer0_MOE_SHARED_EXPERT_OUTPUT",1,8,
                std::vector<float>(8,99.f));
            auto bad=rank->getTPSnapshot("layer0_MOE_SHARED_EXPERT_OUTPUT");
            EXPECT_EQ(bad.mode,SnapshotShardingMode::REPLICATED);EXPECT_FALSE(bad.computeCombined());
        }
        // Reset into explicit one-token prefill, then fail every actual child
        // advance: no successful completion means no new phase publication.
        for (auto *child:participants) child->publishSnapshots(false);
        ASSERT_TRUE(rank->forwardPrefill(&token,1));verify(false);verify_logits(0);
        ASSERT_TRUE(rank->publishForcedDeviceResidentConditionToken(token,0));verify(false);verify_logits(0);
        for (auto *child:participants) child->advance_ok=false;
        EXPECT_FALSE(advance(0));verify(false);
        EXPECT_THROW(rank->logits(), std::logic_error)
            << "A failed participant transaction must retire the preceding host row";
        // Partial success is equally terminal: a mixture of old and new shards
        // cannot be published as one complete vocabulary.
        for (auto *child:participants)
        {
            child->publishSnapshots(false);
            child->advance_ok=true;
        }
        ASSERT_TRUE(rank->forwardPrefill(&token,1));verify_logits(0);
        ASSERT_TRUE(rank->publishForcedDeviceResidentConditionToken(token,0));
        participants.back()->advance_ok=false;
        const int observations_before_failure=observation_count();
        EXPECT_FALSE(advance(0));
        EXPECT_THROW(rank->logits(), std::logic_error);
        EXPECT_EQ(observation_count(), observations_before_failure);
    }
}

/** @brief Every full replica, including a sole primary, must contain finite values. */
TEST_F(Test__RankOrchestrator, TPSnapshot_ReplicatedRejectsEveryNonfiniteParticipant)
{
    for (const int degree : {1, 2, 4})
    for (int invalid_participant = 0; invalid_participant < degree; ++invalid_participant)
    for (const float invalid : {std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::infinity(),
                               -std::numeric_limits<float>::infinity()})
    {
        SCOPED_TRACE(::testing::Message() << "TP" << degree << "/participant=" << invalid_participant
                                         << "/invalid=" << invalid);
        TPSnapshot snapshot;
        snapshot.mode = SnapshotShardingMode::REPLICATED;
        snapshot.tp_degree = degree;
        for (int participant = 0; participant < degree; ++participant)
        {
            DeviceSnapshotData data;
            data.device_index = participant;
            data.rows = 1;
            data.cols = 4;
            data.data = {1.0f, -2.0f, 3.0f, 4.0f};
            snapshot.device_data.push_back(std::move(data));
        }
        ASSERT_TRUE(snapshot.computeCombined());
        snapshot.device_data[static_cast<size_t>(invalid_participant)].data[2] = invalid;
        EXPECT_FALSE(snapshot.computeCombined());
        EXPECT_FALSE(snapshot.combined_valid);
        EXPECT_TRUE(snapshot.combined_data.empty());
    }
}

/**
 * @brief Replicated GQA owns one complete K/V checkpoint, not one per TP device.
 *
 * The Qwen3.5 122B topology has two KV heads and may use four TP participants.
 * Production therefore replicates K/V while continuing to shard Q by query
 * head. Exercise every semantic K/V lifetime boundary so a newly added stage
 * cannot silently reintroduce TP-degree multiplication in parity artifacts.
 */
TEST_F(
    Test__RankOrchestrator,
    TPSnapshot_RuntimeGQAOverrideTreatsEveryKVCheckpointAsReplicated)
{
    static constexpr std::array<std::string_view, 10>
        kReplicatedKVStageTypes = {
            "K_PROJECTION",
            "V_PROJECTION",
            "K_NORM",
            "K_ROPE",
            "KV_APPEND_SOURCE_K",
            "KV_APPEND_SOURCE_V",
            "KV_CACHE_K",
            "KV_CACHE_V",
            "ATTENTION_EFFECTIVE_K",
            "ATTENTION_EFFECTIVE_V",
        };
    const std::vector<float> replica = {1.0f, 2.0f, 3.0f, 4.0f};

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    for (int participant = 0; participant < 4; ++participant)
    {
        auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
        for (const std::string_view stage_type : kReplicatedKVStageTypes)
        {
            runner->set_mock_snapshot(
                "layer3_" + std::string(stage_type),
                1,
                replica.size(),
                replica);
        }
        runner->set_mock_snapshot(
            "MTP0_K_NORM", 1, replica.size(), replica);
        runner->set_mock_snapshot(
            "layer3_Q_NORM", 1, replica.size(), replica);
        runners.push_back(std::move(runner));
    }

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setArchitecture("qwen35moe");
    model_ctx->setHeadCountKV(2);

    RankOrchestrator::Config rank_config;
    rank_config.devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1),
        GlobalDeviceAddress::cuda(2),
        GlobalDeviceAddress::cuda(3),
    };
    rank_config.weights = {0.25f, 0.25f, 0.25f, 0.25f};

    MockLocalTPContext::Config tp_config;
    tp_config.devices = rank_config.devices;
    tp_config.weights = rank_config.weights;

    auto orchestrator = RankOrchestrator::createForTest(
        model_ctx,
        std::move(runners),
        std::make_unique<MockLocalTPContext>(tp_config),
        rank_config);

    for (const std::string_view stage_type : kReplicatedKVStageTypes)
    {
        const std::string key = "layer3_" + std::string(stage_type);
        SCOPED_TRACE(key);
        auto snapshot = orchestrator->getTPSnapshot(key);
        EXPECT_EQ(snapshot.mode, SnapshotShardingMode::REPLICATED);
        EXPECT_EQ(snapshot.device_data.size(), 4u);
        ASSERT_TRUE(snapshot.computeCombined());
        EXPECT_EQ(snapshot.combined_rows, 1u);
        EXPECT_EQ(snapshot.combined_cols, replica.size());
        EXPECT_EQ(snapshot.combined_data, replica)
            << "A replicated checkpoint must contribute exactly once";
    }

    auto mtp_k_norm = orchestrator->getTPSnapshot("MTP0_K_NORM");
    EXPECT_EQ(mtp_k_norm.mode, SnapshotShardingMode::REPLICATED)
        << "MTP qualifiers must retain the runtime K/V layout";
    ASSERT_TRUE(mtp_k_norm.computeCombined());
    EXPECT_EQ(mtp_k_norm.combined_data, replica);

    auto q_norm = orchestrator->getTPSnapshot("layer3_Q_NORM");
    EXPECT_EQ(q_norm.mode, SnapshotShardingMode::COLUMN_PARALLEL)
        << "Replicated GQA must not change query-head sharding";
    ASSERT_TRUE(q_norm.computeCombined());
    EXPECT_EQ(q_norm.combined_cols, replica.size() * 4u);
}

/**
 * @brief Replicated MTP dense/shared checkpoints publish exactly one full view.
 *
 * The main model remains tensor parallel, the token embedding remains
 * vocabulary parallel, and routed expert contributions remain owned by
 * ExpertOverlay.  This regression locks the runtime layout boundary that the
 * production snapshot collector must apply before comparing real-weight MTP
 * checkpoints with the Hugging Face reference.
 */
TEST_F(
    Test__RankOrchestrator,
    TPSnapshot_ReplicatedMTPSidecarPreservesIndependentAuthorities)
{
    static constexpr std::array<std::string_view, 4>
        kReplicatedDenseAndSharedStages = {
            "Q_PROJECTION",
            "ATTENTION_CONTEXT",
            "ATTENTION_OUTPUT",
            "MOE_SHARED_EXPERT_OUTPUT",
        };
    const std::vector<float> replica = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> partial0 = {10.0f, 20.0f, 30.0f, 40.0f};
    const std::vector<float> partial1 = {1.0f, 2.0f, 3.0f, 4.0f};

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    for (int participant = 0; participant < 2; ++participant)
    {
        auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
        for (const std::string_view stage_type :
             kReplicatedDenseAndSharedStages)
        {
            runner->set_mock_snapshot(
                "MTP0_" + std::string(stage_type),
                1,
                replica.size(),
                replica);
        }
        runner->set_mock_snapshot(
            "MTP0_EMBEDDING",
            1,
            partial0.size(),
            participant == 0 ? partial0 : partial1);
        runner->set_mock_snapshot(
            "MTP0_MOE_EXPERT_OUTPUT",
            1,
            partial0.size(),
            participant == 0 ? partial0 : partial1);
        runner->set_mock_snapshot(
            "layer3_Q_PROJECTION",
            1,
            partial0.size(),
            participant == 0 ? partial0 : partial1);
        runners.push_back(std::move(runner));
    }

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setArchitecture("qwen35moe");
    model_ctx->setHeadCountKV(2);

    RankOrchestrator::Config rank_config;
    rank_config.devices = {
        GlobalDeviceAddress::cuda(0),
        GlobalDeviceAddress::cuda(1),
    };
    rank_config.weights = {0.5f, 0.5f};
    rank_config.mtp.enabled = true;
    rank_config.mtp.draft_tokens = 15;
    rank_config.mtp.sidecar_dense_policy =
        MTPSidecarDensePolicy::ReplicatedPerParticipant;

    MockLocalTPContext::Config tp_config;
    tp_config.devices = rank_config.devices;
    tp_config.weights = rank_config.weights;

    auto orchestrator = RankOrchestrator::createForTest(
        model_ctx,
        std::move(runners),
        std::make_unique<MockLocalTPContext>(tp_config),
        rank_config);

    for (const std::string_view stage_type :
         kReplicatedDenseAndSharedStages)
    {
        const std::string key = "MTP0_" + std::string(stage_type);
        SCOPED_TRACE(key);
        auto snapshot = orchestrator->getTPSnapshot(key);
        EXPECT_EQ(snapshot.mode, SnapshotShardingMode::REPLICATED);
        ASSERT_TRUE(snapshot.computeCombined());
        EXPECT_EQ(snapshot.combined_rows, 1u);
        EXPECT_EQ(snapshot.combined_cols, replica.size());
        EXPECT_EQ(snapshot.combined_data, replica);
    }

    const std::vector<float> expected_sum = {
        11.0f, 22.0f, 33.0f, 44.0f};
    for (const char *key : {
             "MTP0_EMBEDDING",
             "MTP0_MOE_EXPERT_OUTPUT",
         })
    {
        SCOPED_TRACE(key);
        auto snapshot = orchestrator->getTPSnapshot(key);
        EXPECT_EQ(snapshot.mode, SnapshotShardingMode::ROW_PARALLEL);
        ASSERT_TRUE(snapshot.computeCombined());
        EXPECT_EQ(snapshot.combined_data, expected_sum);
    }

    auto main_q = orchestrator->getTPSnapshot("layer3_Q_PROJECTION");
    EXPECT_EQ(main_q.mode, SnapshotShardingMode::COLUMN_PARALLEL)
        << "the MTP placement policy must not widen the main graph";
    ASSERT_TRUE(main_q.computeCombined());
    EXPECT_EQ(main_q.combined_cols, partial0.size() + partial1.size());
}

/**
 * @brief Completed routed publications supersede shards at every TP degree.
 *
 * Exercise a nonzero rooted finalizer, replicated completion, and conflicting
 * completions. A completed row must never be summed with stale partials, but
 * declaring completeness must not hide disagreement between final publishers.
 * Mock runners make this a device-free check of the CPU/CUDA/ROCm contract.
 */
TEST_F(Test__RankOrchestrator, TPSnapshot_CompletePublicationOwnsAssembly)
{
    const std::vector<float> complete = {11.0f, 22.0f, 33.0f, 44.0f};
    for (const std::string key : {"MTP0_MOE_EXPERT_OUTPUT", "EMBEDDING",
                                 "MTP0_EMBEDDING", "MTP15_EMBEDDING",
                                 "MTP_CHAINED_DRAFT_MTP0_EMBEDDING"})
    for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
    for (int degree = 1; degree <= 8; ++degree)
    for (int completion_count : {1, degree})
    for (const bool conflict : {false, true})
    {
        SCOPED_TRACE(::testing::Message() << "key=" << key << " backend=" << static_cast<int>(backend)
            << " degree=" << degree << " completions=" << completion_count
            << " conflict=" << conflict);
        RankOrchestrator::Config config;
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        for (int i = 0; i < degree; ++i)
        {
            config.devices.push_back(
                backend == DeviceType::CPU ? GlobalDeviceAddress::cpu(i) :
                backend == DeviceType::CUDA ? GlobalDeviceAddress::cuda(i) :
                                             GlobalDeviceAddress::rocm(i));
            config.weights.push_back(1.0f / degree);
            auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
            const bool is_complete = i >= degree - completion_count;
            auto values = complete;
            if (is_complete && conflict && completion_count > 1 && i == 0)
                values[0] += 1.0f;
            if (!is_complete)
                values.assign(complete.size(), 123.0f);
            runner->set_mock_snapshot(key, 1, values.size(), values,
                is_complete ? SnapshotPublication::CompleteValue :
                              SnapshotPublication::SchemaPartition);
            runners.push_back(std::move(runner));
        }
        auto model = llaminar2::test::MockModelContext::createMinimal();
        model->setArchitecture("qwen35moe");
        MockLocalTPContext::Config tp;
        tp.devices = config.devices;
        tp.weights = config.weights;
        auto orchestrator = RankOrchestrator::createForTest(model, std::move(runners),
            std::make_unique<MockLocalTPContext>(tp), config);
        auto view = orchestrator->getSnapshotWithShape(key);
        ASSERT_TRUE(view);
        EXPECT_EQ(view.publication, SnapshotPublication::CompleteValue);
        auto snapshot = orchestrator->getTPSnapshot(key);
        EXPECT_EQ(snapshot.mode, SnapshotShardingMode::REPLICATED);
        EXPECT_EQ(snapshot.device_data.size(), static_cast<size_t>(completion_count));
        const bool agrees = !(conflict && completion_count > 1);
        EXPECT_EQ(snapshot.computeCombined(), agrees);
        if (agrees)
            EXPECT_EQ(snapshot.combined_data, complete);
    }
}

/**
 * @brief Explicit column publications override expert partial sums at TP 1..8.
 *
 * Unequal shard widths prove that assembly uses captured geometry, not a hidden
 * degree-specific split. Missing/mixed participants must not shrink or reorder
 * the diagnostic tensor. Device-free mocks exercise every backend identity.
 */
TEST_F(Test__RankOrchestrator, TPSnapshot_ExplicitColumnPartitionsOwnAssembly)
{
    enum class Fault { None, MissingParticipant, MixedPublication };
    constexpr size_t rows = 6; // Three logical tokens, two route slots each.
    for (const std::string key : {"layer0_MOE_ROUTE_CONTRIBUTIONS",
                                 "MTP15_MOE_ROUTE_CONTRIBUTIONS"})
    for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
    for (int degree = 1; degree <= 8; ++degree)
    for (const auto fault : {Fault::None, Fault::MissingParticipant, Fault::MixedPublication})
    {
        if (degree == 1 && fault != Fault::None) continue;
        SCOPED_TRACE(::testing::Message() << key << " backend=" << static_cast<int>(backend)
            << " degree=" << degree << " fault=" << static_cast<int>(fault));
        RankOrchestrator::Config config;
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        const size_t columns = degree * (degree + 1) / 2;
        std::vector<float> expected(rows * columns);
        size_t offset = 0;
        for (int i = 0; i < degree; ++i)
        {
            config.devices.push_back(backend == DeviceType::CPU ? GlobalDeviceAddress::cpu(i) :
                backend == DeviceType::CUDA ? GlobalDeviceAddress::cuda(i) : GlobalDeviceAddress::rocm(i));
            config.weights.push_back(1.0f / degree);
            auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
            const size_t local_columns = i + 1;
            std::vector<float> shard(rows * local_columns);
            for (size_t row = 0; row < rows; ++row)
                for (size_t col = 0; col < local_columns; ++col)
                    shard[row * local_columns + col] = expected[row * columns + offset + col] =
                        static_cast<float>(1 + row * columns + offset + col);
            if (i != degree - 1 || fault != Fault::MissingParticipant)
                runner->set_mock_snapshot(key, rows, local_columns, shard,
                    i == degree - 1 && fault == Fault::MixedPublication
                        ? SnapshotPublication::SchemaPartition : SnapshotPublication::ColumnPartition);
            runners.push_back(std::move(runner));
            offset += local_columns;
        }
        auto model = llaminar2::test::MockModelContext::createMinimal();
        model->setArchitecture("qwen35moe");
        MockLocalTPContext::Config tp;
        tp.devices = config.devices;
        tp.weights = config.weights;
        auto orchestrator = RankOrchestrator::createForTest(model, std::move(runners),
            std::make_unique<MockLocalTPContext>(tp), config);
        if (fault != Fault::None)
        {
            EXPECT_THROW(orchestrator->getTPSnapshot(key), std::runtime_error);
            continue;
        }
        auto snapshot = orchestrator->getTPSnapshot(key);
        EXPECT_EQ(snapshot.mode, SnapshotShardingMode::COLUMN_PARALLEL);
        ASSERT_TRUE(snapshot.computeCombined());
        EXPECT_EQ(snapshot.combined_rows, rows);
        EXPECT_EQ(snapshot.combined_cols, columns);
        EXPECT_EQ(snapshot.combined_data, expected);
    }
}

TEST_F(Test__RankOrchestrator, TPSnapshot_PhaseSplitDecodeKeepsMoECombinedOutputReplicated)
{
    auto runner0 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner0_ptr = runner0.get();
    runner0_ptr->set_mock_snapshot(
        "layer0_MOE_COMBINED_OUTPUT",
        1,
        4,
        {11.0f, 22.0f, 33.0f, 44.0f});

    auto runner1 = std::make_unique<MockDeviceGraphOrchestrator>();
    auto *runner1_ptr = runner1.get();
    runner1_ptr->set_mock_snapshot(
        "layer0_MOE_COMBINED_OUTPUT",
        1,
        4,
        {11.0f, 22.0f, 33.0f, 44.0f});

    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    runners.push_back(std::move(runner0));
    runners.push_back(std::move(runner1));

    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    model_ctx->setArchitecture("qwen35moe");

    auto plan = std::make_shared<MoERoutedExpertPlacementPlan>();
    plan->enabled = true;
    plan->topology = RoutedExpertPlacementTopology::TieredOverlay;
    plan->continuation_domain_spec.dense_tp_enabled = true;
    plan->continuation_domain_spec.dense_decode_replicated = true;
    plan->continuation_domain_spec.refreshDensePolicyFromFlags();

    RankOrchestrator::Config rank_config;
    rank_config.devices = {GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)};
    rank_config.weights = {0.5f, 0.5f};
    rank_config.moe_routed_expert_plan = plan;

    MockLocalTPContext::Config tp_config;
    tp_config.devices = rank_config.devices;
    tp_config.weights = rank_config.weights;

    auto orchestrator = RankOrchestrator::createForTest(
        model_ctx,
        std::move(runners),
        std::make_unique<MockLocalTPContext>(tp_config),
        rank_config);

    int token = 42;
    ASSERT_TRUE(orchestrator->forward(&token, 1));

    auto snapshot = orchestrator->getTPSnapshot("layer0_MOE_COMBINED_OUTPUT");
    EXPECT_EQ(snapshot.mode, SnapshotShardingMode::REPLICATED);
    ASSERT_TRUE(snapshot.computeCombined());
    EXPECT_EQ(snapshot.combined_rows, 1);
    EXPECT_EQ(snapshot.combined_cols, 4);
    EXPECT_EQ(snapshot.combined_data,
              (std::vector<float>{11.0f, 22.0f, 33.0f, 44.0f}));
}

TEST_F(Test__RankOrchestrator, TPSnapshot_RowParallel_RejectsMismatchedPartialShapes)
{
    TPSnapshot snapshot;
    snapshot.key = "layer0_FFN_DOWN";
    snapshot.mode = SnapshotShardingMode::ROW_PARALLEL;
    snapshot.tp_degree = 2;

    DeviceSnapshotData dev0;
    dev0.device_index = 0;
    dev0.rows = 1;
    dev0.cols = 4;
    dev0.data = {1.0f, 2.0f, 3.0f, 4.0f};

    DeviceSnapshotData dev1;
    dev1.device_index = 1;
    dev1.rows = 2;
    dev1.cols = 2;
    dev1.data = {5.0f, 6.0f, 7.0f, 8.0f};

    snapshot.device_data.push_back(std::move(dev0));
    snapshot.device_data.push_back(std::move(dev1));

    EXPECT_FALSE(snapshot.computeCombined());
    EXPECT_FALSE(snapshot.combined_valid);
    EXPECT_TRUE(snapshot.combined_data.empty());
    EXPECT_EQ(snapshot.combined_rows, 0);
    EXPECT_EQ(snapshot.combined_cols, 0);
}

TEST_F(Test__RankOrchestrator, TPSnapshot_UnknownShardingRejectsMultiDeviceCombination)
{
    TPSnapshot snapshot;
    snapshot.key = "layer0_UNDECLARED_DEBUG_KEY";
    snapshot.mode = SnapshotShardingMode::UNKNOWN;
    snapshot.tp_degree = 2;

    DeviceSnapshotData dev0;
    dev0.device_index = 0;
    dev0.rows = 1;
    dev0.cols = 2;
    dev0.data = {1.0f, 2.0f};

    DeviceSnapshotData dev1;
    dev1.device_index = 1;
    dev1.rows = 1;
    dev1.cols = 2;
    dev1.data = {3.0f, 4.0f};

    snapshot.device_data.push_back(std::move(dev0));
    snapshot.device_data.push_back(std::move(dev1));

    EXPECT_FALSE(snapshot.computeCombined());
    EXPECT_FALSE(snapshot.combined_valid);
    EXPECT_TRUE(snapshot.combined_data.empty());
    EXPECT_EQ(snapshot.combined_rows, 0);
    EXPECT_EQ(snapshot.combined_cols, 0);
}

TEST_F(Test__RankOrchestrator, TPSnapshot_RootOnlyRequiresExactlyOnePublisher)
{
    TPSnapshot snapshot;
    snapshot.key = "layer0_MOE_CANONICAL_PUBLICATION_REDUCE_TO_ROOT";
    snapshot.mode = SnapshotShardingMode::ROOT_ONLY;
    snapshot.tp_degree = 2;

    DeviceSnapshotData root;
    root.device_index = 1;
    root.rows = 1;
    root.cols = 4;
    root.data = {1.0f, 2.0f, 3.0f, 4.0f};
    snapshot.device_data.push_back(root);

    ASSERT_TRUE(snapshot.computeCombined());
    EXPECT_EQ(snapshot.combined_data, root.data);

    snapshot.combined_valid = false;
    snapshot.device_data.push_back(root);
    EXPECT_FALSE(snapshot.computeCombined())
        << "A rooted collective must not expose two authoritative outputs";
    EXPECT_TRUE(snapshot.combined_data.empty());
    EXPECT_EQ(snapshot.combined_rows, 0u);
    EXPECT_EQ(snapshot.combined_cols, 0u);
}

TEST_F(Test__RankOrchestrator, TPSnapshot_MTPQualifiersPreserveSchemaLayout)
{
    StageShardingConfig sharding = {
        {"FFN_NORM", SnapshotShardingMode::REPLICATED},
        {"MOE_EXPERT_OUTPUT", SnapshotShardingMode::ROW_PARALLEL},
        {"MTP_TERMINAL_HIDDEN_ROW_SELECT", SnapshotShardingMode::REPLICATED},
    };

    EXPECT_TRUE(isMTPDepthQualifiedSnapshot("MTP0_FFN_NORM"));
    EXPECT_TRUE(isMTPDepthQualifiedSnapshot(
        "MTP_DECODE_SIDECAR_DEVICE_TARGET_TOKEN_LIVE_POSITION_MTP2_MOE_EXPERT_OUTPUT"));
    EXPECT_FALSE(isMTPDepthQualifiedSnapshot(
        "MTP_REQUEST_BATCH_CONDITION_LM_HEAD"));
    EXPECT_EQ(
        getStageShardingMode(
            "MTP_DECODE_SIDECAR_DEVICE_TARGET_TOKEN_LIVE_POSITION_MTP0_FFN_NORM",
            sharding),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        getStageShardingMode(
            "MTP_DECODE_SIDECAR_CHAIN_DEVICE_TOKEN_LIVE_POSITION_MTP2_MOE_EXPERT_OUTPUT",
            sharding),
        SnapshotShardingMode::ROW_PARALLEL);
    EXPECT_EQ(
        getStageShardingMode(
            "MTP_DECODE_SIDECAR_MTP_TERMINAL_HIDDEN_ROW_SELECT",
            sharding),
        SnapshotShardingMode::REPLICATED);
}

/** @brief Numbered chunk scopes preserve stage layout and reject malformed keys. */
TEST_F(Test__RankOrchestrator, TPSnapshot_PrefillChunkScopePreservesSchemaLayout)
{
    const StageShardingConfig sharding = {
        {"FINAL_NORM", SnapshotShardingMode::REPLICATED},
        {"LM_HEAD", SnapshotShardingMode::GATHERED},
        {"GDN_OUTPUT", SnapshotShardingMode::ROW_PARALLEL},
        {"QKV_PROJECTION", SnapshotShardingMode::PACKED_COLUMN_PARALLEL},
    };
    for (const std::string chunk : {"0", "12", "184467440737095516160"})
    {
        const std::string prefix = "PREFILL_CHUNK_" + chunk + "_";
        for (const auto &[stage, mode] : sharding)
        {
            EXPECT_EQ(getStageShardingMode(prefix + stage, sharding), mode);
            EXPECT_EQ(getStageShardingMode(prefix + "layer17_" + stage, sharding), mode);
            EXPECT_EQ(getStageShardingMode(prefix + "LAYER17_" + stage, sharding), mode);
        }
        EXPECT_EQ(getStageShardingMode(prefix + "UNKNOWN_STAGE", sharding),
                  SnapshotShardingMode::UNKNOWN);
    }
    for (const std::string malformed : {
             "PREFILL_CHUNK_FINAL_NORM", "PREFILL_CHUNK__FINAL_NORM",
             "PREFILL_CHUNK_-1_FINAL_NORM", "PREFILL_CHUNK_1x_FINAL_NORM",
             "PREFILL_CHUNK_1", "PREFILL_CHUNK_1_",
             "prefix_PREFILL_CHUNK_1_FINAL_NORM", "prefill_chunk_1_FINAL_NORM"})
    {
        EXPECT_EQ(prefillChunkSnapshotSemanticStageOffset(malformed), std::string_view::npos);
        EXPECT_EQ(extractStageType(malformed), malformed);
        EXPECT_EQ(getStageShardingMode(malformed, sharding), SnapshotShardingMode::UNKNOWN);
    }
}

/**
 * @brief Capture spelling must not change a layer checkpoint's TP contract.
 */
TEST_F(Test__RankOrchestrator, TPSnapshot_LayerPrefixGrammarIsCaseInsensitive)
{
    StageShardingConfig sharding = {
        {"MOE_CANONICAL_PUBLICATION_BROADCAST",
         SnapshotShardingMode::REPLICATED},
    };

    EXPECT_EQ(
        extractStageType("layer17_MOE_CANONICAL_PUBLICATION_BROADCAST"),
        "MOE_CANONICAL_PUBLICATION_BROADCAST");
    EXPECT_EQ(
        extractStageType("LAYER17_MOE_CANONICAL_PUBLICATION_BROADCAST"),
        "MOE_CANONICAL_PUBLICATION_BROADCAST");
    EXPECT_EQ(
        getStageShardingMode(
            "LAYER17_MOE_CANONICAL_PUBLICATION_BROADCAST", sharding),
        SnapshotShardingMode::REPLICATED);

    EXPECT_EQ(extractStageType("LAYER_MALFORMED"), "LAYER_MALFORMED")
        << "Only the typed layer<digits>_ grammar may be stripped";
    EXPECT_EQ(extractStageType("layered_ATTENTION_CONTEXT"),
              "layered_ATTENTION_CONTEXT");
}

TEST_F(Test__RankOrchestrator, TPSnapshot_SchemaFamiliesResolveByLongestPrefix)
{
    StageShardingConfig sharding = {
        {"ATTENTION_DEVICE_*", SnapshotShardingMode::COLUMN_PARALLEL},
        {"ATTENTION_DEVICE_KV_COUNT_REQUEST_*", SnapshotShardingMode::REPLICATED},
    };

    EXPECT_EQ(
        getStageShardingMode(
            "layer3_ATTENTION_DEVICE_KV_COUNT_REQUEST_11",
            sharding),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        getStageShardingMode(
            "layer3_ATTENTION_DEVICE_OTHER",
            sharding),
        SnapshotShardingMode::COLUMN_PARALLEL);
    EXPECT_EQ(
        getStageShardingMode(
            "layer3_ATTENTION_CONTEXT",
            sharding),
        SnapshotShardingMode::UNKNOWN);
}

/**
 * @brief Materialized MTP publication graph identities retain replicated data.
 */
TEST_F(Test__RankOrchestrator, TPSnapshot_MTPPublicationFamiliesResolveByGeometry)
{
    StageShardingConfig sharding = {
        {"MTP_TERMINAL_HIDDEN_CONTIGUOUS_ROWS_*",
         SnapshotShardingMode::REPLICATED},
        {"MTP_TERMINAL_HIDDEN_DEVICE_ACCEPTED_ROWS_*",
         SnapshotShardingMode::REPLICATED},
        {"MTP_TERMINAL_HIDDEN_REQUEST_ROWS_*",
         SnapshotShardingMode::REPLICATED},
    };

    EXPECT_EQ(
        getStageShardingMode("MTP_TERMINAL_HIDDEN_CONTIGUOUS_ROWS_3", sharding),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        getStageShardingMode("MTP_TERMINAL_HIDDEN_DEVICE_ACCEPTED_ROWS_2", sharding),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        getStageShardingMode("MTP_TERMINAL_HIDDEN_REQUEST_ROWS_4", sharding),
        SnapshotShardingMode::REPLICATED);
}

TEST_F(Test__RankOrchestrator, TPSnapshot_LegacyEmbeddingShardingDistinguishesPreAndPostAllreduce)
{
    /**
     * Vocab-parallel embedding produces participant-local partial rows before
     * the explicit embedding allreduce.  The legacy sharding helper is still
     * used by some low-level snapshot tests, so it must carry the same semantic
     * split as the model schema contract.
     */
    EXPECT_EQ(getStageShardingMode("EMBEDDING"),
              SnapshotShardingMode::ROW_PARALLEL);
    EXPECT_EQ(getStageShardingMode("EMBEDDING_ALLREDUCED"),
              SnapshotShardingMode::REPLICATED);
}

TEST_F(Test__RankOrchestrator, TPSnapshot_Replicated_SingleRowMultipleDevices)
{
    // Test case: Replicated stage (same output on all devices)
    // Each device has full [1, 896] output

    TPSnapshot snapshot;
    snapshot.key = "layer0_ATTN_NORM";
    snapshot.mode = SnapshotShardingMode::REPLICATED;
    snapshot.tp_degree = 2;

    const size_t total_cols = 896;

    DeviceSnapshotData dev0;
    dev0.device_index = 0;
    dev0.rows = 1;
    dev0.cols = total_cols;
    dev0.global_start_col = 0;
    dev0.global_total_cols = total_cols;
    dev0.data.resize(total_cols, 3.14f);

    DeviceSnapshotData dev1;
    dev1.device_index = 1;
    dev1.rows = 1;
    dev1.cols = total_cols;
    dev1.global_start_col = 0;
    dev1.global_total_cols = total_cols;
    dev1.data.resize(total_cols, 3.14f); // Same data as dev0

    snapshot.device_data.push_back(std::move(dev0));
    snapshot.device_data.push_back(std::move(dev1));

    ASSERT_TRUE(snapshot.computeCombined());
    EXPECT_EQ(snapshot.combined_rows, 1);
    EXPECT_EQ(snapshot.combined_cols, total_cols);

    // For replicated, should just use first device's data
    EXPECT_FLOAT_EQ(snapshot.combined_data[0], 3.14f);
}

TEST_F(Test__RankOrchestrator, TPSnapshot_Replicated_RejectsDivergentReplicaPayloads)
{
    /**
     * Replicated snapshots are often post-collective tensors.  Accepting device
     * zero without checking the other participants can hide the exact class of
     * allreduce and graph-publication defects that snapshot diagnostics are
     * supposed to expose.
     */
    TPSnapshot snapshot;
    snapshot.key = "layer0_ATTENTION_OUTPUT_ALLREDUCED";
    snapshot.mode = SnapshotShardingMode::REPLICATED;
    snapshot.tp_degree = 2;

    DeviceSnapshotData dev0;
    dev0.device_index = 0;
    dev0.rows = 1;
    dev0.cols = 4;
    dev0.data = {1.0f, 2.0f, 3.0f, 4.0f};

    DeviceSnapshotData dev1;
    dev1.device_index = 1;
    dev1.rows = 1;
    dev1.cols = 4;
    dev1.data = {1.0f, 2.0f, 30.0f, 4.0f};

    snapshot.device_data.push_back(std::move(dev0));
    snapshot.device_data.push_back(std::move(dev1));

    EXPECT_FALSE(snapshot.computeCombined());
    EXPECT_FALSE(snapshot.combined_valid);
    EXPECT_TRUE(snapshot.combined_data.empty());
    EXPECT_EQ(snapshot.combined_rows, 0);
    EXPECT_EQ(snapshot.combined_cols, 0);
}

/**
 * @brief Main decode full-vocabulary embedding snapshots retain one complete row.
 *
 * Full dense replication and embedding-only mirroring are independent declared
 * policies. Same-shaped one-token Prefill and ordinary sharded TP stay additive.
 * Backend tags are inert mock identities; this regression never opens a GPU.
 */
TEST_F(Test__RankOrchestrator, TPSnapshot_PhaseSplitEmbeddingUsesTypedMainNamespace)
{
    enum class Placement { Sharded, ReplicatedDense, MirroredEmbeddingOnly, TPDisabled };
    const std::vector<float> expected{1.25f, -2.5f, 3.75f, -4.0f};
    for (const auto backend : {DeviceType::CUDA, DeviceType::ROCm})
    for (const int degree : {2, 4})
    for (const bool mtp_enabled : {false, true})
    for (const auto placement : {Placement::Sharded, Placement::ReplicatedDense,
                                Placement::MirroredEmbeddingOnly, Placement::TPDisabled})
    {
        const bool dense_tp = placement != Placement::TPDisabled;
        const bool replicated_dense = placement == Placement::ReplicatedDense || placement == Placement::TPDisabled;
        const bool mirrored_embedding_only = placement == Placement::MirroredEmbeddingOnly;
        const bool full_embedding = dense_tp && (replicated_dense || mirrored_embedding_only);
        SCOPED_TRACE(::testing::Message() << "backend=" << static_cast<int>(backend)
            << " degree=" << degree << " mtp_enabled=" << mtp_enabled
            << " placement=" << static_cast<int>(placement));
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        std::vector<MockDeviceGraphOrchestrator *> participants;
        RankOrchestrator::Config config;
        for (int participant = 0; participant < degree; ++participant)
        {
            auto runner = std::make_unique<MockDeviceGraphOrchestrator>();
            participants.push_back(runner.get());
            runners.push_back(std::move(runner));
            config.devices.push_back(backend == DeviceType::CUDA
                ? GlobalDeviceAddress::cuda(participant) : GlobalDeviceAddress::rocm(participant));
            config.weights.push_back(1.0f / degree);
        }
        auto model = llaminar2::test::MockModelContext::createMinimal();
        model->setArchitecture("qwen35moe");
        model->setHeadCountKV(4);
        auto plan = std::make_shared<MoERoutedExpertPlacementPlan>();
        plan->enabled = true;
        plan->topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan->continuation_domain_spec.dense_tp_enabled = dense_tp;
        plan->continuation_domain_spec.dense_decode_replicated = replicated_dense;
        plan->continuation_domain_spec.dense_decode_mirrored_embedding = mirrored_embedding_only;
        plan->continuation_domain_spec.refreshDensePolicyFromFlags();
        config.moe_routed_expert_plan = plan;
        // Disabled uses the actual campaign default; enabled additionally covers
        // the admitted MTP envelope without changing ordinary-main semantics.
        config.mtp.enabled = mtp_enabled;
        if (mtp_enabled)
        {
            config.mtp.draft_tokens = 3;
            config.mtp.sidecar_dense_policy = MTPSidecarDensePolicy::ReplicatedPerParticipant;
        }
        MockLocalTPContext::Config tp_config;
        tp_config.devices = config.devices;
        tp_config.weights = config.weights;
        auto rank = RankOrchestrator::createForTest(model, std::move(runners),
            std::make_unique<MockLocalTPContext>(tp_config), config);
        /**
         * @brief Publish actual replica or vocabulary-partial mock bytes.
         * @param key Exact semantic namespace under test.
         * @param replicas Whether every participant owns the full value.
         * @param publication Explicit finalizer authority, if one exists.
         */
        const auto publish = [&](const std::string &key, bool replicas,
            SnapshotPublication publication = SnapshotPublication::SchemaPartition)
        {
            for (auto *participant : participants)
            {
                auto values = expected;
                if (!replicas)
                    for (auto &value : values) value /= degree;
                participant->set_mock_snapshot(key, 1, expected.size(), std::move(values), publication);
            }
        };
        /**
         * @brief Exercise real typed assembly and require each element exactly once.
         * @param key Published checkpoint whose producer authority is under test.
         * @param replicas Expected typed assembly mode.
         */
        const auto verify = [&](const std::string &key, bool replicas)
        {
            auto snapshot = rank->getTPSnapshot(key);
            EXPECT_EQ(snapshot.mode, replicas ? SnapshotShardingMode::REPLICATED
                                             : SnapshotShardingMode::ROW_PARALLEL);
            EXPECT_EQ(snapshot.device_data.size(), static_cast<size_t>(degree));
            ASSERT_TRUE(snapshot.computeCombined());
            EXPECT_EQ(snapshot.combined_rows, 1u);
            EXPECT_EQ(snapshot.combined_cols, expected.size());
            EXPECT_EQ(snapshot.combined_data, expected);
        };
        const int token = 42;
        // Same shape, alternating actual phases: stale Decode must not change Prefill1.
        for (const bool decode : {false, true, false, true})
        {
            publish("EMBEDDING", decode && full_embedding);
            if (decode) ASSERT_TRUE(rank->forward(&token, 1));
            else ASSERT_TRUE(rank->forwardPrefill(&token, 1));
            verify("EMBEDDING", decode && full_embedding);
        }
        if (full_embedding)
        {
            // Compare every nonprimary replica; selecting rank0 would hide these errors.
            for (int peer = 1; peer < degree; ++peer)
            {
                publish("EMBEDDING", true);
                auto divergent = expected;
                divergent.front() += 1.0f;
                participants[peer]->set_mock_snapshot("EMBEDDING", 1, expected.size(), std::move(divergent));
                auto snapshot = rank->getTPSnapshot("EMBEDDING");
                EXPECT_EQ(snapshot.mode, SnapshotShardingMode::REPLICATED);
                EXPECT_FALSE(snapshot.computeCombined());
            }
        }
        // A mirrored embedding alone must not reclassify dense attention partials.
        publish("layer0_ATTENTION_OUTPUT", replicated_dense && dense_tp);
        verify("layer0_ATTENTION_OUTPUT", replicated_dense && dense_tp);
        // The exact ordinary main global namespace is the only new policy target.
        // MTP vocabulary and request/scalar condition snapshots keep their schema.
        for (const std::string key : {"MTP0_EMBEDDING", "MTP2_EMBEDDING",
                "MTP_SCALAR_CONDITION_EMBEDDING", "MTP_REQUEST_BATCH_CONDITION_EMBEDDING",
                "MTP_SCALAR_CONDITION_MTP0_EMBEDDING", "layer0_EMBEDDING"})
        {
            publish(key, false);
            verify(key, false);
        }
        // A real prefill allreduce finalizer remains complete in either placement.
        ASSERT_TRUE(rank->forwardPrefill(&token, 1));
        publish("EMBEDDING", true, SnapshotPublication::CompleteValue);
        verify("EMBEDDING", true);
    }
}

/**
 * @brief Retained heads use historical ownership and never current decode logits.
 *
 * Mock children own real CPU FP32 local tensors; production forward fills the
 * rank's ordinary gatherer with deliberately different values. No device API
 * or model weights are needed to reproduce the temporal ownership defect.
 */
TEST_F(Test__RankOrchestrator, TPSnapshot_RetainedPrefillHeadNeverUsesCurrentGatherer)
{
    for (const int degree : {2, 4})
    for (const SnapshotPublication publication : {
             SnapshotPublication::CompleteValue,
             SnapshotPublication::ColumnPartition,
             SnapshotPublication::SchemaPartition})
    for (const auto policy : {MTPTerminalHeadPolicy::VocabularySharded,
                              MTPTerminalHeadPolicy::MirroredFullVocabulary})
    {
        SCOPED_TRACE(::testing::Message() << "TP" << degree << "/publication="
            << static_cast<int>(publication) << "/policy=" << static_cast<int>(policy));
        MockDeviceGraphOrchestrator::Config child_config;
        child_config.vocab_size = 4;
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        std::vector<MockDeviceGraphOrchestrator *> children;
        const std::vector<float> historical{101.0f, 102.0f, 103.0f, 104.0f};
        const std::string key = "PREFILL_CHUNK_3_LM_HEAD";
        for (int participant = 0; participant < degree; ++participant)
        {
            auto child = std::make_unique<MockDeviceGraphOrchestrator>(child_config);
            child->set_primary_device_id(DeviceId::cuda(participant));
            child->set_mock_logits_local(4 / degree, std::vector<float>(4 / degree, 1.0f));
            const size_t columns = publication == SnapshotPublication::ColumnPartition
                ? 4 / degree : 4;
            const size_t offset = publication == SnapshotPublication::ColumnPartition
                ? participant * columns : 0;
            child->set_mock_snapshot(key, 1, columns,
                std::vector<float>(historical.begin() + offset,
                                   historical.begin() + offset + columns), publication);
            children.push_back(child.get());
            runners.push_back(std::move(child));
        }
        auto model = llaminar2::test::MockModelContextBuilder()
            .usePreset(llaminar2::test::ModelPreset::MINIMAL).setVocabSize(4).build();
        model->setArchitecture("qwen35moe");
        auto config = makeRankConfigForRunnerCount(degree);
        config.mtp.terminal_head_policy = policy;
        auto rank = RankOrchestrator::createForTest(std::move(model), std::move(runners),
            makeTPContextForRunnerCount(degree), config);
        rank->setSkipLogitsGatherDecode(false);
        const int32_t token = 17;
        for (const float current : {7.0f, 19.0f})
        {
            for (auto *child : children)
                child->set_mock_logits_local(4 / degree, std::vector<float>(4 / degree, current));
            ASSERT_TRUE(rank->forward(&token, 1));
            // Preserve the existing unscoped API: it exposes the CURRENT gather.
            auto live = rank->getTPSnapshot("LM_HEAD");
            ASSERT_TRUE(live.computeCombined());
            EXPECT_EQ(live.combined_data, std::vector<float>(4, current));
            if (publication == SnapshotPublication::SchemaPartition &&
                policy == MTPTerminalHeadPolicy::VocabularySharded)
            {
                EXPECT_THROW(rank->getTPSnapshot(key), std::runtime_error);
                continue;
            }
            auto retained = rank->getTPSnapshot(key);
            EXPECT_EQ(retained.mode, publication == SnapshotPublication::ColumnPartition
                ? SnapshotShardingMode::COLUMN_PARALLEL : SnapshotShardingMode::REPLICATED);
            EXPECT_EQ(retained.device_data.size(), static_cast<size_t>(degree));
            ASSERT_TRUE(retained.computeCombined());
            EXPECT_EQ(retained.combined_rows, 1u);
            EXPECT_EQ(retained.combined_cols, 4u);
            EXPECT_EQ(retained.combined_data, historical);
        }
        if (publication == SnapshotPublication::SchemaPartition &&
            policy == MTPTerminalHeadPolicy::MirroredFullVocabulary)
        {
            // Declared replication never licenses omission or disagreement.
            children.back()->set_mock_snapshot(key, 1, 4, std::vector<float>(4, -9.0f));
            auto disagreement = rank->getTPSnapshot(key);
            EXPECT_FALSE(disagreement.computeCombined());
            children.back()->set_mock_snapshot(key, 0, 0, {});
            EXPECT_THROW(rank->getTPSnapshot(key), std::runtime_error);
        }
    }
}

namespace
{
/** @brief Host-only DGO fixture retaining the actual graph configuration used by production snapshot dispatch. */
class QueryKVSnapshotOwner final : public DeviceGraphOrchestrator
{
public:
    /**
     * @brief Retain producer geometry without initialization, weights, backend access or cache allocation.
     * @param config Actual graph metadata used by Rank snapshot geometry dispatch.
     * @param member Original physical participant identity.
     */
    QueryKVSnapshotOwner(const GraphConfig &config, DeviceId member)
        : DeviceGraphOrchestrator(std::make_shared<QwenStandardGraph>(config)), member_(member) {}
    /** @return Original participant identity independently of any GPU execution state. */
    DeviceId primaryDeviceId() const override { return member_; }
    /**
     * @brief Read the retained host fixture publication without observing execution state.
     * @param key Original semantic transaction key.
     * @return Exact immutable publication, or an absent result.
     */
    SnapshotInfo getSnapshotWithShape(const std::string &key) const override
    {
        const auto it = values.find(key);
        if (it == values.end()) return {};
        return {.data = it->second.data(), .size = it->second.size(), .rows = 3,
            .cols = it->second.size() / 3, .publication = publication};
    }
    std::unordered_map<std::string, std::vector<float>> values;
    SnapshotPublication publication = SnapshotPublication::SchemaPartition;
private:
    DeviceId member_;
};
/** @brief Retained source owner and original participant handles used by adversarial snapshot regressions. */
struct QueryKVSnapshotRank
{
    std::unique_ptr<RankOrchestrator> rank;
    std::vector<QueryKVSnapshotOwner *> owners;
};
/**
 * @brief Construct the real rank consumer with nonordinal members and original producer head intervals.
 * @param degree Canonical participant count1..8.
 * @param first_layer Absolute first owned PP layer; default0 is the original full test model.
 * @param local_layers Actual number of owned layers.
 * @param total_layers Original global source layer count.
 * @return Real orchestration owner plus borrowed host-only producer handles.
 */
QueryKVSnapshotRank makeQueryKVSnapshotRank(int degree, int first_layer = 0, int local_layers = 4, int total_layers = 4)
{
    RankOrchestrator::Config rank_config;
    std::vector<DeviceId> members;
    for (int rank = 0; rank < degree; ++rank)
    {
        members.push_back(DeviceId::rocm(degree - 1 - rank));
        rank_config.devices.push_back(GlobalDeviceAddress::rocm(degree - 1 - rank));
        rank_config.weights.push_back(1.f / degree);
    }
    rank_config.mtp.enabled = true; rank_config.mtp.draft_tokens = 1;
    rank_config.mtp.sidecar_dense_policy = MTPSidecarDensePolicy::ReplicatedPerParticipant;
    auto tp = std::make_shared<TensorParallelConfig>(TensorParallelConfig::equalSplit(degree, 24, 2, 10240, 248320,
        members, KVHeadCoveragePolicy::QueryInterval,
        QueryHeadPartitionDeclaration::fromOriginalConsumers(24, {{16, 48}})));
    QueryKVSnapshotRank result;
    std::vector<std::unique_ptr<IInferenceRunner>> runners;
    for (int participant = 0; participant < degree; ++participant)
    {
        const auto &a = tp->forRank(participant);
        GraphConfig config; config.tp_config = tp; config.local_rank = participant; config.tp_device_idx = participant;
        config.n_heads = 24; config.n_kv_heads = 2; config.head_dim = 2;
        config.n_layers = local_layers; config.total_n_layers = total_layers; config.pp_layer_offset = first_layer;
        config.layer_head_dim = std::vector<int>(static_cast<size_t>(total_layers), 2);
        if (first_layer > 0) config.layer_head_dim[static_cast<size_t>(first_layer - 1)] = 4; // Wrong local rebasing must fail.

        config.head_start = a.head_start; config.local_n_heads = a.head_count; config.local_n_kv_heads = a.kv_head_count;
        auto owner = std::make_unique<QueryKVSnapshotOwner>(config, members[participant]);
        for (const auto stage : {"K_PROJECTION", "V_PROJECTION", "K_NORM", "K_ROPE", "KV_APPEND_SOURCE_K", "KV_APPEND_SOURCE_V",
                                "KV_CACHE_K", "KV_CACHE_V", "ATTENTION_EFFECTIVE_K", "ATTENTION_EFFECTIVE_V", "ATTENTION_EFFECTIVE_K_ROW0"})
        {
            std::vector<float> data;
            for (int row = 0; row < 3; ++row) for (int head = a.kv_head_start; head < a.kvHeadEnd(); ++head)
            { data.push_back(float(100 * row + 10 * head + 1)); data.push_back(float(100 * row + 10 * head + 2)); }
            const auto key = "layer3_" + std::string(stage);
            owner->values[key] = data;
            owner->values["PREFILL_CHUNK_0_" + key] = data;
            owner->values["MTP_SCALAR_CONDITION_" + key] = data;
        }
        owner->values["MTP0_K_PROJECTION"] = {1,2,11,12,101,102,111,112,201,202,211,212};
        result.owners.push_back(owner.get()); runners.push_back(std::move(owner));
    }
    auto model = llaminar2::test::MockModelContext::createMinimal();
    model->setArchitecture("qwen35moe"); model->setHeadCountKV(2);
    MockLocalTPContext::Config context; context.devices = rank_config.devices; context.weights = rank_config.weights;
    result.rank = RankOrchestrator::createForTest(model, std::move(runners), std::make_unique<MockLocalTPContext>(context), rank_config);
    return result;
}
}
/** @test Real rank assembly checks each subset replica and reconstructs original full heads for every count1..8. */
TEST_F(Test__RankOrchestrator, TPSnapshot_QueryKVUsesActualProducerIntervalsEveryDegree)
{
    const std::vector<float> expected = {1,2,11,12,101,102,111,112,201,202,211,212};
    for (int degree = 1; degree <= 8; ++degree)
    {
        SCOPED_TRACE(degree);
        auto fixture = makeQueryKVSnapshotRank(degree);
        for (const auto stage : {"K_PROJECTION", "V_PROJECTION", "K_NORM", "K_ROPE", "KV_APPEND_SOURCE_K", "KV_APPEND_SOURCE_V",
                                "KV_CACHE_K", "KV_CACHE_V", "ATTENTION_EFFECTIVE_K", "ATTENTION_EFFECTIVE_V", "ATTENTION_EFFECTIVE_K_ROW0"})
        for (const auto prefix : {"", "PREFILL_CHUNK_0_", "MTP_SCALAR_CONDITION_"})
        {
            const auto key = std::string(prefix) + "layer3_" + stage;
            SCOPED_TRACE(key);
            auto value = fixture.rank->getTPSnapshot(key);
            EXPECT_EQ(value.mode, SnapshotShardingMode::PACKED_COLUMN_PARALLEL);
            ASSERT_EQ(value.column_groups.size(), 2u);
            for (int participant = 0; participant < degree; ++participant)
            {
                EXPECT_EQ(value.device_data[participant].device_index, participant);
                EXPECT_EQ(value.device_data[participant].device_id.local_device_id, degree - 1 - participant);
            }
            ASSERT_TRUE(value.computeCombined());
            EXPECT_EQ(value.combined_data, expected);
        }
        auto full = fixture.rank->getTPSnapshot("MTP0_K_PROJECTION");
        ASSERT_TRUE(full.computeCombined()); EXPECT_EQ(full.combined_data, expected);
        for (const auto &group : full.column_groups) EXPECT_EQ(group.mode, degree > 1
            ? SnapshotColumnGroupMode::REPLICATED : SnapshotColumnGroupMode::SUBSET_REPLICATED);
    }
}
/** @test Missing/malformed retained producers never shrink, concatenate, or bypass replica agreement. */
TEST_F(Test__RankOrchestrator, TPSnapshot_QueryKVRejectsMissingConflictingAndDivergentPublications)
{
    auto fixture = makeQueryKVSnapshotRank(4);
    const auto original = fixture.owners[3]->values["layer3_K_PROJECTION"];
    fixture.owners[3]->values["layer3_K_PROJECTION"][0] += 1.f;
    auto diverged = fixture.rank->getTPSnapshot("layer3_K_PROJECTION");
    EXPECT_FALSE(diverged.computeCombined()); // Both original head1 replicas must agree.
    fixture.owners[3]->values["layer3_K_PROJECTION"] = original;
    fixture.owners[3]->values.erase("layer3_K_PROJECTION");
    EXPECT_THROW(fixture.rank->getTPSnapshot("layer3_K_PROJECTION"), std::invalid_argument);
    fixture.owners[3]->values["layer3_K_PROJECTION"] = original;
    fixture.owners[3]->publication = SnapshotPublication::ColumnPartition;
    EXPECT_THROW(fixture.rank->getTPSnapshot("layer3_K_PROJECTION"), std::runtime_error);
    fixture.owners[3]->publication = SnapshotPublication::CompleteValue;
    fixture.owners[3]->values["layer3_K_PROJECTION"] = {1,2,11,12,101,102,111,112,201,202,211,212};
    auto complete = fixture.rank->getTPSnapshot("layer3_K_PROJECTION");
    EXPECT_EQ(complete.mode, SnapshotShardingMode::REPLICATED);
    ASSERT_TRUE(complete.computeCombined()); EXPECT_EQ(complete.combined_data, fixture.owners[3]->values["layer3_K_PROJECTION"]);
}

/** @test Original absolute PP bounds and historical source names are checked before any default geometry lookup. */
TEST_F(Test__RankOrchestrator, TPSnapshot_QueryKVRejectsForeignLayersAndKeepsAbsolutePPSource)
{
    auto fixture = makeQueryKVSnapshotRank(4, 4, 4, 12);
    for (auto *owner : fixture.owners)
    {
        const auto data = owner->values.at("layer3_K_PROJECTION");
        for (const auto key : {"layer7_K_PROJECTION", "PREFILL_CHUNK_2_layer7_K_PROJECTION",
            "MTP_SCALAR_CONDITION_layer7_K_PROJECTION", "layer3_K_PROJECTION", "layer8_K_PROJECTION",
            "layer12_K_PROJECTION", "layer2147483648_K_PROJECTION", "K_PROJECTION"})
            owner->values[key] = data;
    }
    const std::vector<float> expected = {1,2,11,12,101,102,111,112,201,202,211,212};
    for (const auto key : {"layer7_K_PROJECTION", "PREFILL_CHUNK_2_layer7_K_PROJECTION", "MTP_SCALAR_CONDITION_layer7_K_PROJECTION"})
    {
        auto value = fixture.rank->getTPSnapshot(key);
        ASSERT_TRUE(value.computeCombined()); EXPECT_EQ(value.combined_data, expected);
    }
    for (const auto key : {"layer3_K_PROJECTION", "layer8_K_PROJECTION", "layer12_K_PROJECTION",
                           "layer2147483648_K_PROJECTION", "K_PROJECTION"})
        EXPECT_THROW(fixture.rank->getTPSnapshot(key), std::invalid_argument);
    // A finalizer publishes the complete immutable value; obsolete/missing
    // partial source layers must not be looked up before this authority wins.
    fixture.owners[3]->publication = SnapshotPublication::CompleteValue;
    fixture.owners[3]->values["layer999_K_PROJECTION"] = expected;
    auto complete = fixture.rank->getTPSnapshot("layer999_K_PROJECTION");
    EXPECT_EQ(complete.mode, SnapshotShardingMode::REPLICATED);
    ASSERT_TRUE(complete.computeCombined()); EXPECT_EQ(complete.combined_data, expected);
}

namespace
{
/** @brief Passive setup owner; it records the real Rank call without running model arithmetic. */
class HostServingMaterializationWitness final : public MockDeviceGraphOrchestrator
{
public:
    /** @brief Retain a literal fixture participant and observable lifetime, not a hardware placement. */
    HostServingMaterializationWitness(int participant,std::shared_ptr<std::atomic<int>> owners)
        : logical_participant(participant),live_owners_(std::move(owners)) { ++*live_owners_; }
    /** @brief Retire the injected owner after its real Rank and worker pool leave. */
    ~HostServingMaterializationWitness() override { --*live_owners_; }
    /** @return Actual CPU lifecycle unless a negative deliberately supplies a wrong declaration. */
    ServingGraphPreparationKind servingGraphPreparationKind() const noexcept override
    {
        return declared_kind ? *declared_kind : MockDeviceGraphOrchestrator::servingGraphPreparationKind();
    }
    /** @brief Record every exact setup plan and the persistent worker that delivered it. */
    bool materializeServingGraphFamilyWithoutLaunch(const ServingGraphFamilyMaterializationPlan &plan) override
    {
        plans.push_back(plan);
        workers.push_back(std::this_thread::get_id());
        if (throw_failure) throw std::runtime_error("literal CPU materialization failure");
        if (fail || !plan.valid()) return false;
        if (sealed && !sealed->sameCaptureIdentity(plan)) return false;
        sealed=plan;
        return true;
    }
    int logical_participant;
    std::vector<ServingGraphFamilyMaterializationPlan> plans;
    std::vector<std::thread::id> workers;
    std::optional<ServingGraphPreparationKind> declared_kind;
    bool fail=false,throw_failure=false;
private:
    std::shared_ptr<std::atomic<int>> live_owners_;
    std::optional<ServingGraphFamilyMaterializationPlan> sealed;
};
/** @brief Distinct logical NUMA endpoints, with no native inventory or model allocation. */
struct HostServingMaterializationFixture
{
    std::shared_ptr<std::atomic<int>> live=std::make_shared<std::atomic<int>>(0);
    std::vector<std::unique_ptr<IInferenceRunner>> children;
    std::vector<HostServingMaterializationWitness *> observed;
    std::unique_ptr<MockLocalTPContext> context;
    RankOrchestrator::Config config;
    /** @brief Freeze the original declared order, including reversed physical-locality labels. */
    explicit HostServingMaterializationFixture(int count,bool reverse=false)
    {
        MockLocalTPContext::Config local;
        config.mode=RankOrchestrator::ParallelismMode::TP;
        config.backend=CollectiveBackendType::HOST;
        for(int index=0;index<count;++index)
        {
            const int endpoint=reverse ? count-index-1 : index;
            local.devices.push_back(GlobalDeviceAddress::cpu(endpoint));
            local.weights.push_back(1.0f/count);
            auto child=std::make_unique<HostServingMaterializationWitness>(index,live);
            observed.push_back(child.get());children.push_back(std::move(child));
        }
        config.devices=local.devices;config.weights=local.weights;
        context=std::make_unique<MockLocalTPContext>(local);
    }
    /** @return The actual production Rank with passive children; no materialization is bypassed. */
    std::unique_ptr<RankOrchestrator> build()
    {
        return RankOrchestrator::createForTest(llaminar2::test::MockModelContext::createMinimal(),
            std::move(children),std::move(context),config);
    }
};
/** @return An exact positive frozen setup plan; it contains no inference request or seed. */
ServingGraphFamilyMaterializationPlan hostServingPlan(TensorBase *ingress=nullptr)
{
    return {.prefill_bucket_rows={1,4,16},.prefill_pad_token_id=3,
        .main_decode_graph=ServingMainDecodeGraphKind::HistoryBearingSerial,.pipeline_hidden_input=ingress};
}
}
/** @test Actual Rank forwards the exact CPU family to1/2/4/8 owners with stable worker binding. */
TEST(RankServingHostMaterialization, ExactPlanRepeatAndLogicalParticipantWorkersWithoutInference)
{
    for(int count:{1,2,4,8})
    for(bool reverse:{false,true})
    {
        SCOPED_TRACE(::testing::Message()<<"count="<<count<<" reverse="<<reverse);
        HostServingMaterializationFixture fixture(count,reverse);
        const auto members=fixture.config.devices;
        FP32Tensor ingress({1,4});
        const auto plan=hostServingPlan(&ingress);
        auto rank=fixture.build();
        ASSERT_EQ(rank->servingGraphPreparationKind(),ServingGraphPreparationKind::EagerHostGraph);
        const auto caller=std::this_thread::get_id();
        for(int repeat=0;repeat<3;++repeat)
            ASSERT_TRUE(rank->materializeServingGraphFamilyWithoutLaunch(plan));
        ASSERT_NE(rank->localTPContext(),nullptr);
        EXPECT_EQ(rank->localTPContext()->devices(),members);
        std::set<std::thread::id> workers;
        for(int index=0;index<count;++index)
        {
            const auto *child=fixture.observed[index];
            EXPECT_EQ(child->logical_participant,index);
            ASSERT_EQ(child->plans.size(),3u);
            ASSERT_EQ(child->workers.size(),3u);
            for(size_t call=0;call<3;++call)
            {
                EXPECT_TRUE(child->plans[call].sameCaptureIdentity(plan));
                EXPECT_EQ(child->workers[call],child->workers.front());
            }
            workers.insert(child->workers.front());
            EXPECT_EQ(child->forward_call_count(),0u);
            EXPECT_EQ(child->clear_cache_call_count(),0u);
            EXPECT_EQ(child->servingGraphPreparationKind(),ServingGraphPreparationKind::EagerHostGraph);
            if(count==1)EXPECT_EQ(child->workers.front(),caller);
            else EXPECT_NE(child->workers.front(),caller);
        }
        EXPECT_EQ(workers.size(),size_t(count));
        rank.reset();
        EXPECT_EQ(fixture.live->load(),0);
    }
}
/** @test An invalid plan is rejected before any materializer or model operation. */
TEST(RankServingHostMaterialization, InvalidFrozenPlanDoesNotReachChildren)
{
    HostServingMaterializationFixture fixture(2);auto rank=fixture.build();
    for(int fault:{0,1,2})
    {
        auto invalid=hostServingPlan();
        if(fault==0)invalid.prefill_bucket_rows.clear();
        if(fault==1)invalid.prefill_bucket_rows={0};
        if(fault==2)invalid.main_decode_graph=ServingMainDecodeGraphKind::Unspecified;
        EXPECT_FALSE(rank->materializeServingGraphFamilyWithoutLaunch(invalid));
    }
    for(const auto *child:fixture.observed)
    { EXPECT_TRUE(child->plans.empty());EXPECT_EQ(child->forward_call_count(),0u); }
}
/** @test Missing owner and context/cardinality faults cannot produce a successful group. */
TEST(RankServingHostMaterialization, MissingOwnerOrLocalTPAuthorityDoesNotPartiallyMaterialize)
{
    for(int fault:{0,1,2})
    {
        HostServingMaterializationFixture fixture(2);
        if(fault==0)
        {
            fixture.children[1].reset();fixture.observed[1]=nullptr;
            // The existing authority query rejects an absent participant
            // during construction. Failed construction retires every moved
            // owner; the observation pointers must never be dereferenced.
            EXPECT_THROW(fixture.build(),std::logic_error);
            EXPECT_EQ(fixture.live->load(),0);
            continue;
        }
        if(fault==1)fixture.context.reset();
        if(fault==2)
        {
            MockLocalTPContext::Config single;single.devices={GlobalDeviceAddress::cpu(0)};single.weights={1.0f};
            fixture.context=std::make_unique<MockLocalTPContext>(single);
        }
        auto rank=fixture.build();
        EXPECT_FALSE(rank->materializeServingGraphFamilyWithoutLaunch(hostServingPlan()));
        for(const auto *child:fixture.observed)if(child)EXPECT_TRUE(child->plans.empty());
    }
}
/** @test CPU cannot claim a native-GPU lifecycle or silently join an unresolved/mixed family. */
TEST(RankServingHostMaterialization, WrongOrUnresolvedPreparationLocusFailsBeforeDispatch)
{
    for(int fault:{0,1,2})
    {
        HostServingMaterializationFixture fixture(2);
        if(fault==0)fixture.observed[1]->declared_kind=ServingGraphPreparationKind::Unresolved;
        if(fault==1)
            for(auto *child:fixture.observed)child->declared_kind=ServingGraphPreparationKind::NativeDeviceExecutableFamily;
        if(fault==2)fixture.observed[1]->set_primary_device_id(DeviceId::cuda(7));
        auto rank=fixture.build();
        EXPECT_FALSE(rank->materializeServingGraphFamilyWithoutLaunch(hostServingPlan()));
        for(const auto *child:fixture.observed)EXPECT_TRUE(child->plans.empty());
    }
}
/** @test False and exceptional child setup are never converted to successful materialization. */
TEST(RankServingHostMaterialization, ChildFailureAndExceptionRemainFatalAfterCompleteFanout)
{
    for(bool throwing:{false,true})
    {
        HostServingMaterializationFixture fixture(2);
        fixture.observed[1]->fail=!throwing;fixture.observed[1]->throw_failure=throwing;
        auto rank=fixture.build();const auto plan=hostServingPlan();
        if(throwing)EXPECT_THROW(rank->materializeServingGraphFamilyWithoutLaunch(plan),std::runtime_error);
        else EXPECT_FALSE(rank->materializeServingGraphFamilyWithoutLaunch(plan));
        for(const auto *child:fixture.observed)
        {
            ASSERT_EQ(child->plans.size(),1u);
            EXPECT_TRUE(child->plans.front().sameCaptureIdentity(plan));
            EXPECT_EQ(child->forward_call_count(),0u);
        }
    }
}
/** @test A repeated child seals its own exact plan; Rank never rewrites a changed identity to make it pass. */
TEST(RankServingHostMaterialization, ChangedSealedPlanIsForwardedExactlyAndRejectedByOwner)
{
    HostServingMaterializationFixture fixture(2);auto rank=fixture.build();
    const auto original=hostServingPlan();
    ASSERT_TRUE(rank->materializeServingGraphFamilyWithoutLaunch(original));
    auto changed=original;changed.prefill_pad_token_id=4;
    EXPECT_FALSE(rank->materializeServingGraphFamilyWithoutLaunch(changed));
    for(const auto *child:fixture.observed)
    {
        ASSERT_EQ(child->plans.size(),2u);
        EXPECT_TRUE(child->plans[0].sameCaptureIdentity(original));
        EXPECT_TRUE(child->plans[1].sameCaptureIdentity(changed));
        EXPECT_EQ(child->workers[0],child->workers[1]);
        EXPECT_EQ(child->forward_call_count(),0u);
    }
}

/**
 * @brief Preserve original rank condition ownership across the existing packed TP probe.
 * Distinct native child generations must authenticate locally, while logical
 * pending values agree. No GPU mailbox pointer is dereferenced by this replay.
 */
TEST_F(Test__RankOrchestrator, PrefixStateProbeRetainsOriginalMirroredPendingCondition)
{
    class Participant final : public MockDeviceGraphOrchestrator
    {
    public:
        /** @brief Publish one existing typed mock mailbox through the actual rank adoption entrypoint. */
        bool publishForcedDeviceResidentConditionToken(int32_t token,int slot) override
        {
            if (slot != 0) return false;
            pending_token = token;
            ready = true;
            ++generation;
            return true;
        }
        /** @brief Return stable participant-local addresses and its independent publication identity. */
        DeviceResidentLogicalSequenceStateHandle deviceResidentLogicalSequenceState() const override
        {
            if (!ready) return {};
            DeviceResidentLogicalSequenceStateHandle state;
            state.target_positions_device = words.data();
            state.target_sequence_lengths_device = words.data()+1;
            state.accepted_state_counts_device = words.data()+2;
            state.next_condition_tokens_device = words.data()+3;
            state.all_drafts_accepted_flags_device = words.data()+4;
            state.stopped_flags_device = words.data()+5;
            state.publication_ok_flags_device = words.data()+6;
            state.request_count = 1;
            state.device = primaryDeviceId();
            state.stream = const_cast<int*>(&stream);
            state.ready_event = const_cast<int*>(&event);
            state.live_state_epoch = epoch;
            state.publication_generation = generation;
            return state;
        }
        /** @brief Attach the existing scalar packed observation to the real mock prefix snapshot. */
        PrefixRuntimeStateSnapshot prefixStateProbe(const PrefixProbeCapturePolicy& policy) const override
        {
            auto snapshot = MockDeviceGraphOrchestrator::prefixStateProbe(policy);
            const auto current = deviceResidentLogicalSequenceState();
            if (policy.capture_device_logical_state && current.valid() && !omit)
            {
                snapshot.resident_condition = altered.value_or(PrefixResidentConditionProbe{
                    .device=current.device,
                    .publication_generation=current.publication_generation,
                    .live_state_epoch=current.live_state_epoch,
                    .target_position=snapshot.current_position,
                    .next_condition_token=pending_token,
                    .publication_ok=true,
                    .stopped=false});
            }
            if (during_probe) during_probe();
            return snapshot;
        }
        std::function<void()> during_probe;
        bool ready = false, omit = false;
        int pending_token = 760;
        std::uint64_t epoch = 1, generation = 100;
        std::optional<PrefixResidentConditionProbe> altered;
    private:
        std::array<int32_t,7> words{};
        int stream=1,event=2;
    };
    for (const auto backend : {DeviceType::CUDA,DeviceType::ROCm})
    for (const int degree : {2,4,8})
    {
        SCOPED_TRACE(::testing::Message()<<static_cast<int>(backend)<<"/TP"<<degree);
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        std::vector<Participant*> children(static_cast<std::size_t>(degree));
        auto config = makeRankConfigForRunnerCount(degree);
        for (std::size_t index=0;index<children.size();++index)
        {
            auto child=std::make_unique<Participant>();
            child->set_primary_device_id({backend,static_cast<int>(index)});
            child->set_prefix_probe_position_override(30);
            child->generation += index*100;
            child->epoch += index*10;
            children[index]=child.get();
            runners.push_back(std::move(child));
            config.devices[index]=backend==DeviceType::CUDA
                ?GlobalDeviceAddress::cuda(static_cast<int>(index))
                :GlobalDeviceAddress::rocm(static_cast<int>(index));
        }
        MockLocalTPContext::Config tp;
        tp.devices=config.devices;
        tp.weights=config.weights;
        auto rank=RankOrchestrator::createForTest(
            llaminar2::test::MockModelContext::createMinimal(),std::move(runners),
            std::make_unique<MockLocalTPContext>(tp),config);
        ASSERT_TRUE(rank->publishForcedDeviceResidentConditionToken(760,0));
        const auto owner=rank->deviceResidentLogicalSequenceState();
        ASSERT_TRUE(owner.valid());
        PrefixProbeCapturePolicy policy;
        policy.capture_device_logical_state=true;
        const auto observed=rank->prefixStateProbe(policy);
        ASSERT_TRUE(observed.resident_condition);
        EXPECT_EQ(observed.current_position,30);
        EXPECT_EQ(observed.resident_condition->device,owner.device);
        EXPECT_EQ(observed.resident_condition->publication_generation,owner.publication_generation);
        EXPECT_EQ(observed.resident_condition->live_state_epoch,owner.live_state_epoch);
        EXPECT_EQ(observed.resident_condition->next_condition_token,760);
        EXPECT_FALSE(observed.resident_condition->response_disposition);
        EXPECT_NE(children[0]->generation,children[1]->generation);
        EXPECT_NE(children[0]->epoch,children[1]->epoch);
        children[1]->omit=true;
        EXPECT_THROW(static_cast<void>(rank->prefixStateProbe(policy)),std::runtime_error);
        children[1]->omit=false;
        auto actual=*children[1]->prefixStateProbe(policy).resident_condition;
        for (int defect=0;defect<7;++defect)
        {
            auto wrong=actual;
            if(defect==0)wrong.device={backend,7};
            if(defect==1)++wrong.publication_generation;
            if(defect==2)++wrong.live_state_epoch;
            if(defect==3)++wrong.target_position;
            if(defect==4)++wrong.next_condition_token;
            if(defect==5)wrong.publication_ok=false;
            if(defect==6)wrong.stopped=true;
            children[1]->altered=wrong;
            EXPECT_THROW(static_cast<void>(rank->prefixStateProbe(policy)),std::runtime_error)<<defect;
        }
        children[1]->altered.reset();
        // The final participant still returns its own exact observation. Its
        // hook changes an ALREADY validated peer, so only the existing final
        // aggregate-owner revalidation can reject this interleaving.
        for (const bool replacement : {false,true})
        {
            children.back()->during_probe=[&]{
                if (replacement) ++children.front()->generation;
                else children.front()->ready=false;
            };
            try
            {
                static_cast<void>(rank->prefixStateProbe(policy));
                FAIL()<<"Replaced/retired owner survived the completed probe";
            }
            catch (const std::runtime_error& error)
            {
                EXPECT_STREQ(error.what(),"Rank prefix-state diagnostics rejected a replaced logical condition owner");
            }
            children.back()->during_probe={};
            ASSERT_TRUE(rank->publishForcedDeviceResidentConditionToken(760,0));
            ASSERT_TRUE(rank->prefixStateProbe(policy).resident_condition);
        }
        children[1]->ready=false;
        EXPECT_FALSE(rank->deviceResidentLogicalSequenceState().valid());
        EXPECT_FALSE(rank->prefixStateProbe(policy).resident_condition);
        ASSERT_TRUE(rank->publishForcedDeviceResidentConditionToken(760,0));
        const auto successor=rank->deviceResidentLogicalSequenceState();
        ASSERT_TRUE(successor.valid());
        EXPECT_FALSE(successor.sameMailboxAs(owner));
        const auto after_reset=rank->prefixStateProbe(policy);
        ASSERT_TRUE(after_reset.resident_condition);
        EXPECT_EQ(after_reset.resident_condition->publication_generation,successor.publication_generation);
        EXPECT_EQ(after_reset.resident_condition->next_condition_token,760);
        policy.capture_device_logical_state=false;
        EXPECT_FALSE(rank->prefixStateProbe(policy).resident_condition);
    }
}

namespace
{
    /** @brief Faults at the two real graph-completion boundaries, without device work. */
    enum class PreparedPipelineCompletionOutcome { Complete, PartialFamily, CaptureThrows, OwnershipThrows };

    /** @brief Replay the production boundary against an observable actual WeightManager. */
    class PreparedPipelineCompletionWeights final : public WeightManager
    {
    public:
        /** @param loader Empty source fixture; no prepared device state is advertised. */
        explicit PreparedPipelineCompletionWeights(IModelLoader &loader) : WeightManager(loader) {}
        /** @return Actual typed release count, observing its required lifecycle ordering. */
        size_t releaseAllHostWeightData() override
        {
            EXPECT_TRUE(lifecycleGates().canReleaseHostData());
            events.push_back("release");
            return WeightManager::releaseAllHostWeightData();
        }
        std::vector<std::string> events;
    };

    /** @brief Stateful graph witness injected only at the public inference-runner interface. */
    class PreparedPipelineCompletionRunner final : public MockDeviceGraphOrchestrator
    {
    public:
        /** @brief Replay completion or an actual materializer failure before ownership validation. */
        bool materializeServingGraphFamilyWithoutLaunch(const ServingGraphFamilyMaterializationPlan &plan) override
        {
            events->push_back("materialize");
            EXPECT_TRUE(plan.valid());
            EXPECT_FALSE(weights->lifecycleGates().graph_materialization_complete);
            if (outcome == PreparedPipelineCompletionOutcome::CaptureThrows)
                throw std::runtime_error("recorded capture failure");
            return outcome != PreparedPipelineCompletionOutcome::PartialFamily;
        }
        /** @brief Fail before model publication when any actual stage owner remains incomplete. */
        void requireMoEPipelineRuntimeOwnership(MoEPipelineOwnershipValidation frontier) const override
        {
            EXPECT_EQ(frontier, MoEPipelineOwnershipValidation::ServingMaterialized);
            EXPECT_FALSE(weights->lifecycleGates().graph_materialization_complete);
            events->push_back("ownership");
            if (outcome == PreparedPipelineCompletionOutcome::OwnershipThrows)
                throw std::logic_error("recorded incomplete stage ownership");
        }
        PreparedPipelineCompletionOutcome outcome = PreparedPipelineCompletionOutcome::Complete;
        PreparedPipelineCompletionWeights *weights = nullptr;
        std::vector<std::string> *events = nullptr;
    };

    /** @brief Partial preparation cannot even enter graph construction or release shared source bytes. */
    TEST(PreparedPipelineGraphCompletion, RejectsIncompletePreparedSourceBeforeMaterialization)
    {
        for (const auto [materialized, prepared] : {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}})
        {
            llaminar2::test::MockModelLoader loader;
            PreparedPipelineCompletionWeights weights(loader);
            if (materialized) weights.markMaterializationComplete();
            if (prepared) weights.markDevicePreparationComplete();
            PreparedPipelineCompletionRunner runner;
            runner.weights = &weights;
            runner.events = &weights.events;
            EXPECT_THROW(materializePreparedPipelineGraphFamily(runner, weights,
                {.prefill_bucket_rows={32}, .main_decode_graph=ServingMainDecodeGraphKind::HistoryBearingSerial}), std::logic_error);
            EXPECT_TRUE(weights.events.empty());
            EXPECT_FALSE(weights.lifecycleGates().graph_materialization_complete);
            EXPECT_FALSE(weights.lifecycleGates().canReleaseHostData());
        }
    }

    /** @brief Repeated failed materialization/proof never publishes completion or releases shared sources. */
    TEST(PreparedPipelineGraphCompletion, ReplaysPartialCaptureAndOwnershipFailureWithoutPublication)
    {
        for (const auto outcome : {PreparedPipelineCompletionOutcome::PartialFamily,
                 PreparedPipelineCompletionOutcome::CaptureThrows, PreparedPipelineCompletionOutcome::OwnershipThrows})
        {
            SCOPED_TRACE(static_cast<int>(outcome));
            llaminar2::test::MockModelLoader loader;
            PreparedPipelineCompletionWeights weights(loader);
            weights.markMaterializationComplete();
            weights.markDevicePreparationComplete();
            PreparedPipelineCompletionRunner runner;
            runner.outcome = outcome;
            runner.weights = &weights;
            runner.events = &weights.events;
            for (int replay = 0; replay < 3; ++replay)
            {
                weights.events.clear();
                const ServingGraphFamilyMaterializationPlan plan{.prefill_bucket_rows={32},
                    .main_decode_graph=ServingMainDecodeGraphKind::HistoryBearingSerial};
                if (outcome == PreparedPipelineCompletionOutcome::PartialFamily)
                    EXPECT_FALSE(materializePreparedPipelineGraphFamily(runner, weights, plan));
                else
                    EXPECT_THROW(materializePreparedPipelineGraphFamily(runner, weights, plan), std::exception);
                const std::vector<std::string> expected = outcome == PreparedPipelineCompletionOutcome::OwnershipThrows
                    ? std::vector<std::string>{"materialize", "ownership"} : std::vector<std::string>{"materialize"};
                EXPECT_EQ(weights.events, expected);
                EXPECT_FALSE(weights.lifecycleGates().graph_materialization_complete);
                EXPECT_FALSE(weights.lifecycleGates().canReleaseHostData());
            }
        }
    }

    /** @brief Fresh/reset replay publishes only after the actual complete graph and ownership frontier. */
    TEST(PreparedPipelineGraphCompletion, CompleteFamilyPublishesAfterOwnershipProof)
    {
        for (int replay = 0; replay < 3; ++replay)
        {
            llaminar2::test::MockModelLoader loader;
            PreparedPipelineCompletionWeights weights(loader);
            weights.markMaterializationComplete();
            weights.markDevicePreparationComplete();
            PreparedPipelineCompletionRunner runner;
            runner.weights = &weights;
            runner.events = &weights.events;
            ASSERT_TRUE(materializePreparedPipelineGraphFamily(runner, weights,
                {.prefill_bucket_rows={32}, .main_decode_graph=ServingMainDecodeGraphKind::HistoryBearingSerial}));
            EXPECT_EQ(weights.events, (std::vector<std::string>{"materialize", "ownership", "release"}));
            EXPECT_TRUE(weights.lifecycleGates().graph_materialization_complete);
            EXPECT_TRUE(weights.lifecycleGates().canReleaseHostData());
        }
    }
}

/** @test PP diagnostics project only the original terminal child's acquired logical position across reset/replay. */
TEST_F(Test__RankOrchestrator, PipelinePrefixProbeProjectsOriginalTerminalLogicalState)
{
    /** @brief Device-free immutable diagnostic publication independent of host scheduler metadata. */
    class PublishedStage final : public MockDeviceGraphOrchestrator {
    public:
        PrefixRuntimeStateSnapshot publication;
        mutable int observations=0;
        /** @return Recorded original child observation; never a native probe or host cursor. */
        PrefixRuntimeStateSnapshot prefixStateProbe(const PrefixProbeCapturePolicy&) const override
        { ++observations;return publication; }
    };
    for(const auto backend:{DeviceType::CPU,DeviceType::CUDA,DeviceType::ROCm}) {
        auto head=std::make_unique<PublishedStage>();auto tail=std::make_unique<PublishedStage>();
        auto *first=head.get();auto *terminal=tail.get();
        first->set_mock_device_position(9);terminal->set_mock_device_position(9);
        std::vector<std::unique_ptr<IInferenceRunner>> stages;
        stages.push_back(std::move(head));stages.push_back(std::move(tail));
        auto pipeline=RankOrchestrator::createForTestWithPipelineStages(
            llaminar2::test::MockModelContext::createMinimal(),std::move(stages),makeRankConfigForRunnerCount(2));
        PrefixProbeCapturePolicy policy;policy.capture_device_logical_state=true;
        // Tail observations cover first decode, repeated/partial work,
        // truncation, full reset and restore. The head is deliberately newer
        // on some calls: a max/head projection would corrupt terminal truth.
        for(const int position:{10,11,11,4,0,9,10}) {
            first->publication={};first->publication.initialized=true;
            first->publication.primary_device={backend,0};first->publication.current_position=position+7;
            first->publication.positions={position+7};first->publication.sequence_lengths={position+7};
            terminal->publication={};terminal->publication.initialized=true;
            terminal->publication.primary_device={backend,1};terminal->publication.current_position=position;
            terminal->publication.positions={position,position+2};
            terminal->publication.sequence_lengths={position,position+2};
            const auto before_first=first->observations,before_terminal=terminal->observations;
            const auto observed=pipeline->prefixStateProbe(policy);
            EXPECT_EQ(observed.current_position,position);
            EXPECT_EQ(observed.positions,terminal->publication.positions);
            EXPECT_EQ(observed.sequence_lengths,terminal->publication.sequence_lengths);
            EXPECT_EQ(first->observations,before_first+1);EXPECT_EQ(terminal->observations,before_terminal+1);
            EXPECT_EQ(pipeline->get_position(),9)<<"Diagnostics cannot mutate host scheduler state";
        }
        terminal->publication.initialized=false;
        EXPECT_THROW((void)pipeline->prefixStateProbe(policy),std::runtime_error)
            <<"A partial pipeline cannot borrow the head's unrelated publication";
    }
}

/** @test Replay-preserving RankOrchestrator::resetInferenceState executes sibling TP participants concurrently across tp_worker_pool_. */
TEST_F(Test__RankOrchestrator, ResetInferenceStateRunsSiblingTPParticipantsInParallelWhenPreservingReplay)
{
    struct ConcurrentResetBarrier
    {
        explicit ConcurrentResetBarrier(int target) : target_count(target) {}
        int target_count = 0;
        std::mutex mu;
        std::condition_variable cv;
        int arrived = 0;
        bool timed_out = false;
        std::atomic<int> total_resets{0};

        void arrive()
        {
            total_resets.fetch_add(1, std::memory_order_relaxed);
            std::unique_lock<std::mutex> lock(mu);
            ++arrived;
            if (arrived >= target_count)
            {
                cv.notify_all();
                return;
            }
            if (!cv.wait_for(lock, std::chrono::seconds(5), [&] { return arrived >= target_count; }))
            {
                timed_out = true;
            }
        }
    };

    class ParallelResetParticipant final : public MockDeviceGraphOrchestrator
    {
    public:
        ParallelResetParticipant(std::shared_ptr<ConcurrentResetBarrier> barrier, bool should_throw = false)
            : barrier_(std::move(barrier)), should_throw_(should_throw) {}

        void resetInferenceState(const InferenceStateResetRequest &request) override
        {
            last_preserve_flag = request.preserve_replay_safe_graphs;
            if (request.preserve_replay_safe_graphs && barrier_)
            {
                barrier_->arrive();
            }
            else if (barrier_)
            {
                barrier_->total_resets.fetch_add(1, std::memory_order_relaxed);
            }
            if (should_throw_)
            {
                throw std::runtime_error("injected participant reset failure");
            }
        }

        bool last_preserve_flag = false;

    private:
        std::shared_ptr<ConcurrentResetBarrier> barrier_;
        bool should_throw_ = false;
    };

    // 4-way TP replay-preserving reset must reach the 4-way barrier concurrently
    // (a serial loop would time out on participant 0).
    {
        constexpr int kTP = 4;
        auto barrier = std::make_shared<ConcurrentResetBarrier>(kTP);
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        for (int i = 0; i < kTP; ++i)
        {
            auto runner = std::make_unique<ParallelResetParticipant>(barrier);
            runner->set_primary_device_id(DeviceId::rocm(i));
            runners.push_back(std::move(runner));
        }
        auto rank = RankOrchestrator::createForTest(
            llaminar2::test::MockModelContext::createMinimal(),
            std::move(runners),
            makeTPContextForRunnerCount(kTP),
            makeRankConfigForRunnerCount(kTP));
        ASSERT_NE(rank, nullptr);

        rank->resetInferenceState(InferenceStateResetRequest::requestBoundary("parallel-reset-test"));
        EXPECT_FALSE(barrier->timed_out) << "Sibling TP participants did not execute resetInferenceState concurrently";
        EXPECT_EQ(barrier->total_resets.load(), kTP);

        // Non-replay-preserving reset (preserve_replay_safe_graphs == false) is
        // rejected at the RankOrchestrator boundary.
        InferenceStateResetRequest non_preserving = InferenceStateResetRequest::requestBoundary("hard-reset-test");
        non_preserving.preserve_replay_safe_graphs = false;
        EXPECT_THROW(rank->resetInferenceState(non_preserving), std::invalid_argument);
        EXPECT_EQ(barrier->total_resets.load(), kTP);
    }

    // Worker exception during parallel reset must propagate to the caller.
    {
        constexpr int kTP = 2;
        auto barrier = std::make_shared<ConcurrentResetBarrier>(kTP);
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        for (int i = 0; i < kTP; ++i)
        {
            auto runner = std::make_unique<ParallelResetParticipant>(barrier, /*should_throw=*/i == 1);
            runner->set_primary_device_id(DeviceId::cuda(i));
            runners.push_back(std::move(runner));
        }
        auto rank = RankOrchestrator::createForTest(
            llaminar2::test::MockModelContext::createMinimal(),
            std::move(runners),
            makeTPContextForRunnerCount(kTP),
            makeRankConfigForRunnerCount(kTP));
        ASSERT_NE(rank, nullptr);
        EXPECT_THROW(
            rank->resetInferenceState(InferenceStateResetRequest::requestBoundary("parallel-reset-throw")),
            std::runtime_error);
    }
}

/** @test PipelineDomainTail ordinary greedy decode enables compact 8B shard argmax rather than gathering full logits. */
TEST_F(Test__RankOrchestrator, PipelineDomainTailEnablesCompactShardArgmaxContract)
{
    const std::string source = readSourceFileForRankOrchestratorTest(
        "src/v2/execution/local_execution/orchestrators/DeviceGraphOrchestratorGeneration.cpp");
    ASSERT_FALSE(source.empty());
    const auto pos = source.find("const bool use_compact_shard_argmax =");
    ASSERT_NE(pos, std::string::npos);
    const auto end = source.find(';', pos);
    ASSERT_NE(end, std::string::npos);
    const std::string expr = source.substr(pos, end - pos);
    EXPECT_NE(expr.find("greedy && !law.has_penalties()"), std::string::npos);
    EXPECT_NE(expr.find("ordinaryShardArgmaxAvailable()"), std::string::npos);
    const auto available = source.find("bool DeviceGraphOrchestrator::ordinaryShardArgmaxAvailable() const");
    ASSERT_NE(available, std::string::npos);
    const std::string body = source.substr(available, source.find("\n}", available) - available);
    EXPECT_NE(body.find("lm_head_column_parallel"), std::string::npos);
    EXPECT_NE(body.find("hasNativeLocalVocabularyGather()"), std::string::npos);
    EXPECT_NE(body.find("!graph_builder_->config().mtpUsesMirroredTerminalHeadBinding()"), std::string::npos);
    EXPECT_EQ((expr + body).find("!pipeline_domain_tail"), std::string::npos)
        << "PipelineDomainTail must permit compact 8B shard argmax on greedy penalty-free TP decode";
}

/** @test Local PP adopts pre-created MeasuredDomain stage TP contexts and rejects ambiguous dual TP ownership. */
TEST_F(Test__RankOrchestrator, LocalPPPrecreatedStageTPContextOwnershipContract)
{
    auto model_ctx = llaminar2::test::MockModelContext::createMinimal();
    auto single_tp = makeTPContextForRunnerCount(2);
    std::unordered_map<int, std::unique_ptr<ILocalTPContext>> stage_ctxs;
    stage_ctxs.emplace(0, makeTPContextForRunnerCount(2));
    auto config = makeRankConfigForRunnerCount(2);

    EXPECT_THROW(
        (void)RankOrchestrator(model_ctx, config, std::move(single_tp), &stage_ctxs),
        std::invalid_argument);

    const std::string runner_src = readSourceFileForRankOrchestratorTest(
        "src/v2/execution/runner/OrchestrationRunner.cpp");
    ASSERT_FALSE(runner_src.empty());
    const auto setup_pos = runner_src.find("bool OrchestrationRunner::setupLocalTPContext()");
    ASSERT_NE(setup_pos, std::string::npos);
    const auto setup_end = runner_src.find("bool OrchestrationRunner::setupLocalPPContext()", setup_pos);
    ASSERT_NE(setup_end, std::string::npos);
    const std::string setup_body = runner_src.substr(setup_pos, setup_end - setup_pos);
    EXPECT_NE(setup_body.find("requiresNamedDomainGlobalGraph(config_) || plan_.usesLocalPP()"), std::string::npos)
        << "Local PP must pre-create MeasuredDomain stage TP contexts before PMA capacity sealing";
    EXPECT_NE(setup_body.find("RankOrderedQuotePolicy::MeasuredDomain"), std::string::npos);

    const auto build_pp_pos = runner_src.find("bool OrchestrationRunner::buildLocalPPComputeGraph()");
    ASSERT_NE(build_pp_pos, std::string::npos);
    const auto build_pp_end = runner_src.find("bool OrchestrationRunner::buildSingleDeviceComputeGraph()", build_pp_pos);
    ASSERT_NE(build_pp_end, std::string::npos);
    const std::string build_pp_body = runner_src.substr(build_pp_pos, build_pp_end - build_pp_pos);
    EXPECT_NE(build_pp_body.find("&pipeline_stage_local_tp_ctxs_"), std::string::npos)
        << "buildLocalPPComputeGraph must transfer pre-created stage TP contexts into RankOrchestrator";
}
