/**
 * @file Test__MTPSpecStateContract.cpp
 * @brief Verifies speculative-decode metadata, state publication, and
 *        transaction contracts for CPU and device-resident GPU paths.
 */

#include <gtest/gtest.h>
#include <gmock/gmock.h>

#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/MTPSpeculativeStatePublicationStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/mtp/MTPSpecStateContract.h"
#include "execution/mtp/MTPSpecDecodeMetadata.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "backends/BackendManager.h"
#include "execution/mtp/MTPSpecStatePublisher.h"
#include "execution/mtp/MTPSpecTransactionDriver.h"
#include "execution/prefix_cache/PrefixStateSnapshot.h"
#include "kernels/cpu/gdn/CPUGatedDeltaNet.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cstdint>
#include <memory>
#include <span>
#include <limits>
#include <string>
#include <stdexcept>
#include <utility>
#include <vector>
#include "models/qwen4exp/Qwen4ExpBufferId.h"

using namespace llaminar2;
using namespace testing;

namespace
{
    class FakeVerifierStateStage : public IComputeStage
    {
    public:
        explicit FakeVerifierStateStage(
            bool captures,
            bool restore_ok = true,
            bool required_for_publication = false)
            : IComputeStage(DeviceId::cpu()),
              captures_(captures),
              restore_ok_(restore_ok),
              required_for_publication_(required_for_publication)
        {
        }

        bool execute(IDeviceContext *ctx) override
        {
            (void)ctx;
            return true;
        }

        ComputeStageType type() const override
        {
            return ComputeStageType::COPY;
        }

        bool supportsBackend(ComputeBackendType backend) const override
        {
            (void)backend;
            return true;
        }

        bool hasVerifierStateCapture() const override
        {
            return captures_;
        }

        bool requiresVerifierStateCaptureForPublication() const override
        {
            return required_for_publication_;
        }

        bool restoreVerifierStateCaptureRow(int row, void *stream) override
        {
            restored_rows.push_back(row);
            streams.push_back(stream);
            return restore_ok_;
        }

        bool restoreVerifierStateCaptureRowFromDeviceIndex(
            std::span<const int> device_row_index,
            void *stream) override
        {
            device_restored_rows.push_back(device_row_index.data());
            device_streams.push_back(stream);
            return restore_ok_;
        }

        bool restoreVerifierStateCaptureRowsFromDeviceIndices(
            std::span<const int> device_row_indices,
            int request_count,
            int row_index_stride,
            void *stream) override
        {
            batch_device_restored_rows.push_back(device_row_indices.data());
            batch_device_owner_sizes.push_back(device_row_indices.size());
            batch_request_counts.push_back(request_count);
            batch_row_index_strides.push_back(row_index_stride);
            batch_streams.push_back(stream);
            return restore_ok_;
        }

        bool planCPUVerifierStateRestoreRows(const int *rows,int requests,
            std::vector<CPUVerifierStateRestorePlan> &plans) override
        {
            if(!rows || requests<=0 || !captures_)return false;
            // This legacy fixture has no immutable-prior restoration at zero.
            // Model that policy explicitly; native prior fixtures return Ready.
            if(std::none_of(rows,rows+requests,[](int row){return row>=0;})) {
                plans.push_back({.status=CPUVerifierStateRestorePlanStatus::NoOp});return true;
            }
            if(!restore_ok_)return false;
            plans.push_back({.status=CPUVerifierStateRestorePlanStatus::Ready,
                .kind=CPUVerifierStateRestorePlanKind::NativeAcceptedPrefixCommit});
            return true;
        }

        bool restoreVerifierStateCaptureRows(
            const int *host_row_indices,
            int request_count,
            void *stream) override
        {
            if (!host_row_indices || request_count <= 0)
                return false;
            batch_host_restored_rows.emplace_back(
                host_row_indices,
                host_row_indices + request_count);
            batch_host_request_counts.push_back(request_count);
            batch_host_streams.push_back(stream);
            return restore_ok_;
        }

        void clearVerifierStateCaptureBindingAfterPublication() override
        {
            ++capture_binding_clear_calls;
        }

        StageDumpInfo buildDumpInfoImpl() const override
        {
            return {};
        }

        std::vector<int> restored_rows;
        std::vector<void *> streams;
        std::vector<const int *> device_restored_rows;
        std::vector<void *> device_streams;
        std::vector<const int *> batch_device_restored_rows;
        std::vector<std::size_t> batch_device_owner_sizes;
        std::vector<int> batch_request_counts;
        std::vector<int> batch_row_index_strides;
        std::vector<void *> batch_streams;
        std::vector<std::vector<int>> batch_host_restored_rows;
        std::vector<int> batch_host_request_counts;
        std::vector<void *> batch_host_streams;
        int capture_binding_clear_calls = 0;

    private:
        bool captures_ = false;
        bool restore_ok_ = true;
        bool required_for_publication_ = false;
    };

    /**
     * @brief CPU capture stage exposing immutable row-copy plans to the publisher.
     *
     * The fake deliberately rejects the older grouped callback so the focused
     * tests prove that a single-request transaction uses the validated parallel
     * restore contract and not a hidden serial publication path.
     */
    class FakePlannedCPUVerifierStateStage final : public IComputeStage
    {
    public:
        FakePlannedCPUVerifierStateStage(
            size_t bytes_per_row,
            uint8_t seed,
            CPUVerifierStateRestorePlanStatus plan_status =
                CPUVerifierStateRestorePlanStatus::Ready)
            : IComputeStage(DeviceId::cpu()),
              bytes_per_row_(bytes_per_row),
              snapshots_(bytes_per_row * 3),
              live_(bytes_per_row, 0),
              plan_status_(plan_status)
        {
            for (size_t row = 0; row < 3; ++row)
            {
                for (size_t byte = 0; byte < bytes_per_row_; ++byte)
                {
                    snapshots_[row * bytes_per_row_ + byte] =
                        static_cast<uint8_t>(seed + row * 17 + byte);
                }
            }
        }

        bool execute(IDeviceContext *ctx) override
        {
            (void)ctx;
            return true;
        }

        ComputeStageType type() const override { return ComputeStageType::COPY; }

        bool supportsBackend(ComputeBackendType backend) const override
        {
            (void)backend;
            return true;
        }

        bool hasVerifierStateCapture() const override { return true; }

        bool requiresVerifierStateCaptureForPublication() const override
        {
            return true;
        }

        std::optional<CPUSharedGDNTransaction> compact_transaction;
        CPUVerifierStateRestorePlanKind compact_kind = CPUVerifierStateRestorePlanKind::SharedGDNPrefixScatter;
        void *destination_override = nullptr;

        CPUVerifierStateRestorePlan planCPUVerifierStateRestoreRow(int row) override
        {
            planned_rows.push_back(row);
            if (plan_status_ != CPUVerifierStateRestorePlanStatus::Ready)
            {
                return {
                    .status = plan_status_,
                };
            }
            if (row < 0)
            {
                return {
                    .status = CPUVerifierStateRestorePlanStatus::NoOp,
                };
            }
            if (row >= 3 || bytes_per_row_ == 0)
            {
                return {
                    .status = CPUVerifierStateRestorePlanStatus::Invalid,
                };
            }
            if (compact_transaction)
                return {.status=CPUVerifierStateRestorePlanStatus::Ready,
                    .destination=destination_override ? destination_override : live_.data(),
                    .source=compact_transaction->slots,.bytes=bytes_per_row_,
                    .kind=compact_kind,
                    .shared_gdn_prefix=CPUSharedGDNAcceptedPrefix{*compact_transaction,row}};
            return {
                .status = CPUVerifierStateRestorePlanStatus::Ready,
                .destination = destination_override ? destination_override : live_.data(),
                .source = snapshots_.data() +
                          static_cast<size_t>(row) * bytes_per_row_,
                .bytes = bytes_per_row_,
            };
        }

        bool restoreVerifierStateCaptureRows(
            const int *host_row_indices,
            int request_count,
            void *stream) override
        {
            (void)host_row_indices;
            (void)request_count;
            (void)stream;
            ++legacy_restore_calls;
            return false;
        }

        void clearVerifierStateCaptureBindingAfterPublication() override
        {
            ++capture_binding_clear_calls;
        }

        StageDumpInfo buildDumpInfoImpl() const override { return {}; }

        [[nodiscard]] std::vector<uint8_t> expectedRow(int row) const
        {
            return std::vector<uint8_t>(
                snapshots_.begin() + static_cast<size_t>(row) * bytes_per_row_,
                snapshots_.begin() + static_cast<size_t>(row + 1) * bytes_per_row_);
        }

        [[nodiscard]] const std::vector<uint8_t> &live() const { return live_; }

        std::vector<int> planned_rows;
        int legacy_restore_calls = 0;
        int capture_binding_clear_calls = 0;

    private:
        size_t bytes_per_row_ = 0;
        std::vector<uint8_t> snapshots_;
        std::vector<uint8_t> live_;
        CPUVerifierStateRestorePlanStatus plan_status_ =
            CPUVerifierStateRestorePlanStatus::Unsupported;
    };

    /** @brief Two-token retained-candidate splice, deliberately without per-row snapshots. */
    class FakeNativeCPUPrefixStage final : public IComputeStage
    {
    public:
        explicit FakeNativeCPUPrefixStage(int *external = nullptr, bool empty = false)
            : IComputeStage(DeviceId::cpu()), destination_(external ? external : live_), empty_(empty)
        {
            write_ = {destination_, 2 * sizeof(int)};
        }
        bool execute(IDeviceContext *) override { return true; }
        ComputeStageType type() const override { return ComputeStageType::COPY; }
        bool supportsBackend(ComputeBackendType backend) const override
        { return backend == ComputeBackendType::CPU; }
        bool hasVerifierStateCapture() const override { return true; }
        bool requiresVerifierStateCaptureForPublication() const override { return true; }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }
        CPUVerifierStateRestorePlan planCPUVerifierStateRestoreRow(int row) override
        {
            ++planned;
            if (row < 0 || row >= 3) return {.status=CPUVerifierStateRestorePlanStatus::Invalid};
            return {.status=CPUVerifierStateRestorePlanStatus::Ready,
                .kind=CPUVerifierStateRestorePlanKind::NativeAcceptedPrefixCommit,
                .native_destinations=empty_ ? std::span<const CPUVerifierStateRestoreDestination>{} :
                    std::span<const CPUVerifierStateRestoreDestination>{&write_,1}};
        }
        bool restoreVerifierStateCaptureRow(int row, void *stream) override
        {
            if(stream || row<0 || row>=3) return false;
            ++commits;
            if(empty_)return true;
            // Read both prior words before the first live write, matching native alias-safe publication.
            const int prior[2]{destination_[0],destination_[1]};
            const int candidates[3]{20,21,22};
            const int accepted=row+1;
            for(int index=0;index<2;++index) {
                const int source=accepted-2+index;
                destination_[index]=source<0 ? prior[source+2] : candidates[source];
            }
            return true;
        }
        void clearVerifierStateCaptureBindingAfterPublication() override { ++clears; }
        int live_[2]{10,11};
        int planned=0,commits=0,clears=0;
    private:
        int *destination_;
        bool empty_;
        CPUVerifierStateRestoreDestination write_;
    };

    /** @brief Three request-owned histories whose legacy commit deliberately exposes partial-mutation bugs. */
    class FakeBatchedCPUPrefixStage final : public IComputeStage
    {
    public:
        explicit FakeBatchedCPUPrefixStage(bool invalid=false,int *external=nullptr)
            :IComputeStage(DeviceId::cpu()),invalid_(invalid),destination_(external?external:live.data()) {}
        bool execute(IDeviceContext *)override{return true;}
        ComputeStageType type()const override{return ComputeStageType::COPY;}
        bool supportsBackend(ComputeBackendType b)const override{return b==ComputeBackendType::CPU;}
        bool hasVerifierStateCapture()const override{return true;}
        bool requiresVerifierStateCaptureForPublication()const override{return true;}
        StageDumpInfo buildDumpInfoImpl()const override{return {};}
        bool planCPUVerifierStateRestoreRows(const int *rows,int requests,
            std::vector<CPUVerifierStateRestorePlan> &plans)override
        {
            ++planned;
            if(invalid_ || !rows || requests!=3)return false;
            int writes=0;
            for(int request=0;request<requests;++request) {
                if(rows[request]<0)continue;
                const int count=rows[request]-request*4+1;
                if(count<1 || count>3)return false;
                destinations_[writes++]={destination_+request*2,2*sizeof(int)};
            }
            plans.push_back({.status=CPUVerifierStateRestorePlanStatus::Ready,
                .kind=CPUVerifierStateRestorePlanKind::NativeAcceptedPrefixCommit,
                .native_destinations={destinations_.data(),std::size_t(writes)}});
            return true;
        }
        bool restoreVerifierStateCaptureRows(const int *rows,int requests,void *stream)override
        {
            ++commits;
            if(invalid_ || !rows || requests!=3 || stream)return false;
            for(int request=0;request<requests;++request) {
                if(rows[request]<0)continue;
                const int count=rows[request]-request*4+1;
                if(count<1 || count>3)return false;
                const int prior[2]{destination_[request*2],destination_[request*2+1]};
                for(int d=0;d<2;++d) {
                    const int candidate=count-2+d;
                    destination_[request*2+d]=candidate<0?prior[candidate+2]:100*request+20+candidate;
                }
            }
            return true;
        }
        void clearVerifierStateCaptureBindingAfterPublication()override{++clears;}
        std::array<int,6> live{10,11,110,111,210,211};
        int planned=0,commits=0,clears=0;
    private:
        bool invalid_;int *destination_;
        std::array<CPUVerifierStateRestoreDestination,3> destinations_{};
    };

    MTPSpecDecodeMetadataShape shapeFor(int requests = 1, int draft_tokens = 3)
    {
        MTPSpecDecodeMetadataShape shape;
        shape.max_requests = requests;
        shape.max_draft_tokens = draft_tokens;
        return shape;
    }

    MTPSpecStepPlan publishPlan(int accepted_count)
    {
        MTPSpecStepPlan plan;
        plan.request_id = 9;
        plan.draft_count = 3;
        plan.target_rows = 4;
        plan.accepted_count = accepted_count;
        return plan;
    }

    MTPDeviceVerifierStatePublicationShape devicePublicationShape(
        int request_count = 1,
        int target_rows = 4)
    {
        MTPDeviceVerifierStatePublicationShape shape;
        shape.request_count = request_count;
        shape.target_rows = target_rows;
        shape.request_id = 9;
        return shape;
    }

    MTPSpecStepPlan participantPlan(int participant_id, int accepted_count)
    {
        MTPSpecStepPlan plan;
        plan.request_index = participant_id;
        plan.request_id = 42;
        plan.draft_count = 3;
        plan.target_rows = 4;
        plan.valid_sampled_count = 4;
        plan.committed_output_count = 3;
        plan.accepted_count = accepted_count;
        plan.rejected_count = 0;
        plan.base_cached_tokens = 100;
        plan.target_cached_tokens = plan.base_cached_tokens + accepted_count;
        plan.accepted_state_slot_index =
            accepted_count > 0 ? accepted_count - 1 : kMTPSpecDecodeInvalidToken;
        plan.next_condition_token = 77;
        plan.all_drafts_accepted = accepted_count == plan.draft_count;
        if (plan.all_drafts_accepted)
        {
            plan.bonus_ready_token_row = 3;
            plan.bonus_ready_token_index = 3;
            plan.bonus_ready_state_slot_index = 3;
        }
        return plan;
    }

    MTPSpecStepPlanBatch planBatch(std::initializer_list<MTPSpecStepPlan> steps)
    {
        MTPSpecStepPlanBatch batch;
        batch.ok = true;
        batch.request_count = static_cast<int>(steps.size());
        batch.steps.assign(steps.begin(), steps.end());
        return batch;
    }
    /** @brief Supply exact immutable accepted-write declarations to the real outer stage. */
    class DeclaredPublicationStage final : public FakeVerifierStateStage
    {
    public:
        /** @brief Own only cold buffer metadata; no device or model state is simulated. */
        explicit DeclaredPublicationStage(std::vector<BufferBinding> outputs)
            : FakeVerifierStateStage(true), outputs_(std::move(outputs)) {}

        std::span<const BufferBinding> verifierStatePublicationOutputs() const noexcept override
        {
            return outputs_;
        }

    private:
        std::vector<BufferBinding> outputs_;
    };
} // namespace

TEST(Test__MTPSpecStateContract, BuildsAcceptAllPlanWithBonusReadyRow)
{
    MTPSpecDecodeRequest request;
    request.request_id = 17;
    request.vocab_size = 100;
    request.draft_tokens = {7, 9, 8};
    request.sampled_tokens = {7, 9, 8, 4};

    MTPSpecDecodeMetadataBatch metadata =
        buildMTPSpecDecodeMetadataBatch(
            shapeFor(),
            {request},
            /*committed_output_counts=*/{3},
            /*stopped_flags=*/{0});
    ASSERT_TRUE(metadata.ok) << metadata.error;

    MTPSpecStepPlanBatch plans =
        buildMTPSpecStepPlans(
            metadata,
            /*base_cached_tokens=*/std::vector<int32_t>{128});
    ASSERT_TRUE(plans.ok) << plans.error;
    ASSERT_THAT(plans.steps, SizeIs(1));

    const MTPSpecStepPlan &step = plans.steps.front();
    EXPECT_EQ(step.request_index, 0);
    EXPECT_EQ(step.request_id, 17);
    EXPECT_EQ(step.draft_count, 3);
    EXPECT_EQ(step.target_rows, 4);
    EXPECT_EQ(step.accepted_count, 3);
    EXPECT_EQ(step.committed_output_count, 3);
    EXPECT_EQ(step.valid_sampled_count, 4);
    EXPECT_EQ(step.rejected_count, 0);
    EXPECT_EQ(step.base_cached_tokens, 128);
    EXPECT_EQ(step.target_cached_tokens, 131);
    EXPECT_EQ(step.accepted_state_slot_index, 2);
    EXPECT_FALSE(step.requiresCorrectionReplay());
    EXPECT_TRUE(step.publishesAcceptedState());
    EXPECT_TRUE(step.all_drafts_accepted);
    EXPECT_TRUE(step.hasBonusReadyToken());
    EXPECT_EQ(step.bonus_ready_token_row, 3);
    EXPECT_EQ(step.bonus_ready_token_index, 3);
    EXPECT_EQ(step.bonus_ready_state_slot_index, 3);
    ASSERT_TRUE(step.verifier_input_identity.has_value());
    EXPECT_EQ(step.verifier_input_identity->draft_depth, 2);
    EXPECT_THAT(
        step.verifier_input_identity->verifier_input_tokens,
        ElementsAre(7, 9, 8));
}

TEST(Test__MTPSpecStateContract, CommonAcceptedPrefixLeavesMatchingParticipantsDirect)
{
    std::vector<MTPSpecStepPlan> participants = {
        participantPlan(/*participant_id=*/0, /*accepted_count=*/3),
        participantPlan(/*participant_id=*/1, /*accepted_count=*/3),
    };

    MTPSpecCommonStepPlan common =
        coordinateMTPSpecCommonAcceptedPrefix(participants);

    ASSERT_TRUE(common.ok) << common.error;
    EXPECT_EQ(common.common_accepted_count, 3);
    EXPECT_TRUE(common.all_participants_direct);
    EXPECT_FALSE(common.clamped_participant_suffix);
    ASSERT_THAT(common.clamped_steps, SizeIs(2));
    EXPECT_EQ(common.clamped_steps[0].accepted_count, 3);
    EXPECT_EQ(common.clamped_steps[1].accepted_count, 3);
    EXPECT_TRUE(common.clamped_steps[0].hasBonusReadyToken());
}

TEST(Test__MTPSpecStateContract, CommonAcceptedPrefixClampsLongerParticipant)
{
    std::vector<MTPSpecStepPlan> participants = {
        participantPlan(/*participant_id=*/0, /*accepted_count=*/3),
        participantPlan(/*participant_id=*/1, /*accepted_count=*/1),
    };
    /*
     * Participant 1 is already at the common prefix, but it still carries a
     * participant-local correction suffix. Once any other participant is
     * shortened, the grouped publisher must clear every unshared suffix and
     * publish only the shared serial-decode prefix.
     */
    participants[1].correction_replay_start_index = 1;
    participants[1].correction_replay_count = 1;

    MTPSpecCommonStepPlan common =
        coordinateMTPSpecCommonAcceptedPrefix(participants);

    ASSERT_TRUE(common.ok) << common.error;
    EXPECT_EQ(common.common_accepted_count, 1);
    EXPECT_FALSE(common.all_participants_direct);
    EXPECT_TRUE(common.clamped_participant_suffix);
    ASSERT_THAT(common.clamped_steps, SizeIs(2));

    for (const MTPSpecStepPlan &step : common.clamped_steps)
    {
        EXPECT_EQ(step.accepted_count, 1);
        EXPECT_EQ(step.target_cached_tokens, step.base_cached_tokens + 1);
        EXPECT_EQ(step.accepted_state_slot_index, 0);
        EXPECT_FALSE(step.hasBonusReadyToken());
        EXPECT_FALSE(step.requiresCorrectionReplay());
        EXPECT_FALSE(step.all_drafts_accepted);
    }
}

TEST(Test__MTPSpecStateContract, CommonAcceptedPrefixRejectsDifferentTokenStreams)
{
    std::vector<MTPSpecStepPlan> participants = {
        participantPlan(/*participant_id=*/0, /*accepted_count=*/2),
        participantPlan(/*participant_id=*/1, /*accepted_count=*/2),
    };
    participants[1].next_condition_token = 88;

    MTPSpecCommonStepPlan common =
        coordinateMTPSpecCommonAcceptedPrefix(participants);

    EXPECT_FALSE(common.ok);
    EXPECT_THAT(common.error, HasSubstr("different MTP speculative step"));
}

TEST(Test__MTPSpecStateContract, BuildsRejectedSuffixPlanWithCorrectionReplay)
{
    MTPSpecDecodeRequest request;
    request.request_id = 23;
    request.vocab_size = 100;
    request.draft_tokens = {7, 9, 9};
    request.sampled_tokens = {
        7,
        9,
        3,
        kMTPSpecDecodeInvalidToken};

    MTPSpecDecodeMetadataBatch metadata =
        buildMTPSpecDecodeMetadataBatch(
            shapeFor(),
            {request},
            /*committed_output_counts=*/{3},
            /*stopped_flags=*/{0});
    ASSERT_TRUE(metadata.ok) << metadata.error;

    MTPSpecStepPlanBatch plans =
        buildMTPSpecStepPlans(
            metadata,
            /*base_cached_tokens=*/std::vector<int32_t>{64});
    ASSERT_TRUE(plans.ok) << plans.error;
    ASSERT_THAT(plans.steps, SizeIs(1));

    const MTPSpecStepPlan &step = plans.steps.front();
    EXPECT_EQ(step.request_id, 23);
    EXPECT_EQ(step.accepted_count, 2);
    EXPECT_EQ(step.target_cached_tokens, 66);
    EXPECT_EQ(step.accepted_state_slot_index, 1);
    EXPECT_EQ(step.rejected_count, 1);
    EXPECT_TRUE(step.hasRejectedSuffix());
    EXPECT_TRUE(step.requiresCorrectionReplay());
    EXPECT_EQ(step.correction_replay_start_index, 2);
    EXPECT_EQ(step.correction_replay_count, 1);
    EXPECT_FALSE(step.hasBonusReadyToken());
    EXPECT_FALSE(step.all_drafts_accepted);
}

TEST(Test__MTPSpecStateContract, StoppedRejectedTokenDoesNotReplayCorrection)
{
    MTPSpecDecodeRequest request;
    request.request_id = 31;
    request.vocab_size = 100;
    request.draft_tokens = {7, 9, 8};
    request.sampled_tokens = {
        7,
        3,
        kMTPSpecDecodeInvalidToken,
        kMTPSpecDecodeInvalidToken};

    MTPSpecDecodeMetadataBatch metadata =
        buildMTPSpecDecodeMetadataBatchWithStateCommitCounts(
            shapeFor(),
            {request},
            /*committed_output_counts=*/{2},
            /*target_verifier_state_commit_counts=*/{1},
            /*stopped_flags=*/{1});
    ASSERT_TRUE(metadata.ok) << metadata.error;

    MTPSpecStepPlanBatch plans =
        buildMTPSpecStepPlans(
            metadata,
            /*base_cached_tokens=*/std::vector<int32_t>{8});
    ASSERT_TRUE(plans.ok) << plans.error;
    ASSERT_THAT(plans.steps, SizeIs(1));

    const MTPSpecStepPlan &step = plans.steps.front();
    EXPECT_TRUE(step.stopped);
    EXPECT_EQ(step.accepted_count, 1);
    EXPECT_EQ(step.target_cached_tokens, 9);
    EXPECT_EQ(step.accepted_state_slot_index, 0);
    EXPECT_EQ(step.committed_output_count, 2);
    EXPECT_FALSE(step.requiresCorrectionReplay());
    EXPECT_FALSE(step.hasBonusReadyToken());
}

TEST(Test__MTPSpecStateContract, DiscardedRequestDoesNotPublishState)
{
    MTPSpecDecodeRequest request;
    request.request_id = 41;
    request.vocab_size = 100;
    request.draft_tokens = {7, 9};
    request.sampled_tokens = {
        kMTPSpecDecodeInvalidToken,
        kMTPSpecDecodeInvalidToken,
        kMTPSpecDecodeInvalidToken};
    request.discarded = true;
    request.backup_next_token = 42;

    MTPSpecDecodeMetadataBatch metadata =
        buildMTPSpecDecodeMetadataBatch(
            shapeFor(/*requests=*/1, /*draft_tokens=*/2),
            {request},
            /*committed_output_counts=*/{0},
            /*stopped_flags=*/{0});
    ASSERT_TRUE(metadata.ok) << metadata.error;

    MTPSpecStepPlanBatch plans =
        buildMTPSpecStepPlans(
            metadata,
            /*base_cached_tokens=*/std::vector<int32_t>{11});
    ASSERT_TRUE(plans.ok) << plans.error;
    ASSERT_THAT(plans.steps, SizeIs(1));

    const MTPSpecStepPlan &step = plans.steps.front();
    EXPECT_EQ(step.accepted_count, 0);
    EXPECT_EQ(step.target_cached_tokens, 11);
    EXPECT_EQ(step.accepted_state_slot_index, kMTPSpecDecodeInvalidToken);
    EXPECT_EQ(step.next_condition_token, 42);
    EXPECT_FALSE(step.publishesAcceptedState());
    EXPECT_FALSE(step.requiresCorrectionReplay());
    EXPECT_FALSE(step.hasBonusReadyToken());
}

TEST(Test__MTPSpecStateContract, AllowsGlobalStateSlotsAcrossMultipleRequests)
{
    MTPSpecDecodeRequest accept_all;
    accept_all.request_id = 1;
    accept_all.vocab_size = 100;
    accept_all.draft_tokens = {7, 9, 8};
    accept_all.sampled_tokens = {7, 9, 8, 4};

    MTPSpecDecodeRequest reject_after_first;
    reject_after_first.request_id = 2;
    reject_after_first.vocab_size = 100;
    reject_after_first.draft_tokens = {11, 12, 13};
    reject_after_first.sampled_tokens = {
        11,
        77,
        kMTPSpecDecodeInvalidToken,
        kMTPSpecDecodeInvalidToken};

    MTPSpecDecodeMetadataBatch metadata =
        buildMTPSpecDecodeMetadataBatch(
            shapeFor(/*requests=*/2, /*draft_tokens=*/3),
            {accept_all, reject_after_first},
            /*committed_output_counts=*/{3, 2},
            /*stopped_flags=*/{0, 0});
    ASSERT_TRUE(metadata.ok) << metadata.error;

    MTPSpecStepPlanBatch plans =
        buildMTPSpecStepPlans(
            metadata,
            /*base_cached_tokens=*/std::vector<int32_t>{100, 200});
    ASSERT_TRUE(plans.ok) << plans.error;
    ASSERT_THAT(plans.steps, SizeIs(2));

    EXPECT_EQ(plans.steps[0].accepted_state_slot_index, 2);
    EXPECT_EQ(plans.steps[0].bonus_ready_state_slot_index, 3);
    EXPECT_EQ(plans.steps[0].target_cached_tokens, 103);

    EXPECT_EQ(plans.steps[1].accepted_count, 1);
    EXPECT_EQ(plans.steps[1].accepted_state_slot_index, 4);
    EXPECT_EQ(plans.steps[1].target_cached_tokens, 201);
    EXPECT_TRUE(plans.steps[1].requiresCorrectionReplay());
}

TEST(Test__MTPSpecStateContract, TransactionDriverBuildsBatchedAcceptedOutcomePlan)
{
    MTPSpecDecodeAcceptedOutcome accept_all;
    accept_all.request_id = 10;
    accept_all.vocab_size = 100;
    accept_all.draft_count = 3;
    accept_all.committed_output_tokens = {7, 9, 8};
    accept_all.bonus_ready_token = 4;
    accept_all.accepted_verifier_input_prefix = 3;
    accept_all.target_verifier_state_commit_count = 3;
    accept_all.all_drafts_accepted = true;

    MTPSpecDecodeAcceptedOutcome reject_after_first;
    reject_after_first.request_id = 11;
    reject_after_first.vocab_size = 100;
    reject_after_first.draft_count = 2;
    reject_after_first.committed_output_tokens = {11, 77};
    reject_after_first.accepted_verifier_input_prefix = 1;
    reject_after_first.target_verifier_state_commit_count = 1;
    reject_after_first.all_drafts_accepted = false;

    MTPSpecDecodeMetadataShape shape;
    shape.max_requests = 2;
    shape.max_draft_tokens = 3;

    MTPSpecTransactionBatchPlan plan =
        buildMTPSpecTransactionBatchPlanFromAcceptedOutcomes(
            shape,
            {accept_all, reject_after_first},
            /*base_cached_tokens=*/{100, 200});

    ASSERT_TRUE(plan.ok) << plan.error;
    EXPECT_EQ(plan.request_count, 2);
    EXPECT_EQ(plan.metadata.total_target_query_tokens, 7);
    EXPECT_THAT(plan.publication_plan.base_cached_tokens,
                ElementsAre(100, 200));
    EXPECT_THAT(plan.publication_plan.target_cached_tokens,
                ElementsAre(103, 201));
    ASSERT_THAT(plan.step_plans.steps, SizeIs(2));

    const MTPSpecStepPlan &first = plan.step_plans.steps[0];
    EXPECT_EQ(first.request_id, 10);
    EXPECT_EQ(first.accepted_count, 3);
    EXPECT_EQ(first.accepted_state_slot_index, 2);
    EXPECT_EQ(first.bonus_ready_state_slot_index, 3);
    EXPECT_TRUE(first.all_drafts_accepted);
    EXPECT_FALSE(first.requiresCorrectionReplay());

    const MTPSpecStepPlan &second = plan.step_plans.steps[1];
    EXPECT_EQ(second.request_id, 11);
    EXPECT_EQ(second.accepted_count, 1);
    EXPECT_EQ(second.accepted_state_slot_index, 4)
        << "request 1's accepted slot must refer to the flattened verifier batch";
    EXPECT_EQ(second.correction_replay_start_index, 1);
    EXPECT_EQ(second.correction_replay_count, 1);
    EXPECT_TRUE(second.requiresCorrectionReplay());
}

TEST(Test__MTPSpecStateContract, TransactionDriverBuildsBatchedDeviceRejectionOutcomePlan)
{
    MTPDecodeCatchupGreedyRequest accept_all_request;
    accept_all_request.draft_tokens = {7, 9, 8};

    MTPDeviceRejectionBatchOutcome accept_all;
    accept_all.ok = true;
    accept_all.output_tokens[0] = 7;
    accept_all.output_tokens[1] = 9;
    accept_all.output_tokens[2] = 8;
    accept_all.output_token_count = 3;
    accept_all.accepted_speculative_prefix = 2;
    accept_all.target_verifier_state_commit_count = 3;
    accept_all.ready_token = 4;
    accept_all.all_speculative_accepted = true;
    accept_all.consumed_verifier_rows = 2;
    accept_all.sampled_terminal = true;

    MTPDecodeCatchupGreedyRequest reject_after_first_request;
    reject_after_first_request.draft_tokens = {11, 12, 13};

    MTPDeviceRejectionBatchOutcome reject_after_first;
    reject_after_first.ok = true;
    reject_after_first.output_tokens[0] = 11;
    reject_after_first.output_tokens[1] = 77;
    reject_after_first.output_token_count = 2;
    reject_after_first.accepted_speculative_prefix = 0;
    reject_after_first.target_verifier_state_commit_count = 1;
    reject_after_first.ready_token = -1;
    reject_after_first.rejected_verified_token = 77;
    reject_after_first.all_speculative_accepted = false;
    reject_after_first.consumed_verifier_rows = 1;

    MTPSpecDecodeMetadataShape shape;
    shape.max_requests = 2;
    shape.max_draft_tokens = 3;

    MTPSpecTransactionBatchPlan plan =
        buildMTPSpecTransactionBatchPlanFromDeviceRejectionOutcomes(
            shape,
            /*request_ids=*/{10, 11},
            /*vocab_size=*/100,
            {accept_all_request, reject_after_first_request},
            {accept_all, reject_after_first},
            /*base_cached_tokens=*/{100, 200});

    ASSERT_TRUE(plan.ok) << plan.error;
    EXPECT_EQ(plan.request_count, 2);
    EXPECT_EQ(plan.metadata.total_target_query_tokens, 8)
        << "both requests keep padded draft+bonus rows in one verifier batch";
    EXPECT_THAT(plan.metadata.valid_sampled_counts, ElementsAre(4, 2));
    EXPECT_THAT(plan.metadata.accepted_draft_prefixes, ElementsAre(3, 1));
    EXPECT_THAT(plan.metadata.committed_output_counts, ElementsAre(3, 2));
    EXPECT_THAT(plan.metadata.target_verifier_state_commit_counts,
                ElementsAre(3, 1));
    EXPECT_THAT(plan.metadata.next_condition_tokens, ElementsAre(4, 77));
    EXPECT_THAT(plan.publication_plan.target_cached_tokens,
                ElementsAre(103, 201));
    ASSERT_THAT(plan.step_plans.steps, SizeIs(2));

    const MTPSpecStepPlan &first = plan.step_plans.steps[0];
    EXPECT_EQ(first.request_id, 10);
    EXPECT_EQ(first.accepted_count, 3);
    EXPECT_EQ(first.accepted_state_slot_index, 2);
    EXPECT_EQ(first.bonus_ready_state_slot_index, 3);
    EXPECT_TRUE(first.all_drafts_accepted);
    EXPECT_FALSE(first.requiresCorrectionReplay());

    const MTPSpecStepPlan &second = plan.step_plans.steps[1];
    EXPECT_EQ(second.request_id, 11);
    EXPECT_EQ(second.accepted_count, 1);
    EXPECT_EQ(second.accepted_state_slot_index, 4);
    EXPECT_EQ(second.correction_replay_start_index, 1);
    EXPECT_EQ(second.correction_replay_count, 1);
    EXPECT_TRUE(second.requiresCorrectionReplay());
}

TEST(Test__MTPSpecStateContract, TransactionDriverBuildsGroupedOutcomePublicationPlan)
{
    MTPDecodeCatchupGreedyRequest request;
    request.draft_tokens = {7, 9, 8};

    MTPDeviceRejectionBatchOutcome outcome;
    outcome.ok = true;
    outcome.output_tokens[0] = 7;
    outcome.output_tokens[1] = 9;
    outcome.output_tokens[2] = 8;
    outcome.output_token_count = 3;
    outcome.accepted_speculative_prefix = 2;
    outcome.target_verifier_state_commit_count = 3;
    outcome.ready_token = 4;
    outcome.all_speculative_accepted = true;
    outcome.consumed_verifier_rows = 2;
    outcome.sampled_terminal = true;

    MTPSpecTransactionBatchPlan plan =
        buildMTPSpecTransactionBatchPlanFromDeviceRejectionOutcomes(
            shapeFor(/*requests=*/1, /*draft_tokens=*/3),
            /*request_ids=*/{10},
            /*vocab_size=*/100,
            {request},
            {outcome},
            /*base_cached_tokens=*/{100});

    ASSERT_TRUE(plan.ok) << plan.error;
    ASSERT_THAT(plan.step_plans.steps, SizeIs(1));
    EXPECT_EQ(plan.step_plans.steps.front().accepted_count, 3);
    EXPECT_EQ(plan.step_plans.steps.front().accepted_state_slot_index, 2);
}

TEST(Test__MTPSpecStateContract,
     TransactionDriverUsesDeviceSelectedWidthForDynamicDepthFullAcceptance)
{
    /*
     * The graph is captured for six verifier inputs, while the resident depth
     * controller selects four comparison rows for this replay.  Full acceptance
     * therefore describes five verifier input states, plus one ready-token row.
     * Treating all six capacity rows as active reproduces the long-context HTTP
     * failure caught by the CUDA2 LLEP dynamic-depth E2E lane.
     */
    MTPDecodeCatchupGreedyRequest request;
    request.draft_tokens = {7, 9, 8, 6, 5, 4};

    MTPDeviceRejectionBatchOutcome outcome;
    outcome.ok = true;
    outcome.output_tokens[0] = 7;
    outcome.output_tokens[1] = 9;
    outcome.output_tokens[2] = 8;
    outcome.output_tokens[3] = 6;
    outcome.output_tokens[4] = 5;
    outcome.output_token_count = 5;
    outcome.accepted_speculative_prefix = 4;
    outcome.target_verifier_state_commit_count = 5;
    outcome.ready_token = 3;
    outcome.rejected_verified_token = -1;
    outcome.all_speculative_accepted = true;
    outcome.consumed_verifier_rows = 4;
    outcome.sampled_terminal = true;

    MTPSpecTransactionBatchPlan plan =
        buildMTPSpecTransactionBatchPlanFromDeviceRejectionOutcomes(
            shapeFor(/*requests=*/1, /*draft_tokens=*/6),
            /*request_ids=*/{10},
            /*vocab_size=*/100,
            {request},
            {outcome},
            /*base_cached_tokens=*/{100});

    ASSERT_TRUE(plan.ok) << plan.error;
    ASSERT_THAT(plan.metadata.transactions, SizeIs(1));
    EXPECT_EQ(plan.metadata.transactions.front().target_query_len, 6);
    EXPECT_THAT(plan.metadata.accepted_draft_prefixes, ElementsAre(5));
    EXPECT_THAT(plan.metadata.valid_sampled_counts, ElementsAre(6));
    EXPECT_THAT(plan.metadata.next_condition_tokens, ElementsAre(3));
    ASSERT_THAT(plan.step_plans.steps, SizeIs(1));
    EXPECT_EQ(plan.step_plans.steps.front().accepted_count, 5);
    EXPECT_TRUE(plan.step_plans.steps.front().all_drafts_accepted);
}

TEST(Test__MTPSpecStateContract,
     TransactionDriverRejectsMalformedDynamicDepthFullAcceptance)
{
    MTPDecodeCatchupGreedyRequest request;
    request.draft_tokens = {7, 9, 8, 6, 5, 4};

    MTPDeviceRejectionBatchOutcome outcome;
    outcome.ok = true;
    outcome.output_tokens[0] = 7;
    outcome.output_tokens[1] = 9;
    outcome.output_tokens[2] = 8;
    outcome.output_token_count = 3;
    outcome.accepted_speculative_prefix = 4;
    outcome.target_verifier_state_commit_count = 5;
    outcome.ready_token = 3;
    outcome.all_speculative_accepted = true;
    outcome.consumed_verifier_rows = 4;
    outcome.sampled_terminal = true;

    const MTPSpecTransactionBatchPlan plan =
        buildMTPSpecTransactionBatchPlanFromDeviceRejectionOutcomes(
            shapeFor(/*requests=*/1, /*draft_tokens=*/6),
            /*request_ids=*/{10},
            /*vocab_size=*/100,
            {request},
            {outcome},
            /*base_cached_tokens=*/{100});

    EXPECT_FALSE(plan.ok);
    EXPECT_THAT(plan.error, HasSubstr("all-accepted active-width outcome"));
}

TEST(Test__MTPSpecStateContract,
     TransactionDriverPreservesEveryGroupedCommitBoundary)
{
    using namespace sampling_math;

    /*
     * Exercise the complete runtime-M inventory rather than one model depth.
     * Every interior boundary is a successful serial-visible transaction with
     * a pending condition token, not a rejection and not a full-batch bonus.
     */
    for (int draft_count = 2;
         draft_count <= kSpeculativeBatchMaxRows;
         ++draft_count)
    {
        MTPDecodeCatchupGreedyRequest request;
        request.draft_tokens.resize(static_cast<size_t>(draft_count));
        for (int row = 0; row < draft_count; ++row)
            request.draft_tokens[static_cast<size_t>(row)] = 1000 + row;

        for (int commit_count = 1;
             commit_count < draft_count;
             ++commit_count)
        {
            SCOPED_TRACE(::testing::Message()
                         << "draft_count=" << draft_count
                         << " commit_count=" << commit_count);

            MTPDeviceRejectionBatchOutcome outcome;
            outcome.ok = true;
            outcome.output_token_count = commit_count;
            for (int row = 0; row < commit_count; ++row)
            {
                outcome.output_tokens[static_cast<size_t>(row)] =
                    request.draft_tokens[static_cast<size_t>(row)];
            }
            outcome.accepted_speculative_prefix = commit_count - 1;
            outcome.target_verifier_state_commit_count = commit_count;
            outcome.ready_token = 2000 + commit_count;
            outcome.rejected_verified_token = -1;
            outcome.stopped_on_output = false;
            outcome.all_speculative_accepted = false;
            outcome.consumed_verifier_rows = commit_count - 1;
            outcome.sampled_terminal = false;
            outcome.commit_boundary_clipped = true;

            MTPSpecTransactionBatchPlan plan =
                buildMTPSpecTransactionBatchPlanFromDeviceRejectionOutcomes(
                    shapeFor(/*requests=*/1, draft_count),
                    /*request_ids=*/{10},
                    /*vocab_size=*/10000,
                    {request},
                    {outcome},
                    /*base_cached_tokens=*/{100});

            ASSERT_TRUE(plan.ok) << plan.error;
            EXPECT_THAT(plan.metadata.valid_sampled_counts,
                        ElementsAre(commit_count));
            EXPECT_THAT(plan.metadata.accepted_draft_prefixes,
                        ElementsAre(commit_count));
            EXPECT_THAT(plan.metadata.committed_output_counts,
                        ElementsAre(commit_count));
            EXPECT_THAT(plan.metadata.target_verifier_state_commit_counts,
                        ElementsAre(commit_count));
            EXPECT_THAT(plan.metadata.next_condition_tokens,
                        ElementsAre(outcome.ready_token));
            EXPECT_THAT(plan.metadata.all_drafts_accepted_flags,
                        ElementsAre(0));
            EXPECT_THAT(plan.metadata.bonus_ready_token_rows,
                        ElementsAre(kMTPSpecDecodeInvalidToken));
            EXPECT_THAT(plan.publication_plan.target_cached_tokens,
                        ElementsAre(100 + commit_count));

            ASSERT_THAT(plan.step_plans.steps, SizeIs(1));
            const MTPSpecStepPlan &step = plan.step_plans.steps.front();
            EXPECT_EQ(step.accepted_count, commit_count);
            EXPECT_EQ(step.next_condition_token, outcome.ready_token);
            EXPECT_FALSE(step.all_drafts_accepted);
            EXPECT_FALSE(step.stopped);
            EXPECT_FALSE(step.requiresCorrectionReplay());
            EXPECT_EQ(step.bonus_ready_state_slot_index,
                      kMTPSpecDecodeInvalidToken);
        }
    }
}

TEST(Test__MTPSpecStateContract, TransactionDriverRejectsInvalidDeviceRejectionOutcome)
{
    MTPDecodeCatchupGreedyRequest request;
    request.draft_tokens = {7, 9};

    MTPDeviceRejectionBatchOutcome invalid;
    invalid.ok = true;
    invalid.output_token_count = 0;

    MTPSpecDecodeMetadataShape shape;
    shape.max_requests = 1;
    shape.max_draft_tokens = 2;

    MTPSpecTransactionBatchPlan plan =
        buildMTPSpecTransactionBatchPlanFromDeviceRejectionOutcomes(
            shape,
            /*request_ids=*/{10},
            /*vocab_size=*/100,
            {request},
            {invalid},
            /*base_cached_tokens=*/{100});

    EXPECT_FALSE(plan.ok);
    EXPECT_THAT(plan.error, HasSubstr("outcome 0 failed"));
    EXPECT_THAT(plan.error, HasSubstr("token count"));
}

TEST(Test__MTPSpecStateContract, TransactionDriverRejectsBaseCacheCountMismatch)
{
    MTPSpecDecodeAcceptedOutcome outcome;
    outcome.request_id = 10;
    outcome.vocab_size = 100;
    outcome.draft_count = 2;
    outcome.committed_output_tokens = {7};
    outcome.accepted_verifier_input_prefix = 1;
    outcome.target_verifier_state_commit_count = 1;

    MTPSpecDecodeMetadataShape shape;
    shape.max_requests = 2;
    shape.max_draft_tokens = 2;

    MTPSpecTransactionBatchPlan plan =
        buildMTPSpecTransactionBatchPlanFromAcceptedOutcomes(
            shape,
            {outcome},
            /*base_cached_tokens=*/{});

    EXPECT_FALSE(plan.ok);
    EXPECT_THAT(plan.error, HasSubstr("base-cache vector"));
}

TEST(Test__MTPSpecStateContract, TransactionDriverBuildsGreedyCatchupPlan)
{
    MTPDecodeCatchupGreedyRequest request;
    request.draft_tokens = {7, 9, 8};

    MTPDecodeCatchupGreedyResult result;
    result.ok = true;
    result.accepted_tokens = {7, 9, 3};
    result.verifier_tokens = {9, 3};
    result.all_speculative_accepted = false;
    result.stopped_on_output = false;
    result.accepted_speculative_prefix = 1;
    result.rejected_verified_token = 3;
    result.target_verifier_state_commit_count = 2;

    MTPSpecTransactionBatchPlan plan =
        buildMTPSpecTransactionBatchPlanFromGreedyCatchup(
            shapeFor(/*requests=*/1, /*draft_tokens=*/3),
            /*request_id=*/23,
            /*vocab_size=*/100,
            request,
            result,
            /*base_cached_tokens=*/64);

    ASSERT_TRUE(plan.ok) << plan.error;
    ASSERT_THAT(plan.step_plans.steps, SizeIs(1));
    const MTPSpecStepPlan &step = plan.step_plans.steps.front();
    EXPECT_EQ(step.request_id, 23);
    EXPECT_EQ(step.accepted_count, 2);
    EXPECT_EQ(step.base_cached_tokens, 64);
    EXPECT_EQ(step.target_cached_tokens, 66);
    EXPECT_EQ(step.accepted_state_slot_index, 1);
    EXPECT_EQ(step.correction_replay_start_index, 2);
    EXPECT_EQ(step.correction_replay_count, 1);
    ASSERT_TRUE(step.verifier_input_identity.has_value());
    EXPECT_EQ(step.verifier_input_identity->draft_depth, 2);
    EXPECT_THAT(
        step.verifier_input_identity->verifier_input_tokens,
        ElementsAre(7, 9, 8));
}

TEST(Test__MTPSpecStateContract, TransactionDriverBuildsBatchedGreedyCatchupPlan)
{
    MTPDecodeCatchupGreedyRequest accept_all_request;
    accept_all_request.draft_tokens = {7, 9, 8};
    MTPDecodeCatchupGreedyResult accept_all_result =
        buildAllPositionMTPDecodeCatchupGreedyResult(
            accept_all_request,
            /*sampled_verifier_rows=*/{9, 8, 4});
    ASSERT_TRUE(accept_all_result.ok) << accept_all_result.error;

    MTPDecodeCatchupGreedyRequest reject_request;
    reject_request.draft_tokens = {11, 12, 13};
    MTPDecodeCatchupGreedyResult reject_result =
        buildAllPositionMTPDecodeCatchupGreedyResult(
            reject_request,
            /*sampled_verifier_rows=*/{77, 123, 123});
    ASSERT_TRUE(reject_result.ok) << reject_result.error;

    MTPSpecTransactionBatchPlan plan =
        buildMTPSpecTransactionBatchPlanFromGreedyCatchups(
            shapeFor(/*requests=*/2, /*draft_tokens=*/3),
            /*request_ids=*/{10, 11},
            /*vocab_size=*/100,
            {accept_all_request, reject_request},
            {accept_all_result, reject_result},
            /*base_cached_tokens=*/{100, 200});

    ASSERT_TRUE(plan.ok) << plan.error;
    EXPECT_EQ(plan.request_count, 2);
    EXPECT_EQ(plan.metadata.total_target_query_tokens, 8);
    ASSERT_THAT(plan.step_plans.steps, SizeIs(2));

    const MTPSpecStepPlan &first = plan.step_plans.steps[0];
    EXPECT_EQ(first.request_id, 10);
    EXPECT_EQ(first.accepted_count, 3);
    EXPECT_EQ(first.target_cached_tokens, 103);
    EXPECT_EQ(first.accepted_state_slot_index, 2);
    EXPECT_EQ(first.bonus_ready_state_slot_index, 3);
    EXPECT_FALSE(first.requiresCorrectionReplay());
    ASSERT_TRUE(first.verifier_input_identity.has_value());
    EXPECT_THAT(
        first.verifier_input_identity->verifier_input_tokens,
        ElementsAre(7, 9, 8));

    const MTPSpecStepPlan &second = plan.step_plans.steps[1];
    EXPECT_EQ(second.request_id, 11);
    EXPECT_EQ(second.accepted_count, 1);
    EXPECT_EQ(second.target_cached_tokens, 201);
    EXPECT_EQ(second.accepted_state_slot_index, 4);
    EXPECT_EQ(second.correction_replay_start_index, 1);
    EXPECT_EQ(second.correction_replay_count, 1);
    EXPECT_TRUE(second.requiresCorrectionReplay());
    ASSERT_TRUE(second.verifier_input_identity.has_value());
    EXPECT_THAT(
        second.verifier_input_identity->verifier_input_tokens,
        ElementsAre(11, 12, 13));
}

TEST(Test__MTPSpecStateContract, TransactionDriverBuildsGreedyGroupedOutcomePublicationPlan)
{
    MTPDecodeCatchupGreedyRequest request;
    request.draft_tokens = {7, 9, 8};
    MTPDecodeCatchupGreedyResult result =
        buildAllPositionMTPDecodeCatchupGreedyResult(
            request,
            /*sampled_verifier_rows=*/{9, 8, 4});
    ASSERT_TRUE(result.ok) << result.error;

    MTPSpecTransactionBatchPlan plan =
        buildMTPSpecTransactionBatchPlanFromGreedyCatchup(
            shapeFor(/*requests=*/1, /*draft_tokens=*/3),
            /*request_id=*/23,
            /*vocab_size=*/100,
            request,
            result,
            /*base_cached_tokens=*/64);

    ASSERT_TRUE(plan.ok) << plan.error;
    ASSERT_THAT(plan.step_plans.steps, SizeIs(1));
    EXPECT_EQ(plan.step_plans.steps.front().request_id, 23);
    EXPECT_EQ(plan.step_plans.steps.front().accepted_count, 3);
    EXPECT_EQ(plan.step_plans.steps.front().accepted_state_slot_index, 2);
}

TEST(Test__MTPSpecStateContract, RejectsPublicationThatDriftsFromMetadata)
{
    MTPSpecDecodeRequest request;
    request.vocab_size = 100;
    request.draft_tokens = {7, 9};
    request.sampled_tokens = {7, 9, 4};

    MTPSpecDecodeMetadataShape shape = shapeFor(/*requests=*/1, /*draft_tokens=*/2);
    MTPSpecDecodeMetadataBatch metadata =
        buildMTPSpecDecodeMetadataBatch(
            shape,
            {request},
            /*committed_output_counts=*/{2},
            /*stopped_flags=*/{0});
    ASSERT_TRUE(metadata.ok) << metadata.error;

    MTPSpecDecodeStateCommitPlan commit_plan =
        buildMTPSpecDecodeStateCommitPlan(metadata);
    ASSERT_TRUE(commit_plan.ok) << commit_plan.error;
    MTPSpecDecodeStatePublicationPlan publication =
        buildMTPSpecDecodeStatePublicationPlan(
            commit_plan,
            /*base_cached_tokens=*/{50});
    ASSERT_TRUE(publication.ok) << publication.error;

    publication.target_cached_tokens[0] = 99;
    MTPSpecStepPlanBatch plans =
        buildMTPSpecStepPlans(metadata, publication);
    EXPECT_FALSE(plans.ok);
    EXPECT_THAT(plans.error, HasSubstr("target cached-token count"));
}

TEST(Test__MTPSpecStateContract, PublisherRestoresAcceptedRowOnCapturedStages)
{
    FakeVerifierStateStage captured0(/*captures=*/true);
    FakeVerifierStateStage skipped(/*captures=*/false);
    FakeVerifierStateStage captured1(/*captures=*/true);
    void *const cpu_stream = nullptr;

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecState(
            publishPlan(/*accepted_count=*/2),
            {&captured0, &skipped, &captured1},
            DeviceId::cpu(),
            cpu_stream,
            /*require_captured_stage=*/true);

    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.accepted_count, 2);
    EXPECT_EQ(result.restored_stage_count, 2);
    EXPECT_EQ(result.skipped_stage_count, 1);
    EXPECT_THAT(captured0.restored_rows, ElementsAre(1));
    EXPECT_THAT(captured1.restored_rows, ElementsAre(1));
    EXPECT_TRUE(skipped.restored_rows.empty());
    EXPECT_THAT(captured0.streams, ElementsAre(cpu_stream));
    EXPECT_THAT(captured1.streams, ElementsAre(cpu_stream));
}

TEST(Test__MTPSpecStateContract, PublisherAllowsZeroAcceptedWithoutStageRestore)
{
    FakeVerifierStateStage captured(/*captures=*/true);

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecState(
            publishPlan(/*accepted_count=*/0),
            {&captured},
            DeviceId::cpu(),
            /*stream=*/nullptr);

    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.restored_stage_count, 0);
    EXPECT_EQ(result.skipped_stage_count, 1);
    EXPECT_TRUE(captured.restored_rows.empty());
}

/**
 * @brief Host request batches publish each captured stage exactly once.
 *
 * A rejected request carries a negative row and remains on its prior live
 * state.  The publisher forwards the entire vector to the request-aware stage
 * ABI instead of replaying the scalar restore against one shared state slot.
 */
TEST(Test__MTPSpecStateContract, BatchedHostPublisherUsesOneGroupedRestorePerStage)
{
    FakeVerifierStateStage captured0(/*captures=*/true);
    FakeVerifierStateStage skipped(/*captures=*/false);
    FakeVerifierStateStage captured1(/*captures=*/true);
    const int restore_rows[3] = {1, -1, 8};

    MTPSpecStepPlan first =
        participantPlan(/*participant_id=*/0, /*accepted_count=*/2);
    MTPSpecStepPlan second =
        participantPlan(/*participant_id=*/1, /*accepted_count=*/0);
    MTPSpecStepPlan third =
        participantPlan(/*participant_id=*/2, /*accepted_count=*/1);
    MTPSpecStepPlanBatch batch = planBatch({first, second, third});

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromVerifierRows(
            batch,
            restore_rows,
            {&captured0, &skipped, &captured1},
            DeviceId::cpu(),
            /*stream=*/nullptr,
            /*require_captured_stage=*/true);

    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.accepted_count, 3);
    EXPECT_EQ(result.restored_stage_count, 2);
    EXPECT_EQ(result.skipped_stage_count, 1);
    EXPECT_TRUE(captured0.restored_rows.empty());
    EXPECT_TRUE(captured1.restored_rows.empty());
    EXPECT_THAT(captured0.batch_host_restored_rows,
                ElementsAre(ElementsAre(1, -1, 8)));
    EXPECT_THAT(captured1.batch_host_restored_rows,
                ElementsAre(ElementsAre(1, -1, 8)));
    EXPECT_THAT(captured0.batch_host_request_counts, ElementsAre(3));
    EXPECT_THAT(captured1.batch_host_request_counts, ElementsAre(3));
    EXPECT_THAT(captured0.batch_host_streams, ElementsAre(nullptr));
    EXPECT_THAT(captured1.batch_host_streams, ElementsAre(nullptr));
    EXPECT_EQ(captured0.capture_binding_clear_calls, 1);
    EXPECT_EQ(captured1.capture_binding_clear_calls, 1);
    EXPECT_TRUE(skipped.batch_host_restored_rows.empty());
}

/**
 * @brief Single-request CPU publication commits every independent stage in one plan.
 *
 * Different span sizes exercise the OpenMP worksharing loop while byte equality
 * proves that parallel publication selects the exact accepted verifier row.
 */
TEST(Test__MTPSpecStateContract, SingleRequestCPUStatePublicationUsesByteExactParallelPlans)
{
    FakePlannedCPUVerifierStateStage recurrence(
        /*bytes_per_row=*/256 * 1024,
        /*seed=*/11);
    FakePlannedCPUVerifierStateStage short_conv(
        /*bytes_per_row=*/4093,
        /*seed=*/73);
    FakeVerifierStateStage skipped(/*captures=*/false);
    const int restore_rows[1] = {1};
    MTPSpecStepPlanBatch batch = planBatch(
        {participantPlan(/*participant_id=*/0, /*accepted_count=*/2)});

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromVerifierRows(
            batch,
            restore_rows,
            {&recurrence, &skipped, &short_conv},
            DeviceId::cpu(),
            /*stream=*/nullptr,
            /*require_captured_stage=*/true);

    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.restored_stage_count, 2);
    EXPECT_EQ(result.skipped_stage_count, 1);
    EXPECT_EQ(recurrence.live(), recurrence.expectedRow(1));
    EXPECT_EQ(short_conv.live(), short_conv.expectedRow(1));
    EXPECT_THAT(recurrence.planned_rows, ElementsAre(1));
    EXPECT_THAT(short_conv.planned_rows, ElementsAre(1));
    EXPECT_EQ(recurrence.legacy_restore_calls, 0);
    EXPECT_EQ(short_conv.legacy_restore_calls, 0);
    EXPECT_EQ(recurrence.capture_binding_clear_calls, 1);
    EXPECT_EQ(short_conv.capture_binding_clear_calls, 1);
}

TEST(Test__MTPSpecStateContract, SingleRequestCPUStatePublicationValidatesAllPlansBeforeCopy)
{
    FakePlannedCPUVerifierStateStage valid(
        /*bytes_per_row=*/4096,
        /*seed=*/19);
    FakePlannedCPUVerifierStateStage invalid(
        /*bytes_per_row=*/4096,
        /*seed=*/37,
        CPUVerifierStateRestorePlanStatus::Invalid);
    const std::vector<uint8_t> original_live = valid.live();
    const int restore_rows[1] = {1};
    MTPSpecStepPlanBatch batch = planBatch(
        {participantPlan(/*participant_id=*/0, /*accepted_count=*/2)});

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromVerifierRows(
            batch,
            restore_rows,
            {&valid, &invalid},
            DeviceId::cpu(),
            /*stream=*/nullptr,
            /*require_captured_stage=*/true);

    EXPECT_FALSE(result.ok);
    EXPECT_THAT(result.error, HasSubstr("could not plan a native restore"));
    EXPECT_EQ(valid.live(), original_live)
        << "A later invalid stage must fail before any earlier live state changes.";
    EXPECT_EQ(valid.capture_binding_clear_calls, 0);
    EXPECT_EQ(invalid.capture_binding_clear_calls, 0);
}

/** @brief Plan kind and typed payload agree before publisher span validation can begin. */
TEST(Test__MTPSpecStateContract, CPUSharedGDNScatterPlanKindAndPayloadMustAgree)
{
    const CPUGDNStateLayout layout(1, 1, 1);
    std::vector<float> initial(layout.floats(), 0.0f), destination = initial;
    std::vector<float> slots(CPUSharedGDNSnapshots::headFloats(layout, 1));
    std::vector<float> raw(layout.recordFloats(), 0.25f);
    CPUSharedGDNSnapshots retained(layout, slots.data(), 1);
    retained.begin(initial.data(), 1);
    retained.append(0, raw.data());
    retained.complete();
    uint64_t generation = 1;
    const CPUSharedGDNTransaction transaction{
        .slots = slots.data(), .slot_floats = slots.size(), .width = 1,
        .requests = 1, .live_width = 1, .heads = 1, .dk = 1, .dv = 1,
        .generation_authority = &generation, .generation = generation};
    const CPUVerifierStateRestoreDestination write{destination.data(), destination.size() * sizeof(float)};
    CPUVerifierStateRestorePlan plan{
        .status = CPUVerifierStateRestorePlanStatus::Ready,
        .destination = destination.data(), .source = slots.data(),
        .bytes = destination.size() * sizeof(float),
        .kind = CPUVerifierStateRestorePlanKind::SharedGDNPrefixScatter,
        .shared_gdn_prefix = CPUSharedGDNAcceptedPrefix{transaction, 0}};
    ASSERT_TRUE(plan.ready());
    auto invalid = plan;
    invalid.kind = CPUVerifierStateRestorePlanKind::SnapshotCopy;
    EXPECT_FALSE(invalid.ready());
    invalid.kind = CPUVerifierStateRestorePlanKind::NativeAcceptedPrefixCommit;
    EXPECT_FALSE(invalid.ready());
    invalid.destination = nullptr;
    invalid.source = nullptr;
    invalid.bytes = 0;
    EXPECT_FALSE(invalid.ready()) << "A native splice cannot carry a compact scatter payload";
    invalid = plan;
    invalid.shared_gdn_prefix.reset();
    EXPECT_FALSE(invalid.ready()) << "Compact scatter requires its typed prefix";
    invalid = plan;
    invalid.native_destinations = std::span<const CPUVerifierStateRestoreDestination>(&write, 1);
    EXPECT_FALSE(invalid.ready()) << "Scatter and native write-set authorities cannot mix";
    invalid = plan;
    invalid.kind = static_cast<CPUVerifierStateRestorePlanKind>(255);
    EXPECT_FALSE(invalid.ready());
    EXPECT_EQ(destination, initial) << "Readiness never publishes accepted bytes";
}

/** @brief Compact and native accepted-prefix plans share one atomic validated publication. */
TEST(Test__MTPSpecStateContract, CPUSharedGDNScatterMixesNativePrefixesWithoutBroadeningWriteAuthority)
{
    const CPUGDNStateLayout layout(1, 3, 5);
    constexpr int rows = 3;
    for (const bool native_first : {false, true})
    {
        SCOPED_TRACE(native_first);
        std::vector<float> initial(layout.floats(), 0.0f), expected = initial;
        std::vector<float> slots(CPUSharedGDNSnapshots::headFloats(layout, rows));
        CPUSharedGDNSnapshots retained(layout, slots.data(), rows);
        retained.begin(initial.data(), rows);
        for (int row = 0; row < rows; ++row)
        {
            std::vector<float> raw(layout.recordFloats(), 0.125f * (row + 1));
            retained.append(row, raw.data());
        }
        retained.complete();
        retained.materialize(1, expected.data());
        uint64_t generation = 7;
        FakePlannedCPUVerifierStateStage compact(layout.floats() * sizeof(float), 11);
        compact.compact_transaction = CPUSharedGDNTransaction{
            .slots = slots.data(), .slot_floats = slots.size(), .width = rows,
            .requests = 1, .live_width = rows, .heads = 1, .dk = 3, .dv = 5,
            .generation_authority = &generation, .generation = generation};
        const auto original_live = compact.live();
        const auto original_slots = slots;
        const int selected[]{1};
        const auto batch = planBatch({participantPlan(0, 2)});

        // A later bad kind/payload must not partially commit an earlier native stage.
        FakeNativeCPUPrefixStage native;
        for (const auto malformed : {CPUVerifierStateRestorePlanKind::SnapshotCopy,
                 CPUVerifierStateRestorePlanKind::NativeAcceptedPrefixCommit})
        {
            compact.compact_kind = malformed;
            const auto rejected = publishAcceptedMTPSpecStateFromVerifierRows(
                batch, selected, {&native, &compact}, DeviceId::cpu(), nullptr, true);
            EXPECT_FALSE(rejected.ok);
            EXPECT_EQ(native.commits, 0);
            EXPECT_EQ(native.clears, 0);
            EXPECT_EQ(compact.live(), original_live);
            EXPECT_EQ(slots, original_slots);
        }
        compact.compact_kind = CPUVerifierStateRestorePlanKind::SharedGDNPrefixScatter;
        FakeNativeCPUPrefixStage aliases(reinterpret_cast<int *>(slots.data() + slots.size() - 2));
        const auto rejected = publishAcceptedMTPSpecStateFromVerifierRows(
            batch, selected, {&compact, &aliases}, DeviceId::cpu(), nullptr, true);
        EXPECT_FALSE(rejected.ok);
        EXPECT_EQ(aliases.commits, 0);
        EXPECT_EQ(compact.live(), original_live);
        EXPECT_EQ(slots, original_slots);

        std::vector<IComputeStage *> stages = native_first
            ? std::vector<IComputeStage *>{&native, &compact}
            : std::vector<IComputeStage *>{&compact, &native};
        const auto published = publishAcceptedMTPSpecStateFromVerifierRows(
            batch, selected, stages, DeviceId::cpu(), nullptr, true);
        ASSERT_TRUE(published.ok) << published.error;
        EXPECT_EQ(std::memcmp(compact.live().data(), expected.data(), expected.size() * sizeof(float)), 0);
        EXPECT_EQ(native.live_[0], 20);
        EXPECT_EQ(native.live_[1], 21);
        EXPECT_EQ(native.commits, 1);
        EXPECT_EQ(native.clears, 1);
        EXPECT_EQ(slots, original_slots);
    }
}

/** @brief Typed scatter publishes phase/history/zeros without a staging bank. */
TEST(Test__MTPSpecStateContract, CPUSharedGDNScatterCopiesCanonicalBytesAndPreservesInputs)
{
    constexpr int heads=2,dk=7,dv=17,rows=3;
    const CPUGDNStateLayout layout(heads,dk,dv);
    const size_t span=CPUSharedGDNSnapshots::headFloats(layout,rows);
    for(const int initial_phase : {0,1,2,3,4,5,6,7})
        for(int selected=0;selected<rows;++selected)
        {
            std::vector<float> slots(span*heads),expected(layout.floats(),0.0f);
            uint64_t generation=17;
            for(int head=0;head<heads;++head)
            {
                std::vector<float> initial(layout.headFloats(),0.0f),crossed=initial;
                initial[0]=static_cast<float>(initial_phase);
                for(int j=0;j<layout.matrixFloats();++j) {
                    initial[1+j]=(head*31+j+1)*0.001f;
                    crossed[1+j]=(head*17-j-1)*0.002f;
                }
                for(int p=0;p<initial_phase;++p)
                    for(int j=0;j<layout.recordFloats();++j)
                        layout.record(initial.data(),p)[j]=(p*7+j+1)*0.01f;
                CPUSharedGDNSnapshots view(layout,slots.data()+head*span,rows);
                view.begin(initial.data(),rows);
                for(int row=0;row<rows;++row) {
                    std::vector<float> raw(layout.recordFloats());
                    for(int j=0;j<layout.recordFloats();++j) raw[j]=(row*13+j+2)*0.03f;
                    view.append(row,raw.data());
                    if ((initial_phase+row+1)%8==0) view.crossed(row,crossed.data());
                }
                view.complete();
                float *target=expected.data()+head*layout.headFloats();
                const int end=initial_phase+selected+1,phase=end%8;
                target[0]=static_cast<float>(phase);
                const auto &checkpoint=end>=8 ? crossed : initial;
                std::copy_n(checkpoint.data()+1,layout.matrixFloats(),target+1);
                for(int p=0;p<phase;++p) {
                    const int absolute=end-phase+p;
                    if(absolute<initial_phase)
                        std::copy_n(layout.record(initial.data(),absolute),layout.recordFloats(),layout.record(target,p));
                    else
                        for(int j=0;j<layout.recordFloats();++j)
                            layout.record(target,p)[j]=((absolute-initial_phase)*13+j+2)*0.03f;
                }
            }
            const auto retained=slots;
            FakePlannedCPUVerifierStateStage compact(layout.floats()*sizeof(float),11);
            compact.compact_transaction=CPUSharedGDNTransaction{.slots=slots.data(),.slot_floats=slots.size(),
                .width=rows,.requests=1,.live_width=rows,.heads=heads,.dk=dk,.dv=dv,
                .generation_authority=&generation,.generation=generation};
            const int accepted[1]={selected};
            auto batch=planBatch({participantPlan(0,selected+1)});
            const auto result=publishAcceptedMTPSpecStateFromVerifierRows(batch,accepted,{&compact},
                DeviceId::cpu(),nullptr,true);
            ASSERT_TRUE(result.ok)<<result.error;
            ASSERT_EQ(compact.live().size(),expected.size()*sizeof(float));
            EXPECT_EQ(std::memcmp(compact.live().data(),expected.data(),compact.live().size()),0);
            EXPECT_EQ(slots,retained);
        }
}

/** @brief All typed inputs and global aliases are rejected before any live write. */
TEST(Test__MTPSpecStateContract, CPUSharedGDNScatterRejectsLateInvalidPlanAndCrossStageInputAlias)
{
    const CPUGDNStateLayout layout(1,7,17);
    constexpr int rows=3;
    std::vector<float> slots(CPUSharedGDNSnapshots::headFloats(layout,rows)),initial(layout.floats(),0.0f);
    CPUSharedGDNSnapshots view(layout,slots.data(),rows);
    std::vector<float> raw(layout.recordFloats(),0.25f);
    view.begin(initial.data(),rows);
    for(int row=0;row<rows;++row) view.append(row,raw.data());
    view.complete();
    uint64_t generation=4;
    FakePlannedCPUVerifierStateStage compact(layout.floats()*sizeof(float),11);
    compact.compact_transaction=CPUSharedGDNTransaction{.slots=slots.data(),.slot_floats=slots.size(),
        .width=rows,.requests=1,.live_width=rows,.heads=1,.dk=7,.dv=17,
        .generation_authority=&generation,.generation=generation};
    FakePlannedCPUVerifierStateStage invalid(4,19,CPUVerifierStateRestorePlanStatus::Invalid);
    const auto live_before=compact.live();
    const auto slots_before=slots;
    const int selected[1]={1};
    auto batch=planBatch({participantPlan(0,2)});
    auto result=publishAcceptedMTPSpecStateFromVerifierRows(batch,selected,{&compact,&invalid},
        DeviceId::cpu(),nullptr,true);
    EXPECT_FALSE(result.ok);
    EXPECT_EQ(compact.live(),live_before);
    EXPECT_EQ(slots,slots_before);
    FakePlannedCPUVerifierStateStage aliases(4,23);
    aliases.destination_override=slots.data()+slots.size()-1;
    result=publishAcceptedMTPSpecStateFromVerifierRows(batch,selected,{&compact,&aliases},
        DeviceId::cpu(),nullptr,true);
    EXPECT_FALSE(result.ok);
    EXPECT_EQ(compact.live(),live_before);
    EXPECT_EQ(slots,slots_before);
    ++generation;
    result=publishAcceptedMTPSpecStateFromVerifierRows(batch,selected,{&compact},DeviceId::cpu(),nullptr,true);
    EXPECT_FALSE(result.ok);
    EXPECT_EQ(compact.live(),live_before);
    EXPECT_EQ(slots,slots_before);
}

/**
 * @brief Reject overflowing compact address domains before protocol dereferences.
 *
 * Both malformed plans otherwise carry valid admitted geometry and publication
 * metadata. An earlier valid stage makes any accidental prevalidation live copy
 * observable; its state and the real retained input must remain byte-identical.
 */
TEST(Test__MTPSpecStateContract, CPUSharedGDNScatterRejectsAddressOverflowBeforeMetadataReads)
{
    const CPUGDNStateLayout layout(1,7,17);
    constexpr int rows=3;
    std::vector<float> slots(CPUSharedGDNSnapshots::headFloats(layout,rows));
    std::vector<float> initial(layout.floats(),0.0f),raw(layout.recordFloats(),0.25f);
    CPUSharedGDNSnapshots view(layout,slots.data(),rows);
    view.begin(initial.data(),rows);
    for(int row=0;row<rows;++row) view.append(row,raw.data());
    view.complete();
    const auto slots_before=slots;
    uint64_t generation=4;
    enum class OverflowDomain { RetainedSlots, GenerationAuthority };
    for(const auto domain : {OverflowDomain::RetainedSlots,OverflowDomain::GenerationAuthority})
    {
        SCOPED_TRACE(static_cast<int>(domain));
        FakePlannedCPUVerifierStateStage earlier(4096,19);
        FakePlannedCPUVerifierStateStage malformed(layout.floats()*sizeof(float),11);
        auto transaction=CPUSharedGDNTransaction{.slots=slots.data(),.slot_floats=slots.size(),
            .width=rows,.requests=1,.live_width=rows,.heads=1,.dk=7,.dv=17,
            .generation_authority=&generation,.generation=generation};
        if(domain==OverflowDomain::RetainedSlots)
            transaction.slots=reinterpret_cast<float *>(
                std::numeric_limits<uintptr_t>::max()-sizeof(float)+1);
        else
            transaction.generation_authority=reinterpret_cast<const uint64_t *>(
                std::numeric_limits<uintptr_t>::max()-sizeof(uint64_t)+2);
        malformed.compact_transaction=transaction;
        const auto earlier_before=earlier.live(),malformed_before=malformed.live();
        const int selected[1]={1};
        const auto batch=planBatch({participantPlan(0,2)});
        const auto result=publishAcceptedMTPSpecStateFromVerifierRows(batch,selected,{&earlier,&malformed},
            DeviceId::cpu(),nullptr,true);
        EXPECT_FALSE(result.ok);
        EXPECT_THAT(result.error,HasSubstr("returned an invalid immutable restore plan"));
        EXPECT_EQ(earlier.live(),earlier_before);
        EXPECT_EQ(malformed.live(),malformed_before);
        EXPECT_EQ(slots,slots_before);
        EXPECT_EQ(earlier.capture_binding_clear_calls,0);
        EXPECT_EQ(malformed.capture_binding_clear_calls,0);
    }
}

TEST(Test__MTPSpecStateContract, PublisherRejectsGpuNullStream)
{
    FakeVerifierStateStage captured(/*captures=*/true);

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecState(
            publishPlan(/*accepted_count=*/1),
            {&captured},
            DeviceId::cuda(0),
            /*stream=*/nullptr);

    EXPECT_FALSE(result.ok);
    EXPECT_THAT(result.error, HasSubstr("explicit non-null stream"));
    EXPECT_TRUE(captured.restored_rows.empty());
}

TEST(Test__MTPSpecStateContract, PublisherCanRequireCapturedState)
{
    FakeVerifierStateStage skipped(/*captures=*/false);

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecState(
            publishPlan(/*accepted_count=*/1),
            {&skipped},
            DeviceId::cpu(),
            /*stream=*/nullptr,
            /*require_captured_stage=*/true);

    EXPECT_FALSE(result.ok);
    EXPECT_THAT(result.error, HasSubstr("required"));
}

TEST(Test__MTPSpecStateContract, PublisherRejectsMissingMandatoryVerifierStateStage)
{
    FakeVerifierStateStage optional_skipped(/*captures=*/false);
    FakeVerifierStateStage mandatory_skipped(
        /*captures=*/false,
        /*restore_ok=*/true,
        /*required_for_publication=*/true);

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecState(
            publishPlan(/*accepted_count=*/1),
            {&optional_skipped, &mandatory_skipped},
            DeviceId::cpu(),
            /*stream=*/nullptr,
            /*require_captured_stage=*/true);

    EXPECT_FALSE(result.ok);
    EXPECT_THAT(result.error, HasSubstr("required verifier capture"));
    EXPECT_TRUE(optional_skipped.restored_rows.empty());
    EXPECT_TRUE(mandatory_skipped.restored_rows.empty());
}

TEST(Test__MTPSpecStateContract, PublisherFailsAtomicallyWhenStageRestoreFails)
{
    FakeVerifierStateStage failed(/*captures=*/true, /*restore_ok=*/false);

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecState(
            publishPlan(/*accepted_count=*/1),
            {&failed},
            DeviceId::cpu(),
            /*stream=*/nullptr,
            /*require_captured_stage=*/true);

    EXPECT_FALSE(result.ok);
    EXPECT_THAT(result.error, HasSubstr("could not plan a native restore"));
    EXPECT_TRUE(failed.restored_rows.empty());
}

TEST(Test__MTPSpecStateContract, DeviceIndexedPublisherRestoresCapturedStagesOnExplicitGpuStream)
{
    FakeVerifierStateStage captured0(/*captures=*/true);
    FakeVerifierStateStage skipped(/*captures=*/false);
    FakeVerifierStateStage captured1(/*captures=*/true);
    int device_row = 2;
    int explicit_stream = 0;

    /*
     * The device-indexed path receives a pointer to a GPU-resident row index.
     * Unit tests use an ordinary int address as a stable sentinel; the contract
     * here is that the publisher forwards the pointer and stream untouched to
     * the stages, not that it dereferences device memory on the host.
     */
    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRow(
            publishPlan(/*accepted_count=*/3),
            std::span(&device_row, 1),
            {&captured0, &skipped, &captured1},
            DeviceId::cuda(0),
            &explicit_stream,
            /*require_captured_stage=*/true);

    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.accepted_count, 3)
        << "Legacy plan-shaped device publication should preserve plan accounting.";
    EXPECT_EQ(result.restored_stage_count, 2);
    EXPECT_EQ(result.skipped_stage_count, 1);
    EXPECT_TRUE(captured0.restored_rows.empty())
        << "Device-indexed publication must not fall back to host row restore.";
    EXPECT_TRUE(captured1.restored_rows.empty())
        << "Device-indexed publication must not fall back to host row restore.";
    EXPECT_TRUE(skipped.device_restored_rows.empty());
    EXPECT_THAT(captured0.device_restored_rows, ElementsAre(&device_row));
    EXPECT_THAT(captured1.device_restored_rows, ElementsAre(&device_row));
    EXPECT_THAT(captured0.device_streams, ElementsAre(&explicit_stream));
    EXPECT_THAT(captured1.device_streams, ElementsAre(&explicit_stream));
}

TEST(Test__MTPSpecStateContract, DeviceIndexedPublisherAcceptsShapeWithoutHostPlan)
{
    FakeVerifierStateStage captured(/*captures=*/true);
    int device_row = 2;
    int explicit_stream = 0;

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRow(
            devicePublicationShape(),
            std::span(&device_row, 1),
            {&captured},
            DeviceId::cuda(0),
            &explicit_stream,
            /*require_captured_stage=*/true);

    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.request_id, 9);
    EXPECT_EQ(result.accepted_count, 0)
        << "Device-resident publication must not report a host-plan accepted count.";
    EXPECT_TRUE(captured.restored_rows.empty());
    EXPECT_THAT(captured.device_restored_rows, ElementsAre(&device_row));
    EXPECT_THAT(captured.device_streams, ElementsAre(&explicit_stream));
}

TEST(Test__MTPSpecStateContract, DeviceIndexedPublisherRejectsMissingMandatoryVerifierStateStage)
{
    FakeVerifierStateStage mandatory_skipped(
        /*captures=*/false,
        /*restore_ok=*/true,
        /*required_for_publication=*/true);
    int device_row = 0;
    int explicit_stream = 0;

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRow(
            publishPlan(/*accepted_count=*/1),
            std::span(&device_row, 1),
            {&mandatory_skipped},
            DeviceId::cuda(0),
            &explicit_stream,
            /*require_captured_stage=*/true);

    EXPECT_FALSE(result.ok);
    EXPECT_THAT(result.error, HasSubstr("required verifier capture"));
    EXPECT_TRUE(mandatory_skipped.device_restored_rows.empty());
}

TEST(Test__MTPSpecStateContract, DeviceIndexedPublisherRejectsCpuDevice)
{
    FakeVerifierStateStage captured(/*captures=*/true);
    int device_row = 0;
    int explicit_stream = 0;

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRow(
            publishPlan(/*accepted_count=*/1),
            std::span(&device_row, 1),
            {&captured},
            DeviceId::cpu(),
            &explicit_stream,
            /*require_captured_stage=*/true);

    EXPECT_FALSE(result.ok);
    EXPECT_THAT(result.error, HasSubstr("requires a GPU device"));
    EXPECT_TRUE(captured.device_restored_rows.empty());
}

TEST(Test__MTPSpecStateContract, DeviceIndexedPublisherRejectsNullStreamAndRow)
{
    FakeVerifierStateStage captured(/*captures=*/true);
    int device_row = 0;
    int explicit_stream = 0;

    MTPSpecStatePublicationResult null_stream =
        publishAcceptedMTPSpecStateFromDeviceVerifierRow(
            publishPlan(/*accepted_count=*/1),
            std::span(&device_row, 1),
            {&captured},
            DeviceId::cuda(0),
            /*stream=*/nullptr,
            /*require_captured_stage=*/true);
    EXPECT_FALSE(null_stream.ok);
    EXPECT_THAT(null_stream.error, HasSubstr("explicit non-null stream"));

    MTPSpecStatePublicationResult null_row =
        publishAcceptedMTPSpecStateFromDeviceVerifierRow(
            publishPlan(/*accepted_count=*/1),
            /*device_verifier_restore_row=*/{},
            {&captured},
            DeviceId::cuda(0),
            &explicit_stream,
            /*require_captured_stage=*/true);
    EXPECT_FALSE(null_row.ok);
    EXPECT_THAT(null_row.error, HasSubstr("null row pointer"));
    EXPECT_TRUE(captured.device_restored_rows.empty());
}

TEST(Test__MTPSpecStateContract, BatchedDeviceIndexedPublisherUsesBatchRestoreHook)
{
    FakeVerifierStateStage captured0(/*captures=*/true);
    FakeVerifierStateStage skipped(/*captures=*/false);
    FakeVerifierStateStage captured1(/*captures=*/true);
    int device_rows[4] = {0, -1, 2, 3};
    int explicit_stream = 0;

    MTPSpecStepPlan first = participantPlan(/*participant_id=*/0, /*accepted_count=*/2);
    MTPSpecStepPlan second = participantPlan(/*participant_id=*/1, /*accepted_count=*/0);
    second.target_cached_tokens = second.base_cached_tokens;
    second.accepted_state_slot_index = kMTPSpecDecodeInvalidToken;
    MTPSpecStepPlanBatch batch = planBatch({first, second});

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRows(
            batch,
            device_rows,
            /*row_index_stride=*/2,
            {&captured0, &skipped, &captured1},
            DeviceId::cuda(0),
            &explicit_stream,
            /*require_captured_stage=*/true);

    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.accepted_count, 2)
        << "Legacy batched device publication should preserve plan accounting.";
    EXPECT_EQ(result.restored_stage_count, 2);
    EXPECT_EQ(result.skipped_stage_count, 1);
    EXPECT_TRUE(captured0.device_restored_rows.empty())
        << "Batched publication must not loop the scalar device-index restore.";
    EXPECT_TRUE(captured1.device_restored_rows.empty())
        << "Batched publication must not loop the scalar device-index restore.";
    EXPECT_THAT(captured0.batch_device_restored_rows, ElementsAre(device_rows));
    EXPECT_THAT(captured1.batch_device_restored_rows, ElementsAre(device_rows));
    EXPECT_THAT(captured0.batch_request_counts, ElementsAre(2));
    EXPECT_THAT(captured1.batch_request_counts, ElementsAre(2));
    EXPECT_THAT(captured0.batch_row_index_strides, ElementsAre(2));
    EXPECT_THAT(captured1.batch_row_index_strides, ElementsAre(2));
    EXPECT_THAT(captured0.batch_streams, ElementsAre(&explicit_stream));
    EXPECT_THAT(captured1.batch_streams, ElementsAre(&explicit_stream));
    EXPECT_TRUE(skipped.batch_device_restored_rows.empty());
}

TEST(Test__MTPSpecStateContract, BatchedDeviceIndexedPublisherAcceptsShapeWithoutHostPlans)
{
    FakeVerifierStateStage captured(/*captures=*/true);
    int device_rows[4] = {0, -1, 2, 3};
    int explicit_stream = 0;

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRows(
            devicePublicationShape(/*request_count=*/2, /*target_rows=*/4),
            device_rows,
            /*row_index_stride=*/2,
            {&captured},
            DeviceId::cuda(0),
            &explicit_stream,
            /*require_captured_stage=*/true);

    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.accepted_count, 0)
        << "Accepted counts stay in compact device metadata for the resident path.";
    EXPECT_TRUE(captured.device_restored_rows.empty());
    EXPECT_THAT(captured.batch_device_restored_rows, ElementsAre(device_rows));
    EXPECT_THAT(captured.batch_request_counts, ElementsAre(2));
    EXPECT_THAT(captured.batch_row_index_strides, ElementsAre(2));
    EXPECT_THAT(captured.batch_streams, ElementsAre(&explicit_stream));
}

TEST(Test__MTPSpecStateContract, DeviceIndexedPublisherRejectsInvalidShapes)
{
    FakeVerifierStateStage captured(/*captures=*/true);
    int device_row = 0;
    int explicit_stream = 0;

    MTPDeviceVerifierStatePublicationShape scalar_shape =
        devicePublicationShape();
    scalar_shape.target_rows = 0;
    MTPSpecStatePublicationResult scalar_result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRow(
            scalar_shape,
            std::span(&device_row, 1),
            {&captured},
            DeviceId::cuda(0),
            &explicit_stream,
            /*require_captured_stage=*/true);
    EXPECT_FALSE(scalar_result.ok);
    EXPECT_THAT(scalar_result.error, HasSubstr("invalid scalar request shape"));

    MTPDeviceVerifierStatePublicationShape batch_shape =
        devicePublicationShape(/*request_count=*/0, /*target_rows=*/4);
    MTPSpecStatePublicationResult batch_result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRows(
            batch_shape,
            std::span(&device_row, 1),
            /*row_index_stride=*/1,
            {&captured},
            DeviceId::cuda(0),
            &explicit_stream,
            /*require_captured_stage=*/true);
    EXPECT_FALSE(batch_result.ok);
    EXPECT_THAT(batch_result.error, HasSubstr("invalid request shape"));
    EXPECT_TRUE(captured.device_restored_rows.empty());
    EXPECT_TRUE(captured.batch_device_restored_rows.empty());
}

TEST(Test__MTPSpecStateContract, BatchedDeviceIndexedPublisherRejectsCpuAndNullStream)
{
    FakeVerifierStateStage captured(/*captures=*/true);
    int device_rows[2] = {0, 1};
    int explicit_stream = 0;
    MTPSpecStepPlanBatch batch =
        planBatch({participantPlan(/*participant_id=*/0, /*accepted_count=*/1)});

    MTPSpecStatePublicationResult cpu_result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRows(
            batch,
            device_rows,
            /*row_index_stride=*/1,
            {&captured},
            DeviceId::cpu(),
            &explicit_stream,
            /*require_captured_stage=*/true);
    EXPECT_FALSE(cpu_result.ok);
    EXPECT_THAT(cpu_result.error, HasSubstr("requires a GPU device"));

    MTPSpecStatePublicationResult null_stream_result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRows(
            batch,
            device_rows,
            /*row_index_stride=*/1,
            {&captured},
            DeviceId::cuda(0),
            /*stream=*/nullptr,
            /*require_captured_stage=*/true);
    EXPECT_FALSE(null_stream_result.ok);
    EXPECT_THAT(null_stream_result.error, HasSubstr("explicit non-null stream"));
    EXPECT_TRUE(captured.batch_device_restored_rows.empty());
}

TEST(Test__MTPSpecStateContract, BatchedDeviceIndexedPublisherFailsWhenBatchHookFails)
{
    FakeVerifierStateStage captured(/*captures=*/true, /*restore_ok=*/false);
    int device_rows[2] = {0, 1};
    int explicit_stream = 0;
    MTPSpecStepPlanBatch batch =
        planBatch({participantPlan(/*participant_id=*/0, /*accepted_count=*/1)});

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRows(
            batch,
            device_rows,
            /*row_index_stride=*/1,
            {&captured},
            DeviceId::cuda(0),
            &explicit_stream,
            /*require_captured_stage=*/true);

    EXPECT_FALSE(result.ok);
    EXPECT_THAT(result.error, HasSubstr("failed restoring verifier rows"));
    EXPECT_THAT(captured.batch_device_restored_rows, ElementsAre(device_rows));
    EXPECT_TRUE(captured.device_restored_rows.empty())
        << "Failure must still come from the batch contract, not a scalar fallback.";
}

TEST(Test__MTPSpecStateContract, DeviceIndexedGraphPublisherRestoresExecutionOrder)
{
    auto captured0 = std::make_unique<FakeVerifierStateStage>(/*captures=*/true);
    auto skipped = std::make_unique<FakeVerifierStateStage>(/*captures=*/false);
    auto captured1 = std::make_unique<FakeVerifierStateStage>(/*captures=*/true);

    FakeVerifierStateStage *captured0_ptr = captured0.get();
    FakeVerifierStateStage *skipped_ptr = skipped.get();
    FakeVerifierStateStage *captured1_ptr = captured1.get();

    ComputeGraph graph;
    graph.addNode("captured0", std::move(captured0), DeviceId::cuda(0));
    graph.addNode("skipped", std::move(skipped), DeviceId::cuda(0));
    graph.addNode("captured1", std::move(captured1), DeviceId::cuda(0));
    graph.addDependency("skipped", "captured0");
    graph.addDependency("captured1", "skipped");

    int device_row = 3;
    int explicit_stream = 0;
    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecStateFromDeviceVerifierRow(
            publishPlan(/*accepted_count=*/3),
            std::span(&device_row, 1),
            graph,
            DeviceId::cuda(0),
            &explicit_stream,
            /*require_captured_stage=*/true);

    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.restored_stage_count, 2);
    EXPECT_EQ(result.skipped_stage_count, 1);
    EXPECT_THAT(captured0_ptr->device_restored_rows, ElementsAre(&device_row));
    EXPECT_TRUE(skipped_ptr->device_restored_rows.empty());
    EXPECT_THAT(captured1_ptr->device_restored_rows, ElementsAre(&device_row));
    EXPECT_THAT(captured0_ptr->device_streams, ElementsAre(&explicit_stream));
    EXPECT_THAT(captured1_ptr->device_streams, ElementsAre(&explicit_stream));
}

TEST(Test__MTPSpecStateContract, PublisherReportsFirstFailedStageAndStops)
{
    FakeVerifierStateStage captured0(/*captures=*/true);
    FakeVerifierStateStage failed1(/*captures=*/true, /*restore_ok=*/false);
    FakeVerifierStateStage failed2(/*captures=*/true, /*restore_ok=*/false);
    FakeVerifierStateStage skipped(/*captures=*/false);

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecState(
            publishPlan(/*accepted_count=*/3),
            {&captured0, &failed1, &skipped, &failed2},
            DeviceId::cpu(),
            /*stream=*/nullptr,
            /*require_captured_stage=*/true);

    EXPECT_FALSE(result.ok);
    EXPECT_THAT(result.error, HasSubstr("could not plan a native restore"));
    EXPECT_THAT(result.error, HasSubstr("index 1"));
    EXPECT_TRUE(captured0.restored_rows.empty());
    EXPECT_TRUE(failed1.restored_rows.empty());
    EXPECT_TRUE(skipped.restored_rows.empty());
    /*
     * Every stage validates before the first publication write. A later
     * invalid plan leaves earlier and later accepted owners unchanged.
     */
    EXPECT_TRUE(failed2.restored_rows.empty());
}

TEST(Test__MTPSpecStateContract, GraphPublisherRestoresCapturedStagesInExecutionOrder)
{
    auto captured0 = std::make_unique<FakeVerifierStateStage>(/*captures=*/true);
    auto skipped = std::make_unique<FakeVerifierStateStage>(/*captures=*/false);
    auto captured1 = std::make_unique<FakeVerifierStateStage>(/*captures=*/true);

    FakeVerifierStateStage *captured0_ptr = captured0.get();
    FakeVerifierStateStage *skipped_ptr = skipped.get();
    FakeVerifierStateStage *captured1_ptr = captured1.get();

    ComputeGraph graph;
    graph.addNode("captured0", std::move(captured0), DeviceId::cpu());
    graph.addNode("skipped", std::move(skipped), DeviceId::cpu());
    graph.addNode("captured1", std::move(captured1), DeviceId::cpu());
    graph.addDependency("skipped", "captured0");
    graph.addDependency("captured1", "skipped");

    void *const cpu_stream = nullptr;
    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecState(
            publishPlan(/*accepted_count=*/3),
            graph,
            DeviceId::cpu(),
            cpu_stream,
            /*require_captured_stage=*/true);

    ASSERT_TRUE(result.ok) << result.error;
    EXPECT_EQ(result.restored_stage_count, 2);
    EXPECT_EQ(result.skipped_stage_count, 1);
    EXPECT_THAT(captured0_ptr->restored_rows, ElementsAre(2));
    EXPECT_TRUE(skipped_ptr->restored_rows.empty());
    EXPECT_THAT(captured1_ptr->restored_rows, ElementsAre(2));
    EXPECT_THAT(captured0_ptr->streams, ElementsAre(cpu_stream));
    EXPECT_THAT(captured1_ptr->streams, ElementsAre(cpu_stream));
}

TEST(Test__MTPSpecStateContract, GraphPublisherRejectsMissingStage)
{
    ComputeGraph graph;
    std::unique_ptr<IComputeStage> missing_stage;
    graph.addNode("missing_stage", std::move(missing_stage), DeviceId::cpu());

    MTPSpecStatePublicationResult result =
        publishAcceptedMTPSpecState(
            publishPlan(/*accepted_count=*/1),
            graph,
            DeviceId::cpu(),
            /*stream=*/nullptr,
            /*require_captured_stage=*/true);

    EXPECT_FALSE(result.ok);
    EXPECT_THAT(result.error, HasSubstr("null stage at index"));
}

/** @brief Snapshot and candidate-prefix plans share one validation boundary without row replay. */
TEST(Test__MTPSpecStateContract, CPUStatePublicationMixesSnapshotCopyAndNativeAcceptedPrefix)
{
    FakePlannedCPUVerifierStateStage snapshot(4096,19);
    FakeNativeCPUPrefixStage prefix;
    const int rows[1]{0};
    auto result=publishAcceptedMTPSpecStateFromVerifierRows(
        planBatch({participantPlan(0,1)}),rows,{&snapshot,&prefix},DeviceId::cpu(),nullptr,true);
    ASSERT_TRUE(result.ok)<<result.error;
    EXPECT_EQ(snapshot.live(),snapshot.expectedRow(0));
    EXPECT_EQ(prefix.live_[0],11);EXPECT_EQ(prefix.live_[1],20);
    EXPECT_EQ(prefix.planned,1);EXPECT_EQ(prefix.commits,1);EXPECT_EQ(prefix.clears,1);
    EXPECT_EQ(result.restored_stage_count,2);
}

TEST(Test__MTPSpecStateContract, CPUStatePublicationRejectsLaterInvalidBeforeNativePrefixMutation)
{
    FakeNativeCPUPrefixStage prefix;
    FakePlannedCPUVerifierStateStage invalid(64,3,CPUVerifierStateRestorePlanStatus::Invalid);
    const int rows[1]{1};
    auto result=publishAcceptedMTPSpecStateFromVerifierRows(
        planBatch({participantPlan(0,2)}),rows,{&prefix,&invalid},DeviceId::cpu(),nullptr,true);
    EXPECT_FALSE(result.ok);EXPECT_EQ(prefix.commits,0);EXPECT_EQ(prefix.clears,0);
    EXPECT_EQ(prefix.live_[0],10);EXPECT_EQ(prefix.live_[1],11);
}

TEST(Test__MTPSpecStateContract, CPUStatePublicationRejectsOverlappingNativePrefixDestinations)
{
    int shared[2]{10,11};FakeNativeCPUPrefixStage first(shared),second(shared);
    const int rows[1]{1};
    auto result=publishAcceptedMTPSpecStateFromVerifierRows(
        planBatch({participantPlan(0,2)}),rows,{&first,&second},DeviceId::cpu(),nullptr,true);
    EXPECT_FALSE(result.ok);EXPECT_THAT(result.error,HasSubstr("overlapping native-prefix"));
    EXPECT_EQ(first.commits,0);EXPECT_EQ(second.commits,0);
    EXPECT_EQ(shared[0],10);EXPECT_EQ(shared[1],11);
}

TEST(Test__MTPSpecStateContract, CPUStatePublicationAcceptsEmptyNativeWriteSetAtPoolBoundary)
{
    FakeNativeCPUPrefixStage prefix(nullptr,true);const int rows[1]{1};
    auto result=publishAcceptedMTPSpecStateFromVerifierRows(
        planBatch({participantPlan(0,2)}),rows,{&prefix},DeviceId::cpu(),nullptr,true);
    ASSERT_TRUE(result.ok)<<result.error;EXPECT_EQ(prefix.commits,1);EXPECT_EQ(prefix.clears,1);
    EXPECT_EQ(prefix.live_[0],10);EXPECT_EQ(prefix.live_[1],11);
}

/** @test A malformed later request cannot expose a partially committed earlier request. */
TEST(Test__MTPSpecStateContract, CPUBatchRejectsLaterRequestBeforeAnyStateMutation)
{
    FakeBatchedCPUPrefixStage stage;
    const auto original=stage.live;const int rows[3]{0,4,11};
    auto result=publishAcceptedMTPSpecStateFromVerifierRows(
        planBatch({participantPlan(0,1),participantPlan(1,1),participantPlan(2,1)}),
        rows,{&stage},DeviceId::cpu(),nullptr,true);
    EXPECT_FALSE(result.ok);EXPECT_EQ(stage.live,original);
    EXPECT_EQ(stage.commits,0);EXPECT_EQ(stage.clears,0);
}
/** @test A later stage failure preserves all histories and capture bindings in earlier stages. */
TEST(Test__MTPSpecStateContract, CPUBatchRejectsLaterStageBeforeAnyStateMutation)
{
    FakeBatchedCPUPrefixStage first,later(true);const auto original=first.live;
    const int rows[3]{0,5,8};
    auto result=publishAcceptedMTPSpecStateFromVerifierRows(
        planBatch({participantPlan(0,1),participantPlan(1,1),participantPlan(2,1)}),
        rows,{&first,&later},DeviceId::cpu(),nullptr,true);
    EXPECT_FALSE(result.ok);EXPECT_EQ(first.live,original);
    EXPECT_EQ(first.commits,0);EXPECT_EQ(later.commits,0);
    EXPECT_EQ(first.clears,0);EXPECT_EQ(later.clears,0);
}
/** @test Cross-stage physical aliasing is rejected before the first accepted byte changes. */
TEST(Test__MTPSpecStateContract, CPUBatchRejectsOverlappingStageDestinationsBeforeMutation)
{
    FakeBatchedCPUPrefixStage first,second(false,first.live.data());const auto original=first.live;
    const int rows[3]{0,-1,8};
    auto result=publishAcceptedMTPSpecStateFromVerifierRows(
        planBatch({participantPlan(0,1),participantPlan(1,0),participantPlan(2,1)}),
        rows,{&first,&second},DeviceId::cpu(),nullptr,true);
    EXPECT_FALSE(result.ok);EXPECT_EQ(first.live,original);
    EXPECT_EQ(first.commits,0);EXPECT_EQ(second.commits,0);
    EXPECT_EQ(first.clears,0);EXPECT_EQ(second.clears,0);
}
/** @test Valid request holes commit once per stage after complete planning, with untouched rejected history. */
TEST(Test__MTPSpecStateContract, CPUBatchPublishesValidatedNativePrefixesAndPreservesRequestHoles)
{
    FakeBatchedCPUPrefixStage first,second;const int rows[3]{0,-1,9};
    auto result=publishAcceptedMTPSpecStateFromVerifierRows(
        planBatch({participantPlan(0,1),participantPlan(1,0),participantPlan(2,1)}),
        rows,{&first,&second},DeviceId::cpu(),nullptr,true);
    ASSERT_TRUE(result.ok)<<result.error;
    const std::array<int,6> expected{11,20,110,111,220,221};
    EXPECT_EQ(first.live,expected);EXPECT_EQ(second.live,expected);
    EXPECT_EQ(first.planned,1);EXPECT_EQ(second.planned,1);
    EXPECT_EQ(first.commits,1);EXPECT_EQ(second.commits,1);
    EXPECT_EQ(first.clears,1);EXPECT_EQ(second.clears,1);
}

/** @brief Outer publication owns only actual accepted tensor writes, including follower graphs. */
TEST(Test__MTPSpecStateContract, AcceptedArenaOutputsMergeWithoutCandidateOrAllocationAuthority)
{
    DeclaredPublicationStage qsa({
        {qwen4exp::QFN_QSA_PARTIAL_KEYS, BufferAccess::WRITE, "FP32", false}});
    DeclaredPublicationStage ple({
        {qwen4exp::QFN_PLE_TOKEN_HISTORY, BufferAccess::WRITE, "INT32", false},
        {qwen4exp::QFN_PLE_CONV_HISTORY, BufferAccess::WRITE, "FP32", false}});
    DeclaredPublicationStage duplicate({
        {qwen4exp::QFN_QSA_PARTIAL_KEYS, BufferAccess::WRITE, "FP32", false}});
    FakeVerifierStateStage raw_state(true);
    EXPECT_TRUE(raw_state.verifierStatePublicationOutputs().empty());
    using Publication = MTPSpeculativeStatePublicationStage;
    for (const auto authority : {Publication::Authority::PipelineFollower,
                                Publication::Authority::CompactOutcome,
                                Publication::Authority::BoundedGeneration})
    {
        Publication::Params params;
        params.device_id = DeviceId::cpu();
        params.authority = authority;
        params.request_count = 1;
        params.verifier_state_stages = {&qsa, &ple, &duplicate, &raw_state};
        Publication stage(params); // Contract-only: no validate/execute or GPU capability claim.
        const auto contract = stage.bufferContract();
        const std::array expected{
            std::pair{qwen4exp::QFN_QSA_PARTIAL_KEYS, "FP32"},
            std::pair{qwen4exp::QFN_PLE_TOKEN_HISTORY, "INT32"},
            std::pair{qwen4exp::QFN_PLE_CONV_HISTORY, "FP32"}};
        for (const auto &[id, dtype] : expected)
        {
            ASSERT_EQ(std::count_if(contract.outputs.begin(), contract.outputs.end(),
                [&](const auto &binding) { return binding.id == id; }), 1);
            const auto binding = std::find_if(contract.outputs.begin(), contract.outputs.end(),
                [&](const auto &candidate) { return candidate.id == id; });
            EXPECT_EQ(binding->access, BufferAccess::WRITE);
            EXPECT_FALSE(binding->prepare_write_storage);
            EXPECT_STREQ(binding->dtype, dtype);
        }
        for (const auto &binding : contract.outputs)
        {
            EXPECT_NE(binding.id, qwen4exp::QFN_QSA_CANDIDATE_RAW_KEYS);
            EXPECT_NE(binding.id, qwen4exp::QFN_PLE_RETAINED_TOKENS);
        }
        EXPECT_TRUE(contract.workspaces.empty());
        if (authority == Publication::Authority::PipelineFollower)
        {
            EXPECT_EQ(contract.outputs.size(), expected.size());
            EXPECT_TRUE(contract.inputs.empty());
            EXPECT_TRUE(contract.inouts.empty());
        }
    }
}

/** @brief Malformed child declarations cannot broaden an enclosing capture's authority. */
TEST(Test__MTPSpecStateContract, AcceptedArenaOutputsRejectConflictingOrAllocatingBindings)
{
    using Publication = MTPSpeculativeStatePublicationStage;
    DeclaredPublicationStage valid({
        {qwen4exp::QFN_QSA_PARTIAL_KEYS, BufferAccess::WRITE, "FP32", false}});
    for (const BufferBinding invalid : {
        BufferBinding{qwen4exp::QFN_QSA_PARTIAL_KEYS, BufferAccess::WRITE, "INT32", false},
        BufferBinding{qwen4exp::QFN_QSA_PARTIAL_KEYS, BufferAccess::READ, "FP32", false},
        BufferBinding{qwen4exp::QFN_QSA_PARTIAL_KEYS, BufferAccess::READWRITE, "FP32", false},
        BufferBinding{qwen4exp::QFN_QSA_PARTIAL_KEYS, BufferAccess::WRITE, "FP32", true},
        BufferBinding{qwen4exp::QFN_QSA_PARTIAL_KEYS, BufferAccess::WRITE, nullptr, false}})
    {
        DeclaredPublicationStage malformed({invalid});
        Publication::Params params;
        params.device_id = DeviceId::cpu();
        params.authority = Publication::Authority::PipelineFollower;
        params.verifier_state_stages = {&valid, &malformed};
        Publication stage(params);
        EXPECT_THROW(stage.bufferContract(), std::logic_error);
    }
    Publication::Params params;
    params.device_id = DeviceId::cpu();
    params.authority = Publication::Authority::PipelineFollower;
    params.verifier_state_stages = {nullptr};
    Publication null_stage(params);
    EXPECT_THROW(null_stage.bufferContract(), std::logic_error);
}

/** @test Real workspace capacity survives production publication and rejects a truncated owner before any stage call. */
TEST(Test__MTPSpecStateContract, DeviceMetadataOwnerSpanSurvivesPublication)
{
    if (!hasCPUBackend()) initCPUBackend(-1);
    MTPSpecDecodeMetadataShape capacity;
    capacity.max_requests = 8;
    capacity.max_draft_tokens = 3;
    MTPSpecDecodeMetadataWorkspaceBinding binding(capacity);
    EXPECT_TRUE(binding.acceptedStateSlotIndicesView().empty());
    DeviceWorkspaceManager workspace(DeviceId::cpu(), 64 * 1024);
    ASSERT_TRUE(workspace.allocate(binding.getWorkspaceRequirements(0, 0, 0)));
    binding.bindWorkspace(&workspace);
    ASSERT_TRUE(binding.hasWorkspace()) << binding.bindingError();
    const auto owner = binding.acceptedStateSlotIndicesView();
    ASSERT_EQ(owner.data(), binding.devicePointers().accepted_state_slot_indices);
    ASSERT_EQ(owner.size_bytes(), workspace.getBufferSize(
        MTPSpecDecodeWorkspaceBuffers::ACCEPTED_STATE_SLOT_INDICES));
    ASSERT_GE(owner.size(), 8u);
    const MTPDeviceVerifierStatePublicationShape shape{3, 4, 0};
    FakeVerifierStateStage stage(true);
    int stream = 0;
    const auto published = publishAcceptedMTPSpecStateFromDeviceVerifierRows(
        shape, owner, 2, {&stage}, DeviceId::cuda(0), &stream, true);
    ASSERT_TRUE(published.ok) << published.error;
    ASSERT_EQ(stage.batch_device_restored_rows.size(), 1u);
    EXPECT_EQ(stage.batch_device_restored_rows.front(), owner.data());
    EXPECT_EQ(stage.batch_device_owner_sizes.front(), owner.size());
    EXPECT_EQ(stage.batch_row_index_strides.front(), 2);
    const auto rejected = publishAcceptedMTPSpecStateFromDeviceVerifierRows(
        shape, owner.first(4), 2, {&stage}, DeviceId::rocm(0), &stream, true);
    EXPECT_FALSE(rejected.ok);
    EXPECT_THAT(rejected.error, HasSubstr("owner span is too short"));
    EXPECT_EQ(stage.batch_device_restored_rows.size(), 1u);
    EXPECT_FALSE(publishAcceptedMTPSpecStateFromDeviceVerifierRow(
        MTPDeviceVerifierStatePublicationShape{1, 4, 0}, {}, {&stage},
        DeviceId::cuda(0), &stream, true).ok);
    binding.bindWorkspace(nullptr);
    EXPECT_TRUE(binding.acceptedStateSlotIndicesView().empty());
}

/** @test The actual publication identity rejects an extent change even at the same device address. */
TEST(Test__MTPSpecStateContract, DeviceMetadataOwnerSpanParticipatesInCaptureIdentity)
{
    using Publication = MTPSpeculativeStatePublicationStage;
    std::array<int32_t, 8> owner{};
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        Publication::Params params;
        params.device_id = device;
        params.authority = Publication::Authority::CompactOutcome;
        params.request_count = 1;
        params.verifier_rows_per_request = 4;
        params.accepted_restore_rows_device = owner;
        Publication stage(params);
        EXPECT_TRUE(stage.hasSameCaptureIdentity(params));
        auto shortened = params;
        shortened.accepted_restore_rows_device = std::span(owner).first(4);
        ASSERT_EQ(shortened.accepted_restore_rows_device.data(), params.accepted_restore_rows_device.data());
        EXPECT_FALSE(stage.hasSameCaptureIdentity(shortened));
        auto shifted = params;
        shifted.accepted_restore_rows_device = std::span(owner).subspan(1);
        EXPECT_FALSE(stage.hasSameCaptureIdentity(shifted));
    }
}

/**
 * @test Epoch-unchanged CPU GDN publication matches CPUSharedGDNSnapshots::materialize()
 *       bitwise across every initial phase 0..7, full/partial/zero-accept rows,
 *       epoch-crossing boundaries, non-zero tail bytes, mismatched phase words,
 *       unauthenticated destinations, and double-publication idempotency.
 */
TEST(Test__MTPSpecStateContract, CPUSharedGDNEpochUnchangedPublicationMatchesMaterializeBitwise)
{
    const CPUGDNStateLayout layout(4, 16, 24);
    const int heads = 4;
    const int dk = 16;
    const int dv = 24;
    const int rows = 3;
    const size_t head_span = CPUSharedGDNSnapshots::headFloats(layout, rows);
    const size_t live_bytes = static_cast<size_t>(layout.floats()) * sizeof(float);

    for (int initial_phase = 0; initial_phase < CPUGDNStateLayout::kPeriod; ++initial_phase)
    {
        for (int selected = 0; selected < rows; ++selected)
        {
            SCOPED_TRACE("initial_phase=" + std::to_string(initial_phase) +
                         " selected=" + std::to_string(selected));

            // Construct a canonical initial bank with distinct per-head matrix
            // values, pre-existing records [0..initial_phase), and non-zero
            // sentinel garbage in inactive tail records [initial_phase..7] so
            // tail zeroing is explicitly proven.
            std::vector<float> initial_bank(layout.floats(), 0.0f);
            for (int h = 0; h < heads; ++h)
            {
                float *head_ptr = initial_bank.data() + static_cast<size_t>(h) * layout.headFloats();
                head_ptr[0] = static_cast<float>(initial_phase);
                for (int m = 0; m < layout.matrixFloats(); ++m)
                {
                    head_ptr[1 + m] = 0.01f * static_cast<float>((h + 1) * 97 + m);
                }
                for (int r = 0; r < CPUGDNStateLayout::kPeriod; ++r)
                {
                    float *rec = layout.record(head_ptr, r);
                    for (int e = 0; e < layout.recordFloats(); ++e)
                    {
                        rec[e] = (r < initial_phase)
                                     ? (0.125f * static_cast<float>(h * 13 + r * 7 + e))
                                     : -999.5f; // Dirty inactive tail sentinel
                    }
                }
            }

            // Build immutable compact shared snapshots across all heads.
            std::vector<float> slots(static_cast<size_t>(heads) * head_span, -777.0f);
            for (int h = 0; h < heads; ++h)
            {
                CPUSharedGDNSnapshots view(
                    layout,
                    slots.data() + static_cast<size_t>(h) * head_span,
                    rows);
                const float *head_init = initial_bank.data() + static_cast<size_t>(h) * layout.headFloats();
                view.begin(head_init, rows);
                for (int row = 0; row < rows; ++row)
                {
                    std::vector<float> raw(layout.recordFloats());
                    for (int e = 0; e < layout.recordFloats(); ++e)
                        raw[static_cast<size_t>(e)] = 0.05f * static_cast<float>(h * 31 + row * 19 + e + 1);
                    view.append(row, raw.data());
                    const auto cand = view.candidate(row);
                    if (cand.phase == 0)
                    {
                        // Simulate epoch boundary flush writing a distinct checkpoint matrix.
                        std::vector<float> flushed(layout.headFloats(), 0.0f);
                        for (int m = 0; m < layout.matrixFloats(); ++m)
                            flushed[1 + m] = 100.0f + 0.01f * static_cast<float>(h * 53 + cand.checkpoint * 17 + m);
                        view.crossed(row, flushed.data());
                    }
                }
                view.complete();
            }

            // Reference: canonical CPUSharedGDNSnapshots::materialize().
            std::vector<float> expected(layout.floats(), -1.0f);
            for (int h = 0; h < heads; ++h)
            {
                CPUSharedGDNSnapshots(layout, slots.data() + static_cast<size_t>(h) * head_span, rows)
                    .materialize(selected, expected.data() + static_cast<size_t>(h) * layout.headFloats());
            }

            uint64_t generation = 42;
            const int accepted[1] = {selected};
            auto step_plan = participantPlan(0, selected + 1);
            step_plan.draft_count = rows;
            step_plan.target_rows = rows + 1;
            const auto batch = planBatch({step_plan});

            // Case 1: Authenticated immutable_initial_bank == live destination.
            // Both epoch-unchanged (checkpoint == 0) and epoch-crossed (checkpoint > 0)
            // must produce 0-ULP bitwise identity with materialize().
            {
                FakePlannedCPUVerifierStateStage stage(live_bytes, 7);
                std::vector<float> live_buf = initial_bank;
                stage.destination_override = live_buf.data();
                stage.compact_transaction = CPUSharedGDNTransaction{
                    .slots = slots.data(),
                    .slot_floats = slots.size(),
                    .width = rows,
                    .requests = 1,
                    .live_width = rows,
                    .heads = heads,
                    .dk = dk,
                    .dv = dv,
                    .generation_authority = &generation,
                    .generation = generation,
                    .immutable_initial_bank = live_buf.data()};
                const auto result = publishAcceptedMTPSpecStateFromVerifierRows(
                    batch, accepted, {&stage}, DeviceId::cpu(), nullptr, true);
                ASSERT_TRUE(result.ok) << result.error;
                EXPECT_EQ(std::memcmp(live_buf.data(), expected.data(), live_bytes), 0);

                // Double-publication idempotency: live_buf now holds candidate.phase != initial_phase
                // (when checkpoint == 0), so re-publishing must still produce bitwise-identical output.
                const auto replay = publishAcceptedMTPSpecStateFromVerifierRows(
                    batch, accepted, {&stage}, DeviceId::cpu(), nullptr, true);
                ASSERT_TRUE(replay.ok) << replay.error;
                EXPECT_EQ(std::memcmp(live_buf.data(), expected.data(), live_bytes), 0);
            }

            // Case 2: Unauthenticated destination (immutable_initial_bank == nullptr)
            // starting from uninitialized garbage must still copy full matrix cleanly.
            {
                FakePlannedCPUVerifierStateStage stage(live_bytes, 13);
                std::vector<float> garbage_buf(layout.floats(), -12345.0f);
                stage.destination_override = garbage_buf.data();
                stage.compact_transaction = CPUSharedGDNTransaction{
                    .slots = slots.data(),
                    .slot_floats = slots.size(),
                    .width = rows,
                    .requests = 1,
                    .live_width = rows,
                    .heads = heads,
                    .dk = dk,
                    .dv = dv,
                    .generation_authority = &generation,
                    .generation = generation,
                    .immutable_initial_bank = nullptr};
                const auto result = publishAcceptedMTPSpecStateFromVerifierRows(
                    batch, accepted, {&stage}, DeviceId::cpu(), nullptr, true);
                ASSERT_TRUE(result.ok) << result.error;
                EXPECT_EQ(std::memcmp(garbage_buf.data(), expected.data(), live_bytes), 0);
            }

            // Case 3: Prove epoch-0 matrix copy is genuinely skipped when
            // authenticated (checkpoint == 0): poison slots checkpoint(0) ONLY
            // and verify live matrix stays bit-identical to initial_bank!
            const int prefix = initial_phase + selected + 1;
            if (prefix / CPUGDNStateLayout::kPeriod == 0)
            {
                std::vector<float> poisoned_slots = slots;
                for (int h = 0; h < heads; ++h)
                {
                    CPUSharedGDNSnapshots view(
                        layout,
                        poisoned_slots.data() + static_cast<size_t>(h) * head_span,
                        rows);
                    std::fill_n(view.checkpoint(0), layout.matrixFloats(), -88888.0f);
                }
                FakePlannedCPUVerifierStateStage stage(live_bytes, 19);
                std::vector<float> live_buf = initial_bank;
                stage.destination_override = live_buf.data();
                stage.compact_transaction = CPUSharedGDNTransaction{
                    .slots = poisoned_slots.data(),
                    .slot_floats = poisoned_slots.size(),
                    .width = rows,
                    .requests = 1,
                    .live_width = rows,
                    .heads = heads,
                    .dk = dk,
                    .dv = dv,
                    .generation_authority = &generation,
                    .generation = generation,
                    .immutable_initial_bank = live_buf.data()};
                const auto result = publishAcceptedMTPSpecStateFromVerifierRows(
                    batch, accepted, {&stage}, DeviceId::cpu(), nullptr, true);
                ASSERT_TRUE(result.ok) << result.error;
                EXPECT_EQ(std::memcmp(live_buf.data(), expected.data(), live_bytes), 0);
            }
        }
    }
}

/**
 * @test CPUGatedDeltaNet authenticates sharedPreservedInitialBank only on
 *       initial-state-preserving shared verifier captures, and clears it on
 *       PublishTerminalState or rebind.
 */
TEST(Test__MTPSpecStateContract, CPUGatedDeltaNetPreservedInitialBankAuthentication)
{
    CPUGatedDeltaNet kernel;
    const CPUGDNStateLayout layout(2, 8, 8);
    constexpr int rows = 3;
    const size_t slot_floats = static_cast<size_t>(2) * CPUSharedGDNSnapshots::headFloats(layout, rows);
    std::vector<float> slots(slot_floats, 0.0f);
    std::vector<float> state(layout.floats(), 0.0f);
    std::vector<float> qkv(static_cast<size_t>(rows) * (2 * 8 + 2 * 8 + 2 * 8), 0.1f);
    std::vector<float> alpha(static_cast<size_t>(rows) * 2, 0.05f);
    std::vector<float> beta(static_cast<size_t>(rows) * 2, 0.1f);
    std::vector<float> alog(2, -0.5f);
    std::vector<float> dt_bias(2, 0.0f);
    std::vector<float> out(static_cast<size_t>(rows) * 2 * 8, 0.0f);

    kernel.bindCPUSharedStateCapture(slots.data(), slots.size(), rows);
    EXPECT_EQ(kernel.sharedPreservedInitialBank(slots.data()), nullptr);

    // 1. executeMergedVerifierInTeam preserves `state` untouched -> authenticated!
    ASSERT_TRUE(kernel.prepareMergedVerifierScratch(rows, 2, 2, 8, 8));
    ASSERT_TRUE(kernel.executeMergedVerifierInTeam(
        qkv.data(), 2 * 8 + 2 * 8 + 2 * 8,
        alpha.data(), beta.data(), alog.data(), dt_bias.data(),
        out.data(), state.data(),
        rows, 2, 2, 8, 8, 0, true,
        slots.data(), layout.floats(), rows));
    EXPECT_EQ(kernel.sharedPreservedInitialBank(slots.data()), state.data());
    EXPECT_EQ(kernel.sharedPreservedInitialBank(slots.data() + 1), nullptr);

    // 2. chunkForwardMergedQKVWithStateSnapshots preserves initial state -> authenticated!
    ASSERT_TRUE(kernel.chunkForwardMergedQKVWithStateSnapshots(
        qkv.data(), 2 * 8 + 2 * 8 + 2 * 8,
        alpha.data(), beta.data(), alog.data(), dt_bias.data(),
        out.data(), state.data(),
        rows, 2, 2, 8, 8, 0, 8, true,
        slots.data(), layout.floats(), rows));
    EXPECT_EQ(kernel.sharedPreservedInitialBank(slots.data()), state.data());

    // 3. chunkForwardWithStateSnapshots uses PublishTerminalState -> NOT authenticated!
    std::vector<float> q_sep(static_cast<size_t>(rows) * 2 * 8, 0.1f);
    std::vector<float> k_sep(static_cast<size_t>(rows) * 2 * 8, 0.1f);
    std::vector<float> v_sep(static_cast<size_t>(rows) * 2 * 8, 0.1f);
    ASSERT_TRUE(kernel.chunkForwardWithStateSnapshots(
        q_sep.data(), k_sep.data(), v_sep.data(),
        alpha.data(), beta.data(), alog.data(), dt_bias.data(),
        out.data(), state.data(),
        rows, 2, 8, 8, 8, true,
        slots.data(), layout.floats(), rows));
    EXPECT_EQ(kernel.sharedPreservedInitialBank(slots.data()), nullptr);

    // 4. Rebinding or resetting clears authentication.
    std::fill(state.begin(), state.end(), 0.0f);
    ASSERT_TRUE(kernel.prepareMergedVerifierScratch(rows, 2, 2, 8, 8));
    ASSERT_TRUE(kernel.executeMergedVerifierInTeam(
        qkv.data(), 2 * 8 + 2 * 8 + 2 * 8,
        alpha.data(), beta.data(), alog.data(), dt_bias.data(),
        out.data(), state.data(),
        rows, 2, 2, 8, 8, 0, true,
        slots.data(), layout.floats(), rows));
    EXPECT_EQ(kernel.sharedPreservedInitialBank(slots.data()), state.data());
    kernel.bindCPUSharedStateCapture(nullptr, 0, 0);
    EXPECT_EQ(kernel.sharedPreservedInitialBank(slots.data()), nullptr);
}

/**
 * @test PrefixCheckpointCaptureRequest payload policy defaults to Complete and
 *       PrefixStateSnapshot preserves terminal_hidden_only through copy, swap,
 *       and equality comparisons.
 */
TEST(Test__MTPSpecStateContract, TerminalHiddenOnlyCheckpointPolicyMetadataAndSwap)
{
    PrefixCheckpointCaptureRequest req;
    EXPECT_EQ(req.payload_policy, PrefixCheckpointPayloadPolicy::Complete);
    EXPECT_FALSE(req.valid());
    req.sequence_index = 0;
    req.logical_cached_tokens = 12;
    req.maximum_main_append_tokens = 2;
    req.maximum_shifted_append_tokens = 2;
    req.payload_policy = PrefixCheckpointPayloadPolicy::TerminalHiddenOnly;
    EXPECT_TRUE(req.valid());

    PrefixStateSnapshot a;
    a.valid = true;
    a.logical_checkpoint = true;
    a.terminal_hidden_only = true;
    a.cached_tokens = 12;

    PrefixStateSnapshot b;
    b.valid = true;
    b.logical_checkpoint = true;
    b.terminal_hidden_only = false;
    b.cached_tokens = 12;
    EXPECT_NE(a, b);

    a.swap(b);
    EXPECT_FALSE(a.terminal_hidden_only);
    EXPECT_TRUE(b.terminal_hidden_only);
}
