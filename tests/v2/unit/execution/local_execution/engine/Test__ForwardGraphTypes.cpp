/**
 * @file Test__ForwardGraphTypes.cpp
 * @brief Unit tests for ForwardGraphTypes
 *
 * Tests ForwardGraphSignature equality/hashing, GraphBuildResult,
 * GraphCacheConfig defaults, and ForwardGraphCache invalidation.
 * Model-free replay probes also enforce source-definition ownership, one
 * executable per retained parent, and no launch/recapture on request reset.
 * The mapped decode fixture checks that shared FFN stays inside the original
 * CPU-ticket producer on both GPU graph types.
 */

#include <gtest/gtest.h>
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "execution/local_execution/orchestrators/MoEMaintenanceObservationContext.h"
#include "execution/mtp/HostedDeviceGenerationFragment.h"
#include "fixtures/execution/RetainedHostServiceFixture.h"
#include "backends/GPUDeviceProcessLifetime.h"
#include "backends/NativeAuxiliaryResourceCatalog.h"
#include <atomic>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <future>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPredictorBuilder.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/DeviceGraphCaptureController.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "execution/local_execution/graph/RetainedParentTicketServiceWorker.h"
#include "execution/local_execution/engine/ForwardGraphTypes.h"
#include "execution/local_execution/orchestrators/PipelineForwardGraphEdges.h"
#include "execution/moe/MoEOverlayRetainedParentComposer.h"
#include "execution/compute_stages/stages/MoEOverlayActivationPacketStages.h"
#include "execution/compute_stages/stages/MoEIntermediateShardPipeline.h"
#include "memory/BufferArena.h"
#include "memory/StageBufferContract.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"
#include "tensors/Tensors.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"
#include "../../../../utils/HeterogeneousTicketParityEvidence.h"
#include "../../../../mocks/MockComputeStage.h"
#include "../../../../mocks/MockLocalTPContext.h"

using namespace llaminar2;

/**
 * @brief Prove the retained-parent service lane is persistent and single-slot.
 *
 * The first invocation deliberately remains live while the caller continues,
 * modelling a CPU service that waits for a GPU-produced mapped ticket during
 * backend graph submission. A second invocation is rejected until the exact
 * generation is collected; the same thread then executes a second task.
 */
TEST(Test__RetainedParentTicketServiceWorker,
     PrearmsOneInvocationAndReusesThePersistentThread)
{
    GTEST_FLAG_SET(death_test_style,"threadsafe");
    ASSERT_EXIT(([]{
    {
    auto fixture=llaminar2::test::RetainedHostServiceFixture::recorded(RetainedHostServiceRole::ExecutorParentTicket,{0,DeviceId::cuda(0)});
    const PhysicalMemoryResource cpu{0,DeviceId::cpu(),128u<<20,128u<<20};
    auto memory=std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(fixture.bom(cpu)),0);
    auto owner=PreparedRetainedHostService::materialize(fixture.take(memory));
    auto& worker=owner->worker();
    struct BlockingTask
    {
        std::atomic<bool> entered{false};
        std::atomic<bool> release{false};
    } blocking;

    const auto ticket = worker.dispatch(
        [](void *opaque) -> bool
        {
            auto &task = *static_cast<BlockingTask *>(opaque);
            task.entered.store(true, std::memory_order_release);
            while (!task.release.load(std::memory_order_acquire))
                std::this_thread::yield();
            return true;
        },
        &blocking);
    ASSERT_TRUE(ticket.valid());

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (!blocking.entered.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::yield();
    }
    ASSERT_TRUE(blocking.entered.load(std::memory_order_acquire));
    EXPECT_FALSE(worker.idle());
    EXPECT_THROW(
        static_cast<void>(worker.dispatch(
            [](void *) -> bool { return true; }, &blocking)),
        std::logic_error);

    blocking.release.store(true, std::memory_order_release);
    EXPECT_TRUE(worker.await(ticket));
    EXPECT_TRUE(worker.idle());

    int second_invocation = 0;
    const auto second_ticket = worker.dispatch(
        [](void *opaque) -> bool
        {
            ++*static_cast<int *>(opaque);
            return false;
        },
        &second_invocation);
    EXPECT_FALSE(worker.await(second_ticket));
    EXPECT_EQ(second_invocation, 1);
    EXPECT_TRUE(worker.idle());
    }
    GPUDeviceProcessLifetime::retireActive();
    std::_Exit(::testing::Test::HasFailure()?2:0);
    }()),::testing::ExitedWithCode(0),"");
}

namespace
{
    class FakeSegmentStage final : public IComputeStage
    {
    public:
        FakeSegmentStage(DeviceId device,
                         bool capturable,
                         bool manual_boundary = false,
                         ComputeStageType stage_type = ComputeStageType::COPY,
                         bool launch_preparation_dependent_capture = false,
                         bool segment_boundary_before = false,
                         bool segment_boundary_after = false,
                         const uint64_t *variant_signature = nullptr,
                         bool passive_capture_noop = false,
                         ManualGraphBoundaryScheduling manual_scheduling =
                             ManualGraphBoundaryScheduling::
                                 BetweenExecutableLaunches,
                         ConcurrentManualFailureRole failure_role =
                             ConcurrentManualFailureRole::None,
                         bool execute_result = true)
            : IComputeStage(device),
              capturable_(capturable),
              manual_boundary_(manual_boundary),
              stage_type_(stage_type),
              launch_preparation_dependent_capture_(launch_preparation_dependent_capture),
              segment_boundary_before_(segment_boundary_before),
              segment_boundary_after_(segment_boundary_after),
              variant_signature_(variant_signature),
              passive_capture_noop_(passive_capture_noop),
              manual_scheduling_(manual_scheduling),
              failure_role_(failure_role),
              execute_result_(execute_result)
        {
        }

        bool execute(IDeviceContext *) override
        {
            ++execute_calls_;
            if (execution_observer_) execution_observer_();
            return execute_result_;
        }
        ComputeStageType type() const override { return stage_type_; }
        std::string name() const override { return "fake_segment_stage"; }
        bool supportsBackend(ComputeBackendType) const override { return true; }
        CoherencePolicy coherencePolicy() const override
        {
            return CoherencePolicy::NONE;
        }
        bool isGraphCapturable() const override { return capturable_; }
        bool isPassiveGraphCaptureNoOp() const override
        {
            return passive_capture_noop_;
        }
        uint64_t graphCaptureVariantSignature() const override
        {
            return variant_signature_ ? *variant_signature_ : 0;
        }
        bool supportsGraphCaptureAfterLaunchPreparation() const override
        {
            return launch_preparation_dependent_capture_;
        }
        bool requiresGraphCaptureSegmentBoundaryBefore() const override { return segment_boundary_before_; }
        bool requiresGraphCaptureSegmentBoundaryAfter() const override { return segment_boundary_after_; }
        bool isManualGraphBoundary() const override { return manual_boundary_; }
        CollectiveGraphCaptureAuthority collectiveGraphCaptureAuthority()const noexcept override{return collective_authority_;}
        ManualGraphBoundaryScheduling
        manualGraphBoundaryScheduling() const noexcept override
        {
            return manual_scheduling_;
        }
        ConcurrentManualFailureRole
        concurrentManualFailureRole() const noexcept override
        {
            return failure_role_;
        }
        bool publishConcurrentManualFailure() noexcept override
        {
            ++abort_publications_;
            return failure_role_ ==
                   ConcurrentManualFailureRole::DeviceIngressPublisher;
        }
        StageOwnedActivationPacketRole stageOwnedActivationPacketRole() const noexcept override
        {
            return stage_owned_packet_role_;
        }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }

        CollectiveGraphCaptureAuthority collective_authority_=CollectiveGraphCaptureAuthority::RuntimeBackend;
        StageOwnedActivationPacketRole stage_owned_packet_role_ = StageOwnedActivationPacketRole::None;
        int execute_calls_ = 0;
        int abort_publications_ = 0;
        std::function<void()> execution_observer_; ///< Observe actual worker/immutable capture scope in replay regressions.

    private:
        bool capturable_ = true;
        bool manual_boundary_ = false;
        ComputeStageType stage_type_ = ComputeStageType::COPY;
        bool launch_preparation_dependent_capture_ = false;
        bool segment_boundary_before_ = false;
        bool segment_boundary_after_ = false;
        const uint64_t *variant_signature_ = nullptr;
        bool passive_capture_noop_ = false;
        ManualGraphBoundaryScheduling manual_scheduling_ =
            ManualGraphBoundaryScheduling::BetweenExecutableLaunches;
        ConcurrentManualFailureRole failure_role_ =
            ConcurrentManualFailureRole::None;
        bool execute_result_ = true;
    };

    /**
     * @brief Capturable helper stage with one stable tensor-backed diagnostic.
     *
     * The tensor remains host-resident because the regression deliberately
     * rejects this output in the snapshot filter. If the executor accidentally
     * selects it, normal snapshot preparation fails instead of hiding the wrong
     * graph identity behind a fake GPU allocation.
     */
    class FakeSnapshotOutputStage final : public IComputeStage
    {
    public:
        FakeSnapshotOutputStage(DeviceId device, ITensor *output)
            : IComputeStage(device), output_(output)
        {
        }

        /** @brief Record model execution during initial native capture only. */
        bool execute(IDeviceContext *) override
        {
            ++execute_calls_;
            return true;
        }
        ComputeStageType type() const override
        {
            return ComputeStageType::COPY;
        }
        std::string name() const override
        {
            return "fake_snapshot_output_stage";
        }
        bool supportsBackend(ComputeBackendType) const override
        {
            return true;
        }
        CoherencePolicy coherencePolicy() const override
        {
            return CoherencePolicy::NONE;
        }
        bool isGraphCapturable() const override { return true; }
        StageDumpInfo buildDumpInfoImpl() const override
        {
            StageDumpInfo info;
            info.outputs.push_back(StageDumpInfo::OutputBuffer{
                .name = "helper_output",
                .data = nullptr,
                .rows = 1,
                .cols = 1,
                .dtype = "FP32",
                .element_size = sizeof(float),
                .byte_size = sizeof(float),
                .tensor = output_,
            });
            return info;
        }

        int execute_calls_ = 0;

    private:
        ITensor *output_ = nullptr;
    };

    /**
     * @brief Stage double exposing prepared-weight proof lifetime and call counts.
     *
     * Retained heterogeneous schedules validate every stage while sealing the
     * plan. Immutable residency-backed stages must not repeat that exhaustive
     * proof for every packet, while conservatively mutable stages must retain
     * their per-execution check.
     */
    class FakeRetainedScheduleStage final : public IComputeStage
    {
    public:
        FakeRetainedScheduleStage(
            DeviceId device,
            PreparedWeightValidationLifetime validation_lifetime,
            std::vector<std::string> *execution_log = nullptr)
            : IComputeStage(device),
              validation_lifetime_(validation_lifetime),
              execution_log_(execution_log)
        {
        }

        /** @brief Record one direct retained-plan invocation. */
        bool execute(IDeviceContext *) override
        {
            ++execute_calls_;
            if (execution_log_)
                execution_log_->push_back(name_);
            return true;
        }

        ComputeStageType type() const override { return ComputeStageType::COPY; }
        std::string name() const override { return name_; }
        bool supportsBackend(ComputeBackendType backend) const override
        {
            return backend == ComputeBackendType::CPU;
        }
        CoherencePolicy coherencePolicy() const override
        {
            return CoherencePolicy::NONE;
        }

        /** @brief Count each prepared-weight proof requested by the executor. */
        bool validatePreparedWeights(std::string *error) const override
        {
            ++validation_calls_;
            if (error)
                error->clear();
            return true;
        }

        PreparedWeightValidationLifetime
        preparedWeightValidationLifetime() const noexcept override
        {
            return validation_lifetime_;
        }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }

        std::string name_ = "fake_retained_schedule_stage";
        mutable int validation_calls_ = 0;
        int execute_calls_ = 0;

    private:
        PreparedWeightValidationLifetime validation_lifetime_;
        std::vector<std::string> *execution_log_ = nullptr;
    };

    /**
     * @brief Reusable gate that fails unless all GPU wave members overlap.
     *
     * Each stage waits for the other distinct-device stage to enter. A
     * flattened executor times out the first stage; a worker-dispatched wave
     * releases both immediately without touching physical hardware.
     */
    class RetainedWaveConcurrencyGate
    {
    public:
        /** @brief Arrive and wait for the configured wave width. */
        bool arriveAndWait(size_t required)
        {
            std::unique_lock lock(mutex_);
            ++arrivals_;
            if (arrivals_ >= required)
            {
                released_ = true;
                condition_.notify_all();
                return true;
            }
            return condition_.wait_for(
                lock,
                std::chrono::seconds(1),
                [&] { return released_; });
        }

        /** @return Number of stages that reached the gate. */
        size_t arrivals() const
        {
            std::lock_guard lock(mutex_);
            return arrivals_;
        }

    private:
        mutable std::mutex mutex_;
        std::condition_variable condition_;
        size_t arrivals_ = 0;
        bool released_ = false;
    };

    /** @brief Hardware-free GPU stage used to prove retained wave concurrency. */
    class ConcurrentRetainedGPUStage final : public IComputeStage
    {
    public:
        ConcurrentRetainedGPUStage(
            DeviceId device,
            RetainedWaveConcurrencyGate *gate,
            size_t required)
            : IComputeStage(device), gate_(gate), required_(required)
        {
        }

        /** @brief Block until every independent GPU stage is executing. */
        bool execute(IDeviceContext *context) override
        {
            return context && context->deviceId() == device() && gate_ &&
                   gate_->arriveAndWait(required_);
        }

        ComputeStageType type() const override { return ComputeStageType::COPY; }
        std::string name() const override
        {
            return "concurrent_retained_gpu_stage";
        }
        bool supportsBackend(ComputeBackendType backend) const override
        {
            return backend == ComputeBackendType::GPU_ROCM;
        }
        CoherencePolicy coherencePolicy() const override
        {
            return CoherencePolicy::NONE;
        }
        bool validatePreparedWeights(std::string *error) const override
        {
            if (error)
                error->clear();
            return true;
        }
        PreparedWeightValidationLifetime
        preparedWeightValidationLifetime() const noexcept override
        {
            return PreparedWeightValidationLifetime::StageLifetime;
        }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }

    private:
        RetainedWaveConcurrencyGate *gate_ = nullptr;
        size_t required_ = 0;
    };

    class FakeGraphLaunchPrepStage final : public IComputeStage
    {
    public:
        explicit FakeGraphLaunchPrepStage(
            DeviceId device,
            GraphLaunchPreparationPolicy policy =
                GraphLaunchPreparationPolicy::CaptureAndReplay,
            bool capture_requires_preparation = false)
            : IComputeStage(device),
              policy_(policy),
              capture_requires_preparation_(capture_requires_preparation)
        {
        }

        bool execute(IDeviceContext *) override
        {
            ++execute_calls_;
            executed_after_prepare_ = prepare_calls_ > 0;
            return true;
        }

        ComputeStageType type() const override { return ComputeStageType::COPY; }
        std::string name() const override { return "fake_graph_launch_prep_stage"; }
        bool supportsBackend(ComputeBackendType) const override { return true; }
        CoherencePolicy coherencePolicy() const override
        {
            return CoherencePolicy::NONE;
        }
        bool isGraphCapturable() const override
        {
            return !capture_requires_preparation_ || prepare_calls_ > 0;
        }
        bool supportsGraphCaptureAfterLaunchPreparation() const override
        {
            return capture_requires_preparation_;
        }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            return policy_;
        }

        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            if (prepare_observer_) prepare_observer_(ctx, stream);
            ++prepare_calls_;
            last_ctx_ = ctx;
            last_stream_ = stream;
            if (stream)
                setGPUStream(stream);
            stream_seen_by_stage_ = gpuStream();
            return stream != nullptr;
        }

        /** @brief Record exact Controller activity transitions without owning native work. */
        bool transitionGraphCaptureActivity(IDeviceContext *ctx, void *stream,
                                            GraphCaptureActivityTransition transition) override
        {
            if (capture_activity_observer_) capture_activity_observer_(ctx, stream, transition);
            return true;
        }

        StageDumpInfo buildDumpInfoImpl() const override { return {}; }

        std::function<void(IDeviceContext*, void*, GraphCaptureActivityTransition)> capture_activity_observer_;
        std::function<void(IDeviceContext*, void*)> prepare_observer_;
        int prepare_calls_ = 0;
        int execute_calls_ = 0;
        bool executed_after_prepare_ = false;
        IDeviceContext *last_ctx_ = nullptr;
        void *last_stream_ = nullptr;
        void *stream_seen_by_stage_ = nullptr;

    private:
        GraphLaunchPreparationPolicy policy_;
        bool capture_requires_preparation_ = false;
    };

    /**
     * @brief Capturable stage that deliberately rejects its recorded execution.
     *
     * This test double models a production stage discovering an invalid graph
     * capture contract after the native stream has entered capture mode. Its
     * call counter proves the controller does not attempt eager recovery by
     * executing the same stage a second time.
     */
    class FakeCaptureFailureStage final : public IComputeStage
    {
    public:
        explicit FakeCaptureFailureStage(DeviceId device)
            : IComputeStage(device)
        {
        }

        bool execute(IDeviceContext *) override
        {
            ++execute_calls_;
            return false;
        }

        ComputeStageType type() const override { return ComputeStageType::COPY; }
        std::string name() const override { return "fake_capture_failure_stage"; }
        bool supportsBackend(ComputeBackendType) const override { return true; }
        bool isGraphCapturable() const override { return true; }
        CoherencePolicy coherencePolicy() const override
        {
            return CoherencePolicy::NONE;
        }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }

        int execute_calls_ = 0;
    };

    class FakeCapturedStateStage final : public IComputeStage
    {
    public:
        FakeCapturedStateStage(DeviceId device,
                               bool has_capture,
                               bool requires_capture = true,
                               bool restore_ok = true)
            : IComputeStage(device),
              has_capture_(has_capture),
              requires_capture_(requires_capture),
              restore_ok_(restore_ok)
        {
        }

        bool execute(IDeviceContext *) override { return true; }
        ComputeStageType type() const override { return ComputeStageType::COPY; }
        std::string name() const override { return "fake_captured_state_stage"; }
        bool supportsBackend(ComputeBackendType) const override { return true; }
        bool hasVerifierStateCapture() const override { return has_capture_; }
        bool requiresVerifierStateCaptureForPublication() const override { return requires_capture_; }
        bool restoreVerifierStateCaptureRow(int row, void *stream) override
        {
            ++restore_calls_;
            last_row_ = row;
            last_stream_ = stream;
            return restore_ok_;
        }
        bool restoreVerifierStateCaptureRows(
            const int *host_row_indices,
            int request_count,
            void *stream) override
        {
            ++restore_rows_calls_;
            last_rows_.assign(
                host_row_indices,
                host_row_indices + request_count);
            last_stream_ = stream;
            return restore_ok_;
        }
        bool restoreVerifierStateCaptureRequestTerminalRows(
            const int *device_request_seq_lens,
            int request_count,
            int request_row_width,
            void *stream) override
        {
            ++restore_device_rows_calls_;
            last_device_lengths_ = device_request_seq_lens;
            last_request_count_ = request_count;
            last_request_row_width_ = request_row_width;
            last_stream_ = stream;
            return restore_ok_;
        }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }

        int restore_calls_ = 0;
        int restore_rows_calls_ = 0;
        int restore_device_rows_calls_ = 0;
        int last_row_ = -1;
        int last_request_count_ = 0;
        int last_request_row_width_ = 0;
        const int *last_device_lengths_ = nullptr;
        std::vector<int> last_rows_;
        void *last_stream_ = nullptr;

    private:
        bool has_capture_ = false;
        bool requires_capture_ = true;
        bool restore_ok_ = true;
    };

    /** @brief Device-free capture counters, including owner-created graph-only views. */
    class FakeReplayGraphCapture final : public IGPUGraphCapture
    {
    public:
        explicit FakeReplayGraphCapture(
            void *stream = nullptr,
            bool executable = true,
            size_t node_count = 1u)
            : stream_(stream),
              executable_(executable),
              node_count_(node_count)
        {
        }

        bool beginCapture() override
        {
            ++begin_capture_calls_;
            if (capturing_)
                return false;
            capturing_ = true;
            return true;
        }
        /** @brief Observe graph-only view creation without creating an executable. */
        std::unique_ptr<IGPUGraphCapture> createOrderedTimelineFragment() override
        {
            auto fragment = std::make_unique<FakeReplayGraphCapture>(stream_, false, 0u);
            created_fragments_.push_back(fragment.get());
            return fragment;
        }
        bool endCapture() override
        {
            ++end_capture_calls_;
            if (!capturing_)
                return false;
            capturing_ = false;
            node_count_ = 1u;
            return true;
        }
        bool instantiate() override
        {
            ++instantiate_calls_;
            executable_ = true;
            return true;
        }
        bool launch() override
        {
            ++launch_calls_;
            return executable_;
        }
        [[nodiscard]] void *executionStream() const noexcept override { return stream_; }
        GraphUpdateResult tryUpdate() override
        {
            ++try_update_calls_;
            return update_result_;
        }
        [[nodiscard]] bool supportsExecutableUpdate() const noexcept override
        {
            return supports_executable_update_;
        }
        bool hasExecutable() const override { return executable_; }
        [[nodiscard]] std::size_t residentMemoryBytes() const noexcept override
        {
            return 0u;
        }
        size_t nodeCount() const override { return node_count_; }
        void reset() override
        {
            capturing_ = false;
            executable_ = false;
            node_count_ = 0u;
        }
        const char *backendName() const override { return "FakeReplay"; }

        /** @brief Simulate a backend composer adding one native parent node. */
        void markGraphBuilt()
        {
            node_count_ = 1u;
            executable_ = false;
        }

        int begin_capture_calls_ = 0;
        std::vector<FakeReplayGraphCapture *> created_fragments_; ///< Borrowed test observations.
        int end_capture_calls_ = 0;
        int launch_calls_ = 0;
        int instantiate_calls_ = 0;
        int try_update_calls_ = 0;
        GraphUpdateResult update_result_ = GraphUpdateResult::Success;
        bool supports_executable_update_ = true;
        bool capturing_ = false;

    private:
        void *stream_ = nullptr;
        bool executable_ = true;
        size_t node_count_ = 1u;
    };

    class FakeReplayGPUContext final : public IWorkerGPUContext
    {
    public:
        explicit FakeReplayGPUContext(
            int device_ordinal = 0,
            bool asynchronous_submission = false,
            bool create_graph_only_captures = false)
            : device_ordinal_(device_ordinal),
              asynchronous_submission_(asynchronous_submission),
              create_graph_only_captures_(create_graph_only_captures)
        {
        }

        int deviceOrdinal() const override { return device_ordinal_; }
        std::string deviceName() const override { return "FakeReplayGPU"; }
        bool isInitialized() const override { return true; }

        /** @return True only within this recorded worker's scoped submission. */
        bool ownsCurrentThread() const noexcept override { return active_worker_ == this; }
        /** @brief Model original worker entry, nested inline calls and exception restoration. */
        void submitAndWait(std::function<void()> work) override
        {
            if (ownsCurrentThread()) { work(); return; }
            ++worker_submissions_;
            if (broken_dispatch_) { work(); return; }
            struct Restore {
                const FakeReplayGPUContext* previous;
                ~Restore() { active_worker_ = previous; }
            } restore{active_worker_};
            active_worker_ = this;
            work();
        }
        std::future<void> submitAsync(std::function<void()> work) override
        {
            if (asynchronous_submission_)
            {
                return std::async(
                    std::launch::async, std::move(work));
            }
            work();
            std::promise<void> done;
            done.set_value();
            return done.get_future();
        }

        void *defaultStream() override { return &default_stream_; }
        void *createStream() override { return &capture_stream_; }
        void destroyStream(void *) override { ++destroy_stream_calls_; }
        void *getOrCreateAuxiliaryStream(const std::string &, bool *created = nullptr) override
        {
            if (created)
                *created = false;
            return &auxiliary_stream_;
        }
        void resetAuxiliaryStreams() override {}

        /** @copydoc IWorkerGPUContext::createEvent */
        void *createEvent(GPUEventPurpose = GPUEventPurpose::Ordering) override
        {
            ++events_created_;
            return reinterpret_cast<void *>(static_cast<uintptr_t>(0xEF000000 + events_created_));
        }
        void destroyEvent(void *) override { ++events_destroyed_; }
        void recordEvent(void *, void *) override { ++events_recorded_; }
        void waitEvent(void *event, void *stream) override { ++events_waited_;last_waited_event_=event;last_waited_stream_=stream; }
        bool queryEventChecked(void *event, bool &ready) override
        {
            ++event_query_calls_;
            ready = false;
            if (!event || !query_event_checked_result_)
                return false;
            ready = query_event_ready_;
            return true;
        }
        void synchronizeEvent(void *) override { ++events_synchronized_; }
        bool synchronizeEventChecked(void *event) override
        {
            if (!event || !synchronize_event_checked_result_)
                return false;
            synchronizeEvent(event);
            return true;
        }
        float eventElapsedTime(void *, void *) override
        {
            ++event_elapsed_queries_;
            return elapsed_ms_;
        }
        void *blasHandle() override { return nullptr; }
        void *blasLtHandle() override { return nullptr; }
        void setCollectiveComm(void *) override {}
        void *collectiveComm() const override { return nullptr; }
        void synchronize() override { ++device_synchronize_calls_; }
        void synchronizeStream(void *) override { ++synchronize_stream_calls_; }
        bool synchronizeStreamChecked(void *) override
        {
            ++synchronize_stream_checked_calls_;
            return synchronize_stream_checked_result_;
        }
        GPUStreamExecutionState queryStreamExecutionState(
            void *stream,
            std::string_view boundary) override
        {
            if (!stream || boundary.empty())
                throw std::invalid_argument("mock stream query requires an exact stream and boundary");
            return GPUStreamExecutionState::Complete;
        }
        bool insertStreamDependency(void *, void *) override { return true; }

        std::unique_ptr<IGPUGraphCapture> createGraphCapture() override
        {
            return createFakeGraphCapture(defaultStream());
        }

        std::unique_ptr<IGPUGraphCapture> createGraphCapture(void *stream) override
        {
            return createFakeGraphCapture(stream);
        }

        int worker_submissions_ = 0;
        bool broken_dispatch_ = false;
        int synchronize_stream_calls_ = 0;
        int synchronize_stream_checked_calls_ = 0;
        int destroy_stream_calls_ = 0;
        bool synchronize_stream_checked_result_ = true;
        int events_created_ = 0;
        int events_destroyed_ = 0;
        int events_recorded_ = 0;
        int events_waited_ = 0;
        void* last_waited_event_ = nullptr;
        void* last_waited_stream_ = nullptr;
        int event_query_calls_ = 0;
        int events_synchronized_ = 0;
        int event_elapsed_queries_ = 0;
        int device_synchronize_calls_ = 0;
        bool synchronize_event_checked_result_ = true;
        bool query_event_checked_result_ = true;
        bool query_event_ready_ = true;
        float elapsed_ms_ = 0.25f;
        std::vector<FakeReplayGraphCapture *> created_graph_captures_;

    private:
        std::unique_ptr<IGPUGraphCapture> createFakeGraphCapture(void *stream)
        {
            auto capture = std::make_unique<FakeReplayGraphCapture>(
                stream,
                /*executable=*/!create_graph_only_captures_,
                /*node_count=*/create_graph_only_captures_ ? 0u : 1u);
            created_graph_captures_.push_back(capture.get());
            return capture;
        }

        inline static thread_local const FakeReplayGPUContext* active_worker_ = nullptr;
        int device_ordinal_ = 0;
        bool asynchronous_submission_ = false;
        bool create_graph_only_captures_ = false;
        int default_stream_ = 0;
        int capture_stream_ = 0;
        int auxiliary_stream_ = 0;
    };

    void addFakeSegmentStage(ComputeGraph &graph,
                             const std::string &name,
                             bool capturable,
                             bool manual_boundary = false,
                             ComputeStageType stage_type = ComputeStageType::COPY,
                             bool launch_preparation_dependent_capture = false,
                             bool segment_boundary_before = false,
                             bool segment_boundary_after = false,
                             const uint64_t *variant_signature = nullptr,
                             DeviceId device = DeviceId::cpu(),
                             bool passive_capture_noop = false,
                             ManualGraphBoundaryScheduling manual_scheduling =
                                 ManualGraphBoundaryScheduling::
                                     BetweenExecutableLaunches,
                             ConcurrentManualFailureRole failure_role =
                                 ConcurrentManualFailureRole::None,
                             bool execute_result = true)
    {
        graph.addNode(
            name,
            std::make_unique<FakeSegmentStage>(
                device,
                capturable,
                manual_boundary,
                stage_type,
                launch_preparation_dependent_capture,
                segment_boundary_before,
                segment_boundary_after,
                variant_signature,
                passive_capture_noop,
                manual_scheduling,
                failure_role,
                execute_result),
            device);
    }

    FakeGraphLaunchPrepStage *addFakeGraphLaunchPrepStage(
        ComputeGraph &graph,
        const std::string &name,
        DeviceId device,
        GraphLaunchPreparationPolicy policy =
            GraphLaunchPreparationPolicy::CaptureAndReplay,
        bool capture_requires_preparation = false)
    {
        auto stage = std::make_unique<FakeGraphLaunchPrepStage>(
            device,
            policy,
            capture_requires_preparation);
        auto *raw_stage = stage.get();
        graph.addNode(name, std::move(stage), device);
        return raw_stage;
    }

    class ScopedEnvVar
    {
    public:
        ScopedEnvVar(const char *name, const char *value)
            : name_(name)
        {
            const char *existing = std::getenv(name);
            if (existing)
            {
                had_existing_ = true;
                existing_ = existing;
            }
            setenv(name, value, 1);
            mutableDebugEnv().reload();
            PerfStatsCollector::reloadConfigurationFromEnvironment();
        }

        ~ScopedEnvVar()
        {
            if (had_existing_)
            {
                setenv(name_.c_str(), existing_.c_str(), 1);
            }
            else
            {
                unsetenv(name_.c_str());
            }
            mutableDebugEnv().reload();
            PerfStatsCollector::reloadConfigurationFromEnvironment();
        }

        ScopedEnvVar(const ScopedEnvVar &) = delete;
        ScopedEnvVar &operator=(const ScopedEnvVar &) = delete;

    private:
        std::string name_;
        bool had_existing_ = false;
        std::string existing_;
    };

    double findCounterValue(const std::vector<PerfStatRecord> &records,
                            const std::string &domain,
                            const std::string &name,
                            const PerfStatsCollector::Tags &tags)
    {
        for (const auto &record : records)
        {
            if (record.kind == PerfStatRecord::Kind::Counter &&
                record.domain == domain &&
                record.name == name &&
                record.tags == tags)
            {
                return record.value;
            }
        }
        return -1.0;
    }

    double findCounterValue(const std::vector<PerfStatRecord> &records,
                            const std::string &name,
                            const PerfStatsCollector::Tags &tags)
    {
        return findCounterValue(records, "forward_graph", name, tags);
    }

    uint64_t findTimerCount(const std::vector<PerfStatRecord> &records,
                            const std::string &domain,
                            const std::string &name,
                            const PerfStatsCollector::Tags &tags)
    {
        for (const auto &record : records)
        {
            if (record.kind == PerfStatRecord::Kind::Timer &&
                record.domain == domain &&
                record.name == name &&
                record.tags == tags)
            {
                return record.count;
            }
        }
        return 0;
    }

    uint64_t findTimerCount(const std::vector<PerfStatRecord> &records,
                            const std::string &name,
                            const PerfStatsCollector::Tags &tags)
    {
        return findTimerCount(records, "forward_graph", name, tags);
    }
}

// =========================================================================
// ForwardGraphSignature
// =========================================================================

TEST(Test__ForwardGraphSignature, DefaultConstructedEqual)
{
    ForwardGraphSignature a;
    ForwardGraphSignature b;
    EXPECT_EQ(a, b);
}

TEST(Test__ForwardGraphSignature, SameFieldsAreEqual)
{
    ForwardGraphSignature a{.seq_len = 1, .batch_size = 1, .device = DeviceId::cpu(),
                            .decode = true, .standard_path = true, .pp_stage_enabled = false,
                            .pp_first_layer = -1, .pp_last_layer = -1,
                            .pp_has_embedding = false, .pp_has_lm_head = false};
    ForwardGraphSignature b = a;
    EXPECT_EQ(a, b);
}

TEST(Test__ForwardGraphSignature, DifferentSeqLenNotEqual)
{
    ForwardGraphSignature a{.seq_len = 1, .batch_size = 1};
    ForwardGraphSignature b{.seq_len = 128, .batch_size = 1};
    EXPECT_NE(a, b);
}

TEST(Test__ForwardGraphSignature, DifferentBatchSizeNotEqual)
{
    ForwardGraphSignature a{.seq_len = 1, .batch_size = 1};
    ForwardGraphSignature b{.seq_len = 1, .batch_size = 4};
    EXPECT_NE(a, b);
}

TEST(Test__ForwardGraphSignature, DifferentDecodeNotEqual)
{
    ForwardGraphSignature a{.seq_len = 1, .batch_size = 1, .decode = true};
    ForwardGraphSignature b{.seq_len = 1, .batch_size = 1, .decode = false};
    EXPECT_NE(a, b);
}

/** @test Both main-query programs coexist under exact keys; request numeric values are not topology. */
TEST(Test__ForwardGraphSignature, SparseQueryProgramsRetainIndependentCacheKeys)
{
    ForwardGraphSignature complete{.seq_len=1,.batch_size=1,.device=DeviceId::rocm(0),.decode=true};
    auto short_request=complete;
    short_request.sparse_query_execution_program=SparseQueryExecutionProgram::ProvenNoRanking;
    EXPECT_NE(complete,short_request);
    EXPECT_NE(ForwardGraphSignatureHash{}(complete),ForwardGraphSignatureHash{}(short_request));
    std::unordered_map<ForwardGraphSignature,int,ForwardGraphSignatureHash> retained;
    retained.emplace(complete,71);
    retained.emplace(short_request,93);
    for(int request=0;request<6;++request){
        const auto selected=request%2?complete:short_request;
        EXPECT_EQ(retained.at(selected),request%2?71:93);
        EXPECT_EQ(retained.size(),2u);
    }
    // Copying an identical program/binding is an exact reuse, not another
    // request-shaped native owner. Budget/prefix remain in admission metadata.
    EXPECT_EQ(retained.find(ForwardGraphSignature(short_request))->second,93);
}

TEST(Test__ForwardGraphSignature, SnapshotTopologyHasDedicatedIdentity)
{
    ForwardGraphSignature lean{
        .seq_len = 1,
        .batch_size = 1,
        .device = DeviceId::rocm(0),
        .decode = true,
        .snapshot_configuration_identity = 1};
    ForwardGraphSignature diagnostic = lean;
    diagnostic.snapshot_configuration_identity = 2;

    EXPECT_NE(lean, diagnostic);
    EXPECT_NE(
        ForwardGraphSignatureHash{}(lean),
        ForwardGraphSignatureHash{}(diagnostic))
        << "Lean and checkpoint-bearing executables must coexist without aliasing";
}

TEST(Test__ForwardGraphSignature, DifferentAllPositionLogitsNotEqual)
{
    ForwardGraphSignature terminal_only{.seq_len = 2, .batch_size = 1, .decode = true,
                                        .all_position_logits = false};
    ForwardGraphSignature all_positions{.seq_len = 2, .batch_size = 1, .decode = true,
                                        .all_position_logits = true};
    EXPECT_NE(terminal_only, all_positions);
}

TEST(Test__ForwardGraphSignature, GraphOwnedMTPOutcomeHasDedicatedIdentity)
{
    ForwardGraphSignature ordinary_verifier{
        .seq_len = 4,
        .batch_size = 1,
        .device = DeviceId::cuda(0),
        .decode = true,
        .all_position_logits = true,
        .all_position_logit_rows = 4,
        .mtp_verifier_outcome_graph_mode =
            MTPVerifierOutcomeGraphMode::Disabled};
    ForwardGraphSignature graph_owned_greedy = ordinary_verifier;
    graph_owned_greedy.mtp_verifier_outcome_graph_mode =
        MTPVerifierOutcomeGraphMode::Greedy;

    EXPECT_NE(ordinary_verifier, graph_owned_greedy);
    EXPECT_NE(
        ForwardGraphSignatureHash{}(ordinary_verifier),
        ForwardGraphSignatureHash{}(graph_owned_greedy))
        << "A verifier graph with a terminal reducer/collective must never "
           "reuse an executable captured without that transaction.";
}

TEST(Test__ForwardGraphSignature, DifferentDeviceTokenSourceNotEqual)
{
    int32_t first_owner = 3, second_owner = 3;
    ForwardGraphSignature host_tokens{.seq_len = 1,
                                      .batch_size = 1,
                                      .decode = true,
                                      .device_token_ids = nullptr};
    ForwardGraphSignature device_tokens = host_tokens;
    device_tokens.device_token_ids = &first_owner;

    EXPECT_NE(host_tokens, device_tokens);
    EXPECT_NE(ForwardGraphSignatureHash{}(host_tokens),
              ForwardGraphSignatureHash{}(device_tokens));

    auto rebound = device_tokens;
    rebound.device_token_ids = &second_owner;
    EXPECT_TRUE(rebound.usesDeviceTokenIds());
    EXPECT_NE(rebound, device_tokens);
    EXPECT_NE(ForwardGraphSignatureHash{}(rebound), ForwardGraphSignatureHash{}(device_tokens));
    const auto before = ForwardGraphSignatureHash{}(device_tokens);
    ++first_owner;
    EXPECT_EQ(ForwardGraphSignatureHash{}(device_tokens), before)
        << "New token values are replay data, not another capture.";
}

/** @brief Position addresses, not a resident/nonresident flag, select a captured RoPE owner. */
TEST(Test__ForwardGraphSignature, DifferentDevicePositionOwnerNotEqual)
{
    int32_t first_owner = 3, second_owner = 3;
    ForwardGraphSignature first{.seq_len = 1, .batch_size = 1, .decode = true,
        .device_position_ids = &first_owner};
    auto second = first;
    second.device_position_ids = &second_owner;
    EXPECT_TRUE(first.usesDevicePositionIds());
    EXPECT_NE(first, second);
    EXPECT_NE(ForwardGraphSignatureHash{}(first), ForwardGraphSignatureHash{}(second));
    const auto before = ForwardGraphSignatureHash{}(first);
    ++first_owner;
    EXPECT_EQ(ForwardGraphSignatureHash{}(first), before);
    second.device_position_ids = nullptr;
    EXPECT_FALSE(second.usesDevicePositionIds());
    EXPECT_NE(first, second);
}

TEST(Test__ForwardGraphSignature, DifferentPositionPolicyNotEqual)
{
    ForwardGraphSignature explicit_rows{
        .seq_len = 256,
        .batch_size = 1,
        .device = DeviceId::cuda(0),
        .position_policy = ForwardPositionPolicy::ExplicitRows};
    ForwardGraphSignature contiguous_offset = explicit_rows;
    contiguous_offset.position_policy = ForwardPositionPolicy::ContiguousOffset;

    EXPECT_NE(explicit_rows, contiguous_offset);
    EXPECT_NE(
        ForwardGraphSignatureHash{}(explicit_rows),
        ForwardGraphSignatureHash{}(contiguous_offset));
}

TEST(Test__ForwardGraphSignature, DifferentDeviceSequenceLengthSourceNotEqual)
{
    const int32_t first_owner = 3, second_owner = 3;
    ForwardGraphSignature external_rows{
        .seq_len = 16,
        .batch_size = 2,
        .all_position_logits = true,
        .all_position_logit_rows = 2,
        .device_sequence_lengths = nullptr};
    ForwardGraphSignature resident_request_lengths = external_rows;
    resident_request_lengths.device_sequence_lengths = &first_owner;

    EXPECT_NE(external_rows, resident_request_lengths)
        << "Verifier-row and request-length-owned graphs must never share a cached executable";
    EXPECT_NE(
        ForwardGraphSignatureHash{}(external_rows),
        ForwardGraphSignatureHash{}(resident_request_lengths));

    auto rebound = resident_request_lengths;
    rebound.device_sequence_lengths = &second_owner;
    EXPECT_TRUE(rebound.usesDeviceSequenceLengths());
    EXPECT_NE(rebound, resident_request_lengths)
        << "Equal current counts do not make different captured owners interchangeable";
    EXPECT_NE(ForwardGraphSignatureHash{}(rebound),
              ForwardGraphSignatureHash{}(resident_request_lengths));
}

TEST(Test__ForwardGraphSignature,
     ShiftedMTPPrefillBindingIdentityPreventsStaleGraphReuse)
{
    ForwardGraphSignature first{
        .seq_len = 512,
        .batch_size = 1,
        .device = DeviceId::cuda(0),
        .execution_role = ForwardExecutionRole::MainInference,
        .decode = false,
        .device_token_ids = reinterpret_cast<const void *>(uintptr_t{0x1000}),
        .device_sequence_lengths = reinterpret_cast<const int32_t *>(uintptr_t{0x1000}),
        .shifted_mtp_prefill_capture_identity = UINT64_C(0x1234)};
    ForwardGraphSignature rebound = first;
    rebound.shifted_mtp_prefill_capture_identity = UINT64_C(0x5678);

    EXPECT_NE(first, rebound);
    EXPECT_NE(
        ForwardGraphSignatureHash{}(first),
        ForwardGraphSignatureHash{}(rebound));
}

TEST(Test__ForwardGraphSignature,
     RestoredPrefixStateTransactionHasDedicatedGraphIdentity)
{
    ForwardGraphSignature ordinary{
        .seq_len = 1,
        .batch_size = 1,
        .device = DeviceId::cuda(0),
        .execution_role = ForwardExecutionRole::MainInference,
        .state_transaction = ForwardStateTransaction::Ordinary,
        .decode = true,
        .decode_has_history = true};
    ForwardGraphSignature bridge = ordinary;
    bridge.state_transaction =
        ForwardStateTransaction::RestoredPrefixMTPDecodeBridge;

    EXPECT_NE(ordinary, bridge);
    EXPECT_NE(
        ForwardGraphSignatureHash{}(ordinary),
        ForwardGraphSignatureHash{}(bridge));
}

TEST(Test__ForwardGraphTypes,
     ShiftedMTPProducerClassificationIncludesPrefillAndPrefixBridgeOnly)
{
    EXPECT_TRUE(isGraphIntegratedShiftedMTPTransaction(
        ForwardExecutionRole::MainInference,
        ForwardExecutionPhase::Prefill,
        ForwardStateTransaction::Ordinary,
        /*batch_size=*/2,
        /*seq_len=*/9));
    EXPECT_TRUE(isGraphIntegratedShiftedMTPTransaction(
        ForwardExecutionRole::MTPCondition,
        ForwardExecutionPhase::Decode,
        ForwardStateTransaction::RestoredPrefixMTPDecodeBridge,
        /*batch_size=*/1,
        /*seq_len=*/1));

    EXPECT_FALSE(isGraphIntegratedShiftedMTPTransaction(
        ForwardExecutionRole::MainInference,
        ForwardExecutionPhase::Decode,
        ForwardStateTransaction::Ordinary,
        /*batch_size=*/1,
        /*seq_len=*/1));
    EXPECT_FALSE(isGraphIntegratedShiftedMTPTransaction(
        ForwardExecutionRole::MTPCondition,
        ForwardExecutionPhase::Decode,
        ForwardStateTransaction::RestoredPrefixMTPDecodeBridge,
        /*batch_size=*/2,
        /*seq_len=*/1));
    EXPECT_FALSE(isGraphIntegratedShiftedMTPTransaction(
        ForwardExecutionRole::GroupedMTPVerifier,
        ForwardExecutionPhase::Decode,
        ForwardStateTransaction::Ordinary,
        /*batch_size=*/1,
        /*seq_len=*/2));
}

/** @brief Cadence ownership is explicit, independent of format or backend. */
TEST(Test__ForwardGraphSignature, SerialCommitOwnershipExcludesSpeculationAndPrefix)
{
    for (const auto role : {ForwardExecutionRole::MainInference,
                            ForwardExecutionRole::MTPCondition,
                            ForwardExecutionRole::GroupedMTPVerifier})
        for (const auto phase : {ForwardExecutionPhase::Prefill,
                                 ForwardExecutionPhase::Decode})
            for (const auto transaction : {ForwardStateTransaction::Ordinary,
                 ForwardStateTransaction::CommittedMTPCondition,
                 ForwardStateTransaction::RestoredPrefixMTPDecodeBridge,
                 ForwardStateTransaction::ForwardOnlyCondition})
            {
                const bool expected = phase == ForwardExecutionPhase::Decode &&
                    ((role == ForwardExecutionRole::MainInference &&
                      transaction == ForwardStateTransaction::Ordinary) ||
                     (role == ForwardExecutionRole::MTPCondition &&
                      transaction == ForwardStateTransaction::CommittedMTPCondition));
                EXPECT_EQ(ownsSerialDecodeCommitBoundary(role, phase, transaction), expected);
            }
    EXPECT_EQ(mtpConditionForwardInvocation(MTPConditionForwardPurpose::SpeculativeContinuation),
              ForwardInvocationKind::ExplicitDecode);
    EXPECT_EQ(mtpConditionForwardInvocation(MTPConditionForwardPurpose::CommittedSerialToken),
              ForwardInvocationKind::CommittedMTPCondition);
    EXPECT_THROW((void)mtpConditionForwardInvocation(static_cast<MTPConditionForwardPurpose>(255)),
                 std::invalid_argument);
}

/** @brief Identical math and addresses cannot alias different commit semantics. */
TEST(Test__ForwardGraphSignature, MTPConditionCommitPurposeIsCapturedIdentity)
{
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        ForwardGraphSignature speculative{
            .seq_len = 1, .batch_size = 1, .device = device,
            .execution_role = ForwardExecutionRole::MTPCondition,
            .decode = true};
        auto committed = speculative;
        committed.state_transaction = ForwardStateTransaction::CommittedMTPCondition;
        EXPECT_NE(speculative, committed);
        EXPECT_NE(ForwardGraphSignatureHash{}(speculative),
                  ForwardGraphSignatureHash{}(committed));
    }
}

TEST(Test__ForwardGraphSignature,
     MTPMainTerminalHiddenBindingIdentityPreventsStaleGraphReuse)
{
    ForwardGraphSignature first{
        .seq_len = 1,
        .batch_size = 1,
        .device = DeviceId::cuda(0),
        .execution_role = ForwardExecutionRole::MTPCondition,
        .decode = true,
        .device_token_ids = reinterpret_cast<const void *>(uintptr_t{0x1000}),
        .mtp_main_terminal_hidden_capture_identity = UINT64_C(0x1234)};
    ForwardGraphSignature rebound = first;
    rebound.mtp_main_terminal_hidden_capture_identity = UINT64_C(0x5678);

    EXPECT_NE(first, rebound);
    EXPECT_NE(
        ForwardGraphSignatureHash{}(first),
        ForwardGraphSignatureHash{}(rebound));
}

/** @brief Replayed canonical-logit bindings cannot select a graph with another destination. */
TEST(Test__ForwardGraphSignature, MTPCanonicalLogitsBindingReplayRejectsStaleIdentity)
{
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        ForwardGraphSignature original{
            .seq_len = 1,
            .batch_size = 1,
            .device = device,
            .execution_role = ForwardExecutionRole::MTPCondition,
            .decode = true};
        auto published = original;
        published.mtp_main_terminal_logits_capture_identity = UINT64_C(0x1234);
        auto rebound = published;
        rebound.mtp_main_terminal_logits_capture_identity = UINT64_C(0x5678);
        std::unordered_map<ForwardGraphSignature, int, ForwardGraphSignatureHash> retained;
        retained.emplace(original, 0);
        retained.emplace(published, 1);
        retained.emplace(rebound, 2);
        ASSERT_EQ(retained.size(), 3u);
        for (int replay = 0; replay < 3; ++replay)
        {
            EXPECT_EQ(retained.at(original), 0);
            EXPECT_EQ(retained.at(published), 1);
            EXPECT_EQ(retained.at(rebound), 2);
        }
        // Retirement of the old binding cannot evict or authorize the rebound graph.
        EXPECT_EQ(retained.erase(published), 1u);
        EXPECT_FALSE(retained.contains(published));
        EXPECT_EQ(retained.at(rebound), 2);
    }
}

/** @brief A different frozen pipeline transport cannot alias an old prefill executable. */
TEST(Test__ForwardGraphSignature, PipelinePrefillEdgesOwnDedicatedCaptureIdentity)
{
    const std::array<int, 2> immutable_owners{};
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        ForwardGraphSignature local{.seq_len = 256, .batch_size = 1, .device = device};
        auto pipeline = local;
        pipeline.pipeline_forward_edges = &immutable_owners[0];
        auto rebound = pipeline;
        rebound.pipeline_forward_edges = &immutable_owners[1];
        EXPECT_NE(local, pipeline);
        EXPECT_NE(pipeline, rebound);
        EXPECT_NE(ForwardGraphSignatureHash{}(pipeline), ForwardGraphSignatureHash{}(rebound));
        EXPECT_EQ(pipeline, pipeline);
    }
}

/** @brief Opaque ownership identities for topology-only units; never executed. */
static PipelineForwardGraphEdges::FollowerState pipelineFollowerIdentity(int32_t *identity)
{
    return {.backend = reinterpret_cast<IBackend *>(identity),
        .checkpoint = {.cache = reinterpret_cast<IKVCache *>(identity), .sequence_index = 0,
            .checkpoint_device = identity, .checkpoint_bytes = 2 * sizeof(int32_t)}};
}

#include "Test__PipelineMTPPublicationEdges.inc"

/**
 * @test Scalar condition and grouped verifier edges enclose every model branch.
 *
 * These are device-free topology tests: the addresses below are opaque capture
 * identities, never device allocations or kernel inputs. Check all head/middle/
 * tail roles and physical widths through depth fifteen. An unrelated prefill
 * binding must not be necessary to compose the verifier's activation edges.
 */
TEST(Test__PipelineForwardEdges, MTPForwardsEncloseEveryRootAndLeaf)
{
    for (const bool cuda : {true, false})
    {
        llaminar2::test::MockLocalTPContext transport;
        std::vector<GlobalDeviceAddress> devices;
        for (int ordinal = 0; ordinal < 3; ++ordinal)
            devices.push_back(GlobalDeviceAddress::fromLocalDeviceId(
                cuda ? DeviceId::cuda(ordinal) : DeviceId::rocm(ordinal)));
        transport.setDevices(devices);
        transport.setBackend(cuda ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL);
        FP32Tensor hidden({16, 32});
        // Verifier rows are real disjoint regions even in a topology-only
        // fixture. Three adjacent scalar placeholders would overlap at M > 1.
        int32_t identities[33]{};
        for (int participant = 0; participant < 3; ++participant)
            for (int rows = 1; rows <= 16; ++rows)
            {
                const auto device = devices[participant].toLocalDeviceId();
                PipelineForwardGraphEdges edges(transport, participant, hidden, 32,
                    participant < 2 ? std::optional(pipelineFollowerIdentity(identities)) : std::nullopt);
                ForwardInput input;
                input.device = device;
                input.seq_len = rows;
                input.execution_role = rows == 1 ? ForwardExecutionRole::MTPCondition
                                                 : ForwardExecutionRole::GroupedMTPVerifier;
                input.execution_phase = ForwardExecutionPhase::Decode;
                input.token_ids_device = identities;
                input.position_ids_device = identities + 16;
                input.sequence_lengths_device = identities + 32;
                input.external_hidden_state = participant ? &hidden : nullptr;
                input.kv_cache = participant < 2 ? pipelineFollowerIdentity(identities).checkpoint.cache : nullptr;
                EXPECT_TRUE(edges.encloses(input));
                ComputeGraph graph;
                for (const auto *name : {"branch_a", "branch_b"})
                    graph.addNode(name, std::make_unique<llaminar2::testing::MockComputeStage>(), device);
                ASSERT_NO_THROW(edges.append(graph, input));
                EXPECT_EQ(graph.getRootNodes(), std::vector<std::string>{"pipeline_mtp_rows"});
                EXPECT_EQ(graph.getNode("pipeline_mtp_rows")->stage->estimatedMemoryBytes(),
                    static_cast<size_t>(2 * rows + 1) * sizeof(int32_t));
                const std::string preparation = participant < 2 && rows > 1
                    ? "pipeline_verifier_checkpoint" : "pipeline_mtp_rows";
                if (preparation == "pipeline_verifier_checkpoint")
                    EXPECT_EQ(graph.getNode(preparation)->dependencies,
                        std::vector<std::string>{"pipeline_mtp_rows"});
                if (participant > 0)
                {
                    EXPECT_EQ(graph.getNode("pipeline_activation_receive")->stage->estimatedMemoryBytes(),
                        static_cast<size_t>(rows * 32) * sizeof(float));
                    EXPECT_EQ(graph.getNode("pipeline_activation_receive")->dependencies,
                        std::vector<std::string>{preparation});
                    for (const auto *name : {"branch_a", "branch_b"})
                        EXPECT_EQ(graph.getNode(name)->dependencies,
                            std::vector<std::string>{"pipeline_activation_receive"});
                }
                else
                    for (const auto *name : {"branch_a", "branch_b"})
                        EXPECT_EQ(graph.getNode(name)->dependencies, std::vector<std::string>{preparation});
                if (participant < 2)
                {
                    EXPECT_EQ(graph.getNode("pipeline_activation_send")->stage->estimatedMemoryBytes(),
                        static_cast<size_t>(rows * 32) * sizeof(float));
                    EXPECT_EQ(graph.getLeafNodes(), std::vector<std::string>{"pipeline_activation_send"});
                    auto dependencies = graph.getNode("pipeline_activation_send")->dependencies;
                    std::sort(dependencies.begin(), dependencies.end());
                    EXPECT_EQ(dependencies, (std::vector<std::string>{"branch_a", "branch_b"}));
                }
            }
    }
}

/**
 * @test Request-admitted scalar forwards own exact native activation edges.
 *
 * Restored-prefix continuation enters the same complete scalar forward as
 * history decode. Its input token and local KV position stay participant-owned;
 * no condition/verifier metadata broadcast or generation-parent edge is added.
 */
TEST(Test__PipelineForwardEdges, NativeHistoryScalarEnclosesExactActivationEdges)
{
    for (const bool cuda : {false, true})
    {
        llaminar2::test::MockLocalTPContext transport;
        std::vector<GlobalDeviceAddress> devices;
        for (int index = 0; index < 3; ++index)
            devices.push_back(GlobalDeviceAddress::fromLocalDeviceId(
                cuda ? DeviceId::cuda(index) : DeviceId::rocm(index)));
        transport.setDevices(devices);
        transport.setBackend(cuda ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL);
        FP32Tensor hidden({16, 32});
        int32_t rows[3]{}; // Token, local cached count and immutable position snapshot.
        auto *backend = reinterpret_cast<IBackend *>(rows);
        for (int participant = 0; participant < 3; ++participant)
        for (const auto intent : {ForwardGraphSubmissionIntent::Execute,
                                 ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch})
        {
            const auto device = devices[participant].toLocalDeviceId();
            PipelineForwardGraphEdges edges(transport, participant, hidden, 32);
            ForwardInput input;
            input.device=device; input.seq_len=1;
            input.execution_role=ForwardExecutionRole::MainInference;
            input.execution_phase=ForwardExecutionPhase::Decode;
            input.graph_submission_intent=intent;
            input.token_ids_device=rows;
            input.position_ids_device=rows+2;
            input.device_decode_position=DeviceDecodePositionBinding{backend,rows+1,rows+2};
            input.external_hidden_state=participant ? &hidden : nullptr;
            ASSERT_TRUE(edges.encloses(input));
            ComputeGraph graph;
            for (const auto *name : {"branch_a", "branch_b"})
                graph.addNode(name,std::make_unique<llaminar2::testing::MockComputeStage>(),device);
            ASSERT_NO_THROW(edges.append(graph,input));
            EXPECT_EQ(graph.getNode("pipeline_mtp_rows"),nullptr);
            if (participant)
            {
                const auto *receive=graph.getNode("pipeline_activation_receive");
                ASSERT_NE(receive,nullptr);
                EXPECT_EQ(receive->stage->estimatedMemoryBytes(),32u*sizeof(float));
                // Use the executor's real frontier classifier: cold receive
                // storage is an output, never stale external model input.
                const auto receive_contract=receive->stage->bufferContract();
                ASSERT_EQ(receive_contract.outputs.size(),1u);
                EXPECT_EQ(receive_contract.outputs.front().id,BufferId::HIDDEN_STATE);
                ASSERT_EQ(receive_contract.writesRequiringPrepare().size(),1u);
                GraphArenaDependencyTracker frontier;
                EXPECT_TRUE(frontier.observeStage(receive_contract).empty());
                const auto norm_contract=StageBufferContract::build().addInput(BufferId::HIDDEN_STATE);
                EXPECT_TRUE(frontier.observeStage(norm_contract).empty());
                GraphArenaDependencyTracker omitted_receive;
                EXPECT_EQ(omitted_receive.observeStage(norm_contract).size(),1u);
                EXPECT_EQ(graph.getRootNodes(),std::vector<std::string>{"pipeline_activation_receive"});
                for (const auto *name : {"branch_a","branch_b"})
                    EXPECT_EQ(graph.getNode(name)->dependencies,std::vector<std::string>{"pipeline_activation_receive"});
            }
            else EXPECT_EQ(graph.getNode("pipeline_activation_receive"),nullptr);
            if (participant<2)
            {
                const auto *send=graph.getNode("pipeline_activation_send");
                ASSERT_NE(send,nullptr);
                EXPECT_EQ(send->stage->estimatedMemoryBytes(),32u*sizeof(float));
                auto dependencies=send->dependencies;
                std::sort(dependencies.begin(),dependencies.end());
                EXPECT_EQ(dependencies,(std::vector<std::string>{"branch_a","branch_b"}));
                EXPECT_EQ(graph.getLeafNodes(),std::vector<std::string>{"pipeline_activation_send"});
            }
            else EXPECT_EQ(graph.getNode("pipeline_activation_send"),nullptr);
        }
    }
}

/** @test Only an exact setup-only native resident child can delegate activation edges. */
TEST(Test__PipelineForwardEdges, NativeParentOwnershipCannotBypassHistoryReceive)
{
    for (const bool cuda : {false,true})
    {
        llaminar2::test::MockLocalTPContext transport;
        const auto head=cuda?DeviceId::cuda(0):DeviceId::rocm(0);
        const auto tail=cuda?DeviceId::cuda(1):DeviceId::rocm(1);
        transport.setDevices({GlobalDeviceAddress::fromLocalDeviceId(head),GlobalDeviceAddress::fromLocalDeviceId(tail)});
        transport.setBackend(cuda?CollectiveBackendType::NCCL:CollectiveBackendType::RCCL);
        FP32Tensor hidden({16,32});int32_t rows[3]{};
        for (const int participant : {0,1})
        {
            PipelineForwardGraphEdges edges(transport,participant,hidden,32);
            ForwardInput input;
            input.device=participant?tail:head;input.seq_len=1;
            input.execution_phase=ForwardExecutionPhase::Decode;
            input.token_ids_device=rows;input.position_ids_device=rows+2;
            input.device_decode_position=DeviceDecodePositionBinding{reinterpret_cast<IBackend *>(rows),rows+1,rows+2};
            input.external_hidden_state=participant?&hidden:nullptr;
            input.graph_submission_intent=ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch;
            input.pipeline_activation_ownership=ForwardPipelineActivationOwnership::NativeGenerationParent;
            EXPECT_FALSE(edges.encloses(input));
            ComputeGraph graph;
            graph.addNode("model",std::make_unique<llaminar2::testing::MockComputeStage>(),input.device);
            EXPECT_THROW(edges.append(graph,input),std::invalid_argument);
            EXPECT_EQ(graph.getRootNodes(),std::vector<std::string>{"model"});
            EXPECT_EQ(graph.getLeafNodes(),std::vector<std::string>{"model"});
            const auto reject=[&](auto change) {
                auto invalid=input;change(invalid);
                EXPECT_THROW((void)edges.encloses(invalid),std::invalid_argument);
            };
            reject([](auto &v){v.graph_submission_intent=ForwardGraphSubmissionIntent::Execute;});
            reject([](auto &v){v.execution_role=ForwardExecutionRole::MTPCondition;});
            reject([](auto &v){v.execution_phase=ForwardExecutionPhase::Prefill;});
            reject([](auto &v){v.state_transaction=ForwardStateTransaction::RestoredPrefixMTPDecodeBridge;});
            reject([](auto &v){v.seq_len=2;});
            reject([](auto &v){v.batch_size=2;});
            reject([](auto &v){v.device_decode_position.reset();});
            reject([&](auto &v){v.sequence_lengths_device=rows+1;});
            reject([](auto &v){v.token_ids_device=nullptr;});
            reject([](auto &v){v.position_ids_device=nullptr;});
            reject([](auto &v){v.device_decode_position->backend=nullptr;});
            reject([&](auto &v){v.device_decode_position->position=rows;});
            reject([&](auto &v){v.token_ids=rows;});
            reject([](auto &v){v.device_prefill_chunk.emplace();});
            reject([](auto &v){v.pipeline_activation_ownership=static_cast<ForwardPipelineActivationOwnership>(255);});
        }
    }
}

/** @test Transport ownership and the original frozen edge owner are complete capture identity. */
TEST(Test__ForwardGraphSignature, PipelineActivationOwnershipIsExactCaptureIdentity)
{
    int32_t identities[2]{};
    ForwardGraphSignature invocation;
    invocation.device=DeviceId::cuda(0);invocation.seq_len=invocation.batch_size=1;
    invocation.decode=true;invocation.pipeline_forward_edges=identities;
    auto parent=invocation;
    parent.pipeline_activation_ownership=ForwardPipelineActivationOwnership::NativeGenerationParent;
    EXPECT_NE(invocation,parent);
    EXPECT_NE(ForwardGraphSignatureHash{}(invocation),ForwardGraphSignatureHash{}(parent));
    auto foreign=parent;foreign.pipeline_forward_edges=identities+1;
    EXPECT_NE(parent,foreign);
    EXPECT_NE(ForwardGraphSignatureHash{}(parent),ForwardGraphSignatureHash{}(foreign));
    EXPECT_EQ(parent,parent);
}

/** @test Only followers may own complete local pre-verifier rollback bindings. */
TEST(Test__PipelineForwardEdges, FollowerCheckpointCannotBeMissingPartialOrTerminalOwned)
{
    for (const bool cuda : {false, true})
    {
        llaminar2::test::MockLocalTPContext transport;
        transport.setDevices(cuda
            ? std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)}
            : std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::rocm(0), GlobalDeviceAddress::rocm(1)});
        transport.setBackend(cuda ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL);
        FP32Tensor hidden({16, 32});
        int32_t identities[3]{};
        const auto follower = pipelineFollowerIdentity(identities);
        EXPECT_THROW((PipelineForwardGraphEdges(transport, 1, hidden, 32, follower)), std::invalid_argument);
        auto incomplete = follower;
        incomplete.backend = nullptr;
        EXPECT_THROW((PipelineForwardGraphEdges(transport, 0, hidden, 32, incomplete)), std::invalid_argument);
        incomplete = follower;
        incomplete.checkpoint.checkpoint_device = nullptr;
        EXPECT_THROW((PipelineForwardGraphEdges(transport, 0, hidden, 32, incomplete)), std::invalid_argument);
        incomplete = follower;
        incomplete.checkpoint.checkpoint_bytes = 0;
        EXPECT_THROW((PipelineForwardGraphEdges(transport, 0, hidden, 32, incomplete)), std::invalid_argument);
        PipelineForwardGraphEdges edges(transport, 0, hidden, 32);
        ForwardInput input;
        input.device = cuda ? DeviceId::cuda(0) : DeviceId::rocm(0);
        input.seq_len = 16;
        input.execution_role = ForwardExecutionRole::GroupedMTPVerifier;
        input.execution_phase = ForwardExecutionPhase::Decode;
        input.token_ids_device = identities;
        input.position_ids_device = identities + 1;
        input.sequence_lengths_device = identities + 2;
        ComputeGraph graph;
        graph.addNode("model", std::make_unique<llaminar2::testing::MockComputeStage>(), input.device);
        EXPECT_THROW(edges.append(graph, input), std::invalid_argument);
        EXPECT_EQ(graph.getRootNodes(), std::vector<std::string>{"model"});
        EXPECT_EQ(graph.getLeafNodes(), std::vector<std::string>{"model"});
    }
}

/** @test Invalid verifier ownership fails before mutating the declarative model DAG. */
TEST(Test__PipelineForwardEdges, RejectsContradictoryVerifierBindingsBeforeGraphMutation)
{
    llaminar2::test::MockLocalTPContext transport;
    transport.setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)});
    transport.setBackend(CollectiveBackendType::NCCL);
    FP32Tensor hidden({16, 32});
    PipelineForwardGraphEdges edges(transport, 1, hidden, 32);
    int32_t identities[3]{};
    ForwardInput input;
    input.device = DeviceId::cuda(1);
    input.seq_len = 16;
    input.execution_role = ForwardExecutionRole::GroupedMTPVerifier;
    input.execution_phase = ForwardExecutionPhase::Decode;
    input.token_ids_device = identities;
    input.position_ids_device = identities + 1;
    input.sequence_lengths_device = identities + 2;
    input.external_hidden_state = &hidden;
    EXPECT_TRUE(edges.encloses(input));
    const auto reject = [&](auto mutate) {
        auto invalid = input;
        mutate(invalid);
        ComputeGraph graph;
        graph.addNode("model", std::make_unique<llaminar2::testing::MockComputeStage>(), input.device);
        EXPECT_THROW(edges.append(graph, invalid), std::invalid_argument);
        EXPECT_EQ(graph.getRootNodes(), std::vector<std::string>{"model"});
        EXPECT_EQ(graph.getLeafNodes(), std::vector<std::string>{"model"});
    };
    reject([](auto &v) { v.execution_phase = ForwardExecutionPhase::Prefill; });
    reject([](auto &v) { v.device_prefill_chunk.emplace(); });
    reject([](auto &v) { v.device_decode_position.emplace(); });
    reject([](auto &v) { v.shifted_mtp_prefill.emplace(); });
    reject([](auto &v) { v.seq_len = 17; });
    reject([](auto &v) { v.seq_len = 1; });
    reject([](auto &v) { v.batch_size = 2; });
    reject([](auto &v) { v.device = DeviceId::cuda(0); });
    reject([](auto &v) { v.external_hidden_state = nullptr; });
    reject([](auto &v) { v.token_ids_device = nullptr; });
    reject([](auto &v) { v.position_ids_device = nullptr; });
    reject([](auto &v) { v.sequence_lengths_device = nullptr; });
    reject([&](auto &v) { v.token_ids = identities; });
    reject([&](auto &v) { v.position_ids = identities; });
    reject([](auto &v) { v.position_policy = ForwardPositionPolicy::ContiguousOffset; });
    reject([](auto &v) { v.state_transaction = ForwardStateTransaction::CommittedMTPCondition; });
    for (const auto role : {ForwardExecutionRole::MainInference,
                            static_cast<ForwardExecutionRole>(255)})
    {
        input.execution_role = role;
        EXPECT_FALSE(edges.encloses(input))
            << "Row count or resident pointers must not invent a grouped verifier role";
    }
}

/** @test Scalar conditions retain their own role and terminal-only restored-prefix state. */
TEST(Test__PipelineForwardEdges, ScalarConditionHasExactRoleAndPrefixOwnership)
{
    for (const bool cuda : {true, false})
    {
        llaminar2::test::MockLocalTPContext transport;
        const auto head = cuda ? DeviceId::cuda(0) : DeviceId::rocm(0);
        const auto tail = cuda ? DeviceId::cuda(1) : DeviceId::rocm(1);
        transport.setDevices({GlobalDeviceAddress::fromLocalDeviceId(head),
                              GlobalDeviceAddress::fromLocalDeviceId(tail)});
        transport.setBackend(cuda ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL);
        FP32Tensor hidden({16, 32});
        int32_t identities[3]{};
        for (int participant = 0; participant < 2; ++participant)
        {
            PipelineForwardGraphEdges edges(transport, participant, hidden, 32);
            ForwardInput input;
            input.device = participant ? tail : head;
            input.seq_len = 1;
            input.execution_role = ForwardExecutionRole::MTPCondition;
            input.execution_phase = ForwardExecutionPhase::Decode;
            input.token_ids_device = identities;
            input.position_ids_device = identities + 1;
            input.sequence_lengths_device = identities + 2;
            input.external_hidden_state = participant ? &hidden : nullptr;
            const auto check = [&](const ForwardInput &candidate, bool valid) {
                ComputeGraph graph;
                graph.addNode("model", std::make_unique<llaminar2::testing::MockComputeStage>(), input.device);
                if (valid)
                    EXPECT_NO_THROW(edges.append(graph, candidate));
                else
                {
                    EXPECT_THROW(edges.append(graph, candidate), std::invalid_argument);
                    EXPECT_EQ(graph.getRootNodes(), std::vector<std::string>{"model"});
                    EXPECT_EQ(graph.getLeafNodes(), std::vector<std::string>{"model"});
                }
            };
            for (const auto transaction : {ForwardStateTransaction::Ordinary,
                                          ForwardStateTransaction::CommittedMTPCondition})
            {
                input.state_transaction = transaction;
                check(input, true);
            }
            const auto reject = [&](const auto &change) {
                auto invalid = input;
                change(invalid);
                check(invalid, false);
            };
            reject([](auto &v) { v.seq_len = 2; });
            reject([](auto &v) { v.execution_role = ForwardExecutionRole::GroupedMTPVerifier; });
            reject([](auto &v) { v.state_transaction = static_cast<ForwardStateTransaction>(255); });
            reject([](auto &v) { v.shifted_mtp_prefill.emplace(); });
            reject([](auto &v) { v.token_ids_device = nullptr; });
            reject([](auto &v) { v.position_ids_device = nullptr; });
            reject([](auto &v) { v.sequence_lengths_device = nullptr; });
            reject([&](auto &v) { v.token_ids = identities; });
            reject([&](auto &v) { v.position_ids = identities; });
            reject([](auto &v) { v.device_prefill_chunk.emplace(); });
            reject([](auto &v) { v.device_decode_position.emplace(); });
            reject([](auto &v) { v.position_policy = ForwardPositionPolicy::ContiguousOffset; });
            reject([](auto &v) { v.execution_phase = ForwardExecutionPhase::Prefill; });

            input.state_transaction = ForwardStateTransaction::RestoredPrefixMTPDecodeBridge;
            check(input, participant == 0); // Only the terminal requires a shifted cache.
            input.shifted_mtp_prefill.emplace();
            check(input, false); // A marker without complete bindings is not a bridge.
            // Opaque pointer identities only: this topology unit never invokes
            // a cache or a kernel. Backend tests own executable sidecar math.
            auto &bridge = *input.shifted_mtp_prefill;
            bridge.kv_cache = reinterpret_cast<IKVCache *>(identities);
            bridge.terminal_hidden_archive = &hidden;
            bridge.request_token_ids_device = identities;
            bridge.request_position_ids_device = identities;
            bridge.request_segment_lengths_device = identities;
            bridge.shifted_token_ids_device = identities;
            bridge.shifted_position_ids_device = identities;
            bridge.append_lengths_device = identities;
            bridge.request_row_stride_device = identities;
            bridge.main_cached_tokens_device = {identities};
            bridge.shifted_cached_tokens_device = {identities};
            bridge.capture_identity = 1;
            check(input, participant == 1);
            bridge.purpose = ShiftedMTPPrefillGraphBinding::Purpose::WorkspaceFamilyDeclaration;
            check(input, false);
        }
    }
}

/** @brief A captured position producer cannot reuse another cache's or arena's rows. */
TEST(Test__ForwardGraphSignature, DecodePositionSnapshotUsesExactBorrowedIdentity)
{
    int32_t rows[4]{};
    // Opaque identities only: this unit test neither constructs nor calls a GPU backend.
    auto *backend = reinterpret_cast<IBackend *>(&rows[3]);
    const DeviceDecodePositionBinding binding{backend, &rows[0], &rows[1]};
    ASSERT_TRUE(binding.valid());
    EXPECT_FALSE((DeviceDecodePositionBinding{backend, &rows[0], &rows[0]}).valid());
    EXPECT_FALSE((DeviceDecodePositionBinding{nullptr, &rows[0], &rows[1]}).valid());
    ForwardGraphSignature original{.device_decode_position = binding};
    auto changed = original;
    rows[0] = 8192;
    EXPECT_EQ(original, changed) << "A new position is replay data, not recapture identity.";
    EXPECT_EQ(ForwardGraphSignatureHash{}(original), ForwardGraphSignatureHash{}(changed));
    for (int axis = 0; axis < 4; ++axis)
    {
        changed = original;
        if (axis == 0) changed.device_decode_position.reset();
        if (axis == 1) changed.device_decode_position->cached_tokens = &rows[2];
        if (axis == 2) changed.device_decode_position->position = &rows[2];
        if (axis == 3) changed.device_decode_position->backend = reinterpret_cast<IBackend *>(&rows[2]);
        EXPECT_NE(original, changed);
        EXPECT_NE(ForwardGraphSignatureHash{}(original), ForwardGraphSignatureHash{}(changed));
    }
}

TEST(Test__ForwardGraphSignature,
     SnapshotArenaReusePolicyIsTypedAndSeparatesConcurrentMTPRoles)
{
    using ReuseClass =
        DeviceGraphExecutor::GraphSnapshotArenaReuseClass;

    ForwardGraphSignature prefill{
        .seq_len = 256,
        .batch_size = 1,
        .device = DeviceId::cuda(0),
        .execution_role = ForwardExecutionRole::MainInference,
        .decode = false,
        .is_bucketed_prefill = true,
        .bucket_seq_len = 256,
        .snapshot_configuration_identity = UINT64_C(73),
    };
    const auto prefill_policy =
        graphSnapshotArenaReusePolicyForSignature(prefill);
    EXPECT_TRUE(prefill_policy.valid());
    EXPECT_TRUE(prefill_policy.shared());
    EXPECT_EQ(
        prefill_policy.reuse_class,
        ReuseClass::PrefillOrMTPVerifierAlternative);
    EXPECT_EQ(prefill_policy.configuration_identity, UINT64_C(73));

    ForwardGraphSignature condition = prefill;
    condition.seq_len = 1;
    condition.decode = true;
    condition.is_bucketed_prefill = false;
    condition.bucket_seq_len = 0;
    condition.execution_role = ForwardExecutionRole::MTPCondition;
    const auto condition_policy =
        graphSnapshotArenaReusePolicyForSignature(condition);
    EXPECT_EQ(
        condition_policy.reuse_class,
        ReuseClass::MTPConditionAlternative);

    ForwardGraphSignature verifier = condition;
    verifier.seq_len = 16;
    verifier.execution_role =
        ForwardExecutionRole::GroupedMTPVerifier;
    verifier.all_position_logits = true;
    verifier.all_position_logit_rows = 16;
    const auto verifier_policy =
        graphSnapshotArenaReusePolicyForSignature(verifier);
    EXPECT_EQ(
        verifier_policy.reuse_class,
        ReuseClass::PrefillOrMTPVerifierAlternative);
    EXPECT_EQ(verifier_policy, prefill_policy)
        << "Prefill publication is complete before grouped verification begins";
    EXPECT_NE(verifier_policy, condition_policy)
        << "Condition and verifier snapshots can coexist in one retained MTP parent";

    ForwardGraphSignature serial_decode = condition;
    serial_decode.execution_role =
        ForwardExecutionRole::MainInference;
    const auto serial_policy =
        graphSnapshotArenaReusePolicyForSignature(serial_decode);
    EXPECT_TRUE(serial_policy.valid());
    EXPECT_FALSE(serial_policy.shared());
    EXPECT_EQ(serial_policy.reuse_class, ReuseClass::Dedicated);
    EXPECT_EQ(serial_policy.configuration_identity, 0u);

    ForwardGraphSignature another_snapshot_selection = prefill;
    another_snapshot_selection.snapshot_configuration_identity = 74;
    EXPECT_NE(
        graphSnapshotArenaReusePolicyForSignature(
            another_snapshot_selection),
        prefill_policy)
        << "A new diagnostic topology must never inherit an older captured address namespace";
}

/**
 * @brief Completion provenance distinguishes integrated shifted prefill by type.
 *
 * This regression prevents completion consumers from rediscovering transaction
 * scope through global MTP configuration or from waiting on the retired
 * post-forward sidecar event after shifted KV population joins the main graph.
 */
TEST(Test__ForwardGraphTypes,
     ShiftedMTPPrefillBindingDeclaresTransitiveCompletionScope)
{
    ForwardInput ordinary;
    EXPECT_EQ(
        forwardCompletionScopeForInput(ordinary),
        ForwardCompletionScope::ModelForwardOnly);

    ForwardInput integrated;
    integrated.shifted_mtp_prefill.emplace();
    EXPECT_EQ(
        forwardCompletionScopeForInput(integrated),
        ForwardCompletionScope::GraphIntegratedShiftedMTPPrefill);

    ForwardInput decode_publication;
    decode_publication.mtp_main_terminal_hidden.emplace();
    EXPECT_EQ(
        forwardCompletionScopeForInput(decode_publication),
        ForwardCompletionScope::GraphIntegratedMTPTerminalHidden);

    decode_publication.shifted_mtp_prefill.emplace();
    EXPECT_EQ(
        forwardCompletionScopeForInput(decode_publication),
        ForwardCompletionScope::GraphIntegratedShiftedMTPPrefill)
        << "Shifted prefill is the complete superset transaction.";
}

/**
 * @brief A scalar MTP condition remains logical main output in row storage.
 *
 * This is the production shape used when a bounded response leaves no room for
 * speculative drafts. The next token must sample the condition graph's freshly
 * written all-position allocation, not the stale canonical prefill row.
 */
TEST(Test__ForwardLogitsPublication,
     ScalarMTPConditionOwnsAllPositionStorageAsCurrentMainLogits)
{
    const ForwardLogitsPublicationDescriptor publication{
        .execution_role = ForwardExecutionRole::MTPCondition,
        .logical_all_position_logits = false,
        .storage_surface =
            ForwardLogitsStorageSurface::AllPositionFull,
    };

    EXPECT_TRUE(publication.isMainModelOutput());
    EXPECT_TRUE(publication.supportsScalarMainConsumer());
    EXPECT_TRUE(publication.supportsMainRequestBatchConsumer())
        << "The same stable row allocation is valid for a one-request grouped condition.";
    EXPECT_FALSE(publication.isColumnParallelStorage());
}

TEST(Test__ForwardLogitsPublication,
     GroupedVerifierCannotMasqueradeAsCurrentMainLogits)
{
    const ForwardLogitsPublicationDescriptor publication{
        .execution_role = ForwardExecutionRole::GroupedMTPVerifier,
        .logical_all_position_logits = true,
        .storage_surface =
            ForwardLogitsStorageSurface::AllPositionFull,
    };

    EXPECT_FALSE(publication.isMainModelOutput());
    EXPECT_FALSE(publication.supportsScalarMainConsumer());
    EXPECT_FALSE(publication.supportsMainRequestBatchConsumer());
}

TEST(Test__ForwardLogitsPublication,
     UnknownStorageCannotReachAnyMainConsumer)
{
    const ForwardLogitsPublicationDescriptor publication{
        .execution_role = ForwardExecutionRole::MainInference,
        .logical_all_position_logits = false,
        .storage_surface = ForwardLogitsStorageSurface::Unknown,
    };

    EXPECT_FALSE(publication.supportsScalarMainConsumer());
    EXPECT_FALSE(publication.supportsMainRequestBatchConsumer());
}

TEST(Test__ForwardGraphSignature, DifferentPPFieldsNotEqual)
{
    ForwardGraphSignature a{.pp_stage_enabled = true, .pp_first_layer = 0, .pp_last_layer = 13};
    ForwardGraphSignature b{.pp_stage_enabled = true, .pp_first_layer = 14, .pp_last_layer = 27};
    EXPECT_NE(a, b);
}

TEST(Test__ForwardGraphSignature, PPEnabledVsDisabledNotEqual)
{
    ForwardGraphSignature a{.pp_stage_enabled = false};
    ForwardGraphSignature b{.pp_stage_enabled = true};
    EXPECT_NE(a, b);
}

TEST(Test__ForwardGraphSignature, DifferentMoEPlacementEpochNotEqual)
{
    ForwardGraphSignature epoch0{.seq_len = 1,
                                 .batch_size = 1,
                                 .decode = true,
                                 .moe_placement_epoch = 0};
    ForwardGraphSignature epoch1 = epoch0;
    epoch1.moe_placement_epoch = 1;
    EXPECT_NE(epoch0, epoch1);
}

TEST(Test__ForwardGraphSignature, PrefixRuntimeRehydrationHasDedicatedGraphIdentity)
{
    ForwardGraphSignature steady{
        .seq_len = 128,
        .batch_size = 1,
        .decode = false,
        .rehydrate_prefix_runtime_on_device = false};
    ForwardGraphSignature restored = steady;
    restored.rehydrate_prefix_runtime_on_device = true;

    EXPECT_NE(steady, restored);
    EXPECT_NE(ForwardGraphSignatureHash{}(steady),
              ForwardGraphSignatureHash{}(restored))
        << "A restore graph contains an extra captured collective transaction "
           "and must never alias an ordinary prefill executable.";
}

// =========================================================================
// ForwardGraphSignatureHash
// =========================================================================

TEST(Test__ForwardGraphSignatureHash, EqualSignaturesHaveSameHash)
{
    ForwardGraphSignature a{.seq_len = 1, .batch_size = 1, .decode = true};
    ForwardGraphSignature b{.seq_len = 1, .batch_size = 1, .decode = true};

    ForwardGraphSignatureHash h;
    EXPECT_EQ(h(a), h(b));
}

TEST(Test__ForwardGraphSignatureHash, DifferentSignaturesLikelyDifferentHash)
{
    ForwardGraphSignatureHash h;

    ForwardGraphSignature a{.seq_len = 1, .batch_size = 1, .decode = true};
    ForwardGraphSignature b{.seq_len = 128, .batch_size = 1, .decode = false};
    ForwardGraphSignature c{.seq_len = 1, .batch_size = 4, .decode = true};
    ForwardGraphSignature d = a;
    d.moe_placement_epoch = 1;

    // Not a hard requirement, but extremely likely for different fields
    size_t ha = h(a), hb = h(b), hc = h(c), hd = h(d);
    EXPECT_NE(ha, hb);
    EXPECT_NE(ha, hc);
    EXPECT_NE(ha, hd);
    EXPECT_NE(hb, hc);
}

TEST(Test__ForwardGraphSignatureHash, UsableAsUnorderedMapKey)
{
    std::unordered_map<ForwardGraphSignature, int, ForwardGraphSignatureHash> map;

    ForwardGraphSignature decode{.seq_len = 1, .batch_size = 1, .decode = true};
    ForwardGraphSignature prefill{.seq_len = 128, .batch_size = 1, .decode = false};

    map[decode] = 42;
    map[prefill] = 99;

    EXPECT_EQ(map[decode], 42);
    EXPECT_EQ(map[prefill], 99);
    EXPECT_EQ(map.size(), 2u);

    // Lookup with equivalent key works
    ForwardGraphSignature decode2{.seq_len = 1, .batch_size = 1, .decode = true};
    EXPECT_EQ(map[decode2], 42);
}

/**
 * @brief Preserve exact grouped-verifier geometry in replay telemetry.
 *
 * GPU replay timings are reclaimed asynchronously, so they cannot derive M
 * from mutable request state at collection time.  This regression proves the
 * graph cache receives all cache-key dimensions needed to distinguish an M=5
 * verifier from its neighboring M=2..4 graph families.
 */
TEST(Test__ForwardGraphSignature, ReplayWorkloadGeometryIsExactAndTotal)
{
    const ForwardGraphSignature signature{
        .seq_len = 5,
        .batch_size = 2,
        .device = DeviceId::cuda(0),
        .decode = true,
        .decode_has_history = true,
        .all_position_logits = true,
        .live_mtp_request_batch_condition = false,
        .all_position_logit_rows = 10,
        .mtp_verifier_outcome_graph_mode =
            MTPVerifierOutcomeGraphMode::StochasticRejection,
        .device_token_ids = reinterpret_cast<const void *>(uintptr_t{0x1000}),
        .device_position_ids = reinterpret_cast<const void *>(uintptr_t{0x2000}),
        .position_policy = ForwardPositionPolicy::ExplicitRows,
        .device_sequence_lengths = reinterpret_cast<const int32_t *>(uintptr_t{0x1000}),
        .moe_placement_epoch = 17,
    };

    const auto geometry = replayWorkloadGeometryForSignature(signature);
    ASSERT_TRUE(geometry.valid());
    EXPECT_EQ(geometry.seq_len, 5);
    EXPECT_EQ(geometry.batch_size, 2);
    EXPECT_EQ(geometry.m, 10);
    EXPECT_EQ(geometry.all_position_rows, 10);
    EXPECT_EQ(
        geometry.verifier_outcome_mode,
        static_cast<uint8_t>(MTPVerifierOutcomeGraphMode::StochasticRejection));
    EXPECT_EQ(
        geometry.position_policy,
        static_cast<uint8_t>(ForwardPositionPolicy::ExplicitRows));
    EXPECT_EQ(geometry.moe_placement_epoch, 17u);
    EXPECT_TRUE(geometry.decode);
    EXPECT_TRUE(geometry.all_position_logits);
    EXPECT_FALSE(geometry.live_mtp_request_batch_condition);

    ForwardGraphSignature overflow = signature;
    overflow.seq_len = std::numeric_limits<int>::max();
    overflow.batch_size = 2;
    EXPECT_FALSE(replayWorkloadGeometryForSignature(overflow).valid())
        << "Overflowing graph dimensions must not publish a fabricated M tag.";
}

/**
 * @brief Prove grouped verifier topology is total over M.
 *
 * The historical public-forward heuristic treated only M<=4 continuations as
 * decode. Dynamic MTP consequently changed to prefill collectives at M=5 even
 * though every verifier row remained serial-decode-equivalent. Exercise both
 * the current depth-15 range (M<=16 including the bonus row) and out-of-range
 * values so row count can never become an architectural phase boundary again.
 */
TEST(Test__ForwardExecutionPhasePolicy, GroupedVerifierDecodeTopologyIsMTotal)
{
    constexpr std::array<int, 12> kVerifierRows{
        1, 2, 3, 4, 5, 8, 15, 16, 17, 32, 1024, 16384};

    for (const int m : kVerifierRows)
    {
        const ForwardExecutionPhase phase = resolveForwardExecutionPhase({
            .role = ForwardExecutionRole::GroupedMTPVerifier,
            .seq_len = m,
            .batch_size = 1,
            .decode_max_seq_len = 4,
            .logical_position = 0,
        });
        EXPECT_EQ(phase, ForwardExecutionPhase::Decode) << "M=" << m;
    }

    EXPECT_EQ(
        resolveForwardExecutionPhase({
            .role = ForwardExecutionRole::GroupedMTPVerifier,
            .seq_len = 8,
            .batch_size = 3,
            .decode_max_seq_len = 4,
            .logical_position = 0,
        }),
        ForwardExecutionPhase::Decode)
        << "Request-batched grouped verification is also decode-equivalent.";
    EXPECT_EQ(
        resolveForwardExecutionPhase({
            .role = ForwardExecutionRole::MTPCondition,
            .seq_len = 1024,
            .batch_size = 16,
            .decode_max_seq_len = 4,
            .logical_position = 0,
        }),
        ForwardExecutionPhase::Decode)
        << "Device-resident MTP condition rows cannot select prefill topology.";
}

/**
 * @brief Preserve explicit and compatibility policy for ordinary inference.
 */
TEST(Test__ForwardExecutionPhasePolicy, MainInferenceRetainsExplicitBoundaries)
{
    EXPECT_EQ(
        resolveForwardExecutionPhase({
            .role = ForwardExecutionRole::MainInference,
            .seq_len = 5,
            .batch_size = 1,
            .decode_max_seq_len = 4,
            .logical_position = 0,
        }),
        ForwardExecutionPhase::Prefill);
    EXPECT_EQ(
        resolveForwardExecutionPhase({
            .role = ForwardExecutionRole::MainInference,
            .seq_len = 4,
            .batch_size = 1,
            .decode_max_seq_len = 4,
            .logical_position = 128,
        }),
        ForwardExecutionPhase::Decode);
    EXPECT_EQ(
        resolveForwardExecutionPhase({
            .role = ForwardExecutionRole::MainInference,
            .invocation = ForwardInvocationKind::ExplicitDecode,
            .seq_len = 1024,
            .batch_size = 1,
            .decode_max_seq_len = 4,
            .logical_position = 0,
        }),
        ForwardExecutionPhase::Decode);
    EXPECT_EQ(
        resolveForwardExecutionPhase({
            .role = ForwardExecutionRole::MainInference,
            .invocation = ForwardInvocationKind::ExplicitPrefill,
            .seq_len = 1,
            .batch_size = 1,
            .decode_max_seq_len = 4,
            .logical_position = 128,
        }),
        ForwardExecutionPhase::Prefill);
    EXPECT_EQ(
        resolveForwardExecutionPhase({
            .role = ForwardExecutionRole::MainInference,
            .invocation =
                ForwardInvocationKind::RestoredPrefixMTPDecodeBridge,
            .seq_len = 1,
            .batch_size = 1,
            .decode_max_seq_len = 4,
            .logical_position = 128,
        }),
        ForwardExecutionPhase::Decode)
        << "A restored-prefix MTP bridge must use serial-decode math.";
}

// =========================================================================
// GraphBuildResult
// =========================================================================

TEST(Test__GraphBuildResult, DefaultConstructedFails)
{
    GraphBuildResult result;
    EXPECT_FALSE(result.success());
    EXPECT_TRUE(result.failed());
    EXPECT_FALSE(static_cast<bool>(result));
}

TEST(Test__GraphBuildResult, SuccessConstruction)
{
    ComputeGraph graph;
    ForwardOutput output{};
    GraphBuildResult result(std::move(graph), output);

    EXPECT_TRUE(result.success());
    EXPECT_FALSE(result.failed());
    EXPECT_TRUE(static_cast<bool>(result));
}

TEST(Test__GraphBuildResult, ErrorConstruction)
{
    GraphBuildResult result("something went wrong");

    EXPECT_FALSE(result.success());
    EXPECT_TRUE(result.failed());
    EXPECT_EQ(result.error(), "something went wrong");
}

TEST(Test__GraphBuildResult, TakeGraphMovesOwnership)
{
    ComputeGraph graph;
    ForwardOutput output{};
    GraphBuildResult result(std::move(graph), output);

    auto taken = result.takeGraph();
    // After takeGraph(), the original graph is moved-from
    // We can't assert much about the moved-from state, but the taken graph is valid
    (void)taken;
}

// =========================================================================
// GraphCacheConfig
// =========================================================================

TEST(Test__GraphCacheConfig, Defaults)
{
    GraphCacheConfig config;
    EXPECT_TRUE(config.enabled);
    EXPECT_EQ(config.decode_seq_len, 4);
    EXPECT_TRUE(config.cache_attention);
    EXPECT_TRUE(config.cache_ffn);
}

// =========================================================================
// ForwardGraphCache
// =========================================================================

TEST(Test__ForwardGraphCache, DefaultState)
{
    ForwardGraphCache cache;
    EXPECT_FALSE(cache.valid);
    EXPECT_EQ(cache.graph, nullptr);
    EXPECT_TRUE(cache.token_ids.empty());
    EXPECT_TRUE(cache.position_ids.empty());
    EXPECT_TRUE(cache.collective_nodes.empty());
    EXPECT_FALSE(cache.dynamic_param_stages_cached);
    EXPECT_FALSE(cache.gpu_stream_applied);
    EXPECT_FALSE(cache.phase3_active);
    EXPECT_EQ(cache.gpu_stream, nullptr);
    EXPECT_EQ(cache.gpu_ctx, nullptr);
    EXPECT_EQ(cache.gpu_graph_update_failures, 0);
    EXPECT_TRUE(cache.snapshot_manifest.stage_copies.empty());
    EXPECT_TRUE(cache.snapshot_manifest.outputless_stages.empty());
}

/**
 * @brief Graph snapshot manifests must be isolated by forward-cache identity.
 *
 * Grouped verifier and serial decode graphs deliberately reuse stage names such
 * as `embedding`. A process-wide stage-name map lets warming one geometry
 * replace the immutable descriptor consumed by another geometry's capture.
 * Each GraphSegmentCache must therefore own an independent manifest.
 */
TEST(Test__ForwardGraphCache, SnapshotManifestsAreOwnedPerGraphGeometry)
{
    ForwardGraphCache grouped;
    ForwardGraphCache serial;

    grouped.segment_cache.snapshot_manifest.outputless_stages.insert("embedding");

    EXPECT_TRUE(
        grouped.segment_cache.snapshot_manifest.outputless_stages.contains(
            "embedding"));
    EXPECT_FALSE(
        serial.segment_cache.snapshot_manifest.outputless_stages.contains(
            "embedding"));

    serial.segment_cache.snapshot_manifest.outputless_stages.insert("lm_head");
    grouped.invalidate();

    EXPECT_TRUE(grouped.segment_cache.snapshot_manifest.outputless_stages.empty());
    EXPECT_TRUE(
        serial.segment_cache.snapshot_manifest.outputless_stages.contains(
            "lm_head"))
        << "invalidating one graph must not mutate another graph's manifest";
}

/**
 * @brief Decode replay provenance must name the graph's execution stream.
 *
 * Replay-state maintenance can temporarily bind stages to another stream.
 * That generic binding is not evidence that the stream produced logits. This
 * regression reproduces the stale grouped-verifier host observation race by
 * giving every stream role a distinct sentinel and requiring replay to select
 * the typed segment-capture owner.
 */
TEST(Test__ForwardGraphCache, DecodeReplayOutputProducerIgnoresGenericAppliedStream)
{
    ForwardGraphCache cache;
    int replay_stream = 0;
    int applied_stream = 0;
    int worker_stream = 0;

    cache.segment_cache.capture_stream = &replay_stream;
    cache.applied_stream = &applied_stream;
    cache.gpu_stream = &worker_stream;

    EXPECT_EQ(cache.decodeOutputProducerStream(
                  ForwardGraphCache::DecodeLaunchPath::CapturedReplay),
              &replay_stream);
    EXPECT_EQ(cache.decodeOutputProducerStream(
                  ForwardGraphCache::DecodeLaunchPath::Direct),
              &applied_stream);

    // The sentinel is not an owned GPU stream; do not present it to the
    // GraphSegmentCache lifecycle destructor as a live backend resource.
    cache.segment_cache.capture_stream = nullptr;
}

TEST(Test__ForwardGraphCache, InvalidateResetsAllFields)
{
    ForwardGraphCache cache;

    // Set various fields to non-default values
    cache.graph = std::make_unique<ComputeGraph>();
    cache.valid = true;
    cache.token_ids = {1, 2, 3};
    cache.position_ids = {0, 1, 2};
    cache.collective_nodes = {"allreduce_0", "allreduce_1"};
    cache.dynamic_param_stages_cached = true;
    cache.gpu_stream_applied = true;
    cache.phase3_active = true;
    cache.gpu_stream = reinterpret_cast<void *>(0xDEAD);
    cache.gpu_graph_update_failures = 3;

    cache.invalidate();

    EXPECT_FALSE(cache.valid);
    EXPECT_EQ(cache.graph, nullptr);
    EXPECT_TRUE(cache.token_ids.empty());
    EXPECT_TRUE(cache.position_ids.empty());
    EXPECT_TRUE(cache.collective_nodes.empty());
    EXPECT_FALSE(cache.dynamic_param_stages_cached);
    EXPECT_FALSE(cache.gpu_stream_applied);
    EXPECT_FALSE(cache.phase3_active);
    EXPECT_EQ(cache.gpu_stream, nullptr);
    EXPECT_EQ(cache.gpu_graph_update_failures, 0);
}

TEST(Test__ForwardGraphCache, InvalidateIdempotent)
{
    ForwardGraphCache cache;
    cache.valid = true;
    cache.token_ids = {1};

    cache.invalidate();
    cache.invalidate(); // Should be safe to call twice

    EXPECT_FALSE(cache.valid);
    EXPECT_TRUE(cache.token_ids.empty());
}

/**
 * @brief Verify replay-time host positions are owned by the current forward input.
 *
 * Bucketed prefill graph replay can reuse the same captured shape for a later
 * prompt suffix chunk.  The cache therefore must not prefer graph-build
 * position rows over fresh replay rows, because RoPE would rotate K with the
 * previous chunk's absolute positions.
 */
TEST(Test__ForwardGraphCache, ReplayHostPositionIdsPreferCurrentInputOverCacheStorage)
{
    ForwardGraphCache cache;
    cache.position_ids = {0, 1, 2, 3};

    const std::vector<int> suffix_positions = {256, 257, 258, 259};
    ForwardInput input;
    input.position_ids = suffix_positions.data();
    input.seq_len = static_cast<int>(suffix_positions.size());

    const int *selected = selectForwardReplayHostPositionIds(cache, input);

    ASSERT_EQ(selected, suffix_positions.data());
    EXPECT_EQ(std::vector<int>(selected, selected + suffix_positions.size()),
              suffix_positions);
}

/**
 * @brief Verify cache-owned host positions are only a no-input compatibility fallback.
 */
TEST(Test__ForwardGraphCache, ReplayHostPositionIdsFallbackToCacheWhenInputHasNoRows)
{
    ForwardGraphCache cache;
    cache.position_ids = {7, 8, 9};

    ForwardInput input;
    input.seq_len = static_cast<int>(cache.position_ids.size());

    const int *selected = selectForwardReplayHostPositionIds(cache, input);

    ASSERT_EQ(selected, cache.position_ids.data());
    EXPECT_EQ(std::vector<int>(selected, selected + cache.position_ids.size()),
              cache.position_ids);
}

/**
 * @brief Verify device-resident replay positions remain the single source of truth.
 */
TEST(Test__ForwardGraphCache, ReplayHostPositionIdsDoNotMaskDeviceResidentRows)
{
    ForwardGraphCache cache;
    cache.position_ids = {0, 1, 2};

    const std::vector<int> host_shadow = {512, 513, 514};
    ForwardInput input;
    input.position_ids = host_shadow.data();
    input.position_ids_device = reinterpret_cast<const void *>(0xCAFE);
    input.seq_len = static_cast<int>(host_shadow.size());

    EXPECT_EQ(selectForwardReplayHostPositionIds(cache, input), nullptr);
}

/**
 * @brief Explicit position tables own every flattened request row.
 */
TEST(Test__ForwardGraphCache, PositionRowCountIncludesBatchDimension)
{
    ForwardInput input;
    input.batch_size = 2;
    input.seq_len = 16;

    EXPECT_EQ(forwardPositionRowCount(input), 32);
}

/**
 * @brief Invalid position geometry cannot wrap into a small RoPE launch.
 */
TEST(Test__ForwardGraphCache, PositionRowCountRejectsInvalidAndOverflowingGeometry)
{
    ForwardInput input;
    input.batch_size = 0;
    input.seq_len = 16;
    EXPECT_EQ(forwardPositionRowCount(input), 0);

    input.batch_size = 2;
    input.seq_len = std::numeric_limits<int>::max();
    EXPECT_EQ(forwardPositionRowCount(input), 0);
}

TEST(Test__DeviceGraphExecutor, CapturedTerminalStatePublishesCapturedStages)
{
    DeviceGraphExecutor executor;
    ComputeGraph graph;
    auto stage = std::make_unique<FakeCapturedStateStage>(
        DeviceId::cpu(),
        /*has_capture=*/true);
    auto *stage_ptr = stage.get();
    graph.addNode("captured", std::move(stage), DeviceId::cpu());

    int stream_token = 0;
    void *stream = &stream_token;
    ASSERT_TRUE(executor.publishCapturedTerminalStateAfterGraphExecution(
        graph,
        /*terminal_row=*/7,
        stream,
        "unit"));

    EXPECT_EQ(stage_ptr->restore_calls_, 1);
    EXPECT_EQ(stage_ptr->last_row_, 7);
    EXPECT_EQ(stage_ptr->last_stream_, stream);
}

/**
 * @brief Capacity metadata must not turn an active scalar request into a batch.
 *
 * Request-batch-capable runners retain graph-stable device metadata at their
 * configured capacity. During a scalar oracle prefill that allocation remains
 * present, while the active request count is one. Publication must therefore
 * restore the scalar terminal row and ignore the inactive capacity entries.
 */
TEST(Test__DeviceGraphExecutor, ScalarPublicationIgnoresCapacitySizedDeviceLengths)
{
    DeviceGraphExecutor executor;
    ComputeGraph graph;
    auto stage = std::make_unique<FakeCapturedStateStage>(
        DeviceId::cpu(),
        /*has_capture=*/true);
    auto *stage_ptr = stage.get();
    graph.addNode("captured", std::move(stage), DeviceId::cpu());

    const int capacity_lengths[2] = {8, 0};
    ASSERT_TRUE(executor.publishCapturedTerminalStateAfterGraphExecution(
        graph,
        /*terminal_row=*/7,
        /*producer_stream_override=*/nullptr,
        "scalar_with_batch_capacity",
        capacity_lengths,
        /*request_count=*/1,
        /*request_row_width=*/8));

    EXPECT_EQ(stage_ptr->restore_calls_, 1);
    EXPECT_EQ(stage_ptr->last_row_, 7);
}

/**
 * @brief A true request batch cannot silently use scalar publication.
 */
TEST(Test__DeviceGraphExecutor, RequestBatchRequiresHostOrDeviceLengths)
{
    DeviceGraphExecutor executor;
    ComputeGraph graph;
    graph.addNode(
        "captured",
        std::make_unique<FakeCapturedStateStage>(
            DeviceId::cpu(),
            /*has_capture=*/true),
        DeviceId::cpu());

    EXPECT_FALSE(executor.publishCapturedTerminalStateAfterGraphExecution(
        graph,
        /*terminal_row=*/7,
        /*producer_stream_override=*/nullptr,
        "missing_request_lengths",
        /*device_request_seq_lens=*/nullptr,
        /*request_count=*/2,
        /*request_row_width=*/8));
}

/**
 * @brief CPU request batches publish one real terminal row per request.
 *
 * CPU grouped recurrence kernels own their request-length metadata on the
 * host. The executor must translate each real length into the flattened padded
 * row domain and invoke the grouped publication primitive exactly once. This
 * protects CPU request batching from accidentally inheriting the GPU-only
 * device-length contract or publishing the scalar request-zero tail.
 */
TEST(Test__DeviceGraphExecutor, CPURequestBatchPublishesHostOwnedTerminalRows)
{
    DeviceGraphExecutor executor;
    ComputeGraph graph;
    auto stage = std::make_unique<FakeCapturedStateStage>(
        DeviceId::cpu(),
        /*has_capture=*/true);
    auto *stage_ptr = stage.get();
    graph.addNode("captured", std::move(stage), DeviceId::cpu());

    const std::vector<int> real_lengths{8, 5};
    ASSERT_TRUE(executor.publishCapturedTerminalStateAfterGraphExecution(
        graph,
        /*terminal_row=*/7,
        /*producer_stream_override=*/nullptr,
        "cpu_request_batch",
        /*device_request_seq_lens=*/nullptr,
        /*request_count=*/2,
        /*request_row_width=*/8,
        &real_lengths));

    EXPECT_EQ(stage_ptr->restore_calls_, 0);
    EXPECT_EQ(stage_ptr->restore_rows_calls_, 1);
    EXPECT_EQ(stage_ptr->last_rows_, (std::vector<int>{7, 12}));
    EXPECT_EQ(stage_ptr->last_stream_, nullptr);
}

/**
 * @brief GPU publication is governed only by resident request metadata.
 *
 * Serving may retain a host shadow for logging, but that shadow is not part of
 * the GPU execution transaction and may lag resident metadata. The executor
 * must neither validate nor dereference it while a GPU stage publishes from
 * the graph-stable device length vector.
 */
TEST(Test__DeviceGraphExecutor, GPURequestBatchIgnoresHostLengthShadow)
{
    DeviceGraphExecutor executor;
    ComputeGraph graph;
    auto stage = std::make_unique<FakeCapturedStateStage>(
        DeviceId::cuda(0),
        /*has_capture=*/true);
    auto *stage_ptr = stage.get();
    graph.addNode("captured", std::move(stage), DeviceId::cuda(0));

    const int resident_lengths[2] = {8, 5};
    const std::vector<int> intentionally_stale_host_shadow{0};
    int stream_token = 0;
    void *stream = &stream_token;
    ASSERT_TRUE(executor.publishCapturedTerminalStateAfterGraphExecution(
        graph,
        /*terminal_row=*/7,
        stream,
        "gpu_request_batch",
        resident_lengths,
        /*request_count=*/2,
        /*request_row_width=*/8,
        &intentionally_stale_host_shadow));

    EXPECT_EQ(stage_ptr->restore_calls_, 0);
    EXPECT_EQ(stage_ptr->restore_rows_calls_, 0);
    EXPECT_EQ(stage_ptr->restore_device_rows_calls_, 1);
    EXPECT_EQ(stage_ptr->last_device_lengths_, resident_lengths);
    EXPECT_EQ(stage_ptr->last_request_count_, 2);
    EXPECT_EQ(stage_ptr->last_request_row_width_, 8);
    EXPECT_EQ(stage_ptr->last_stream_, stream);
}

TEST(Test__DeviceGraphExecutor, CapturedTerminalStateRequiresExplicitGPUStream)
{
    DeviceGraphExecutor executor;
    ComputeGraph graph;
    auto stage = std::make_unique<FakeCapturedStateStage>(
        DeviceId::cuda(0),
        /*has_capture=*/true);
    graph.addNode("captured", std::move(stage), DeviceId::cuda(0));

    EXPECT_THROW(
        (void)executor.publishCapturedTerminalStateAfterGraphExecution(
            graph,
            /*terminal_row=*/3,
            nullptr,
            "unit"),
        std::logic_error);
}

TEST(Test__DeviceGraphExecutor, CapturedTerminalStateFailsWhenRequiredCaptureMissing)
{
    DeviceGraphExecutor executor;
    ComputeGraph graph;
    auto stage = std::make_unique<FakeCapturedStateStage>(
        DeviceId::cpu(),
        /*has_capture=*/false,
        /*requires_capture=*/true);
    graph.addNode("missing_capture", std::move(stage), DeviceId::cpu());

    EXPECT_FALSE(executor.publishCapturedTerminalStateAfterGraphExecution(
        graph,
        /*terminal_row=*/0,
        nullptr,
        "unit"));
}

TEST(Test__GraphSegmentCache, ResetCanPreserveCaptureStream)
{
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    void *stream = cache.capture_stream;

    cache.initialized = true;
    cache.needs_capture = true;
    cache.decode_step = 17;

    cache.reset(DeviceGraphExecutor::GraphSegmentCache::StreamResetPolicy::Preserve);

    EXPECT_FALSE(cache.initialized);
    EXPECT_FALSE(cache.needs_capture);
    EXPECT_EQ(cache.decode_step, 0u);
    EXPECT_EQ(cache.capture_stream, stream);
}

/**
 * @brief First-use snapshot identity must not fence request work on its stream.
 *
 * A device-owned transaction can leave valid pre-capture publication queued
 * until its retained executable launches.  Merely assigning the executor's
 * initial snapshot generation owns no stale graph resource and therefore must
 * not record or synchronously observe a completion event.
 */
TEST(Test__GraphSegmentCache,
     PristineSnapshotIdentityAdoptionDoesNotFenceCaptureStream)
{
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));

    ASSERT_TRUE(cache.adoptSnapshotConfigurationEpochIfPristine(7));

    EXPECT_EQ(cache.snapshot_configuration_epoch, 7u);
    EXPECT_EQ(gpu_ctx.events_created_, 0);
    EXPECT_EQ(gpu_ctx.events_recorded_, 0);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);

    cache.initialized = true;
    EXPECT_FALSE(cache.adoptSnapshotConfigurationEpochIfPristine(8));
    EXPECT_EQ(cache.snapshot_configuration_epoch, 7u);
}

/**
 * @brief Prove a latency-critical host boundary actively progresses one event.
 *
 * The transaction follower observes its captured D2H publication without a
 * backend blocking-wait wake-up. This remains an exact terminal event fence
 * and must not degrade into a stream or device synchronization.
 */
TEST(Test__GraphSegmentCache,
     ActiveHostFenceQueriesExactEventWithoutBlockingSynchronization)
{
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.bindBorrowedCaptureStream(
        &gpu_ctx,
        gpu_ctx.defaultStream(),
        DeviceId::rocm(0)));

    cache.waitForCaptureStreamFence(
        DeviceGraphExecutor::GraphSegmentCache::HostFenceWaitPolicy::
            ActiveProgress);

    EXPECT_EQ(gpu_ctx.events_created_, 1);
    EXPECT_EQ(gpu_ctx.events_recorded_, 1);
    EXPECT_EQ(gpu_ctx.event_query_calls_, 1);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);
}

/**
 * @brief A deferred follower observes the event recorded at graph submission.
 *
 * Recording the event from the later waiter can accidentally include unrelated
 * maintenance work queued on the same participant stream. The dedicated
 * terminal ticket proves that observation performs only an event query and
 * that the cache serializes successive retained transactions.
 */
TEST(Test__GraphSegmentCache,
     PublishedTerminalIsObservedWithoutRerecordingSharedStream)
{
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.bindBorrowedCaptureStream(
        &gpu_ctx,
        gpu_ctx.defaultStream(),
        DeviceId::rocm(0)));
    ASSERT_TRUE(cache.prepareCaptureStreamTerminal(&gpu_ctx));
    ASSERT_EQ(gpu_ctx.events_created_, 1);

    const auto first = cache.publishCaptureStreamTerminal();
    ASSERT_TRUE(first.valid());
    EXPECT_EQ(first.generation, 1u);
    EXPECT_EQ(gpu_ctx.events_recorded_, 1);

    cache.waitForPublishedCaptureStreamTerminal(
        first,
        DeviceGraphExecutor::GraphSegmentCache::HostFenceWaitPolicy::
            ActiveProgress);
    EXPECT_EQ(gpu_ctx.events_recorded_, 1)
        << "Terminal observation must not move the event to later stream work";
    EXPECT_EQ(gpu_ctx.event_query_calls_, 1);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 0);

    const auto second = cache.publishCaptureStreamTerminal();
    ASSERT_TRUE(second.valid());
    EXPECT_EQ(second.generation, 2u);
    EXPECT_EQ(gpu_ctx.events_recorded_, 2);
    cache.waitForPublishedCaptureStreamTerminal(
        second,
        DeviceGraphExecutor::GraphSegmentCache::HostFenceWaitPolicy::
            ActiveProgress);
    EXPECT_EQ(gpu_ctx.events_recorded_, 2);
    EXPECT_EQ(gpu_ctx.event_query_calls_, 2);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);
}

/**
 * @brief Prove the worker-to-capture transition is a GPU event edge.
 *
 * This is the lifecycle edge that protects the first graph capture from reading
 * stale KV/GDN state. It must never regress to a host wait or a full-device
 * synchronization, both of which distort LocalTP collective ordering.
 */
TEST(Test__GraphSegmentCache, CaptureStreamHandoffUsesEventWithoutDeviceSync)
{
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));

    ASSERT_TRUE(cache.orderCaptureStreamAfter(
        &gpu_ctx,
        gpu_ctx.defaultStream()));

    EXPECT_EQ(gpu_ctx.events_created_, 1);
    EXPECT_EQ(gpu_ctx.events_recorded_, 1);
    EXPECT_EQ(gpu_ctx.events_waited_, 1);
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
}

/**
 * @brief Exercise transaction-zero capture with a LocalTP-style hook.
 *
 * The first cached-decode invocation must queue the event handoff, invoke one
 * deterministic capture-entry/exit pair, prepare every launch, record model
 * arithmetic once, and launch the resulting executable. Actual LocalTP wires
 * this hook to its rank rendezvous.
 */
TEST(Test__GraphSegmentCache, FirstCaptureInvokesBoundaryAfterEventHandoff)
{
    ComputeGraph graph;
    auto *stage = addFakeGraphLaunchPrepStage(
        graph,
        "collective_graph_stage",
        DeviceId::cuda(0),
        GraphLaunchPreparationPolicy::CaptureOnly,
        /*capture_requires_preparation=*/true);

    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    // The cache retires borrowed stream/event resources before its owner dies.
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "main_decode";
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0),
        ComputeBackendType::GPU_CUDA);

    std::vector<std::pair<std::string, void *>> observed_boundaries;
    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx,
        nullptr,
        /*collectives_graph_capturable=*/true,
        /*force_recapture=*/false,
        /*defer_final_sync=*/false,
        [&](const std::string &boundary_name, void *capture_stream)
        {
            observed_boundaries.emplace_back(boundary_name, capture_stream);
            return true;
        }));

    ASSERT_EQ(observed_boundaries.size(), 2u)
        << "Atomic first use requires one capture-begin/capture-end rendezvous pair.";
    EXPECT_NE(observed_boundaries[0].first.find("capture_begin"), std::string::npos);
    EXPECT_NE(observed_boundaries[0].first.find("context=main_decode"), std::string::npos);
    EXPECT_EQ(observed_boundaries[0].second, cache.capture_stream);
    EXPECT_NE(observed_boundaries[1].first.find("capture_end"), std::string::npos);
    EXPECT_EQ(observed_boundaries[1].second, cache.capture_stream);
    EXPECT_EQ(stage->prepare_calls_, 1);
    EXPECT_EQ(stage->execute_calls_, 1)
        << "Transaction zero must record model arithmetic exactly once.";
    EXPECT_TRUE(stage->executed_after_prepare_);
    EXPECT_GE(gpu_ctx.events_recorded_, 1);
    EXPECT_GE(gpu_ctx.events_waited_, 1);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 0)
        << "Transaction-zero capture must not rendezvous with the host.";
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_TRUE(cache.initialized);
    EXPECT_FALSE(cache.needs_capture);
}

/**
 * @brief A diagnostic filter must not invalidate an unrelated helper graph.
 *
 * The forward parity filter is executor-wide, while MTP/publication helpers
 * own independent native graph caches. Once launch preparation has frozen this
 * helper's tensor descriptor, a filter that rejects the output is provably the
 * same lean topology and must replay the existing executable.
 */
TEST(Test__GraphSegmentCache,
     UnselectedSnapshotOutputKeepsPreparedHelperExecutable)
{
    FP32Tensor output(std::vector<size_t>{1});
    ComputeGraph graph;
    auto stage = std::make_unique<FakeSnapshotOutputStage>(
        DeviceId::cuda(0), &output);
    auto *const stage_ptr = stage.get();
    graph.addNode(
        "diagnostically_unrelated_helper",
        std::move(stage),
        DeviceId::cuda(0));

    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    // The cache retires borrowed stream/event resources before its owner dies.
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "diagnostically_unrelated_helper";
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    DeviceGraphExecutor::DecodeCapturePolicy policy;
    policy.allow_cached_graph_replay = true;

    const auto submit = [&]
    {
        return executor.executeDecodeWithCapturePolicy(
            graph,
            &ctx,
            &cache,
            gpu_ctx.defaultStream(),
            &gpu_ctx,
            /*collective_nodes=*/nullptr,
            policy);
    };

    ASSERT_TRUE(submit());
    ASSERT_EQ(gpu_ctx.created_graph_captures_.size(), 1u);
    auto *const captured = gpu_ctx.created_graph_captures_.front();
    ASSERT_NE(captured, nullptr);
    EXPECT_EQ(stage_ptr->execute_calls_, 1);
    EXPECT_EQ(captured->instantiate_calls_, 1);
    EXPECT_EQ(captured->launch_calls_, 1);
    EXPECT_EQ(cache.snapshot_configuration_epoch, 1u);

    size_t snapshot_callback_calls = 0u;
    executor.setSnapshotCallback(
        [&](const std::string &, const StageDumpInfo &)
        {
            ++snapshot_callback_calls;
        });
    executor.setSnapshotStageFilter(
        [](const std::string &, const StageDumpInfo &)
        {
            return false;
        });
    executor.setSnapshotConfigurationIdentity(9u);

    graph.reset();
    ASSERT_TRUE(submit());
    EXPECT_EQ(gpu_ctx.created_graph_captures_.size(), 1u)
        << "An unrelated diagnostic policy must not instantiate a second helper graph";
    EXPECT_EQ(captured->instantiate_calls_, 1);
    EXPECT_EQ(captured->launch_calls_, 2);
    EXPECT_EQ(stage_ptr->execute_calls_, 1)
        << "Steady replay must not execute the stage eagerly";
    EXPECT_EQ(snapshot_callback_calls, 0u);
    EXPECT_EQ(cache.snapshot_configuration_epoch, 1u);
    EXPECT_EQ(
        cache.snapshot_selection_identity.source_configuration_identity,
        9u);
    EXPECT_EQ(
        cache.snapshot_selection_identity.effective_configuration_identity,
        1u);
    EXPECT_TRUE(cache.snapshot_manifest.storageBound());
    EXPECT_TRUE(cache.snapshot_manifest.stage_copies.empty());
    EXPECT_TRUE(cache.snapshot_manifest.outputless_stages.empty());
    EXPECT_EQ(
        cache.snapshot_manifest.filtered_stages,
        std::unordered_set<std::string>{
            "diagnostically_unrelated_helper"});
}

/**
 * @brief Prove retained-parent capture never submits a source child graph.
 *
 * Three independently captured units model dense/packet/expert boundaries. The
 * topology composer receives graph-only templates, builds one parent, and the
 * cache launches only that parent for transaction zero and steady replay. This
 * locks out the old host-segment behavior without requiring a GPU in unit tests.
 */
TEST(Test__GraphSegmentCache,
     RetainedParentOwnsTransactionZeroAndSteadyReplay)
{
    for (const auto policy : {
             DeviceGraphExecutor::GraphReplayPlanPolicy::RequireRetainedParentComposition,
             DeviceGraphExecutor::GraphReplayPlanPolicy::RequireCloneableParentComposition})
    {
    SCOPED_TRACE(static_cast<int>(policy));
    ComputeGraph graph;
    addFakeSegmentStage(
        graph,
        "dense_prefix",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::GEMM,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/true,
        nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph,
        "packet_body",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::COPY,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/true,
        nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph,
        "dense_suffix",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::GEMM,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        nullptr,
        DeviceId::cuda(0));
    graph.addDependency("packet_body", "dense_prefix");
    graph.addDependency("dense_suffix", "packet_body");

    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    // The cache retires borrowed stream/event resources before its owner dies.
    FakeReplayGPUContext gpu_ctx(
        /*device_ordinal=*/0,
        /*asynchronous_submission=*/false,
        /*create_graph_only_captures=*/true);
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "retained_parent_unit";
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    size_t composer_calls = 0u;
    const DeviceGraphExecutor::RetainedParentCompositionHook composer =
        [&](IGPUGraphCapture &destination,
            const ComputeGraph &source_graph,
            std::span<const DeviceGraphExecutor::GraphSegmentCache::
                                RetainedCaptureUnitTemplateView> units)
        {
            ++composer_calls;
            EXPECT_EQ(&source_graph, &graph);
            EXPECT_EQ(units.size(), 3u);
            for (const auto &unit : units)
            {
                EXPECT_NE(unit.capture, nullptr);
                EXPECT_FALSE(unit.capture->hasExecutable());
                EXPECT_EQ(unit.captured_node_count, 1u);
                EXPECT_EQ(unit.stream, cache.capture_stream);
            }
            auto *fake_parent =
                dynamic_cast<FakeReplayGraphCapture *>(&destination);
            EXPECT_NE(fake_parent, nullptr);
            if (!fake_parent)
                return false;
            fake_parent->markGraphBuilt();
            return true;
        };

    std::vector<DeviceGraphExecutor::GraphExecutableLaunchPhase> phases;
    const DeviceGraphExecutor::GraphLaunchDependencyHook launch_dependency =
        [&](DeviceGraphExecutor::GraphExecutableLaunchPhase phase,
            void *stream)
        {
            EXPECT_EQ(stream, cache.capture_stream);
            phases.push_back(phase);
            return true;
        };

    const auto submit = [&]
    {
        return executor.executeWithCachedGraphReplay(
            graph,
            &ctx,
            cache,
            gpu_ctx.defaultStream(),
            &gpu_ctx,
            /*collective_nodes=*/nullptr,
            /*collectives_graph_capturable=*/false,
            /*force_recapture=*/false,
            /*defer_final_sync=*/true,
            /*capture_boundary=*/{},
            policy,
            launch_dependency,
            std::span<const BufferId>{},
            composer);
    };

    ASSERT_TRUE(submit());
    const bool independent_sources = policy ==
        DeviceGraphExecutor::GraphReplayPlanPolicy::RequireCloneableParentComposition;
    ASSERT_EQ(gpu_ctx.created_graph_captures_.size(), independent_sources ? 4u : 1u);
    auto *const parent = gpu_ctx.created_graph_captures_.front();
    ASSERT_EQ(parent->created_fragments_.size(), independent_sources ? 0u : 3u);
    for (size_t child = 0u; child < 3u; ++child)
    {
        auto *const source = dynamic_cast<FakeReplayGraphCapture *>(
            cache.segments[child].capture.get());
        ASSERT_NE(source, nullptr);
        EXPECT_EQ(source->instantiate_calls_, 0);
        EXPECT_EQ(source->launch_calls_, 0);
        EXPECT_FALSE(source->hasExecutable());
    }
    ASSERT_NE(parent, nullptr);
    EXPECT_EQ(parent->instantiate_calls_, 1);
    EXPECT_EQ(parent->launch_calls_, 1);
    EXPECT_TRUE(cache.retained_composed_parent_replay.valid());
    EXPECT_EQ(
        cache.graph_replay_plan_policy,
        policy);

    graph.reset();
    ASSERT_TRUE(submit());
    EXPECT_EQ(composer_calls, 1u);
    EXPECT_EQ(parent->instantiate_calls_, 1);
    EXPECT_EQ(parent->launch_calls_, 2);
    for (size_t child = 0u; child < 3u; ++child)
        EXPECT_EQ(static_cast<FakeReplayGraphCapture *>(
            cache.segments[child].capture.get())->launch_calls_, 0);
    ASSERT_EQ(phases.size(), 2u);
    EXPECT_EQ(
        phases[0],
        DeviceGraphExecutor::GraphExecutableLaunchPhase::InitialTransaction);
    EXPECT_EQ(
        phases[1],
        DeviceGraphExecutor::GraphExecutableLaunchPhase::SteadyReplay);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);
    }
}

/**
 * @brief Setup can materialize a follower parent without executing inference.
 *
 * A heterogeneous follower must finish native capture and instantiation before
 * the continuation authority publishes its first authenticated ticket. This
 * regression proves setup owns no launch, while the first ordinary invocation
 * submits the already-instantiated parent as transaction zero and the next
 * invocation is steady replay. No source child is ever submitted.
 */
TEST(Test__GraphSegmentCache,
     RetainedParentSetupMaterializationDefersTransactionZeroLaunch)
{
    ComputeGraph graph;
    addFakeSegmentStage(
        graph,
        "dense_prefix",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::GEMM,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/true,
        nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph,
        "packet_body",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::COPY,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/true,
        nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph,
        "dense_suffix",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::GEMM,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        nullptr,
        DeviceId::cuda(0));
    graph.addDependency("packet_body", "dense_prefix");
    graph.addDependency("dense_suffix", "packet_body");

    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    size_t snapshot_callback_calls = 0u;
    executor.setSnapshotCallback(
        [&](const std::string &, const StageDumpInfo &)
        {
            ++snapshot_callback_calls;
        });
    // The cache retires borrowed stream/event resources before its owner dies.
    FakeReplayGPUContext gpu_ctx(
        /*device_ordinal=*/0,
        /*asynchronous_submission=*/false,
        /*create_graph_only_captures=*/true);
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "retained_parent_setup_materialization_unit";
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    size_t composer_calls = 0u;
    const DeviceGraphExecutor::RetainedParentCompositionHook composer =
        [&](IGPUGraphCapture &destination,
            const ComputeGraph &source_graph,
            std::span<const DeviceGraphExecutor::GraphSegmentCache::
                                RetainedCaptureUnitTemplateView> units)
        {
            ++composer_calls;
            EXPECT_EQ(&source_graph, &graph);
            EXPECT_EQ(units.size(), 3u);
            for (const auto &unit : units)
            {
                EXPECT_NE(unit.capture, nullptr);
                EXPECT_FALSE(unit.capture->hasExecutable());
                EXPECT_EQ(unit.captured_node_count, 1u);
                EXPECT_EQ(unit.stream, cache.capture_stream);
            }
            auto *fake_parent =
                dynamic_cast<FakeReplayGraphCapture *>(&destination);
            EXPECT_NE(fake_parent, nullptr);
            if (!fake_parent)
                return false;
            fake_parent->markGraphBuilt();
            return true;
        };

    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx,
        /*collective_nodes=*/nullptr,
        /*collectives_graph_capturable=*/false,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true,
        /*capture_boundary=*/{},
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            RequireRetainedParentComposition,
        /*launch_dependency=*/{},
        std::span<const BufferId>{},
        composer,
        DeviceGraphExecutor::GraphInitialSubmissionPolicy::
            MaterializeWithoutLaunch));

    ASSERT_EQ(gpu_ctx.created_graph_captures_.size(), 1u);
    auto *const parent = gpu_ctx.created_graph_captures_.front();
    ASSERT_EQ(parent->created_fragments_.size(), 3u);
    ASSERT_NE(parent, nullptr);
    EXPECT_EQ(composer_calls, 1u);
    EXPECT_EQ(parent->instantiate_calls_, 1);
    EXPECT_EQ(parent->launch_calls_, 0)
        << "Setup must not consume a follower transaction.";
    EXPECT_EQ(snapshot_callback_calls, 0u)
        << "Setup may seal diagnostic D2D nodes but must not publish values.";
    EXPECT_EQ(cache.snapshot_manifest.outputless_stages.size(), 3u)
        << "The setup executable must retain the final snapshot topology.";
    EXPECT_TRUE(cache.initialized);
    EXPECT_FALSE(cache.needs_capture);
    EXPECT_EQ(cache.decode_step, 0u);
    EXPECT_EQ(
        cache.executable_submission_state,
        DeviceGraphExecutor::GraphSegmentCache::ExecutableSubmissionState::
            MaterializedUnlaunched);
    for (size_t child = 0u; child < 3u; ++child)
        EXPECT_EQ(parent->created_fragments_[child]->launch_calls_, 0);

    std::vector<DeviceGraphExecutor::GraphExecutableLaunchPhase> phases;
    const DeviceGraphExecutor::GraphLaunchDependencyHook launch_dependency =
        [&](DeviceGraphExecutor::GraphExecutableLaunchPhase phase,
            void *stream)
        {
            EXPECT_EQ(stream, cache.capture_stream);
            phases.push_back(phase);
            return true;
        };
    const auto submit = [&]
    {
        graph.reset();
        return executor.executeWithCachedGraphReplay(
            graph,
            &ctx,
            cache,
            gpu_ctx.defaultStream(),
            &gpu_ctx,
            /*collective_nodes=*/nullptr,
            /*collectives_graph_capturable=*/false,
            /*force_recapture=*/false,
            /*defer_final_sync=*/true,
            /*capture_boundary=*/{},
            DeviceGraphExecutor::GraphReplayPlanPolicy::
                RequireRetainedParentComposition,
            launch_dependency,
            std::span<const BufferId>{},
            composer);
    };

    ASSERT_TRUE(submit());
    EXPECT_EQ(gpu_ctx.created_graph_captures_.size(), 1u)
        << "First inference must replay the setup-owned executable.";
    EXPECT_EQ(parent->created_fragments_.size(), 3u)
        << "Replay must not create or record replacement fragments.";
    EXPECT_EQ(composer_calls, 1u);
    EXPECT_EQ(parent->instantiate_calls_, 1);
    EXPECT_EQ(parent->launch_calls_, 1);
    EXPECT_EQ(cache.decode_step, 1u);
    EXPECT_EQ(
        cache.executable_submission_state,
        DeviceGraphExecutor::GraphSegmentCache::ExecutableSubmissionState::
            ReplayReady);

    ASSERT_TRUE(submit());
    EXPECT_EQ(parent->launch_calls_, 2);
    EXPECT_EQ(cache.decode_step, 2u);
    ASSERT_EQ(phases.size(), 2u);
    EXPECT_EQ(
        phases[0],
        DeviceGraphExecutor::GraphExecutableLaunchPhase::InitialTransaction);
    EXPECT_EQ(
        phases[1],
        DeviceGraphExecutor::GraphExecutableLaunchPhase::SteadyReplay);
    for (size_t child = 0u; child < 3u; ++child)
        EXPECT_EQ(parent->created_fragments_[child]->launch_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);
}

/**
 * @brief One retained GPU parent overlaps an authenticated CPU ticket unit.
 *
 * The validated captured/manual/captured lifecycle retains two bounded
 * graph-only compiler units. Transaction submission launches their composed
 * parent once, while the host services the ordered manual program without
 * synchronizing either stream. The sealed replay plan preserves that service
 * program so steady replay repeats the same lifecycle.
 */
/** @brief Explicit recorded controller replay versus installed original-source eligibility. */
enum class HostTicketFixtureOrigin {Recorded,InstalledOriginal};
/** @brief Run the unchanged actual retained-parent/manual-ticket consumer with the selected original worker declaration. */
void runRetainedParentManualTicket(HostTicketFixtureOrigin origin)
{
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    ASSERT_EXIT(([origin]{
    {
    ComputeGraph graph;
    addFakeSegmentStage(
        graph, "producer", true, false, ComputeStageType::COPY, false,
        false, false, nullptr, DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "cpu_service", false, true, ComputeStageType::MOE_LOCAL_EXPERT,
        false, false, false, nullptr, DeviceId::cpu(), false,
        ManualGraphBoundaryScheduling::ConcurrentTicketService,
        ConcurrentManualFailureRole::DeviceIngressPublisher);
    addFakeSegmentStage(
        graph, "consumer", true, false, ComputeStageType::COPY, false,
        false, false, nullptr, DeviceId::cuda(0));
    graph.addDependency("cpu_service", "producer");
    graph.addDependency("consumer", "cpu_service");
    graph.setHeterogeneousTicketUnitContract(
        "producer",
        GraphHeterogeneousTicketUnitContract{
            .identity = "before_cpu",
        });
    graph.setTerminalNode("consumer");
    graph.setHeterogeneousTicketUnitContract(
        "consumer",
        GraphHeterogeneousTicketUnitContract{
            .identity = "terminal",
            .disposition = GraphHeterogeneousTicketUnitDisposition::
                TransactionTerminal,
        });
    graph.setNativeCaptureEnvelope(
        GraphNativeCaptureEnvelope::
            HeterogeneousTicketAuthorityTransaction);

    const auto discovered_plan =
        makeMoEOverlayRetainedParentPlan(graph);
    ASSERT_TRUE(discovered_plan.has_value());
    ASSERT_TRUE(discovered_plan->valid());
    EXPECT_EQ(
        discovered_plan->replay_policy,
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            RequireRetainedParentWithConcurrentTicketService)
        << "Only the authority owns concurrent CPU ticket service";

    auto *const service = dynamic_cast<FakeSegmentStage *>(
        graph.getNode("cpu_service")->stage.get());
    ASSERT_NE(service, nullptr);

    // The executor consumes the same predeclared CPU0 owner as production.
    auto workerFixture=origin==HostTicketFixtureOrigin::InstalledOriginal
        ?llaminar2::test::RetainedHostServiceFixture::original(RetainedHostServiceRole::ExecutorParentTicket,{0,DeviceId::cuda(0)})
        :llaminar2::test::RetainedHostServiceFixture::recorded(RetainedHostServiceRole::ExecutorParentTicket,{0,DeviceId::cuda(0)});
    const PhysicalMemoryResource cpu{0,DeviceId::cpu(),128u<<20,128u<<20};
    auto memory=std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(workerFixture.bom(cpu)),0);
    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    executor.setRetainedParentTicketServiceWorker(
        PreparedRetainedHostService::materialize(workerFixture.take(memory)),memory);
    // The cache retires borrowed stream/event resources before its owner dies.
    FakeReplayGPUContext gpu_ctx(
        /*device_ordinal=*/0,
        /*asynchronous_submission=*/false,
        /*create_graph_only_captures=*/true);
    DeviceGraphExecutor::GraphSegmentCache cache;
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    size_t composer_calls = 0u;
    const DeviceGraphExecutor::RetainedParentCompositionHook composer =
        [&](IGPUGraphCapture &destination,
            const ComputeGraph &,
            std::span<const DeviceGraphExecutor::GraphSegmentCache::
                                RetainedCaptureUnitTemplateView> units)
    {
        ++composer_calls;
        EXPECT_EQ(units.size(), 2u);
        auto *const parent =
            dynamic_cast<FakeReplayGraphCapture *>(&destination);
        if (!parent)
            return false;
        parent->markGraphBuilt();
        return true;
    };

    const auto submit = [&]
    {
        graph.reset();
        return executor.executeWithCachedGraphReplay(
            graph,
            &ctx,
            cache,
            gpu_ctx.defaultStream(),
            &gpu_ctx,
            /*collective_nodes=*/nullptr,
            /*collectives_graph_capturable=*/false,
            /*force_recapture=*/false,
            /*defer_final_sync=*/true,
            /*capture_boundary=*/{},
            DeviceGraphExecutor::GraphReplayPlanPolicy::
                RequireRetainedParentWithConcurrentTicketService,
            /*launch_dependency=*/{},
            std::span<const BufferId>{},
            composer);
    };

    ASSERT_TRUE(submit());
    ASSERT_EQ(gpu_ctx.created_graph_captures_.size(), 1u);
    auto *const parent = gpu_ctx.created_graph_captures_.front();
    ASSERT_EQ(parent->created_fragments_.size(), 2u);
    ASSERT_NE(parent, nullptr);
    EXPECT_EQ(parent->launch_calls_, 1);
    EXPECT_EQ(service->execute_calls_, 1);
    EXPECT_EQ(composer_calls, 1u);
    ASSERT_EQ(
        cache.retained_composed_parent_replay
            .concurrent_ticket_service_segment_indices,
        std::vector<size_t>{2u});
    EXPECT_EQ(
        cache.retained_composed_parent_replay.child_unit_count,
        2u);

    ASSERT_TRUE(submit());
    EXPECT_EQ(parent->launch_calls_, 2);
    EXPECT_EQ(service->execute_calls_, 2);
    EXPECT_EQ(composer_calls, 1u);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);
    }
    GPUDeviceProcessLifetime::retireActive();
    std::_Exit(::testing::Test::HasFailure()?2:0);
    }()),::testing::ExitedWithCode(0),"");
}
TEST(Test__GraphSegmentCache, RetainedParentServicesCertifiedManualTicketAfterSingleLaunch){
    runRetainedParentManualTicket(HostTicketFixtureOrigin::Recorded);
}
#ifdef LLAMINAR_HOST_SERVICE_ORIGINAL_CONSUMERS
TEST(Test__GraphSegmentCache, OriginalInstalledRetainedParentServicesManualTicket){
    runRetainedParentManualTicket(HostTicketFixtureOrigin::InstalledOriginal);
}
#endif


/** @brief An ordinary host boundary cannot masquerade as concurrent service. */
TEST(Test__GraphSegmentCache,
     RetainedParentConcurrentServiceRejectsUncertifiedManualStage)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "producer", true);
    addFakeSegmentStage(graph, "manual", false, true);
    addFakeSegmentStage(graph, "consumer", true);
    graph.addDependency("manual", "producer");
    graph.addDependency("consumer", "manual");
    graph.setHeterogeneousTicketUnitContract(
        "producer",
        GraphHeterogeneousTicketUnitContract{.identity = "before_cpu"});
    graph.setTerminalNode("consumer");
    graph.setHeterogeneousTicketUnitContract(
        "consumer",
        GraphHeterogeneousTicketUnitContract{
            .identity = "terminal",
            .disposition = GraphHeterogeneousTicketUnitDisposition::
                TransactionTerminal,
        });
    graph.setNativeCaptureEnvelope(
        GraphNativeCaptureEnvelope::
            HeterogeneousTicketAuthorityTransaction);

    DeviceGraphExecutor::GraphSegmentCache cache;
    EXPECT_THROW(
        DeviceGraphCaptureController::buildCapturePlan(
            graph,
            cache,
            nullptr,
            /*has_collective_nodes=*/false,
            /*collectives_graph_capturable=*/false,
            DeviceGraphExecutor::GraphReplayPlanPolicy::
                RequireRetainedParentWithConcurrentTicketService),
        std::runtime_error);
}

/**
 * @brief Setup-only capture also applies to ordinary segmented root graphs.
 *
 * The continuation graph is not itself a retained composed parent: it owns
 * captured GPU regions separated by one explicit heterogeneous collective.
 * Setup records and instantiates the GPU regions but must not execute that
 * manual boundary. The first request launches both resident executables under
 * InitialTransaction and executes the boundary exactly once in graph order.
 */
TEST(Test__GraphSegmentCache,
     SegmentedRootSetupMaterializationDefersManualBoundaryAndLaunch)
{
    ComputeGraph graph;
    addFakeSegmentStage(
        graph,
        "dense_prefix",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::GEMM,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph,
        "sparse_collective",
        /*capturable=*/false,
        /*manual_boundary=*/true,
        ComputeStageType::COPY,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph,
        "dense_suffix",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::GEMM,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        nullptr,
        DeviceId::cuda(0));
    graph.addDependency("sparse_collective", "dense_prefix");
    graph.addDependency("dense_suffix", "sparse_collective");

    auto *const prefix = dynamic_cast<FakeSegmentStage *>(
        graph.getNode("dense_prefix")->stage.get());
    auto *const boundary = dynamic_cast<FakeSegmentStage *>(
        graph.getNode("sparse_collective")->stage.get());
    auto *const suffix = dynamic_cast<FakeSegmentStage *>(
        graph.getNode("dense_suffix")->stage.get());
    ASSERT_NE(prefix, nullptr);
    ASSERT_NE(boundary, nullptr);
    ASSERT_NE(suffix, nullptr);

    std::unordered_set<std::string> collective_nodes{
        "sparse_collective"};
    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    // The cache retires borrowed stream/event resources before its owner dies.
    FakeReplayGPUContext gpu_ctx(
        /*device_ordinal=*/0,
        /*asynchronous_submission=*/false,
        /*create_graph_only_captures=*/true);
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "segmented_root_setup_materialization_unit";
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx,
        &collective_nodes,
        /*collectives_graph_capturable=*/false,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true,
        /*capture_boundary=*/{},
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            AllowHeterogeneousBoundarySegmentation,
        /*launch_dependency=*/{},
        std::span<const BufferId>{},
        /*retained_parent_composer=*/{},
        DeviceGraphExecutor::GraphInitialSubmissionPolicy::
            MaterializeWithoutLaunch));

    ASSERT_EQ(cache.segments.size(), 3u);
    ASSERT_EQ(gpu_ctx.created_graph_captures_.size(), 2u);
    for (auto *capture : gpu_ctx.created_graph_captures_)
    {
        ASSERT_NE(capture, nullptr);
        EXPECT_EQ(capture->instantiate_calls_, 1);
        EXPECT_EQ(capture->launch_calls_, 0);
    }
    EXPECT_EQ(prefix->execute_calls_, 1)
        << "Captured kernel calls are recorded but not submitted.";
    EXPECT_EQ(suffix->execute_calls_, 1);
    EXPECT_EQ(boundary->execute_calls_, 0)
        << "Setup may not enter the live heterogeneous protocol.";
    EXPECT_EQ(
        cache.executable_submission_state,
        DeviceGraphExecutor::GraphSegmentCache::ExecutableSubmissionState::
            MaterializedUnlaunched);
    EXPECT_EQ(cache.decode_step, 0u);

    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx,
        &collective_nodes,
        /*collectives_graph_capturable=*/false,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true,
        /*capture_boundary=*/{},
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            AllowHeterogeneousBoundarySegmentation));

    for (auto *capture : gpu_ctx.created_graph_captures_)
        EXPECT_EQ(capture->launch_calls_, 1);
    EXPECT_EQ(boundary->execute_calls_, 1);
    EXPECT_EQ(prefix->execute_calls_, 1);
    EXPECT_EQ(suffix->execute_calls_, 1);
    EXPECT_EQ(
        cache.executable_submission_state,
        DeviceGraphExecutor::GraphSegmentCache::ExecutableSubmissionState::
            ReplayReady);
    EXPECT_EQ(cache.decode_step, 1u);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);
}

/**
 * @brief Manual collective replay retains the graph cache's snapshot authority.
 *
 * A heterogeneous graph executes collectives between native graph segments.
 * Those stages are outside stream capture, but they are not eager, standalone
 * executions: their diagnostic copies belong to the same cache-owned manifest
 * as the surrounding captured segments. This regression arms a snapshot
 * callback and submits the graph twice. The second submission specifically
 * exercises steady manual replay, where the legacy `executeNode()` path tried
 * to record into an empty transient manifest before the controller could use
 * the already-bound graph manifest.
 */
TEST(Test__GraphSegmentCache,
     SegmentedManualCollectiveReplayUsesCacheOwnedSnapshotManifest)
{
    ComputeGraph graph;
    addFakeSegmentStage(
        graph,
        "captured_prefix",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::GEMM,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph,
        "manual_allreduce",
        /*capturable=*/false,
        /*manual_boundary=*/true,
        ComputeStageType::ALLREDUCE,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph,
        "captured_suffix",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::GEMM,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        nullptr,
        DeviceId::cuda(0));
    graph.addDependency("manual_allreduce", "captured_prefix");
    graph.addDependency("captured_suffix", "manual_allreduce");

    auto *const manual = dynamic_cast<FakeSegmentStage *>(
        graph.getNode("manual_allreduce")->stage.get());
    ASSERT_NE(manual, nullptr);

    std::unordered_set<std::string> collective_nodes{"manual_allreduce"};
    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    std::size_t snapshot_callback_calls = 0u;
    executor.setSnapshotCallback(
        [&](const std::string &, const StageDumpInfo &)
        {
            ++snapshot_callback_calls;
        });

    // The cache retires borrowed stream/event resources before its owner dies.
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "segmented_manual_snapshot_authority_unit";
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    const auto submit = [&]()
    {
        graph.reset();
        return executor.executeWithCachedGraphReplay(
            graph,
            &ctx,
            cache,
            gpu_ctx.defaultStream(),
            &gpu_ctx,
            &collective_nodes,
            /*collectives_graph_capturable=*/false,
            /*force_recapture=*/false,
            /*defer_final_sync=*/true,
            /*capture_boundary=*/{},
            DeviceGraphExecutor::GraphReplayPlanPolicy::
                AllowHeterogeneousBoundarySegmentation);
    };

    ASSERT_TRUE(submit());
    ASSERT_TRUE(cache.snapshot_manifest.storageBound());
    EXPECT_EQ(cache.snapshot_manifest.outputless_stages.size(), 3u);
    EXPECT_EQ(manual->execute_calls_, 1);

    ASSERT_TRUE(submit());
    EXPECT_EQ(manual->execute_calls_, 2)
        << "Steady replay must execute the manual collective exactly once.";
    EXPECT_TRUE(cache.snapshot_manifest.storageBound());
    EXPECT_EQ(snapshot_callback_calls, 0u)
        << "Outputless stages freeze manifest topology without inventing callbacks.";
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);
}

/**
 * @brief Transaction zero validates bytes that setup deliberately did not own.
 *
 * Address-only setup capture must not confer payload authority. The first
 * admitted request therefore asks the controller to preflight each capturable
 * segment at its execution point. Steady replay drops that one-time arena walk.
 */
TEST(Test__GraphSegmentCache,
     SetupMaterializedTransactionZeroOwnsOneStrictInputPreflight)
{
    const StageRunPolicy setup_recording =
        StageRunPolicy::setupGraphMaterialization();
    EXPECT_FALSE(setup_recording.coherence);
    EXPECT_FALSE(setup_recording.weight_coherence);
    EXPECT_FALSE(setup_recording.mark_dirty);
    EXPECT_EQ(
        setup_recording.graph_recording_authority,
        StageRunPolicy::GraphRecordingAuthority::SetupAddressesOnly);

    ComputeGraph graph;
    addFakeSegmentStage(
        graph,
        "materialized_graph",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::GEMM,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        nullptr,
        DeviceId::cuda(0));

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.perf_context = "setup_transaction_zero_preflight_unit";
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"materialized_graph"};
    cache.segments.back().capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);

    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    size_t input_preflight_calls = 0u;
    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs =
            [&](const DeviceGraphExecutor::GraphSegment &segment)
        {
            EXPECT_EQ(segment.stage_names,
                      std::vector<std::string>{"materialized_graph"});
            ++input_preflight_calls;
            return true;
        },
        .execute_node = nullptr,
        .prepare_snapshot_manifest =
            []() { return true; },
        .record_snapshot_copies =
            [](ComputeNode &, void *) { return true; },
        .post_launch =
            [](DeviceGraphExecutor::GraphSegment &, void *) {},
        .require_replay_input_preflight = true,
    };

    auto result = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        /*current_step=*/1,
        hooks,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(input_preflight_calls, 1u);

    hooks.require_replay_input_preflight = false;
    result = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        /*current_step=*/2,
        hooks,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true);
    ASSERT_TRUE(result.success);
    EXPECT_EQ(input_preflight_calls, 1u)
        << "Steady replay must retain the no-arena-walk hot path.";
}

/**
 * @brief A no-work participant joins a sibling capture wave after launch.
 *
 * The active executable must launch before the passive begin rendezvous. This
 * is the ordering needed by ExpertOverlay: transaction zero publishes the
 * outbound ticket, the root performs manual heterogeneous work, and only then
 * does a non-root participant join the root's return-ingress capture lifecycle.
 */
TEST(Test__GraphSegmentCache,
     PassiveCaptureWaveJoinsAfterActiveTransactionZeroLaunch)
{
    ComputeGraph graph;
    addFakeGraphLaunchPrepStage(
        graph,
        "captured_outbound",
        DeviceId::cuda(0),
        GraphLaunchPreparationPolicy::CaptureOnly,
        /*capture_requires_preparation=*/true);
    graph.setGraphCaptureWaveContract(
        "captured_outbound",
        GraphCaptureWaveContract{
            .identity = "overlay_outbound",
        });
    addFakeSegmentStage(
        graph,
        "nonroot_ordered_reduce_noop",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::MOE_CANONICAL_ROUTE_REDUCE,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        /*variant_signature=*/nullptr,
        DeviceId::cuda(0),
        /*passive_capture_noop=*/true);
    graph.setGraphCaptureWaveContract(
        "nonroot_ordered_reduce_noop",
        GraphCaptureWaveContract{
            .identity = "overlay_ordered_reduce",
            .participation = GraphCaptureWaveParticipation::Passive,
            .passive_following_identities = {"overlay_inbound"},
        });
    auto *const passive_stage = dynamic_cast<FakeSegmentStage *>(
        graph.getNode("nonroot_ordered_reduce_noop")->stage.get());
    ASSERT_NE(passive_stage, nullptr);
    addFakeSegmentStage(
        graph,
        "heterogeneous_manual_boundary",
        /*capturable=*/false,
        /*manual_boundary=*/true,
        ComputeStageType::COPY,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        /*variant_signature=*/nullptr,
        DeviceId::cuda(0));
    graph.addDependency(
        "heterogeneous_manual_boundary",
        "captured_outbound");
    graph.addDependency(
        "nonroot_ordered_reduce_noop",
        "heterogeneous_manual_boundary");

    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    // The cache retires borrowed stream/event resources before its owner dies.
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "role_asymmetric_decode";
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0),
        ComputeBackendType::GPU_CUDA);

    std::vector<std::string> observed_boundaries;
    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx,
        nullptr,
        /*collectives_graph_capturable=*/false,
        /*force_recapture=*/false,
        /*defer_final_sync=*/false,
        [&](const std::string &boundary_name, void *capture_stream)
        {
            EXPECT_EQ(capture_stream, cache.capture_stream);
            if (boundary_name.find("overlay_ordered_reduce") !=
                    std::string::npos ||
                boundary_name.find("overlay_inbound") !=
                    std::string::npos)
            {
                if (cache.segments.empty())
                {
                    ADD_FAILURE() << "Passive wave observed before capture-plan publication";
                    return false;
                }
                const auto *capture =
                    dynamic_cast<const FakeReplayGraphCapture *>(
                        cache.segments.front().capture.get());
                if (!capture)
                {
                    ADD_FAILURE() << "Passive wave observed before active graph creation";
                    return false;
                }
                EXPECT_EQ(capture->launch_calls_, 1)
                    << "A passive wave may not block the active transaction-zero launch";
            }
            observed_boundaries.push_back(boundary_name);
            return true;
        },
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            AllowHeterogeneousBoundarySegmentation));

    ASSERT_EQ(observed_boundaries.size(), 6u);
    EXPECT_NE(
        observed_boundaries[0].find(
            "phase=capture_begin:step=1:wave=0:identity=explicit:overlay_outbound"),
        std::string::npos);
    EXPECT_NE(
        observed_boundaries[1].find(
            "phase=capture_end:step=1:wave=0:identity=explicit:overlay_outbound"),
        std::string::npos);
    EXPECT_NE(
        observed_boundaries[2].find(
            "phase=capture_begin:step=1:wave=1:identity=explicit:overlay_ordered_reduce"),
        std::string::npos);
    EXPECT_NE(
        observed_boundaries[3].find(
            "phase=capture_end:step=1:wave=1:identity=explicit:overlay_ordered_reduce"),
        std::string::npos);
    EXPECT_NE(
        observed_boundaries[4].find(
            "phase=capture_begin:step=1:wave=2:identity=explicit:overlay_inbound"),
        std::string::npos);
    EXPECT_NE(
        observed_boundaries[5].find(
            "phase=capture_end:step=1:wave=2:identity=explicit:overlay_inbound"),
        std::string::npos);
    ASSERT_EQ(cache.segments.size(), 2u);
    EXPECT_FALSE(cache.segments[1].capturable);
    ASSERT_EQ(cache.segments[1].passive_capture_waves_after.size(), 2u);
    EXPECT_EQ(cache.segments[1].passive_capture_waves_after[0].ordinal, 1u);
    EXPECT_EQ(cache.segments[1].passive_capture_waves_after[0].identity,
              "overlay_ordered_reduce");
    EXPECT_EQ(cache.segments[1].passive_capture_waves_after[0]
                  .declarative_noop_stage_names,
              std::vector<std::string>{"nonroot_ordered_reduce_noop"});
    EXPECT_EQ(cache.segments[1].passive_capture_waves_after[1].ordinal, 2u);
    EXPECT_EQ(cache.segments[1].passive_capture_waves_after[1].identity,
              "overlay_inbound");
    EXPECT_TRUE(cache.segments[1].passive_capture_waves_after[1]
                    .declarative_noop_stage_names.empty());
    EXPECT_EQ(passive_stage->execute_calls_, 0)
        << "A passive node must never manufacture an empty native graph by "
           "calling its no-op execute method inside capture.";
}

/**
 * @brief Reject passive topology metadata on a stage that may perform work.
 */
TEST(Test__GraphSegmentCache,
     PassiveCaptureContractRequiresCertifiedImmutableNoOp)
{
    ComputeGraph graph;
    addFakeSegmentStage(
        graph,
        "ordinary_stage",
        /*capturable=*/true,
        /*manual_boundary=*/false,
        ComputeStageType::COPY,
        /*launch_preparation_dependent_capture=*/false,
        /*segment_boundary_before=*/false,
        /*segment_boundary_after=*/false,
        /*variant_signature=*/nullptr,
        DeviceId::cuda(0));

    EXPECT_THROW(
        graph.setGraphCaptureWaveContract(
            "ordinary_stage",
            GraphCaptureWaveContract{
                .identity = "forbidden_passive_wave",
                .participation =
                    GraphCaptureWaveParticipation::Passive,
            }),
        std::invalid_argument);
}

/**
 * @brief Prove a live external event stays outside capture on transaction zero.
 *
 * The same typed hook must run after capture/instantiation but before the first
 * executable launch, then immediately before every steady replay.  This is the
 * lifecycle used by device-owned MoE maintenance: recording the event wait
 * before native capture would export a root event into a conditional child
 * graph, while running it after launch would race the live-state producer.
 */
TEST(Test__GraphSegmentCache,
     LaunchDependencyRunsAfterCaptureAndImmediatelyBeforeEveryLaunch)
{
    ComputeGraph graph;
    addFakeGraphLaunchPrepStage(
        graph,
        "live_state_consumer",
        DeviceId::cuda(0),
        GraphLaunchPreparationPolicy::CaptureAndReplay,
        /*capture_requires_preparation=*/true);

    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    // The cache retires borrowed stream/event resources before its owner dies.
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "launch_dependency_lifecycle";
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0),
        ComputeBackendType::GPU_CUDA);

    void *const producer_event = gpu_ctx.createEvent();
    ASSERT_NE(producer_event, nullptr);
    std::vector<DeviceGraphExecutor::GraphExecutableLaunchPhase> phases;
    int hook_event_records = 0;
    int hook_event_waits = 0;
    const DeviceGraphExecutor::GraphLaunchDependencyHook launch_dependency =
        [&](DeviceGraphExecutor::GraphExecutableLaunchPhase phase,
            void *execution_stream) -> bool
    {
        EXPECT_EQ(execution_stream, cache.capture_stream);
        EXPECT_EQ(cache.segments.size(), 1u);
        if (cache.segments.size() != 1u)
            return false;
        auto *capture = dynamic_cast<FakeReplayGraphCapture *>(
            cache.segments.front().capture.get());
        EXPECT_NE(capture, nullptr);
        if (!capture)
            return false;

        EXPECT_EQ(capture->begin_capture_calls_, 1);
        EXPECT_EQ(capture->end_capture_calls_, 1)
            << "The external event join must run only after native capture closes.";
        EXPECT_EQ(capture->instantiate_calls_, 1);
        EXPECT_EQ(capture->launch_calls_, static_cast<int>(phases.size()))
            << "The hook must be the immediate precondition of each launch.";

        if (!gpu_ctx.recordEventChecked(
                producer_event,
                gpu_ctx.defaultStream()))
        {
            return false;
        }
        ++hook_event_records;
        if (!gpu_ctx.waitEventChecked(producer_event, execution_stream))
            return false;
        ++hook_event_waits;
        phases.push_back(phase);
        return true;
    };

    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx,
        nullptr,
        /*collectives_graph_capturable=*/false,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true,
        /*capture_boundary=*/{},
        DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph,
        launch_dependency));

    graph.reset();
    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx,
        nullptr,
        /*collectives_graph_capturable=*/false,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true,
        /*capture_boundary=*/{},
        DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph,
        launch_dependency));

    ASSERT_EQ(phases.size(), 2u);
    EXPECT_EQ(
        phases[0],
        DeviceGraphExecutor::GraphExecutableLaunchPhase::InitialTransaction);
    EXPECT_EQ(
        phases[1],
        DeviceGraphExecutor::GraphExecutableLaunchPhase::SteadyReplay);
    EXPECT_EQ(hook_event_records, 2);
    EXPECT_EQ(hook_event_waits, 2);
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    gpu_ctx.destroyEvent(producer_event);
}

TEST(Test__GraphSegmentCache, GraphLifecyclePhaseNamesAreCanonical)
{
    EXPECT_STREQ(
        DeviceGraphCaptureController::phaseName(
            DeviceGraphCaptureController::Phase::Capture),
        "capture");
    EXPECT_STREQ(
        DeviceGraphCaptureController::phaseName(
            DeviceGraphCaptureController::Phase::Replay),
        "replay");
}

TEST(Test__GraphSegmentCache, CapturePlanKeepsStableDenseStagesMonolithic)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "a", true);
    addFakeSegmentStage(graph, "b", true);
    graph.addDependency("b", "a");

    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphCaptureController::buildCapturePlan(
        graph,
        cache,
        nullptr,
        false,
        false);

    EXPECT_FALSE(cache.initialized);
    EXPECT_FALSE(cache.needs_capture);
    ASSERT_EQ(cache.segments.size(), 1u);
    EXPECT_TRUE(cache.segments[0].capturable);
}

/**
 * @brief Setup variants never alias evidence, even when their stage names match.
 *
 * The ID is observation-only and allocated without enabling PerfStats. Reusing
 * a cache after retirement names a new materialization; moving a live cache
 * retains the original family and each of its physical unit identities.
 */
TEST(Test__GraphSegmentCache, CapturePlanEvidenceIsUniquePerMaterialization)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "a", true);
    addFakeSegmentStage(graph, "b", true);
    graph.addDependency("b", "a");
    DeviceGraphExecutor::GraphSegmentCache first;
    DeviceGraphExecutor::GraphSegmentCache second;
    DeviceGraphCaptureController::buildCapturePlan(graph, first, nullptr, false, false);
    DeviceGraphCaptureController::buildCapturePlan(graph, second, nullptr, false, false);
    ASSERT_NE(first.evidence_family, 0u);
    ASSERT_NE(second.evidence_family, 0u);
    EXPECT_NE(first.evidence_family, second.evidence_family);
    const auto original = first.evidence_family;
    for (const auto &unit : first.segments)
        EXPECT_EQ(unit.evidence_family, original);
    auto moved = std::move(first);
    EXPECT_EQ(moved.evidence_family, original);
    EXPECT_EQ(first.evidence_family, 0u);
    for (const auto &unit : moved.segments)
        EXPECT_EQ(unit.evidence_family, original);
    moved.reset();
    EXPECT_EQ(moved.evidence_family, 0u);
    DeviceGraphCaptureController::buildCapturePlan(graph, moved, nullptr, false, false);
    EXPECT_NE(moved.evidence_family, original);
    EXPECT_NE(moved.evidence_family, second.evidence_family);
    const auto rebuilt = moved.evidence_family;
    second = std::move(moved);
    EXPECT_EQ(second.evidence_family, rebuilt);
    EXPECT_EQ(moved.evidence_family, 0u);
}

/** @test The actual capture-plan family retains its authored maintenance context across repeated use and reset. */
TEST(Test__GraphSegmentCache, MaintenanceReplayContextKeepsOriginalCaptureFamily)
{
    for (const auto *context : {"pipeline_original_stage_maintenance_source", "moe_rebalance_maintenance_atomic"})
    {
        ComputeGraph graph;
        addFakeSegmentStage(graph, "maintenance", true);
        DeviceGraphExecutor::GraphSegmentCache cache;
        if (std::string(context) == "pipeline_original_stage_maintenance_source") cache.perf_context = context;
        dgo_detail::bindMoEMaintenanceReplayContext(cache);
        EXPECT_EQ(cache.perf_context, context);
        ASSERT_TRUE(cache.replay_workload.valid());
        EXPECT_TRUE(cache.replay_workload.decode);
        EXPECT_EQ(cache.replay_workload.m, 1);
        DeviceGraphCaptureController::buildCapturePlan(graph, cache, nullptr, false, false);
        const auto family = cache.evidence_family;
        ASSERT_NE(family, 0u);
        for (int replay = 0; replay < 3; ++replay)
        {
            graph.reset();
            dgo_detail::bindMoEMaintenanceReplayContext(cache);
            EXPECT_EQ(cache.perf_context, context);
            EXPECT_EQ(cache.evidence_family, family);
            for (const auto &unit : cache.segments) EXPECT_EQ(unit.evidence_family, family);
        }
        auto moved = std::move(cache);
        dgo_detail::bindMoEMaintenanceReplayContext(moved);
        EXPECT_EQ(moved.perf_context, context);
        EXPECT_EQ(moved.evidence_family, family);
        moved.reset();
        dgo_detail::bindMoEMaintenanceReplayContext(moved);
        DeviceGraphCaptureController::buildCapturePlan(graph, moved, nullptr, false, false);
        EXPECT_NE(moved.evidence_family, family);
        EXPECT_EQ(moved.perf_context, context);
    }
}

/** @test Missing or foreign context cannot relabel a sealed maintenance family as an atomic replay. */
TEST(Test__GraphSegmentCache, MaintenanceReplayContextRejectsMissingOrForeignObservationOwner)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "maintenance", true);
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "pipeline_original_stage_maintenance_source";
    dgo_detail::bindMoEMaintenanceReplayContext(cache);
    DeviceGraphCaptureController::buildCapturePlan(graph, cache, nullptr, false, false);
    const auto family = cache.evidence_family;
    cache.perf_context.clear();
    EXPECT_THROW(dgo_detail::bindMoEMaintenanceReplayContext(cache), std::logic_error);
    EXPECT_TRUE(cache.perf_context.empty());
    EXPECT_EQ(cache.evidence_family, family);
    cache.perf_context = "foreign_capture_owner";
    EXPECT_THROW(dgo_detail::bindMoEMaintenanceReplayContext(cache), std::logic_error);
    EXPECT_EQ(cache.perf_context, "foreign_capture_owner");
    EXPECT_EQ(cache.evidence_family, family);
    DeviceGraphExecutor::GraphSegmentCache initialized;
    initialized.initialized = true;
    EXPECT_THROW(dgo_detail::bindMoEMaintenanceReplayContext(initialized), std::logic_error);
    EXPECT_TRUE(initialized.perf_context.empty());
}

/** @test Maintenance preparation authors transaction geometry before capture and rejects lost sealed identity. */
TEST(Test__GraphSegmentCache, MaintenanceTransactionObservationPreparedBeforeCapture)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "maintenance", true);
    DeviceGraphExecutor::GraphSegmentCache cache;
    dgo_detail::bindMoEMaintenanceReplayContext(cache);
    ASSERT_TRUE(cache.replay_workload.valid());
    EXPECT_TRUE(cache.replay_workload.decode);
    // Binding observation identity cannot claim a capture or initial submission.
    EXPECT_EQ(cache.successful_capture_count, 0u);
    EXPECT_EQ(cache.successful_submission_count, 0u);
    DeviceGraphCaptureController::buildCapturePlan(graph, cache, nullptr, false, false);
    const auto family = cache.evidence_family;
    for (int replay = 0; replay < 3; ++replay)
    {
        graph.reset();
        dgo_detail::bindMoEMaintenanceReplayContext(cache);
        EXPECT_EQ(cache.evidence_family, family);
        EXPECT_TRUE(cache.replay_workload.decode);
    }
    cache.replay_workload.m = 2;
    EXPECT_THROW(dgo_detail::bindMoEMaintenanceReplayContext(cache), std::logic_error);
    EXPECT_EQ(cache.replay_workload.m, 2);
    cache.replay_workload = {};
    EXPECT_THROW(dgo_detail::bindMoEMaintenanceReplayContext(cache), std::logic_error);
    EXPECT_EQ(cache.evidence_family, family);
}

TEST(Test__GraphSegmentCache, CapturePlanIncludesLaunchPreparationDependentStages)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "before", true);
    addFakeSegmentStage(
        graph,
        "launch_preparation_dependent",
        false,
        false,
        ComputeStageType::MOE_EXPERT_FFN,
        true);
    addFakeSegmentStage(graph, "after", true);
    graph.addDependency("launch_preparation_dependent", "before");
    graph.addDependency("after", "launch_preparation_dependent");

    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphCaptureController::buildCapturePlan(
        graph,
        cache,
        nullptr,
        false,
        false);

    EXPECT_FALSE(cache.initialized);
    EXPECT_FALSE(cache.needs_capture);
    ASSERT_EQ(cache.segments.size(), 1u);
    EXPECT_TRUE(cache.segments[0].capturable);
    ASSERT_EQ(cache.segments[0].stage_names.size(), 3u);
}

TEST(Test__GraphSegmentCache, CaptureBoundariesCannotSegmentGraphWithoutHeterogeneousCollectives)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "before", true);
    addFakeSegmentStage(
        graph,
        "rocm_dynamic_attention",
        true,
        false,
        ComputeStageType::ATTENTION,
        false,
        true,
        true);
    addFakeSegmentStage(graph, "attention_gate", true);
    addFakeSegmentStage(graph, "after", true);
    graph.addDependency("rocm_dynamic_attention", "before");
    graph.addDependency("attention_gate", "rocm_dynamic_attention");
    graph.addDependency("after", "attention_gate");

    DeviceGraphExecutor::GraphSegmentCache cache;
    EXPECT_THROW(
        DeviceGraphCaptureController::buildCapturePlan(
            graph,
            cache,
            nullptr,
            /*has_collective_nodes=*/false),
        std::runtime_error);
}

TEST(Test__GraphSegmentCache, ResetCanDestroyCaptureStream)
{
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));

    cache.reset(DeviceGraphExecutor::GraphSegmentCache::StreamResetPolicy::Destroy);

    EXPECT_EQ(cache.capture_stream, nullptr);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.events_created_, 1);
    EXPECT_EQ(gpu_ctx.events_recorded_, 1);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 1)
        << "Resource teardown must establish terminal host ownership.";
    EXPECT_EQ(gpu_ctx.events_destroyed_, 1);
    EXPECT_EQ(gpu_ctx.destroy_stream_calls_, 1);
}

/**
 * @brief A retained operation graph may borrow its participant worker stream.
 *
 * The cache must still establish a terminal event fence before releasing its
 * executable and events, but the longer-lived context remains the sole stream
 * owner. This locks down the no-handoff fast path used by heterogeneous
 * participant-local MoE graphs.
 */
TEST(Test__GraphSegmentCache, ResetFencesButDoesNotDestroyBorrowedCaptureStream)
{
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    void *const worker_stream = gpu_ctx.defaultStream();
    ASSERT_TRUE(cache.bindBorrowedCaptureStream(
        &gpu_ctx,
        worker_stream,
        DeviceId::cuda(0)));
    EXPECT_EQ(cache.capture_stream, worker_stream);
    EXPECT_EQ(
        cache.capture_stream_ownership,
        DeviceGraphExecutor::GraphSegmentCache::CaptureStreamOwnership::Borrowed);

    cache.reset(
        DeviceGraphExecutor::GraphSegmentCache::StreamResetPolicy::Destroy);

    EXPECT_EQ(cache.capture_stream, nullptr);
    EXPECT_EQ(
        cache.capture_stream_ownership,
        DeviceGraphExecutor::GraphSegmentCache::CaptureStreamOwnership::None);
    EXPECT_EQ(gpu_ctx.events_created_, 1);
    EXPECT_EQ(gpu_ctx.events_recorded_, 1);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 1);
    EXPECT_EQ(gpu_ctx.events_destroyed_, 1);
    EXPECT_EQ(gpu_ctx.destroy_stream_calls_, 0)
        << "The participant context, not the graph cache, owns this stream.";
}

TEST(Test__GraphSegmentCache, BorrowedCaptureStreamRejectsIdentityChanges)
{
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    void *const worker_stream = gpu_ctx.defaultStream();
    ASSERT_TRUE(cache.bindBorrowedCaptureStream(
        &gpu_ctx,
        worker_stream,
        DeviceId::cuda(0)));

    EXPECT_FALSE(cache.bindBorrowedCaptureStream(
        &gpu_ctx,
        gpu_ctx.getOrCreateAuxiliaryStream("other"),
        DeviceId::cuda(0)));
    EXPECT_FALSE(cache.bindBorrowedCaptureStream(
        &gpu_ctx,
        worker_stream,
        DeviceId::cuda(1)));
}

TEST(Test__GraphSegmentCache, ResetPreserveFencesExplicitCaptureStreamWithCheckedEvent)
{
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    void *stream = cache.capture_stream;
    ASSERT_NE(stream, nullptr);

    cache.reset(DeviceGraphExecutor::GraphSegmentCache::StreamResetPolicy::Preserve);

    EXPECT_EQ(cache.capture_stream, stream);
    EXPECT_EQ(cache.gpu_ctx_ref, &gpu_ctx);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0)
        << "Graph cache reset must never drain an entire stream";
    EXPECT_EQ(gpu_ctx.events_created_, 1);
    EXPECT_EQ(gpu_ctx.events_recorded_, 1);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 1);
    EXPECT_EQ(gpu_ctx.events_destroyed_, 1);
    EXPECT_EQ(gpu_ctx.destroy_stream_calls_, 0);
}

/**
 * @brief Prove a rejected capture-stream event fence is process-fatal.
 *
 * Destroying a graph or stream after the backend rejected the completion-event
 * wait can race queued GPU work. The child process must stop at the failed
 * fence; it may not clear the handle and let inference limp onward.
 */
TEST(Test__GraphSegmentCache, ResetStopsProcessAfterCheckedEventFenceFailure)
{
    EXPECT_DEATH(
        {
            FakeReplayGPUContext gpu_ctx;
            DeviceGraphExecutor::GraphSegmentCache cache;
            gpu_ctx.synchronize_event_checked_result_ = false;
            if (!cache.ensureCaptureStream(&gpu_ctx))
                std::abort();

            cache.reset(
                DeviceGraphExecutor::GraphSegmentCache::StreamResetPolicy::Destroy);
        },
        "Fatal GPU graph resource lifecycle violation");
}

TEST(Test__ForwardGraphCache, ReplayResetPreservesSegmentCaptureStream)
{
    FakeReplayGPUContext gpu_ctx;
    ForwardGraphCache cache;
    ASSERT_TRUE(cache.segment_cache.ensureCaptureStream(&gpu_ctx));
    void *stream = cache.segment_cache.capture_stream;

    cache.segment_cache.initialized = true;
    cache.gpu_graph_update_failures = 3;
    cache.phase3_active = true;
    cache.graph_replay_live_state_epoch = 42;

    cache.resetReplayState();

    EXPECT_EQ(cache.segment_cache.capture_stream, stream);
    EXPECT_FALSE(cache.segment_cache.initialized);
    EXPECT_EQ(cache.gpu_graph_update_failures, 0);
    EXPECT_FALSE(cache.phase3_active);
    EXPECT_EQ(cache.graph_replay_live_state_epoch, 0u);
}

TEST(Test__ForwardGraphCache, MarkGPUStreamBindingsDirtyPreservesReplayState)
{
    FakeReplayGPUContext gpu_ctx;
    ForwardGraphCache cache;
    ASSERT_TRUE(cache.segment_cache.ensureCaptureStream(&gpu_ctx));
    void *stream = cache.segment_cache.capture_stream;

    cache.segment_cache.initialized = true;
    cache.segment_cache.needs_capture = false;
    cache.gpu_stream_applied = true;
    cache.applied_stream = stream;
    cache.phase3_active = true;
    cache.graph_replay_live_state_epoch = 42;

    cache.markGPUStreamBindingsDirty();

    EXPECT_EQ(cache.segment_cache.capture_stream, stream);
    EXPECT_TRUE(cache.segment_cache.initialized);
    EXPECT_FALSE(cache.segment_cache.needs_capture);
    EXPECT_FALSE(cache.gpu_stream_applied);
    EXPECT_EQ(cache.applied_stream, nullptr);
    EXPECT_TRUE(cache.phase3_active);
    EXPECT_EQ(cache.graph_replay_live_state_epoch, 42u);
}

TEST(Test__ForwardGraphCache, MarkReplayStateSafeForLiveEpochStampsPreservedCapture)
{
    ForwardGraphCache cache;
    cache.segment_cache.initialized = true;
    cache.segment_cache.needs_capture = false;
    cache.graph_replay_live_state_epoch = 17;

    cache.markReplayStateSafeForLiveEpoch(23);

    EXPECT_EQ(cache.graph_replay_live_state_epoch, 23u);
    EXPECT_TRUE(cache.segment_cache.initialized);
    EXPECT_FALSE(cache.segment_cache.needs_capture);
}

TEST(Test__ForwardGraphCache, RequestResetPreservesSegmentedReplayAndDemotesWarmupPrefill)
{
    ForwardGraphCache cache;
    cache.segment_cache.initialized = true;
    cache.segment_cache.needs_capture = false;
    cache.segment_cache.decode_step = 9;
    cache.gpu_stream_applied = true;
    cache.applied_stream = reinterpret_cast<void *>(0x4321);
    cache.gpu_graph_update_failures = 2;
    cache.phase3_active = true;
    cache.graph_replay_live_state_epoch = 17;
    cache.last_prefill_graph_observation.valid = true;
    cache.last_prefill_graph_observation.bucket_seq_len = 600;
    cache.last_prefill_graph_observation.domain_id = "continuation";
    cache.last_prefill_graph_observation.participant_id = 1;
    cache.last_prefill_graph_observation.capture_phase = "replay";

    PrefillGraphConfig prefill_config;
    prefill_config.enabled = true;
    prefill_config.minimum_padded_bucket_seq_len = 1;
    cache.prefill_graph_cache = std::make_unique<PrefillGraphCache>(prefill_config);
    PrefillGraphCacheKey prefill_key;
    prefill_key.seq_len = 64;
    prefill_key.device_id = DeviceId::cuda(0);
    cache.prefill_graph_cache->markWarmedUp(prefill_key);
    ASSERT_EQ(cache.prefill_graph_cache->phase(prefill_key), PrefillGraphPhase::Warmup);

    cache.resetSessionStatePreservingGraphReplay();

    EXPECT_TRUE(cache.segment_cache.initialized)
        << "Replay-safe decode/verifier cached graph captures should stay hot across request reset.";
    EXPECT_FALSE(cache.segment_cache.needs_capture);
    EXPECT_EQ(cache.segment_cache.decode_step, 9u);
    EXPECT_FALSE(cache.gpu_stream_applied)
        << "Stage stream bindings must be dirtied so dynamic params rebind an explicit capture stream.";
    EXPECT_EQ(cache.applied_stream, nullptr);
    EXPECT_EQ(cache.gpu_graph_update_failures, 0);
    EXPECT_TRUE(cache.phase3_active);
    EXPECT_EQ(cache.graph_replay_live_state_epoch, 0u)
        << "Request reset clears live-state epoch stamps; only version-safe caches may use this path.";
    EXPECT_TRUE(cache.last_prefill_graph_observation.valid)
        << "The retained segmented executable needs its durable probe identity after reset.";
    EXPECT_EQ(cache.last_prefill_graph_observation.capture_phase, "replay");
    EXPECT_EQ(cache.last_prefill_graph_observation.domain_id, "continuation");
    EXPECT_EQ(cache.prefill_graph_cache->phase(prefill_key), PrefillGraphPhase::Initialized)
        << "A warmed prefill bucket has no executable graph, so request reset must drop request arming "
           "while preserving lazy stage/kernel initialization for strict re-capture preflight.";
    EXPECT_EQ(cache.prefill_graph_cache->initializedCount(prefill_key), 1u);
}

/**
 * @brief A request reset keeps the identity needed to observe a Ready prefill graph.
 *
 * The executable is keyed by more than its bucket size.  Domain, participant,
 * placement epoch, and topology signature must remain available to the runtime
 * probe after request-local data is cleared, or readiness diagnostics query a
 * different default key and spuriously recapture the retained graph.
 */
TEST(Test__ForwardGraphCache, RequestResetPreservesReadyPrefillProbeIdentity)
{
    FakeReplayGPUContext gpu_ctx;
    ForwardGraphCache cache;

    PrefillGraphConfig prefill_config;
    prefill_config.enabled = true;
    prefill_config.minimum_padded_bucket_seq_len = 1;
    cache.prefill_graph_cache =
        std::make_unique<PrefillGraphCache>(prefill_config);

    PrefillGraphCacheKey key;
    key.seq_len = 600;
    key.device_id = DeviceId::cuda(0);
    key.domain_id = "continuation";
    key.participant_id = 1;
    key.placement_epoch = 7;
    key.topology_signature = 0x12345678u;
    cache.prefill_graph_cache->markWarmedUp(key);
    ASSERT_TRUE(cache.prefill_graph_cache->captureAndInstantiate(
        key,
        &gpu_ctx,
        gpu_ctx.defaultStream(),
        []() { return true; }));
    ASSERT_TRUE(cache.prefill_graph_cache->launch(key));
    ASSERT_EQ(cache.prefill_graph_cache->phase(key), PrefillGraphPhase::Ready);

    cache.last_prefill_graph_observation.valid = true;
    cache.last_prefill_graph_observation.bucket_seq_len = key.seq_len;
    cache.last_prefill_graph_observation.domain_id = key.domain_id;
    cache.last_prefill_graph_observation.participant_id = key.participant_id;
    cache.last_prefill_graph_observation.placement_epoch = key.placement_epoch;
    cache.last_prefill_graph_observation.topology_signature =
        key.topology_signature;
    cache.last_prefill_graph_observation.capture_phase = "replay";

    cache.resetSessionStatePreservingGraphReplay();

    EXPECT_EQ(cache.prefill_graph_cache->phase(key), PrefillGraphPhase::Ready);
    EXPECT_TRUE(cache.prefill_graph_cache->hasGraph(key));
    EXPECT_EQ(cache.prefill_graph_cache->replayCount(key), 1u);
    EXPECT_TRUE(cache.last_prefill_graph_observation.valid);
    EXPECT_EQ(cache.last_prefill_graph_observation.domain_id, key.domain_id);
    EXPECT_EQ(
        cache.last_prefill_graph_observation.participant_id,
        key.participant_id);
    EXPECT_EQ(
        cache.last_prefill_graph_observation.topology_signature,
        key.topology_signature);
}

TEST(Test__ForwardGraphCache, ReplayStateEpochClearsOnStateInvalidatingResets)
{
    ForwardGraphCache cache;
    cache.graph_replay_live_state_epoch = 17;
    cache.phase3_active = true;

    cache.resetReplayStateAfterWorkspaceRebind();
    EXPECT_EQ(cache.graph_replay_live_state_epoch, 0u);
    EXPECT_FALSE(cache.phase3_active);

    cache.graph_replay_live_state_epoch = 23;
    cache.valid = true;
    cache.resetSessionState();
    EXPECT_EQ(cache.graph_replay_live_state_epoch, 0u);

    cache.graph_replay_live_state_epoch = 29;
    cache.valid = true;
    cache.invalidate();
    EXPECT_EQ(cache.graph_replay_live_state_epoch, 0u);
    EXPECT_FALSE(cache.valid);
}

TEST(Test__ForwardGraphCache, LiveStateEpochRecaptureAppliesToReadyVersionedDecode)
{
    ForwardGraphCache cache;
    cache.segment_cache.initialized = true;
    cache.segment_cache.needs_capture = false;
    cache.graph_replay_live_state_epoch = 7;

    EXPECT_TRUE(cache.requiresLiveStateEpochRecapture(
        /*live_state_versioned_context=*/true,
        /*graph_replay_allowed=*/true,
        /*live_state_epoch=*/8));
    EXPECT_FALSE(cache.requiresLiveStateEpochRecapture(
        /*live_state_versioned_context=*/true,
        /*graph_replay_allowed=*/true,
        /*live_state_epoch=*/7));
    EXPECT_FALSE(cache.requiresLiveStateEpochRecapture(
        /*live_state_versioned_context=*/false,
        /*graph_replay_allowed=*/true,
        /*live_state_epoch=*/8))
        << "Single-row decode captures are version-safe and only need fresh dynamic metadata.";
    EXPECT_FALSE(cache.requiresLiveStateEpochRecapture(
        /*live_state_versioned_context=*/true,
        /*graph_replay_allowed=*/false,
        /*live_state_epoch=*/8));

    cache.segment_cache.needs_capture = true;
    EXPECT_FALSE(cache.requiresLiveStateEpochRecapture(
        /*live_state_versioned_context=*/true,
        /*graph_replay_allowed=*/true,
        /*live_state_epoch=*/8))
        << "A graph queued for capture does not need an extra recapture reset.";

    cache.segment_cache.needs_capture = false;
    cache.segment_cache.initialized = false;
    EXPECT_FALSE(cache.requiresLiveStateEpochRecapture(
        /*live_state_versioned_context=*/true,
        /*graph_replay_allowed=*/true,
        /*live_state_epoch=*/8));

    cache.segment_cache.initialized = true;
    cache.graph_replay_live_state_epoch = 0;
    EXPECT_FALSE(cache.requiresLiveStateEpochRecapture(
        /*live_state_versioned_context=*/true,
        /*graph_replay_allowed=*/true,
        /*live_state_epoch=*/8))
        << "Unstamped captures are handled by existing reset paths.";
}

TEST(Test__ForwardReplayStatePolicy, CorrectionReplayPreservesSingleTokenDecodeCaches)
{
    ForwardGraphSignature single_token_decode;
    single_token_decode.decode = true;
    single_token_decode.seq_len = 1;
    single_token_decode.batch_size = 1;
    single_token_decode.all_position_logits = false;

    ForwardGraphSignature ordinary_decode = single_token_decode;
    ordinary_decode.seq_len = 2;

    ForwardGraphSignature all_position_verifier = single_token_decode;
    all_position_verifier.all_position_logits = true;
    ForwardGraphSignature multirow_all_position_verifier = all_position_verifier;
    multirow_all_position_verifier.seq_len = 3;

    ForwardGraphSignature prefill;
    prefill.decode = false;
    ForwardGraphSignature bucketed_prefill = prefill;
    bucketed_prefill.is_bucketed_prefill = true;

    EXPECT_EQ(classifyForwardReplayStateCache(single_token_decode),
              ForwardReplayStateCacheClass::SingleTokenOrdinaryDecode);
    EXPECT_EQ(classifyForwardReplayStateCache(ordinary_decode),
              ForwardReplayStateCacheClass::OrdinaryDecode);
    EXPECT_EQ(classifyForwardReplayStateCache(all_position_verifier),
              ForwardReplayStateCacheClass::AllPositionVerifier);
    EXPECT_TRUE(isLiveStateVersionedReplayCache(ordinary_decode));
    EXPECT_FALSE(isLiveStateVersionedReplayCache(single_token_decode));
    EXPECT_FALSE(isLiveStateVersionedReplayCache(all_position_verifier));
    EXPECT_FALSE(isLiveStateVersionedReplayCache(multirow_all_position_verifier))
        << "All-position verifier replay publishes row-local state through workspace-manager-owned capture slots "
           "and refreshes row metadata before every launch.";
    EXPECT_EQ(classifyForwardReplayStateCache(prefill),
              ForwardReplayStateCacheClass::ExactPrefill);
    EXPECT_EQ(classifyForwardReplayStateCache(bucketed_prefill),
              ForwardReplayStateCacheClass::BucketedPrefill);

    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::MTPCorrectionReplayBoundary,
                  classifyForwardReplayStateCache(single_token_decode)),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "One-token condition decode updates token/position metadata before replay and reads stable live-state buffers.";
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::MTPCorrectionReplayBoundary,
                  ordinary_decode),
              ForwardReplayStateAction::ResetReplayState)
        << "Multi-token ordinary decode remains conservative until a versioned state contract proves it safe.";
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::MTPCorrectionReplayBoundary,
                  all_position_verifier),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "Single-row verifier captures do not carry row-local multi-token state progression.";
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::MTPCorrectionReplayBoundary,
                  multirow_all_position_verifier),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "Multi-row verifier captures stay warm across publication; stage capture slots and "
           "GPU event handoff carry the freshness contract.";
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::MTPCorrectionReplayBoundary,
                  classifyForwardReplayStateCache(prefill)),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams);
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::MTPCorrectionReplayBoundary,
                  bucketed_prefill),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams);

    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::GeneralLiveStateMutation,
                  classifyForwardReplayStateCache(all_position_verifier)),
              ForwardReplayStateAction::ResetReplayState)
        << "Only typed correction/restore boundaries may preserve verifier replay state.";
}

TEST(Test__ForwardReplayStatePolicy, PrefixRestorePreservesStableDeviceOwnedGraphClasses)
{
    ForwardGraphSignature single_token_decode;
    single_token_decode.decode = true;
    single_token_decode.seq_len = 1;
    single_token_decode.batch_size = 1;

    ForwardGraphSignature multi_token_decode = single_token_decode;
    multi_token_decode.seq_len = 4;

    ForwardGraphSignature all_position_verifier = multi_token_decode;
    all_position_verifier.all_position_logits = true;

    ForwardGraphSignature exact_prefill;
    exact_prefill.decode = false;

    EXPECT_EQ(
        chooseForwardReplayStateAction(
            ForwardReplayStateMutationKind::PrefixCheckpointRestore,
            single_token_decode),
        ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "Restored single-token decode reads stable canonical KV/recurrent "
           "buffers after waiting for the restore event.";
    EXPECT_EQ(
        chooseForwardReplayStateAction(
            ForwardReplayStateMutationKind::PrefixCheckpointRestore,
            all_position_verifier),
        ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "Verifier row slots and launch metadata are refreshed before replay.";
    EXPECT_EQ(
        chooseForwardReplayStateAction(
            ForwardReplayStateMutationKind::PrefixCheckpointRestore,
            exact_prefill),
        ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "Fixed prefill captures consume restored state through stable device "
           "addresses.";
    EXPECT_EQ(
        chooseForwardReplayStateAction(
            ForwardReplayStateMutationKind::PrefixCheckpointRestore,
            multi_token_decode),
        ForwardReplayStateAction::ResetReplayState)
        << "Multi-token ordinary decode remains explicitly live-state-versioned.";
}

TEST(Test__ForwardReplayStatePolicy, RequestBoundaryPreservesOnlyReplaySafeDecodeClasses)
{
    ForwardGraphSignature single_token_decode;
    single_token_decode.decode = true;
    single_token_decode.seq_len = 1;
    single_token_decode.batch_size = 1;

    ForwardGraphSignature ordinary_decode = single_token_decode;
    ordinary_decode.seq_len = 2;

    ForwardGraphSignature all_position_verifier = ordinary_decode;
    all_position_verifier.all_position_logits = true;

    ForwardGraphSignature prefill;
    prefill.decode = false;
    ForwardGraphSignature bucketed_prefill = prefill;
    bucketed_prefill.is_bucketed_prefill = true;

    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::RequestBoundaryStateReset,
                  single_token_decode),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "Single-token decode uses stable device buffers and refreshed token/position metadata.";
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::RequestBoundaryStateReset,
                  all_position_verifier),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "All-position verifier rows publish through device-owned speculative slots.";
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::RequestBoundaryStateReset,
                  ordinary_decode),
              ForwardReplayStateAction::ResetReplayState)
        << "Multi-token ordinary decode is still live-state-versioned.";
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::RequestBoundaryStateReset,
                  prefill),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "Exact prefill keeps the captured parity/serving fast path; monolithic prefill graph-cache executables reset separately.";
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::RequestBoundaryStateReset,
                  bucketed_prefill),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "Bucketed prefill replay remains warm while request-local graph-cache entries are demoted.";
}

TEST(Test__ForwardReplayStatePolicy, RequestBoundaryPreservesReplaySafeDecodeCachesWithCollectives)
{
    ForwardGraphSignature single_token_decode;
    single_token_decode.decode = true;
    single_token_decode.seq_len = 1;
    single_token_decode.batch_size = 1;

    ForwardGraphSignature all_position_verifier = single_token_decode;
    all_position_verifier.all_position_logits = true;

    ForwardGraphSignature prefill;
    prefill.decode = false;

    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::RequestBoundaryStateReset,
                  single_token_decode),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams);
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::RequestBoundaryStateReset,
                  all_position_verifier),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "A captured NCCL/RCCL node is part of the immutable homogeneous graph; "
           "request reset changes device-owned contents, not graph identity.";
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::RequestBoundaryStateReset,
                  prefill),
              ForwardReplayStateAction::PreserveReplayStateAndRebindStreams)
        << "Prefill also retains its stable-address graph across request reset.";

    ForwardGraphSignature multi_token_decode = single_token_decode;
    multi_token_decode.seq_len = 4;
    EXPECT_EQ(chooseForwardReplayStateAction(
                  ForwardReplayStateMutationKind::RequestBoundaryStateReset,
                  multi_token_decode),
              ForwardReplayStateAction::ResetReplayState)
        << "Only live-state-versioned multi-row ordinary decode recaptures; "
           "collective presence does not alter the ownership policy.";
}

TEST(Test__ForwardGraphCache, InvalidateDestroysSegmentCaptureStream)
{
    FakeReplayGPUContext gpu_ctx;
    ForwardGraphCache cache;
    ASSERT_TRUE(cache.segment_cache.ensureCaptureStream(&gpu_ctx));

    cache.invalidate();

    EXPECT_EQ(cache.segment_cache.capture_stream, nullptr);
    EXPECT_EQ(gpu_ctx.destroy_stream_calls_, 1);
}

TEST(Test__GraphSegmentCache, DeviceLoopTemplateRequiresOneCompleteReplayUnit)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "first", true);
    addFakeSegmentStage(graph, "second", true);
    graph.addDependency("second", "first");

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));

    DeviceGraphExecutor::GraphSegment segment;
    segment.stage_names = {"first", "second"};
    segment.capturable = true;
    segment.capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
    cache.segments.push_back(std::move(segment));
    cache.initialized = true;
    cache.needs_capture = false;

    std::string error;
    const auto view = cache.deviceLoopGraphTemplate(graph, &error);
    ASSERT_TRUE(view.has_value()) << error;
    EXPECT_EQ(view->capture, cache.segments.front().capture.get());
    EXPECT_EQ(view->stream, cache.capture_stream);
    EXPECT_EQ(view->stage_count, 2u);

    cache.needs_capture = true;
    EXPECT_FALSE(cache.deviceLoopGraphTemplate(graph, &error));
    EXPECT_EQ(error, "graph cache is not replay-ready");
    cache.needs_capture = false;

    cache.segments.front().stage_names.pop_back();
    EXPECT_FALSE(cache.deviceLoopGraphTemplate(graph, &error));
    EXPECT_EQ(
        error,
        "captured replay unit does not cover the complete source graph");

    cache.segments.front().stage_names = {"first", "second"};
    cache.segments.emplace_back();
    EXPECT_FALSE(cache.deviceLoopGraphTemplate(graph, &error));
    EXPECT_EQ(error, "graph is segmented: replay_units=2");
}

/** @test A fully native composed transaction exports its parent, never an incomplete child. */
TEST(Test__GraphSegmentCache, DeviceLoopTemplateExportsOnlyTheCompleteNativeParent)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "commit", true);
    FakeReplayGPUContext gpu;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu));
    cache.graph_replay_plan_policy = DeviceGraphExecutor::GraphReplayPlanPolicy::RequireRetainedParentComposition;
    cache.initialized = true;
    cache.needs_capture = false;
    cache.segments.emplace_back();
    auto &child = cache.segments.front();
    child.stage_names = {"commit"};
    child.capturable = true;
    child.capture = std::make_unique<FakeReplayGraphCapture>(cache.capture_stream, false);
    cache.retained_parent_capture = std::make_unique<FakeReplayGraphCapture>(cache.capture_stream, true, 5);
    auto &plan = cache.retained_composed_parent_replay;
    plan.graph = &graph;
    plan.topology_generation = graph.topologyGeneration();
    plan.child_unit_count = 1;
    plan.stages = {graph.getNode("commit")->stage.get()};
    plan.stage_variant_signatures = {plan.stages.front()->graphCaptureVariantSignature()};
    const auto sealed = plan;
    std::string error;
    const auto exported = cache.deviceLoopGraphTemplate(graph, &error);
    ASSERT_TRUE(exported) << error;
    EXPECT_EQ(exported->capture, cache.retained_parent_capture.get());
    EXPECT_NE(exported->capture, child.capture.get());
    EXPECT_EQ(exported->captured_node_count, 5u);
    for (int defect = 0; defect < 9; ++defect)
    {
        SCOPED_TRACE(defect);
        switch (defect)
        {
        case 0: ++plan.topology_generation; break;
        case 1: ++plan.snapshot_configuration_epoch; break;
        case 2: ++plan.capture_variant_signature; break;
        case 3: ++plan.child_unit_count; break;
        case 4: plan.stages.front() = nullptr; break;
        case 5: ++plan.stage_variant_signatures.front(); break;
        case 6: plan.concurrent_ticket_service_segment_indices = {0}; break;
        case 7: child.capturable = false; break;
        case 8: child.stage_names = {"foreign_stage"}; break;
        }
        EXPECT_FALSE(cache.deviceLoopGraphTemplate(graph, &error));
        EXPECT_FALSE(error.empty());
        plan = sealed;
        child.capturable = true;
        child.stage_names = {"commit"};
        ASSERT_TRUE(cache.deviceLoopGraphTemplate(graph, &error)) << error;
    }
    child.capture->instantiate();
    EXPECT_FALSE(cache.deviceLoopGraphTemplate(graph, &error)) << "Source children must remain graph-only";
}

TEST(Test__GraphSegmentCache,
     RetainedCaptureUnitTemplatesPreserveEveryCapturedUnitInGraphOrder)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "prefix", true);
    addFakeSegmentStage(graph, "dispatch", true);
    addFakeSegmentStage(graph, "return", true);
    graph.addDependency("dispatch", "prefix");
    graph.addDependency("return", "dispatch");

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));

    DeviceGraphExecutor::GraphSegment prefix;
    prefix.stage_names = {"prefix", "dispatch"};
    prefix.capturable = true;
    prefix.capture_wave_ordinal = 3u;
    prefix.capture_wave_identity = "mapped_dispatch";
    prefix.capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
    cache.segments.push_back(std::move(prefix));

    DeviceGraphExecutor::GraphSegment returned;
    returned.stage_names = {"return"};
    returned.capturable = true;
    returned.capture_wave_ordinal = 4u;
    returned.capture_wave_identity = "mapped_return";
    returned.capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
    cache.segments.push_back(std::move(returned));
    cache.initialized = true;
    cache.needs_capture = false;

    std::string error;
    const auto views = cache.retainedCaptureUnitTemplates(graph, &error);
    ASSERT_TRUE(views.has_value()) << error;
    ASSERT_EQ(views->size(), 2u);
    EXPECT_EQ((*views)[0].capture, cache.segments[0].capture.get());
    EXPECT_EQ((*views)[0].stream, cache.capture_stream);
    EXPECT_EQ((*views)[0].stage_names.size(), 2u);
    EXPECT_EQ((*views)[0].stage_names.front(), "prefix");
    EXPECT_EQ((*views)[0].capture_wave_ordinal, 3u);
    EXPECT_EQ((*views)[0].capture_wave_identity, "mapped_dispatch");
    EXPECT_EQ((*views)[1].stage_names.size(), 1u);
    EXPECT_EQ((*views)[1].stage_names.front(), "return");
    EXPECT_EQ((*views)[1].capture_wave_ordinal, 4u);
}

TEST(Test__GraphSegmentCache,
     RetainedCaptureUnitTemplatesRejectManualOrIncompletePlans)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "captured", true);
    addFakeSegmentStage(graph, "boundary", true);
    graph.addDependency("boundary", "captured");

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));

    DeviceGraphExecutor::GraphSegment captured;
    captured.stage_names = {"captured"};
    captured.capturable = true;
    captured.capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
    cache.segments.push_back(std::move(captured));

    DeviceGraphExecutor::GraphSegment manual;
    manual.stage_names = {"boundary"};
    manual.capturable = false;
    cache.segments.push_back(std::move(manual));
    cache.initialized = true;
    cache.needs_capture = false;

    std::string error;
    EXPECT_FALSE(cache.retainedCaptureUnitTemplates(graph, &error));
    EXPECT_EQ(
        error,
        "retained capture plan contains a manual replay unit at index 1");

    cache.segments.pop_back();
    EXPECT_FALSE(cache.retainedCaptureUnitTemplates(graph, &error));
    EXPECT_EQ(
        error,
        "retained capture units do not cover the complete source graph in execution order");
}

TEST(Test__GraphSegmentCache,
     AlternatingCaptureHandoffsUseDistinctDirectionalEventsWithoutStreamSync)
{
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    void *const external_stream = gpu_ctx.defaultStream();
    ASSERT_NE(external_stream, cache.capture_stream);

    ASSERT_TRUE(cache.orderCaptureStreamAfter(&gpu_ctx, external_stream));
    ASSERT_TRUE(cache.orderStreamAfterCapture(&gpu_ctx, external_stream));
    ASSERT_TRUE(cache.orderCaptureStreamAfter(&gpu_ctx, external_stream));
    ASSERT_TRUE(cache.orderStreamAfterCapture(&gpu_ctx, external_stream));

    EXPECT_EQ(gpu_ctx.events_created_, 2)
        << "Input and output handoffs need stable, non-aliasing event identities.";
    EXPECT_NE(cache.sync_event, cache.capture_input_event)
        << "A later reverse-direction record must not retarget a queued wait.";
    EXPECT_EQ(gpu_ctx.events_recorded_, 4);
    EXPECT_EQ(gpu_ctx.events_waited_, 4);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);
}

TEST(Test__GraphSegmentCache, DeviceLoopTemplateRejectsExternalReplayPreparation)
{
    ComputeGraph graph;
    addFakeGraphLaunchPrepStage(
        graph,
        "host_metadata",
        DeviceId::cuda(0),
        GraphLaunchPreparationPolicy::CaptureAndReplay);

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.segments.emplace_back();
    cache.segments.front().stage_names = {"host_metadata"};
    cache.segments.front().capturable = true;
    cache.segments.front().capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
    cache.initialized = true;
    cache.needs_capture = false;

    std::string error;
    EXPECT_FALSE(cache.deviceLoopGraphTemplate(graph, &error));
    EXPECT_EQ(
        error,
        "stage requires external preparation before every replay: host_metadata");
}

TEST(Test__GraphSegmentCache, HeterogeneousBoundaryPolicyAdmitsNamedSparseBoundary)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "before", true);
    addFakeSegmentStage(
        graph,
        "sparse_dispatch",
        true,
        true,
        ComputeStageType::COPY,
        false,
        false,
        false,
        nullptr,
        DeviceId::cpu(),
        true);
    addFakeSegmentStage(graph, "after", true);
    graph.addDependency("sparse_dispatch", "before");
    graph.addDependency("after", "sparse_dispatch");

    std::unordered_set<std::string> collective_nodes = {"sparse_dispatch"};
    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphCaptureController::buildCapturePlan(
        graph,
        cache,
        &collective_nodes,
        /*has_collective_nodes=*/true,
        /*collectives_graph_capturable=*/false,
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            AllowHeterogeneousBoundarySegmentation);

    ASSERT_EQ(cache.segments.size(), 3u);
    EXPECT_TRUE(cache.segments[0].capturable);
    EXPECT_EQ(cache.segments[0].stage_names, std::vector<std::string>({"before"}));
    EXPECT_FALSE(cache.segments[1].capturable);
    EXPECT_EQ(cache.segments[1].stage_names, std::vector<std::string>({"sparse_dispatch"}));
    EXPECT_TRUE(cache.segments[2].capturable);
    EXPECT_EQ(cache.segments[2].stage_names, std::vector<std::string>({"after"}));
}

/** @test Work appended after a model's terminal keeps the ticket contract at the end of the graph, in both kinds of graph. */
TEST(Test__ForwardGraphTypes, AppendedTerminalKeepsTheTransactionContractLast)
{
    for (const bool ticketed : {false, true})
    {
        SCOPED_TRACE(ticketed);
        ComputeGraph graph;
        const auto add = [&](const char *name) {
            addFakeSegmentStage(graph, name, true, false, ComputeStageType::COPY, false, false, false, nullptr, DeviceId::cuda(0));
        };
        add("logits");
        graph.setTerminalNode("logits");
        if (ticketed)
        {
            graph.setHeterogeneousTicketUnitContract("logits", GraphHeterogeneousTicketUnitContract{
                .identity = "transaction", .disposition = GraphHeterogeneousTicketUnitDisposition::TransactionTerminal});
            graph.setNativeCaptureEnvelope(GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction);
        }
        // Drafter context after the logits, then the placement release after the context.
        add("drafter_context");
        graph.addDependency("drafter_context", "logits");
        graph.advanceTerminal("logits", "drafter_context");
        add("release");
        graph.addDependency("release", "drafter_context");
        graph.advanceTerminal("drafter_context", "release");
        EXPECT_EQ(graph.terminalNode(), "release");
        for (const char *name : {"logits", "drafter_context"})
            EXPECT_FALSE(graph.getNode(name)->heterogeneous_ticket_unit_contract.has_value()) << name;
        EXPECT_EQ(graph.getNode("release")->heterogeneous_ticket_unit_contract.has_value(), ticketed);
        EXPECT_THROW(graph.advanceTerminal("logits", "drafter_context"), std::logic_error);
    }
}

/** @test A stage graph that never named its terminal (a pipeline head with a host tail) accepts an appended placement release. */
TEST(Test__ForwardGraphTypes, AppendedTerminalReplacesAnImplicitLeaf)
{
    ComputeGraph graph;
    const auto add = [&](const char *name) {
        addFakeSegmentStage(graph, name, true, false, ComputeStageType::COPY, false, false, false, nullptr, DeviceId::cuda(0));
    };
    add("hidden");
    const auto prior = graph.terminalNode();
    ASSERT_EQ(prior, "hidden");
    // The caller appends its boundaries before it moves the terminal, exactly as the placement decorator does.
    add("acquire");
    add("release");
    graph.addDependency("hidden", "acquire");
    graph.addDependency("release", "hidden");
    ASSERT_NE(graph.terminalNode(), prior);
    EXPECT_NO_THROW(graph.advanceTerminal(prior, "release"));
    EXPECT_EQ(graph.terminalNode(), "release");
    EXPECT_THROW(graph.advanceTerminal(prior, "acquire"), std::logic_error);
}

/** @test A runtime sum is recorded directly only when its whole domain records together; a host boundary never is. */
TEST(Test__ForwardGraphTypes, DirectRecordingAdmitsRuntimeCollectivesOnlyWithADomain)
{
    TPAllreduceStage::Params params;
    params.device_id = DeviceId::cuda(0);
    const TPAllreduceStage sum(params);
    ASSERT_TRUE(sum.isCollectiveStage());
    ASSERT_FALSE(sum.isParticipantLocalCapturedTransfer());
    EXPECT_FALSE(DeviceGraphExecutor::admitsDirectRecording(sum, false));
    EXPECT_TRUE(DeviceGraphExecutor::admitsDirectRecording(sum, true));
    ComputeGraph graph;
    addFakeSegmentStage(graph, "local", true, false, ComputeStageType::COPY, false, false, false, nullptr, DeviceId::cuda(0));
    EXPECT_TRUE(DeviceGraphExecutor::admitsDirectRecording(*graph.getNode("local")->stage, false));
}

/**
 * @brief A captured control decorator moves the ticket terminal atomically.
 *
 * Model construction first seals the logical tensor producer. ExpertOverlay
 * then appends a control-only release after every prior leaf. The graph must
 * move both its explicit terminal and the heterogeneous transaction contract
 * to that release, leaving the tensor producer unannotated.
 */
TEST(Test__GraphSegmentCache,
     HeterogeneousTicketTerminalMovesToCapturedControlLeaf)
{
    ComputeGraph graph;
    addFakeSegmentStage(
        graph, "logical_output", true, false, ComputeStageType::LM_HEAD,
        false, false, false, nullptr, DeviceId::rocm(0));
    graph.setTerminalNode("logical_output");
    graph.setHeterogeneousTicketUnitContract(
        "logical_output",
        GraphHeterogeneousTicketUnitContract{
            .identity = "heterogeneous_ticket_transaction_terminal",
            .disposition = GraphHeterogeneousTicketUnitDisposition::
                TransactionTerminal,
        });
    graph.setNativeCaptureEnvelope(
        GraphNativeCaptureEnvelope::
            HeterogeneousTicketFollowerTransaction);

    addFakeSegmentStage(
        graph, "epoch_release", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::rocm(0));
    graph.addDependency("epoch_release", "logical_output");
    const std::uint64_t generation_before = graph.topologyGeneration();

    EXPECT_NO_THROW(graph.moveHeterogeneousTicketTransactionTerminal(
        "logical_output", "epoch_release"));
    EXPECT_GT(graph.topologyGeneration(), generation_before);
    EXPECT_EQ(graph.terminalNode(), "epoch_release");

    const ComputeNode *const logical_output =
        graph.getNode("logical_output");
    const ComputeNode *const epoch_release = graph.getNode("epoch_release");
    ASSERT_NE(logical_output, nullptr);
    ASSERT_NE(epoch_release, nullptr);
    EXPECT_FALSE(
        logical_output->heterogeneous_ticket_unit_contract.has_value());
    ASSERT_TRUE(
        epoch_release->heterogeneous_ticket_unit_contract.has_value());
    EXPECT_EQ(
        epoch_release->heterogeneous_ticket_unit_contract->identity,
        "heterogeneous_ticket_transaction_terminal");
    EXPECT_EQ(
        epoch_release->heterogeneous_ticket_unit_contract->disposition,
        GraphHeterogeneousTicketUnitDisposition::TransactionTerminal);
}

/** @test An early CPU packet and the local FFN keep one captured producer and the original ingress. */
TEST(Test__GraphSegmentCache, HeterogeneousTicketMappedSharedFFNOrdering)
{
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        for (const bool authority : {true, false})
        {
            SCOPED_TRACE(device.toString());
            SCOPED_TRACE(authority);
            ComputeGraph graph;
            const auto add_gpu = [&](const std::string &name, ComputeStageType type) {
                addFakeSegmentStage(graph, name, true, false, type, false, false, false, nullptr, device);
            };
            add_gpu("router", ComputeStageType::COPY);
            if (authority)
            {
                add_gpu("packet", ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_PACK);
                auto *packet = dynamic_cast<FakeSegmentStage *>(graph.getNode("packet")->stage.get());
                ASSERT_NE(packet, nullptr);
                packet->collective_authority_ = CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
                graph.addDependency("packet", "router");
            }
            add_gpu("routed", ComputeStageType::MOE_PROJECTION_PHASE);
            graph.addDependency("routed", authority ? "packet" : "router");
            if (authority)
            {
                addFakeSegmentStage(graph, "cpu_service", false, true, ComputeStageType::COPY,
                    false, false, false, nullptr, DeviceId::cpu(), true);
                graph.addDependency("cpu_service", "routed");
            }
            add_gpu("shared", ComputeStageType::MOE_SHARED_EXPERT_FFN);
            graph.addDependency("shared", "router");
            add_gpu("ingress", ComputeStageType::COPY);
            graph.addDependency("ingress", authority ? "cpu_service" : "routed");
            graph.addDependency("ingress", "shared");
            graph.setNativeCaptureEnvelope(authority
                ? GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction
                : GraphNativeCaptureEnvelope::HeterogeneousTicketFollowerTransaction);
            graph.setHeterogeneousTicketUnitContract("routed", {.identity = "original_cpu_cutpoint"});
            graph.setTerminalNode("ingress");
            graph.setHeterogeneousTicketUnitContract("ingress", {
                .identity = "original_terminal",
                .disposition = GraphHeterogeneousTicketUnitDisposition::TransactionTerminal});

            EXPECT_THROW(orderMappedDecodeSharedFFN(graph, "shared", std::nullopt, "ingress"),
                std::invalid_argument);
            ASSERT_NO_THROW(orderMappedDecodeSharedFFN(graph, "shared",
                authority ? std::optional<std::string>{"packet"} : std::nullopt, "routed"));
            DeviceGraphExecutor::GraphSegmentCache cache;
            const auto collectives = graph.collectiveNodeNames();
            ASSERT_NO_THROW(DeviceGraphCaptureController::buildCapturePlan(graph, cache, &collectives,
                false, false, DeviceGraphExecutor::GraphReplayPlanPolicy::AllowHeterogeneousBoundarySegmentation));
            ASSERT_EQ(cache.segments.size(), authority ? 3u : 2u);
            ASSERT_TRUE(cache.segments.front().capturable);
            const auto &producer = cache.segments.front().stage_names;
            const auto shared = std::find(producer.begin(), producer.end(), "shared");
            ASSERT_NE(shared, producer.end());
            EXPECT_LT(shared, std::find(producer.begin(), producer.end(), "routed"));
            if (authority)
            {
                EXPECT_LT(std::find(producer.begin(), producer.end(), "packet"), shared);
                EXPECT_FALSE(cache.segments[1].capturable);
                EXPECT_EQ(cache.segments[1].stage_names, std::vector<std::string>{"cpu_service"});
            }
            EXPECT_TRUE(cache.segments.back().capturable);
            EXPECT_EQ(cache.segments.back().stage_names, std::vector<std::string>{"ingress"});
        }
    }
}

/** @test Local program lowering preserves external ticket and collective ordering and capture cutpoints. */
TEST(Test__GraphSegmentCache, HeterogeneousTicketMappedLocalProgramContract)
{
    const auto device = DeviceId::cuda(0);
    const auto program = [&] { return std::make_unique<FakeSegmentStage>(device, true); };
    ComputeGraph graph;
    for (const char* name : {"hc", "router", "routed", "shared", "packet", "cutpoint", "ingress"})
        graph.addNode(name, program(), device);
    addFakeSegmentStage(graph, "cpu", false, true, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cpu(), true);
    graph.addDependency("router", "hc").addDependency("routed", "router")
        .addDependency("shared", "hc").addDependency("packet", "router")
        .addDependency("cutpoint", "routed").addDependency("cutpoint", "packet")
        .addDependency("cpu", "cutpoint").addDependency("ingress", "cpu")
        .addDependency("ingress", "shared");
    graph.setGraphCaptureWaveContract("router", {.identity = "route"});
    graph.setGraphCaptureWaveContract("routed", {.identity = "local"});
    graph.setGraphCaptureWaveContract("packet", {.identity = "transport"});

    const std::vector<std::string> members{"hc", "router", "routed", "shared"};
    const std::array exports{LocalRegionExport{"router", {"packet"}}, LocalRegionExport{"shared", {"ingress"}}};
    const auto policy = LocalRegionCapturePolicy::HeterogeneousTicketLocal;
    EXPECT_THROW(graph.replaceClosedLocalRegion(members, "routed", program(), exports, policy), std::invalid_argument);

    graph.setNativeCaptureEnvelope(GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction);
    graph.setHeterogeneousTicketUnitContract("cutpoint", {.identity = "cpu_cutpoint"});
    graph.setTerminalNode("ingress");
    graph.setHeterogeneousTicketUnitContract("ingress", {.identity = "terminal",
        .disposition = GraphHeterogeneousTicketUnitDisposition::TransactionTerminal});

    EXPECT_THROW(graph.replaceClosedLocalRegion(members, "routed", program(), exports), std::invalid_argument);
    EXPECT_THROW(graph.replaceClosedLocalRegion(
        {"hc", "router", "routed", "shared", "packet", "cutpoint"}, "routed", program(), {}, policy),
        std::invalid_argument);
    ASSERT_NO_THROW(graph.replaceClosedLocalRegion(members, "routed", program(), exports, policy));
    EXPECT_FALSE(graph.getNode("routed")->graph_capture_wave);
    EXPECT_EQ(graph.getNode("router"), nullptr);
    EXPECT_EQ(graph.getNode("packet")->graph_capture_wave->identity, "transport");
    EXPECT_EQ(graph.getNode("packet")->dependencies, std::vector<std::string>{"routed"});
    EXPECT_EQ(graph.getNode("cutpoint")->heterogeneous_ticket_unit_contract->identity, "cpu_cutpoint");
    EXPECT_EQ(graph.getNode("ingress")->heterogeneous_ticket_unit_contract->identity, "terminal");

    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_NO_THROW(DeviceGraphCaptureController::buildCapturePlan(graph, cache, nullptr, false, false,
        DeviceGraphExecutor::GraphReplayPlanPolicy::AllowHeterogeneousBoundarySegmentation));
    ASSERT_EQ(cache.segments.size(), 3u);
    EXPECT_EQ(cache.segments[0].stage_names, (std::vector<std::string>{"routed", "packet", "cutpoint"}));
    EXPECT_EQ(cache.segments[1].stage_names, std::vector<std::string>{"cpu"});
    EXPECT_EQ(cache.segments[2].stage_names, std::vector<std::string>{"ingress"});
}

/** @test A follower retains a cutpoint on its existing fused local producer. */
TEST(Test__GraphSegmentCache, HeterogeneousTicketMappedFollowerLocalProgramContract)
{
    const auto device = DeviceId::cuda(0);
    const auto program = [&] { return std::make_unique<FakeSegmentStage>(device, true); };
    ComputeGraph graph;
    for (const char* name : {"router", "routed", "ingress"})
        graph.addNode(name, program(), device);
    graph.addDependency("routed", "router").addDependency("ingress", "routed");
    graph.setNativeCaptureEnvelope(GraphNativeCaptureEnvelope::HeterogeneousTicketFollowerTransaction);
    graph.setGraphCaptureWaveContract("routed", {.identity = "local"});
    graph.setHeterogeneousTicketUnitContract("routed", {.identity = "cpu_cutpoint"});
    graph.setTerminalNode("ingress");
    graph.setHeterogeneousTicketUnitContract("ingress", {.identity = "terminal",
        .disposition = GraphHeterogeneousTicketUnitDisposition::TransactionTerminal});

    ASSERT_NO_THROW(graph.replaceClosedLocalRegion({"router", "routed"}, "routed", program(), {},
        LocalRegionCapturePolicy::HeterogeneousTicketLocal));
    ASSERT_TRUE(graph.getNode("routed")->heterogeneous_ticket_unit_contract);
    EXPECT_EQ(graph.getNode("routed")->heterogeneous_ticket_unit_contract->identity, "cpu_cutpoint");
    EXPECT_FALSE(graph.getNode("routed")->graph_capture_wave);
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_NO_THROW(DeviceGraphCaptureController::buildCapturePlan(graph, cache, nullptr, false, false,
        DeviceGraphExecutor::GraphReplayPlanPolicy::AllowHeterogeneousBoundarySegmentation));
    ASSERT_EQ(cache.segments.size(), 2u);
    EXPECT_EQ(cache.segments[0].stage_names, std::vector<std::string>{"routed"});
    EXPECT_EQ(cache.segments[1].stage_names, std::vector<std::string>{"ingress"});
}

/** @test HeterogeneousTicketLocal admits absorbing a GPU ticket publisher read by manual CPU host boundaries. */
TEST(Test__GraphSegmentCache, HeterogeneousTicketMappedLocalProgramManualHostTicketExportContract)
{
    const auto gpu0 = DeviceId::rocm(0);
    const auto gpu1 = DeviceId::rocm(1);
    const auto program = [&](DeviceId dev) { return std::make_unique<FakeSegmentStage>(dev, true); };

    // 1. Positive contract: Region 1 on GPU0 absorbs `ticket_publish` whose outside consumers are
    //    manual CPU dispatch stages on DeviceId::cpu() while preserving the BeforeManualBoundary cutpoint.
    {
        ComputeGraph graph;
        for (const char *name : {"hc", "router", "ticket_publish", "shared", "routed", "ingress"})
            graph.addNode(name, program(gpu0), gpu0);
        addFakeSegmentStage(graph, "cpu_dispatch", false, true, ComputeStageType::COPY,
            false, false, false, nullptr, DeviceId::cpu(), true);
        addFakeSegmentStage(graph, "cpu_rank_dispatch", false, true, ComputeStageType::COPY,
            false, false, false, nullptr, DeviceId::cpu(), true);
        graph.addDependency("router", "hc")
            .addDependency("ticket_publish", "router")
            .addDependency("shared", "hc")
            .addDependency("shared", "ticket_publish")
            .addDependency("routed", "router")
            .addDependency("routed", "shared")
            .addDependency("cpu_dispatch", "ticket_publish")
            .addDependency("cpu_rank_dispatch", "ticket_publish")
            .addTypedDependency("cpu_dispatch", "routed", GraphDependencyKind::HostSubmissionOrder)
            .addTypedDependency("cpu_rank_dispatch", "routed", GraphDependencyKind::HostSubmissionOrder)
            .addDependency("ingress", "routed")
            .addDependency("ingress", "cpu_dispatch")
            .addDependency("ingress", "cpu_rank_dispatch")
            .addDependency("ingress", "shared");
        graph.setNativeCaptureEnvelope(GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction);
        graph.setGraphCaptureWaveContract("ticket_publish", {.identity = "ticket"});
        graph.setHeterogeneousTicketUnitContract("routed", {.identity = "pre_cpu_cutpoint"});
        graph.setTerminalNode("ingress");
        graph.setHeterogeneousTicketUnitContract("ingress", {.identity = "terminal",
            .disposition = GraphHeterogeneousTicketUnitDisposition::TransactionTerminal});

        const std::vector<std::string> members{"hc", "router", "ticket_publish", "shared", "routed"};
        const auto exports = graph.discoverLocalRegionExports(members, "routed");
        const auto policy = LocalRegionCapturePolicy::HeterogeneousTicketLocal;

        // Unannotated policy must still reject manual CPU exports.
        EXPECT_THROW(graph.replaceClosedLocalRegion(members, "routed", program(gpu0), exports),
            std::invalid_argument);

        ASSERT_NO_THROW(graph.replaceClosedLocalRegion(members, "routed", program(gpu0), exports, policy));
        EXPECT_EQ(graph.getNode("ticket_publish"), nullptr);
        EXPECT_EQ(graph.getNode("router"), nullptr);
        ASSERT_TRUE(graph.getNode("routed")->heterogeneous_ticket_unit_contract);
        EXPECT_EQ(graph.getNode("routed")->heterogeneous_ticket_unit_contract->identity, "pre_cpu_cutpoint");
        EXPECT_EQ(graph.getNode("cpu_dispatch")->dependencies, std::vector<std::string>{"routed"});
        EXPECT_EQ(graph.getNode("cpu_rank_dispatch")->dependencies, std::vector<std::string>{"routed"});
        ASSERT_NO_THROW(graph.validateDeclarativeInvariants());

        DeviceGraphExecutor::GraphSegmentCache cache;
        ASSERT_NO_THROW(DeviceGraphCaptureController::buildCapturePlan(graph, cache, nullptr, false, false,
            DeviceGraphExecutor::GraphReplayPlanPolicy::AllowHeterogeneousBoundarySegmentation));
        ASSERT_EQ(cache.segments.size(), 3u);
        EXPECT_TRUE(cache.segments[0].capturable);
        EXPECT_EQ(cache.segments[0].stage_names, std::vector<std::string>{"routed"});
        EXPECT_FALSE(cache.segments[1].capturable);
        EXPECT_EQ(cache.segments[1].stage_names, (std::vector<std::string>{"cpu_dispatch", "cpu_rank_dispatch"}));
        EXPECT_TRUE(cache.segments[2].capturable);
        EXPECT_EQ(cache.segments[2].stage_names, std::vector<std::string>{"ingress"});
    }

    // 2. Negative contracts: foreign GPU readers and non-manual CPU readers remain strictly rejected.
    {
        ComputeGraph graph;
        for (const char *name : {"router", "routed"})
            graph.addNode(name, program(gpu0), gpu0);
        graph.addNode("foreign_gpu", program(gpu1), gpu1);
        graph.addDependency("routed", "router").addDependency("foreign_gpu", "router");
        graph.setNativeCaptureEnvelope(GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction);
        graph.setHeterogeneousTicketUnitContract("routed", {.identity = "pre_cpu_cutpoint"});
        const auto exports = graph.discoverLocalRegionExports(
            std::vector<std::string>{"router", "routed"}, "routed");
        EXPECT_THROW(graph.replaceClosedLocalRegion({"router", "routed"}, "routed", program(gpu0),
            exports, LocalRegionCapturePolicy::HeterogeneousTicketLocal), std::invalid_argument);
    }
    {
        ComputeGraph graph;
        for (const char *name : {"router", "routed"})
            graph.addNode(name, program(gpu0), gpu0);
        addFakeSegmentStage(graph, "non_manual_cpu", false, /*manual_boundary=*/false, ComputeStageType::COPY,
            false, false, false, nullptr, DeviceId::cpu(), false);
        graph.addDependency("routed", "router").addDependency("non_manual_cpu", "router");
        graph.setNativeCaptureEnvelope(GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction);
        graph.setHeterogeneousTicketUnitContract("routed", {.identity = "pre_cpu_cutpoint"});
        const auto exports = graph.discoverLocalRegionExports(
            std::vector<std::string>{"router", "routed"}, "routed");
        EXPECT_THROW(graph.replaceClosedLocalRegion({"router", "routed"}, "routed", program(gpu0),
            exports, LocalRegionCapturePolicy::HeterogeneousTicketLocal), std::invalid_argument);
    }
}

/** @test Retained parent discovery honors typed megakernel-owned activation packet roles and rejects unbalanced graphs. */
TEST(Test__GraphSegmentCache, HeterogeneousTicketMappedStageOwnedActivationPacketRoleContract)
{
    const auto gpu0 = DeviceId::rocm(0);
    auto makeAuthorityGraph = [&](IComputeStage::StageOwnedActivationPacketRole region1_role,
                                  IComputeStage::StageOwnedActivationPacketRole region2_role,
                                  GraphNativeCaptureEnvelope envelope =
                                      GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction) {
        ComputeGraph graph;
        auto region1 = std::make_unique<FakeSegmentStage>(gpu0, true);
        region1->stage_owned_packet_role_ = region1_role;
        auto region2 = std::make_unique<FakeSegmentStage>(gpu0, true);
        region2->stage_owned_packet_role_ = region2_role;
        graph.addNode("region1", std::move(region1), gpu0);
        if (envelope == GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction)
        {
            auto cpu_service = std::make_unique<FakeSegmentStage>(
                DeviceId::cpu(), false, /*manual_boundary=*/true, ComputeStageType::COPY,
                false, false, false, nullptr, false,
                ManualGraphBoundaryScheduling::ConcurrentTicketService,
                ConcurrentManualFailureRole::DeviceIngressPublisher);
            graph.addNode("cpu_service", std::move(cpu_service), DeviceId::cpu());
            graph.addDependency("cpu_service", "region1");
            graph.addNode("region2", std::move(region2), gpu0);
            graph.addDependency("region2", "cpu_service");
        }
        else
        {
            graph.addNode("region2", std::move(region2), gpu0);
            graph.addDependency("region2", "region1");
        }
        graph.setNativeCaptureEnvelope(envelope);
        graph.setTerminalNode("region2");
        return graph;
    };

    // 1. Balanced megakernel-absorbed Dispatch + Return succeeds under authority ticket envelope.
    {
        auto graph = makeAuthorityGraph(
            IComputeStage::StageOwnedActivationPacketRole::Dispatch,
            IComputeStage::StageOwnedActivationPacketRole::Return);
        const auto plan = makeMoEOverlayRetainedParentPlan(graph);
        ASSERT_TRUE(plan.has_value());
        EXPECT_TRUE(plan->valid());
    }
    // 2. Single-stage DispatchAndReturn satisfies both packet directions.
    {
        auto graph = makeAuthorityGraph(
            IComputeStage::StageOwnedActivationPacketRole::DispatchAndReturn,
            IComputeStage::StageOwnedActivationPacketRole::None);
        const auto plan = makeMoEOverlayRetainedParentPlan(graph);
        ASSERT_TRUE(plan.has_value());
        EXPECT_TRUE(plan->valid());
    }
    // 3. Unbalanced Dispatch-only or Return-only fails hard as an incomplete packet protocol.
    {
        auto dispatch_only = makeAuthorityGraph(
            IComputeStage::StageOwnedActivationPacketRole::Dispatch,
            IComputeStage::StageOwnedActivationPacketRole::None);
        EXPECT_THROW((void)makeMoEOverlayRetainedParentPlan(dispatch_only), std::runtime_error);

        auto return_only = makeAuthorityGraph(
            IComputeStage::StageOwnedActivationPacketRole::None,
            IComputeStage::StageOwnedActivationPacketRole::Return);
        EXPECT_THROW((void)makeMoEOverlayRetainedParentPlan(return_only), std::runtime_error);
    }
    // 4. Follower envelope rejects stage-owned continuation packet roles.
    {
        auto follower_conflict = makeAuthorityGraph(
            IComputeStage::StageOwnedActivationPacketRole::Dispatch,
            IComputeStage::StageOwnedActivationPacketRole::Return,
            GraphNativeCaptureEnvelope::HeterogeneousTicketFollowerTransaction);
        EXPECT_THROW((void)makeMoEOverlayRetainedParentPlan(follower_conflict), std::runtime_error);
    }
}

/**
 * @brief Prove the typed ticket envelope admits only its exact segmented plan.
 *
 * A GPU producer publishes the immutable ticket, the CPU segment consumes and
 * completes it, and a GPU consumer resumes captured execution. This is the
 * production shape used when a mapped GPU tier and a colocated CPU endpoint
 * coexist in one ExpertOverlay graph.
 */
TEST(Test__GraphSegmentCache,
     HeterogeneousTicketEnvelopeRequiresCapturedManualCapturedLifecycle)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    ComputeGraph graph;
    addFakeSegmentStage(
        graph, "ticket_publish", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "mapped_dispatch", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "mapped_return", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "cpu_ticket_transaction", false, true,
        ComputeStageType::COPY, false, false, false, nullptr,
        DeviceId::cpu(), true);
    addFakeSegmentStage(
        graph, "ticket_consume", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(0));
    graph.addDependency("mapped_dispatch", "ticket_publish");
    graph.addDependency("mapped_return", "mapped_dispatch");
    graph.addDependency("cpu_ticket_transaction", "mapped_return");
    graph.addDependency("ticket_consume", "cpu_ticket_transaction");
    graph.setGraphCaptureWaveContract(
        "mapped_dispatch",
        GraphCaptureWaveContract{.identity = "mapped_dispatch_wave"});
    graph.setGraphCaptureWaveContract(
        "mapped_return",
        GraphCaptureWaveContract{.identity = "mapped_return_wave"});
    graph.setHeterogeneousTicketUnitContract(
        "mapped_return",
        GraphHeterogeneousTicketUnitContract{
            .identity = "ticket_unit_before_cpu",
        });
    graph.setTerminalNode("ticket_consume");
    graph.setHeterogeneousTicketUnitContract(
        "ticket_consume",
        GraphHeterogeneousTicketUnitContract{
            .identity = "ticket_transaction_terminal",
            .disposition = GraphHeterogeneousTicketUnitDisposition::
                TransactionTerminal,
        });
    graph.setNativeCaptureEnvelope(
        GraphNativeCaptureEnvelope::
            HeterogeneousTicketAuthorityTransaction);

    DeviceGraphExecutor::DecodeCapturePolicy policy;
    policy.allow_cached_graph_replay = true;
    policy.heterogeneous_segmented_enabled = true;
    std::string error;
    ASSERT_TRUE(
        DeviceGraphCaptureController::constrainReplayPolicyToNativeEnvelope(
            graph.nativeCaptureEnvelope(), policy, &error))
        << error;
    EXPECT_EQ(
        policy.graph_replay_plan_policy,
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            AllowHeterogeneousBoundarySegmentation);
    EXPECT_TRUE(policy.defer_final_sync);

    // The cache retires borrowed stream/event resources before its owner dies.
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphCaptureController::buildCapturePlan(
        graph,
        cache,
        nullptr,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        policy.graph_replay_plan_policy);

    ASSERT_EQ(cache.segments.size(), 3u);
    EXPECT_TRUE(cache.segments[0].capturable);
    EXPECT_EQ(
        cache.segments[0].stage_names,
        std::vector<std::string>(
            {"ticket_publish", "mapped_dispatch", "mapped_return"}))
        << "Mapped fork, wait, and join must remain one multi-stream native unit.";
    EXPECT_EQ(
        cache.segments[0].capture_wave_identity,
        "ticket_unit_before_cpu");
    EXPECT_FALSE(cache.segments[1].capturable);
    EXPECT_TRUE(cache.segments[2].capturable);
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            PerfStatsCollector::snapshot({"forward_graph"}),
            "heterogeneous_ticket_transactions",
            {{"lifecycle_contract", "typed_marker_adjacency_v1"},
             {"capturable_segments", "2"},
             {"manual_segments", "1"},
             {"ticket_publication_authority",
              "stage_owned_mapped_timeline"},
             {"unit_boundaries", "1"},
             {"terminal_units", "1"},
             {"role", "authority"}}),
        1.0);

    /*
     * Exercise the sealed plan as well as inspecting it. This intentionally
     * reports uncaptured collectives: before the terminal-fence contract was
     * typed, that graph-wide boolean forced a host event wait after every MTP
     * sidecar transaction even though the captured terminal already ordered
     * the complete manual-boundary DAG.
     */
    PerfStatsCollector::reset();
    cache.perf_context = "heterogeneous_ticket_event_terminal_unit";
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx, DeviceId::cuda(0)));
    std::vector<FakeReplayGraphCapture *> captures;
    for (auto &segment : cache.segments)
    {
        if (!segment.capturable)
            continue;
        segment.capture =
            std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
        captures.push_back(
            static_cast<FakeReplayGraphCapture *>(segment.capture.get()));
    }
    ASSERT_EQ(captures.size(), 2u);

    auto *const manual_stage = dynamic_cast<FakeSegmentStage *>(
        graph.getNode("cpu_ticket_transaction")->stage.get());
    ASSERT_NE(manual_stage, nullptr);
    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = [&](ComputeNode &node)
        {
            return node.stage && node.stage->execute(&ctx);
        },
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto replay = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/true,
        /*collectives_graph_capturable=*/false,
        /*current_step=*/1,
        hooks,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true);
    ASSERT_TRUE(replay.success);
    EXPECT_EQ(captures[0]->launch_calls_, 1);
    EXPECT_EQ(captures[1]->launch_calls_, 1);
    EXPECT_EQ(manual_stage->execute_calls_, 1);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 0)
        << "The captured transaction terminal, not a host wait, owns completion.";
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);
    EXPECT_EQ(gpu_ctx.device_synchronize_calls_, 0);

    const auto replay_records =
        PerfStatsCollector::snapshot({"forward_graph"});
    const PerfStatsCollector::Tags deferred_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"context", "heterogeneous_ticket_event_terminal_unit"},
        {"segment_count", "3"},
        {"stage_count", "5"},
        {"type", "mixed"}};
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            replay_records,
            "segmented_replay_final_sync_deferred",
            deferred_tags),
        1.0);
    EXPECT_FALSE(std::any_of(
        replay_records.begin(),
        replay_records.end(),
        [](const PerfStatRecord &record)
        {
            return record.kind == PerfStatRecord::Kind::Timer &&
                   record.name == "segmented_replay_final_sync";
        }));
    PerfStatsCollector::reset();
}

/**
 * @brief Extra semantic boundaries do not manufacture extra ticket epochs.
 *
 * A stage may introduce a semantic capture boundary for an independent graph
 * invariant. The heterogeneous lifecycle validator follows typed adjacency
 * and preserves those bounded units as graph-only compiler shards. They are
 * imported into one retained parent and do not create another runtime launch
 * or CPU ticket epoch: the one typed cutpoint still owns one concurrent manual
 * service program.
 */
TEST(Test__GraphSegmentCache,
     HeterogeneousTicketLifecycleAdmitsAdditionalCapturedChildren)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();
    ComputeGraph graph;
    addFakeSegmentStage(
        graph, "prefix", true, false, ComputeStageType::COPY, false,
        false, false, nullptr, DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "scalar_dispatch", true, false, ComputeStageType::COPY,
        false, false, true, nullptr, DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "local_overlap", true, false,
        ComputeStageType::MOE_EXPERT_FFN, false, false, false, nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "cpu_ticket_service", false, true,
        ComputeStageType::MOE_LOCAL_EXPERT, false, false, false, nullptr,
        DeviceId::cpu(), false,
        ManualGraphBoundaryScheduling::ConcurrentTicketService,
        ConcurrentManualFailureRole::DeviceIngressPublisher);
    addFakeSegmentStage(
        graph, "ticket_consume", true, false, ComputeStageType::COPY,
        false, false, true, nullptr, DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "scalar_return", true, false, ComputeStageType::COPY,
        false, true, false, nullptr, DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "terminal", true, false, ComputeStageType::ADD_RESIDUAL,
        false, false, false, nullptr, DeviceId::cuda(0));

    graph.addDependency("scalar_dispatch", "prefix");
    graph.addDependency("local_overlap", "scalar_dispatch");
    graph.addDependency("cpu_ticket_service", "local_overlap");
    graph.addDependency("ticket_consume", "cpu_ticket_service");
    graph.addDependency("scalar_return", "ticket_consume");
    graph.addDependency("terminal", "scalar_return");
    graph.setHeterogeneousTicketUnitContract(
        "local_overlap",
        GraphHeterogeneousTicketUnitContract{
            .identity = "before_cpu_ticket",
        });
    graph.setTerminalNode("terminal");
    graph.setHeterogeneousTicketUnitContract(
        "terminal",
        GraphHeterogeneousTicketUnitContract{
            .identity = "transaction_terminal",
            .disposition = GraphHeterogeneousTicketUnitDisposition::
                TransactionTerminal,
        });
    graph.setNativeCaptureEnvelope(
        GraphNativeCaptureEnvelope::
            HeterogeneousTicketAuthorityTransaction);

    const auto retained_plan = makeMoEOverlayRetainedParentPlan(graph);
    ASSERT_TRUE(retained_plan.has_value());
    ASSERT_TRUE(retained_plan->valid());
    EXPECT_EQ(
        retained_plan->replay_policy,
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            RequireRetainedParentWithConcurrentTicketService);

    DeviceGraphExecutor::GraphSegmentCache cache;
    EXPECT_NO_THROW(DeviceGraphCaptureController::buildCapturePlan(
        graph,
        cache,
        nullptr,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        retained_plan->replay_policy));
    ASSERT_EQ(cache.segments.size(), 5u);
    EXPECT_TRUE(cache.segments[0].capturable);
    EXPECT_EQ(
        cache.segments[0].stage_names,
        (std::vector<std::string>{
            "prefix", "scalar_dispatch"}));
    EXPECT_TRUE(cache.segments[1].capturable);
    EXPECT_EQ(
        cache.segments[1].stage_names,
        std::vector<std::string>{"local_overlap"});
    EXPECT_EQ(
        cache.segments[1].capture_wave_identity,
        "before_cpu_ticket");
    EXPECT_TRUE(cache.segments[2].capturable);
    EXPECT_EQ(
        cache.segments[2].stage_names,
        std::vector<std::string>{"ticket_consume"});
    EXPECT_TRUE(cache.segments[3].capturable);
    EXPECT_EQ(
        cache.segments[3].stage_names,
        (std::vector<std::string>{"scalar_return", "terminal"}));
    EXPECT_EQ(
        cache.segments[3].capture_wave_identity,
        "transaction_terminal");
    EXPECT_FALSE(cache.segments[4].capturable);
    EXPECT_EQ(
        cache.segments[4].stage_names,
        std::vector<std::string>{"cpu_ticket_service"});
    const auto records = PerfStatsCollector::snapshot({"forward_graph"});
    const auto evidence = std::find_if(records.begin(), records.end(), [](const auto &record)
    {
        return record.name == "heterogeneous_ticket_transactions";
    });
    ASSERT_NE(evidence, records.end());
    EXPECT_EQ(
        llaminar2::test::parity::classifyHeterogeneousTicketLifecycleEvidence(*evidence),
        llaminar2::test::parity::HeterogeneousTicketEvidenceDisposition::Authority);
}

/**
 * @brief Logical ticket evidence survives many-to-one CPU service lowering.
 *
 * Exercise the real planner on CUDA/ROCm-addressed graphs, both roles, and
 * one/two/full-model boundary counts. Stages are device-free fixtures; the
 * planner, retained-parent lowering and parity evidence interpreter are real.
 */
TEST(HeterogeneousTicketLifecycleEvidence, RetainedLoweringPreservesLogicalProof)
{
    using namespace llaminar2::test::parity;
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    for (const bool authority : {true, false})
    for (const int layers : {1, 2, 48})
    {
        SCOPED_TRACE(::testing::Message() << "layers=" << layers << " authority=" << authority);
        PerfStatsCollector::reset();
        ComputeGraph graph;
        std::string previous;
        for (int layer = 0; layer < layers; ++layer)
        {
            const auto producer = "producer_" + std::to_string(layer);
            const auto service = "service_" + std::to_string(layer);
            const auto consumer = "consumer_" + std::to_string(layer);
            addFakeSegmentStage(graph, producer, true, false, ComputeStageType::COPY,
                                false, false, false, nullptr, device);
            if (!previous.empty())
                graph.addDependency(producer, previous);
            graph.setHeterogeneousTicketUnitContract(producer,
                GraphHeterogeneousTicketUnitContract{.identity = "boundary_" + std::to_string(layer)});
            if (authority)
            {
                addFakeSegmentStage(graph, service, false, true, ComputeStageType::MOE_LOCAL_EXPERT,
                    false, false, false, nullptr, DeviceId::cpu(), false,
                    ManualGraphBoundaryScheduling::ConcurrentTicketService,
                    ConcurrentManualFailureRole::DeviceIngressPublisher);
                graph.addDependency(service, producer);
            }
            addFakeSegmentStage(graph, consumer, true, false, ComputeStageType::COPY,
                                false, false, false, nullptr, device);
            graph.addDependency(consumer, authority ? service : producer);
            previous = consumer;
        }
        graph.setTerminalNode(previous);
        graph.setHeterogeneousTicketUnitContract(previous,
            GraphHeterogeneousTicketUnitContract{
                .identity = "terminal",
                .disposition = GraphHeterogeneousTicketUnitDisposition::TransactionTerminal});
        graph.setNativeCaptureEnvelope(authority
            ? GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction
            : GraphNativeCaptureEnvelope::HeterogeneousTicketFollowerTransaction);
        const auto plan = makeMoEOverlayRetainedParentPlan(graph);
        ASSERT_TRUE(plan.has_value());
        DeviceGraphExecutor::GraphSegmentCache cache;
        ASSERT_NO_THROW(DeviceGraphCaptureController::buildCapturePlan(
            graph, cache, nullptr, false, false, plan->replay_policy));
        EXPECT_EQ(std::count_if(cache.segments.begin(), cache.segments.end(),
            [](const auto &segment) { return !segment.capturable; }), authority ? 1 : 0)
            << "Lowering must keep the one compiled CPU service program";

        const auto records = PerfStatsCollector::snapshot({"forward_graph"});
        const auto found = std::find_if(records.begin(), records.end(), [](const auto &record)
        { return record.name == "heterogeneous_ticket_transactions"; });
        ASSERT_NE(found, records.end());
        EXPECT_EQ(found->tags.at("manual_segments"), std::to_string(authority ? layers : 0));
        EXPECT_EQ(found->tags.at("unit_boundaries"), std::to_string(layers));
        EXPECT_EQ(classifyHeterogeneousTicketLifecycleEvidence(*found), authority
            ? HeterogeneousTicketEvidenceDisposition::Authority
            : HeterogeneousTicketEvidenceDisposition::Follower);

        // A consumer must reject old mixed-phase records and corrupt evidence.
        for (const auto &[key, value] : std::vector<std::pair<std::string, std::string>>{
                 {"lifecycle_contract", ""}, {"role", "unknown"},
                 {"unit_boundaries", "0"}, {"terminal_units", "2"},
                 {"capturable_segments", "1"}, {"manual_segments", "-1"},
                 {"unit_boundaries", "18446744073709551616"}})
        {
            auto corrupt = *found;
            corrupt.tags[key] = value;
            EXPECT_EQ(classifyHeterogeneousTicketLifecycleEvidence(corrupt),
                      HeterogeneousTicketEvidenceDisposition::Malformed);
        }
    }
}

/**
 * @brief Adjacent MoE layers compose around one CPU boundary apiece.
 *
 * Ticket ingress, the ordered route fold, dense/shared work, and the next
 * layer's GPU producer are one retained successor. Closing another unit on
 * the post-ticket reducer would create seven segments here instead of the
 * canonical five and reintroduce an avoidable host launch between layers.
 */
TEST(Test__GraphSegmentCache,
     HeterogeneousTicketLayersComposeConsumerWithNextProducer)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    ComputeGraph graph;
    addFakeSegmentStage(
        graph, "layer0_gpu_producer", true, false,
        ComputeStageType::MOE_EXPERT_FFN, false, false, false, nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "layer0_cpu_ticket", false, true,
        ComputeStageType::MOE_LOCAL_EXPERT, false, false, false, nullptr,
        DeviceId::cpu(), true);
    addFakeSegmentStage(
        graph, "layer0_ticket_consume", true, false,
        ComputeStageType::COPY, false, false, false, nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "layer0_shared_and_residual", true, false,
        ComputeStageType::ADD_RESIDUAL, false, false, false, nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "layer1_gpu_producer", true, false,
        ComputeStageType::MOE_EXPERT_FFN, false, false, false, nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "layer1_cpu_ticket", false, true,
        ComputeStageType::MOE_LOCAL_EXPERT, false, false, false, nullptr,
        DeviceId::cpu(), true);
    addFakeSegmentStage(
        graph, "layer1_ticket_consume", true, false,
        ComputeStageType::COPY, false, false, false, nullptr,
        DeviceId::cuda(0));

    graph.addDependency("layer0_cpu_ticket", "layer0_gpu_producer");
    graph.addDependency("layer0_ticket_consume", "layer0_cpu_ticket");
    graph.addDependency(
        "layer0_shared_and_residual", "layer0_ticket_consume");
    graph.addDependency(
        "layer1_gpu_producer", "layer0_shared_and_residual");
    graph.addDependency("layer1_cpu_ticket", "layer1_gpu_producer");
    graph.addDependency("layer1_ticket_consume", "layer1_cpu_ticket");
    graph.setHeterogeneousTicketUnitContract(
        "layer0_gpu_producer",
        GraphHeterogeneousTicketUnitContract{
            .identity = "layer0_pre_cpu_ticket",
        });
    graph.setHeterogeneousTicketUnitContract(
        "layer1_gpu_producer",
        GraphHeterogeneousTicketUnitContract{
            .identity = "layer1_pre_cpu_ticket",
        });
    graph.setTerminalNode("layer1_ticket_consume");
    graph.setHeterogeneousTicketUnitContract(
        "layer1_ticket_consume",
        GraphHeterogeneousTicketUnitContract{
            .identity = "transaction_terminal",
            .disposition = GraphHeterogeneousTicketUnitDisposition::
                TransactionTerminal,
        });
    graph.setNativeCaptureEnvelope(
        GraphNativeCaptureEnvelope::
            HeterogeneousTicketAuthorityTransaction);

    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphCaptureController::buildCapturePlan(
        graph,
        cache,
        nullptr,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            AllowHeterogeneousBoundarySegmentation);

    ASSERT_EQ(cache.segments.size(), 5u);
    EXPECT_EQ(
        cache.segments[0].stage_names,
        std::vector<std::string>{"layer0_gpu_producer"});
    EXPECT_FALSE(cache.segments[1].capturable);
    EXPECT_EQ(
        cache.segments[2].stage_names,
        (std::vector<std::string>{
            "layer0_ticket_consume",
            "layer0_shared_and_residual",
            "layer1_gpu_producer"}));
    EXPECT_FALSE(cache.segments[3].capturable);
    EXPECT_EQ(
        cache.segments[4].stage_names,
        std::vector<std::string>{"layer1_ticket_consume"});
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            PerfStatsCollector::snapshot({"forward_graph"}),
            "heterogeneous_ticket_transactions",
            {{"lifecycle_contract", "typed_marker_adjacency_v1"},
             {"capturable_segments", "3"},
             {"manual_segments", "2"},
             {"ticket_publication_authority",
              "stage_owned_mapped_timeline"},
             {"unit_boundaries", "2"},
             {"terminal_units", "1"},
             {"role", "authority"}}),
        1.0);
}

/**
 * @brief Host route materialization and remote sparse work form one manual unit.
 *
 * The immutable device ticket first drives all continuation-local GPU producer
 * work. Host route materialization then prepares the immediately following CPU
 * sparse transaction. No capturable node may be interposed between those two
 * host stages: doing so would manufacture a second manual boundary and force
 * every LocalTP follower to retain an otherwise meaningless extra executable.
 */
TEST(Test__GraphSegmentCache,
     HeterogeneousTicketCoalescesHostPreparationWithSparseTransaction)
{
    ComputeGraph graph;
    addFakeSegmentStage(
        graph, "ticket_publish", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "continuation_local_expert", true, false,
        ComputeStageType::MOE_EXPERT_FFN, false, false, false, nullptr,
        DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "host_route_materialization", false, true,
        ComputeStageType::COPY, false, false, false, nullptr,
        DeviceId::cpu(), true);
    addFakeSegmentStage(
        graph, "remote_sparse_transaction", false, true,
        ComputeStageType::MOE_LOCAL_EXPERT, false, false, false, nullptr,
        DeviceId::cpu(), true);
    addFakeSegmentStage(
        graph, "ticket_consume", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(0));

    graph.addDependency("continuation_local_expert", "ticket_publish");
    graph.addDependency(
        "host_route_materialization", "continuation_local_expert");
    graph.addDependency(
        "remote_sparse_transaction", "host_route_materialization");
    graph.addDependency("ticket_consume", "remote_sparse_transaction");
    graph.setHeterogeneousTicketUnitContract(
        "continuation_local_expert",
        GraphHeterogeneousTicketUnitContract{
            .identity = "pre_cpu_ticket_unit",
        });
    graph.setTerminalNode("ticket_consume");
    graph.setHeterogeneousTicketUnitContract(
        "ticket_consume",
        GraphHeterogeneousTicketUnitContract{
            .identity = "transaction_terminal",
            .disposition = GraphHeterogeneousTicketUnitDisposition::
                TransactionTerminal,
        });
    graph.setNativeCaptureEnvelope(
        GraphNativeCaptureEnvelope::
            HeterogeneousTicketAuthorityTransaction);

    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphCaptureController::buildCapturePlan(
        graph,
        cache,
        nullptr,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            AllowHeterogeneousBoundarySegmentation);

    ASSERT_EQ(cache.segments.size(), 3u);
    EXPECT_TRUE(cache.segments[0].capturable);
    EXPECT_EQ(
        cache.segments[0].stage_names,
        (std::vector<std::string>{
            "ticket_publish", "continuation_local_expert"}));
    EXPECT_FALSE(cache.segments[1].capturable);
    EXPECT_EQ(
        cache.segments[1].stage_names,
        (std::vector<std::string>{
            "host_route_materialization", "remote_sparse_transaction"}));
    EXPECT_TRUE(cache.segments[2].capturable);
    EXPECT_EQ(
        cache.segments[2].stage_names,
        std::vector<std::string>{"ticket_consume"});
}

/**
 * @brief A LocalTP sibling follows every ticket wave without host work.
 *
 * The authority owns mapped packet and CPU-ticket work. Its sibling retains
 * only common device stages and closes the corresponding captured unit at its
 * local-expert terminal. Fine-grained packet wave annotations remain dormant
 * because splitting a multi-stream fork/join across native graphs is invalid.
 */
TEST(Test__GraphSegmentCache,
     HeterogeneousTicketFollowerUsesMatchingCapturedUnits)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    ComputeGraph graph;
    addFakeSegmentStage(
        graph, "routing", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(1));
    addFakeSegmentStage(
        graph, "local_experts", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(1));
    addFakeSegmentStage(
        graph, "ordered_reduce", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(1));
    addFakeSegmentStage(
        graph, "publication", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(1));
    graph.addDependency("local_experts", "routing");
    graph.addDependency("ordered_reduce", "local_experts");
    graph.addDependency("publication", "ordered_reduce");
    graph.setGraphCaptureWaveContract(
        "routing",
        GraphCaptureWaveContract{
            .identity = "ticket",
            .passive_following_identities = {"mapped_dispatch"},
        });
    graph.setGraphCaptureWaveContract(
        "local_experts",
        GraphCaptureWaveContract{.identity = "outbound"});
    graph.setGraphCaptureWaveContract(
        "ordered_reduce",
        GraphCaptureWaveContract{
            .identity = "ordered_reduce",
            .passive_following_identities = {"mapped_return"},
        });
    graph.setGraphCaptureWaveContract(
        "publication",
        GraphCaptureWaveContract{.identity = "inbound"});
    graph.setHeterogeneousTicketUnitContract(
        "local_experts",
        GraphHeterogeneousTicketUnitContract{
            .identity = "ticket_unit_before_cpu",
        });
    graph.setTerminalNode("publication");
    graph.setHeterogeneousTicketUnitContract(
        "publication",
        GraphHeterogeneousTicketUnitContract{
            .identity = "ticket_transaction_terminal",
            .disposition = GraphHeterogeneousTicketUnitDisposition::
                TransactionTerminal,
        });
    graph.setNativeCaptureEnvelope(
        GraphNativeCaptureEnvelope::
            HeterogeneousTicketFollowerTransaction);

    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphCaptureController::buildCapturePlan(
        graph,
        cache,
        nullptr,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            AllowHeterogeneousBoundarySegmentation);

    ASSERT_EQ(cache.segments.size(), 2u);
    EXPECT_TRUE(std::all_of(
        cache.segments.begin(),
        cache.segments.end(),
        [](const DeviceGraphExecutor::GraphSegment &segment)
        {
            return segment.capturable;
        }));
    EXPECT_EQ(
        cache.segments[0].capture_wave_identity,
        "ticket_unit_before_cpu");
    EXPECT_TRUE(cache.segments[0].passive_capture_waves_after.empty());
    EXPECT_TRUE(cache.segments[1].passive_capture_waves_after.empty());
    EXPECT_EQ(
        cache.segments[0].stage_names,
        std::vector<std::string>({"routing", "local_experts"}));
    EXPECT_EQ(
        cache.segments[1].stage_names,
        std::vector<std::string>({"ordered_reduce", "publication"}));
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            PerfStatsCollector::snapshot({"forward_graph"}),
            "heterogeneous_ticket_transactions",
            {{"lifecycle_contract", "typed_marker_adjacency_v1"},
             {"capturable_segments", "2"},
             {"manual_segments", "0"},
             {"ticket_publication_authority",
              "stage_owned_mapped_timeline"},
             {"unit_boundaries", "1"},
             {"terminal_units", "1"},
             {"role", "follower"}}),
        1.0);

    const auto retained_plan = makeMoEOverlayRetainedParentPlan(graph);
    ASSERT_TRUE(retained_plan.has_value());
    ASSERT_TRUE(retained_plan->valid());
    EXPECT_EQ(
        retained_plan->replay_policy,
        DeviceGraphExecutor::GraphReplayPlanPolicy::
            RequireRetainedParentComposition)
        << "A markerless same-domain follower retains one graph-only parent "
           "and never claims CPU ticket authority";

    DeviceGraphExecutor::GraphSegmentCache retained_cache;
    EXPECT_NO_THROW(DeviceGraphCaptureController::buildCapturePlan(
        graph,
        retained_cache,
        nullptr,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        retained_plan->replay_policy));
    ASSERT_EQ(retained_cache.segments.size(), 2u);
    EXPECT_TRUE(std::all_of(
        retained_cache.segments.begin(),
        retained_cache.segments.end(),
        [](const DeviceGraphExecutor::GraphSegment &segment)
        {
            return segment.capturable;
        }));
    EXPECT_EQ(
        retained_cache.segments[0].stage_names,
        (std::vector<std::string>{"routing", "local_experts"}));
    EXPECT_EQ(
        retained_cache.segments[0].capture_wave_identity,
        "ticket_unit_before_cpu");
    EXPECT_EQ(
        retained_cache.segments[1].stage_names,
        (std::vector<std::string>{"ordered_reduce", "publication"}));
    EXPECT_EQ(
        retained_cache.segments[1].capture_wave_identity,
        "ticket_transaction_terminal");
}

/**
 * @brief Arm one remote ticket before the producer, never before every segment.
 *
 * The heterogeneous envelope contains two independently retained native
 * executables, but they form one logical inference transaction. The external
 * ticket publication hook must therefore run exactly once before the leading
 * producer on transaction zero and once before the leading producer on steady
 * replay. The manual CPU unit and captured consumer inherit graph ordering and
 * must not republish the transaction.
 */
TEST(Test__GraphSegmentCache,
     HeterogeneousTicketLaunchDependencyArmsOnceBeforeProducer)
{
    ComputeGraph graph;
    addFakeSegmentStage(
        graph, "ticket_publish", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(0));
    addFakeSegmentStage(
        graph, "cpu_ticket_transaction", false, true,
        ComputeStageType::COPY, false, false, false, nullptr,
        DeviceId::cpu(), true);
    addFakeSegmentStage(
        graph, "ticket_consume", true, false, ComputeStageType::COPY,
        false, false, false, nullptr, DeviceId::cuda(0));
    graph.addDependency("cpu_ticket_transaction", "ticket_publish");
    graph.addDependency("ticket_consume", "cpu_ticket_transaction");
    graph.setHeterogeneousTicketUnitContract(
        "ticket_publish",
        GraphHeterogeneousTicketUnitContract{
            .identity = "ticket_unit_before_cpu",
        });
    graph.setTerminalNode("ticket_consume");
    graph.setHeterogeneousTicketUnitContract(
        "ticket_consume",
        GraphHeterogeneousTicketUnitContract{
            .identity = "ticket_transaction_terminal",
            .disposition = GraphHeterogeneousTicketUnitDisposition::
                TransactionTerminal,
        });
    graph.setNativeCaptureEnvelope(
        GraphNativeCaptureEnvelope::
            HeterogeneousTicketAuthorityTransaction);

    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    // The cache retires borrowed stream/event resources before its owner dies.
    FakeReplayGPUContext gpu_ctx(
        /*device_ordinal=*/0,
        /*asynchronous_submission=*/false,
        /*create_graph_only_captures=*/true);
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "heterogeneous_ticket_launch_dependency";
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    std::vector<DeviceGraphExecutor::GraphExecutableLaunchPhase> phases;
    const DeviceGraphExecutor::GraphLaunchDependencyHook launch_dependency =
        [&](DeviceGraphExecutor::GraphExecutableLaunchPhase phase,
            void *stream)
    {
        EXPECT_EQ(stream, cache.capture_stream);
        phases.push_back(phase);
        return true;
    };
    const auto submit = [&]
    {
        graph.reset();
        return executor.executeWithCachedGraphReplay(
            graph,
            &ctx,
            cache,
            gpu_ctx.defaultStream(),
            &gpu_ctx,
            /*collective_nodes=*/nullptr,
            /*collectives_graph_capturable=*/false,
            /*force_recapture=*/false,
            /*defer_final_sync=*/true,
            /*capture_boundary=*/{},
            DeviceGraphExecutor::GraphReplayPlanPolicy::
                AllowHeterogeneousBoundarySegmentation,
            launch_dependency);
    };

    ASSERT_TRUE(submit());
    ASSERT_EQ(cache.segments.size(), 3u);
    ASSERT_EQ(gpu_ctx.created_graph_captures_.size(), 2u);
    ASSERT_EQ(phases.size(), 1u);
    EXPECT_EQ(
        phases.front(),
        DeviceGraphExecutor::GraphExecutableLaunchPhase::InitialTransaction);
    for (const auto *capture : gpu_ctx.created_graph_captures_)
    {
        ASSERT_NE(capture, nullptr);
        EXPECT_EQ(capture->launch_calls_, 1);
    }

    ASSERT_TRUE(submit());
    ASSERT_EQ(phases.size(), 2u)
        << "The manual boundary and captured consumer must not republish the ticket.";
    EXPECT_EQ(
        phases.back(),
        DeviceGraphExecutor::GraphExecutableLaunchPhase::SteadyReplay);
    for (const auto *capture : gpu_ctx.created_graph_captures_)
        EXPECT_EQ(capture->launch_calls_, 2);
}

/**
 * @brief Reject a typed ticket transaction when no stage consumes its ticket.
 */
TEST(Test__GraphSegmentCache,
     HeterogeneousTicketEnvelopeRejectsUnauthenticatedManualBoundary)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "before", true);
    addFakeSegmentStage(graph, "manual", false, true);
    addFakeSegmentStage(graph, "after", true);
    graph.addDependency("manual", "before");
    graph.addDependency("after", "manual");
    graph.setNativeCaptureEnvelope(
        GraphNativeCaptureEnvelope::
            HeterogeneousTicketAuthorityTransaction);

    DeviceGraphExecutor::GraphSegmentCache cache;
    EXPECT_THROW(
        DeviceGraphCaptureController::buildCapturePlan(
            graph,
            cache,
            nullptr,
            /*has_collective_nodes=*/false,
            /*collectives_graph_capturable=*/false,
            DeviceGraphExecutor::GraphReplayPlanPolicy::
                AllowHeterogeneousBoundarySegmentation),
        std::runtime_error);
}

/**
 * @brief Reject the ticket envelope before capture when topology did not admit it.
 */
TEST(Test__GraphSegmentCache,
     HeterogeneousTicketEnvelopeRejectsHomogeneousReplayPolicy)
{
    DeviceGraphExecutor::DecodeCapturePolicy policy;
    policy.allow_cached_graph_replay = true;
    policy.heterogeneous_segmented_enabled = false;
    std::string error;
    EXPECT_FALSE(
        DeviceGraphCaptureController::constrainReplayPolicyToNativeEnvelope(
            GraphNativeCaptureEnvelope::
                HeterogeneousTicketAuthorityTransaction,
            policy,
            &error));
    EXPECT_NE(error.find("topology-admitted"), std::string::npos);
}

TEST(Test__GraphSegmentCache, NonCollectiveManualBoundaryIsFatal)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "before", true);
    addFakeSegmentStage(graph, "sparse_return", false, true);
    addFakeSegmentStage(graph, "after", true);
    graph.addDependency("sparse_return", "before");
    graph.addDependency("after", "sparse_return");

    DeviceGraphExecutor::GraphSegmentCache cache;
    EXPECT_THROW(
        DeviceGraphCaptureController::buildCapturePlan(
            graph,
            cache,
            nullptr,
            /*has_collective_nodes=*/false),
        std::runtime_error);
}

TEST(Test__GraphSegmentCache, HomogeneousCollectiveCannotUseSegmentedReplay)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "before", true);
    addFakeSegmentStage(graph, "collective", false, true);
    addFakeSegmentStage(graph, "after", true);
    graph.addDependency("collective", "before");
    graph.addDependency("after", "collective");

    std::unordered_set<std::string> collective_nodes = {"collective"};
    DeviceGraphExecutor::GraphSegmentCache cache;
    EXPECT_THROW(
        DeviceGraphCaptureController::buildCapturePlan(
            graph,
            cache,
            &collective_nodes,
            /*has_collective_nodes=*/true,
            /*collectives_graph_capturable=*/false),
        std::runtime_error);
}

TEST(Test__GraphSegmentCache, GraphSafeNamedCollectivesRequireExplicitCapturePermission)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "before", true);
    addFakeSegmentStage(graph, "graph_safe_collective", true, true);
    addFakeSegmentStage(graph, "after", true);
    graph.addDependency("graph_safe_collective", "before");
    graph.addDependency("after", "graph_safe_collective");

    std::unordered_set<std::string> collective_nodes = {"graph_safe_collective"};
    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphCaptureController::buildCapturePlan(
        graph,
        cache,
        &collective_nodes,
        /*has_collective_nodes=*/true,
        /*collectives_graph_capturable=*/true);

    ASSERT_EQ(cache.segments.size(), 1u);
    EXPECT_TRUE(cache.segments[0].capturable);
    EXPECT_EQ(cache.segments[0].stage_names,
              std::vector<std::string>({"before", "graph_safe_collective", "after"}));
}

/**
 * @brief Prove every unconditional collective type shares one canonical policy.
 *
 * Capture planning, fast scheduling, and MTP sidecar discovery all consume the
 * stage contract. This inventory prevents a specialized collective from being
 * added to the graph enum while remaining invisible to one of those consumers.
 */
TEST(Test__GraphSegmentCache, CanonicalCollectiveClassificationCoversSpecializedStages)
{
    constexpr std::array collective_types{
        ComputeStageType::ALLREDUCE,
        ComputeStageType::PIPELINE_ACTIVATION_EXCHANGE,
        ComputeStageType::ALLGATHER,
        ComputeStageType::NATIVE_ALLGATHER,
        ComputeStageType::DEVICE_COUNTED_ALLGATHER,
        ComputeStageType::ALLGATHER_V,
        ComputeStageType::TP_KV_CACHE_STATE_ALLGATHER,
        ComputeStageType::GDN_LIVE_STATE_ALLGATHER,
        ComputeStageType::FUSED_ADD_ALLREDUCE,
    };

    for (const auto stage_type : collective_types)
    {
        EXPECT_TRUE(isCollectiveComputeStageType(stage_type))
            << computeStageTypeName(stage_type);
    }

    EXPECT_FALSE(isCollectiveComputeStageType(ComputeStageType::COPY));
    EXPECT_FALSE(isCollectiveComputeStageType(ComputeStageType::GEMM));
}

/**
 * @brief Lock the LocalTP MTP KV-state handoff into one captured graph.
 *
 * The TP KV-state allgather is an ordinary stream-ordered NCCL/RCCL graph node
 * on homogeneous LocalTP. It must not split the MTP sidecar into captured
 * compute plus a manually executed collective.
 */
TEST(Test__GraphSegmentCache, TPKVStateAllGatherRemainsInsideWholeCapturedGraph)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "sidecar_before", true);
    addFakeSegmentStage(
        graph,
        "tp_kv_state_allgather",
        true,
        false,
        ComputeStageType::TP_KV_CACHE_STATE_ALLGATHER);
    addFakeSegmentStage(graph, "sidecar_after", true);
    graph.addDependency("tp_kv_state_allgather", "sidecar_before");
    graph.addDependency("sidecar_after", "tp_kv_state_allgather");

    std::unordered_set<std::string> collective_nodes{
        "tp_kv_state_allgather"};
    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphCaptureController::buildCapturePlan(
        graph,
        cache,
        &collective_nodes,
        /*has_collective_nodes=*/true,
        /*collectives_graph_capturable=*/true);

    ASSERT_EQ(cache.segments.size(), 1u);
    EXPECT_TRUE(cache.segments.front().capturable);
    EXPECT_EQ(
        cache.segments.front().stage_names,
        std::vector<std::string>(
            {"sidecar_before", "tp_kv_state_allgather", "sidecar_after"}));
}

TEST(Test__GraphSegmentCache, UnauthorizedSegmentedPlanPublishesPerfStatsBeforeHardFailure)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    ComputeGraph graph;
    addFakeSegmentStage(graph, "gemm", true, false, ComputeStageType::GEMM);
    addFakeSegmentStage(graph, "attention", false, true, ComputeStageType::ATTENTION);
    addFakeSegmentStage(graph, "copy", true, false, ComputeStageType::COPY);
    graph.addDependency("attention", "gemm");
    graph.addDependency("copy", "attention");

    DeviceGraphExecutor::GraphSegmentCache cache;
    EXPECT_THROW(
        DeviceGraphCaptureController::buildCapturePlan(
            graph,
            cache,
            nullptr,
            /*has_collective_nodes=*/false),
        std::runtime_error);

    const auto records = PerfStatsCollector::snapshot({"forward_graph"});

    EXPECT_DOUBLE_EQ(findCounterValue(records, "segmented_plan_segments", {{"type", "total"}}), 3.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "segmented_plan_segments", {{"type", "capturable"}}), 2.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "segmented_plan_segments", {{"type", "manual"}}), 1.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "segmented_plan_stages", {{"type", "capturable"}}), 2.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "segmented_plan_stages", {{"type", "manual"}}), 1.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "segmented_plan_max_segment_stages", {{"type", "capturable"}}), 1.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "segmented_plan_max_segment_stages", {{"type", "manual"}}), 1.0);
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            records,
            "segmented_plan_stage_types",
            {{"segment_type", "manual"}, {"stage_type", "ATTENTION"}}),
        1.0);
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            records,
            "segmented_plan_stage_types",
            {{"segment_type", "capturable"}, {"stage_type", "GEMM"}}),
        1.0);

    const auto stage_records = PerfStatsCollector::snapshot({"stage_gpu"});
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            stage_records,
            "stage_gpu",
            "graph_replay_plan_segments",
            {{"attribution", "graph_replay_metadata"},
             {"graph_capture_scope", "segmented_capture_plan"},
             {"source", "segmented_graph_capture"},
             {"type", "total"}}),
        3.0);
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            stage_records,
            "stage_gpu",
            "graph_replay_plan_stage_types",
            {{"attribution", "graph_replay_metadata"},
             {"graph_capture_scope", "segmented_capture_plan"},
             {"segment_type", "manual"},
             {"source", "segmented_graph_capture"},
             {"stage_type", "ATTENTION"}}),
        1.0);
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            stage_records,
            "stage_gpu",
            "graph_replay_plan_stage_types",
            {{"attribution", "graph_replay_metadata"},
             {"graph_capture_scope", "segmented_capture_plan"},
             {"segment_type", "capturable"},
             {"source", "segmented_graph_capture"},
             {"stage_type", "GEMM"}}),
        1.0);

    PerfStatsCollector::reset();
    mutableDebugEnv().execution.gpu_graph_defer_captured_collective_final_sync = false;
}

TEST(Test__GraphSegmentCache, FullGraphPlanPublishesPerfStatsAsGraph)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    ComputeGraph graph;
    addFakeSegmentStage(graph, "gemm", true, false, ComputeStageType::GEMM);
    addFakeSegmentStage(graph, "lm_head", true, false, ComputeStageType::GEMM);
    graph.addDependency("lm_head", "gemm");

    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphCaptureController::buildCapturePlan(
        graph,
        cache,
        nullptr,
        /*has_collective_nodes=*/false);

    const auto records = PerfStatsCollector::snapshot({"forward_graph"});

    EXPECT_DOUBLE_EQ(findCounterValue(records, "full_graph_plan_graphs", {{"type", "total"}}), 1.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "full_graph_plan_graphs", {{"type", "capturable"}}), 1.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "full_graph_plan_graphs", {{"type", "manual"}}), 0.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "full_graph_plan_stages", {{"type", "capturable"}}), 2.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "full_graph_plan_stages", {{"type", "manual"}}), 0.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "full_graph_plan_max_graph_stages", {{"type", "capturable"}}), 2.0);
    EXPECT_DOUBLE_EQ(findCounterValue(records, "full_graph_plan_max_graph_stages", {{"type", "manual"}}), 0.0);
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            records,
            "full_graph_plan_stage_types",
            {{"graph_type", "capturable"}, {"stage_type", "GEMM"}}),
        2.0);

    const auto stage_records = PerfStatsCollector::snapshot({"stage_gpu"});
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            stage_records,
            "stage_gpu",
            "graph_replay_plan_graphs",
            {{"attribution", "graph_replay_metadata"},
             {"graph_capture_scope", "full_graph_capture_plan"},
             {"source", "full_graph_capture"},
             {"type", "total"}}),
        1.0);
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            stage_records,
            "stage_gpu",
            "graph_replay_plan_stage_types",
            {{"attribution", "graph_replay_metadata"},
             {"graph_capture_scope", "full_graph_capture_plan"},
             {"graph_type", "capturable"},
             {"source", "full_graph_capture"},
             {"stage_type", "GEMM"}}),
        2.0);

    PerfStatsCollector::reset();
}

TEST(Test__GraphSegmentCache, CapturedReplayPerfStatsIncludeSegmentShapeTags)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    DeviceGraphExecutor::GraphSegment segment;
    segment.capturable = true;
    segment.stage_names = {"gemm", "gdn_projection", "lm_head"};
    int capture_stream = 0;
    segment.capture =
        std::make_unique<FakeReplayGraphCapture>(&capture_stream);

    FakeReplayGPUContext gpu_ctx;
    bool post_launch_called = false;

    ASSERT_TRUE(DeviceGraphCaptureController::executeCapturedReplaySegmentNormal(
        segment,
        &gpu_ctx,
        &capture_stream,
        /*needs_segment_sync=*/true,
        /*full_graph_replay=*/true,
        /*perf_context=*/"",
        /*device_name=*/"CUDA:0",
        /*launch_dependency_cb=*/{},
        [&](DeviceGraphExecutor::GraphSegment &, void *)
        {
            post_launch_called = true;
    }));

    EXPECT_TRUE(post_launch_called);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 1);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);

    const auto records = PerfStatsCollector::snapshot({"forward_graph"});
    const PerfStatsCollector::Tags expected_tags = {
        {"executable_family", std::to_string(segment.evidence_family)},
        {"first_stage", "gemm"},
        {"last_stage", "lm_head"},
        {"type", "capturable"},
        {"stage_count", "3"}};
    EXPECT_EQ(findTimerCount(records, "full_graph_replay_graph_launch", expected_tags), 1u);
    EXPECT_EQ(findTimerCount(records, "full_graph_replay_post_launch", expected_tags), 1u);

    PerfStatsCollector::reset();
    mutableDebugEnv().execution.gpu_graph_defer_captured_collective_final_sync = false;
}

TEST(Test__GraphSegmentCache, CapturedReplayPerfStatsIncludeContextTag)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    DeviceGraphExecutor::GraphSegment segment;
    segment.capturable = true;
    segment.stage_names = {"embedding", "attention", "lm_head"};
    int capture_stream = 0;
    segment.capture =
        std::make_unique<FakeReplayGraphCapture>(&capture_stream);

    FakeReplayGPUContext gpu_ctx;

    ASSERT_TRUE(DeviceGraphCaptureController::executeCapturedReplaySegmentNormal(
        segment,
        &gpu_ctx,
        &capture_stream,
        /*needs_segment_sync=*/false,
        /*full_graph_replay=*/true,
        /*perf_context=*/"main_verifier",
        /*device_name=*/"CUDA:0",
        /*launch_dependency_cb=*/{},
        [](DeviceGraphExecutor::GraphSegment &, void *) {}));

    const auto records = PerfStatsCollector::snapshot({"forward_graph"});
    const PerfStatsCollector::Tags expected_tags = {
        {"executable_family", std::to_string(segment.evidence_family)},
        {"context", "main_verifier"},
        {"first_stage", "embedding"},
        {"last_stage", "lm_head"},
        {"type", "capturable"},
        {"stage_count", "3"}};
    EXPECT_EQ(findTimerCount(records, "full_graph_replay_graph_launch", expected_tags), 1u);
    EXPECT_EQ(findTimerCount(records, "full_graph_replay_post_launch", expected_tags), 1u);

    PerfStatsCollector::reset();
}

TEST(Test__GraphSegmentCache, ReplayPhasePerfStatsRecordFinalCaptureEventFence)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnvVar enable_stage_timing("LLAMINAR_GPU_STAGE_TIMING", "1");
    PerfStatsCollector::reset();

    ComputeGraph graph;
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.perf_context = "main_verifier";
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"verifier_graph"};
    cache.segments.back().capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
    ASSERT_TRUE(DeviceGraphCaptureController::prepareReplayGpuTiming(
        cache,
        &gpu_ctx,
        "ROCm:0"));
    const int events_created_during_capture_setup = gpu_ctx.events_created_;

    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);

    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = nullptr,
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        /*current_step=*/3,
        hooks);

    ASSERT_TRUE(result.success);

    const auto records = PerfStatsCollector::snapshot({"forward_graph"});
    const PerfStatsCollector::Tags capture_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"context", "main_verifier"},
        {"graph_count", "1"},
        {"stage_count", "1"},
        {"stream", "capture_event"},
        {"type", "capturable"}};
    const PerfStatsCollector::Tags default_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"context", "main_verifier"},
        {"graph_count", "1"},
        {"stage_count", "1"},
        {"stream", "context_default"},
        {"type", "capturable"}};
    const PerfStatsCollector::Tags aggregate_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"context", "main_verifier"},
        {"graph_count", "1"},
        {"stage_count", "1"},
        {"type", "capturable"}};
    const PerfStatsCollector::Tags host_aggregate_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"attribution", "host_wall"},
        {"context", "main_verifier"},
        {"graph_capture_scope", "full_graph_replay_host"},
        {"graph_count", "1"},
        {"source", "full_graph_capture"},
        {"stage_count", "1"},
        {"timing_scope", "final_stream_sync_host_wall"},
        {"type", "capturable"}};

    EXPECT_EQ(findTimerCount(records, "full_graph_replay_stream_sync", capture_tags), 1u);
    EXPECT_EQ(findTimerCount(records, "full_graph_replay_stream_sync", default_tags), 0u);
    EXPECT_EQ(findTimerCount(records, "full_graph_replay_final_sync", host_aggregate_tags), 1u);

    const auto stage_records = PerfStatsCollector::snapshot({"stage_gpu"});
    const PerfStatsCollector::Tags stage_total_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"attribution", "gpu_event"},
        {"context", "main_verifier"},
        {"graph_capture_scope", "full_graph_replay_events"},
        {"graph_count", "1"},
        {"source", "full_graph_capture"},
        {"stage_count", "1"},
        {"sync_scope", "stream_synchronized"},
        {"timing_scope", "total_replay_gpu_event"},
        {"type", "capturable"}};
    const PerfStatsCollector::Tags stage_segment_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"attribution", "gpu_event"},
        {"context", "main_verifier"},
        {"first_stage", "verifier_graph"},
        {"graph_capture_scope", "full_graph_replay_events"},
        {"graph_index", "0"},
        {"last_stage", "verifier_graph"},
        {"source", "full_graph_capture"},
        {"stage_count", "1"},
        {"sync_scope", "stream_synchronized"},
        {"timing_scope", "graph_replay_gpu_event"},
        {"type", "capturable"}};

    EXPECT_EQ(findTimerCount(stage_records, "stage_gpu", "graph_replay.total", stage_total_tags), 1u);
    EXPECT_EQ(findTimerCount(stage_records, "stage_gpu", "graph_replay.graph", stage_segment_tags), 1u);
    EXPECT_EQ(findTimerCount(stage_records, "stage_gpu", "graph_replay.final_sync", aggregate_tags), 0u);
    EXPECT_EQ(events_created_during_capture_setup, 32);
    EXPECT_EQ(gpu_ctx.events_created_, events_created_during_capture_setup + 1)
        << "Replay timing events must all be allocated during capture setup; the only "
           "new event is the cache's ordinary final ownership fence.";
    EXPECT_EQ(gpu_ctx.events_recorded_, 3);
    EXPECT_EQ(gpu_ctx.event_elapsed_queries_, 1);
    EXPECT_EQ(gpu_ctx.events_destroyed_, 0);

    PerfStatsCollector::reset();
}

TEST(Test__GraphSegmentCache, ReplayPhasePreparesGraphLaunchMetadataOnExplicitCaptureStream)
{
    ComputeGraph graph;
    auto *prep_stage = addFakeGraphLaunchPrepStage(graph, "row_select", DeviceId::cuda(0));

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"row_select"};
    cache.segments.back().capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);

    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);

    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = nullptr,
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        /*current_step=*/3,
        hooks);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(prep_stage->prepare_calls_, 1);
    EXPECT_EQ(prep_stage->execute_calls_, 0)
        << "Captured replay must update launch metadata without re-executing the stage body.";
    EXPECT_EQ(prep_stage->last_ctx_, &ctx);
    EXPECT_EQ(prep_stage->last_stream_, cache.capture_stream);
    EXPECT_NE(prep_stage->last_stream_, nullptr);
    EXPECT_EQ(prep_stage->stream_seen_by_stage_, cache.capture_stream);
}

TEST(Test__GraphSegmentCache, ReplaySkipsCaptureOnlyPreparation)
{
    ComputeGraph graph;
    auto *prep_stage = addFakeGraphLaunchPrepStage(
        graph,
        "capture_only",
        DeviceId::cuda(0),
        GraphLaunchPreparationPolicy::CaptureOnly);

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"capture_only"};
    cache.segments.back().capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);

    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = nullptr,
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        /*current_step=*/3,
        hooks);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(prep_stage->prepare_calls_, 0)
        << "Capture-only setup must already be embodied by the executable graph.";
    EXPECT_EQ(prep_stage->execute_calls_, 0);
}

/** @test One actual cold controller dispatch owns preparation, recording and reset replay. */
TEST(Test__GraphSegmentCache, ColdCaptureOriginalWorkerLifecycle)
{
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)}) {
        SCOPED_TRACE(device.toString());
        FakeReplayGPUContext worker;
        llaminar2::testing::MockDeviceContext context(device, device.is_cuda()
            ? ComputeBackendType::GPU_CUDA : ComputeBackendType::GPU_ROCM);
        for (int replay = 0; replay < 20; ++replay) {
            SCOPED_TRACE(replay);
            ComputeGraph graph;
            auto* stage = addFakeGraphLaunchPrepStage(graph, "original", device);
            DeviceGraphExecutor::GraphSegmentCache cache;
            ASSERT_TRUE(cache.ensureCaptureStream(&worker));
            cache.segments.emplace_back();
            cache.segments.back().capturable = true;
            cache.segments.back().stage_names = {"original"};
            const auto exact_stream = cache.capture_stream;
            stage->prepare_observer_ = [&](IDeviceContext* actual, void* stream) {
                EXPECT_TRUE(worker.ownsCurrentThread());
                EXPECT_EQ(actual, &context);
                EXPECT_EQ(stream, exact_stream);
            };
            bool fail_prebind = false;
            DeviceGraphCaptureController::ReplayHooks hooks{
                .prebind_storage = [&](const auto&) {
                    EXPECT_TRUE(worker.ownsCurrentThread());
                    if (fail_prebind) throw std::runtime_error("recorded cold preparation failure");
                    return true;
                },
                .cohere_inputs = [](const auto&) { return true; },
                .execute_node = [&](ComputeNode& node) {
                    EXPECT_TRUE(worker.ownsCurrentThread());
                    EXPECT_EQ(node.stage->gpuStream(), exact_stream);
                    EXPECT_EQ(stage->prepare_calls_, 1);
                    return node.stage->execute(&context);
                },
                .record_snapshot_copies = [](ComputeNode&, void*) { return true; },
                .post_launch = [](auto&, void*) {},
            };
            const auto invoke = [&] {
                return DeviceGraphCaptureController::executeCapturePhase(
                    graph, cache, &context, &worker, false, 2, hooks);
            };
            // A broken dispatcher must fail at worker entry, before touching any stage.
            worker.broken_dispatch_ = true;
            EXPECT_THROW(invoke(), std::logic_error);
            EXPECT_EQ(stage->prepare_calls_, 0);
            EXPECT_EQ(stage->execute_calls_, 0);
            EXPECT_FALSE(worker.ownsCurrentThread());
            worker.broken_dispatch_ = false;
            // The original exception unwinds worker identity; the same cache remains usable.
            fail_prebind = true;
            EXPECT_THROW(invoke(), std::runtime_error);
            EXPECT_FALSE(worker.ownsCurrentThread());
            EXPECT_EQ(stage->prepare_calls_, 0);
            EXPECT_EQ(stage->execute_calls_, 0);
            fail_prebind = false;
            const int before = worker.worker_submissions_;
            if (replay % 2 == 0) {
                EXPECT_TRUE(invoke().success);
            } else {
                worker.submitAndWait([&] {
                    const int entered = worker.worker_submissions_;
                    EXPECT_TRUE(invoke().success);
                    EXPECT_EQ(worker.worker_submissions_, entered);
                    EXPECT_TRUE(worker.ownsCurrentThread());
                });
            }
            EXPECT_EQ(worker.worker_submissions_, before + 1);
            EXPECT_EQ(stage->prepare_calls_, 1);
            EXPECT_EQ(stage->execute_calls_, 1);
            EXPECT_FALSE(worker.ownsCurrentThread());
            cache.reset();
            graph.clear();
            EXPECT_FALSE(worker.ownsCurrentThread());
        }
    }
}

/** @test The actual recording hook diagnoses its original stage and unwinds without replacing the exception. */
TEST(Test__GraphSegmentCache, CaptureHookExceptionPreservesStageContextAndUnwindsActivity)
{
    struct RecordedCaptureFailure final : std::logic_error {
        explicit RecordedCaptureFailure(int token) : std::logic_error("recorded unjoined external producer"), token(token) {}
        int token;
    };
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        SCOPED_TRACE(device.toString());
        FakeReplayGPUContext worker;
        llaminar2::testing::MockDeviceContext context(device, device.is_cuda()
            ? ComputeBackendType::GPU_CUDA : ComputeBackendType::GPU_ROCM);
        ComputeGraph graph;
        auto *stage = addFakeGraphLaunchPrepStage(graph, "throwing_external_producer", device);
        DeviceGraphExecutor::GraphSegmentCache cache;
        cache.perf_context = "decode_diagnostic";
        ASSERT_TRUE(cache.ensureCaptureStream(&worker));
        cache.segments.emplace_back();
        auto &segment = cache.segments.back();
        segment.capturable = true;
        segment.stage_names = {"throwing_external_producer"};
        segment.capture_wave_ordinal = 7;
        segment.capture_wave_identity = "recorded_source_wave";
        std::vector<GraphCaptureActivityTransition> activity;
        stage->capture_activity_observer_ = [&](IDeviceContext *actual, void *stream, auto transition) {
            EXPECT_EQ(actual, &context);
            EXPECT_EQ(stream, cache.capture_stream);
            EXPECT_TRUE(worker.ownsCurrentThread());
            activity.push_back(transition);
        };
        const auto original = std::make_exception_ptr(RecordedCaptureFailure(617));
        int hook_calls = 0;
        DeviceGraphCaptureController::ReplayHooks hooks{
            .prebind_storage = [](const auto &) { return true; },
            .cohere_inputs = [](const auto &) { return true; },
            .execute_node = [&](ComputeNode &node) -> bool {
                ++hook_calls;
                EXPECT_EQ(node.stage.get(), stage);
                EXPECT_TRUE(worker.ownsCurrentThread());
                EXPECT_TRUE(isGraphCaptureActive());
                std::rethrow_exception(original);
            },
            .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
            .post_launch = [](auto &, void *) {},
        };
        std::exception_ptr caught;
        ::testing::internal::CaptureStderr();
        try {
            (void)DeviceGraphCaptureController::executeCapturePhase(
                graph, cache, &context, &worker, false, 2, hooks);
        } catch (...) { caught = std::current_exception(); }
        const std::string diagnostic = ::testing::internal::GetCapturedStderr();
        ASSERT_TRUE(caught);
        EXPECT_EQ(caught, original);
        try { std::rethrow_exception(caught); }
        catch (const RecordedCaptureFailure &failure) {
            EXPECT_EQ(failure.token, 617);
            EXPECT_STREQ(failure.what(), "recorded unjoined external producer");
        } catch (...) { FAIL() << "Controller replaced the original typed exception"; }
        EXPECT_EQ(hook_calls, 1);
        EXPECT_FALSE(worker.ownsCurrentThread());
        EXPECT_FALSE(isGraphCaptureActive());
        ASSERT_EQ(activity.size(), 2u);
        EXPECT_EQ(activity[0], GraphCaptureActivityTransition::Entering);
        EXPECT_EQ(activity[1], GraphCaptureActivityTransition::Aborted);
        const auto *capture = dynamic_cast<const FakeReplayGraphCapture *>(segment.capture.get());
        ASSERT_NE(capture, nullptr);
        EXPECT_FALSE(capture->capturing_);
        EXPECT_EQ(capture->begin_capture_calls_, 1);
        EXPECT_EQ(capture->end_capture_calls_, 1);
        EXPECT_EQ(capture->instantiate_calls_, 0);
        EXPECT_EQ(capture->launch_calls_, 0);
        EXPECT_NE(diagnostic.find("stage=throwing_external_producer"), std::string::npos);
        EXPECT_NE(diagnostic.find(std::string("type=") + computeStageTypeName(ComputeStageType::COPY)), std::string::npos);
        EXPECT_NE(diagnostic.find("participant_device=" + device.toString()), std::string::npos);
        EXPECT_NE(diagnostic.find("segment=0 wave=7 wave_identity=recorded_source_wave context=decode_diagnostic"), std::string::npos);
        EXPECT_NE(diagnostic.find("exception=recorded unjoined external producer"), std::string::npos);
    }
}

TEST(Test__GraphSegmentCache, CapturePhasePreparesGraphLaunchMetadataBeforeRecording)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    ComputeGraph graph;
    auto *prep_stage = addFakeGraphLaunchPrepStage(graph, "row_select", DeviceId::rocm(0));

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    cache.perf_context = "main_verifier";
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"row_select"};

    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);

    int prebind_calls = 0;
    int coherence_calls = 0;
    std::vector<std::string> transaction_order;
    DeviceGraphCaptureController::ReplayHooks hooks{
        .prebind_storage = [&](const DeviceGraphExecutor::GraphSegment &segment)
        {
            ++prebind_calls;
            transaction_order.emplace_back("prebind_storage");
            return segment.stage_names == std::vector<std::string>{"row_select"} &&
                   prep_stage->prepare_calls_ == 0;
        },
        .cohere_inputs = [&](const DeviceGraphExecutor::GraphSegment &segment)
        {
            ++coherence_calls;
            transaction_order.emplace_back("cohere_inputs");
            return segment.stage_names == std::vector<std::string>{"row_select"} &&
                   prep_stage->prepare_calls_ == 1;
        },
        .execute_node = [&](ComputeNode &node)
        {
            return node.stage && node.stage->execute(&ctx);
        },
        .prepare_snapshot_manifest = [&]()
        {
            transaction_order.emplace_back("prepare_snapshot_manifest");
            return cache.capture_stream != nullptr &&
                   prep_stage->prepare_calls_ == 1 &&
                   coherence_calls == 0;
        },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
        .capture_boundary = [&](const std::string &, void *stream)
        {
            transaction_order.emplace_back("capture_boundary");
            return stream == cache.capture_stream && coherence_calls == 1;
        },
    };

    const auto result = DeviceGraphCaptureController::executeCapturePhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/false,
        /*current_step=*/2,
        hooks);

    ASSERT_TRUE(result.success);
    EXPECT_FALSE(result.reset_cache);
    EXPECT_EQ(prep_stage->prepare_calls_, 1);
    EXPECT_EQ(prep_stage->execute_calls_, 1);
    EXPECT_TRUE(prep_stage->executed_after_prepare_)
        << "Mutable row metadata must be uploaded before beginCapture records the stage body.";
    EXPECT_EQ(prep_stage->last_ctx_, &ctx);
    EXPECT_EQ(prep_stage->last_stream_, cache.capture_stream);
    EXPECT_NE(prep_stage->last_stream_, nullptr);
    EXPECT_EQ(prep_stage->stream_seen_by_stage_, cache.capture_stream);
    EXPECT_EQ(prebind_calls, 1);
    EXPECT_EQ(coherence_calls, 1);
    ASSERT_GE(transaction_order.size(), 4u);
    EXPECT_EQ(transaction_order.front(), "prebind_storage")
        << "Stable arena addresses must exist before launch metadata is prepared.";
    EXPECT_EQ(transaction_order[1], "prepare_snapshot_manifest")
        << "The complete snapshot arena must bind once after every stage has "
           "prepared stable launch metadata and before any capture unit begins.";
    EXPECT_EQ(transaction_order[2], "cohere_inputs");
    EXPECT_EQ(transaction_order[3], "capture_boundary")
        << "External producer events must be joined before the domain-level "
           "capture-begin rendezvous.";

    const auto records = PerfStatsCollector::snapshot({"forward_graph"});
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            records,
            "full_graph_capture_executable_nodes",
            {{"attribution", "graph_replay_metadata"},
             {"executable_family", std::to_string(cache.evidence_family)},
             {"backend", "FakeReplay"},
             {"context", "main_verifier"},
             {"first_stage", "row_select"},
             {"graph_capture_scope", "full_graph_capture_plan"},
             {"last_stage", "row_select"},
             {"source", "full_graph_capture"},
             {"stage_count", "1"},
             {"type", "captured_executable"}}),
        1.0);
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            records,
            "full_graph_capture_stage_types",
            {{"attribution", "graph_replay_metadata"},
             {"context", "main_verifier"},
             {"graph_capture_scope", "full_graph_capture_plan"},
             {"source", "full_graph_capture"},
             {"stage_type", "COPY"},
             {"type", "captured_executable"}}),
        1.0);

    PerfStatsCollector::reset();
}

/**
 * @brief Reject native capture when its exact-stream input preflight is absent.
 *
 * A missing hook used to let capture begin and defer coherence discovery to a
 * stage inside the CUDA/HIP transaction. Importing that external event is
 * illegal and can strand sibling LocalTP participants in collective teardown.
 */
TEST(Test__GraphSegmentCache, CapturePhaseRejectsMissingInputPreflight)
{
    ComputeGraph graph;
    addFakeGraphLaunchPrepStage(graph, "row_select", DeviceId::cuda(0));

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"row_select"};

    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0),
        ComputeBackendType::GPU_CUDA);
    DeviceGraphCaptureController::ReplayHooks hooks{
        .prebind_storage = [](const DeviceGraphExecutor::GraphSegment &)
        {
            return true;
        },
        .cohere_inputs = nullptr,
        .execute_node = [&](ComputeNode &node)
        {
            return node.stage && node.stage->execute(&ctx);
        },
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeCapturePhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/false,
        /*current_step=*/2,
        hooks);

    EXPECT_FALSE(result.success);
    EXPECT_TRUE(result.reset_cache);
    EXPECT_EQ(cache.segments.front().capture, nullptr)
        << "The backend capture object must not exist before input preflight.";
}

/**
 * @brief Prove capture failure closes the backend transaction without recovery.
 *
 * The production ROCm long-context regression left a stream capturing after a
 * stage rejected graph recording, then attempted stream synchronization and
 * selective eager re-execution. This hardware-free test locks in the required
 * transaction semantics without initializing a GPU.
 */
TEST(Test__GraphSegmentCache, CaptureStageFailureEndsCaptureAndStopsExecution)
{
    ComputeGraph graph;
    auto failing_stage =
        std::make_unique<FakeCaptureFailureStage>(DeviceId::rocm(0));
    auto *failing_stage_ptr = failing_stage.get();
    graph.addNode(
        "capture_failure",
        std::move(failing_stage),
        DeviceId::rocm(0));

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"capture_failure"};

    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::rocm(0),
        ComputeBackendType::GPU_ROCM);
    DeviceGraphCaptureController::ReplayHooks hooks{
        .prebind_storage = [](const DeviceGraphExecutor::GraphSegment &)
        {
            return true;
        },
        .cohere_inputs = [](const DeviceGraphExecutor::GraphSegment &)
        {
            return true;
        },
        .execute_node = [&](ComputeNode &node)
        {
            return node.stage && node.stage->execute(&ctx);
        },
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeCapturePhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/false,
        /*current_step=*/2,
        hooks);

    EXPECT_FALSE(result.success);
    EXPECT_TRUE(result.reset_cache);
    ASSERT_NE(cache.segments.front().capture, nullptr);
    auto *capture = dynamic_cast<FakeReplayGraphCapture *>(
        cache.segments.front().capture.get());
    ASSERT_NE(capture, nullptr);
    EXPECT_EQ(capture->begin_capture_calls_, 1);
    EXPECT_EQ(capture->end_capture_calls_, 1);
    EXPECT_FALSE(capture->capturing_);
    EXPECT_EQ(failing_stage_ptr->execute_calls_, 1)
        << "A capture failure must not re-execute the failed stage eagerly";
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0)
        << "Capture entry and failure handling must not synchronize the stream";
    EXPECT_EQ(gpu_ctx.events_created_, 0)
        << "Native capture entry must not allocate a host-observed fence.";
    EXPECT_EQ(gpu_ctx.events_recorded_, 0);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 0)
        << "Capture failure cleanup must close capture without a host wait.";
}

TEST(Test__GraphSegmentCache, CaptureManualSegmentRecordsSnapshotsAfterExecuteNodeCallback)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "manual_stage", false);

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.segments.emplace_back();
    cache.segments.back().capturable = false;
    cache.segments.back().stage_names = {"manual_stage"};

    llaminar2::testing::MockDeviceContext ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    int execute_calls = 0;
    int prepare_snapshot_calls = 0;
    int record_snapshot_calls = 0;
    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = [&](ComputeNode &node)
        {
            ++execute_calls;
            return node.stage && node.stage->execute(&ctx);
        },
        .prepare_snapshot_manifest = [&]()
        {
            ++prepare_snapshot_calls;
            return cache.capture_stream != nullptr;
        },
        .record_snapshot_copies = [&](ComputeNode &, void *stream)
        {
            ++record_snapshot_calls;
            return stream == cache.capture_stream;
        },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeCapturePhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/true,
        /*current_step=*/2,
        hooks);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(execute_calls, 1);
    EXPECT_EQ(prepare_snapshot_calls, 1)
        << "Manual-only capture still needs one complete graph snapshot arena "
           "before it can record point-in-time copies.";
    EXPECT_EQ(record_snapshot_calls, 1)
        << "Manual capture segments must snapshot even when they execute through execute_node.";
}

TEST(Test__GraphSegmentCache, ReplayManualSegmentRecordsSnapshotsAfterExecuteNodeCallback)
{
    ComputeGraph graph;
    addFakeSegmentStage(graph, "manual_stage", false);

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.perf_context = "manual_snapshot_regression";
    cache.segments.emplace_back();
    cache.segments.back().capturable = false;
    cache.segments.back().stage_names = {"manual_stage"};

    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);

    int execute_calls = 0;
    int prepare_snapshot_calls = 0;
    int record_snapshot_calls = 0;
    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = [&](ComputeNode &node)
        {
            ++execute_calls;
            return node.stage && node.stage->execute(&ctx);
        },
        .prepare_snapshot_manifest = [&]()
        {
            ++prepare_snapshot_calls;
            return cache.capture_stream != nullptr;
        },
        .record_snapshot_copies = [&](ComputeNode &, void *stream)
        {
            ++record_snapshot_calls;
            return stream == cache.capture_stream;
        },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/true,
        /*collectives_graph_capturable=*/false,
        /*current_step=*/3,
        hooks);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(execute_calls, 1);
    EXPECT_EQ(prepare_snapshot_calls, 0);
    EXPECT_EQ(record_snapshot_calls, 1)
        << "Manual replay segments must snapshot even when they execute through execute_node.";
}

TEST(Test__GraphSegmentCache, ReplayPhaseStageGpuPerfStatsCanRequestGraphCapturedEvents)
{
    ScopedEnvVar disable_legacy_profile("LLAMINAR_PROFILING", "0");
    ScopedEnvVar disable_stage_timing("LLAMINAR_GPU_STAGE_TIMING", "0");
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnvVar stage_gpu_filter("LLAMINAR_PERF_STATS_FILTER", "stage_gpu");
    PerfStatsCollector::reset();

    ComputeGraph graph;
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.perf_context = "main_decode";
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"captured_decode_graph"};
    cache.segments.back().capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
    ASSERT_TRUE(DeviceGraphCaptureController::prepareReplayGpuTiming(
        cache,
        &gpu_ctx,
        "CUDA:0"));
    const int events_created_during_capture_setup = gpu_ctx.events_created_;

    llaminar2::testing::MockDeviceContext ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = nullptr,
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        /*current_step=*/5,
        hooks);

    ASSERT_TRUE(result.success);

    const auto stage_records = PerfStatsCollector::snapshot({"stage_gpu"});
    const PerfStatsCollector::Tags total_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"attribution", "gpu_event"},
        {"context", "main_decode"},
        {"graph_capture_scope", "full_graph_replay_events"},
        {"graph_count", "1"},
        {"source", "full_graph_capture"},
        {"stage_count", "1"},
        {"sync_scope", "stream_synchronized"},
        {"timing_scope", "total_replay_gpu_event"},
        {"type", "capturable"}};
    const PerfStatsCollector::Tags segment_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"attribution", "gpu_event"},
        {"context", "main_decode"},
        {"first_stage", "captured_decode_graph"},
        {"graph_capture_scope", "full_graph_replay_events"},
        {"graph_index", "0"},
        {"last_stage", "captured_decode_graph"},
        {"source", "full_graph_capture"},
        {"stage_count", "1"},
        {"sync_scope", "stream_synchronized"},
        {"timing_scope", "graph_replay_gpu_event"},
        {"type", "capturable"}};

    EXPECT_EQ(findTimerCount(stage_records, "stage_gpu", "graph_replay.total", total_tags), 1u);
    EXPECT_EQ(findTimerCount(stage_records, "stage_gpu", "graph_replay.graph", segment_tags), 1u);
    EXPECT_EQ(events_created_during_capture_setup, 32);
    EXPECT_EQ(gpu_ctx.events_created_, events_created_during_capture_setup + 1);
    EXPECT_EQ(gpu_ctx.events_recorded_, 3);
    EXPECT_EQ(gpu_ctx.event_elapsed_queries_, 1);
    EXPECT_EQ(gpu_ctx.events_destroyed_, 0);

    PerfStatsCollector::reset();
}

TEST(Test__GraphSegmentCache, DeferredReplayStageGpuStatsUseAsynchronousEventReclamation)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnvVar enable_stage_timing("LLAMINAR_GPU_STAGE_TIMING", "1");
    PerfStatsCollector::reset();

    ComputeGraph graph;
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.perf_context = "mtp_decode_sidecar";
    cache.replay_workload = {
        .seq_len = 7,
        .batch_size = 2,
        .m = 14,
        .all_position_rows = 12,
        .verifier_outcome_mode = static_cast<uint8_t>(
            MTPVerifierOutcomeGraphMode::StochasticRejection),
        .position_policy = static_cast<uint8_t>(
            ForwardPositionPolicy::ExplicitRows),
        .moe_placement_epoch = 29,
        .decode = true,
        .all_position_logits = true,
        .live_mtp_request_batch_condition = false,
    };
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"sidecar_graph"};
    cache.segments.back().capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
    ASSERT_TRUE(DeviceGraphCaptureController::prepareReplayGpuTiming(
        cache,
        &gpu_ctx,
        "ROCm:0"));
    const int events_created_during_capture_setup = gpu_ctx.events_created_;
    gpu_ctx.query_event_ready_ = false;

    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);

    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = nullptr,
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        /*current_step=*/7,
        hooks,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 0);
    EXPECT_EQ(gpu_ctx.events_created_, events_created_during_capture_setup)
        << "Deferred replay must not allocate timing events in the hot path.";
    EXPECT_TRUE(PerfStatsCollector::snapshot({"stage_gpu"}).empty())
        << "An incomplete asynchronous timing interval must remain cache-owned.";

    gpu_ctx.query_event_ready_ = true;
    ASSERT_TRUE(DeviceGraphCaptureController::reclaimReplayGpuTimingNonblocking(
        cache,
        &gpu_ctx));

    const auto stage_records = PerfStatsCollector::snapshot({"stage_gpu"});
    const PerfStatsCollector::Tags total_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"all_position_logits", "true"},
        {"all_position_rows", "12"},
        {"attribution", "gpu_event"},
        {"batch_size", "2"},
        {"context", "mtp_decode_sidecar"},
        {"decode", "true"},
        {"graph_capture_scope", "full_graph_replay_events"},
        {"graph_count", "1"},
        {"live_mtp_request_batch_condition", "false"},
        {"m", "14"},
        {"moe_placement_epoch", "29"},
        {"position_policy", std::to_string(static_cast<uint8_t>(
                                ForwardPositionPolicy::ExplicitRows))},
        {"seq_len", "7"},
        {"source", "full_graph_capture"},
        {"stage_count", "1"},
        {"sync_scope", "asynchronous_event_reclaimed"},
        {"timing_scope", "total_replay_gpu_event"},
        {"type", "capturable"},
        {"verifier_outcome_mode", std::to_string(static_cast<uint8_t>(
                                      MTPVerifierOutcomeGraphMode::StochasticRejection))}};
    const PerfStatsCollector::Tags segment_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"all_position_logits", "true"},
        {"all_position_rows", "12"},
        {"attribution", "gpu_event"},
        {"batch_size", "2"},
        {"context", "mtp_decode_sidecar"},
        {"decode", "true"},
        {"first_stage", "sidecar_graph"},
        {"graph_capture_scope", "full_graph_replay_events"},
        {"graph_index", "0"},
        {"last_stage", "sidecar_graph"},
        {"live_mtp_request_batch_condition", "false"},
        {"m", "14"},
        {"moe_placement_epoch", "29"},
        {"position_policy", std::to_string(static_cast<uint8_t>(
                                ForwardPositionPolicy::ExplicitRows))},
        {"seq_len", "7"},
        {"source", "full_graph_capture"},
        {"stage_count", "1"},
        {"sync_scope", "asynchronous_event_reclaimed"},
        {"timing_scope", "graph_replay_gpu_event"},
        {"type", "capturable"},
        {"verifier_outcome_mode", std::to_string(static_cast<uint8_t>(
                                      MTPVerifierOutcomeGraphMode::StochasticRejection))}};

    EXPECT_EQ(findTimerCount(stage_records, "stage_gpu", "graph_replay.total", total_tags), 1u);
    EXPECT_EQ(findTimerCount(stage_records, "stage_gpu", "graph_replay.graph", segment_tags), 1u);
    EXPECT_EQ(gpu_ctx.events_created_, events_created_during_capture_setup);
    EXPECT_EQ(gpu_ctx.events_recorded_, 2);
    EXPECT_EQ(gpu_ctx.event_elapsed_queries_, 1);
    EXPECT_EQ(gpu_ctx.events_destroyed_, 0);

    const auto forward_records = PerfStatsCollector::snapshot({"forward_graph"});
    const PerfStatsCollector::Tags deferred_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"all_position_logits", "true"},
        {"all_position_rows", "12"},
        {"batch_size", "2"},
        {"context", "mtp_decode_sidecar"},
        {"decode", "true"},
        {"graph_count", "1"},
        {"live_mtp_request_batch_condition", "false"},
        {"m", "14"},
        {"moe_placement_epoch", "29"},
        {"position_policy", std::to_string(static_cast<uint8_t>(
                                ForwardPositionPolicy::ExplicitRows))},
        {"seq_len", "7"},
        {"stage_count", "1"},
        {"type", "capturable"},
        {"verifier_outcome_mode", std::to_string(static_cast<uint8_t>(
                                      MTPVerifierOutcomeGraphMode::StochasticRejection))}};
    EXPECT_DOUBLE_EQ(findCounterValue(
                         forward_records,
                         "full_graph_replay_final_sync_deferred",
                         deferred_tags),
                     1.0);

    PerfStatsCollector::reset();
}

TEST(Test__GraphSegmentCache, DeferredReplayTimingUsesBoundedNonblockingSamplingUnderBurstLoad)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnvVar enable_stage_timing("LLAMINAR_GPU_STAGE_TIMING", "1");
    PerfStatsCollector::reset();

    ComputeGraph graph;
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.perf_context = "mtp_shifted_prefill";
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"shifted_prefill_graph"};
    cache.segments.back().capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
    ASSERT_TRUE(DeviceGraphCaptureController::prepareReplayGpuTiming(
        cache,
        &gpu_ctx,
        "CUDA:0"));
    const int events_created_during_capture_setup = gpu_ctx.events_created_;
    gpu_ctx.query_event_ready_ = false;

    llaminar2::testing::MockDeviceContext ctx(
        DeviceId::cuda(0),
        ComputeBackendType::GPU_CUDA);
    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = nullptr,
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    constexpr uint64_t kReplayBurst = 20;
    for (uint64_t replay = 0; replay < kReplayBurst; ++replay)
    {
        const auto result = DeviceGraphCaptureController::executeReplayPhase(
            graph,
            cache,
            &ctx,
            &gpu_ctx,
            /*has_collective_nodes=*/false,
            /*collectives_graph_capturable=*/false,
            /*current_step=*/replay + 1,
            hooks,
            /*force_recapture=*/false,
            /*defer_final_sync=*/true);
        ASSERT_TRUE(result.success) << "replay=" << replay;
    }

    EXPECT_EQ(gpu_ctx.events_created_, events_created_during_capture_setup);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);
    EXPECT_EQ(cache.replay_gpu_timing_busy_samples, 4u);
    EXPECT_EQ(gpu_ctx.events_recorded_, 32)
        << "Only the sixteen capture-owned slots may record start/stop pairs.";

    gpu_ctx.query_event_ready_ = true;
    ASSERT_TRUE(DeviceGraphCaptureController::reclaimReplayGpuTimingNonblocking(
        cache,
        &gpu_ctx));
    EXPECT_EQ(cache.replay_gpu_timing_busy_samples, 0u);

    const auto stage_records = PerfStatsCollector::snapshot({"stage_gpu"});
    const PerfStatsCollector::Tags total_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"attribution", "gpu_event"},
        {"context", "mtp_shifted_prefill"},
        {"graph_capture_scope", "full_graph_replay_events"},
        {"graph_count", "1"},
        {"source", "full_graph_capture"},
        {"stage_count", "1"},
        {"sync_scope", "asynchronous_event_reclaimed"},
        {"timing_scope", "total_replay_gpu_event"},
        {"type", "capturable"}};
    EXPECT_EQ(
        findTimerCount(
            stage_records,
            "stage_gpu",
            "graph_replay.total",
            total_tags),
        16u);

    const auto forward_records =
        PerfStatsCollector::snapshot({"forward_graph"});
    const PerfStatsCollector::Tags sampling_tags = {
        {"context", "mtp_shifted_prefill"},
        {"sampling_policy", "bounded_nonblocking"}};
    EXPECT_DOUBLE_EQ(
        findCounterValue(
            forward_records,
            "replay_gpu_timing_busy_samples",
            sampling_tags),
        4.0);

    PerfStatsCollector::reset();
}

TEST(Test__GraphSegmentCache, CudaDeferredReplayDoesNotSynchronizeCapturedSegment)
{
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnvVar disable_stage_timing("LLAMINAR_GPU_STAGE_TIMING", "0");
    ScopedEnvVar disable_perf_stage_timing("LLAMINAR_PERF_STATS_GPU_STAGE_TIMING", "0");
    PerfStatsCollector::reset();

    ComputeGraph graph;
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.perf_context = "moe_rebalance_maintenance";
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"maintenance_graph"};
    cache.segments.back().capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);

    llaminar2::testing::MockDeviceContext ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = nullptr,
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/false,
        /*collectives_graph_capturable=*/false,
        /*current_step=*/11,
        hooks,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0)
        << "Deferred CUDA replay must not synchronize the captured segment; "
           "callers order completion through stream/event dependencies.";
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 0);

    const auto records = PerfStatsCollector::snapshot({"forward_graph"});
    const PerfStatsCollector::Tags deferred_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"context", "moe_rebalance_maintenance"},
        {"graph_count", "1"},
        {"stage_count", "1"},
        {"type", "capturable"}};
    EXPECT_DOUBLE_EQ(findCounterValue(
                         records,
                         "full_graph_replay_final_sync_deferred",
                         deferred_tags),
                     1.0);

    PerfStatsCollector::reset();
}

TEST(Test__GraphSegmentCache, CapturedCollectiveReplayDefersFinalFenceWithoutOptIn)
{
    ScopedEnvVar disable_collective_defer("LLAMINAR_GPU_GRAPH_DEFER_CAPTURED_COLLECTIVE_FINAL_SYNC", "0");
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    mutableDebugEnv().execution.reload();
    PerfStatsCollector::reset();
    ASSERT_FALSE(debugEnv().execution.gpu_graph_defer_captured_collective_final_sync);

    ComputeGraph graph;
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.perf_context = "main_decode";
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"captured_collective_graph"};
    cache.segments.back().capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
    llaminar2::testing::MockDeviceContext ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = nullptr,
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/true,
        /*collectives_graph_capturable=*/true,
        /*current_step=*/9,
        hooks,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(gpu_ctx.synchronize_stream_checked_calls_, 0);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0)
        << "A fully captured collective graph is one device-owned replay DAG";

    const auto records = PerfStatsCollector::snapshot({"forward_graph"});
    const PerfStatsCollector::Tags deferred_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"context", "main_decode"},
        {"graph_count", "1"},
        {"stage_count", "1"},
        {"type", "capturable"}};
    EXPECT_DOUBLE_EQ(findCounterValue(
                         records,
                         "full_graph_replay_final_sync_deferred",
                         deferred_tags),
                     1.0);

    PerfStatsCollector::reset();
}

TEST(Test__GraphSegmentCache, CapturedCollectiveReplayCanDeferFinalSyncWithOptIn)
{
    ScopedEnvVar enable_collective_defer("LLAMINAR_GPU_GRAPH_DEFER_CAPTURED_COLLECTIVE_FINAL_SYNC", "1");
    ScopedEnvVar enable_json("LLAMINAR_PERF_STATS_JSON", "1");
    ScopedEnvVar enable_stage_timing("LLAMINAR_GPU_STAGE_TIMING", "1");
    mutableDebugEnv().execution.reload();
    PerfStatsCollector::reset();

    ComputeGraph graph;
    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor::GraphSegmentCache cache;
    ASSERT_TRUE(cache.ensureCaptureStream(&gpu_ctx));
    cache.perf_context = "main_decode";
    cache.segments.emplace_back();
    cache.segments.back().capturable = true;
    cache.segments.back().stage_names = {"captured_collective_graph"};
    cache.segments.back().capture =
        std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
    ASSERT_TRUE(DeviceGraphCaptureController::prepareReplayGpuTiming(
        cache,
        &gpu_ctx,
        "ROCm:0"));
    const int events_created_during_capture_setup = gpu_ctx.events_created_;

    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);

    DeviceGraphCaptureController::ReplayHooks hooks{
        .cohere_inputs = nullptr,
        .execute_node = nullptr,
        .prepare_snapshot_manifest = []() { return true; },
        .record_snapshot_copies = [](ComputeNode &, void *) { return true; },
        .post_launch = [](DeviceGraphExecutor::GraphSegment &, void *) {},
    };

    const auto result = DeviceGraphCaptureController::executeReplayPhase(
        graph,
        cache,
        &ctx,
        &gpu_ctx,
        /*has_collective_nodes=*/true,
        /*collectives_graph_capturable=*/true,
        /*current_step=*/10,
        hooks,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true);

    ASSERT_TRUE(result.success);
    EXPECT_EQ(gpu_ctx.synchronize_stream_calls_, 0);
    EXPECT_EQ(gpu_ctx.events_synchronized_, 0);
    EXPECT_EQ(gpu_ctx.events_created_, events_created_during_capture_setup)
        << "Captured-collective replay must borrow only capture-owned timing events.";

    const auto records = PerfStatsCollector::snapshot({"forward_graph"});
    const PerfStatsCollector::Tags deferred_tags = {
        {"executable_family", std::to_string(cache.evidence_family)},
        {"context", "main_decode"},
        {"graph_count", "1"},
        {"stage_count", "1"},
        {"type", "capturable"}};
    EXPECT_DOUBLE_EQ(findCounterValue(
                         records,
                         "full_graph_replay_final_sync_deferred",
                         deferred_tags),
                     1.0);

    PerfStatsCollector::reset();
}

TEST(Test__GraphSegmentCache, VariantSignatureChangeRecapturesBeforeReplay)
{
    ComputeGraph graph;
    uint64_t variant = 0x11;
    addFakeSegmentStage(
        graph,
        "bucketed_attention",
        true,
        false,
        ComputeStageType::ATTENTION,
        false,
        false,
        false,
        &variant,
        DeviceId::rocm(0));

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    DeviceGraphExecutor::GraphSegmentCache cache;
    int worker_resolver_calls = 0;
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            ++worker_resolver_calls;
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);

    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx));
    EXPECT_TRUE(cache.initialized);
    EXPECT_FALSE(cache.needs_capture);
    EXPECT_EQ(cache.decode_step, 1u);
    const uint64_t first_signature = cache.capture_variant_signature;
    ASSERT_NE(first_signature, 0u);

    graph.reset();
    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx));
    EXPECT_TRUE(cache.initialized);
    EXPECT_FALSE(cache.needs_capture);
    EXPECT_EQ(cache.decode_step, 2u);

    variant = 0x22;
    graph.reset();
    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx));

    EXPECT_TRUE(cache.initialized);
    EXPECT_FALSE(cache.needs_capture)
        << "Variant recapture must atomically install the replacement executable.";
    EXPECT_EQ(cache.decode_step, 1u);
    EXPECT_EQ(cache.variant_recapture_count, 1u);
    EXPECT_NE(cache.capture_variant_signature, first_signature);
    EXPECT_EQ(worker_resolver_calls, 0)
        << "Variant recapture already owns an explicit worker and must not resolve a second physical context.";
}

TEST(Test__GraphSegmentCache,
     MaterializeWithoutLaunchSealsPostPreparationVariantSignature)
{
    class PrepSealedVariantStage final : public IComputeStage
    {
    public:
        PrepSealedVariantStage(DeviceId device, uint64_t *prepared_variant)
            : IComputeStage(device), prepared_variant_(prepared_variant)
        {
        }

        bool execute(IDeviceContext *) override { return true; }
        ComputeStageType type() const override { return ComputeStageType::GDN_PROJECTION; }
        std::string name() const override { return "prep_sealed_variant_stage"; }
        bool supportsBackend(ComputeBackendType) const override { return true; }
        CoherencePolicy coherencePolicy() const override { return CoherencePolicy::NONE; }
        bool isGraphCapturable() const override { return prepared_; }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override
        {
            return GraphLaunchPreparationPolicy::CaptureOnly;
        }
        bool prepareGraphLaunch(IDeviceContext *, void *stream) override
        {
            prepared_ = true;
            setGPUStream(stream);
            return true;
        }
        uint64_t graphCaptureVariantSignature() const override
        {
            return prepared_ ? *prepared_variant_ : 0x11u;
        }
        StageDumpInfo buildDumpInfoImpl() const override { return {}; }

    private:
        bool prepared_ = false;
        uint64_t *prepared_variant_ = nullptr;
    };

    uint64_t prepared_variant = 0x22u;
    ComputeGraph graph;
    graph.addNode(
        "retained_gdn",
        std::make_unique<PrepSealedVariantStage>(DeviceId::rocm(0), &prepared_variant),
        DeviceId::rocm(0));

    FakeReplayGPUContext gpu_ctx;
    DeviceGraphExecutor executor;
    BufferArena arena;
    executor.setArena(&arena);
    executor.setWorkerGPUContextResolver(
        [&](DeviceId device) -> IWorkerGPUContext *
        {
            return device.is_gpu() ? &gpu_ctx : nullptr;
        });
    DeviceGraphExecutor::GraphSegmentCache cache;
    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);

    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx,
        /*collective_nodes=*/nullptr,
        /*collectives_graph_capturable=*/false,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true,
        /*capture_boundary=*/{},
        DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph,
        /*launch_dependency=*/{},
        std::span<const BufferId>{},
        /*retained_parent_composer=*/{},
        DeviceGraphExecutor::GraphInitialSubmissionPolicy::MaterializeWithoutLaunch));
    ASSERT_TRUE(cache.initialized);
    ASSERT_FALSE(cache.needs_capture);
    ASSERT_EQ(cache.segments.size(), 1u);
    const IGPUGraphCapture *const original_capture = cache.segments.front().capture.get();
    const uint64_t original_capture_count = cache.successful_capture_count;
    const uint64_t sealed_signature = cache.capture_variant_signature;
    EXPECT_EQ(sealed_signature, DeviceGraphCaptureController::computeCaptureVariantSignature(graph));

    // Transaction 0 and steady replay must reuse the materialized executable
    // without triggering a spurious variant recapture that bumps capture_generation.
    for (int step = 0; step < 2; ++step)
    {
        graph.reset();
        ASSERT_TRUE(executor.executeWithCachedGraphReplay(
            graph,
            &ctx,
            cache,
            gpu_ctx.defaultStream(),
            &gpu_ctx,
            /*collective_nodes=*/nullptr,
            /*collectives_graph_capturable=*/false,
            /*force_recapture=*/false,
            /*defer_final_sync=*/true,
            /*capture_boundary=*/{},
            DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph,
            /*launch_dependency=*/{},
            std::span<const BufferId>{},
            /*retained_parent_composer=*/{},
            DeviceGraphExecutor::GraphInitialSubmissionPolicy::CaptureInstantiateAndLaunch));
        EXPECT_EQ(cache.variant_recapture_count, 0u);
        EXPECT_EQ(cache.successful_capture_count, original_capture_count);
        EXPECT_EQ(cache.segments.front().capture.get(), original_capture);
    }

    // Genuine post-capture drift must still invalidate and recapture cleanly.
    prepared_variant = 0x33u;
    graph.reset();
    ASSERT_TRUE(executor.executeWithCachedGraphReplay(
        graph,
        &ctx,
        cache,
        gpu_ctx.defaultStream(),
        &gpu_ctx,
        /*collective_nodes=*/nullptr,
        /*collectives_graph_capturable=*/false,
        /*force_recapture=*/false,
        /*defer_final_sync=*/true,
        /*capture_boundary=*/{},
        DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph,
        /*launch_dependency=*/{},
        std::span<const BufferId>{},
        /*retained_parent_composer=*/{},
        DeviceGraphExecutor::GraphInitialSubmissionPolicy::CaptureInstantiateAndLaunch));
    EXPECT_EQ(cache.variant_recapture_count, 1u);
    EXPECT_NE(cache.capture_variant_signature, sealed_signature);
}

TEST(Test__GraphSegmentCache, ROCmRecaptureSkipsInPlaceGraphUpdate)
{
    ComputeGraph graph;
    addFakeSegmentStage(
        graph,
        "verifier_graph",
        true,
        false,
        ComputeStageType::COPY,
        false,
        false,
        false,
        nullptr,
        DeviceId::rocm(0));

    DeviceGraphExecutor::GraphSegment segment;
    segment.capturable = true;
    segment.stage_names = {"verifier_graph"};
    auto capture = std::make_unique<FakeReplayGraphCapture>();
    FakeReplayGraphCapture *capture_ptr = capture.get();
    capture_ptr->supports_executable_update_ = false;
    segment.capture = std::move(capture);

    FakeReplayGPUContext gpu_ctx;
    int capture_stream = 0;
    bool post_launch_called = false;
    llaminar2::testing::MockDeviceContext ctx(DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);

    ASSERT_TRUE(DeviceGraphCaptureController::executeCapturedReplaySegmentRecapture(
        graph,
        segment,
        &ctx,
        &gpu_ctx,
        &capture_stream,
        /*segment_index=*/0,
        /*current_step=*/0,
        "unit_recapture",
        [](const DeviceGraphExecutor::GraphSegment &) { return true; },
        {},
        [](ComputeNode &) { return true; },
        DeviceGraphExecutor::GraphCaptureBoundaryHook{},
        /*auxiliary_branch=*/nullptr,
        [](ComputeNode &, void *)
        {
            return true;
        },
        DeviceGraphExecutor::GraphLaunchDependencyHook{},
        [&](DeviceGraphExecutor::GraphSegment &, void *)
        {
            post_launch_called = true;
        }));

    EXPECT_TRUE(post_launch_called);
    EXPECT_EQ(capture_ptr->try_update_calls_, 0);
    EXPECT_EQ(capture_ptr->instantiate_calls_, 1);
    EXPECT_EQ(capture_ptr->launch_calls_, 1);
}

TEST(Test__GraphSegmentCache, CUDARecaptureStillUsesInPlaceGraphUpdate)
{
    ComputeGraph graph;
    addFakeSegmentStage(
        graph,
        "verifier_graph",
        true,
        false,
        ComputeStageType::COPY,
        false,
        false,
        false,
        nullptr,
        DeviceId::cuda(0));

    DeviceGraphExecutor::GraphSegment segment;
    segment.capturable = true;
    segment.stage_names = {"verifier_graph"};
    auto capture = std::make_unique<FakeReplayGraphCapture>();
    FakeReplayGraphCapture *capture_ptr = capture.get();
    segment.capture = std::move(capture);

    FakeReplayGPUContext gpu_ctx;
    int capture_stream = 0;
    bool post_launch_called = false;
    llaminar2::testing::MockDeviceContext ctx(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);

    ASSERT_TRUE(DeviceGraphCaptureController::executeCapturedReplaySegmentRecapture(
        graph,
        segment,
        &ctx,
        &gpu_ctx,
        &capture_stream,
        /*segment_index=*/0,
        /*current_step=*/0,
        "unit_recapture",
        [](const DeviceGraphExecutor::GraphSegment &) { return true; },
        {},
        [](ComputeNode &) { return true; },
        DeviceGraphExecutor::GraphCaptureBoundaryHook{},
        /*auxiliary_branch=*/nullptr,
        [](ComputeNode &, void *)
        {
            return true;
        },
        DeviceGraphExecutor::GraphLaunchDependencyHook{},
        [&](DeviceGraphExecutor::GraphSegment &, void *)
        {
            post_launch_called = true;
        }));

    EXPECT_TRUE(post_launch_called);
    EXPECT_EQ(capture_ptr->try_update_calls_, 1);
    EXPECT_EQ(capture_ptr->instantiate_calls_, 0);
    EXPECT_EQ(capture_ptr->launch_calls_, 1);
}

/**
 * @brief A retained heterogeneous schedule preserves order and proof lifetime.
 *
 * Debug-only stage controllers are disabled explicitly so this test exercises
 * the same direct invocation path used by the Release ExpertOverlay follower.
 */
TEST(Test__RetainedMultiDeviceExecutionPlan,
     ReusesResolvedScheduleAndOnlyRevalidatesMutableWeights)
{
    ScopedEnvVar disable_profile("LLAMINAR_PROFILE_KERNELS", "0");
    ScopedEnvVar disable_dump("LLAMINAR_STAGE_DUMP_ENABLED", "0");
    ScopedEnvVar disable_input_validation("LLAMINAR_VALIDATE_INPUTS", "0");
    ScopedEnvVar disable_buffer_validation("LLAMINAR_VALIDATE_BUFFERS", "0");
    ScopedEnvVar disable_pointer_validation("LLAMINAR_VALIDATE_GPU_PTRS", "0");
    ScopedEnvVar disable_stage_trace("LLAMINAR_TRACE_STAGES", "0");
    ScopedEnvVar disable_stage_sync("LLAMINAR_SYNC_EACH_STAGE", "0");

    std::vector<std::string> execution_log;
    ComputeGraph graph;

    auto immutable = std::make_unique<FakeRetainedScheduleStage>(
        DeviceId::cpu(),
        PreparedWeightValidationLifetime::StageLifetime,
        &execution_log);
    immutable->name_ = "immutable";
    FakeRetainedScheduleStage *const immutable_ptr = immutable.get();
    graph.addNode("immutable", std::move(immutable), DeviceId::cpu());

    auto mutable_stage = std::make_unique<FakeRetainedScheduleStage>(
        DeviceId::cpu(),
        PreparedWeightValidationLifetime::PerExecution,
        &execution_log);
    mutable_stage->name_ = "mutable";
    FakeRetainedScheduleStage *const mutable_ptr = mutable_stage.get();
    graph.addNode("mutable", std::move(mutable_stage), DeviceId::cpu());
    graph.addDependency("mutable", "immutable");

    llaminar2::testing::MockDeviceContext cpu_context(
        DeviceId::cpu(), ComputeBackendType::CPU);
    const std::unordered_map<DeviceId, IDeviceContext *> contexts{
        {DeviceId::cpu(), &cpu_context}};
    DeviceGraphExecutor executor;
    DeviceGraphExecutor::RetainedMultiDeviceExecutionPlan plan;
    std::string error;

    ASSERT_TRUE(executor.prepareRetainedMultiDeviceExecutionPlan(
        graph, contexts, plan, &error))
        << error;
    EXPECT_EQ(immutable_ptr->validation_calls_, 1);
    EXPECT_EQ(mutable_ptr->validation_calls_, 1);

    ASSERT_TRUE(executor.executeRetainedMultiDevice(plan, &error)) << error;
    ASSERT_TRUE(executor.executeRetainedMultiDevice(plan, &error)) << error;
    EXPECT_EQ(
        execution_log,
        (std::vector<std::string>{
            "immutable", "mutable", "immutable", "mutable"}));
    EXPECT_EQ(immutable_ptr->execute_calls_, 2);
    EXPECT_EQ(mutable_ptr->execute_calls_, 2);
    EXPECT_EQ(immutable_ptr->validation_calls_, 1)
        << "StageLifetime proof must remain a setup-only operation.";
    EXPECT_EQ(mutable_ptr->validation_calls_, 3)
        << "PerExecution proof must run once while sealing and once per replay.";
}

/**
 * @brief Distinct-device nodes in one declarative wave execute concurrently.
 *
 * The two hardware-free GPU stages rendezvous inside execute(). Calling them
 * from a flattened host loop makes the first stage time out, while submitting
 * both to their persistent worker contexts lets the complete wave pass. CPU
 * dispatch and return nodes retain their declared predecessor ordering.
 */
TEST(Test__RetainedMultiDeviceExecutionPlan,
     SubmitsIndependentDistinctDeviceGPUWaveConcurrently)
{
    ScopedEnvVar disable_profile("LLAMINAR_PROFILE_KERNELS", "0");
    ScopedEnvVar disable_dump("LLAMINAR_STAGE_DUMP_ENABLED", "0");
    ScopedEnvVar disable_input_validation("LLAMINAR_VALIDATE_INPUTS", "0");
    ScopedEnvVar disable_buffer_validation("LLAMINAR_VALIDATE_BUFFERS", "0");
    ScopedEnvVar disable_pointer_validation("LLAMINAR_VALIDATE_GPU_PTRS", "0");
    ScopedEnvVar disable_stage_trace("LLAMINAR_TRACE_STAGES", "0");
    ScopedEnvVar disable_stage_sync("LLAMINAR_SYNC_EACH_STAGE", "0");

    FakeReplayGPUContext worker0(/*device_ordinal=*/0,
                                 /*asynchronous_submission=*/true);
    FakeReplayGPUContext worker1(/*device_ordinal=*/1,
                                 /*asynchronous_submission=*/true);
    RetainedWaveConcurrencyGate gate;
    ComputeGraph graph;

    auto dispatch = std::make_unique<FakeRetainedScheduleStage>(
        DeviceId::cpu(), PreparedWeightValidationLifetime::StageLifetime);
    graph.addNode("dispatch", std::move(dispatch), DeviceId::cpu());

    auto gpu0 = std::make_unique<ConcurrentRetainedGPUStage>(
        DeviceId::rocm(0), &gate, 2u);
    gpu0->setGPUStream(worker0.defaultStream());
    graph.addNode("gpu0", std::move(gpu0), DeviceId::rocm(0));
    graph.addDependency("gpu0", "dispatch");

    auto gpu1 = std::make_unique<ConcurrentRetainedGPUStage>(
        DeviceId::rocm(1), &gate, 2u);
    gpu1->setGPUStream(worker1.defaultStream());
    graph.addNode("gpu1", std::move(gpu1), DeviceId::rocm(1));
    graph.addDependency("gpu1", "dispatch");

    auto return_stage = std::make_unique<FakeRetainedScheduleStage>(
        DeviceId::cpu(), PreparedWeightValidationLifetime::StageLifetime);
    graph.addNode("return", std::move(return_stage), DeviceId::cpu());
    graph.addDependency("return", "gpu0");
    graph.addDependency("return", "gpu1");

    llaminar2::testing::MockDeviceContext cpu_context(
        DeviceId::cpu(), ComputeBackendType::CPU);
    llaminar2::testing::MockDeviceContext rocm0_context(
        DeviceId::rocm(0), ComputeBackendType::GPU_ROCM);
    llaminar2::testing::MockDeviceContext rocm1_context(
        DeviceId::rocm(1), ComputeBackendType::GPU_ROCM);
    const std::unordered_map<DeviceId, IDeviceContext *> contexts{
        {DeviceId::cpu(), &cpu_context},
        {DeviceId::rocm(0), &rocm0_context},
        {DeviceId::rocm(1), &rocm1_context},
    };

    GraphExecutorConfig config;
    config.worker_gpu_context_resolver =
        [&](DeviceId device) -> IWorkerGPUContext *
    {
        if (device == DeviceId::rocm(0))
            return &worker0;
        if (device == DeviceId::rocm(1))
            return &worker1;
        return nullptr;
    };
    DeviceGraphExecutor executor(config);
    DeviceGraphExecutor::RetainedMultiDeviceExecutionPlan plan;
    std::string error;
    ASSERT_TRUE(executor.prepareRetainedMultiDeviceExecutionPlan(
        graph, contexts, plan, &error))
        << error;
    ASSERT_EQ(plan.waves.size(), 3u);
    EXPECT_EQ(plan.concurrent_gpu_wave_count, 1u);
    EXPECT_EQ(plan.max_wave_width, 2u);

    EXPECT_TRUE(executor.executeRetainedMultiDevice(plan, &error)) << error;
    EXPECT_EQ(gate.arrivals(), 2u);
}

/**
 * @brief Topology mutation invalidates a retained schedule before pointer use.
 */
TEST(Test__RetainedMultiDeviceExecutionPlan,
     RejectsGraphMutationBeforeExecutingBorrowedEntries)
{
    ComputeGraph graph;
    auto first = std::make_unique<FakeRetainedScheduleStage>(
        DeviceId::cpu(), PreparedWeightValidationLifetime::StageLifetime);
    FakeRetainedScheduleStage *const first_ptr = first.get();
    graph.addNode("first", std::move(first), DeviceId::cpu());

    llaminar2::testing::MockDeviceContext cpu_context(
        DeviceId::cpu(), ComputeBackendType::CPU);
    const std::unordered_map<DeviceId, IDeviceContext *> contexts{
        {DeviceId::cpu(), &cpu_context}};
    DeviceGraphExecutor executor;
    DeviceGraphExecutor::RetainedMultiDeviceExecutionPlan plan;
    std::string error;
    ASSERT_TRUE(executor.prepareRetainedMultiDeviceExecutionPlan(
        graph, contexts, plan, &error))
        << error;

    graph.addNode(
        "late_mutation",
        std::make_unique<FakeRetainedScheduleStage>(
            DeviceId::cpu(), PreparedWeightValidationLifetime::StageLifetime),
        DeviceId::cpu());

    EXPECT_FALSE(executor.executeRetainedMultiDevice(plan, &error));
    EXPECT_NE(error.find("topology"), std::string::npos) << error;
    EXPECT_EQ(first_ptr->execute_calls_, 0)
        << "Generation rejection must happen before a borrowed node is used.";
}

/** @test Existing CPU ticket cutpoints remain48 while native endpoint collectives stay in their original captured units. */
TEST(Test__GraphSegmentCache, NativeTransfersPreserveFortyEightCPUServiceCutpoints){
 ComputeGraph graph;std::string previous;
 const auto append=[&](const std::string& name){if(!previous.empty())graph.addDependency(name,previous);previous=name;};
 for(unsigned i=0;i<48;++i){
  const auto cut="cpu_cut_"+std::to_string(i),service="cpu_service_"+std::to_string(i),native="native_endpoint_"+std::to_string(i);
  addFakeSegmentStage(graph,cut,true,false,ComputeStageType::COPY,false,false,false,nullptr,DeviceId::cuda(0));append(cut);
  graph.setHeterogeneousTicketUnitContract(cut,GraphHeterogeneousTicketUnitContract{.identity=cut});
  addFakeSegmentStage(graph,service,false,true,ComputeStageType::MOE_LOCAL_EXPERT,false,false,false,nullptr,DeviceId::cpu(),false,
      ManualGraphBoundaryScheduling::ConcurrentTicketService,ConcurrentManualFailureRole::DeviceIngressPublisher);append(service);
  addFakeSegmentStage(graph,native,true,false,ComputeStageType::QWEN4EXP_POOLED_DIRECTED_TRANSFER,false,false,false,nullptr,DeviceId::cuda(0));append(native);
  dynamic_cast<FakeSegmentStage*>(graph.getNode(native)->stage.get())->collective_authority_=CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
 }
 addFakeSegmentStage(graph,"terminal",true,false,ComputeStageType::COPY,false,false,false,nullptr,DeviceId::cuda(0));append("terminal");graph.setTerminalNode("terminal");
 graph.setHeterogeneousTicketUnitContract("terminal",GraphHeterogeneousTicketUnitContract{.identity="terminal",.disposition=GraphHeterogeneousTicketUnitDisposition::TransactionTerminal});
 graph.setNativeCaptureEnvelope(GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction);
 const auto collectives=graph.collectiveNodeNames();ASSERT_EQ(collectives.size(),48u);EXPECT_FALSE(graph.requiresCollectiveRuntimeCapture(&collectives));
 DeviceGraphExecutor::GraphSegmentCache cache;
 ASSERT_NO_THROW(DeviceGraphCaptureController::buildCapturePlan(graph,cache,&collectives,true,false,DeviceGraphExecutor::GraphReplayPlanPolicy::RequireRetainedParentWithConcurrentTicketService));
 unsigned manual=0,native=0;std::vector<std::string> logicalServices;
 for(const auto& segment:cache.segments){if(!segment.capturable){++manual;logicalServices.insert(logicalServices.end(),segment.stage_names.begin(),segment.stage_names.end());}for(const auto& name:segment.stage_names){const auto* stage=graph.getNode(name)->stage.get();
  if(stage->isParticipantLocalCapturedTransfer()){EXPECT_TRUE(segment.capturable);EXPECT_TRUE(stage->isCollectiveStage());++native;}
 }}
 // The original retained-parent lowering packs the48 authenticated CPU
 // services into ONE physical worker program, preserving their logical order.
 std::vector<std::string> expectedServices;for(unsigned i=0;i<48;++i)expectedServices.push_back("cpu_service_"+std::to_string(i));
 EXPECT_EQ(manual,1u);EXPECT_EQ(logicalServices,expectedServices);EXPECT_EQ(native,48u);
 EXPECT_EQ(cache.runtime_collective_capture_requirement,DeviceGraphExecutor::GraphSegmentCache::RuntimeCollectiveCaptureRequirement::NotRequired);
 DeviceGraphExecutor::GraphSegmentCache moved(std::move(cache));EXPECT_EQ(moved.runtime_collective_capture_requirement,DeviceGraphExecutor::GraphSegmentCache::RuntimeCollectiveCaptureRequirement::NotRequired);
 moved.reset();EXPECT_EQ(moved.runtime_collective_capture_requirement,DeviceGraphExecutor::GraphSegmentCache::RuntimeCollectiveCaptureRequirement::Required);
}
/** @test Native transport authority never promotes an unready stage; ordinary runtime collectives keep their backend capability AND. */
TEST(Test__GraphSegmentCache, NativeTransferAuthorityKeepsReadinessAndRuntimeCollectiveGuards){
 for(const bool runtimeReady:{false,true}){
  ComputeGraph graph;addFakeSegmentStage(graph,"runtime",true,false,ComputeStageType::ALLREDUCE,false,false,false,nullptr,DeviceId::cuda(0));const auto collectives=graph.collectiveNodeNames();
  DeviceGraphExecutor::GraphSegmentCache cache;
  if(runtimeReady){EXPECT_NO_THROW(DeviceGraphCaptureController::buildCapturePlan(graph,cache,&collectives,true,true));ASSERT_EQ(cache.segments.size(),1u);EXPECT_TRUE(cache.segments[0].capturable);}
  else EXPECT_THROW(DeviceGraphCaptureController::buildCapturePlan(graph,cache,&collectives,true,false),std::runtime_error);
  EXPECT_EQ(cache.runtime_collective_capture_requirement,DeviceGraphExecutor::GraphSegmentCache::RuntimeCollectiveCaptureRequirement::Required);
 }
 for(const bool ready:{false,true}){
  ComputeGraph graph;addFakeSegmentStage(graph,"native",ready,false,ComputeStageType::QWEN4EXP_POOLED_DIRECTED_TRANSFER,false,false,false,nullptr,DeviceId::cuda(0));
  auto* stage=dynamic_cast<FakeSegmentStage*>(graph.getNode("native")->stage.get());stage->collective_authority_=CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
  const auto nativeSignature=DeviceGraphCaptureController::computeCaptureVariantSignature(graph);stage->collective_authority_=CollectiveGraphCaptureAuthority::RuntimeBackend;
  EXPECT_NE(nativeSignature,DeviceGraphCaptureController::computeCaptureVariantSignature(graph));stage->collective_authority_=CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
  const auto collectives=graph.collectiveNodeNames();DeviceGraphExecutor::GraphSegmentCache cache;
  if(ready){EXPECT_NO_THROW(DeviceGraphCaptureController::buildCapturePlan(graph,cache,&collectives,true,false));ASSERT_EQ(cache.segments.size(),1u);EXPECT_TRUE(cache.segments[0].capturable);}
  else EXPECT_THROW(DeviceGraphCaptureController::buildCapturePlan(graph,cache,&collectives,true,false),std::invalid_argument);
 }
}

/** @test Actual replay uses frozen native-transport plan metadata and defers its terminal without runtime collective support or a new graph scan. */
TEST(Test__GraphSegmentCache, NativeTransferReplayRetainsCaptureStreamTerminalAuthority){
 ComputeGraph graph;addFakeSegmentStage(graph,"native",true,false,ComputeStageType::QWEN4EXP_POOLED_DIRECTED_TRANSFER,false,false,false,nullptr,DeviceId::cuda(0));
 dynamic_cast<FakeSegmentStage*>(graph.getNode("native")->stage.get())->collective_authority_=CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
 // Cache borrows the worker during terminal observation and stream teardown.
 // The worker must outlive the cache even when an assertion returns early.
 FakeReplayGPUContext worker;
 const auto collectives=graph.collectiveNodeNames();DeviceGraphExecutor::GraphSegmentCache cache;
 DeviceGraphCaptureController::buildCapturePlan(graph,cache,&collectives,true,false);
 ASSERT_TRUE(cache.ensureCaptureStream(&worker,DeviceId::cuda(0),false));ASSERT_EQ(cache.segments.size(),1u);
 cache.segments[0].capture=std::make_unique<FakeReplayGraphCapture>(cache.capture_stream);
 llaminar2::testing::MockDeviceContext context(DeviceId::cuda(0),ComputeBackendType::GPU_CUDA);
 DeviceGraphCaptureController::ReplayHooks hooks{.cohere_inputs=nullptr,.execute_node=nullptr,.prepare_snapshot_manifest=[](){return true;},.record_snapshot_copies=[](ComputeNode&,void*){return true;},.post_launch=[](DeviceGraphExecutor::GraphSegment&,void*){}};
 const auto result=DeviceGraphCaptureController::executeReplayPhase(graph,cache,&context,&worker,true,false,1,hooks,false,true);
 ASSERT_TRUE(result.success);EXPECT_EQ(worker.synchronize_stream_checked_calls_,0);EXPECT_EQ(worker.synchronize_stream_calls_,0);EXPECT_EQ(worker.events_synchronized_,0);
 cache.reset(); // Retire the exact deferred terminal while its original worker is still live.
 EXPECT_EQ(worker.events_created_,worker.events_destroyed_);EXPECT_EQ(worker.destroy_stream_calls_,1);
}

/**
 * @brief Real endpoint metadata declares movement without claiming unprepared capture.
 *
 * GPU MoE kernel construction enters the native SDK. CPU-invalid instances keep
 * this negative readiness proof device-free; explicit native suites own actual
 * GPU endpoint capture/data verification.
 */
TEST(Test__GraphSegmentCache, MoEEndpointMetadataKeepsNativeAuthorityAndReadinessSeparate)
{
    const auto check = []<typename Stage>()
    {
        Stage stage(typename Stage::Params{.device_id = DeviceId::cpu()});
        EXPECT_TRUE(stage.isCollectiveStage());
        EXPECT_TRUE(isCollectiveComputeStageType(stage.type()));
        EXPECT_EQ(stage.collectiveGraphCaptureAuthority(),
                  CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer);
        EXPECT_FALSE(stage.supportsBackend(ComputeBackendType::CPU));
        EXPECT_FALSE(stage.isGraphCapturable());
        EXPECT_FALSE(stage.supportsGraphCaptureAfterLaunchPreparation());
        EXPECT_THROW((void)stage.isParticipantLocalCapturedTransfer(), std::logic_error)
            << "A native authority tag never makes an invalid CPU endpoint capture-ready";
    };
    check.template operator()<MoEOverlayActivationDispatchPackStage>();
    check.template operator()<MoEOverlayActivationDispatchPackBatchStage>();
    check.template operator()<MoEOverlayActivationDispatchConsumeStage>();
    check.template operator()<MoEOverlayActivationReturnPackStage>();
    check.template operator()<MoEOverlayActivationReturnConsumeStage>();
    check.template operator()<MoEOverlayActivationReturnConsumeBatchStage>();
}

/** @brief Retained full replay accepts real native endpoint policy, not runtime CCL. */
TEST(Test__GraphSegmentCache, RetainedFullNativeEndpointRequiresExactExecutableAndDeferredOwner)
{
    using Cache = DeviceGraphExecutor::GraphSegmentCache;
    using Policy = DeviceGraphExecutor::GraphReplayPlanPolicy;
    const auto probe = [](bool ready, CollectiveGraphCaptureAuthority authority,
                          bool runtime_capture, bool deferred, bool null_context,
                          bool null_stream, bool null_worker, bool expect_success)
    {
        ComputeGraph graph;
        addFakeSegmentStage(graph, "endpoint", ready, false,
            ComputeStageType::MOE_OVERLAY_ACTIVATION_DISPATCH_PACK,
            false, false, false, nullptr, DeviceId::cuda(0));
        auto *stage = dynamic_cast<FakeSegmentStage *>(graph.getNode("endpoint")->stage.get());
        ASSERT_NE(stage, nullptr);
        stage->collective_authority_ = authority;
        const auto collectives = graph.collectiveNodeNames();
        ASSERT_TRUE(collectives.contains("endpoint"));
        FakeReplayGPUContext worker;
        FakeReplayGPUContext foreign_worker;
        BufferArena arena;
        DeviceGraphExecutor executor;
        executor.setArena(&arena);
        executor.setWorkerGPUContextResolver([&](DeviceId) { return &worker; });
        llaminar2::testing::MockDeviceContext context(DeviceId::cuda(0), ComputeBackendType::GPU_CUDA);
        Cache cache;
        cache.steady_replay_host_policy = Cache::SteadyReplayHostPolicy::RetainedFullGraph;
        ASSERT_TRUE(cache.bindBorrowedCaptureStream(&worker, worker.defaultStream(), DeviceId::cuda(0)));
        ASSERT_TRUE(cache.prepareCaptureStreamTerminal(&worker));
        const auto submit = [&](IDeviceContext *ctx, void *stream, IWorkerGPUContext *gpu)
        {
            graph.reset();
            bool result = false;
            Cache::CaptureStreamTerminalTicket terminal;
            worker.submitAndWait([&]
            {
                result = executor.executeWithCachedGraphReplay(
                    graph, ctx, cache, stream, gpu, &collectives, runtime_capture,
                    false, deferred, {}, Policy::RequireFullGraph);
                if (result)
                    terminal = cache.publishCaptureStreamTerminal();
            });
            if (result)
                cache.waitForPublishedCaptureStreamTerminal(terminal, Cache::HostFenceWaitPolicy::ActiveProgress);
            return result;
        };
        bool first = false;
        const auto initial = [&]
        {
            first = submit(null_context ? nullptr : &context,
                           null_stream ? nullptr : worker.defaultStream(),
                           null_worker ? nullptr : &worker);
        };
        if (expect_success)
            EXPECT_NO_THROW(initial());
        else
        {
            try { initial(); }
            catch (const std::invalid_argument &) { }
            catch (const std::runtime_error &) { }
        }
        EXPECT_EQ(first, expect_success);
        if (!expect_success)
        {
            EXPECT_TRUE(worker.created_graph_captures_.empty());
            return;
        }
        ASSERT_TRUE(cache.retained_full_graph_replay.valid());
        ASSERT_EQ(cache.segments.size(), 1u);
        ASSERT_EQ(worker.created_graph_captures_.size(), 1u);
        auto *capture = worker.created_graph_captures_.front();
        ASSERT_NE(capture, nullptr);
        EXPECT_TRUE(capture->hasExecutable());
        const int captures = capture->begin_capture_calls_;
        const int instantiations = capture->instantiate_calls_;
        for (int replay = 0; replay < 3; ++replay)
        {
            ASSERT_TRUE(submit(&context, worker.defaultStream(), &worker));
        }
        EXPECT_EQ(capture->begin_capture_calls_, captures);
        EXPECT_EQ(capture->instantiate_calls_, instantiations);
        EXPECT_EQ(worker.created_graph_captures_.size(), 1u);
        EXPECT_FALSE(submit(&context, foreign_worker.defaultStream(), &foreign_worker))
            << "A sealed native executable cannot adopt another worker";
        EXPECT_EQ(worker.synchronize_stream_checked_calls_, 0);
        EXPECT_EQ(worker.synchronize_stream_calls_, 0);
        EXPECT_EQ(worker.device_synchronize_calls_, 0);
        cache.reset();
        EXPECT_EQ(worker.events_created_, worker.events_destroyed_);
    };
    const auto native = CollectiveGraphCaptureAuthority::ParticipantLocalCapturedTransfer;
    const auto runtime = CollectiveGraphCaptureAuthority::RuntimeBackend;
    probe(true, native, false, true, false, false, false, true);
    probe(false, native, false, true, false, false, false, false);
    probe(true, runtime, false, true, false, false, false, false);
    probe(true, runtime, true, true, false, false, false, false);
    probe(true, native, true, true, false, false, false, false);
    probe(true, native, false, false, false, false, false, false);
    probe(true, native, false, true, true, false, false, false);
    probe(true, native, false, true, false, true, false, false);
    probe(true, native, false, true, false, false, true, false);
}

/**
 * @test Original predictor wave joins different legal participant ranges while retaining local cache identity.
 * The native replay backend is doubled; actual builder declaration and Controller
 * boundary generation, capture, cache reuse and rejection execute unchanged.
 */
TEST(Test__GraphSegmentCache, QFNPredictorWaveAuthenticatesOriginalTransactionAcrossLocalTP)
{
    const auto source = [](int layer) {
        const Qwen4ExpPredictorMetadata metadata{static_cast<std::uint32_t>(layer),
            Qwen4ExpPredictorAttention::Dense,Qwen4ExpPredictorHiddenNorm::PerBranch,
            Qwen4ExpPredictorSource::SharedGGUF};
        return LayerGraphSourceIdentity::qwen4ExpSharedPredictor(layer,metadata,layer,0,0);
    };
    const auto context = [&](DeviceId device,int rows,int layer) {
        return Qwen4ExpPredictorContext{FullAttentionLayerIdentity::qwen4ExpSharedPredictor(source(layer)),
            Qwen4ExpPredictorRows::admit(1,rows,device,nullptr,nullptr),8,2,1e-6f,device,nullptr,"mtp0_"};
    };
    const auto replay = [&](int participant,int rows,int layer,Qwen4ExpPredictorInvocation invocation,
                            const std::string &terminal,const std::vector<std::string> *expected,
                            GraphNativeCaptureEnvelope envelope=GraphNativeCaptureEnvelope::Ordinary) {
        const auto device=DeviceId::cuda(participant);
        ComputeGraph graph;graph.setNativeCaptureEnvelope(envelope);
        const std::string first=participant==0 ? "mtp0_embedding" : "mtp0_norm_hidden";
        addFakeSegmentStage(graph,first,true,false,ComputeStageType::COPY,false,false,false,nullptr,device);
        addFakeSegmentStage(graph,terminal,true,false,ComputeStageType::COPY,false,false,false,nullptr,device);
        graph.addDependency(terminal,first);
        graph.setTerminalNode(terminal);
        if(envelope==GraphNativeCaptureEnvelope::DeviceOwnedTimelineTransaction) {
            graph.setGraphCaptureWaveContract(first,GraphCaptureWaveContract{.identity="internal_dispatch_packet"});
            graph.setGraphCaptureWaveContract(terminal,GraphCaptureWaveContract{.identity="internal_return_packet"});
        }
        Qwen4ExpPredictorBuilder::declareNativeCaptureWave(graph,context(device,rows,layer),invocation,terminal);
        DeviceGraphExecutor executor;
        BufferArena arena;executor.setArena(&arena);
        FakeReplayGPUContext worker(participant);
        DeviceGraphExecutor::GraphSegmentCache cache;
        cache.perf_context="mtp_decode_sidecar_device_target_token_live_position";
        executor.setWorkerGPUContextResolver([&](DeviceId){return &worker;});
        llaminar2::testing::MockDeviceContext ctx(device,ComputeBackendType::GPU_CUDA);
        std::vector<std::string> boundaries;
        const bool success=executor.executeWithCachedGraphReplay(graph,&ctx,cache,worker.defaultStream(),&worker,
            nullptr,false,false,false,[&](const std::string &name,void*) {
                const auto index=boundaries.size();boundaries.push_back(name);
                return !expected || (index<expected->size() && (*expected)[index]==name);
            },DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph);
        EXPECT_EQ(success,expected==nullptr || *expected==boundaries);
        if(success) {
            EXPECT_EQ(cache.segments.size(),1u);
            EXPECT_EQ(cache.segments.front().stage_names.front(),first);
            const auto *capture=dynamic_cast<const FakeReplayGraphCapture*>(cache.segments.front().capture.get());
            EXPECT_NE(capture,nullptr);
            if(capture)EXPECT_EQ(capture->begin_capture_calls_,1);
            EXPECT_TRUE(executor.executeWithCachedGraphReplay(graph,&ctx,cache,worker.defaultStream(),&worker,
                nullptr,false,false,false,{},DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph));
            if(capture)EXPECT_EQ(capture->begin_capture_calls_,1) << "Unchanged participant cache must replay without recapture";
        }
        return boundaries;
    };
    for(const auto envelope:{GraphNativeCaptureEnvelope::Ordinary,GraphNativeCaptureEnvelope::DeviceOwnedTimelineTransaction}) {
        const auto original=replay(0,1,48,Qwen4ExpPredictorInvocation::Draft,"mtp0_lm_head",nullptr,envelope);
        ASSERT_EQ(original.size(),2u);
        EXPECT_EQ(replay(1,1,48,Qwen4ExpPredictorInvocation::Draft,"mtp0_lm_head",&original,envelope),original);
        EXPECT_NE(replay(1,2,48,Qwen4ExpPredictorInvocation::Draft,"mtp0_lm_head",&original,envelope),original);
        EXPECT_NE(replay(1,1,49,Qwen4ExpPredictorInvocation::Draft,"mtp0_lm_head",&original,envelope),original);
        EXPECT_NE(replay(1,1,48,Qwen4ExpPredictorInvocation::ShiftedPrefill,"mtp0_lm_head",&original,envelope),original);
        EXPECT_NE(replay(1,1,48,Qwen4ExpPredictorInvocation::Draft,"mtp0_lm_head_allgather",&original,envelope),original);
    }
    const Qwen4ExpPredictorMetadata metadata{48,Qwen4ExpPredictorAttention::Dense,
        Qwen4ExpPredictorHiddenNorm::PerBranch,Qwen4ExpPredictorSource::SharedGGUF};
    EXPECT_THROW((void)LayerGraphSourceIdentity::qwen4ExpSharedPredictor(48,metadata,48,1,0),std::invalid_argument);
    {
        ComputeGraph graph;
        const auto device=DeviceId::cuda(0);
        auto original_context=context(device,1,48);
        EXPECT_THROW(Qwen4ExpPredictorBuilder::declareNativeCaptureWave(graph,original_context,
            Qwen4ExpPredictorInvocation::Draft,"missing"),std::invalid_argument);
        addFakeSegmentStage(graph,"terminal",true,false,ComputeStageType::COPY,false,false,false,nullptr,device);
        graph.setTerminalNode("terminal");
        EXPECT_THROW(Qwen4ExpPredictorBuilder::declareNativeCaptureWave(graph,original_context,
            static_cast<Qwen4ExpPredictorInvocation>(99),"terminal"),std::invalid_argument);
        graph.setNativeTransactionCaptureContract({.identity="foreign_collective",.terminal_node="terminal"});
        EXPECT_THROW(Qwen4ExpPredictorBuilder::declareNativeCaptureWave(graph,original_context,
            Qwen4ExpPredictorInvocation::Draft,"terminal"),std::invalid_argument);
        EXPECT_EQ(graph.nativeTransactionCaptureContract()->identity,"foreign_collective");
    }
    for(const auto envelope:{GraphNativeCaptureEnvelope::Ordinary,
            GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction,
            GraphNativeCaptureEnvelope::HeterogeneousTicketFollowerTransaction}) {
        const auto device=envelope==GraphNativeCaptureEnvelope::Ordinary ? DeviceId::cpu() : DeviceId::cuda(0);
        ComputeGraph graph;graph.setNativeCaptureEnvelope(envelope);
        addFakeSegmentStage(graph,"terminal",true,false,ComputeStageType::COPY,false,false,false,nullptr,device);
        Qwen4ExpPredictorBuilder::declareNativeCaptureWave(graph,context(device,1,48),Qwen4ExpPredictorInvocation::Draft,"terminal");
        EXPECT_FALSE(graph.nativeTransactionCaptureContract().has_value());
        EXPECT_EQ(graph.nativeCaptureEnvelope(),envelope);
    }
}

/** @test Whole-parent identity is structural, scoped to its graph and rejects partial or conflicting plans. */
TEST(Test__GraphSegmentCache, NativeTransactionCaptureContractRetainsScopeAndCacheIdentity)
{
    static_assert(!std::is_copy_constructible_v<ComputeGraph>);
    ComputeGraph graph;
    addFakeSegmentStage(graph,"terminal",true,false,ComputeStageType::COPY,false,false,false,nullptr,DeviceId::cuda(0));
    graph.setTerminalNode("terminal");
    const auto before=DeviceGraphCaptureController::computeCaptureVariantSignature(graph);
    graph.setNativeTransactionCaptureContract({.identity="original_transaction",.terminal_node="terminal"});
    EXPECT_NE(before,DeviceGraphCaptureController::computeCaptureVariantSignature(graph));
    EXPECT_THROW(graph.setNativeTransactionCaptureContract({.identity="foreign",.terminal_node="terminal"}),std::invalid_argument);
    EXPECT_THROW(graph.setNativeCaptureEnvelope(GraphNativeCaptureEnvelope::HeterogeneousTicketAuthorityTransaction),std::invalid_argument);
    ComputeGraph moved(std::move(graph));
    ASSERT_TRUE(moved.nativeTransactionCaptureContract());
    EXPECT_EQ(moved.nativeTransactionCaptureContract()->identity,"original_transaction");
    graph.clear();EXPECT_FALSE(graph.nativeTransactionCaptureContract());
    ComputeGraph enclosing;
    enclosing.merge(std::move(moved));
    EXPECT_FALSE(enclosing.nativeTransactionCaptureContract());
    EXPECT_FALSE(moved.nativeTransactionCaptureContract());
    enclosing.setTerminalNode("terminal");
    enclosing.setNativeTransactionCaptureContract({.identity="enclosing_transaction",.terminal_node="terminal"});
    DeviceGraphExecutor::GraphSegmentCache complete;
    DeviceGraphCaptureController::buildCapturePlan(enclosing,complete,nullptr,false,false,
        DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph);
    ASSERT_EQ(complete.segments.size(),1u);
    EXPECT_EQ(complete.segments.front().capture_wave_identity,"enclosing_transaction");
    addFakeSegmentStage(enclosing,"foreign_terminal",true,false,ComputeStageType::COPY,false,false,false,nullptr,DeviceId::cuda(0));
    enclosing.addDependency("foreign_terminal","terminal");
    enclosing.setTerminalNode("foreign_terminal");
    DeviceGraphExecutor::GraphSegmentCache changed_terminal;
    EXPECT_THROW(DeviceGraphCaptureController::buildCapturePlan(enclosing,changed_terminal,nullptr,false,false,
        DeviceGraphExecutor::GraphReplayPlanPolicy::RequireFullGraph),std::logic_error);
    enclosing.setTerminalNode("terminal");
    addFakeSegmentStage(enclosing,"manual",false,true,ComputeStageType::COPY,false,false,false,nullptr,DeviceId::cpu());
    enclosing.addDependency("terminal","manual");
    DeviceGraphExecutor::GraphSegmentCache partial;
    EXPECT_THROW(DeviceGraphCaptureController::buildCapturePlan(enclosing,partial,nullptr,false,false,
        DeviceGraphExecutor::GraphReplayPlanPolicy::AllowHeterogeneousBoundarySegmentation),std::logic_error);
    enclosing.clear();EXPECT_FALSE(enclosing.nativeTransactionCaptureContract());
}

namespace {
/** @brief Original scheduler metadata for receipt-state replay; grants no native readiness. */
MoEOverlayInferenceTopologyIdentity recurrentTerminalTopology() {
    return {.workspace_generation=71,.topology_fingerprint_low=0x1234,
        .topology_fingerprint_high=0x5678,.source_world_rank=0,.target_world_rank=1};
}
/** @brief Construct the actual original protocol; terminal state cannot select capacity. */
MoEOverlayInferenceTransactionProtocol recurrentTerminalProtocol(int depth) {
    return MoEOverlayInferenceTransactionProtocol({.topology=recurrentTerminalTopology(),
        .slot_count=moeOverlayInferenceTransactionSlotCount(depth),.max_request_count=4,
        .max_rows_per_request=16,.max_mtp_draft_depth=depth});
}
}
/** @test Several original same-family publications retain distinct exact receipts before any observation. */
TEST(Test__GraphSegmentCache, OriginalSlotTerminalsRetainEveryDeferredInvocationLifecycle) {
    for(const int depth:{1,3,15}) {
        auto protocol=recurrentTerminalProtocol(depth);
        OriginalSlotCaptureTerminalState terminals(protocol.originalSlotDomain());
        for(std::uint64_t request=1;request<=20;++request) {
            const MoEOverlayInferenceCommandIdentity command{request,request,41};
            ASSERT_TRUE(protocol.beginCommand(command));
            std::vector<MoEOverlayInferenceOriginalSlot> submitted;
            std::vector<OriginalSlotCaptureTerminalReceipt> receipts;
            // The same learned family is invoked recurrently; depth belongs to
            // the immutable ticket, never a newly declared learned executable.
            for(std::uint64_t ordinal=1;ordinal<=3;++ordinal) {
                const auto ticket=makeMoEOverlayInferenceExecutionTicket(recurrentTerminalTopology(),command,
                    ordinal,ordinal,41,MoEOverlayInferenceGraphRole::MTPDraft,1,1,1,
                    std::min(depth,3),int(ordinal-1)%std::min(depth,3));
                const auto admission=protocol.accept(ticket);ASSERT_TRUE(admission.accepted());
                ASSERT_TRUE(protocol.markSubmitted(admission.slot_index,ticket));
                const auto slot=protocol.originalSubmittedSlot(ticket);
                ASSERT_NO_THROW(terminals.requirePublication(slot));
                receipts.push_back(terminals.publish(slot));submitted.push_back(slot);
                EXPECT_THROW(terminals.publish(slot),std::logic_error);
            }
            EXPECT_THROW(terminals.requireObservation(receipts.back()),std::logic_error);
            for(const auto& receipt:receipts) {
                ASSERT_TRUE(terminals.nextOutstanding());
                EXPECT_EQ(terminals.nextOutstanding()->generation(),receipt.generation());
                ASSERT_NO_THROW(terminals.requireObservation(receipt));
                terminals.observed(receipt);
                EXPECT_THROW(terminals.observed(receipt),std::logic_error);
            }
            EXPECT_FALSE(terminals.nextOutstanding());
            for(const auto& slot:submitted) {
                ASSERT_TRUE(protocol.markReturnReady(slot.index(),slot.ticket()));
                ASSERT_TRUE(protocol.retire(slot.index(),slot.ticket()));
                EXPECT_THROW(terminals.requirePublication(slot),std::logic_error);
            }
            const auto complete=makeMoEOverlayInferenceTerminalTicket(recurrentTerminalTopology(),command,
                4,41,MoEOverlayInferenceTransactionAction::Complete);
            EXPECT_TRUE(protocol.accept(complete).completed());
        }
    }
}
/** @test Foreign caches, withdrawn original authorities and stale slots cannot authenticate terminal proof. */
TEST(Test__GraphSegmentCache, OriginalSlotTerminalsRejectForeignAndWithdrawnOwners) {
    auto protocol=recurrentTerminalProtocol(3),foreign=recurrentTerminalProtocol(3);
    const MoEOverlayInferenceCommandIdentity command{1,1,41};
    ASSERT_TRUE(protocol.beginCommand(command));
    const auto ticket=makeMoEOverlayInferenceExecutionTicket(recurrentTerminalTopology(),command,
        1,1,41,MoEOverlayInferenceGraphRole::MTPDraft,1,1,1,3,0);
    const auto admission=protocol.accept(ticket);ASSERT_TRUE(admission.accepted());
    ASSERT_TRUE(protocol.markSubmitted(admission.slot_index,ticket));
    const auto slot=protocol.originalSubmittedSlot(ticket);
    OriginalSlotCaptureTerminalState first(protocol.originalSlotDomain()),second(protocol.originalSlotDomain()),
        foreignState(foreign.originalSlotDomain());
    EXPECT_THROW(foreignState.requirePublication(slot),std::logic_error);
    const auto receipt=first.publish(slot);
    EXPECT_THROW(second.requireObservation(receipt),std::logic_error);
    first.observed(receipt);
    ASSERT_TRUE(protocol.markReturnReady(slot.index(),ticket));
    ASSERT_TRUE(protocol.retire(slot.index(),ticket));
    EXPECT_THROW(first.requirePublication(slot),std::logic_error);
    std::optional<MoEOverlayInferenceOriginalSlot> orphan;
    std::unique_ptr<OriginalSlotCaptureTerminalState> retained;
    {
        auto original=recurrentTerminalProtocol(3);
        ASSERT_TRUE(original.beginCommand(command));
        const auto accepted=original.accept(ticket);ASSERT_TRUE(accepted.accepted());
        ASSERT_TRUE(original.markSubmitted(accepted.slot_index,ticket));
        orphan=original.originalSubmittedSlot(ticket);
        retained=std::make_unique<OriginalSlotCaptureTerminalState>(original.originalSlotDomain());
    }
    EXPECT_THROW(retained->requirePublication(*orphan),std::logic_error);
}
/** @test Additional event commitments scale only with the actual original slot roster on both backends. */
TEST(Test__GraphSegmentCache, OriginalSlotTerminalBOMUsesCertifiedUnitCount) {
    for(const int depth:{1,3,15}) {
        auto protocol=recurrentTerminalProtocol(depth);
        const auto program=NativeOrderingEventProgram::retainedCaptureTerminals(*protocol.originalSlotDomain());
        EXPECT_EQ(program.orderingEvents(),protocol.slotCount()-1);
        for(const auto backend:{DeviceType::CUDA,DeviceType::ROCm}) {
            const auto unit=NativeAuxiliaryResourceCatalog::allowance(backend,
                NativeAuxiliaryResourceProgram::ordering(NativeOrderingEventProgram::lookupSubmissionRetirement()));
            const auto full=NativeAuxiliaryResourceCatalog::allowance(backend,NativeAuxiliaryResourceProgram::ordering(program));
            EXPECT_EQ(full.hostBytes,unit.hostBytes*(protocol.slotCount()-1));
            EXPECT_EQ(full.deviceBytes,unit.deviceBytes*(protocol.slotCount()-1));
            EXPECT_EQ(full.lifetime,unit.lifetime);
            EXPECT_EQ(full.evidence,unit.evidence);
        }
    }
}

/** @test Exact predecessor device edge preserves its event and every deferred host terminal proof. */
TEST(Test__GraphSegmentCache, PublishedTerminalDeviceHandoffDoesNotObserveOrRerecord) {
    using Cache=DeviceGraphExecutor::GraphSegmentCache;
    FakeReplayGPUContext worker;
    int sourceStream=1,consumerStream=2;
    Cache predecessor,successor;
    ASSERT_TRUE(predecessor.bindBorrowedCaptureStream(&worker,&sourceStream,DeviceId::cuda(0)));
    ASSERT_TRUE(successor.bindBorrowedCaptureStream(&worker,&consumerStream,DeviceId::cuda(0)));
    ASSERT_TRUE(predecessor.prepareCaptureStreamTerminal(&worker));
    ASSERT_TRUE(successor.prepareCaptureStreamTerminal(&worker));
    for(int repeat=0;repeat<20;++repeat) {
        const auto ticket=predecessor.publishCaptureStreamTerminal();
        const auto records=worker.events_recorded_,queries=worker.event_query_calls_;
        const auto syncs=worker.events_synchronized_,streamSyncs=worker.synchronize_stream_checked_calls_;
        worker.submitAndWait([&] {
            predecessor.enqueuePublishedCaptureStreamTerminalWait(ticket,&consumerStream,&worker);
        });
        EXPECT_EQ(worker.last_waited_event_,predecessor.terminal_event);
        EXPECT_EQ(worker.last_waited_stream_,&consumerStream);
        EXPECT_EQ(worker.events_recorded_,records);
        EXPECT_EQ(worker.event_query_calls_,queries);
        EXPECT_EQ(worker.events_synchronized_,syncs);
        EXPECT_EQ(worker.synchronize_stream_checked_calls_,streamSyncs);
        EXPECT_LT(predecessor.terminal_fence_observed_generation,ticket.generation);
        const auto following=successor.publishCaptureStreamTerminal();
        worker.submitAndWait([&] {
            EXPECT_THROW(successor.enqueuePublishedCaptureStreamTerminalWait(ticket,&consumerStream,&worker),std::logic_error);
        });
        predecessor.waitForPublishedCaptureStreamTerminal(ticket,Cache::HostFenceWaitPolicy::ActiveProgress);
        successor.waitForPublishedCaptureStreamTerminal(following,Cache::HostFenceWaitPolicy::ActiveProgress);
        worker.submitAndWait([&] {
            // Host retirement may win the race to the same immutable event.
            // The exact completed dependency is still safe and does not change
            // observation or native creator/record/query/synchronization counts.
            const auto completedRecords=worker.events_recorded_;
            const auto completedQueries=worker.event_query_calls_;
            const auto completedSyncs=worker.events_synchronized_;
            predecessor.enqueuePublishedCaptureStreamTerminalWait(ticket,&consumerStream,&worker);
            EXPECT_EQ(predecessor.terminal_fence_observed_generation,ticket.generation);
            EXPECT_EQ(worker.events_recorded_,completedRecords);
            EXPECT_EQ(worker.event_query_calls_,completedQueries);
            EXPECT_EQ(worker.events_synchronized_,completedSyncs);
        });
    }
    EXPECT_EQ(worker.events_created_,2);
}
/** @test Cache move/reset and foreign/missing/relabelled owners reject before any native edge. */
TEST(Test__GraphSegmentCache, PublishedTerminalDeviceHandoffRejectsChangedOriginalOwners) {
    using Cache=DeviceGraphExecutor::GraphSegmentCache;
    FakeReplayGPUContext worker,foreign;
    int sourceStream=1,consumerStream=2;
    Cache cache;
    ASSERT_TRUE(cache.bindBorrowedCaptureStream(&worker,&sourceStream,DeviceId::rocm(0)));
    ASSERT_TRUE(cache.prepareCaptureStreamTerminal(&worker));
    auto ticket=cache.publishCaptureStreamTerminal();
    EXPECT_THROW(cache.enqueuePublishedCaptureStreamTerminalWait(ticket,&consumerStream,&worker),std::logic_error);
    worker.submitAndWait([&] {
        EXPECT_THROW(cache.enqueuePublishedCaptureStreamTerminalWait(ticket,nullptr,&worker),std::logic_error);
        EXPECT_THROW(cache.enqueuePublishedCaptureStreamTerminalWait(ticket,&consumerStream,&foreign),std::logic_error);
        EXPECT_THROW(cache.enqueuePublishedCaptureStreamTerminalWait({},&consumerStream,&worker),std::logic_error);
    });
    EXPECT_EQ(worker.events_waited_,0);
    Cache moved(std::move(cache));
    worker.submitAndWait([&] {moved.enqueuePublishedCaptureStreamTerminalWait(ticket,&consumerStream,&worker);});
    moved.waitForPublishedCaptureStreamTerminal(ticket,Cache::HostFenceWaitPolicy::ActiveProgress);
    moved.reset(Cache::StreamResetPolicy::Preserve);
    const auto later=moved.publishCaptureStreamTerminal();
    EXPECT_GT(later.generation,ticket.generation);
    ticket.generation=later.generation;
    const auto waits=worker.events_waited_;
    worker.submitAndWait([&] {
        EXPECT_THROW(moved.enqueuePublishedCaptureStreamTerminalWait(ticket,&consumerStream,&worker),std::logic_error);
    });
    EXPECT_EQ(worker.events_waited_,waits);
    moved.waitForPublishedCaptureStreamTerminal(later,Cache::HostFenceWaitPolicy::ActiveProgress);
}

/** @test Both fixed and adaptive branch widths retain the actual complete key. */
TEST(HostedDeviceGenerationFragment, ExactVerifierIdentityAcrossFixedAndDynamicWidths)
{
    std::array<int32_t,16> tokens{},positions{},counts{};
    for(const auto device:{DeviceId::cuda(0),DeviceId::rocm(0)})for(int width=1;width<=16;++width) {
        SCOPED_TRACE(width);
        ForwardGraphSignature signature;
        signature.device=device;signature.seq_len=width;signature.batch_size=1;signature.decode=true;
        signature.execution_role=ForwardExecutionRole::GroupedMTPVerifier;
        signature.all_position_logits=true;signature.all_position_logit_rows=width;
        signature.device_token_ids=tokens.data();signature.device_position_ids=positions.data();signature.device_sequence_lengths=counts.data();
        HostedDeviceGenerationFragment fragment;
        fragment.kind=HostedDeviceGenerationFragment::Kind::MTPGroupedVerifierReplay;fragment.forward_signature=signature;
        EXPECT_TRUE(fragment.embedsVerifierForward(signature));
        auto same=fragment;EXPECT_TRUE(fragment.hasSameExecutionIdentity(same));
        for(int change=0;change<20;++change) {
            auto different=signature;
            switch(change) {
            case 0:different.seq_len++;break;
            case 1:different.batch_size++;break;
            case 2:different.device=DeviceId::cpu();break;
            case 3:different.execution_role=ForwardExecutionRole::MainInference;break;
            case 4:different.decode=false;break;
            case 5:different.device_token_ids=tokens.data()+1;break;
            case 6:different.device_position_ids=positions.data()+1;break;
            case 7:different.device_sequence_lengths=counts.data()+1;break;
            case 8:different.all_position_logits=false;break;
            case 9:different.all_position_logit_rows++;break;
            case 10:different.snapshot_configuration_identity++;break;
            case 11:different.moe_placement_epoch++;break;
            case 12:different.live_mtp_request_batch_condition=true;break;
            case 13:different.decode_has_history=true;break;
            case 14:different.device_request_query_capture_identity++;break;
            case 15:different.mtp_verifier_outcome_graph_mode=MTPVerifierOutcomeGraphMode::Greedy;break;
            case 16:different.sparse_query_execution_program=SparseQueryExecutionProgram::ProvenNoRanking;break;
            case 17:different.state_transaction=ForwardStateTransaction::CommittedMTPCondition;break;
            case 18:different.position_policy=static_cast<ForwardPositionPolicy>(255);break;
            case 19:different.pipeline_forward_edges=positions.data();break;
            }
            EXPECT_FALSE(fragment.embedsVerifierForward(different))<<change;
            same.forward_signature=different;EXPECT_FALSE(fragment.hasSameExecutionIdentity(same))<<change;
        }
        for(int missing=0;missing<3;++missing) {
            auto partial=signature;
            if(missing==0)partial.device_token_ids=nullptr;
            if(missing==1)partial.device_position_ids=nullptr;
            if(missing==2)partial.device_sequence_lengths=nullptr;
            fragment.forward_signature=partial;
            EXPECT_FALSE(fragment.embedsVerifierForward(partial));
        }
        for(int invalid=0;invalid<5;++invalid) {
            auto incomplete=signature;
            if(invalid==0)incomplete.execution_role=ForwardExecutionRole::MainInference;
            if(invalid==1)incomplete.decode=false;
            if(invalid==2)incomplete.device=DeviceId::cpu();
            if(invalid==3)incomplete.seq_len=0;
            if(invalid==4)incomplete.batch_size=0;
            fragment.forward_signature=incomplete;
            EXPECT_FALSE(fragment.embedsVerifierForward(incomplete));
        }
        fragment.forward_signature=signature;
        for(const auto kind:{HostedDeviceGenerationFragment::Kind::CapturedLocal,HostedDeviceGenerationFragment::Kind::OrdinaryExpertOverlayReplay,
            HostedDeviceGenerationFragment::Kind::MTPFullSidecarReplay,HostedDeviceGenerationFragment::Kind::MTPChainedSidecarReplay,
            HostedDeviceGenerationFragment::Kind::MoEOverlayEpochAcquire,HostedDeviceGenerationFragment::Kind::MoEOverlayEpochRelease}) {
            fragment.kind=kind;EXPECT_FALSE(fragment.embedsVerifierForward(signature));
        }
        fragment.kind=HostedDeviceGenerationFragment::Kind::MTPGroupedVerifierReplay;
        ComputeGraph foreign_graph;fragment.semantic_graph=&foreign_graph;
        EXPECT_FALSE(fragment.embedsVerifierForward(signature));
        fragment.semantic_graph=nullptr;
        FakeReplayGraphCapture capture(nullptr,false);
        fragment.capture=&capture;
        EXPECT_FALSE(fragment.embedsVerifierForward(signature));
        fragment.capture=nullptr;
        EXPECT_TRUE(fragment.embedsVerifierForward(signature));
        auto changed_policy=fragment;
        changed_policy.execution=DeviceControlledLoopFragmentExecution::IfDeviceWordNonZero;
        EXPECT_FALSE(fragment.hasSameExecutionIdentity(changed_policy));
        changed_policy=fragment;changed_policy.condition_word_device=reinterpret_cast<const std::uint32_t*>(counts.data());
        EXPECT_FALSE(fragment.hasSameExecutionIdentity(changed_policy));
        changed_policy=fragment;changed_policy.minimum_selector=1;
        EXPECT_FALSE(fragment.hasSameExecutionIdentity(changed_policy));
    }
}

/** @test The ordinary semantic arm requires its original sampler and complete retained key. */
TEST(HostedDeviceGenerationFragment, OrdinaryForwardRequiresOriginalSamplerAndCompleteKey)
{
    std::array<int32_t,2> tokens{},positions{},counts{};
    for(const auto device:{DeviceId::cuda(0),DeviceId::rocm(0)}) {
    FakeReplayGraphCapture original(nullptr,true),foreign(nullptr,true);
    ForwardGraphSignature key;key.device=device;key.seq_len=key.batch_size=1;
    key.decode=true;key.execution_role=ForwardExecutionRole::MainInference;
    key.device_token_ids=tokens.data();key.device_position_ids=positions.data();
    HostedDeviceGenerationFragment fragment;
    fragment.kind=HostedDeviceGenerationFragment::Kind::OrdinaryExpertOverlayReplay;
    fragment.capture=&original;fragment.forward_signature=key;
    EXPECT_TRUE(fragment.embedsOrdinaryForward(key,&original));
    EXPECT_FALSE(fragment.embedsVerifierForward(key));
    EXPECT_FALSE(fragment.embedsOrdinaryForward(key,nullptr));
    EXPECT_FALSE(fragment.embedsOrdinaryForward(key,&foreign));
    auto changed=fragment;changed.capture=&foreign;
    EXPECT_FALSE(changed.embedsOrdinaryForward(key,&original));
    ComputeGraph graph;changed=fragment;changed.semantic_graph=&graph;
    EXPECT_FALSE(changed.embedsOrdinaryForward(key,&original));
    for(int change=0;change<12;++change) {
        auto other=key;
        switch(change) {
        case 0:other.device_token_ids=tokens.data()+1;break;
        case 1:other.device_position_ids=positions.data()+1;break;
        case 2:other.device_sequence_lengths=counts.data();break;
        case 3:other.seq_len=2;break;
        case 4:other.batch_size=2;break;
        case 5:other.decode=false;break;
        case 6:other.execution_role=ForwardExecutionRole::GroupedMTPVerifier;break;
        case 7:other.snapshot_configuration_identity++;break;
        case 8:other.sparse_query_execution_program=SparseQueryExecutionProgram::ProvenNoRanking;break;
        case 9:other.moe_placement_epoch++;break;
        case 10:other.device_request_query_capture_identity++;break;
        case 11:other.live_mtp_request_batch_condition=true;break;
        }
        EXPECT_FALSE(fragment.embedsOrdinaryForward(other,&original))<<change;
    }
    for(int invalid=0;invalid<7;++invalid) {
        auto other=key;
        if(invalid==0)other.device_token_ids=nullptr;
        if(invalid==1)other.device_position_ids=nullptr;
        if(invalid==2)other.decode=false;
        if(invalid==3)other.execution_role=ForwardExecutionRole::GroupedMTPVerifier;
        if(invalid==4)other.device=DeviceId::cpu();
        if(invalid==5)other.seq_len=2;
        if(invalid==6)other.batch_size=2;
        changed=fragment;changed.forward_signature=other;
        EXPECT_FALSE(changed.embedsOrdinaryForward(other,&original));
    }
    for(const auto kind:{HostedDeviceGenerationFragment::Kind::CapturedLocal,
        HostedDeviceGenerationFragment::Kind::MTPGroupedVerifierReplay,HostedDeviceGenerationFragment::Kind::MTPFullSidecarReplay,
        HostedDeviceGenerationFragment::Kind::MTPChainedSidecarReplay,HostedDeviceGenerationFragment::Kind::MoEOverlayEpochAcquire,
        HostedDeviceGenerationFragment::Kind::MoEOverlayEpochRelease}) {
        changed=fragment;changed.kind=kind;
        EXPECT_FALSE(changed.embedsOrdinaryForward(key,&original));
    }
    }
}

#include "RetainedParticipantAuxiliaryRangeReplay.inc"

/** @test Zero-output condition source identity cannot reuse a one-round serial body. */
TEST(Test__ForwardGraphSignature, PipelineForwardOnlyHasDistinctZeroRoundSourceAndSharedDiagnosticLane)
{
    using namespace llaminar2;
    ForwardGraphSignature ordinary;
    ordinary.device = DeviceId::rocm(0); ordinary.decode = true;
    ordinary.execution_role = ForwardExecutionRole::MainInference;
    ordinary.state_transaction = ForwardStateTransaction::Ordinary;
    ordinary.seq_len = ordinary.batch_size = 1;
    ordinary.snapshot_configuration_identity = 73;
    auto condition = ordinary;
    condition.state_transaction = ForwardStateTransaction::ForwardOnlyCondition;
    EXPECT_NE(condition, ordinary);
    EXPECT_TRUE(ownsSerialDecodeCommitBoundary(ordinary.execution_role, ForwardExecutionPhase::Decode, ordinary.state_transaction));
    EXPECT_FALSE(ownsSerialDecodeCommitBoundary(condition.execution_role, ForwardExecutionPhase::Decode, condition.state_transaction));
    auto prefill = ordinary; prefill.decode = false;
    EXPECT_EQ(graphSnapshotArenaReusePolicyForSignature(condition), graphSnapshotArenaReusePolicyForSignature(prefill));
    EXPECT_FALSE(graphSnapshotArenaReusePolicyForSignature(ordinary).shared());
}

/** @test Exact and guarded graphs with identical physical rows retain independent native identities. */
TEST(Test__ForwardGraphSignature, CapturedVerifierExtentSeparatesRetainedIdentity)
{
    int32_t count = 5, foreign = 5;
    ForwardGraphSignature guarded{.seq_len=5,.batch_size=1,.device=DeviceId::rocm(0),
        .execution_role=ForwardExecutionRole::GroupedMTPVerifier,.decode=true,
        .device_sequence_lengths=&count};
    auto exact = guarded;
    exact.captured_verifier_extent = CapturedVerifierExtent::exactHostedRequest(guarded.device,
        DeviceRowRange::deviceCounted(5, &count));
    EXPECT_NE(guarded, exact);
    EXPECT_NE(ForwardGraphSignatureHash{}(guarded), ForwardGraphSignatureHash{}(exact));
    std::unordered_map<ForwardGraphSignature,int,ForwardGraphSignatureHash> retained{{guarded,1},{exact,2}};
    for (int live : {5,0,4,5}) {
        count=live;
        EXPECT_EQ(retained.at(guarded),1);
        EXPECT_EQ(retained.at(exact),2);
    }
    for (auto changed : {CapturedVerifierExtent::exactHostedRequest(DeviceId::rocm(1), DeviceRowRange::deviceCounted(5,&count)),
                         CapturedVerifierExtent::exactHostedRequest(guarded.device, DeviceRowRange::deviceCounted(6,&count)),
                         CapturedVerifierExtent::exactHostedRequest(guarded.device, DeviceRowRange::deviceCounted(5,&foreign))}) {
        auto other=exact;other.captured_verifier_extent=changed;
        EXPECT_NE(exact,other);
        EXPECT_NE(ForwardGraphSignatureHash{}(exact),ForwardGraphSignatureHash{}(other));
        EXPECT_EQ(retained.find(other),retained.end());
    }
}

/** @test Actual executor/controller worker entry scopes exact construction and rejects changed replay identity. */
TEST(Test__GraphSegmentCache, CapturedVerifierExtentWorkerCaptureReplay)
{
    const auto device=DeviceId::cuda(0);
    int32_t count=5, foreign_count=5;
    const auto exact=CapturedVerifierExtent::exactHostedRequest(device,DeviceRowRange::deviceCounted(5,&count));
    const auto foreign=CapturedVerifierExtent::exactHostedRequest(device,DeviceRowRange::deviceCounted(5,&foreign_count));
    FakeReplayGPUContext worker;
    BufferArena arena;
    DeviceGraphExecutor executor;executor.setArena(&arena);
    executor.setWorkerGPUContextResolver([&](DeviceId){return &worker;});
    llaminar2::testing::MockDeviceContext ctx(device,ComputeBackendType::GPU_CUDA);
    ComputeGraph graph;
    addFakeSegmentStage(graph,"verifier",true,false,ComputeStageType::COPY,false,false,false,nullptr,device);
    graph.setTerminalNode("verifier");
    auto *stage=dynamic_cast<FakeSegmentStage*>(graph.getNode("verifier")->stage.get());
    ASSERT_NE(stage,nullptr);
    int recorded_stages=0;
    stage->execution_observer_=[&] {
        EXPECT_TRUE(worker.ownsCurrentThread());
        EXPECT_EQ(ScopedCapturedVerifierExtent::current(),exact);
        ++recorded_stages;
    };
    DeviceGraphExecutor::GraphSegmentCache cache;
    DeviceGraphExecutor::DecodeCapturePolicy policy;
    policy.allow_cached_graph_replay=true;
    policy.captured_verifier_extent=exact;
    int boundaries=0;
    policy.capture_boundary=[&](const std::string&,void*) {
        EXPECT_TRUE(worker.ownsCurrentThread());
        EXPECT_EQ(ScopedCapturedVerifierExtent::current(),policy.captured_verifier_extent);
        ++boundaries;return true;
    };
    ScopedCapturedVerifierExtent caller(foreign);
    const auto execute=[&](auto& owner) {
        graph.reset();
        return executor.executeDecodeWithCapturePolicy(graph,&ctx,&owner,worker.defaultStream(),&worker,nullptr,policy);
    };
    ASSERT_TRUE(execute(cache));
    EXPECT_EQ(cache.captured_verifier_extent,exact);
    EXPECT_EQ(ScopedCapturedVerifierExtent::current(),foreign);
    ASSERT_EQ(boundaries,2);
    const auto submissions=worker.worker_submissions_;
    for(int live:{0,4,5,5}) {count=live;EXPECT_TRUE(execute(cache));}
    EXPECT_EQ(boundaries,2);
    EXPECT_EQ(worker.worker_submissions_,submissions);
    policy.captured_verifier_extent={};
    EXPECT_THROW(execute(cache),std::logic_error);
    policy.captured_verifier_extent=foreign;
    EXPECT_THROW(execute(cache),std::logic_error);
    policy.captured_verifier_extent=CapturedVerifierExtent::exactHostedRequest(DeviceId::cuda(1),DeviceRowRange::deviceCounted(5,&count));
    EXPECT_THROW(execute(cache),std::invalid_argument);
    policy.captured_verifier_extent=exact;
    DeviceGraphExecutor::GraphSegmentCache moved(std::move(cache));
    EXPECT_EQ(moved.captured_verifier_extent,exact);
    EXPECT_FALSE(cache.captured_verifier_extent.isExact());
    EXPECT_TRUE(execute(moved));
    DeviceGraphExecutor::GraphSegmentCache assigned;
    assigned=std::move(moved);
    EXPECT_EQ(assigned.captured_verifier_extent,exact);
    EXPECT_FALSE(moved.captured_verifier_extent.isExact());
    EXPECT_TRUE(execute(assigned));
    const auto recorded_before=recorded_stages;
    policy.force_recapture=true;
    EXPECT_TRUE(execute(assigned));
    policy.force_recapture=false;
    EXPECT_GT(recorded_stages,recorded_before);
    EXPECT_EQ(boundaries,4);
    EXPECT_EQ(ScopedCapturedVerifierExtent::current(),foreign);
    stage->execution_observer_=[&] {
        EXPECT_TRUE(worker.ownsCurrentThread());
        EXPECT_FALSE(ScopedCapturedVerifierExtent::current().isExact());
    };
    assigned.reset(DeviceGraphExecutor::GraphSegmentCache::StreamResetPolicy::Preserve);
    EXPECT_FALSE(assigned.captured_verifier_extent.isExact());
    policy.captured_verifier_extent={};
    EXPECT_TRUE(execute(assigned));
    EXPECT_EQ(boundaries,6);
    EXPECT_EQ(ScopedCapturedVerifierExtent::current(),foreign);
}
