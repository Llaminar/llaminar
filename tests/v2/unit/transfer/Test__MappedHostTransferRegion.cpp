/**
 * @file Test__MappedHostTransferRegion.cpp
 * @brief Device-free contract tests for shared mapped activation channels.
 *
 * These tests exercise the public TransferEngine authority with independent
 * CUDA- and ROCm-shaped backend spies. They prove that exact-one-GPU regions
 * use backend-owned mapped allocation, genuinely shared pages register once
 * per backend family, every exact device receives its own alias, timeline work
 * uses the caller's stream without synchronization, and partial setup rolls
 * back before releasing the external mapping lifetime.
 */

#include "backends/IBackend.h"
#include "utils/HostPageSize.h"
#include "execution/moe/MoEOverlaySparseCollective.h"
#include "execution/moe/MoEOverlayGpuRemoteProjectionEndpoint.h"
#include "execution/local_execution/graph/IGraphBuilder.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "execution/compute_stages/stages/MoEOverlayTicketPublishStage.h"
#include "tensors/Tensors.h"
#include "transfer/TransferEngine.h"
#include "transfer/BackgroundTransferProgressBinding.h"
#include "transfer/TransferProducerDependency.h"
#include "planning/PhysicalMemoryAuthority.h"
#include <functional>
#include "../../mocks/MockBackend.h"

#include <gtest/gtest.h>
#include "kernels/qwen4exp/PooledImmutableLocalHotReadyRoot.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "../../fixtures/backends/NativeContextPreparationReplayAccess.h"
#include "../../mocks/MockWorkerGPUContext.h"

#include <array>
#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sys/mman.h>
#include <unistd.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
    /** @brief Records one exact-stream timeline operation submitted by the engine. */
    struct TimelineCall
    {
        enum class Kind : std::uint8_t
        {
            Wait,
            Publish,
        };

        Kind kind = Kind::Wait;
        void *stream = nullptr;
        void *signal = nullptr;
        std::uint64_t value = 0u;
        int device_ordinal = -1;
    };

    /** @brief One progress-kernel launch observed below TransferEngine. */
    struct MappedProgressCall
    {
        void *destination_alias = nullptr;
        const void *source = nullptr;
        size_t bytes = 0u;
        int device_ordinal = -1;
        void *stream = nullptr;
    };

    /**
     * @brief Backend spy for setup registration and non-blocking timeline calls.
     *
     * Aliases deliberately differ by backend family and ordinal. This makes a
     * mistaken reuse of the host address or the registration device's alias
     * observable without needing a real accelerator in a unit test.
     */
    class MappedTimelineBackend final : public MockBackend
    {
    public:
        MappedTimelineBackend(
            DeviceType type,
            std::uintptr_t alias_bias,
            const bool *lifetime_released)
            : MockBackend(type),
              alias_bias_(alias_bias),
              lifetime_released_(lifetime_released)
        {
        }

        /** @brief Register the family once, unless failure injection is active. */
        bool registerExternalMappedHostMemory(
            void *ptr,
            size_t bytes,
            int registration_device_id,
            MappedHostRegistrationScope scope) override
        {
            ++register_count;
            registered_host = ptr;
            registered_bytes = bytes;
            registration_ordinal = registration_device_id;
            registration_scope = scope;
            return registration_succeeds;
        }

        /** @brief Record an exact-device native mapped allocation. */
        void *allocateMapped(
            size_t bytes,
            int device_id,
            void **device_ptr) override
        {
            ++mapped_allocate_count;
            mapped_allocation_bytes = bytes;
            mapped_allocation_ordinal = device_id;
            // Only the page-write economy fixture selects this branch. Each
            // native-API-double allocation then owns complete aligned pages;
            // protection never reaches malloc metadata or another allocation.
            void *allocation = nullptr;
            if (page_aligned_mapped_storage)
            {
                const auto page = llaminar2::hostPageBytes();
                if (!page || bytes % page != 0u)
                    throw std::invalid_argument("Fixture mapped storage requires whole pages");
                allocation = std::aligned_alloc(page, bytes);
                if (allocation)
                {
                    page_allocations_.emplace(allocation, bytes);
                    std::memset(allocation, 0xa7, bytes); // Native memory is not assumed initially zero.
                }
                if (device_ptr) *device_ptr = allocation;
            }
            else allocation = MockBackend::allocateMapped(bytes, device_id, device_ptr);
            if (force_null_mapped_alias && device_ptr)
                *device_ptr = nullptr;
            mapped_allocation_host = allocation;
            mapped_allocation_alias =
                device_ptr ? *device_ptr : nullptr;
            return allocation;
        }

        /** @brief Advertise and record the native family-portable allocation path. */
        [[nodiscard]] bool supportsPortableMappedAllocation() const noexcept override
        {
            return portable_mapped_supported;
        }

        /**
         * @brief Allocate a shared family mapping without external registration.
         *
         * The mock uses the ordinary mapped allocator for storage, but keeps a
         * separate counter so the test proves TransferEngine selected the
         * native portable contract rather than the anonymous-register path.
         */
        void *allocatePortableMapped(
            size_t bytes,
            int device_id,
            void **device_ptr) override
        {
            ++portable_allocate_count;
            void *const allocation = allocateMapped(bytes, device_id, device_ptr);
            portable_allocation_host = allocation;
            portable_allocation_alias = device_ptr ? *device_ptr : nullptr;
            return allocation;
        }

        /** @brief Record native mapped retirement before delegating to the mock. */
        void freeMapped(void *host_ptr, int device_id) override
        {
            if (before_mapped_free)
                before_mapped_free();
            ++mapped_free_count;
            mapped_free_host = host_ptr;
            mapped_free_ordinal = device_id;
            if (page_allocations_.erase(host_ptr)) std::free(host_ptr);
            else MockBackend::freeMapped(host_ptr, device_id);
        }

        /**
         * @brief Authenticate that a protection range lies wholly in fixture-owned pages.
         * @param address First byte of the proposed page range.
         * @param bytes Complete protected byte count.
         * @return True only for one exact live page-aligned API-double allocation.
         */
        bool ownsPages(const void* address, size_t bytes) const
        {
            const auto start = reinterpret_cast<std::uintptr_t>(address);
            for (const auto& [base, capacity] : page_allocations_)
            {
                const auto first = reinterpret_cast<std::uintptr_t>(base);
                if (start >= first && start-first <= capacity && bytes <= capacity-(start-first)) return true;
            }
            return false;
        }

        /** @brief Return the deterministic alias belonging to one exact ordinal. */
        bool externalMappedHostDevicePointer(
            void *host_ptr,
            int device_id,
            void **device_ptr) override
        {
            ++alias_count;
            if (!device_ptr || !registration_succeeds)
            {
                return false;
            }
            if (portable_allocation_host && host_ptr == portable_allocation_host)
            {
                *device_ptr = aliasFor(host_ptr, device_id);
                return true;
            }
            if (host_ptr != registered_host)
                return false;
            *device_ptr = aliasFor(host_ptr, device_id);
            return true;
        }

        /** @brief Record that unregistration precedes mapping lifetime release. */
        bool unregisterExternalMappedHostMemory(
            void *ptr,
            int registration_device_id) override
        {
            ++unregister_count;
            unregister_host = ptr;
            unregister_ordinal = registration_device_id;
            unregister_saw_live_lifetime =
                lifetime_released_ && !*lifetime_released_;
            return true;
        }

        /** @brief The spy intentionally advertises exact-stream timeline support. */
        bool supportsStreamTimelineSignal64(int device_id) const override
        {
            return device_id >= 0;
        }

        /** @brief Record a wait without mutating or waiting on the host. */
        bool streamWaitTimelineSignal64(
            void *stream,
            void *signal,
            std::uint64_t value,
            int device_id) override
        {
            timeline_calls.push_back({
                .kind = TimelineCall::Kind::Wait,
                .stream = stream,
                .signal = signal,
                .value = value,
                .device_ordinal = device_id,
            });
            return timeline_calls_succeed;
        }

        /** @brief Record a fenced publication without synchronizing the host. */
        bool streamPublishTimelineSignal64(
            void *stream,
            void *signal,
            std::uint64_t value,
            int device_id) override
        {
            timeline_calls.push_back({
                .kind = TimelineCall::Kind::Publish,
                .stream = stream,
                .signal = signal,
                .value = value,
                .device_ordinal = device_id,
            });
            return timeline_calls_succeed;
        }

        /** @brief Record the exact mapped alias and stream without GPU work. */
        bool copyDeviceVisibleRegionByKernelOnStream(
            void *dst,
            const void *src,
            size_t bytes,
            int device_id,
            void *stream) override
        {
            progress_calls.push_back({
                .destination_alias = dst,
                .source = src,
                .bytes = bytes,
                .device_ordinal = device_id,
                .stream = stream,
            });
            return progress_calls_succeed;
        }

        /** @return Deterministic aligned alias for an exact backend/device pair. */
        [[nodiscard]] void *aliasFor(void *host_ptr, int device_id) const
        {
            return reinterpret_cast<void *>(
                reinterpret_cast<std::uintptr_t>(host_ptr) + alias_bias_ +
                (static_cast<std::uintptr_t>(device_id) + 1u) * 0x1000u);
        }

        /** Record the exact setup cursor identity without executing GPU work. */
        bool initializeMappedTransferService(MappedTransferServiceCursor *, size_t capacity,
            int ordinal, void *stream) override
        {
            service_capacity = capacity; service_ordinal = ordinal; service_stream = stream;
            ++service_initializations; return true;
        }

        /** Record one typed private graph wake transition. */
        bool enqueueMappedTransferWakeState(std::uint64_t *wake, MappedTransferWakeState value,
            int ordinal, void *stream) override
        {
            service_wake = wake; service_wake_value = value;
            service_ordinal = ordinal; service_stream = stream;
            ++service_transitions; return true;
        }

        /** Record only immutable service bindings and the explicit lifetime policy. */
        bool enqueueMappedTransferService(const MappedTransferProgressCommand *commands,
            MappedTransferProgressCompletion *completions, MappedTransferServiceCursor *,
            size_t capacity, size_t, const std::uint64_t *wake,
            MappedTransferServiceRun run, int ordinal, void *stream) override
        {
            service_commands = commands; service_completions = completions;
            service_capacity = capacity; service_wake = wake; service_run = run;
            service_ordinal = ordinal; service_stream = stream; ++service_calls;
            return progress_calls_succeed;
        }

        size_t service_capacity = 0u;
        size_t service_initializations = 0u;
        size_t service_transitions = 0u;
        size_t service_calls = 0u;
        int service_ordinal = -1;
        void *service_stream = nullptr;
        const std::uint64_t *service_wake = nullptr;
        const MappedTransferProgressCommand *service_commands = nullptr;
        MappedTransferProgressCompletion *service_completions = nullptr;
        MappedTransferWakeState service_wake_value =
            MappedTransferWakeState::InferenceComplete;
        MappedTransferServiceRun service_run = MappedTransferServiceRun::FinitePass;
        bool page_aligned_mapped_storage = false; ///< Fixture-only dedicated pages, poisoned before TransferEngine initialization.
        bool force_null_mapped_alias = false;
        std::function<void()> before_mapped_free;
        bool registration_succeeds = true;
        bool portable_mapped_supported = false;
        bool timeline_calls_succeed = true;
        bool progress_calls_succeed = true;
        size_t register_count = 0u;
        size_t alias_count = 0u;
        size_t unregister_count = 0u;
        size_t mapped_allocate_count = 0u;
        size_t mapped_free_count = 0u;
        void *registered_host = nullptr;
        size_t registered_bytes = 0u;
        int registration_ordinal = -1;
        MappedHostRegistrationScope registration_scope =
            MappedHostRegistrationScope::DeviceLocal;
        void *unregister_host = nullptr;
        int unregister_ordinal = -1;
        bool unregister_saw_live_lifetime = false;
        void *mapped_allocation_host = nullptr;
        void *mapped_allocation_alias = nullptr;
        size_t mapped_allocation_bytes = 0u;
        int mapped_allocation_ordinal = -1;
        void *mapped_free_host = nullptr;
        int mapped_free_ordinal = -1;
        size_t portable_allocate_count = 0u;
        void *portable_allocation_host = nullptr;
        void *portable_allocation_alias = nullptr;
        std::vector<TimelineCall> timeline_calls;
        std::vector<MappedProgressCall> progress_calls;

    private:
        std::map<void*, size_t> page_allocations_; ///< Exact fixture native-allocation records; no production admission role.
        std::uintptr_t alias_bias_ = 0u;
        const bool *lifetime_released_ = nullptr;
    };

    /** @brief Makes release ordering visible after the last retained owner drops. */
    struct LifetimeProbe
    {
        explicit LifetimeProbe(bool *released) : released_(released) {}

        ~LifetimeProbe()
        {
            if (released_)
                *released_ = true;
        }

    private:
        bool *released_ = nullptr;
    };

    MappedTimelineBackend *g_cuda_backend = nullptr;
    MappedTimelineBackend *g_rocm_backend = nullptr;

    /** @brief Resolve backend authority by endpoint type, never by protocol role. */
    IBackend *resolveMappedTimelineBackend(DeviceId device)
    {
        if (device.type == DeviceType::CUDA)
            return g_cuda_backend;
        if (device.type == DeviceType::ROCm)
            return g_rocm_backend;
        return nullptr;
    }

    /** @brief Installs independent family spies for one focused test. */
    class Test__MappedHostTransferRegion : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            lifetime_released_ = false;
            cuda_ = std::make_unique<MappedTimelineBackend>(
                DeviceType::CUDA, 0x100000u, &lifetime_released_);
            rocm_ = std::make_unique<MappedTimelineBackend>(
                DeviceType::ROCm, 0x200000u, &lifetime_released_);
            g_cuda_backend = cuda_.get();
            g_rocm_backend = rocm_.get();
        }

        void TearDown() override
        {
            g_cuda_backend = nullptr;
            g_rocm_backend = nullptr;
        }

        /**
         * @brief Bind the real GPU-shaped ticket while fresh payload-only pages are read-only.
         * @param device Exact recorded CUDA/ROCm endpoint; no native GPU work is executed.
         */
        void proveFreshTicketDoesNotRetouchPayload(DeviceId device);

        alignas(64) std::array<std::byte, 1024> pages_{};
        bool lifetime_released_ = false;
        std::unique_ptr<MappedTimelineBackend> cuda_;
        std::unique_ptr<MappedTimelineBackend> rocm_;
        TransferEngine engine_{&resolveMappedTimelineBackend};
    };
} // namespace

/** Setup must name its progress mechanism and reject an absent producer edge. */
TEST_F(Test__MappedHostTransferRegion, BackgroundProgressAndProducerDependenciesAreExplicit)
{
    static_assert(!std::is_default_constructible_v<BackgroundTransferProgressBinding>);
    static_assert(!std::is_default_constructible_v<TransferProducerDependency>);
    EXPECT_FALSE(BackgroundTransferProgressBinding::nativeStream().epoch());
    EXPECT_THROW((void)BackgroundTransferProgressBinding::graphService(nullptr), std::invalid_argument);
    EXPECT_THROW((void)TransferProducerDependency::afterEvent(nullptr), std::invalid_argument);
    auto *producer = reinterpret_cast<void *>(0x12340u);
    EXPECT_EQ(TransferProducerDependency::afterEvent(producer).event(), producer);
    EXPECT_EQ(TransferProducerDependency::published().event(), nullptr);
}

/** A service sees one exclusive staging slice, never the complete pooled slab. */
TEST_F(Test__MappedHostTransferRegion, GraphServiceMappedStagingViewsPreserveExactBounds)
{
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        auto slices = engine_.allocatePersistentTransferStagingSlices(257u, 3u, device);
        for (const auto &slice : slices)
        {
            auto view = engine_.mappedStagingView(slice);
            EXPECT_EQ(view->sizeBytes(), 257u);
            EXPECT_EQ(view->mutableHostData(), slice.mutablePinnedData());
            EXPECT_TRUE(view->hasDevice(device));
            EXPECT_THROW((void)view->deviceAlias(device, 258u), std::out_of_range);
        }
    }
    EXPECT_THROW((void)engine_.mappedStagingView({}), std::invalid_argument);
}

/** MPI slabs own ordinary registered pages, with one lifetime for every bounded view. */
TEST_F(Test__MappedHostTransferRegion, CrossProcessStagingRetainsAccessBoundsAndRegistrationLifetime)
{
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        auto &backend = device.is_cuda() ? *cuda_ : *rocm_;
        auto slices = engine_.allocatePersistentTransferStagingSlices(
            257u, 3u, device, HostTransferAccess::CrossProcessReadable);
        EXPECT_EQ(backend.mapped_allocate_count, 0u);
        EXPECT_EQ(backend.register_count, 1u);
        EXPECT_EQ(backend.registered_bytes, TransferEngine::mappedHostRegionAllocationBytes(771u));
        for (const auto &slice : slices)
        {
            EXPECT_EQ(slice.hostAccess(), HostTransferAccess::CrossProcessReadable);
            auto view = engine_.mappedStagingView(slice);
            EXPECT_EQ(view->hostAccess(), HostTransferAccess::CrossProcessReadable);
            EXPECT_EQ(view->sizeBytes(), 257u);
            EXPECT_EQ(view->mutableHostData(), slice.mutablePinnedData());
            EXPECT_EQ(*static_cast<unsigned char *>(view->mutableHostData()), 0u);
            EXPECT_THROW((void)view->deviceAlias(device, 258u), std::out_of_range);
        }
        auto retained = engine_.mappedStagingView(slices[1]);
        std::memset(retained->mutableHostData(), 0x53, retained->sizeBytes());
        EXPECT_EQ(*static_cast<unsigned char *>(slices[0].mutablePinnedData()), 0u);
        EXPECT_EQ(*static_cast<unsigned char *>(slices[2].mutablePinnedData()), 0u);
        slices.clear();
        EXPECT_EQ(backend.unregister_count, 0u);
        EXPECT_EQ(*static_cast<unsigned char *>(retained->mutableHostData()), 0x53u);
        retained.reset();
        EXPECT_EQ(backend.unregister_count, 1u);
    }
}

/** Native singleton/portable allocation cannot silently replace a required process-readable backing. */
TEST_F(Test__MappedHostTransferRegion, CrossProcessRegionPreservesEveryBackendAliasAndRollsBackFailure)
{
    const std::array devices{DeviceId::cuda(0), DeviceId::cuda(3), DeviceId::rocm(0), DeviceId::rocm(2)};
    auto region = engine_.allocateMappedHostRegion(4097u, devices, HostTransferAccess::CrossProcessReadable);
    EXPECT_EQ(region->hostAccess(), HostTransferAccess::CrossProcessReadable);
    EXPECT_EQ(region->sizeBytes(), TransferEngine::mappedHostRegionAllocationBytes(4097u));
    for (const auto device : devices) EXPECT_NE(region->deviceAlias(device), nullptr);
    EXPECT_EQ(cuda_->register_count, 1u);
    EXPECT_EQ(rocm_->register_count, 1u);
    EXPECT_EQ(cuda_->mapped_allocate_count, 0u);
    EXPECT_EQ(rocm_->mapped_allocate_count, 0u);
    region.reset();
    EXPECT_EQ(cuda_->unregister_count, 1u);
    EXPECT_EQ(rocm_->unregister_count, 1u);
    rocm_->registration_succeeds = false;
    EXPECT_THROW((void)engine_.allocateMappedHostRegion(4097u, devices,
        HostTransferAccess::CrossProcessReadable), std::runtime_error);
    EXPECT_EQ(cuda_->unregister_count, 2u);
    EXPECT_EQ(rocm_->unregister_count, 1u);
    EXPECT_THROW((void)engine_.allocateMappedHostRegion(4097u, devices,
        static_cast<HostTransferAccess>(255)), std::invalid_argument);
    EXPECT_EQ(cuda_->register_count, 2u);
    EXPECT_EQ(rocm_->register_count, 2u);
}

/** Reject a local-only staging slice before resolving a remote lane's native execution resources. */
TEST_F(Test__MappedHostTransferRegion, CrossProcessEndpointRejectsLocalOnlyStaging)
{
    EXPECT_EQ(PersistentTransferStagingSlice{}.hostAccess(), HostTransferAccess::ProcessLocal);
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        const auto slices = engine_.allocatePersistentTransferStagingSlices(257u, 1u, device);
        EXPECT_EQ(slices[0].hostAccess(), HostTransferAccess::ProcessLocal);
        EXPECT_EQ(engine_.mappedStagingView(slices[0])->hostAccess(), HostTransferAccess::ProcessLocal);
        try
        {
            MoEOverlayGpuRemoteProjectionLane lane({
                .device = device,
                .staging = slices[0],
                .progress = BackgroundTransferProgressBinding::nativeStream(),
                .lane_name = "rejected_local_only_remote_staging",
            });
            FAIL() << "Remote endpoint accepted local-only mapped backing";
        }
        catch (const std::invalid_argument &error)
        {
            EXPECT_NE(std::string(error.what()).find("cross-process-readable"), std::string::npos);
        }
    }
}

/** The public authority preserves device, stream, capacity and typed lifetime. */
TEST_F(Test__MappedHostTransferRegion, ResumableServiceUsesExactBindingsWithoutBlocking)
{
    for (const auto device : {DeviceId::cuda(3), DeviceId::rocm(2)})
    {
        auto &spy = device.is_cuda() ? *cuda_ : *rocm_;
        constexpr size_t capacity = 7u;
        const DeviceId devices[] = {device};
        auto inbox = engine_.allocateMappedHostRegion(mappedTransferServiceInboxBytes(capacity), devices);
        auto wake = engine_.allocateDeviceTransferBuffer(sizeof(std::uint64_t), device);
        auto *stream = reinterpret_cast<void *>(0x12340u);
        auto cursors = engine_.allocateMappedTransferServiceCursors(capacity, device, stream);
        engine_.enqueueMappedTransferWakeState(
            *wake, MappedTransferWakeState::InferenceActive, stream);
        engine_.enqueueMappedTransferService(*inbox, *cursors, 4099u, wake.get(),
            MappedTransferServiceRun::CapturedInterval, stream);
        EXPECT_EQ(spy.service_capacity, capacity);
        EXPECT_EQ(spy.service_ordinal, device.gpu_ordinal());
        EXPECT_EQ(spy.service_stream, stream);
        EXPECT_EQ(spy.service_wake, wake->deviceData());
        EXPECT_EQ(spy.service_commands, inbox->deviceAlias(device));
        EXPECT_EQ(spy.service_completions,
            inbox->deviceAlias(device, capacity * sizeof(MappedTransferProgressCommand)));
        engine_.enqueueMappedTransferWakeState(
            *wake, MappedTransferWakeState::InferenceComplete, stream);
        engine_.enqueueMappedTransferService(*inbox, *cursors, 4099u, wake.get(),
            MappedTransferServiceRun::FinitePass, stream);
        EXPECT_EQ(spy.service_wake, wake->deviceData()); // A finite pass must see when inference starts.
        EXPECT_EQ(spy.service_run, MappedTransferServiceRun::FinitePass);
        EXPECT_EQ(spy.service_initializations, 1u);
        EXPECT_EQ(spy.service_transitions, 2u);
        EXPECT_EQ(spy.service_calls, 2u);
        EXPECT_EQ(spy.getSyncCount(), 0u);
        EXPECT_EQ(spy.getStreamSyncCount(), 0u);
    }
}

/** Invalid lifetime/bounds/device combinations never reach the backend. */
TEST_F(Test__MappedHostTransferRegion, ResumableServiceRejectsIncompleteOrContradictoryOwnership)
{
    const auto device = DeviceId::cuda(0);
    const DeviceId devices[] = {device};
    auto inbox = engine_.allocateMappedHostRegion(4096u, devices);
    auto cursors = engine_.allocateDeviceTransferBuffer(sizeof(MappedTransferServiceCursor), device);
    auto odd = engine_.allocateDeviceTransferBuffer(sizeof(MappedTransferServiceCursor) + 1u, device);
    // Three pages hold exactly 32 records, which leaves no room for the doorbell behind them.
    constexpr size_t page_records = 3u * 4096u /
        (sizeof(MappedTransferProgressCommand) + sizeof(MappedTransferProgressCompletion));
    static_assert(mappedTransferServiceInboxBytes(page_records) == 3u * 4096u + sizeof(MappedTransferServiceDoorbell));
    auto unbelled = engine_.allocateMappedHostRegion(3u * 4096u, devices);
    auto page_cursors = engine_.allocateDeviceTransferBuffer(page_records * sizeof(MappedTransferServiceCursor), device);
    auto oversized = engine_.allocateDeviceTransferBuffer(
        (inbox->sizeBytes() /
            (sizeof(MappedTransferProgressCommand) + sizeof(MappedTransferProgressCompletion)) + 1u) *
            sizeof(MappedTransferServiceCursor), device);
    auto wake = engine_.allocateDeviceTransferBuffer(sizeof(std::uint64_t), device);
    auto foreign = engine_.allocateDeviceTransferBuffer(sizeof(std::uint64_t), DeviceId::rocm(0));
    auto *stream = reinterpret_cast<void *>(0x12340u);
    EXPECT_THROW((void)engine_.allocateMappedTransferServiceCursors(0u, device, stream), std::invalid_argument);
    EXPECT_THROW((void)engine_.allocateMappedTransferServiceCursors(1u, device, nullptr), std::invalid_argument);
    EXPECT_THROW(engine_.enqueueMappedTransferWakeState(*wake,
        static_cast<MappedTransferWakeState>(7u), stream), std::invalid_argument);
    for (const auto *bad : {static_cast<const DeviceTransferBuffer *>(nullptr),
                           static_cast<const DeviceTransferBuffer *>(foreign.get())})
        for (const auto run : {MappedTransferServiceRun::CapturedInterval,
                               MappedTransferServiceRun::CapturedWhileOutstanding,
                               MappedTransferServiceRun::FinitePass})
            EXPECT_THROW(engine_.enqueueMappedTransferService(*inbox, *cursors, 4096u, bad,
                run, stream), std::invalid_argument);
    EXPECT_THROW(engine_.enqueueMappedTransferService(*inbox, *cursors, 4096u, wake.get(),
        MappedTransferServiceRun::CapturedInterval, nullptr), std::invalid_argument);
    EXPECT_THROW(engine_.enqueueMappedTransferService(*inbox, *oversized, 4096u, wake.get(),
        MappedTransferServiceRun::FinitePass, stream), std::invalid_argument);
    EXPECT_THROW(engine_.enqueueMappedTransferService(*unbelled, *page_cursors, 4096u, wake.get(),
        MappedTransferServiceRun::FinitePass, stream), std::invalid_argument);
    EXPECT_THROW(engine_.enqueueMappedTransferService(*inbox, *odd, 4096u, wake.get(),
        MappedTransferServiceRun::FinitePass, stream), std::invalid_argument);
    EXPECT_EQ(cuda_->service_calls, 0u);
    cuda_->progress_calls_succeed = false;
    EXPECT_THROW(engine_.enqueueMappedTransferService(*inbox, *cursors, 4096u, wake.get(),
        MappedTransferServiceRun::FinitePass, stream), std::runtime_error);
    EXPECT_EQ(cuda_->service_calls, 1u); // One failure, no retry through another mechanism.
}

TEST_F(
    Test__MappedHostTransferRegion,
    ExactOneGPUUsesBackendOwnedMappedAllocationWithoutExternalRegistration)
{
    const std::array devices{DeviceId::rocm(1)};
    auto region = engine_.allocateMappedHostRegion(1025u, devices);

    ASSERT_NE(region, nullptr);
    ASSERT_TRUE(region->isBound());
    EXPECT_GE(region->sizeBytes(), 1025u);
    EXPECT_EQ(rocm_->mapped_allocate_count, 1u);
    EXPECT_EQ(rocm_->mapped_allocation_ordinal, 1);
    EXPECT_EQ(rocm_->register_count, 0u);
    EXPECT_EQ(rocm_->alias_count, 0u);
    EXPECT_EQ(region->mutableHostData(), rocm_->mapped_allocation_host);
    EXPECT_EQ(
        region->deviceAlias(DeviceId::rocm(1)),
        rocm_->mapped_allocation_alias);
    EXPECT_EQ(
        *static_cast<const std::byte *>(region->mutableHostData()),
        std::byte{0});
    EXPECT_EQ(rocm_->getSyncCount(), 0u);
    EXPECT_EQ(rocm_->getStreamSyncCount(), 0u);

    void *const allocation = region->mutableHostData();
    region.reset();
    EXPECT_EQ(rocm_->mapped_free_count, 1u);
    EXPECT_EQ(rocm_->mapped_free_host, allocation);
    EXPECT_EQ(rocm_->mapped_free_ordinal, 1);
    EXPECT_EQ(rocm_->unregister_count, 0u);
}

TEST_F(
    Test__MappedHostTransferRegion,
    SameFamilyEndpointsUseOnePortableAllocationAndPerDeviceAliases)
{
    rocm_->portable_mapped_supported = true;
    const std::array devices{DeviceId::rocm(0), DeviceId::rocm(1)};

    auto region = engine_.allocateMappedHostRegion(4097u, devices);

    ASSERT_NE(region, nullptr);
    ASSERT_TRUE(region->isBound());
    EXPECT_EQ(rocm_->portable_allocate_count, 1u);
    EXPECT_EQ(rocm_->mapped_allocate_count, 1u);
    EXPECT_EQ(rocm_->register_count, 0u);
    EXPECT_EQ(rocm_->alias_count, 1u);
    EXPECT_EQ(region->mutableHostData(), rocm_->portable_allocation_host);
    EXPECT_EQ(
        region->deviceAlias(DeviceId::rocm(0)),
        rocm_->portable_allocation_alias);
    EXPECT_EQ(
        region->deviceAlias(DeviceId::rocm(1)),
        rocm_->aliasFor(rocm_->portable_allocation_host, 1));
    EXPECT_EQ(rocm_->getSyncCount(), 0u);
    EXPECT_EQ(rocm_->getStreamSyncCount(), 0u);

    region.reset();
    EXPECT_EQ(rocm_->mapped_free_count, 1u);
    EXPECT_EQ(rocm_->unregister_count, 0u);
}

TEST_F(
    Test__MappedHostTransferRegion,
    PooledMappedTransferSlicesUseOneNativeAllocationAndRetainItExactlyOnce)
{
    constexpr size_t kSliceBytes = 4097u;
    constexpr size_t kSliceCount = 7u;
    auto slices = engine_.allocateMappedHostTransferSlices(
        kSliceBytes, kSliceCount, DeviceId::rocm(1));

    ASSERT_EQ(slices.size(), kSliceCount);
    EXPECT_EQ(rocm_->mapped_allocate_count, 1u);
    EXPECT_EQ(rocm_->mapped_allocation_ordinal, 1);
    EXPECT_EQ(rocm_->register_count, 0u);
    std::vector<void *> host_addresses;
    host_addresses.reserve(kSliceCount);
    for (const auto &slice : slices)
    {
        ASSERT_NE(slice, nullptr);
        ASSERT_TRUE(slice->isBound());
        EXPECT_EQ(slice->sizeBytes(), kSliceBytes);
        ASSERT_EQ(slice->devices().size(), 1u);
        EXPECT_EQ(slice->devices().front(), DeviceId::rocm(1));
        EXPECT_TRUE(slice->hasDevice(DeviceId::rocm(1)));
        EXPECT_FALSE(slice->hasDevice(DeviceId::rocm(0)));
        host_addresses.push_back(slice->mutableHostData());
    }
    for (size_t lhs = 0u; lhs < host_addresses.size(); ++lhs)
    {
        for (size_t rhs = lhs + 1u; rhs < host_addresses.size(); ++rhs)
            EXPECT_NE(host_addresses[lhs], host_addresses[rhs]);
    }
    EXPECT_GE(rocm_->mapped_allocation_bytes, kSliceBytes * kSliceCount);
    EXPECT_EQ(rocm_->getSyncCount(), 0u);
    EXPECT_EQ(rocm_->getStreamSyncCount(), 0u);

    /* Every child owns the same hidden slab lifetime. Clearing all but one
     * child must not free it; the final child releases exactly one native
     * allocation and never enters the external-registration lifecycle. */
    auto final_owner = slices.back();
    slices.clear();
    EXPECT_EQ(rocm_->mapped_free_count, 0u);
    final_owner.reset();
    EXPECT_EQ(rocm_->mapped_free_count, 1u);
    EXPECT_EQ(rocm_->unregister_count, 0u);
}

TEST_F(
    Test__MappedHostTransferRegion,
    RegistersOncePerFamilyAndReleasesMappingOnlyAfterBothUnregister)
{
    auto lifetime = std::make_shared<LifetimeProbe>(&lifetime_released_);
    const std::array devices{
        DeviceId::rocm(1),
        DeviceId::cuda(1),
        DeviceId::cpu(),
        DeviceId::rocm(0),
        DeviceId::cuda(0),
    };

    auto region = engine_.registerExternalMappedHostRegion(
        pages_.data(), pages_.size(), devices, lifetime);

    ASSERT_TRUE(region->isBound());
    EXPECT_EQ(region->sizeBytes(), pages_.size());
    EXPECT_EQ(cuda_->register_count, 1u);
    EXPECT_EQ(rocm_->register_count, 1u);
    EXPECT_EQ(
        cuda_->registration_scope,
        MappedHostRegistrationScope::BackendPortable);
    EXPECT_EQ(
        rocm_->registration_scope,
        MappedHostRegistrationScope::BackendPortable);
    EXPECT_EQ(cuda_->alias_count, 2u);
    EXPECT_EQ(rocm_->alias_count, 2u);
    EXPECT_EQ(region->deviceAlias(DeviceId::cpu()), pages_.data());
    EXPECT_EQ(
        region->deviceAlias(DeviceId::cuda(1)),
        cuda_->aliasFor(pages_.data(), 1));
    EXPECT_EQ(
        region->deviceAlias(DeviceId::rocm(0)),
        rocm_->aliasFor(pages_.data(), 0));
    EXPECT_EQ(cuda_->getSyncCount(), 0u);
    EXPECT_EQ(cuda_->getStreamSyncCount(), 0u);
    EXPECT_EQ(rocm_->getSyncCount(), 0u);
    EXPECT_EQ(rocm_->getStreamSyncCount(), 0u);

    // Leave the region as the sole lifetime owner before teardown.
    lifetime.reset();
    EXPECT_FALSE(lifetime_released_);
    region.reset();

    EXPECT_EQ(cuda_->unregister_count, 1u);
    EXPECT_EQ(rocm_->unregister_count, 1u);
    EXPECT_TRUE(cuda_->unregister_saw_live_lifetime);
    EXPECT_TRUE(rocm_->unregister_saw_live_lifetime);
    EXPECT_TRUE(lifetime_released_);
}

TEST_F(
    Test__MappedHostTransferRegion,
    EitherBackendRoleUsesItsExactAliasStreamAndMonotonicValueWithoutSync)
{
    auto lifetime = std::make_shared<LifetimeProbe>(&lifetime_released_);
    const std::array devices{DeviceId::cuda(0), DeviceId::rocm(0)};
    auto region = engine_.registerExternalMappedHostRegion(
        pages_.data(), pages_.size(), devices, lifetime);

    ASSERT_EQ(cuda_->register_count, 1u);
    ASSERT_EQ(rocm_->register_count, 1u);
    EXPECT_EQ(
        cuda_->registration_scope,
        MappedHostRegistrationScope::DeviceLocal);
    EXPECT_EQ(
        rocm_->registration_scope,
        MappedHostRegistrationScope::DeviceLocal);

    constexpr size_t signal_offset = 128u;
    void *const cuda_stream = reinterpret_cast<void *>(0xCAFE0001u);
    void *const rocm_stream = reinterpret_cast<void *>(0xBEEF0002u);

    // CUDA may be the continuation and ROCm the follower...
    engine_.enqueueMappedTimelinePublish64(
        *region, signal_offset, 0x10001u, DeviceId::cuda(0), cuda_stream);
    engine_.enqueueMappedTimelineWait64(
        *region, signal_offset, 0x10001u, DeviceId::rocm(0), rocm_stream);
    // ...or the planner may reverse those semantic roles later.
    engine_.enqueueMappedTimelinePublish64(
        *region, signal_offset, 0x20002u, DeviceId::rocm(0), rocm_stream);
    engine_.enqueueMappedTimelineWait64(
        *region, signal_offset, 0x20002u, DeviceId::cuda(0), cuda_stream);

    ASSERT_EQ(cuda_->timeline_calls.size(), 2u);
    EXPECT_EQ(cuda_->timeline_calls[0].kind, TimelineCall::Kind::Publish);
    EXPECT_EQ(cuda_->timeline_calls[0].stream, cuda_stream);
    EXPECT_EQ(
        cuda_->timeline_calls[0].signal,
        static_cast<void *>(
            static_cast<std::byte *>(cuda_->aliasFor(pages_.data(), 0)) +
            signal_offset));
    EXPECT_EQ(cuda_->timeline_calls[0].value, 0x10001u);
    EXPECT_EQ(cuda_->timeline_calls[1].kind, TimelineCall::Kind::Wait);
    EXPECT_EQ(cuda_->timeline_calls[1].stream, cuda_stream);
    EXPECT_EQ(cuda_->timeline_calls[1].value, 0x20002u);

    ASSERT_EQ(rocm_->timeline_calls.size(), 2u);
    EXPECT_EQ(rocm_->timeline_calls[0].kind, TimelineCall::Kind::Wait);
    EXPECT_EQ(rocm_->timeline_calls[0].stream, rocm_stream);
    EXPECT_EQ(
        rocm_->timeline_calls[0].signal,
        static_cast<void *>(
            static_cast<std::byte *>(rocm_->aliasFor(pages_.data(), 0)) +
            signal_offset));
    EXPECT_EQ(rocm_->timeline_calls[0].value, 0x10001u);
    EXPECT_EQ(rocm_->timeline_calls[1].kind, TimelineCall::Kind::Publish);
    EXPECT_EQ(rocm_->timeline_calls[1].stream, rocm_stream);
    EXPECT_EQ(rocm_->timeline_calls[1].value, 0x20002u);

    EXPECT_EQ(cuda_->getSyncCount(), 0u);
    EXPECT_EQ(cuda_->getStreamSyncCount(), 0u);
    EXPECT_EQ(rocm_->getSyncCount(), 0u);
    EXPECT_EQ(rocm_->getStreamSyncCount(), 0u);
}

TEST_F(
    Test__MappedHostTransferRegion,
    KernelTimelineBindingsPreserveExactEndpointTypeAndDoNotEnqueueWork)
{
    auto lifetime = std::make_shared<LifetimeProbe>(&lifetime_released_);
    const std::array devices{DeviceId::cuda(0), DeviceId::rocm(0)};
    auto region = engine_.registerExternalMappedHostRegion(
        pages_.data(), pages_.size(), devices, lifetime);

    constexpr size_t wait_offset = 128u;
    constexpr size_t publication_offset = 192u;
    const auto wait = engine_.bindMappedTimelineKernelWait64(
        *region, wait_offset, 0x10001u, DeviceId::rocm(0));
    const auto publication = engine_.bindMappedTimelineKernelPublish64(
        *region, publication_offset, 0x20002u, DeviceId::cuda(0));

    ASSERT_TRUE(wait.valid());
    EXPECT_EQ(wait.device(), DeviceId::rocm(0));
    EXPECT_EQ(wait.value(), 0x10001u);
    EXPECT_EQ(
        wait.deviceSignal(),
        static_cast<const std::uint64_t *>(static_cast<void *>(
            static_cast<std::byte *>(rocm_->aliasFor(pages_.data(), 0)) +
            wait_offset)));
    ASSERT_TRUE(publication.valid());
    EXPECT_EQ(publication.device(), DeviceId::cuda(0));
    EXPECT_EQ(publication.value(), 0x20002u);
    EXPECT_EQ(
        publication.deviceSignal(),
        static_cast<std::uint64_t *>(static_cast<void *>(
            static_cast<std::byte *>(cuda_->aliasFor(pages_.data(), 0)) +
            publication_offset)));

    /* Binding is capture setup, not execution: packet kernels receive the
     * typed result later on their exact stream. No backend wait/publication or
     * synchronization is allowed at this boundary. */
    EXPECT_TRUE(cuda_->timeline_calls.empty());
    EXPECT_TRUE(rocm_->timeline_calls.empty());
    EXPECT_EQ(cuda_->getSyncCount(), 0u);
    EXPECT_EQ(cuda_->getStreamSyncCount(), 0u);
    EXPECT_EQ(rocm_->getSyncCount(), 0u);
    EXPECT_EQ(rocm_->getStreamSyncCount(), 0u);

    EXPECT_THROW(
        {
            [[maybe_unused]] const auto invalid_wait =
                engine_.bindMappedTimelineKernelWait64(
                    *region,
                    wait_offset + 1u,
                    1u,
                    DeviceId::cuda(0));
        },
        std::invalid_argument);
    EXPECT_THROW(
        {
            [[maybe_unused]] const auto invalid_publication =
                engine_.bindMappedTimelineKernelPublish64(
                    *region,
                    publication_offset,
                    1u,
                    DeviceId::cuda(1));
        },
        std::invalid_argument);
}

TEST_F(
    Test__MappedHostTransferRegion,
    ProgressKernelUsesExactMappedAliasBoundsDeviceAndStreamWithoutSync)
{
    auto lifetime = std::make_shared<LifetimeProbe>(&lifetime_released_);
    const std::array devices{DeviceId::cuda(0), DeviceId::rocm(0)};
    auto region = engine_.registerExternalMappedHostRegion(
        pages_.data(), pages_.size(), devices, lifetime);
    alignas(64) std::array<std::byte, 512> source{};
    void *const stream = reinterpret_cast<void *>(0xCAFE1234u);

    engine_.enqueuePersistentDeviceRegionToMappedHostByKernel(
        source.data(),
        source.size(),
        64u,
        *region,
        128u,
        256u,
        DeviceId::cuda(0),
        stream);

    ASSERT_EQ(cuda_->progress_calls.size(), 1u);
    const auto &call = cuda_->progress_calls.front();
    EXPECT_EQ(
        call.destination_alias,
        static_cast<void *>(
            static_cast<std::byte *>(cuda_->aliasFor(pages_.data(), 0)) +
            128u));
    EXPECT_EQ(call.source, source.data() + 64u);
    EXPECT_EQ(call.bytes, 256u);
    EXPECT_EQ(call.device_ordinal, 0);
    EXPECT_EQ(call.stream, stream);
    EXPECT_TRUE(rocm_->progress_calls.empty());
    EXPECT_EQ(cuda_->getSyncCount(), 0u);
    EXPECT_EQ(cuda_->getStreamSyncCount(), 0u);

    EXPECT_THROW(
        engine_.enqueuePersistentDeviceRegionToMappedHostByKernel(
            source.data(),
            source.size(),
            400u,
            *region,
            0u,
            256u,
            DeviceId::cuda(0),
            stream),
        std::out_of_range);
    EXPECT_THROW(
        engine_.enqueuePersistentDeviceRegionToMappedHostByKernel(
            source.data(),
            source.size(),
            0u,
            *region,
            900u,
            256u,
            DeviceId::cuda(0),
            stream),
        std::out_of_range);
    EXPECT_THROW(
        engine_.enqueuePersistentDeviceRegionToMappedHostByKernel(
            source.data(),
            source.size(),
            0u,
            *region,
            0u,
            256u,
            DeviceId::cuda(0),
            nullptr),
        std::invalid_argument);
    EXPECT_EQ(cuda_->progress_calls.size(), 1u);
}

/** @brief A raw/default stream cannot masquerade as a prepared maintenance lane. */
TEST_F(Test__MappedHostTransferRegion, BackgroundCopyRejectsUnpreparedLaneWithoutDeviceWork)
{
    auto lifetime = std::make_shared<LifetimeProbe>(&lifetime_released_);
    const std::array devices{DeviceId::cuda(0), DeviceId::rocm(0)};
    auto region = engine_.registerExternalMappedHostRegion(
        pages_.data(), pages_.size(), devices, lifetime);
    std::array<std::byte, 32> source{};
    const PersistentTransferExecutionLane missing;
    for (const auto direction : {MappedTransferDirection::DeviceToHost,
                                 MappedTransferDirection::HostToDevice})
        EXPECT_THROW(engine_.enqueueBackgroundMappedCopy(missing, direction,
            source.data(), source.size(), 0u, *region, 0u, source.size()),
            std::invalid_argument);
    EXPECT_TRUE(cuda_->progress_calls.empty());
    EXPECT_TRUE(rocm_->progress_calls.empty());
    EXPECT_EQ(cuda_->getStreamSyncCount(), 0u);
    EXPECT_EQ(rocm_->getStreamSyncCount(), 0u);
}

TEST_F(
    Test__MappedHostTransferRegion,
    RejectsDefaultStreamsUnalignedSignalsUndeclaredDevicesAndDuplicateEndpoints)
{
    auto lifetime = std::make_shared<LifetimeProbe>(&lifetime_released_);
    const std::array devices{DeviceId::cuda(0), DeviceId::rocm(0)};
    auto region = engine_.registerExternalMappedHostRegion(
        pages_.data(), pages_.size(), devices, lifetime);

    EXPECT_THROW(
        engine_.enqueueMappedTimelineWait64(
            *region, 64u, 1u, DeviceId::cuda(0), nullptr),
        std::invalid_argument);
    EXPECT_THROW(
        engine_.enqueueMappedTimelinePublish64(
            *region,
            65u,
            1u,
            DeviceId::rocm(0),
            reinterpret_cast<void *>(0x1234u)),
        std::invalid_argument);
    EXPECT_THROW(
        engine_.enqueueMappedTimelineWait64(
            *region,
            64u,
            1u,
            DeviceId::cuda(1),
            reinterpret_cast<void *>(0x1234u)),
        std::invalid_argument);

    const std::array duplicates{DeviceId::cuda(0), DeviceId::cuda(0)};
    EXPECT_THROW(
        {
            [[maybe_unused]] auto duplicate_region =
                engine_.registerExternalMappedHostRegion(
                    pages_.data(), pages_.size(), duplicates, lifetime);
        },
        std::invalid_argument);
    EXPECT_TRUE(cuda_->timeline_calls.empty());
    EXPECT_TRUE(rocm_->timeline_calls.empty());
}

TEST_F(
    Test__MappedHostTransferRegion,
    PartialCrossBackendRegistrationRollsBackBeforeLifetimeRelease)
{
    rocm_->registration_succeeds = false;
    auto lifetime = std::make_shared<LifetimeProbe>(&lifetime_released_);
    const std::array devices{DeviceId::cuda(0), DeviceId::rocm(0)};

    EXPECT_THROW(
        {
            [[maybe_unused]] auto failed_region =
                engine_.registerExternalMappedHostRegion(
                    pages_.data(), pages_.size(), devices, lifetime);
        },
        std::runtime_error);

    EXPECT_EQ(cuda_->register_count, 1u);
    EXPECT_EQ(cuda_->unregister_count, 1u);
    EXPECT_TRUE(cuda_->unregister_saw_live_lifetime);
    EXPECT_EQ(rocm_->register_count, 1u);
    EXPECT_EQ(rocm_->unregister_count, 0u);
    EXPECT_FALSE(lifetime_released_);
    lifetime.reset();
    EXPECT_TRUE(lifetime_released_);
}

TEST_F(
    Test__MappedHostTransferRegion,
    ArenaRetainsStableSlicesWhileNativeRegistrationsGrowLogarithmically)
{
    constexpr size_t kLogicalSliceCount = 640u;
    constexpr size_t kSliceBytes = 2u * sizeof(std::uint64_t);
    constexpr size_t kSliceAlignment = 64u;
    const std::array devices{DeviceId::cuda(0), DeviceId::rocm(0)};

    auto arena = engine_.createMappedHostArena(devices);
    ASSERT_NE(arena, nullptr);
    std::vector<std::shared_ptr<MappedHostTransferRegion>> slices;
    slices.reserve(kLogicalSliceCount);
    for (size_t index = 0u; index < kLogicalSliceCount; ++index)
    {
        auto slice = arena->allocate(kSliceBytes, kSliceAlignment);
        ASSERT_NE(slice, nullptr);
        ASSERT_TRUE(slice->isBound());
        EXPECT_EQ(slice->sizeBytes(), kSliceBytes);
        EXPECT_EQ(
            reinterpret_cast<std::uintptr_t>(slice->mutableHostData()) %
                kSliceAlignment,
            0u);
        EXPECT_EQ(
            reinterpret_cast<std::uintptr_t>(
                slice->deviceAlias(DeviceId::cuda(0))) %
                kSliceAlignment,
            0u);
        EXPECT_EQ(
            reinterpret_cast<std::uintptr_t>(
                slice->deviceAlias(DeviceId::rocm(0))) %
                kSliceAlignment,
            0u);
        *static_cast<std::uint64_t *>(slice->mutableHostData()) =
            static_cast<std::uint64_t>(index + 1u);
        slices.push_back(std::move(slice));
    }

    const auto snapshot = arena->snapshot();
    size_t logarithmic_registration_bound = 1u;
    for (size_t remaining = kLogicalSliceCount;
         remaining > 1u;
         remaining = (remaining + 1u) / 2u)
    {
        ++logarithmic_registration_bound;
    }
    EXPECT_EQ(snapshot.slice_count, kLogicalSliceCount);
    EXPECT_EQ(snapshot.allocated_bytes, kLogicalSliceCount * kSliceBytes);
    EXPECT_EQ(snapshot.backing_region_count, cuda_->register_count);
    EXPECT_EQ(snapshot.backing_region_count, rocm_->register_count);
    EXPECT_LE(snapshot.backing_region_count, logarithmic_registration_bound);
    EXPECT_EQ(
        *static_cast<const std::uint64_t *>(slices.front()->mutableHostData()),
        1u);
    EXPECT_EQ(
        *static_cast<const std::uint64_t *>(slices.back()->mutableHostData()),
        kLogicalSliceCount);
    EXPECT_EQ(cuda_->getSyncCount(), 0u);
    EXPECT_EQ(cuda_->getStreamSyncCount(), 0u);
    EXPECT_EQ(rocm_->getSyncCount(), 0u);
    EXPECT_EQ(rocm_->getStreamSyncCount(), 0u);

    /* Returned slices retain their parent registrations even after the bump
     * allocator owner is gone. Unregistration occurs exactly once per backing
     * region only after the final captured-address owner is released. */
    arena.reset();
    EXPECT_EQ(cuda_->unregister_count, 0u);
    EXPECT_EQ(rocm_->unregister_count, 0u);
    slices.clear();
    EXPECT_EQ(cuda_->unregister_count, snapshot.backing_region_count);
    EXPECT_EQ(rocm_->unregister_count, snapshot.backing_region_count);
}

/** @test A mapped declaration rejects absent/capacity admission before native allocation. */
TEST_F(Test__MappedHostTransferRegion, PublicationRootRejectsUnadmittedBackingBeforeNativeAllocation)
{
    const DeviceId host{DeviceType::CPU, 1};
    const CPUMappedPublicationRoot root(123, host, DeviceId::cuda(0));
    EXPECT_EQ(root.physicalBytes(), TransferEngine::mappedHostRegionAllocationBytes(123));
    EXPECT_EQ(root.owner(), PhysicalMemoryOwner::ActivationArena);
    EXPECT_THROW((void)CPUMappedPublicationRoot(1, DeviceId::cuda(0), DeviceId::cuda(0)), std::invalid_argument);
    EXPECT_THROW((void)CPUMappedPublicationRoot(1, host, DeviceId::cpu()), std::invalid_argument);
    EXPECT_THROW(engine_.allocateMappedHostRegion(root, {}), std::logic_error);
    PhysicalMemoryPlanBuilder plan;
    plan.add({0, host, root.physicalBytes(), root.physicalBytes()}, root.owner(), root.physicalBytes() - 1);
    const auto memory = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    EXPECT_THROW(engine_.allocateMappedHostRegion(root, memory), std::logic_error);
    EXPECT_EQ(cuda_->mapped_allocate_count, 0u);
    EXPECT_EQ(cuda_->register_count, 0u);
    for (const auto &line : memory->rankAttestation())
        EXPECT_EQ(line.materialized_new_bytes, 0u);
}

/** @test Alias ownership retains exactly one physical claim until native free completes. */
TEST_F(Test__MappedHostTransferRegion, PublicationRootClaimFollowsAliasAndNativeRetirement)
{
    const DeviceId host{DeviceType::CPU, 1};
    const CPUMappedPublicationRoot root(123, host, DeviceId::cuda(0));
    PhysicalMemoryPlanBuilder plan;
    plan.add({0, host, root.physicalBytes(), root.physicalBytes()}, root.owner(), root.physicalBytes());
    const auto memory = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    const auto live = [&]()
    {
        size_t bytes = 0;
        for (const auto &line : memory->rankAttestation())
            if (line.owner == root.owner()) bytes += line.materialized_new_bytes;
        return bytes;
    };
    cuda_->before_mapped_free = [&]() { EXPECT_EQ(live(), root.physicalBytes()); };
    for (int replay = 0; replay < 3; ++replay)
    {
        auto region = engine_.allocateMappedHostRegion(root, memory);
        auto alias = region;
        EXPECT_EQ(region->sizeBytes(), root.physicalBytes());
        EXPECT_TRUE(region->hasDevice(root.consumer()));
        EXPECT_EQ(live(), root.physicalBytes());
        region.reset();
        EXPECT_EQ(live(), root.physicalBytes());
        EXPECT_NE(alias->deviceAlias(root.consumer()), nullptr);
        alias.reset();
        EXPECT_EQ(live(), 0u);
        EXPECT_EQ(cuda_->mapped_free_count, static_cast<size_t>(replay + 1));
    }
    // A failed alias publication still frees native storage before retiring
    // its already-acquired physical claim; no partial region escapes setup.
    cuda_->force_null_mapped_alias = true;
    EXPECT_THROW(engine_.allocateMappedHostRegion(root, memory), std::runtime_error);
    EXPECT_EQ(live(), 0u);
    EXPECT_EQ(cuda_->mapped_allocate_count, 4u);
    EXPECT_EQ(cuda_->mapped_free_count, 4u);
}

/** @test The actual LocalReady owner retains one disjoint CPU staging lease through mapped aliases and failed setup. */
TEST_F(Test__MappedHostTransferRegion, LocalReadyClaimFollowsOriginalSourceAndAliasRetirement)
{
    class ReadyWorker final : public llaminar2::testing::MockWorkerGPUContext
    {
    public:
        ReadyWorker(int ordinal, std::shared_ptr<PreparedGPUWorkerStack>) : MockWorkerGPUContext(ordinal) {}
    };
    using Access = NativeContextPreparationReplayAccess;
    const auto device = DeviceId::cuda(0);
    Access::seed(device, [](auto stack) { return Access::construct<ReadyWorker>(std::move(stack), 0); });
    auto source = Access::source<ReadyWorker>(device);
    {
        const auto original = source->acquire(device);
        const auto physical = TransferEngine::mappedHostRegionAllocationBytes(sizeof(std::uint64_t));
        PhysicalMemoryPlanBuilder extra;
        extra.add({0, DeviceId::cpu(), 128u<<20, 128u<<20}, PhysicalMemoryOwner::ImmutableLookupStaging, physical);
        const auto binding = Access::admit(source, extra.build());
        const auto live = [&]() {
            std::size_t bytes = 0;
            for (const auto& line : source->memory()->rankAttestation())
                if (line.owner == PhysicalMemoryOwner::ImmutableLookupStaging) bytes += line.materialized_new_bytes;
            return bytes;
        };
        cuda_->before_mapped_free = [&]() { EXPECT_EQ(live(), physical); };
        for (int replay = 0; replay < 20; ++replay)
        {
            auto root = qwen4exp::PooledImmutableLocalHotReadyRoot::create({0, device}, source->memory(), engine_);
            const auto observation = root->retainedOwnerObservation();
            EXPECT_EQ(observation.authority().get(), source->memory().get());
            EXPECT_EQ(observation.allocator(), (PhysicalMemoryAllocatorIdentity{0, DeviceId::cpu()}));
            EXPECT_EQ(observation.tableStorageBytes(), 0u);
            EXPECT_EQ(observation.lookupStagingBytes(), physical);
            auto alias = root->mappedRegion();
            EXPECT_EQ(live(), physical);
            EXPECT_THROW(engine_.allocateMappedHostRegion(*root, source->memory()), std::logic_error);
            root.reset();
            EXPECT_EQ(live(), physical);
            alias.reset();
            EXPECT_EQ(live(), 0u);
        }
        {
            GraphCaptureGuard recording;
            EXPECT_THROW(qwen4exp::PooledImmutableLocalHotReadyRoot::create({0, device}, source->memory(), engine_), std::logic_error);
            EXPECT_EQ(cuda_->mapped_allocate_count, 20u);
        }
        EXPECT_THROW(qwen4exp::PooledImmutableLocalHotReadyRoot::create({1, device}, source->memory(), engine_), std::invalid_argument);
        EXPECT_THROW(qwen4exp::PooledImmutableLocalHotReadyRoot::create({0, DeviceId::cpu()}, source->memory(), engine_), std::invalid_argument);
        cuda_->force_null_mapped_alias = true;
        EXPECT_THROW(qwen4exp::PooledImmutableLocalHotReadyRoot::create({0, device}, source->memory(), engine_), std::runtime_error);
        EXPECT_EQ(live(), 0u);
        EXPECT_EQ(cuda_->mapped_allocate_count, 21u);
        EXPECT_EQ(cuda_->mapped_free_count, 21u);
        cuda_->before_mapped_free = {};
    }
    // The original source owns actual recorded context retirement; mapped roots
    // cannot extend or replace its worker generation or authority.
    auto retirement = GPUDeviceContextPool::instance().beginExclusiveGenerationRetirement(device);
    Access::physicalReset(retirement);
}


/** @test Monotonic slices remain byte-zero after earlier slices are dirty and backing growth occurs. */
TEST_F(Test__MappedHostTransferRegion, ArenaFreshSlicesStayZeroAfterDirtyNeighborsAndGrowth)
{
    cuda_->page_aligned_mapped_storage = rocm_->page_aligned_mapped_storage = true;
    cuda_->portable_mapped_supported = rocm_->portable_mapped_supported = true;
    for (const std::vector<DeviceId> devices : {
             std::vector{DeviceId::cuda(0)}, std::vector{DeviceId::rocm(0)},
             std::vector{DeviceId::cuda(0),DeviceId::cuda(1)},
             std::vector{DeviceId::rocm(0),DeviceId::rocm(1)},
             std::vector{DeviceId::cuda(0),DeviceId::rocm(0)}})
    {
        auto arena = engine_.createMappedHostArena(devices);
        std::vector<std::shared_ptr<MappedHostTransferRegion>> slices;
        // The final slice exceeds one whole host page, so the first backing
        // region (one whole page on every supported host) cannot hold it and
        // geometric growth is forced on every page size; smaller slices alone
        // fit inside one 64 KiB page and would not exercise growth there.
        const size_t page_straddling_bytes=2u*llaminar2::hostPageBytes()+1u;
        for (const size_t bytes : {size_t{17},size_t{8192},size_t{65},size_t{32768},size_t{513},page_straddling_bytes})
        {
            auto fresh = arena->allocate(bytes,64);
            const auto* begin = static_cast<const std::byte*>(fresh->mutableHostData());
            EXPECT_TRUE(std::all_of(begin,begin+bytes,[](std::byte b){return b==std::byte{};}));
            for (const auto& prior : slices)
            {
                const auto* p=static_cast<const std::byte*>(prior->mutableHostData());
                EXPECT_TRUE(std::all_of(p,p+prior->sizeBytes(),[](std::byte b){return b==std::byte{0x5c};}));
            }
            std::memset(fresh->mutableHostData(),0x5c,bytes);
            slices.push_back(std::move(fresh));
        }
        EXPECT_GT(arena->snapshot().backing_region_count,1u);
        auto retained=slices.front();slices.clear();arena.reset();
        const auto* p=static_cast<const std::byte*>(retained->mutableHostData());
        EXPECT_TRUE(std::all_of(p,p+retained->sizeBytes(),[](std::byte b){return b==std::byte{0x5c};}));
    }
}

/** @test Actual CPU/GPU-shaped ticket construction and publication reset retain fresh payload bytes. */
TEST_F(Test__MappedHostTransferRegion, MappedDispatchTicketFreshPayloadAndPublicationLifecycle)
{
    cuda_->page_aligned_mapped_storage = rocm_->page_aligned_mapped_storage = true;
    for (const auto device : {DeviceId::cpu(),DeviceId::cuda(0),DeviceId::rocm(0)})
    {
        std::shared_ptr<MappedHostTransferArena> arena;
        if(device.is_gpu())arena=engine_.createMappedHostArena(std::array{device});
        MoEOverlayDispatchTicketStorage storage;
        storage.bindFixedCapacity(3,17,2,64,device,7,arena);
        ASSERT_TRUE(storage.hasValidBoundIdentity());
        const auto& ticket=storage.ticket();
        for(const auto* data:{ticket.routing_indices_fp32,ticket.routing_weights_fp32})
            EXPECT_TRUE(std::all_of(data,data+34,[](float x){return x==0.f;}));
        for(const auto* data:{ticket.hidden_rows_fp32,ticket.return_rows_fp32})
            EXPECT_TRUE(std::all_of(data,data+17*64,[](float x){return x==0.f;}));
        EXPECT_EQ(ticket.header->residency_epoch,0u);
        EXPECT_EQ(ticket.header->return_logical_row_count,0);
        EXPECT_THROW(storage.bindFixedCapacity(3,17,2,64,device,7,arena),std::logic_error);
        ticket.hidden_rows_fp32[0]=19.f;ticket.return_rows_fp32[17*64-1]=23.f;
        if(device.is_gpu())
        {
            auto* spy=device.is_cuda()?cuda_.get():rocm_.get();
            // The fixture's resolver owns these API-double pages; the real
            // singleton TransferEngine must not silently adopt that backend.
            // Positive native publication belongs to the existing GPU fixture.
            std::string error;
            EXPECT_FALSE(storage.enqueueCapturedPublication(reinterpret_cast<void*>(0x12340),&error));
            EXPECT_NE(error.find("mapped 64-bit timeline publication"),std::string::npos);
            EXPECT_TRUE(spy->timeline_calls.empty());
            for(unsigned repeat=0;repeat<20;++repeat)
            {
                ASSERT_TRUE(storage.armCapturedPublication());
                EXPECT_TRUE(storage.hasValidBoundIdentity());
                EXPECT_EQ(ticket.hidden_rows_fp32[0],19.f);
                EXPECT_EQ(ticket.return_rows_fp32[17*64-1],23.f);
            }
            EXPECT_EQ(spy->getSyncCount(),0u);EXPECT_EQ(spy->getStreamSyncCount(),0u);
        }
        else EXPECT_TRUE(storage.armCapturedPublication());
    }
}

namespace {
/** @brief Restore fixture-owned page access before its original mapped owner can be released. */
class ReadOnlyFixturePages final
{
public:
    /**
     * @brief Protect only an authenticated complete interior page range.
     * @param address Page-aligned address in a live dedicated backend-spy allocation.
     * @param bytes Positive page-multiple length wholly contained in that allocation.
     */
    ReadOnlyFixturePages(void* address,size_t bytes):address_(address),bytes_(bytes)
    {if(::mprotect(address_,bytes_,PROT_READ)!=0)throw std::runtime_error("Fixture payload read-only protection failed");}
    /** @brief Always restore write permission before arena/backend destruction, including test failure. */
    ~ReadOnlyFixturePages()
    {if(::mprotect(address_,bytes_,PROT_READ|PROT_WRITE)!=0)std::terminate();}
    ReadOnlyFixturePages(const ReadOnlyFixturePages&)=delete;
    ReadOnlyFixturePages& operator=(const ReadOnlyFixturePages&)=delete;
private:
    void* address_;size_t bytes_;
};
}
void Test__MappedHostTransferRegion::proveFreshTicketDoesNotRetouchPayload(DeviceId device)
{
    auto* spy=device.is_cuda()?cuda_.get():rocm_.get();spy->page_aligned_mapped_storage=true;
    const auto page=llaminar2::hostPageBytes();ASSERT_GT(page,0u);
    auto arena=engine_.createMappedHostArena(std::array{device});
    auto first=arena->allocate(8*page,1);auto second=arena->allocate(8*page,1);
    std::memset(first->mutableHostData(),0x4b,first->sizeBytes());
    std::memset(second->mutableHostData(),0x4b,second->sizeBytes());
    auto anchor=arena->allocate(page,1);ASSERT_EQ(arena->snapshot().backing_region_count,3u);
    auto* expected=static_cast<std::byte*>(anchor->mutableHostData())+page;
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(expected)%64u,0u);
    auto* protectedBegin=expected+2*page;const auto protectedBytes=2*page;
    ASSERT_EQ(reinterpret_cast<std::uintptr_t>(protectedBegin)%page,0u);
    ASSERT_TRUE(spy->ownsPages(protectedBegin,protectedBytes));
    ReadOnlyFixturePages protection(protectedBegin,protectedBytes);
    MoEOverlayDispatchTicketStorage storage;
    // The protected two-page interior must lie inside the ticket payload on
    // every host page size, and the publication word allocated after the
    // payload must stay outside it, so the row capacity is scaled from the
    // host base page using this test's own typed plane arithmetic — per row
    // two route planes of top_k x sizeof(float) and two hidden/return
    // planes of d_model x sizeof(float), plus the 64-byte header the
    // production header struct occupies — with no layout constant copied
    // from production internals. Rows are then chosen so the payload end
    // strictly passes four whole pages; the publication word allocated
    // after the payload therefore lands beyond the protected window on
    // every supported page size. The literal 64-row capacity only
    // satisfied both on 4 KiB hosts.
    const int top_k=2,d_model=64;
    const std::size_t per_row_bytes=
        2u*static_cast<std::size_t>(top_k)*sizeof(float)+
        2u*static_cast<std::size_t>(d_model)*sizeof(float);
    const std::size_t ticket_header_bytes=64u;
    const std::size_t page_scaled_rows=
        4u*page/per_row_bytes+1u;
    // The literal old second full memset faults on these already-zero interior
    // pages. Header and publication stores are outside the protected payload.
    storage.bindFixedCapacity(2,static_cast<int>(page_scaled_rows),top_k,d_model,device,9,arena);
    // Diagnostic geometry assertions: if the production layout ever changes,
    // these fail with the actual addresses instead of silently moving the
    // mprotect scope and voiding the retouching proof.
    const auto payload_begin=reinterpret_cast<std::uintptr_t>(storage.ticket().header);
    const auto payload_end=payload_begin+storage.allocationBytes();
    const auto protected_begin=reinterpret_cast<std::uintptr_t>(protectedBegin);
    const auto protected_end=protected_begin+protectedBytes;
    ASSERT_EQ(payload_begin,reinterpret_cast<std::uintptr_t>(expected));
    ASSERT_GE(payload_end,protected_end);
    ASSERT_GE(payload_begin, reinterpret_cast<std::uintptr_t>(anchor->mutableHostData()));
    ASSERT_EQ(payload_begin%64u,0u);
    const auto publication_begin=reinterpret_cast<std::uintptr_t>(storage.publicationTimelineAddress());
    ASSERT_NE(publication_begin,0u);
    ASSERT_GE(publication_begin,payload_end);
    ASSERT_EQ(publication_begin%64u,0u);
    ASSERT_GT(storage.allocationBytes(),4*page);
    EXPECT_TRUE(storage.hasValidBoundIdentity());
    EXPECT_TRUE(std::all_of(protectedBegin,protectedBegin+protectedBytes,[](std::byte b){return b==std::byte{};}));
    EXPECT_EQ(*static_cast<const std::byte*>(first->mutableHostData()),std::byte{0x4b});
    EXPECT_EQ(*static_cast<const std::byte*>(second->mutableHostData()),std::byte{0x4b});
    EXPECT_EQ(arena->snapshot().backing_region_count,3u);
}
/** @test CUDA-shaped actual binder does not rewrite the fresh GPU mapped payload. */
TEST_F(Test__MappedHostTransferRegion, CUDAMappedDispatchTicketDoesNotRetouchFreshPayloadPages)
{proveFreshTicketDoesNotRetouchPayload(DeviceId::cuda(0));}
/** @test ROCm-shaped actual binder has identical fresh-zero and publication ownership. */
TEST_F(Test__MappedHostTransferRegion, ROCmMappedDispatchTicketDoesNotRetouchFreshPayloadPages)
{proveFreshTicketDoesNotRetouchPayload(DeviceId::rocm(0));}

/** @test Real declaration-only tickets leave no orphan arena slots before physical capture setup. */
TEST_F(Test__MappedHostTransferRegion, WorkspaceTicketDeclarationDoesNotRetainNativeBacking)
{
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        SCOPED_TRACE(device.toString());
        auto arena = engine_.createMappedHostArena(std::array{device});
        const auto before = arena->snapshot();
        FP32Tensor hidden({17,64}), ids({17,2}), weights({17,2});
        const auto paramsFor = [&](std::shared_ptr<MoEOverlayDispatchTicketStorage> storage)
        {
            MoEOverlayTicketPublishStage::Params params;
            params.device_id=device; params.layer_idx=3; params.bucket_rows=17;
            params.top_k=2; params.d_model=64; params.hidden=&hidden;
            params.routing_indices=&ids; params.routing_weights=&weights;
            params.ticket_storage=std::move(storage);
            return params;
        };
        StageBufferRequirements expected;
        std::size_t declared_bytes=0;
        {
            auto declaration = std::make_shared<MoEOverlayDispatchTicketStorage>();
            declaration->bindForGraphConstruction(ForwardGraphSubmissionIntent::WorkspaceDeclaration,
                3,17,2,64,device,7,arena);
            EXPECT_EQ(arena->snapshot().slice_count,before.slice_count)
                << "Workspace declaration must not orphan actual mapped ticket slices";
            EXPECT_EQ(arena->snapshot().backing_region_count,before.backing_region_count)
                << "Workspace declaration must not allocate native mapped backing";
            ASSERT_TRUE(declaration->isWorkspaceDeclaration());
            ASSERT_TRUE(declaration->hasValidConstructionIdentity());
            EXPECT_FALSE(declaration->isBound());
            EXPECT_FALSE(declaration->hasValidBoundIdentity());
            EXPECT_FALSE(declaration->hasCapturedPublicationContract());
            EXPECT_FALSE(declaration->armCapturedPublication());
            EXPECT_THROW((void)declaration->ticket(),std::logic_error);
            declared_bytes=declaration->allocationBytes();
            auto stage=std::make_unique<MoEOverlayTicketPublishStage>(paramsFor(declaration));
            expected=stage->getBufferRequirements();
            EXPECT_FALSE(stage->isGraphCapturable());
            ComputeGraph graph;graph.addNode("original.ticket.publish",std::move(stage),device);
            graph.markWorkspaceDeclaration();
            DeviceGraphExecutor executor;
            EXPECT_THROW(executor.execute(graph,nullptr),std::invalid_argument);
            EXPECT_THROW(executor.captureRetainedGraphFragment(graph,nullptr,nullptr),std::invalid_argument);
            EXPECT_THROW(declaration->bindFixedCapacity(3,17,2,64,device,7,arena),std::logic_error);
        }
        // The declaration graph has gone away. Its persistent arena must still
        // have exactly its ORIGINAL empty state, not abandoned bump positions.
        const auto after=arena->snapshot();
        EXPECT_EQ(after.committed_bytes,before.committed_bytes);
        EXPECT_EQ(after.allocated_bytes,before.allocated_bytes);
        EXPECT_EQ(after.alignment_padding_bytes,before.alignment_padding_bytes);
        EXPECT_EQ(after.backing_region_count,before.backing_region_count);
        EXPECT_EQ(after.slice_count,before.slice_count);
        auto actual=std::make_shared<MoEOverlayDispatchTicketStorage>();
        actual->bindForGraphConstruction(ForwardGraphSubmissionIntent::MaterializeExecutableWithoutLaunch,
            3,17,2,64,device,7,arena);
        ASSERT_TRUE(actual->hasValidBoundIdentity());
        EXPECT_EQ(actual->allocationBytes(),declared_bytes);
        MoEOverlayTicketPublishStage materialized(paramsFor(actual));
        const auto requirements=materialized.getBufferRequirements();
        ASSERT_EQ(expected.buffers.size(),requirements.buffers.size());
        for(std::size_t i=0;i<expected.buffers.size();++i)
        {
            EXPECT_EQ(expected.buffers[i].name,requirements.buffers[i].name);
            EXPECT_EQ(expected.buffers[i].shape,requirements.buffers[i].shape);
            EXPECT_EQ(expected.buffers[i].tensor_type,requirements.buffers[i].tensor_type);
            EXPECT_EQ(expected.buffers[i].sizeBytes(),requirements.buffers[i].sizeBytes());
        }
        EXPECT_EQ(arena->snapshot().slice_count,2u);
        actual->ticket().hidden_rows_fp32[0]=19.f;
        for(unsigned reset=0;reset<20;++reset)
        {
            ASSERT_TRUE(actual->armCapturedPublication());
            EXPECT_EQ(actual->ticket().hidden_rows_fp32[0],19.f);
            EXPECT_EQ(arena->snapshot().slice_count,2u);
        }
    }
}

/** @test Canonical metadata declarations borrow the same contribution bank without native metadata slots. */
TEST_F(Test__MappedHostTransferRegion, WorkspaceCanonicalTicketDeclarationRetainsOnlyOriginalGeometry)
{
    for(const auto device:{DeviceId::cuda(0),DeviceId::rocm(0)})
    {
        auto arena=engine_.createMappedHostArena(std::array{device});
        auto contribution=engine_.allocateMappedHostRegion(34u*64u*sizeof(float),std::array{device});
        const auto before=arena->snapshot();
        MoEOverlayCanonicalRouteReturnTicketStorage declaration;
        declaration.bindForGraphConstruction(ForwardGraphSubmissionIntent::WorkspaceDeclaration,
            3,34,64,device,7,contribution,arena);
        ASSERT_TRUE(declaration.isWorkspaceDeclaration());
        ASSERT_TRUE(declaration.hasValidConstructionIdentity());
        EXPECT_FALSE(declaration.hasValidBoundIdentity());
        EXPECT_EQ(declaration.routeCapacity(),34u);
        EXPECT_EQ(declaration.layerIndex(),3);
        EXPECT_EQ(declaration.contributionRowsHost(),contribution->mutableHostData());
        EXPECT_FALSE(static_cast<bool>(declaration.arm(1)));
        EXPECT_FALSE(declaration.publishAbort());
        EXPECT_EQ(declaration.controlDeviceAlias(),nullptr);
        EXPECT_THROW(declaration.bindFixedCapacity(3,34,64,device,7,contribution,arena),std::logic_error);
        EXPECT_EQ(arena->snapshot().committed_bytes,before.committed_bytes);
        EXPECT_EQ(arena->snapshot().slice_count,before.slice_count);
        MoEOverlayCanonicalRouteReturnTicketStorage actual;
        actual.bindForGraphConstruction(ForwardGraphSubmissionIntent::Execute,
            3,34,64,device,7,contribution,arena);
        ASSERT_TRUE(actual.hasValidBoundIdentity());
        EXPECT_EQ(actual.routeCapacity(),declaration.routeCapacity());
        EXPECT_EQ(actual.contributionRowsHost(),declaration.contributionRowsHost());
        EXPECT_EQ(arena->snapshot().slice_count,1u);
    }
    MoEOverlayDispatchTicketStorage arbitrary;
    EXPECT_FALSE(arbitrary.hasValidConstructionIdentity());
    EXPECT_THROW(arbitrary.bindForGraphConstruction(static_cast<ForwardGraphSubmissionIntent>(255),
        0,1,1,1,DeviceId::cpu(),1),std::invalid_argument);
    MoEOverlayDispatchTicketStorage cpu;
    cpu.bindForGraphConstruction(ForwardGraphSubmissionIntent::WorkspaceDeclaration,
        0,1,1,1,DeviceId::cpu(),1);
    EXPECT_FALSE(cpu.armCapturedPublication());
    EXPECT_FALSE(cpu.enqueueCapturedPayload({},reinterpret_cast<void*>(0x12340)));
    EXPECT_FALSE(cpu.enqueueCapturedPublication(reinterpret_cast<void*>(0x12340)));
    EXPECT_FALSE(cpu.awaitCapturedPublication());
    EXPECT_THROW((void)cpu.ticket(),std::logic_error);
}

/** @test Exact admitted arena sequence, backing geometry and last-alias lifetime share one issuer. */
TEST_F(Test__MappedHostTransferRegion, AdmittedArenaOriginalSequenceAndAliasRetirement)
{
    for(const auto device:{DeviceId::cuda(0),DeviceId::rocm(0)}) {
        auto* backend=device.is_cuda()?cuda_.get():rocm_.get();
        backend->page_aligned_mapped_storage=true;
        const auto page=TransferEngine::mappedHostRegionAllocationBytes(1);
        const std::array requests{MappedHostTransferArena::AllocationRequest{13,64},
            MappedHostTransferArena::AllocationRequest{page+1,64},
            MappedHostTransferArena::AllocationRequest{17,64}};
        const auto bytes=MappedHostTransferArena::backingBytes(requests);
        PhysicalMemoryPlanBuilder plan;
        plan.add({0,DeviceId::cpu(),bytes,bytes},PhysicalMemoryOwner::ActivationTransportStaging,bytes);
        plan.add({0,device,bytes,bytes},PhysicalMemoryOwner::ActivationArena,0u);
        const auto memory=std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()),0);
        auto arena=engine_.createMappedHostArena(std::array{device},memory,requests);
        EXPECT_THROW(arena->requireDeclarationConsumed(),std::logic_error);
        EXPECT_THROW(arena->allocate(14,64),std::logic_error);
        std::vector<std::shared_ptr<MappedHostTransferRegion>> slices;
        for(const auto request:requests)slices.push_back(arena->allocate(request.bytes,request.alignment));
        EXPECT_NO_THROW(arena->requireDeclarationConsumed());
        EXPECT_EQ(arena->snapshot().committed_bytes,bytes);
        EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(),PhysicalMemoryOwner::ActivationTransportStaging,
            PhysicalMemoryMaterializationKind::NewAllocation),bytes);
        EXPECT_THROW(arena->allocate(1,64),std::logic_error);
        arena.reset();
        EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(),PhysicalMemoryOwner::ActivationTransportStaging,
            PhysicalMemoryMaterializationKind::NewAllocation),bytes);
        slices.clear();
        EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(),PhysicalMemoryOwner::ActivationTransportStaging,
            PhysicalMemoryMaterializationKind::NewAllocation),0u);
        backend->force_null_mapped_alias=true;
        auto failed=engine_.createMappedHostArena(std::array{device},memory,requests);
        EXPECT_THROW(failed->allocate(requests[0].bytes,requests[0].alignment),std::runtime_error);
        EXPECT_THROW(failed->requireDeclarationConsumed(),std::logic_error);
        EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(),PhysicalMemoryOwner::ActivationTransportStaging,
            PhysicalMemoryMaterializationKind::NewAllocation),0u);
        backend->force_null_mapped_alias=false;
        EXPECT_NO_THROW(failed->allocate(requests[0].bytes,requests[0].alignment));
        EXPECT_THROW(failed->requireDeclarationConsumed(),std::logic_error); // overdeclared construction
        failed.reset();
        EXPECT_EQ(memory->claimedBytes(DeviceId::cpu(),PhysicalMemoryOwner::ActivationTransportStaging,
            PhysicalMemoryMaterializationKind::NewAllocation),0u);
    }
    EXPECT_THROW(MappedHostTransferArena::backingBytes({}),std::invalid_argument);
    const std::array invalid{MappedHostTransferArena::AllocationRequest{1,3}};
    EXPECT_THROW(MappedHostTransferArena::backingBytes(invalid),std::invalid_argument);
}
