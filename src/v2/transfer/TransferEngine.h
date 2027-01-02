/**
 * @file TransferEngine.h
 * @brief Public tensor movement, coherence, and event-publication authority.
 *
 * Production tensor callers use TransferEngine instead of invoking backend
 * copy operations or mutating coherence directly. The interface separates
 * placement-time movement from execution-time residency checks and requires
 * exact producer/consumer streams for every asynchronous GPU boundary.
 */

#pragma once
#include "memory/CPUMappedPublicationRoot.h"

#include "MappedTransferProgressABI.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "CapturedTransferEndpointScheduling.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "backends/DeviceId.h"
#include "backends/IBackend.h"
#include "tensors/CoherenceState.h"
#include "tensors/TensorType.h"
#include "transfer/TransferMethod.h"

// Forward declarations
namespace llaminar2
{
    class PreparedGPUContextUsePermit;
    class PlanningHostDeviceMeasurement;
    class IWorkerGPUContext;
    namespace test { struct ComponentTransferExecutionPoolFixtureAccess; }
    namespace qwen4exp { class PooledImmutableLocalHotReadyRoot; }
    class TransferEngine;
    class PhysicalMemoryAuthority;
    class PhysicalMemoryAllocationLease;
    class ReleasedWeightLoadStaging;
    class ImmutableNativeDeviceUpload;
    class ImmutableNativeUploadStaging;
    class PreparedDevicePeerCopy;
    class ExplicitGPUStream;
    class ImmutableNativeDeviceRegion;
    class ImmutableNativeDeviceRead;

    /**
     * @brief Stable storage binding for a device-to-mapped-host copy in a native graph.
     *
     * The enclosing graph retains the original owners and orders the producer,
     * live-work condition, and completion. This value describes only the bytes
     * in the positive branch and grants no authority to read them eagerly.
     */
    class DeviceToMappedHostCopy final
    {
    public:
        /** @return Exact device owning the source and mapped registration. */
        [[nodiscard]] DeviceId device() const noexcept { return device_; }
        /** @return Original GPU address of the first transferred byte. */
        [[nodiscard]] const void* source() const noexcept { return source_; }
        /** @return Original pinned host address of the first transferred byte. */
        [[nodiscard]] void* destination() const noexcept { return destination_; }
        /** @return Exact device alias of the same registered destination. */
        [[nodiscard]] const void* mappedAlias() const noexcept { return mapped_alias_; }
        /** @return Exact positive copy size in the active branch. */
        [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

    private:
        friend class TransferEngine;
        /** @brief Bind both views of the original mapped destination and the exact source extent. */
        DeviceToMappedHostCopy(DeviceId device, const void* source, void* destination,
            const void* mapped_alias, std::size_t bytes)
            : device_(device), source_(source), destination_(destination), mapped_alias_(mapped_alias), bytes_(bytes) {}

        DeviceId device_;
        const void* source_;
        void* destination_;
        const void* mapped_alias_;
        std::size_t bytes_;
    };

    class CapturedTransferChannel;
    class CapturedTransferRankPlan;
    class CapturedTransferRankSession;
    class PipelineActivationFanout;
    struct PipelineActivationFanoutValidation;
    class IMPIContext;
    struct RankInventory;
    struct CapturedTransferInvocation;
    enum class CapturedTransferInvocationRetirement;
    class CapturedTransferReceiveCompletion;
    class CapturedTransferBinding;
    struct CapturedTransferChannelBatchEntry;
    class WorkspaceBufferLease;
    class GPUCaptureDependencyRoster;
    struct CapturedTransferMessage;
    enum class CapturedTransferEndpoint : std::uint32_t;

    /**
     * @brief Ownership boundary certified by a device-memory reclaim request.
     *
     * RetiredExecutionTopology keeps model weights resident while releasing
     * graph/arena/runtime caches. ExclusiveModelRetirement additionally proves
     * that the caller dropped the final model allocation owners by comparing
     * the exact canonical allocator ledger before release with the empty
     * ledger required immediately before native runtime reset.
     */
    enum class DeviceMemoryReclamationIntent : std::uint8_t
    {
        RetiredExecutionTopology,
        ExclusiveModelRetirement,
        ExclusiveNativeContextRetirement,
    };

    /** @return Stable diagnostic spelling for a reclamation intent. */
    [[nodiscard]] const char *to_string(
        DeviceMemoryReclamationIntent intent) noexcept;

    /**
     * @brief Exact model-lifetime allocation BOM for one physical GPU.
     *
     * These are allocations whose owners survive ordinary graph teardown and
     * are released only when the final reusable model contract is destroyed.
     * Admission publishes this value; allocator telemetry and a generic safety
     * reserve are deliberately not authorities for it.
     */
    struct ModelDeviceMemoryRetention
    {
        DeviceId device = DeviceId::invalid(); ///< Exact physical endpoint.
        /** Model-owned prepared weights; zero for a workspace-only owner. */
        size_t prepared_weight_bytes = 0u;
        /** Sealed workspace backing; zero for a weights-only participant. */
        size_t reusable_workspace_bytes = 0u;
        /** Source-native immutable row bank; zero for host-storage/no-PLE owners. */
        size_t immutable_table_bytes = 0u;
        /** Model-owned adaptive frame/protocol roots; distinct ImmutableLookupStaging leases. */
        size_t immutable_lookup_staging_bytes = 0u;

        /**
         * @return Checked total bytes owned across the four disjoint classes.
         * @throws std::overflow_error when the BOM cannot be represented.
         */
        [[nodiscard]] size_t totalBytes() const;

        /**
         * @return Whether this names one GPU and a positive representable BOM.
         * Any disjoint allocation class may be zero; their sum may not be.
         */
        [[nodiscard]] bool valid() const noexcept;

        friend bool operator==(
            const ModelDeviceMemoryRetention &,
            const ModelDeviceMemoryRetention &) = default;
    };

    class GPUContextProvenance;

    /**
     * @brief Move-only proof that an exclusive model retirement has begun.
     *
     * TransferEngine captures the canonical backend allocation count and exact
     * byte sum while the final model owner is still live. Driver-visible free
     * memory is captured alongside it only for diagnostics because fresh
     * runtime metadata makes that value unsuitable as byte-exact authority.
     * The owner must then be destroyed before the ticket is consumed by
     * `completeExclusiveModelRetirement()`. Keeping construction private
     * prevents callers from inventing a baseline after allocations disappear.
     * The explicit native-context entry point uses this same reset transaction
     * with a certified empty tensor ledger and a distinct diagnostic intent.
     */
    class ExclusiveModelRetirementTicket final
    {
    public:
        ExclusiveModelRetirementTicket(const ExclusiveModelRetirementTicket &) = delete;
        ExclusiveModelRetirementTicket &operator=(const ExclusiveModelRetirementTicket &) = delete;

        /** @brief Transfer the one pending completion obligation. */
        ExclusiveModelRetirementTicket(
            ExclusiveModelRetirementTicket &&other) noexcept
            : retention_(other.retention_),
              intent_(other.intent_),
              expected_context_generation_(other.expected_context_generation_),
              driver_free_bytes_before_owner_release_(
                  other.driver_free_bytes_before_owner_release_),
              canonical_allocations_before_owner_release_(
                  other.canonical_allocations_before_owner_release_),
              canonical_allocation_bytes_before_owner_release_(
                  other.canonical_allocation_bytes_before_owner_release_),
              valid_(std::exchange(other.valid_, false))
        {
        }

        /* A pending proof cannot be overwritten by move-assignment. */
        ExclusiveModelRetirementTicket &operator=(
            ExclusiveModelRetirementTicket &&) = delete;

        /** @return Exact GPU whose final model owner must be destroyed. */
        [[nodiscard]] DeviceId device() const noexcept
        {
            return retention_.device;
        }

        /** @return Exact admitted bytes that completion must make free. */
        [[nodiscard]] size_t expectedRetiredBytes() const
        {
            return retention_.totalBytes();
        }

        /** @return Driver-visible free bytes observed before owner release. */
        [[nodiscard]] size_t driverFreeBytesBeforeOwnerRelease() const noexcept
        {
            return driver_free_bytes_before_owner_release_;
        }

        /** @return Canonical allocation owners observed before model release. */
        [[nodiscard]] size_t
        canonicalAllocationsBeforeOwnerRelease() const noexcept
        {
            return canonical_allocations_before_owner_release_;
        }

        /** @return Exact canonical allocation bytes before model release. */
        [[nodiscard]] size_t
        canonicalAllocationBytesBeforeOwnerRelease() const noexcept
        {
            return canonical_allocation_bytes_before_owner_release_;
        }

        /** @return Whether the ticket still names a pending completion. */
        [[nodiscard]] bool valid() const noexcept { return valid_; }

    private:
        friend class TransferEngine;

        /** @brief Construct only from a live backend observation. */
        ExclusiveModelRetirementTicket(
            ModelDeviceMemoryRetention retention,
            DeviceMemoryReclamationIntent intent,
            size_t driver_free_bytes_before_owner_release,
            size_t canonical_allocations_before_owner_release,
            size_t canonical_allocation_bytes_before_owner_release) noexcept
            : retention_(std::move(retention)),
              intent_(intent),
              driver_free_bytes_before_owner_release_(
                  driver_free_bytes_before_owner_release),
              canonical_allocations_before_owner_release_(
                  canonical_allocations_before_owner_release),
              canonical_allocation_bytes_before_owner_release_(
                  canonical_allocation_bytes_before_owner_release),
              valid_(true)
        {
        }

        ModelDeviceMemoryRetention retention_; ///< Exact admission-owned BOM.
        DeviceMemoryReclamationIntent intent_; ///< Positive model BOM or proven empty native context.
        std::uint64_t expected_context_generation_ = 0u; ///< Exact live worker, when provenance was supplied.
        size_t driver_free_bytes_before_owner_release_ = 0u; ///< Diagnostic.
        size_t canonical_allocations_before_owner_release_ = 0u; ///< Owners.
        size_t canonical_allocation_bytes_before_owner_release_ = 0u; ///< Bytes.
        bool valid_ = false; ///< False after move or completion.
    };

    /**
     * @brief Typed request for scoped CUDA/HIP cache reclamation.
     *
     * Factory construction makes a CPU endpoint or invalid device
     * unrepresentable. This request never resets a runtime generation or
     * claims model ownership; exclusive model retirement uses the distinct
     * move-only ticket above so the two lifecycles cannot be confused.
     */
    class DeviceMemoryReclamationRequest final
    {
    public:
        /** @return A request made after all execution-only owners retire. */
        [[nodiscard]] static DeviceMemoryReclamationRequest
        retiredExecutionTopology(DeviceId device);

        /** @return Exact target GPU. */
        [[nodiscard]] DeviceId device() const noexcept { return device_; }

        /** @return Scoped cache-reclamation ownership boundary. */
        [[nodiscard]] DeviceMemoryReclamationIntent intent() const noexcept
        {
            return DeviceMemoryReclamationIntent::RetiredExecutionTopology;
        }

    private:
        /** @brief Construct only through the validating named factories. */
        explicit DeviceMemoryReclamationRequest(DeviceId device) noexcept
            : device_(device)
        {
        }

        DeviceId device_; ///< Exact cache/model allocation endpoint.
    };

    /**
     * @brief Immutable proof emitted after scoped CUDA/HIP cache reclamation.
     *
     * A receipt is returned only when every required backend operation
     * succeeds. Exclusive model retirement additionally carries the canonical
     * allocator release and native runtime-generation reset proofs. Driver
     * pre-reset free-memory and runtime cache observations remain diagnostics;
     * they are deliberately not used as byte-exact ownership authority. An
     * exclusive reset leaves its successor runtime quiescent, so no post-reset
     * memory query is made until the next model legitimately activates it.
     */
    struct DeviceMemoryReclamationReceipt
    {
        DeviceId device = DeviceId::invalid(); ///< Exact reclaimed endpoint.
        DeviceMemoryReclamationIntent intent =
            DeviceMemoryReclamationIntent::RetiredExecutionTopology;
        size_t expected_retired_bytes = 0u; ///< Exact admitted allocation BOM.
        size_t driver_free_bytes_before_owner_release = 0u; ///< Diagnostic.
        size_t canonical_allocations_before_owner_release = 0u; ///< Owners before.
        size_t canonical_allocation_bytes_before_owner_release = 0u; ///< Bytes before.
        size_t canonical_allocations_before_runtime_reset = 0u; ///< Owners after.
        size_t canonical_allocation_bytes_before_runtime_reset = 0u; ///< Bytes after.
        size_t driver_free_bytes_before = 0u; ///< Driver free bytes before trim.
        size_t driver_free_bytes_after = 0u; ///< Driver free bytes after trim.
        size_t graph_used_bytes_before = 0u; ///< Live graph allocation bytes.
        size_t graph_used_bytes_after = 0u; ///< Live graph bytes after trim.
        size_t graph_reserved_bytes_before = 0u; ///< Graph backing before trim.
        size_t graph_reserved_bytes_after = 0u; ///< Graph backing after trim.
        size_t async_pool_used_bytes_before = 0u; ///< Live pool bytes before.
        size_t async_pool_used_bytes_after = 0u; ///< Live pool bytes after.
        size_t async_pool_reserved_bytes_before = 0u; ///< Pool backing before.
        size_t async_pool_reserved_bytes_after = 0u; ///< Pool backing after.
        bool graph_accounting_available = false; ///< Graph attributes were read.
        bool async_pool_accounting_available = false; ///< Pool attributes were read.
        bool graph_trim_invoked = false; ///< Runtime graph trim was executed.
        bool async_pool_trim_invoked = false; ///< Runtime pool trim was executed.
        std::uint64_t retired_context_generation = 0u; ///< Destroyed worker generation.
        bool runtime_reset_invoked = false; ///< Native device reset was executed.
        std::uint64_t retired_runtime_generation = 0u; ///< Invalidated runtime generation.
        std::uint64_t successor_runtime_generation = 0u; ///< Quiescent successor identity.
        DeviceRuntimePostResetState runtime_post_reset_state =
            DeviceRuntimePostResetState::Unverified; ///< Certified successor state.
        size_t runtime_driver_free_bytes_before = 0u; ///< Free bytes before reset.

        /** @return Non-negative driver-visible free-memory increase. */
        [[nodiscard]] size_t reclaimedDriverBytes() const noexcept
        {
            return driver_free_bytes_after > driver_free_bytes_before
                       ? driver_free_bytes_after - driver_free_bytes_before
                       : 0u;
        }

        /** @return Diagnostic driver-free delta since owner release. */
        [[nodiscard]] size_t
        driverBytesVisibleSinceOwnerRelease() const noexcept
        {
            if (intent != DeviceMemoryReclamationIntent::ExclusiveModelRetirement &&
                intent != DeviceMemoryReclamationIntent::ExclusiveNativeContextRetirement)
            {
                return reclaimedDriverBytes();
            }
            /* Observing post-reset free bytes would activate the successor
             * context. Canonical ownership is the exclusive-retirement proof. */
            return 0u;
        }

        /** @return Exact canonical bytes released between ticket and reset. */
        [[nodiscard]] size_t releasedCanonicalBytes() const noexcept
        {
            return canonical_allocation_bytes_before_owner_release >
                           canonical_allocation_bytes_before_runtime_reset
                       ? canonical_allocation_bytes_before_owner_release -
                             canonical_allocation_bytes_before_runtime_reset
                       : 0u;
        }
    };
    class IBackend;
    class IGPUGraphCapture;
    class ITensor;
    class TensorBase;
} // namespace llaminar2

namespace llaminar2
{

    /** @brief Required native host access, fixed before allocation/registration.
     * ProcessLocal retains the existing GPU-native backing. CrossProcessReadable
     * requires ordinary host pages that native MPI/process-vm can address, with
     * those same pages registered for GPU DMA; it never creates a bounce copy.
     */
    enum class HostTransferAccess : std::uint8_t
    {
        ProcessLocal,
        CrossProcessReadable,
    };

    class MappedHostTransferRegion;

    /**
     * @brief Immutable backend-pinned host allocation for captured transfers.
     *
     * The allocation is created only by @ref TransferEngine, is registered for
     * one exact GPU backend/device, and cannot be resized or rebound.  Keeping
     * the registration identity in this type prevents captured H2D/D2H nodes
     * from accepting an arbitrary pageable pointer whose lifetime or backend
     * registration cannot be proven across graph replays.
     *
     * The owner does not synchronize in its destructor.  Its enclosing graph
     * family must destroy/fence every executable and completion event before
     * releasing this allocation.
     */
    class PinnedHostTransferBuffer final
    {
    public:
        /** @brief Release the exact backend-pinned allocation. */
        ~PinnedHostTransferBuffer();

        PinnedHostTransferBuffer(const PinnedHostTransferBuffer &) = delete;
        PinnedHostTransferBuffer &operator=(const PinnedHostTransferBuffer &) = delete;
        PinnedHostTransferBuffer(PinnedHostTransferBuffer &&) = delete;
        PinnedHostTransferBuffer &operator=(PinnedHostTransferBuffer &&) = delete;

        /** @return Total immutable byte capacity. */
        [[nodiscard]] size_t sizeBytes() const noexcept { return bytes_; }

        /** @return GPU whose backend owns the host registration. */
        [[nodiscard]] DeviceId registrationDevice() const noexcept
        {
            return registration_device_;
        }

        /** @return Whether the fixed identity owns its backend allocation. */
        [[nodiscard]] bool isBound() const noexcept
        {
            return allocation_ != nullptr && backend_ != nullptr;
        }

        /** @return Whether bytes, device, and allocation match a capture contract. */
        [[nodiscard]] bool matches(
            size_t bytes,
            DeviceId registration_device) const noexcept
        {
            return isBound() && bytes_ == bytes &&
                   registration_device_ == registration_device;
        }

        /**
         * @brief Return a mutable host address at an exact byte offset.
         * @throws std::out_of_range when @p offset exceeds the allocation.
         */
        [[nodiscard]] void *mutableData(size_t offset = 0) const;

        /**
         * @brief Return a read-only host address at an exact byte offset.
         * @throws std::out_of_range when @p offset exceeds the allocation.
         */
        [[nodiscard]] const void *data(size_t offset = 0) const;

        /**
         * @brief Check that a transfer region belongs to this allocation.
         *
         * The subtraction form deliberately avoids overflow when validating
         * adversarial offsets and byte counts.
         */
        [[nodiscard]] bool contains(size_t offset, size_t bytes) const noexcept
        {
            return offset <= bytes_ && bytes <= bytes_ - offset;
        }

    private:
        friend class TransferEngine;

        /** @brief Exact teardown operation for the stable host address. */
        enum class Ownership : uint8_t
        {
            Unbound,
            BackendAllocation,
            ExternalRegistration,
        };

        /**
         * @brief Declare one immutable transfer identity before backend setup.
         * @throws std::invalid_argument for invalid geometry or device identity.
         */
        PinnedHostTransferBuffer(
            size_t bytes,
            DeviceId registration_device);

        /**
         * @brief Bind the declared identity once through its exact backend.
         * @throws std::logic_error when a different backend tries to rebind it.
         * @throws std::runtime_error when allocation fails.
         */
        void bind(IBackend *backend);

        /**
         * @brief Page-register caller-owned storage without taking allocation ownership.
         *
         * The retained lifetime guarantees that an mmap-backed channel remains
         * mapped until after backend unregistration completes.
         */
        void bindExternal(
            IBackend *backend,
            void *allocation,
            std::shared_ptr<void> lifetime);

        void *allocation_ = nullptr; ///< Stable host address embedded by graph capture.
        size_t bytes_ = 0; ///< Immutable allocation capacity.
        DeviceId registration_device_ = DeviceId::invalid(); ///< Exact registration owner.
        IBackend *backend_ = nullptr; ///< Borrowed process-lifetime backend authority.
        Ownership ownership_ = Ownership::Unbound; ///< Exact teardown contract.
        std::shared_ptr<void> external_lifetime_; ///< Keeps external pages mapped.
    };

    /**
     * @brief Immutable device allocation reserved exclusively for captured DMA.
     *
     * Unlike a tensor, this buffer carries no semantic value or independent
     * coherence generation. It is graph-private transport scratch: one exact
     * stream writes it and later nodes in the same retained transaction consume
     * it. TransferEngine owns allocation, bounds validation, backend identity,
     * and teardown so packet transports never call raw backend allocation/copy
     * APIs or pretend that a bounce buffer is a model tensor.
     *
     * The owner never synchronizes in its destructor. The graph or transport
     * retaining it must prove that every executable and stream is quiescent
     * before releasing the final shared owner.
     */
    class DeviceTransferBuffer final
    {
    public:
        /** @brief Free the exact backend allocation without synchronizing. */
        ~DeviceTransferBuffer();

        DeviceTransferBuffer(const DeviceTransferBuffer &) = delete;
        DeviceTransferBuffer &operator=(const DeviceTransferBuffer &) = delete;
        DeviceTransferBuffer(DeviceTransferBuffer &&) = delete;
        DeviceTransferBuffer &operator=(DeviceTransferBuffer &&) = delete;

        /** @return Immutable allocation capacity in bytes. */
        [[nodiscard]] size_t sizeBytes() const noexcept { return bytes_; }

        /** @return Exact GPU that owns the allocation. */
        [[nodiscard]] DeviceId device() const noexcept { return device_; }

        /** @return Whether setup successfully bound the complete identity. */
        [[nodiscard]] bool isBound() const noexcept
        {
            return allocation_ != nullptr && backend_ != nullptr &&
                   device_.is_gpu() && bytes_ > 0u;
        }

        /** @return Whether an offset/count lies wholly inside the allocation. */
        [[nodiscard]] bool contains(size_t offset, size_t bytes) const noexcept
        {
            return offset <= bytes_ && bytes <= bytes_ - offset;
        }

        /**
         * @brief Return the stable device address at @p offset.
         * @throws std::out_of_range for an unbound or out-of-range access.
         */
        [[nodiscard]] void *mutableDeviceData(size_t offset = 0u) const;

        /**
         * @brief Return the stable read-only device address at @p offset.
         * @throws std::out_of_range for an unbound or out-of-range access.
         */
        [[nodiscard]] const void *deviceData(size_t offset = 0u) const;

    private:
        friend class TransferEngine;

        /**
         * @brief Declare one positive-capacity exact-device identity.
         * @param bytes Immutable native capacity.
         * @param device Exact allocating GPU.
         * @param access Immutable visibility required by all consumers.
         * @throws std::invalid_argument On invalid capacity, device or visibility.
         */
        DeviceTransferBuffer(size_t bytes, DeviceId device);

        /**
         * @brief Allocate this identity once through its resolved backend.
         * @param backend Exact backend owning @ref device_.
         * @param peer_coherent Request peer-coherent (uncached-on-ROCm) VRAM when true.
         * @throws std::logic_error if a second backend attempts to rebind it.
         * @throws std::runtime_error when allocation fails.
         */
        void bind(IBackend *backend, bool peer_coherent = false);

        void *allocation_ = nullptr; ///< Stable address embedded by graph capture.
        size_t bytes_ = 0u; ///< Immutable byte capacity.
        DeviceId device_ = DeviceId::invalid(); ///< Exact allocation endpoint.
        IBackend *backend_ = nullptr; ///< Borrowed process-lifetime authority.
    };

    /**
     * @brief One exclusive fixed-size slot inside a shared persistent staging slab.
     *
     * A large transfer-lane family must preserve one independently writable host
     * and device region per concurrently runnable lane, but allocating and page
     * registering every small region independently is needlessly expensive on
     * GPU runtimes. TransferEngine creates one mapped pinned-host slab and one device
     * slab, then returns typed slices retaining both owners.  The slice makes the
     * exact device, offset, capacity, and lifetime inseparable, so a lane cannot
     * accidentally borrow storage from another backend or outlive its arena.
     * The host slab's exact device alias is setup-owned: every background copy,
     * including CPU repack and remote MPI staging, can use the backend's native
     * progress mechanism without re-registering pages or guessing UVA aliases.
     */
    class PersistentTransferStagingSlice final
    {
    public:
        /** @brief Construct an invalid placeholder for aggregate configuration. */
        PersistentTransferStagingSlice() = default;

        /** @return Whether both slab owners and this bounded region are valid. */
        [[nodiscard]] bool valid() const noexcept;

        /** @return Exact GPU whose backend owns both staging slabs. */
        [[nodiscard]] DeviceId device() const noexcept { return device_; }

        /** @return Original slab's immutable host-access contract; invalid placeholders are local-only. */
        [[nodiscard]] HostTransferAccess hostAccess() const noexcept;

        /** @return Immutable exclusive byte capacity of this lane slot. */
        [[nodiscard]] size_t sizeBytes() const noexcept { return bytes_; }

        /**
         * @brief Return the stable pinned-host start of this exclusive slot.
         * @throws std::logic_error when the slice is incomplete or stale.
         */
        [[nodiscard]] void *mutablePinnedData() const;

        /**
         * @brief Return the stable device start of this exclusive slot.
         * @throws std::logic_error when the slice is incomplete or stale.
         */
        [[nodiscard]] void *mutableDeviceData() const;

    private:
        friend class TransferEngine;

        /** @brief Bind one checked offset to the two shared slab authorities. */
        PersistentTransferStagingSlice(
            std::shared_ptr<MappedHostTransferRegion> mapped,
            std::shared_ptr<DeviceTransferBuffer> device_storage,
            size_t offset,
            size_t bytes,
            DeviceId device) noexcept;

        std::shared_ptr<MappedHostTransferRegion> mapped_; ///< Shared pinned host slab and exact alias.
        std::shared_ptr<DeviceTransferBuffer> device_storage_; ///< Shared GPU slab.
        size_t offset_ = 0u; ///< Start of this exclusive slot in both slabs.
        size_t bytes_ = 0u; ///< Immutable capacity of this exclusive slot.
        DeviceId device_ = DeviceId::invalid(); ///< Exact registration endpoint.
    };

    /**
     * @brief One typed lease on a setup-owned background transfer stream pool.
     *
     * Logical migration operations retain independent staging and completion
     * events, but GPU runtimes must not create a distinct hardware queue for
     * every projection, edge, and role. TransferEngine materializes one stream
     * per independently runnable participant/cycle lane and returns this typed
     * handle to every compatible operation sharing that execution lane. The
     * exact non-null stream and device therefore remain explicit without
     * multiplying driver queues by the logical operation count.
     *
     * The worker GPU context owns the named stream itself. The shared lifetime
     * retained here proves that the complete pool was materialized as one
     * setup transaction, including mapped-copy function preparation, and prevents
     * callers from forging a raw stream handle or performing lazy module setup
     * during concurrent inference.
     */
    class PersistentTransferExecutionLane final
    {
    public:
        /** @brief Construct an invalid placeholder for aggregate configuration. */
        PersistentTransferExecutionLane() = default;

        /** @return Whether this handle names one exact live GPU stream. */
        [[nodiscard]] bool valid() const noexcept;

        /** @return Exact GPU whose worker context owns the stream. */
        [[nodiscard]] DeviceId device() const noexcept { return device_; }

        /** @return Stable zero-based lane identity inside the shared pool. */
        [[nodiscard]] size_t laneIndex() const noexcept { return lane_index_; }

        /**
         * @brief Return the exact non-null background stream.
         * @throws std::logic_error when the handle is incomplete or stale.
         */
        [[nodiscard]] void *stream() const;

        /**
         * @brief Borrow the exact original source authority retained by this pool.
         * @return Same pool-owned prepared worker/PMA permit, never a substituted source.
         * @throws std::logic_error For an incomplete or unadmitted lane.
         */
        [[nodiscard]] const PreparedGPUContextUsePermit &originalContext() const;

    private:
        friend class TransferEngine;
        friend struct test::ComponentTransferExecutionPoolFixtureAccess;

        /** Explicit infrastructure scope; no component lane can mint original admission. */
        enum class Authority : std::uint8_t { None, OriginalPrepared, ComponentFixture };
        /** Private tag accepted only by the named test infrastructure boundary. */
        struct ComponentFixtureTag {};

        /** @brief Bind an actual component stream without creating a source or permit.
         * @param pool_lifetime Strong worker/pool owner through the final lane borrow.
         * @param stream Exact context-owned non-default stream.
         * @param device Actual GPU endpoint, without rank/NUMA provenance.
         * @param lane_index Stable pool-local coordinate.
         */
        PersistentTransferExecutionLane(ComponentFixtureTag, std::shared_ptr<void> pool_lifetime,
            void *stream, DeviceId device, size_t lane_index) noexcept;

        /** @brief Bind a checked stream to its SAME pool/source lifetime.
         * @param pool_lifetime Existing complete cold setup transaction.
         * @param original Aliasing pointer to that same pool's original prepared permit.
         * @param stream Exact non-null admitted background stream.
         * @param device Original physical GPU endpoint.
         * @param lane_index Stable pool-local concurrency coordinate.
         */
        PersistentTransferExecutionLane(
            std::shared_ptr<void> pool_lifetime,
            std::shared_ptr<const PreparedGPUContextUsePermit> original,
            void *stream,
            DeviceId device,
            size_t lane_index) noexcept;

        Authority authority_ = Authority::None; ///< Source admission and component infrastructure are disjoint.
        std::shared_ptr<void> pool_lifetime_; ///< Complete setup transaction.
        std::shared_ptr<const PreparedGPUContextUsePermit> original_; ///< Aliased SAME pool control block/source.
        void *stream_ = nullptr; ///< Exact context-owned background stream.
        DeviceId device_ = DeviceId::invalid(); ///< Exact execution endpoint.
        size_t lane_index_ = 0u; ///< Stable pool-local concurrency identity.
    };

    /**
     * @brief Bounded operands acquired by one existing producer event.
     *
     * A counted transfer reads its packet and one separately published scalar;
     * an optional native receipt also reads/writes its original controller.
     * Every declared operand must be ready on the canonical frontier BEFORE its event is recorded.
     * This borrowed declaration owns no allocation, event, or execution value.
     */
    class DeviceTransferForkSources final
    {
    public:
        /** @return Existing single-source declaration, without a companion. */
        static DeviceTransferForkSources single(ITensor &packet) noexcept
        { return DeviceTransferForkSources(packet, nullptr, nullptr); }
        /** @return Packet plus one separately owned count/metadata operand. */
        static DeviceTransferForkSources withCompanion(ITensor &packet, ITensor &companion) noexcept
        { return DeviceTransferForkSources(packet, &companion, nullptr); }
        /** @return Packet, count and original read/write observation owner acquired by one ready event. */
        static DeviceTransferForkSources withCompanionAndObservation(ITensor &packet, ITensor &companion, ITensor &observation) noexcept
        { return DeviceTransferForkSources(packet, &companion, &observation); }
        /** @return Optional original observation owner, never an untracked pointer. */
        ITensor *observation() const noexcept {return observation_;}
        /** @return Packet declaration; TransferEngine resolves its canonical owner. */
        ITensor &packet() const noexcept { return *packet_; }
        /** @return Optional bounded companion, never an inferred count. */
        ITensor *companion() const noexcept { return companion_; }
    private:
        /** @brief Freeze declarations; event authority is minted only by TransferEngine. */
        DeviceTransferForkSources(ITensor &packet, ITensor *companion, ITensor *observation) noexcept
            : packet_(&packet), companion_(companion), observation_(observation) {}
        ITensor *packet_;
        ITensor *companion_;
        ITensor *observation_;
    };

    /**
     * @brief Unforgeable producer-event publication for one tensor input fork.
     *
     * TransferEngine creates this token only after validating the tensor on its
     * canonical producer stream and recording @ref event_ on that exact stream.
     * It carries no global coherence mutation: consumers must acquire the event
     * on their own explicit streams before any transfer can read the bytes.
     */
    class DeviceTransferInputFork final
    {
    public:
        /** @return Whether the producer tensor, event, device, and stream exist. */
        [[nodiscard]] bool valid() const noexcept
        {
            return source_owner_ && device_.is_gpu() && producer_stream_ &&
                   event_;
        }

        /** @return Exact GPU whose producer stream recorded the event. */
        [[nodiscard]] DeviceId device() const noexcept { return device_; }

    private:
        friend class TransferEngine;

        /** @brief Construct only after the exact producer event is accepted. */
        DeviceTransferInputFork(
            TensorBase *source_owner,
            TensorBase *companion_owner,
            TensorBase *observation_owner,
            DeviceId device,
            void *producer_stream,
            void *event) noexcept
            : source_owner_(source_owner),
              companion_owner_(companion_owner),
              observation_owner_(observation_owner),
              device_(device),
              producer_stream_(producer_stream),
              event_(event)
        {
        }

        TensorBase *source_owner_ = nullptr; ///< Canonical transfer-storage owner.
        TensorBase *companion_owner_ = nullptr; ///< Optional second canonical owner acquired before the same event.
        TensorBase *observation_owner_ = nullptr; ///< Optional read/write observation owner acquired by that event.
        DeviceId device_ = DeviceId::invalid(); ///< Exact producer GPU.
        void *producer_stream_ = nullptr; ///< Stream validated against tensor authority.
        void *event_ = nullptr; ///< Event recorded after the producer frontier.
    };

    /**
     * @brief Unforgeable proof that a transfer stream acquired a tensor fork.
     *
     * The token embeds the exact consumer stream, so a later DMA submission
     * cannot silently substitute the graph's main stream, a backend default, or
     * another auxiliary lane. It is obtained only through
     * @ref TransferEngine::acquireDeviceInputFork.
     */
    class AcquiredDeviceTransferInput final
    {
    public:
        /** @return Whether source ownership and exact consumer identity exist. */
        [[nodiscard]] bool valid() const noexcept
        {
            return source_owner_ && device_.is_gpu() && consumer_stream_ &&
                   event_;
        }

        /** @return Exact stream on which the subsequent DMA must be enqueued. */
        [[nodiscard]] void *consumerStream() const noexcept
        {
            return consumer_stream_;
        }

        /** @return Canonical storage owner whose producer frontier was acquired. */
        [[nodiscard]] TensorBase *sourceOwner() const noexcept { return source_owner_; }

        /** @return Whether this canonical operand was acquired before the ready event. */
        [[nodiscard]] bool includesSource(const TensorBase *owner) const noexcept
        { return owner && (owner == source_owner_ || owner == companion_owner_ || owner == observation_owner_); }

        /** @return Exact endpoint on which the consumer acquired the producer event. */
        [[nodiscard]] DeviceId device() const noexcept { return device_; }

    private:
        friend class TransferEngine;

        /** @brief Construct only after the backend accepts the event wait. */
        AcquiredDeviceTransferInput(
            TensorBase *source_owner,
            TensorBase *companion_owner,
            TensorBase *observation_owner,
            DeviceId device,
            void *consumer_stream,
            void *event) noexcept
            : source_owner_(source_owner),
              companion_owner_(companion_owner),
              observation_owner_(observation_owner),
              device_(device),
              consumer_stream_(consumer_stream),
              event_(event)
        {
        }

        TensorBase *source_owner_ = nullptr; ///< Canonical transfer-storage owner.
        TensorBase *companion_owner_ = nullptr; ///< Optional second canonical owner acquired before the same event.
        TensorBase *observation_owner_ = nullptr; ///< Optional read/write observation owner acquired by that event.
        DeviceId device_ = DeviceId::invalid(); ///< Exact source/consumer GPU.
        void *consumer_stream_ = nullptr; ///< Stream that acquired @ref event_.
        void *event_ = nullptr; ///< Producer frontier acquired by the stream.
    };

    /**
     * @brief One stable shared-page region mapped into explicit local endpoints.
     *
     * ProcessLocal exact-one-GPU regions use native mapped allocation. Explicit
     * CrossProcessReadable regions own ordinary pages registered for the same
     * GPU aliases, so kernel-native MPI can address the original host backing.
     * ProcessLocal same-family regions use portable native allocation, rather
     * than allocating pageable memory and registering it after first touch. On
     * ROCm both native forms avoid a page-table invalidation interrupt per host
     * page. Genuinely mixed-backend external pages are still registered once per
     * backend family and resolved to every declared alias.
     * Slices retain their parent region without acquiring another native map.
     *
     * Device ordering is topology data, never a hard-coded backend role. All
     * allocation/registration is setup-only; the address and endpoint set stay
     * immutable throughout capture and live inference.
     */
    class MappedHostTransferRegion final
    {
    public:
        /** @brief Retire native mappings before releasing their stable pages. */
        ~MappedHostTransferRegion();

        MappedHostTransferRegion(const MappedHostTransferRegion &) = delete;
        MappedHostTransferRegion &operator=(const MappedHostTransferRegion &) = delete;
        MappedHostTransferRegion(MappedHostTransferRegion &&) = delete;
        MappedHostTransferRegion &operator=(MappedHostTransferRegion &&) = delete;

        /** @return Immutable mapped byte capacity. */
        [[nodiscard]] size_t sizeBytes() const noexcept { return bytes_; }

        /** @return Immutable backing access selected before native registration. */
        [[nodiscard]] HostTransferAccess hostAccess() const noexcept { return host_access_; }

        /** @return Canonical sorted device set bound during setup. */
        [[nodiscard]] std::span<const DeviceId> devices() const noexcept
        {
            return devices_;
        }

        /** @return Whether every declared endpoint owns an exact alias. */
        [[nodiscard]] bool isBound() const noexcept;

        /** @return Whether an offset/count lies wholly inside the region. */
        [[nodiscard]] bool contains(size_t offset, size_t bytes) const noexcept
        {
            return offset <= bytes_ && bytes <= bytes_ - offset;
        }

        /**
         * @brief Return mutable host storage at @p offset.
         * @throws std::out_of_range for an unbound or out-of-range access.
         */
        [[nodiscard]] void *mutableHostData(size_t offset = 0u) const;

        /**
         * @brief Return one endpoint's device-visible alias at @p offset.
         * @throws std::invalid_argument when the device was not bound.
         * @throws std::out_of_range for an invalid offset.
         */
        [[nodiscard]] void *deviceAlias(
            DeviceId device,
            size_t offset = 0u) const;

        /** @return Whether the exact device was declared and successfully bound. */
        [[nodiscard]] bool hasDevice(DeviceId device) const noexcept;

    private:
        friend class TransferEngine;

        /** @brief Typed owner of the stable pages retained by this view. */
        enum class BackingKind : std::uint8_t
        {
            ExternalRegistration = 0, ///< mmap/external pages registered later.
            BackendAllocation, ///< cudaHostAlloc/hipHostMalloc mapped pages.
            ParentSlice, ///< Non-owning address view retaining its parent.
        };

        /** One exact endpoint alias and backend ownership witness. */
        struct DeviceAlias
        {
            DeviceId device = DeviceId::invalid();
            void *address = nullptr;
            IBackend *backend = nullptr; ///< Null only for a CPU alias.
        };

        /** One typed registration shared by its declared same-family aliases. */
        struct BackendRegistration
        {
            DeviceType type = DeviceType::CPU;
            IBackend *backend = nullptr;
            int registration_ordinal = -1;
            MappedHostRegistrationScope scope =
                MappedHostRegistrationScope::DeviceLocal;
        };

        /**
         * @brief Validate and retain immutable mapped-page identity.
         * @param allocation Original stable host address.
         * @param bytes Exact positive allocation/view capacity.
         * @param devices Actual endpoint set, canonicalized once at setup.
         * @param lifetime Physical backing or original parent lifetime owner.
         * @param backing_kind Exact native/external/parent release authority.
         * @param host_access Allocation-authenticated host consumer requirement.
         */
        MappedHostTransferRegion(
            void *allocation,
            size_t bytes,
            std::span<const DeviceId> devices,
            std::shared_ptr<void> lifetime,
            BackingKind backing_kind,
            HostTransferAccess host_access = HostTransferAccess::ProcessLocal);

        /** @return Backend bound to @p device, or null for CPU/absent. */
        [[nodiscard]] IBackend *backendFor(DeviceId device) const noexcept;

        void *allocation_ = nullptr; ///< Stable process-local mapping address.
        size_t bytes_ = 0u; ///< Immutable complete region size.
        std::vector<DeviceId> devices_; ///< Canonical exact endpoint set.
        std::vector<DeviceAlias> aliases_; ///< One alias per @ref devices_.
        std::vector<BackendRegistration> registrations_; ///< One per GPU family.
        friend class MappedHostTransferArena;
        // Retire after native free/unregister; child slices retain this owner.
        std::shared_ptr<PhysicalMemoryAllocationLease> allocation_claim_;
        std::shared_ptr<void> lifetime_; ///< Frees pages or retains the parent.
        BackingKind backing_kind_ = BackingKind::ExternalRegistration;
        const HostTransferAccess host_access_; ///< Construction-only capability; child views inherit it.
        bool bound_ = false; ///< True after every alias resolves successfully.
    };

    /**
     * @brief Model-lifetime allocator for graph-stable mapped host subregions.
     *
     * Captured graph families commonly need hundreds of independently owned
     * payload and timeline objects. Registering one host mapping per object
     * creates an unbounded stream of GPU page-table updates and can overflow a
     * ROCm interrupt ring while retained graphs are instantiated. This arena
     * instead allocates a logarithmically growing set of immutable mapped
     * backing regions and returns stable non-owning slices whose lifetimes
     * retain their exact parent mapping.
     *
     * Growth is setup-only and non-relocating. Each new backing region is at
     * least as large as all previously committed backing combined, so the
     * backing-region count grows logarithmically with declared byte demand. The
     * arena never frees or reuses a slice because captured pointers may remain
     * live until the complete model graph family is retired.
     */
    class MappedHostTransferArena final
    {
    public:
        /** @brief Immutable accounting snapshot for tests and admission logs. */
        struct Snapshot
        {
            size_t committed_bytes = 0u; ///< Mapped backing capacity.
            size_t allocated_bytes = 0u; ///< Caller-visible slice bytes.
            size_t alignment_padding_bytes = 0u; ///< Internal stable padding.
            size_t backing_region_count = 0u; ///< Native mapped backing units.
            size_t slice_count = 0u; ///< Immutable logical allocations.
        };

        /** @brief One original immutable allocation, in exact construction order. */
        struct AllocationRequest { size_t bytes; size_t alignment; };
        /**
         * @brief Quote the existing geometrically growing page-backed arena.
         * @param requests Complete ordered positive allocations; alignment must divide a native page.
         * @return Exact original host backing bytes, including allocator/alignment slack.
         * @throws std::invalid_argument For an empty/invalid declaration.
         * @throws std::overflow_error For unrepresentable backing geometry.
         */
        static size_t backingBytes(std::span<const AllocationRequest> requests);
        /** @brief Reject an underconsumed immutable declaration at its cold construction boundary.
         * @throws std::logic_error If any admitted allocation remains undeclared/materialized out of order. */
        void requireDeclarationConsumed() const;
        ~MappedHostTransferArena() = default;

        MappedHostTransferArena(const MappedHostTransferArena &) = delete;
        MappedHostTransferArena &operator=(
            const MappedHostTransferArena &) = delete;
        MappedHostTransferArena(MappedHostTransferArena &&) = delete;
        MappedHostTransferArena &operator=(MappedHostTransferArena &&) = delete;

        /**
         * @brief Allocate one graph-stable mapped slice.
         *
         * The returned region has the arena's exact endpoint set and retains
         * its backing mapping independently of the arena object. Every byte of
         * a newly returned slice is zero: backing creation initializes and
         * first-touches the complete mapping, and monotonic allocation never
         * returns a previously issued slice or overlaps live/past slices.
         * Callers still initialize their typed headers and atomic publication
         * words explicitly; this contract does not clear an existing slice on
         * request reset or change the caller's original NUMA placement.
         * The call may allocate a new mapped slab and is therefore setup-only; callers
         * must never invoke it from capture or live inference.
         *
         * @param bytes Positive logical capacity of the slice.
         * @param alignment Positive host/device alias alignment requirement.
         * @return Immutable-address mapped subregion.
         * @throws std::invalid_argument for invalid geometry.
         * @throws std::overflow_error when capacity arithmetic overflows.
         * @throws std::runtime_error when backing mapping fails.
         */
        [[nodiscard]] std::shared_ptr<MappedHostTransferRegion> allocate(
            size_t bytes,
            size_t alignment);

        /** @return Canonical immutable endpoint set shared by every slice. */
        [[nodiscard]] std::span<const DeviceId> devices() const noexcept
        {
            return devices_;
        }

        /** @return Locked exact capacity and mapped-backing accounting. */
        [[nodiscard]] Snapshot snapshot() const noexcept;

    private:
        friend class TransferEngine;

        /** One mapped non-relocating backing region and its bump cursor. */
        struct BackingRegion
        {
            std::shared_ptr<MappedHostTransferRegion> region;
            size_t used_bytes = 0u;
        };

        /** @brief Construct only through TransferEngine's endpoint authority. */
        MappedHostTransferArena(
            IBackend *(*backend_resolver)(DeviceId),
            std::span<const DeviceId> devices);

        /** @brief Original shared slab-growth rule used by quote and allocation.
         * @param bytes Positive new slice payload.
         * @param alignment Positive required alignment.
         * @param committed Exact earlier backing capacity.
         * @return Page-rounded new backing size.
         * @throws std::overflow_error For unrepresentable growth. */
        static size_t nextBackingBytes(size_t bytes, size_t alignment, size_t committed);
        std::shared_ptr<PhysicalMemoryAuthority> memory_; ///< Same original admission issuer, never a second ledger.
        std::vector<AllocationRequest> declaration_; ///< Immutable exact request order, no live state shadow.
        IBackend *(*backend_resolver_)(DeviceId) = nullptr; ///< Copied test resolver.
        std::vector<DeviceId> devices_; ///< Sorted immutable endpoint identity.
        mutable std::mutex mutex_; ///< Serializes setup-time bump allocation.
        std::vector<BackingRegion> backing_regions_; ///< Stable mapped slabs.
        size_t committed_bytes_ = 0u; ///< Sum of backing capacities.
        size_t allocated_bytes_ = 0u; ///< Sum of requested slice capacities.
        size_t alignment_padding_bytes_ = 0u; ///< Sum of cursor padding.
        size_t slice_count_ = 0u; ///< Number of immutable slices returned.
    };

    /**
     * @brief Unforgeable setup binding for a mapped timeline acquire in a kernel.
     *
     * Only TransferEngine can construct a valid instance, after proving mapped
     * region bounds, exact endpoint registration, backend ownership, alignment,
     * and system-scope timeline support. Packet stages may expose the address
     * only to their backend kernel launch; ordinary production callers should
     * use the stream-enqueue or retained-transaction APIs instead.
     */
    class MappedTimelineKernelWait64Binding final
    {
    public:
        /** @return Whether TransferEngine resolved a complete immutable edge. */
        [[nodiscard]] bool valid() const noexcept
        {
            return signal_ && value_ != 0u && device_.is_gpu();
        }

        /** @return Exact read-only device alias embedded by graph capture. */
        [[nodiscard]] const std::uint64_t *deviceSignal() const noexcept
        {
            return signal_;
        }

        /** @return Positive unsigned-GEQ lease value awaited by the kernel. */
        [[nodiscard]] std::uint64_t value() const noexcept { return value_; }

        /** @return Exact endpoint whose address space interprets the alias. */
        [[nodiscard]] DeviceId device() const noexcept { return device_; }

    private:
        friend class TransferEngine;

        /** @brief Construct only after TransferEngine validates the full edge. */
        MappedTimelineKernelWait64Binding(
            const std::uint64_t *signal,
            std::uint64_t value,
            DeviceId device) noexcept
            : signal_(signal), value_(value), device_(device)
        {
        }

        const std::uint64_t *signal_ = nullptr; ///< Stable mapped device alias.
        std::uint64_t value_ = 0u; ///< Immutable positive lease value.
        DeviceId device_ = DeviceId::invalid(); ///< Exact alias address space.
    };

    /**
     * @brief Unforgeable setup binding for a mapped timeline release in a kernel.
     *
     * This type is deliberately distinct from the acquire binding: a caller
     * cannot accidentally pass a read edge to a publishing kernel or mutate a
     * peer-owned wait address. TransferEngine remains the sole alias authority.
     */
    class MappedTimelineKernelPublish64Binding final
    {
    public:
        /** @return Whether TransferEngine resolved a complete immutable edge. */
        [[nodiscard]] bool valid() const noexcept
        {
            return signal_ && value_ != 0u && device_.is_gpu();
        }

        /** @return Exact writable device alias embedded by graph capture. */
        [[nodiscard]] std::uint64_t *deviceSignal() const noexcept
        {
            return signal_;
        }

        /** @return Positive monotonic lease value published by the kernel. */
        [[nodiscard]] std::uint64_t value() const noexcept { return value_; }

        /** @return Exact endpoint whose address space interprets the alias. */
        [[nodiscard]] DeviceId device() const noexcept { return device_; }

    private:
        friend class TransferEngine;

        /** @brief Construct only after TransferEngine validates the full edge. */
        MappedTimelineKernelPublish64Binding(
            std::uint64_t *signal,
            std::uint64_t value,
            DeviceId device) noexcept
            : signal_(signal), value_(value), device_(device)
        {
        }

        std::uint64_t *signal_ = nullptr; ///< Stable mapped device alias.
        std::uint64_t value_ = 0u; ///< Immutable positive lease value.
        DeviceId device_ = DeviceId::invalid(); ///< Exact alias address space.
    };

    /** @brief One ordinary captured fragment in a mapped-timeline transaction. */
    struct MappedTimelineCapturedFragment
    {
        const char *name = nullptr; ///< Stable semantic role for diagnostics.
        const IGPUGraphCapture *capture = nullptr; ///< Borrowed same-device graph.
    };

    /** @brief One native unsigned-GEQ mapped 64-bit wait graph node. */
    struct MappedTimelineWait64
    {
        const char *name = nullptr; ///< Stable semantic edge identity.
        const MappedHostTransferRegion *region = nullptr; ///< Registered page owner.
        size_t signal_offset = 0u; ///< Aligned word relative to @ref region.
        std::uint64_t value = 0u; ///< Positive capture-stable lease value.
    };

    /** @brief One native fenced mapped 64-bit publication graph node. */
    struct MappedTimelinePublish64
    {
        const char *name = nullptr; ///< Stable semantic edge identity.
        const MappedHostTransferRegion *region = nullptr; ///< Registered page owner.
        size_t signal_offset = 0u; ///< Aligned word relative to @ref region.
        std::uint64_t value = 0u; ///< Positive capture-stable lease value.
    };

    /**
     * @brief Typed step in one retained graph-native mapped timeline transaction.
     *
     * A variant prevents callers from combining a fragment pointer with a
     * signal operation or accidentally selecting wait/publication through a
     * boolean. TransferEngine resolves every mapped alias before lowering.
     */
    using MappedTimelineTransactionStep = std::variant<
        MappedTimelineCapturedFragment,
        MappedTimelineWait64,
        MappedTimelinePublish64>;

    /// TransferEngine — Unified, testable data movement between host and devices.
    ///
    /// This is the sole public authority for tensor movement and coherence
    /// publication. All state lives in TensorBase and backend-owned resources;
    /// callers describe completed work here instead of mutating TensorBase's
    /// coherence state directly.
    ///
    /// Usage for coherence:
    ///   TransferEngine engine;
    ///   engine.upload(tensor, DeviceId::cuda(0));    // ensureOnDevice replacement
    ///   engine.download(tensor);                      // ensureOnHost replacement
    ///
    /// Usage for PP activation transfer:
    ///   engine.transferActivation(tensor, next_stage_device);
    ///
    /// Canonical decision tree (planTransfer):
    ///   src == dst                       → NOOP
    ///   residency == MAPPED              → MAPPED_NOOP
    ///   CPU → GPU                        → HOST_TO_DEVICE
    ///   GPU → CPU                        → DEVICE_TO_HOST
    ///   GPU → GPU same vendor            → DEVICE_TO_DEVICE_SAME_BACKEND
    ///   GPU → GPU cross-vendor           → HOST_STAGED
    ///
    /** @brief Retained allocation authority for mutable captured tensor bytes.
     * Native records reject physical release while borrowed. Mapped storage
     * retains its original region owner; no new mapping or PMA claim exists.
     * Graph/executable completion must retire before the final lease is dropped.
     * The original tensor storage owner and backend are immutable binding
     * identities. Replay checks these identities without reacquiring allocation
     * registry locks: the retained native borrow already prevents free/reuse.
     */
    class CapturedDeviceStorageLease final {
    private:
        friend class TransferEngine;
        /** @brief TransferEngine alone publishes admitted native or mapped ownership. */
        CapturedDeviceStorageLease() = default;
        std::optional<NativeAllocationCaptureLease> native_;
        std::shared_ptr<MappedHostTransferRegion> mapped_;
        const TensorBase* storage_owner_ = nullptr;
        const IBackend* native_backend_ = nullptr;
        const void* pointer_ = nullptr;
        size_t bytes_ = 0;
        DeviceId device_ = DeviceId::invalid();
    };

    class TransferEngine
    {
    public:
        /** @brief Retain existing physical tensor storage during cold graph preparation.
         * @param tensor Original tensor/view whose current bytes are captured.
         * @param device Exact consumer GPU.
         * @param bytes Positive consumed span within the tensor.
         * @return Native-record borrower or original mapped-region owner.
         * @throws std::logic_error During capture or for foreign/unmaterialized storage.
         * @throws std::invalid_argument For missing or insufficient physical ownership.
         */
        [[nodiscard]] std::shared_ptr<const CapturedDeviceStorageLease>
        retainCapturedDeviceStorage(const TensorBase& tensor, DeviceId device, size_t bytes) const;

        /** @brief Validate retained identity without allocation, device queries or transfers.
         * @param lease Setup-retained original authority.
         * @param tensor Current tensor/view binding.
         * @param device Exact consumer GPU.
         * @param bytes Exact originally consumed span.
         * @throws std::logic_error If storage or original ownership changed.
         */
        void requireCapturedDeviceStorage(const CapturedDeviceStorageLease& lease,
            const TensorBase& tensor, DeviceId device, size_t bytes) const;
        TransferEngine() = default;

        /** @return Whether the admitted participant has a native batch submission API. */
        [[nodiscard]] static bool supportsPrefixArchiveCopyBatch(DeviceId device) noexcept;
        /** @brief Submit independent live slices from immutable pools into archive leases.
         * @details Destinations must be disjoint across the batch. The caller retains the
         * source and both destination tiers through its existing publication event.
         * The descriptor arrays are consumed during submission. Never called in capture.
         */
        static void submitPrefixArchiveCopyBatch(DeviceId device, std::span<void *const> destinations,
            std::span<const void *const> sources, std::span<const size_t> bytes, void *stream);

        /**
         * @brief Initialize exact immutable metadata in an already admitted workspace region.
         * @param destination Lease on the original PMA-owned physical region.
         * @param source Complete immutable payload; allocation padding is excluded.
         * @param stream Exact GPU setup stream; CPU setup uses nullptr.
         * @details Setup only, before capture. The copy's own event is drained
         * before returning so temporary host address metadata may retire. This
         * does not allocate device storage or publish mutable execution state.
         * The caller's retained immutable publication registry prevents rewrites.
         * @throws std::invalid_argument For capture, geometry or stream violations.
         * @throws std::runtime_error For backend or event failures.
         */
        void initializeWorkspaceMetadata(const WorkspaceBufferLease &destination,
            std::span<const std::byte> source, void *stream) const;

        /** @brief Initialize a bounded cold transport metadata region through its original allocation owner.
         * @param destination Admitted native transport buffer, never an unowned pointer.
         * @param offset Exact metadata byte offset within that buffer.
         * @param source Setup-owned bytes; completion is proven before their lifetime may end.
         * @param stream Exact original non-default setup stream, outside capture.
         * @throws std::exception For foreign storage, capture, bounds or failed completion.
         */
        void initializeDeviceMetadata(DeviceTransferBuffer &destination,size_t offset,
            std::span<const std::byte> source,void *stream) const;

        /** @brief Initialize immutable Batch metadata with its original context-owned cold event.
         * @param destination Exact original workspace lease; no allocation occurs here.
         * @param source Complete retained host metadata bytes, excluding allocation padding.
         * @param stream Exact original GPU setup stream, outside graph capture.
         * @param resources Original source-owned cold publication event; its mutex spans actual completion.
         * @details Reuses the existing public initialization contract, with one admitted native
         * event across serial metadata publications. It never borrows internal capture edges.
         */
        void initializeWorkspaceMetadata(const WorkspaceBufferLease &destination,
            std::span<const std::byte> source,void *stream,GPUCaptureDependencyRoster &resources)const;

        /// Construct a TransferEngine with an injected backend resolver
        /// (for testing with MockBackend).
        using BackendResolver = IBackend *(*)(DeviceId);
        explicit TransferEngine(BackendResolver resolver) : resolve_(resolver) {}

        /** @brief Allocate original native bytes against the exact admitted immutable-table owner.
         * @param memory Sole rank PMA; allocation claims precede native allocation.
         * @param device Exact GPU, never inferred from a pointer.
         * @param bytes Exact original native extent, with no transformed representation.
         * @param row_bytes Original complete-native-row stride.
         * @param stream Non-null setup stream; capture is forbidden.
         * @return Move-only writer, exposing no device input pointer.
         */
        [[nodiscard]] ImmutableNativeDeviceUpload beginImmutableNativeDeviceUpload(
            std::shared_ptr<PhysicalMemoryAuthority> memory, DeviceId device,
            size_t bytes, size_t row_bytes, void *stream) const;

        /** @brief Reuse one actual drained ordinary-loader pinned-slot allowance.
         * @param receipt Original loader's immutable released-staging proof.
         * @param memory Same rank PMA retained by that proof.
         * @param device Original loader GPU and new upload destination.
         * @param row_bytes Original row stride; one row must fit the existing slot.
         * @return Bounded pinned storage plus its existing WeightLoadStaging claim.
         */
        [[nodiscard]] std::unique_ptr<ImmutableNativeUploadStaging> prepareImmutableNativeUploadStaging(
            const ReleasedWeightLoadStaging &receipt,
            std::shared_ptr<PhysicalMemoryAuthority> memory, DeviceId device, size_t row_bytes) const;

        /** @brief Copy one exact native row chunk and drain its setup event before slot reuse.
         * @param upload Sole writer; destination offset is its actual successful coverage.
         * @param staging Reusable bounded pinned source, never table-sized by policy.
         * @param bytes Positive complete-row live bytes, not allocation capacity.
         * @param stream Exact original non-null setup stream.
         * This intentional setup I/O boundary waits only for its own copy event;
         * it cannot be called during capture or inference and never repacks bytes.
         */
        void uploadImmutableNativeChunk(ImmutableNativeDeviceUpload &upload,
            const ImmutableNativeUploadStaging &staging, size_t bytes, void *stream) const;

        /** @brief Publish complete exact-native storage after caller authenticates its final source.
         * @param upload Fully covered, drained setup writer; gaps cannot be sealed.
         * @return Shared immutable allocation retaining its PMA lease and producer event.
         */
        [[nodiscard]] std::shared_ptr<const ImmutableNativeDeviceRegion> sealImmutableNativeDeviceUpload(
            ImmutableNativeDeviceUpload &&upload) const;

        /** @brief Join the immutable setup producer before native capture; never allocate/copy.
         * @param owner Complete immutable backing retained by the result.
         * @param device Exact owning GPU.
         * @param stream Non-null consumer stream; setup call outside capture only.
         * @return Immutable exact-stream read authority.
         */
        [[nodiscard]] ImmutableNativeDeviceRead acquireImmutableNativeDeviceInput(
            std::shared_ptr<const ImmutableNativeDeviceRegion> owner, DeviceId device, void *stream) const;

        /** @brief Validate an existing exact-stream join without work or mutable state.
         * @param read Setup-acquired immutable authority retained by the stage.
         * @param device Exact captured GPU.
         * @param stream Exact captured consumer stream.
         * @throws std::logic_error For changed device, stream or runtime generation.
         */
        void requireImmutableNativeDeviceInput(const ImmutableNativeDeviceRead &read,
            DeviceId device, void *stream) const;

        /**
         * @brief Trim unused GPU runtime caches and certify the memory delta.
         *
         * The caller must first complete the ownership transition named by
         * @p request.  No stream/device synchronization or whole-device reset
         * is performed.  The method throws rather than returning a partial
         * receipt when the backend cannot account for or trim its caches.
         *
         * @throws std::runtime_error for missing/unsupported backend, trim
         * failure, or internally inconsistent accounting.
         */
        [[nodiscard]] DeviceMemoryReclamationReceipt reclaimDeviceMemory(
            const DeviceMemoryReclamationRequest &request) const;

        /**
         * @brief Capture exact canonical allocator ownership before teardown.
         *
         * The caller must own the final reusable model contract exclusively.
         * No owner is released by this method; it binds the admitted BOM to a
         * canonical allocation-ledger observation that cannot be forged later.
         * Driver free memory is retained only as supporting diagnostics.
         *
         * @param retention Exact per-device model-lifetime allocation BOM.
         * @return Move-only obligation to release owners and certify recovery.
         * @throws std::invalid_argument for a malformed or zero-byte BOM.
         * @throws std::runtime_error when no backend can observe the device.
         */
        [[nodiscard]] ExclusiveModelRetirementTicket
        beginExclusiveModelRetirement(
            const ModelDeviceMemoryRetention &retention) const;

        /**
         * @brief Begin native-only retirement before any model payload exists.
         *
         * Startup failure may leave a worker or private driver backing without
         * a single tensor allocation. This entry point requires the canonical
         * allocation count AND byte total to be zero before it issues the same
         * exclusive reset ticket. It does not accept a caller-supplied BOM.
         * Native handles must retire before completion, and original PMA
         * obligations remain charged until the validated physical reset.
         *
         * @param device Exact GPU whose native ownership is being retired.
         * @return Single-use ticket for completeExclusiveModelRetirement(s).
         * @throws std::invalid_argument for a CPU or invalid endpoint.
         * @throws std::runtime_error for absent accounting or live allocations.
         * @throws std::logic_error if called during graph capture.
         */
        [[nodiscard]] ExclusiveModelRetirementTicket
        beginExclusiveNativeContextRetirement(DeviceId device) const;

        /** @brief Quote an empty-ledger reset for one exact live worker.
         * @param original Pool provenance to authenticate under the retirement exclusion.
         * The quote retains generation identity after the worker borrow returns.
         * @return A single-use native retirement ticket for that generation.
         */
        [[nodiscard]] ExclusiveModelRetirementTicket
        beginExclusiveNativeContextRetirement(const GPUContextProvenance &original) const;

        /**
         * @brief Retire the worker generation and prove a released model BOM.
         *
         * The final model and reusable-workspace owners must be gone before
         * this call. Exclusive generation retirement destroys completed
         * streams, events, and library handles before certification. It then
         * performs an exclusive native runtime-generation reset, which is the
         * only reliable way to release HIP direct-dispatch handler references
         * retained after `hipFree`. CUDA implements the same contract for
         * backend symmetry and reliable JIT model replacement. Success requires
         * that the pre-release canonical byte total cover the exact admitted
         * BOM and that the same ledger be empty immediately before reset.
         * Native reset subsumes cache trimming; the exclusive path therefore
         * does not create a fresh runtime merely to trim it again.
         *
         * @param ticket Live ticket captured before owner release.
         * @return Complete backend and driver-memory receipt.
         * @throws std::logic_error for a moved or already consumed ticket.
         * @throws std::runtime_error for incomplete reclamation.
         */
        [[nodiscard]] DeviceMemoryReclamationReceipt
        completeExclusiveModelRetirement(
            ExclusiveModelRetirementTicket &&ticket) const;

        /**
         * @brief Retire one model's complete multi-GPU runtime generation set.
         *
         * Every ticket must name a distinct exact GPU and every model/workspace
         * owner must already be gone.  The transaction retires collective
         * authorities for the complete set, then destroys and excludes every
         * worker-context generation before resetting the first native runtime.
         * This topology-wide ordering prevents a still-live peer context from
         * retaining NCCL/RCCL/P2P mappings while another participant is reset.
         * Per-device receipts preserve the input ticket order.
         *
         * This is an exclusive destructive lifecycle transition: once batch
         * completion begins, every ticket is consumed even if a backend later
         * reports a fatal partial-reset error.  Callers must therefore validate
         * and release the complete model authority before invoking it.
         *
         * @param tickets Non-empty move-only ticket set captured before owner
         *                release; duplicate physical devices are rejected.
         * @return One complete reclamation receipt per input ticket.
         * @throws std::invalid_argument for an empty or duplicate-device batch.
         * @throws std::logic_error for a moved or consumed ticket.
         * @throws std::runtime_error for incomplete collective/context/runtime
         *         retirement or canonical allocation evidence.
         */
        [[nodiscard]] std::vector<DeviceMemoryReclamationReceipt>
        completeExclusiveModelRetirements(
            std::vector<ExclusiveModelRetirementTicket> &&tickets) const;

        /**
         * @brief Declare an immutable pinned-buffer identity without GPU work.
         *
         * Device-free graph-policy tests and model graph construction can own
         * this token before a backend context exists.  Production setup must
         * call @ref bindPinnedHostBuffer before capture; copy APIs reject an
         * unbound token.
         */
        [[nodiscard]] std::shared_ptr<PinnedHostTransferBuffer>
        declarePinnedHostBuffer(
            size_t bytes,
            DeviceId registration_device) const;

        /**
         * @brief Idempotently allocate a declared pinned-buffer identity.
         * @throws std::invalid_argument when identity is not GPU-valid.
         * @throws std::runtime_error for missing backend/allocation failure.
         */
        void bindPinnedHostBuffer(
            PinnedHostTransferBuffer &buffer) const;

        /**
         * @brief Allocate a model-lifetime host buffer for captured GPU DMA.
         *
         * Unlike tensor host pinning, this allocation is independent of tensor
         * coherence.  A host protocol may overwrite it between serial graph
         * replays without downloading the preceding device tensor generation.
         *
         * @param bytes Positive immutable capacity.
         * @param registration_device Exact CUDA/ROCm device/backend owner.
         * @return Shared RAII owner suitable for retention by graph families.
         * @throws std::invalid_argument for zero bytes or a non-GPU device.
         * @throws std::runtime_error when no backend/allocation is available.
         */
        [[nodiscard]] std::shared_ptr<PinnedHostTransferBuffer>
        allocatePinnedHostBuffer(
            size_t bytes,
            DeviceId registration_device) const;

        /**
         * @brief Allocate graph-private persistent device transport scratch.
         *
         * This setup-only operation is the device counterpart to
         * @ref allocatePinnedHostBuffer. The returned address and capacity never
         * change, so captured DMA and packet kernels may retain them. The buffer
         * has no tensor coherence state; ordering must remain entirely within the
         * exact retained stream/graph transaction.
         *
         * @param bytes Positive immutable allocation capacity.
         * @param device Exact CUDA/ROCm endpoint owning the bytes.
         * @return Shared RAII owner suitable for graph-family retention.
         */
        [[nodiscard]] std::shared_ptr<DeviceTransferBuffer>
        allocateDeviceTransferBuffer(
            size_t bytes, DeviceId device, bool peer_coherent = false) const;

        /**
         * @brief Allocate two shared slabs and partition them into exclusive slots.
         *
         * This is the canonical setup path for a family of concurrently runnable
         * transfer lanes.  It performs one pinned-host allocation and one device
         * allocation regardless of @p slice_count; every returned slice retains
         * both owners and names a disjoint region. No allocation, registration,
         * rebinding, or bounds decision remains for the live transfer path.
         *
         * @param bytes_per_slice Positive capacity required by every lane.
         * @param slice_count Positive number of independently runnable lanes.
         * @param device Exact GPU owning the registration and device slab.
         * @param host_access Required host backing; MPI lanes explicitly select CrossProcessReadable.
         * @return Exactly @p slice_count disjoint model-lifetime staging slices.
         * @throws std::invalid_argument for invalid geometry/device identity.
         * @throws std::overflow_error when the complete slab cannot be represented.
         * @throws std::runtime_error when either canonical allocation fails.
         */
        [[nodiscard]] std::vector<PersistentTransferStagingSlice>
        allocatePersistentTransferStagingSlices(
            size_t bytes_per_slice,
            size_t slice_count,
            DeviceId device,
            HostTransferAccess host_access = HostTransferAccess::ProcessLocal) const;

        /**
         * @brief Retain the exact mapped portion of an already-admitted staging slice.
         * @param staging Exclusive setup-owned slice, not its containing slab.
         * @return A bounded view sharing allocation/registration lifetime; no bytes are copied.
         * @throws std::invalid_argument for an incomplete staging owner.
         *
         * Graph service commands retain this view until their GPU receipt is
         * acquired. The public transfer authority alone may expose the private
         * slab offset; callers cannot accidentally submit an adjacent slice.
         */
        [[nodiscard]] std::shared_ptr<MappedHostTransferRegion> mappedStagingView(
            const PersistentTransferStagingSlice &staging) const;

        /**
         * @brief Price the exact independent native background stream population.
         * @param lane_count Positive physical concurrent lane count, independent of layers/graphs.
         * @param host Original rank CPU physical resource.
         * @param gpu Exact original GPU physical resource.
         * @return Existing conservative one-stream bounds summed under the original PMA owner.
         * @throws std::invalid_argument For zero/foreign resource geometry.
         * @throws std::overflow_error For an unrepresentable stream population quote.
         */
        [[nodiscard]] static PhysicalMemoryPlan persistentTransferExecutionLanesBOM(
            size_t lane_count,PhysicalMemoryResource host,PhysicalMemoryResource gpu);

        /**
         * @brief Materialize a bounded shared background execution-stream pool.
         *
         * One logical migration cycle may contain several projection, edge, and
         * remote-role operations. Those operations share the same cycle lane;
         * allocating a separate HIP/CUDA stream for every operation adds no
         * physical concurrency and makes setup scale with the logical graph.
         * This setup-only API creates exactly @p lane_count named background
         * streams and returns unforgeable handles that compatible operations
         * may share while retaining their own storage and completion events.
         *
         * Repeating the same @p pool_name/device identity reuses streams owned
         * by the worker context. No stream is created or selected in a live
         * transfer path.
         *
         * @param lane_count Positive physical participant/cycle concurrency.
         * @param device Exact CUDA/ROCm endpoint owning every stream.
         * @param pool_name Stable non-empty semantic pool identity.
         * @param original Exact prepared worker/PMA permit retaining this pool through all lane borrowers.
         * @return Exactly @p lane_count typed execution-lane handles.
         * @throws std::invalid_argument for invalid geometry or identity.
         * @throws std::runtime_error when any exact stream cannot materialize.
         */
        [[nodiscard]] std::vector<PersistentTransferExecutionLane>
        allocatePersistentTransferExecutionLanes(
            size_t lane_count,
            DeviceId device,
            const std::string &pool_name,
            const PreparedGPUContextUsePermit &original) const;

        /**
         * @brief Register an immutable caller-owned host region for captured DMA.
         *
         * This is the canonical bridge from a model-lifetime shared-memory
         * channel to the event-ordered pinned transfer APIs. No allocation or
         * payload copy occurs here.
         *
         * @param allocation Stable non-null host address.
         * @param bytes Positive immutable byte capacity.
         * @param registration_device Exact GPU/backend capturing the copies.
         * @param lifetime Owner that keeps the address mapped through unregister.
         */
        [[nodiscard]] std::shared_ptr<PinnedHostTransferBuffer>
        registerExternalPinnedHostBuffer(
            void *allocation,
            size_t bytes,
            DeviceId registration_device,
            std::shared_ptr<void> lifetime) const;

        /**
         * @brief Register shared external pages for arbitrary local endpoints.
         *
         * Devices may contain CPU, CUDA, ROCm, or any combination in any order.
         * A family with one declared GPU receives device-local registration;
         * portability is selected only when two or more declared endpoints in
         * that same backend need aliases. Duplicate/invalid devices and partial
         * backend registration fail atomically; successful teardown unregisters
         * every family before releasing @p lifetime. Arbitrary caller-owned
         * pages retain ProcessLocal access: registration alone is not proof of
         * their backing's cross-process readability.
         */
        [[nodiscard]] std::shared_ptr<MappedHostTransferRegion>
        registerExternalMappedHostRegion(
            void *allocation,
            size_t bytes,
            std::span<const DeviceId> devices,
            std::shared_ptr<void> lifetime) const;

        /**
         * @brief Allocate first-touched mapped pages for exact local GPUs.
         *
         * ProcessLocal preserves the existing native mapped/portable allocator
         * for one/same-family endpoints. CrossProcessReadable directly allocates
         * ordinary pages and registers those same pages for the original GPUs;
         * it never retries a native allocation or creates a bounce payload.
         * Mixed-backend local endpoints retain external registration as before.
         * The setup thread zeroes the
         * complete allocation, so Linux NUMA placement follows its established
         * affinity. Capacity is rounded to a system page. No allocation,
         * registration, or address change occurs after this method returns.
         *
         * @param bytes Positive minimum capacity.
         * @param devices Non-empty exact local GPU endpoint set.
         * @param host_access ProcessLocal preserves GPU-native allocation; CrossProcessReadable
         * allocates ordinary anonymous pages and registers those same pages with every GPU.
         * @return Immutable model-lifetime mapped-region authority.
         */
        [[nodiscard]] std::shared_ptr<MappedHostTransferRegion>
        allocateMappedHostRegion(
            size_t bytes,
            std::span<const DeviceId> devices,
            HostTransferAccess host_access = HostTransferAccess::ProcessLocal) const;

        /**
         * @brief Materialize one admitted CPU publication backing through native mapping.
         * @param root Immutable exact CPU/GPU publication declaration used by its BOM.
         * @param authority Sole rank-local physical-memory allocation issuer.
         * @return Region whose backing retains its own claim through final native retirement.
         * @throws std::logic_error If admission is absent or the owner line cannot fit.
         */
        [[nodiscard]] std::shared_ptr<MappedHostTransferRegion> allocateMappedHostRegion(
            const CPUMappedPublicationRoot &root,
            const std::shared_ptr<PhysicalMemoryAuthority> &authority) const;

        /**
         * @brief Materialize the fixed LocalReady page under its own staging authority.
         * @param root Original GPU consumer and private immutable ready-page owner.
         * @param authority Same admitted physical-memory authority as the original source.
         * @return Native mapped region retaining its CPU staging claim through final alias retirement.
         */
        [[nodiscard]] std::shared_ptr<MappedHostTransferRegion> allocateMappedHostRegion(
            const qwen4exp::PooledImmutableLocalHotReadyRoot &root,
            const std::shared_ptr<PhysicalMemoryAuthority> &authority) const;

        /**
         * @brief Return the exact page-rounded backing extent used by mapped-host allocation.
         * @param bytes Positive requested payload capacity.
         * @return Physical host bytes contributed to PMA before materialization.
         * @throws std::invalid_argument for zero bytes, or std::overflow_error for an unrepresentable extent.
         *
         * The allocator and BOM contributors share this geometry calculation;
         * it does not query free memory, admit capacity or maintain a ledger.
         */
        [[nodiscard]] static size_t mappedHostRegionAllocationBytes(size_t bytes);

        /**
         * @brief Materialize one PMA-admitted captured channel between two local GPUs.
         * @param authority Canonical rank-local physical memory ledger, never a private budget.
         * @param host_device CPU NUMA allocator charged for the mapped control/payload pages.
         * @param producer Exact rank-local GPU writing the slot.
         * @param producer_setup_stream Non-null stream initializing its private cursor.
         * @param consumer Distinct rank-local GPU consuming the slot.
         * @param consumer_setup_stream Non-null stream initializing its private cursor.
         * @param capacity Maximum single message extent; use the shared channel BOM in planning.
         * @return Complete owner or throw, rolling back every partial allocation/claim.
         *
         * This same-process API cannot express a remote rank. Initial cursor
         * publication joins the exact original setup streams at one bounded cold
         * boundary without creating auxiliary events before returning ready;
         * no stream/device synchronization or inference-time host wait occurs.
         * Caller establishes NUMA first-touch affinity before materialization.
         */
        [[nodiscard]] std::shared_ptr<CapturedTransferChannel> createCapturedTransferChannel(
            PhysicalMemoryAuthority &authority, DeviceId host_device,
            DeviceId producer, void *producer_setup_stream,
            DeviceId consumer, void *consumer_setup_stream, size_t capacity) const;
        /**
         * @brief Materialize only this original MPI rank's endpoint over authenticated same-node shared backing.
         * @param plan Same sealed original role/geometry value used before admission.
         * @param session Original model cohort; all ranks visit the same boundary in order.
         * @param local_authority Matching stage PMA on an endpoint rank; absent on uninvolved ranks.
         * @param local_setup_stream Exact local endpoint initialization stream; null only on uninvolved ranks.
         * @return This rank's channel owner, or null on uninvolved original ranks.
         *
         * Existing setup consensus surrounds claims, original shared-file creation/
         * first touch, local registration and cursor initialization. Only the source
         * writes initial shared control. All local graphs and original remote peers
         * must retire before the enclosing model owner releases these channels.
         * No GPU context is created from a remote ordinal and no native operation
         * allocates, registers or reads a host payload during replay.
         */
        [[nodiscard]] std::shared_ptr<CapturedTransferChannel> createRankCapturedTransferChannel(
            const CapturedTransferRankPlan &plan, const std::shared_ptr<CapturedTransferRankSession> &session,
            const std::shared_ptr<PhysicalMemoryAuthority> &local_authority, void *local_setup_stream) const;

        /** @brief Bind an original parent admission before submitting any endpoint.
         * @param channel Existing same-PMA physical owner, retained through native retirement.
         * @param original Existing parent's immutable generation/invocation, never a new counter.
         * @throws std::exception For stale, overlapping or terminal admission.
         */
        void beginCapturedTransferInvocation(const std::shared_ptr<CapturedTransferChannel> &channel,
            CapturedTransferInvocation original) const;
        /** @brief Retire the exact original admission after all original endpoint terminal joins.
         * @param channel Same original owner. @param original Same parent admission identity.
         * @return Completed or terminal Cancelled; neither outcome replaces the enclosing native proof.
         * @throws std::exception For foreign or missing admission.
         */
        [[nodiscard]] CapturedTransferInvocationRetirement finishCapturedTransferInvocation(const std::shared_ptr<CapturedTransferChannel> &channel,
            CapturedTransferInvocation original) const;
        /**
         * @brief Borrow actual consumer completion addresses without reading GPU state or adding storage.
         * @param binding Original prepared consumer payload binding, retained through native retirement.
         * @param stream Exact consuming participant stream; no operation is submitted here.
         * @return Read-only device receipt naming that same channel/message/cursor.
         */
        [[nodiscard]] CapturedTransferReceiveCompletion capturedReceiveCompletion(
            const CapturedTransferBinding& binding, void* stream) const;

        /** @brief Cancel an incomplete original admission without waiting for an absent device peer.
         * @param channel Same original owner. @param original Same active parent identity.
         * @return False for stale/foreign admission; true for an absorbing terminal publication.
         * @note Cancellation never clears endpoint state or makes the channel reusable.
         */
        bool cancelCapturedTransferInvocation(const std::shared_ptr<CapturedTransferChannel> &channel,
            CapturedTransferInvocation original) const;

        /**
         * @brief Freeze a captured message against retained graph-private device scratch.
         * @param channel Admitted local channel kept alive by the returned binding.
         * @param role Exact endpoint direction.
         * @param message Nonzero semantic key and exact byte extent, not full capacity.
         * @param storage Stable physical buffer belonging to the selected endpoint.
         * @param offset First byte of the bounded payload within that buffer.
         * @return Complete binding; invalid owner, role, device or bounds throw before enqueue.
         */
        [[nodiscard]] CapturedTransferBinding bindCapturedTransfer(
            std::shared_ptr<CapturedTransferChannel> channel, CapturedTransferEndpoint role,
            CapturedTransferMessage message, std::shared_ptr<DeviceTransferBuffer> storage,
            size_t offset = 0) const;

        /**
         * @brief Freeze a captured message against an already-resident tensor's physical owner.
         * @param channel Admitted channel retained until graph retirement.
         * @param role Exact producer or consumer endpoint.
         * @param message Exact captured role/geometry.
         * @param tensor Stable tensor view; its canonical physical owner is retained.
         * @param offset First physical payload byte, validated against owner storage.
         * @return Binding which rejects later storage rebinding rather than reusing a stale graph.
         */
        [[nodiscard]] CapturedTransferBinding bindCapturedTransfer(
            std::shared_ptr<CapturedTransferChannel> channel, CapturedTransferEndpoint role,
            CapturedTransferMessage message, std::shared_ptr<ITensor> tensor, size_t offset = 0) const;

        /** @brief Capture a message directly from an existing named workspace region.
         * @param channel Admitted local channel retained until graph retirement.
         * @param role Exact producer or consumer endpoint.
         * @param message Exact semantic key and positive physical extent.
         * @param storage Lease retaining the original workspace allocation and PMA claim.
         * @param offset First byte within the leased region, never the whole workspace.
         * @return Frozen binding; no raw unowned pointer or copied mailbox is accepted.
         *
         * The graph owns producer/consumer ordering. Keeping the allocation
         * alive does not authorize concurrent scratch reuse or a host state mirror.
         */
        [[nodiscard]] CapturedTransferBinding bindCapturedTransfer(
            std::shared_ptr<CapturedTransferChannel> channel, CapturedTransferEndpoint role,
            CapturedTransferMessage message, std::shared_ptr<const WorkspaceBufferLease> storage,
            size_t offset = 0) const;

        /**
         * @brief Bind original INT32 live rows without allocating a byte-count scalar.
         * @param capacity_binding Exact endpoint with the maximum physical payload extent.
         * @param row_storage Original retained INT32 tensor owning the stream-ordered live row count.
         * @param row_offset Byte offset of that INT32 scalar inside its original allocation.
         * @param row_bytes Positive immutable bytes per row, dividing the captured maximum.
         * @return Producer lowering or consumer agreement check in the existing acquire kernel.
         *
         * Producer snapshots checked rows*row_bytes once. Consumer acquires that
         * exact producer publication and checks its own freshly materialized rows
         * before any copy or model/KV consumer. Zero rows communicate metadata only.
         */
        [[nodiscard]] CapturedTransferBinding bindDeviceRowCountedTransfer(
            CapturedTransferBinding capacity_binding, std::shared_ptr<ITensor> row_storage,
            size_t row_offset, std::uint64_t row_bytes) const;

        /**
         * @brief Turn a fixed capacity binding into a GPU-counted message contract.
         * @param capacity_binding Fixed binding whose message extent bounds all future payloads.
         * @param extent_storage Retained eight-byte-aligned device workspace scalar.
         * @param extent_offset Offset of the uint64 byte count within that region.
         * @return Producer reads that count once; consumer writes the acquired producer count.
         * @throws std::exception for a counted input, foreign owner, overlap, or invalid extent.
         *
         * Capacity, pointer and extent authority are capture identity. A producer
         * may publish zero through the full capacity without recapture. A
         * consumer never independently chooses a size: its scalar is an output
         * of the authenticated publication, available to downstream graph nodes.
         * The graph orders the producer's scalar writer and all later readers.
         * There is no host readback, allocation, or second live count authority.
         */
        [[nodiscard]] CapturedTransferBinding bindDeviceCountedTransfer(
            CapturedTransferBinding capacity_binding,
            std::shared_ptr<const WorkspaceBufferLease> extent_storage,
            size_t extent_offset = 0) const;

        /** @brief Bind the same counted contract to retained graph-private device storage.
         * @param capacity_binding Exact positive capacity already bound to one channel endpoint.
         * @param extent_storage GPU-private scalar owner retained until graph retirement.
         * @param extent_offset Aligned uint64 byte-count location within that owner.
         * @return Producer-input or consumer-output binding with the same semantics as workspace counts.
         * @throws std::exception for wrong device/backend, insufficient capacity or payload overlap. */
        [[nodiscard]] CapturedTransferBinding bindDeviceCountedTransfer(
            CapturedTransferBinding capacity_binding,
            std::shared_ptr<DeviceTransferBuffer> extent_storage,
            size_t extent_offset = 0) const;

        /**
         * @brief Bind a counted message directly to an existing tensor's device scalar.
         * @param capacity_binding Original fixed-capacity endpoint binding, prepared before capture.
         * @param extent_tensor Tensor/view retaining the canonical physical count owner.
         * @param extent_offset Eight-byte-aligned physical offset of its uint64 byte scalar.
         * @return Frozen producer input or consumer publication, retaining the original allocation borrow.
         * @throws std::exception For absent/foreign storage, capture-time binding, bounds or alias failure.
         *
         * No scalar is copied or allocated. Submission acquires the producer's exact
         * tensor publication and publishes a consumer scalar on that same stream.
         * A fork must acquire a producer count as an explicit companion; a forked
         * receive count must share its destination tensor so the existing join
         * publishes both outputs together. Independent fork outputs need their own
         * paired publication contract and are rejected before submission.
         */
        [[nodiscard]] CapturedTransferBinding bindDeviceCountedTransfer(
            CapturedTransferBinding capacity_binding,
            std::shared_ptr<ITensor> extent_tensor,
            size_t extent_offset = 0) const;

        /**
         * @brief Bind an original GPU-authored source slice without packing or host observation.
         * @param capacity_binding Fixed positive wire maximum on a producer endpoint.
         * @param slice_tensor Tensor/view retaining its original canonical descriptor owner.
         * @param slice_offset Eight-byte-aligned physical offset of CapturedTransferSourceSlice.
         * @param source_span_bytes Exact readable source region from the binding's fixed payload base.
         * @param source_offset_origin Coordinate of that base in the original source descriptor; zero for relative slices.
         * @return Complete counted producer with acquired offset/length snapshots in its original channel cursor.
         * @throws std::exception For non-producer/count-rebinding, absent storage, invalid source/descriptor bounds or aliasing.
         *
         * The source span can exceed the wire maximum; it is not transmitted.
         * Each replay sends only the acquired live bytes, including zero. The
         * source and descriptor producers must precede this node and keep their
         * original allocation/geometry through retirement. Capture retains each
         * physical authority; replay never queries a registry or allocates scratch.
         */
        [[nodiscard]] CapturedTransferBinding bindDeviceSlicedTransfer(
            CapturedTransferBinding capacity_binding, std::shared_ptr<ITensor> slice_tensor,
            size_t slice_offset, size_t source_span_bytes, std::uint64_t source_offset_origin = 0) const;

        /**
         * @brief Guard a small fixed single-block producer transfer on a device-owned INT32 word.
         * @param fixed_producer_binding Original fixed-extent producer binding fitting in one CTA.
         * @param skip_word_tensor Canonical INT32 tensor retaining the device predicate storage.
         * @param skip_word_offset Four-byte-aligned physical offset of the skip predicate word.
         * @return Producer binding that skips channel acquire/copy/publish whenever `*skip_word != 0`.
         * @throws std::exception For non-producer, counted/large/sliced bindings, capture-time calls,
         *         foreign device/backend ownership, out-of-bounds offset, or payload overlap.
         */
        [[nodiscard]] CapturedTransferBinding bindConditionalCapturedTransfer(
            CapturedTransferBinding fixed_producer_binding, std::shared_ptr<ITensor> skip_word_tensor,
            size_t skip_word_offset) const;

        /**
         * @brief Record one complete acquire/copy/release DAG on an exact stream.
         * @param binding Immutable endpoint, storage owner and message geometry.
         * @param stream Exact non-null execution/capture stream for that GPU.
         * @throws std::exception on stale storage, foreign backend or failed native submission.
         *
         * No host protocol observation, reset, allocation, DMA queue substitution
         * or blocking synchronization is allowed. Tensor consumers receive the
         * canonical write publication after the same-stream message completes.
         */
        void enqueueCapturedTransfer(const CapturedTransferBinding &binding, void *stream) const;

        /**
         * @brief Record a same-role set of independent endpoints in bounded native packets.
         * @param bindings Frozen distinct original endpoints on one physical GPU.
         * @param stream Exact non-null execution/capture stream.
         * @throws std::exception Before submission for malformed/overlapping bindings;
         *         native submission failure is fatal to the enclosing transaction.
         *
         * Empty live messages still run their own acquire/publication protocol.
         * Only launch grouping changes; no host count read or new state is created.
         * Each consumer retains ordinary same-stream publication after acceptance.
         */
        void enqueueCapturedTransferBatch(std::span<const CapturedTransferBinding> bindings,
            void *stream) const;

        /**
         * @brief Pack multiple small same-channel fields into one single-RTT transfer message.
         * @param bindings Frozen bindings on the same channel, device, and endpoint role (1..8 fields).
         * @param packed_message Exact schema-qualified message identity covering sum(field bytes).
         * @param stream Exact non-null execution/capture stream.
         * @throws std::exception Before submission if any binding/owner/capacity is invalid;
         *         native submission failure is fatal.
         */
        void enqueueCapturedTransferPacked(std::span<const CapturedTransferBinding> bindings,
            CapturedTransferMessage packed_message, void *stream) const;

        /**
         * @brief Submit a complete captured exchange using frozen endpoint scheduling.
         * @param producers Complete same-device producer set, before all receives.
         * @param consumers Complete same-device consumer set on the same device.
         * @param scheduling Explicit immutable launch grouping, never inferred from counts.
         * @param stream Exact non-null capture/execution stream.
         * @throws std::exception If either complete phase is invalid before any enqueue.
         *
         * Both policies validate all original endpoints, aliases and publications
         * first. Individual retains original endpoint order; Batched groups only
         * independent same-role endpoints. No native failure is retried.
         */
        void enqueueCapturedExchange(std::span<const CapturedTransferBinding> producers,
            std::span<const CapturedTransferBinding> consumers,
            CapturedTransferEndpointScheduling scheduling, void *stream) const;

        /**
         * @brief Enqueue a complete forked exchange without premature output publication.
         * @param producers Retained sends, all reading the acquired canonical owner.
         * @param consumers Retained receives, all writing the disjoint destination owner.
         * @param input Exact producer/event proof acquired by the auxiliary stream.
         * @param output Canonical receive owner prepared on that same device.
         * @param scheduling Explicit graph-bound policy; both phases validate before either is submitted.
         * @throws std::exception For empty/inconsistent endpoints, stale storage or submission failure.
         *
         * Only the paired collective fork/join owner calls this boundary. Sends
         * precede receives on input.consumerStream(); their channel epochs remain
         * device-owned. The enclosing join records the completion event, waits on
         * it from the canonical graph stream, then publishes output there. No
         * auxiliary-stream publication enters the main-stream capture ledger.
         */
        void enqueueForkedCapturedExchange(
            std::span<const CapturedTransferBinding> producers,
            std::span<const CapturedTransferBinding> consumers,
            const AcquiredDeviceTransferInput &input, ITensor *output,
            CapturedTransferEndpointScheduling scheduling) const;

        /**
         * @brief Allocate one native mapped slab and partition exclusive slots.
         *
         * High-cardinality retained transfer protocols need one independently
         * writable mapped region per command slot, but a native CUDA/HIP host
         * allocation per slot makes setup scale with the logical edge graph.
         * This setup-only operation performs exactly one backend allocation for
         * @p device and returns page-aligned child regions that retain the slab.
         * No returned address can overlap another slice, and no registration,
         * allocation, or rebinding remains for the live transfer path.
         *
         * @param bytes_per_slice Positive payload capacity of every slot.
         * @param slice_count Positive number of independently writable slots.
         * @param device Exact CUDA/ROCm endpoint receiving every mapped alias.
         * @return Exactly @p slice_count disjoint mapped regions.
         * @throws std::invalid_argument for invalid geometry or endpoint.
         * @throws std::overflow_error when the complete slab cannot be represented.
         * @throws std::runtime_error when the canonical mapped allocation fails.
         */
        [[nodiscard]] std::vector<std::shared_ptr<MappedHostTransferRegion>>
        allocateMappedHostTransferSlices(
            size_t bytes_per_slice,
            size_t slice_count,
            DeviceId device) const;

        /**
         * @brief Create a model-owned arena for high-cardinality mapped state.
         *
         * The endpoint set is frozen once. Mapped backing regions are created
         * lazily during setup as slices are declared and remain stable until
         * the arena and all returned slices have been retired.
         *
         * @param devices Non-empty exact local GPU endpoint set.
         * @return Empty arena with immutable endpoint identity.
         */
        [[nodiscard]] std::shared_ptr<MappedHostTransferArena>
        createMappedHostArena(std::span<const DeviceId> devices) const;
        /**
         * @brief Bind an exact declared arena to its original admitted physical authority.
         * @param devices Exact local GPU aliases, authenticated by original setup.
         * @param authority Same original rank-local PMA, already containing backingBytes(requests).
         * @param requests Complete allocation sequence, immutable before any native creator.
         * @return Arena whose native page backing retains its sole claim through the last slice.
         * @throws std::invalid_argument For invalid declaration or missing authority.
         * @throws std::logic_error For an authority not admitted for every endpoint.
         */
        [[nodiscard]] std::shared_ptr<MappedHostTransferArena> createMappedHostArena(
            std::span<const DeviceId> devices, std::shared_ptr<PhysicalMemoryAuthority> authority,
            std::span<const MappedHostTransferArena::AllocationRequest> requests) const;

        /**
         * @brief Bind one mapped acquire edge for a fused packet kernel.
         *
         * This setup-only method resolves an exact stable device alias without
         * enqueueing work. It is intentionally narrower than exposing
         * MappedHostTransferRegion::deviceAlias to packet code: the returned
         * type proves bounds, alignment, backend ownership, endpoint identity,
         * positive value, and native system-scope timeline capability.
         */
        [[nodiscard]] MappedTimelineKernelWait64Binding
        bindMappedTimelineKernelWait64(
            const MappedHostTransferRegion &region,
            size_t signal_offset,
            std::uint64_t value,
            DeviceId device) const;

        /**
         * @brief Bind one mapped release edge for a fused packet kernel.
         *
         * The binding performs no stream operation or synchronization. Its
         * immutable address/value pair becomes complete graph capture identity
         * for a backend packet kernel that issues the final system-release store.
         */
        [[nodiscard]] MappedTimelineKernelPublish64Binding
        bindMappedTimelineKernelPublish64(
            const MappedHostTransferRegion &region,
            size_t signal_offset,
            std::uint64_t value,
            DeviceId device) const;

        /**
         * @brief Enqueue one 64-bit mapped timeline wait on an exact GPU stream.
         * @param region Canonically mapped shared pages.
         * @param signal_offset Aligned byte offset of the 64-bit signal word.
         * @param value Positive monotonic value to await using unsigned GEQ.
         * @param device Exact local GPU interpreting the region alias.
         * @param stream Exact non-null consumer stream.
         */
        void enqueueMappedTimelineWait64(
            const MappedHostTransferRegion &region,
            size_t signal_offset,
            std::uint64_t value,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Enqueue one fenced 64-bit mapped timeline publication.
         *
         * Publication occurs after all preceding packet writes/copies on the
         * same stream and never waits or synchronizes the host.
         */
        void enqueueMappedTimelinePublish64(
            const MappedHostTransferRegion &region,
            size_t signal_offset,
            std::uint64_t value,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Enqueue mapped shared-page bytes into stable tensor storage.
         *
         * This is the bulk-payload companion to @ref enqueueMappedTimelineWait64.
         * The caller first orders @p stream after the producer's mapped timeline
         * word, then calls this method to let the backend DMA engine read the
         * already mapped host pages. No registration, allocation, host wait,
         * or stream synchronization occurs here, so the copy is safe to retain
         * as a node in a captured transaction.
         *
         * @param region Canonically mapped shared-page owner.
         * @param source_offset Byte offset within @p region.
         * @param destination Tensor with preallocated storage on @p device.
         * @param destination_offset Byte offset within @p destination.
         * @param bytes Positive byte count contained by both regions.
         * @param device Exact GPU owning the mapped alias.
         * @param stream Exact non-null consumer stream.
         * @throws std::invalid_argument or std::out_of_range for bad geometry.
         * @throws std::runtime_error for residency/backend/enqueue failures.
         */
        void enqueueMappedHostToDevice(
            const MappedHostTransferRegion &region,
            size_t source_offset,
            ITensor *destination,
            size_t destination_offset,
            size_t bytes,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Enqueue mapped shared pages into graph-private device scratch.
         *
         * No tensor publication is needed or permitted: @p destination is a
         * transport-local buffer whose producer and consumers are ordered by the
         * enclosing exact stream. The method performs no allocation, host wait,
         * registration, or synchronization and is safe during native capture.
         */
        void enqueueMappedHostToDevice(
            const MappedHostTransferRegion &region,
            size_t source_offset,
            DeviceTransferBuffer &destination,
            size_t destination_offset,
            size_t bytes,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Publish one tensor producer frontier for auxiliary transfer streams.
         *
         * The tensor is validated against @p producer_stream using the ordinary
         * graph dependency ledger. TransferEngine then records @p event on that
         * same stream and returns a token that can be acquired by any number of
         * same-device transfer lanes. No host wait, synchronization, allocation,
         * or tensor-authority mutation occurs.
         *
         * @param source Tensor read by the later asynchronous transfer.
         * @param device Exact GPU owning both producer and consumer streams.
         * @param producer_stream Exact tensor-producing graph stream.
         * @param event Setup-owned event retained with the graph transaction.
         * @return Unforgeable producer-event publication token.
         * @throws std::invalid_argument for incomplete identity.
         * @throws std::runtime_error when residency or event recording fails.
         */
        [[nodiscard]] DeviceTransferInputFork recordDeviceInputFork(
            ITensor *source,
            DeviceId device,
            void *producer_stream,
            void *event) const;

        /**
         * @brief Acquire a packet and bounded companion before one ready event.
         * @param sources Explicit one/two-operand declaration; canonical aliases are rejected.
         * @param device Exact GPU owning both operands.
         * @param producer_stream Canonical producer frontier for every operand.
         * @param event Existing retained event; recorded only after every input validates.
         * @return Fork authenticating both canonical owners, without hot allocation.
         * @throws std::exception For missing, stale, foreign or not-ready operands before event record.
         */
        [[nodiscard]] DeviceTransferInputFork recordDeviceInputFork(
            const DeviceTransferForkSources &sources,
            DeviceId device,
            void *producer_stream,
            void *event) const;

        /**
         * @brief Acquire a published tensor frontier on one auxiliary stream.
         *
         * The backend wait is enqueued without blocking the host. Successful
         * return is the only contract accepted by the fork-aware DMA overload;
         * callers cannot pass the producer token directly or choose a different
         * stream after acquisition.
         *
         * @param publication Producer token returned by recordDeviceInputFork().
         * @param consumer_stream Exact non-null auxiliary transfer stream.
         * @return Unforgeable input token bound to @p consumer_stream.
         * @throws std::invalid_argument for incomplete or mismatched identity.
         * @throws std::runtime_error when the backend rejects the event wait.
         */
        [[nodiscard]] AcquiredDeviceTransferInput acquireDeviceInputFork(
            const DeviceTransferInputFork &publication,
            void *consumer_stream) const;

        /**
         * @brief Enqueue event-acquired tensor bytes into mapped shared pages.
         *
         * Unlike the ordinary tensor overload, this method does not attempt a
         * second coherence join on the auxiliary stream. @p source already
         * proves that its embedded stream acquired the canonical producer event;
         * that same stream is used for the D2H submission and is not separately
         * supplied by the caller.
         *
         * @param source Event-acquired tensor/stream authority.
         * @param source_offset Byte offset within the tensor owner.
         * @param region Canonically mapped shared-page destination.
         * @param destination_offset Byte offset within @p region.
         * @param bytes Positive byte count contained by both storage owners.
         * @throws std::invalid_argument, std::out_of_range, or std::runtime_error
         *         when identity, bounds, backend, or enqueue validation fails.
         */
        void enqueueDeviceToMappedHost(
            const AcquiredDeviceTransferInput &source,
            size_t source_offset,
            const MappedHostTransferRegion &region,
            size_t destination_offset,
            size_t bytes) const;

        /**
         * @brief Enqueue stable tensor bytes into mapped shared pages.
         *
         * This is the producer-side bulk-payload companion to
         * @ref enqueueMappedTimelinePublish64. The caller publishes the mapped
         * timeline only after this copy on the same stream, which gives a remote
         * heterogeneous consumer one release/acquire edge covering every payload
         * byte. The method never waits for host visibility or synchronizes.
         *
         * @param source Tensor resident on @p device.
         * @param source_offset Byte offset within @p source.
         * @param region Canonically mapped shared-page destination owner.
         * @param destination_offset Byte offset within @p region.
         * @param bytes Positive byte count contained by both regions.
         * @param device Exact source GPU and mapped-alias identity.
         * @param stream Exact non-null producer stream.
         * @throws std::invalid_argument or std::out_of_range for bad geometry.
         * @throws std::runtime_error for residency/backend/enqueue failures.
         */
        void enqueueDeviceToMappedHost(
            ITensor *source,
            size_t source_offset,
            const MappedHostTransferRegion &region,
            size_t destination_offset,
            size_t bytes,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Bind exact pre-existing source and mapped destination storage before capture.
         * @param source Original graph tensor whose producer remains a graph dependency.
         * @param region Original registered packet owner.
         * @param destination_offset Offset of the payload within the registered owner.
         * @param bytes Exact positive size of one admitted live copy.
         * @param device GPU owning the original source and registration.
         * @return Storage binding for the native graph copy node.
         * @throws std::exception When ownership, registration, or the transfer extent is invalid.
         */
        [[nodiscard]] DeviceToMappedHostCopy prepareDeviceToMappedHostCopy(
            ITensor& source, const MappedHostTransferRegion& region,
            std::size_t destination_offset, std::size_t bytes, DeviceId device) const;

        /**
         * @brief Bind the same exact copy contract for pre-existing transport scratch.
         * @param source Original device transfer storage and backend owner.
         * @param region Original registered packet owner.
         * @param destination_offset Offset of the payload within the registered owner.
         * @param bytes Exact positive size of one admitted live copy.
         * @return Storage binding for the native graph copy node.
         * @throws std::exception When ownership, registration, or the transfer extent is invalid.
         */
        [[nodiscard]] DeviceToMappedHostCopy prepareDeviceToMappedHostCopy(
            const DeviceTransferBuffer& source, const MappedHostTransferRegion& region,
            std::size_t destination_offset, std::size_t bytes) const;

        /**
         * @brief Enqueue graph-private device scratch into mapped shared pages.
         *
         * The caller publishes a mapped timeline word only after this operation
         * on the same exact stream. Bounds and backend ownership are checked here;
         * no tensor coherence, event, allocation, wait, or synchronization occurs.
         */
        void enqueueDeviceToMappedHost(
            const DeviceTransferBuffer &source,
            size_t source_offset,
            const MappedHostTransferRegion &region,
            size_t destination_offset,
            size_t bytes,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Enqueue immutable infrastructure bytes into mapped host pages.
         *
         * Expert residency banks are model-lifetime device allocations rather
         * than tensors. This narrow infrastructure boundary validates their
         * explicit capacity and routes the copy through backend asynchronous
         * DMA on the exact caller-owned stream. It never allocates, waits,
         * synchronizes, or launches a compute kernel that can occupy inference
         * compute units.
         */
        void enqueuePersistentDeviceRegionToMappedHost(
            const void *source,
            size_t source_capacity,
            size_t source_offset,
            const MappedHostTransferRegion &destination,
            size_t destination_offset,
            size_t bytes,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Enqueue mapped host pages into immutable infrastructure storage.
         *
         * The destination is a setup-owned inactive residency bank with an
         * explicit byte capacity. Publication remains the caller's separate
         * event-ordered RCU operation; this method performs only one bounded
         * asynchronous H2D DMA on @p stream.
         */
        void enqueueMappedHostToPersistentDeviceRegion(
            const MappedHostTransferRegion &source,
            size_t source_offset,
            void *destination,
            size_t destination_capacity,
            size_t destination_offset,
            size_t bytes,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Copy persistent infrastructure bytes through a progress kernel.
         *
         * Expert residency banks are immutable for their published RCU epoch
         * but are not tensors or DeviceTransferBuffers. This narrow overload is
         * their explicit infrastructure boundary: @p source_capacity provides
         * bounds, the caller retains the bank until the completion event, and
         * TransferEngine validates the mapped registration/device identity
         * before asking the backend to launch on the exact stream. The method
         * never allocates, waits, synchronizes, or substitutes copy-engine DMA.
         *
         * @param source Stable base address of an immutable device region.
         * @param source_capacity Complete byte capacity of that region.
         * @param source_offset Byte offset of the copied subregion.
         * @param destination Registered mapped-host destination authority.
         * @param destination_offset Byte offset within @p destination.
         * @param bytes Positive byte count contained by both regions.
         * @param device Exact source GPU and mapped alias address space.
         * @param stream Exact non-null latency-critical compute stream.
         */
        /** @brief One bounded persistent-device to mapped-host copy segment. */
        struct MappedHostCopyBatchItem
        {
            const void *source = nullptr;
            size_t source_capacity = 0u;
            size_t source_offset = 0u;
            size_t destination_offset = 0u;
            size_t bytes = 0u;
        };

        /**
         * @brief Copy up to six bounded persistent device subregions into one
         *        mapped host region and release-publish one 64-bit timeline
         *        word in a single kernel launch.
         */
        void enqueuePersistentDeviceRegionsToMappedHostAndPublishByKernel(
            const MappedHostCopyBatchItem *items,
            size_t item_count,
            const MappedHostTransferRegion &destination,
            const MappedHostTransferRegion &publication_region,
            size_t publication_offset,
            uint64_t publication_value,
            DeviceId device,
            void *stream) const;

        void enqueuePersistentDeviceRegionToMappedHostByKernel(
            const void *source,
            size_t source_capacity,
            size_t source_offset,
            const MappedHostTransferRegion &destination,
            size_t destination_offset,
            size_t bytes,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Copy either direction between bounded device scratch and mapped pages using a GPU kernel.
         * @param lane Prepared function/stream lifetime on the exact owning GPU.
         * @param direction Explicit source/destination direction; never inferred from pointer values.
         * @param device_region Graph-private immutable device-buffer owner.
         * @param device_offset First device byte in the transfer.
         * @param mapped_region Registered mapped-page owner retained through completion.
         * @param mapped_offset First mapped byte in the transfer.
         * @param bytes Positive byte extent contained by both owners.
         * @throws std::exception for invalid ownership, bounds or native launch failure.
         *
         * The lane proves module preparation happened before capture. This is
         * the explicit compute-kernel mechanism on both GPU backends, not the
         * backend-selected background DMA/progress policy. There is no copying
         * fallback, allocation, event wait or coherence mutation inside it.
         */
        void enqueueMappedKernelCopy(const PersistentTransferExecutionLane &lane,
            MappedTransferDirection direction, DeviceTransferBuffer &device_region, size_t device_offset,
            const MappedHostTransferRegion &mapped_region, size_t mapped_offset, size_t bytes) const;

        /**
         * @brief Submit a prepared background copy independently of peer-held work.
         * @param lane Unforgeable setup-owned stream and prepared-kernel lease.
         * @param direction Immutable direction of the command.
         * @param device_region Stable device source or inactive destination.
         * @param device_capacity Exact capacity of the device allocation.
         * @param device_offset First byte within the device allocation.
         * @param mapped_region Registered host storage and exact device alias.
         * @param mapped_offset First byte within the mapped storage.
         * @param bytes Positive extent contained by both storage owners.
         * @throws std::invalid_argument for missing ownership or wrong direction.
         * @throws std::out_of_range for a region-boundary violation.
         * @throws std::runtime_error for backend identity or submission failure.
         *
         * Native queues may alias despite logically independent streams. The
         * backend owns its proven progress implementation: a bounded kernel on
         * CUDA, native DMA on HIP. Maintenance never retries another transport,
         * joins inference, allocates storage, or publishes residency by itself.
         * The caller retains both regions until the exact terminal event.
         */
        void enqueueBackgroundMappedCopy(
            const PersistentTransferExecutionLane &lane,
            MappedTransferDirection direction,
            void *device_region,
            size_t device_capacity,
            size_t device_offset,
            const MappedHostTransferRegion &mapped_region,
            size_t mapped_offset,
            size_t bytes) const;

        /**
         * @brief Submit a CPU-edge copy through the same native background authority.
         * @param lane Prepared exact-device maintenance stream lease.
         * @param direction Copy direction, independent of expert tensor format.
         * @param device_region Immutable source or inactive destination allocation.
         * @param device_capacity Exact device allocation capacity.
         * @param device_offset First device byte to copy.
         * @param staging Exclusive setup-owned host/device staging slice.
         * @param staging_offset First host byte inside this slice, not its parent slab.
         * @param bytes Positive bounded copy extent.
         * @param error Optional precise validation or native submission failure.
         * @return Whether the native enqueue succeeded; never retries another path.
         *
         * Compound repack callers must record their terminal event even on false:
         * an earlier kernel may already be queued. This non-throwing boundary
         * preserves that ownership rule without duplicating backend dispatch.
         */
        [[nodiscard]] bool enqueueBackgroundStagingCopy(
            const PersistentTransferExecutionLane &lane,
            MappedTransferDirection direction,
            void *device_region,
            size_t device_capacity,
            size_t device_offset,
            const PersistentTransferStagingSlice &staging,
            size_t staging_offset,
            size_t bytes,
            std::string *error = nullptr) const noexcept;

        /**
         * @brief Cold-allocate and initialize a device-owned cursor array once.
         * @param capacity Positive physical-inbox count, not topology slot count.
         * @param device Exact local GPU owning this service.
         * @param stream Exact setup stream; consumers must join its setup event.
         * @return Persistent initialized cursor storage; no public reset operation.
         * @throws std::invalid_argument for invalid capacity, device or stream.
         * @throws std::logic_error if invoked during captured execution.
         * @throws std::runtime_error when the backend rejects initialization.
         */
        [[nodiscard]] std::shared_ptr<DeviceTransferBuffer> allocateMappedTransferServiceCursors(
            size_t capacity, DeviceId device, void *stream) const;

        /**
         * @brief Record when an inference graph starts or ends.
         * @param wake Word in the memory of the executing GPU, retained by one transfer epoch.
         * @param value InferenceActive at the root or InferenceComplete at the terminal.
         * @param stream Exact capture stream of that GPU.
         * @throws std::invalid_argument for incomplete ownership or invalid state.
         * @throws std::runtime_error for native launch failure.
         */
        void enqueueMappedTransferWakeState(
            DeviceTransferBuffer &wake, MappedTransferWakeState value, void *stream) const;

        /**
         * @brief Submit a bounded resumable worker through the transfer authority.
         * @param inbox Mapped slab of mappedTransferServiceInboxBytes(): commands, completion records, doorbell.
         * @param cursors Device-only array whose extent defines physical capacity.
         * @param maximum_bytes Immutable admitted extent limit per command.
         * @param wake Word of the epoch. A captured worker leaves when its graph has ended, a finite
         *        pass leaves when a graph runs, so both never share the processor left free for them.
         * @param run Explicit captured-interval or finite-pass lifetime.
         * @param stream Exact prepared auxiliary or idle execution stream.
         * @throws std::invalid_argument for mismatched endpoint, bounds or lifetime.
         * @throws std::runtime_error for native launch failure.
         */
        void enqueueMappedTransferService(
            const MappedHostTransferRegion &inbox,
            DeviceTransferBuffer &cursors, size_t maximum_bytes,
            const DeviceTransferBuffer *wake,
            MappedTransferServiceRun run, void *stream) const;

        /**
         * @brief Record the claim half of a mapped transfer progress branch.
         *
         * The mapped command array, device claim storage, geometry, and exact
         * primary stream are setup-stable capture identity. No command is
         * inspected on the host; the kernel snapshots every slot into ordinary
         * device memory before the graph forks to its auxiliary branch.
         *
         * @param mapped_region Owner of the command host pages.
         * @param command_offset First command byte in @p mapped_region.
         * @param claims Persistent device array with @p slot_capacity entries.
         * @param slot_capacity Positive immutable number of parallel slots.
         * @param device Exact local GPU interpreting every embedded address.
         * @param stream Exact non-null primary capture stream.
         */
        void enqueueMappedTransferProgressClaims(
            const MappedHostTransferRegion &mapped_region,
            size_t command_offset,
            DeviceTransferBuffer &claims,
            size_t slot_capacity,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Record the copy half of a mapped transfer progress branch.
         *
         * The copy kernel consumes the already-snapshotted claim array on the
         * exact auxiliary capture stream, skips idle generations, and publishes
         * completions through system-visible mapped pages. The operation never
         * allocates, waits, synchronizes, or substitutes a host/DMA transfer.
         *
         * @param claims Persistent device claims produced by the primary stream.
         * @param mapped_region Owner of the completion host pages.
         * @param completion_offset First completion byte in @p mapped_region.
         * @param slot_capacity Positive immutable number of parallel slots.
         * @param maximum_bytes Positive per-slot payload limit.
         * @param device Exact local GPU interpreting every embedded address.
         * @param stream Exact non-null auxiliary capture stream.
         */
        void enqueueMappedTransferProgressCopies(
            const DeviceTransferBuffer &claims,
            const MappedHostTransferRegion &mapped_region,
            size_t completion_offset,
            size_t slot_capacity,
            size_t maximum_bytes,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Build a retained graph from fragments and native timeline nodes.
         *
         * This setup-only operation is the graph counterpart of the direct
         * enqueue APIs. It resolves exact aliases through registered regions,
         * validates device/backend ownership, and asks the graph backend to
         * create explicit device-owned timeline nodes. Scalar stream wait/write
         * calls are never captured because their retention semantics differ by
         * backend.
         *
         * @param destination Empty graph owner for the exact @p device.
         * @param ordered_steps Non-empty producer-to-consumer transaction.
         * @param device Planner-selected GPU owning every fragment/node.
         * @throws std::invalid_argument for incomplete or mismatched bindings.
         * @throws std::runtime_error when native graph lowering fails.
         */
        void buildMappedTimelineTransaction(
            IGPUGraphCapture &destination,
            std::span<const MappedTimelineTransactionStep> ordered_steps,
            DeviceId device) const;

        /**
         * @brief Enqueue a fixed pinned-host region into stable tensor storage.
         *
         * The copy uses @p stream exactly and never allocates, waits, or
         * synchronizes.  During graph capture the destination publication is
         * recorded in the capture dependency ledger; outside capture it gains
         * the ordinary exact producer event.  The caller must retain
         * @p pinned_source until the graph/batch completion event has fired.
         *
         * @param pinned_source Typed backend-pinned source owner.
         * @param source_offset Byte offset within @p pinned_source.
         * @param destination Tensor with preallocated storage on @p device.
         * @param destination_offset Byte offset within @p destination.
         * @param bytes Positive byte count contained by both regions.
         * @param device Exact GPU on which the destination resides.
         * @param stream Exact non-null copy/consumer stream.
         * @throws std::invalid_argument or std::out_of_range for bad geometry.
         * @throws std::runtime_error for residency/backend/enqueue failures.
         */
        void enqueuePinnedHostToDevice(
            const PinnedHostTransferBuffer &pinned_source,
            size_t source_offset,
            ITensor *destination,
            size_t destination_offset,
            size_t bytes,
            DeviceId device,
            void *stream) const;

        /**
         * @brief Enqueue stable tensor bytes into a fixed pinned-host region.
         *
         * This is the D2H companion to @ref enqueuePinnedHostToDevice.  It
         * joins the tensor producer to @p stream, submits one asynchronous
         * copy, and leaves host visibility to the enclosing graph/batch event.
         * It never waits or synchronizes.
         *
         * @param source Tensor resident on @p device.
         * @param source_offset Byte offset within @p source.
         * @param pinned_destination Typed backend-pinned destination owner.
         * @param destination_offset Byte offset within the pinned allocation.
         * @param bytes Positive byte count contained by both regions.
         * @param device Exact source GPU and registration identity.
         * @param stream Exact non-null producer/copy stream.
         * @throws std::invalid_argument or std::out_of_range for bad geometry.
         * @throws std::runtime_error for residency/backend/enqueue failures.
         */
        void enqueueDeviceToPinnedHost(
            ITensor *source,
            size_t source_offset,
            const PinnedHostTransferBuffer &pinned_destination,
            size_t destination_offset,
            size_t bytes,
            DeviceId device,
            void *stream) const;

        // ========================================================================
        // Plan: pure logic — determines HOW to transfer. No side effects.
        // ========================================================================

        /// Determine the transfer method for moving data between devices.
        /// This is a pure function: no state, no side effects, fully testable.
        static TransferMethod planTransfer(DeviceId src, DeviceId dst, MemoryResidency residency);

        /// Human-readable description of a transfer plan (for --explain-placement).
        static std::string describeTransferPlan(DeviceId src, DeviceId dst, MemoryResidency residency);

        // ========================================================================
        // Execute: actually moves data.
        // ========================================================================

        /// Execute a planned transfer using the given request.
        /// Dispatches to the correct IBackend based on TransferMethod.
        TransferResult execute(const TransferRequest &request);

        // ========================================================================
        // High-level API: operates on TensorBase directly.
        // ========================================================================

        /// Upload tensor data from host to target device.
        /// Updates TensorCoherenceState appropriately.
        TransferResult upload(TensorBase *tensor, DeviceId target_device);

        /**
         * @brief Publish one original raw GPU weight with its persistent allocation claim.
         * @param tensor Original host-backed owner, not a view or preallocated GPU root.
         * @param original Borrow of the original rank worker and its admitted PMA.
         * @param owner Persistent primary or additional model weight declaration.
         * @param exactStream That worker's exact non-null setup stream, outside capture.
         * @details The canonical tensor retains the exact lease until native free.
         * This setup operation rejects migration, rewrites and foreign claims.
         */
        void admitAndUploadRawGPUWeight(TensorBase &tensor, const PreparedGPUContextUsePermit &original,
            PhysicalMemoryOwner owner, void *exactStream);

        /**
         * @brief Allocate one exact device-only activation root, zero and event-publish it on its original setup stream.
         * @param shape Complete native root shape; positive dimensions with representable byte extent.
         * @param type Original FP32 activation or INT32 packed/control storage type.
         * @param original Native context permit with the admitted ActivationArena bill.
         * @param exactStream Original worker setup stream. Must be called on that worker before capture.
         * @return Immutable storage placement with mutable device contents and no host backing.
         */
        [[nodiscard]] std::shared_ptr<TensorBase> admitGPUActivationRoot(
            const std::vector<std::size_t> &shape, TensorType type, const PreparedGPUContextUsePermit &original, void *exactStream);

        /** @brief Declare a device-only arena root, without allocation or contents publication.
         * @details The first physical allocation claims the declared PMA, and native free precedes release.
         * The producer must initialize any readable extent and publish on its exact stream.
         */
        [[nodiscard]] static std::shared_ptr<TensorBase> declareGPUActivationRoot(
            const std::vector<std::size_t> &shape, TensorType type, DeviceId device,
            const std::shared_ptr<PhysicalMemoryAuthority> &memory);

        /**
         * @brief Authenticate a borrowed live activation against its original PMA and exact device.
         * @param tensor Already admitted native root, not a logical view.
         * @param memory Original physical authority, never a parallel receipt.
         * @param device Exact device that owns the activation.
         */
        void requireGPUActivationRoot(const TensorBase &tensor, const PhysicalMemoryAuthority &memory, DeviceId device) const;

        /// Download tensor data from device to host.
        /// Updates TensorCoherenceState appropriately.
        TransferResult download(TensorBase *tensor);

        /**
         * @brief Move an activation tensor to a pipeline stage's device.
         *
         * The service selects the authoritative source, performs the required
         * transport, promotes the destination storage into the tensor's primary
         * device slot, and publishes destination ownership. Callers must not
         * repair or restate coherence after this method returns.
         * Same-vendor GPU movement is asynchronous: the destination event
         * certifies receipt and consumers must use the tensor input contract.
         *
         * @param tensor Tensor whose activation storage is being moved.
         * @param target_device Destination CPU or GPU.
         * @param bytes_override Optional active prefix in bytes. Zero moves the
         *        tensor's complete allocation.
         */
        TransferResult transferActivation(
            TensorBase *tensor,
            DeviceId target_device,
            size_t bytes_override = 0);

        /// @brief Copy activation data from one tensor INTO another tensor's buffer on
        /// dst_device, choosing the optimal transport automatically:
        ///   - same physical GPU            → device-to-device copy (intra-VRAM)
        ///   - same-vendor, different GPU   → peer copy (NCCL/RCCL or peer DMA)
        ///   - cross-vendor GPU (CUDA↔ROCm) → host-staged bounce (no direct path)
        ///   - source on host / mapped       → direct H2D (or host memcpy for mapped)
        /// On success, dst becomes authoritative on dst_device.
        ///
        /// Unlike transferActivation() (which moves a single tensor between
        /// devices), this performs a tensor→tensor copy where source and
        /// destination are distinct buffers. Used for the PP hidden-state
        /// handoff, where the producer's output must land in the consumer
        /// graph's working buffer without a redundant device→host→device trip.
        /// GPU copies acquire the source event before submission, extend its
        /// lifetime through the read, and publish the exact receiving stream.
        /// Same-vendor GPU paths never block for device completion. Both tensor
        /// owners must remain alive until their published events have completed.
        /// A GPU-to-CPU boundary imports the original producer event and completes
        /// exactly the requested prefix into the existing destination bank before
        /// returning. The source remains GPU-authoritative; this copy does not
        /// publish its complete host mirror as current.
        /// @param src Tensor owning the published source generation.
        /// @param dst Tensor receiving the active bytes.
        /// @param dst_device Exact CPU/GPU destination.
        /// @param bytes Extent within both physical allocations.
        /// @return Submission result; device completion is carried by tensors.
        TransferResult copyActivation(TensorBase *src, TensorBase *dst,
                                      DeviceId dst_device, size_t bytes);

        /** @brief Prepare a direct physical peer edge over existing admitted tensor storage.
         * @param source Strong original source storage owner. @param destination Strong destination owner.
         * @param source_device Exact physical source. @param destination_device Exact physical destination.
         * @param destination_stream Destination original worker stream, never null.
         * @return Frozen copy capability; retain it until every recording/replay graph retires.
         * @throws std::exception For capture-time preparation, unavailable directed peer access,
         * missing storage/publication, foreign stream or unsupported backend. No alternate path is tried.
         */
        [[nodiscard]] PreparedDevicePeerCopy prepareDevicePeerCopy(std::shared_ptr<TensorBase> source,
            std::shared_ptr<TensorBase> destination,DeviceId source_device,DeviceId destination_device,
            ExplicitGPUStream destination_stream) const;


        /** @brief Enqueue an exact diagnostic subrange without declaring the whole host mirror current.
         * @param source Published GPU tensor retaining allocation and producer event.
         * @param offset First source byte in that tensor.
         * @param destination Diagnostic-only host storage, retained until the terminal event completes.
         * @param bytes Authored payload or required metadata bytes; zero is a no-op.
         * @param device Exact source participant.
         * @param stream Exact observer stream, outside graph capture.
         */
        static void enqueueDiagnosticObservation(ITensor *source,size_t offset,void *destination,
            size_t bytes,DeviceId device,void *stream);

        /// Full upload lifecycle: replaces TensorBase::ensureOnDevice() logic.
        /// Handles mapped storage, event dependencies, migration, allocation,
        /// and an asynchronously queued H2D copy. The exact copy-completion
        /// event remains attached to the tensor so GPU consumers wait on-device
        /// and host storage cannot be overwritten or released while DMA reads it.
        /// Caller must hold coherence_mutex_ and check graph-capture/CPU bailouts.
        TransferResult uploadFull(TensorBase *tensor, DeviceId target_device, void *stream = nullptr);

        /// Full download lifecycle: replaces TensorBase::ensureOnHost() logic.
        /// Handles mapped sync, event wait, standard D2H.
        /// Caller must hold coherence_mutex_.
        TransferResult downloadFull(TensorBase *tensor, void *stream = nullptr);

        /**
         * @brief Prepare an input tensor for an asynchronous GPU consumer.
         *
         * This is the public ITensor boundary for upload/residency work.
         * TransferEngine performs the checked conversion to TensorBase, moves
         * the current contents to @p target_device on @p stream, and verifies
         * that the resulting allocation belongs to that exact device.
         *
         * @throws std::invalid_argument for a null tensor or non-GPU target.
         * @throws std::runtime_error if placement, upload, or validation fails.
         */
        static void prepareDeviceInput(
            ITensor *tensor,
            DeviceId target_device,
            void *stream);

        /**
         * @brief Join an already-resident GPU input to its consumer stream.
         *
         * This is the execution-time input contract. The tensor must already
         * own valid storage on exactly @p target_device. The method joins the
         * tensor's published producer event to @p consumer_stream, but it never
         * allocates, uploads, migrates, copies, downloads, or changes coherence
         * authority. Missing residency is therefore a lifecycle failure rather
         * than permission to repair state in the inference hot path.
         *
         * Placement-capable owners must call prepareDeviceInput() before graph
         * execution. Compute stages and graph executors must call this method.
         * Outside graph capture, a successful event join records the exact
         * `{completion event, consumer stream}` pair on the tensor. During graph
         * capture, the method never asks the backend to import an external
         * event: the pair must already match a pre-capture join or execution
         * fails immediately.
         *
         * @param tensor Tensor whose current device bytes will be consumed.
         * @param target_device Exact GPU on which the consumer will execute.
         * @param consumer_stream Exact non-null stream for the consuming work.
         *
         * @throws std::invalid_argument for a null tensor, non-GPU target, or
         *         null consumer stream.
         * @throws std::runtime_error when exact valid residency is absent, the
         *         producer event cannot be joined, or graph capture encounters
         *         an input that was not joined to its exact stream beforehand.
         */
        static void requireDeviceInput(
            ITensor *tensor,
            DeviceId target_device,
            void *consumer_stream);

        /**
         * @brief Prepare an input tensor for a synchronous host consumer.
         *
         * This is the CPU counterpart to prepareDeviceInput(). TransferEngine
         * materializes the current authoritative bytes in host storage and
         * rejects tensors whose device publication cannot be downloaded.
         * Keeping this operation here prevents graph executors from reaching
         * into TensorBase coherence transitions or treating CPU as a degenerate
         * GPU target.
         *
         * @throws std::invalid_argument for a null or unsupported tensor.
         * @throws std::runtime_error when host materialization fails.
         */
        static void prepareHostInput(ITensor *tensor);

        /**
         * @brief Allocate GPU storage without declaring a producer or authority.
         *
         * This operation exists for graph and arena construction, where stable
         * device addresses must be established before any executable stage or
         * producer stream exists. It performs no copy, records no event, and
         * does not publish the device allocation as authoritative.
         *
         * Runtime kernels must use requireDeviceOutput() with their exact
         * producer stream. Keeping allocation separate prevents initialization
         * code from inventing a stream identity merely to obtain a pointer.
         *
         * @throws std::invalid_argument for a null tensor or non-GPU target.
         * @throws std::runtime_error if allocation or validation fails.
         */
        static void allocateDeviceStorage(
            ITensor *tensor,
            DeviceId target_device);

        /**
         * @brief Prepare storage for an output-only asynchronous GPU writer.
         *
         * Unlike prepareDeviceInput(), this never uploads stale host bytes.
         * Placement/admission code may use it to allocate or retarget storage
         * on @p target_device before execution. Captured and hot-path kernels
         * must instead use requireDeviceOutput(), which cannot allocate. The
         * exact non-null @p stream identifies the future producer.
         *
         * @throws std::invalid_argument for a null tensor, non-GPU target, or
         *         null producer stream.
         * @throws std::runtime_error if allocation or validation fails.
         */
        static void prepareDeviceOutput(
            ITensor *tensor,
            DeviceId target_device,
            void *stream);

        /**
         * @brief Require pre-existing output storage on one exact GPU.
         *
         * This is the execution-time output counterpart to
         * requireDeviceInput(). The tensor must already own an allocation on
         * @p target_device, but its bytes need not be valid because the caller
         * is about to overwrite them. The method never allocates, migrates,
         * copies, publishes authority, or records an event.
         *
         * @param tensor Tensor whose storage will receive a GPU write.
         * @param target_device Exact GPU on which the writer will execute.
         * @param producer_stream Exact non-null stream for the upcoming write.
         *
         * @throws std::invalid_argument for a null tensor, non-GPU target, or
         *         null producer stream.
         * @throws std::runtime_error when stable storage is absent from the
         *         exact target device.
         */
        static void requireDeviceOutput(
            ITensor *tensor,
            DeviceId target_device,
            void *producer_stream);

        // ========================================================================
        // Publication: expose completed work without exposing raw state mutation.
        // ========================================================================

        /**
         * @brief Publish a completed or enqueued GPU write.
         *
         * Records a completion event on @p producer_stream and makes the device
         * copy authoritative only after event publication succeeds. During graph
         * capture, the graph controller owns the externally visible completion
         * event and this call validates residency before deferring publication.
         *
         * @param tensor Tensor whose device storage was written.
         * @param device GPU that owns the authoritative storage.
         * @param producer_stream Exact non-null stream that enqueued the write.
         *        A null stream is never interpreted as a backend default because
         *        doing so would sever publication from the actual producer.
         *
         * @throws std::invalid_argument for a null tensor, non-GPU device, or
         *         null producer stream.
         * @throws std::runtime_error when event publication fails.
         */
        static void publishDeviceWrite(
            TensorBase *tensor,
            DeviceId device,
            void *producer_stream);

        /**
         * @brief Publish a GPU write through the public tensor abstraction.
         *
         * TransferEngine owns the checked conversion to the coherence-aware
         * TensorBase implementation. This overload keeps graph and collective
         * callers from coupling themselves to TensorBase solely to publish
         * ordering.
         */
        static void publishDeviceWrite(
            ITensor *tensor,
            DeviceId device,
            void *producer_stream);

        /// Smart-pointer convenience preserving the same publication contract.
        template <typename SmartPointer>
        static auto publishDeviceWrite(
            const SmartPointer &tensor,
            DeviceId device,
            void *producer_stream)
            -> decltype(tensor.get(), void())
        {
            publishDeviceWrite(tensor.get(), device, producer_stream);
        }

        /**
         * @brief Publish a GPU write after a blocking operation has completed.
         *
         * This is the only streamless GPU publication contract. It is reserved
         * for transfer implementations whose backend call guarantees that all
         * written bytes are complete before returning. There is no outstanding
         * producer to represent with an event, so the method retires stale
         * completion metadata and publishes device authority directly.
         *
         * Kernel launches, asynchronous copies, and collectives must never use
         * this method. They must call publishDeviceWrite() with the exact
         * non-null stream on which their write was enqueued.
         *
         * @param tensor Tensor whose device storage was written.
         * @param device GPU that owns the completed destination storage.
         *
         * @throws std::invalid_argument for a null tensor or non-GPU device.
         * @throws std::runtime_error when tensor storage does not belong to
         *         @p device.
         */
        static void publishCompletedDeviceWrite(
            TensorBase *tensor,
            DeviceId device);

        /// ITensor overload; see the TensorBase overload for the contract.
        static void publishCompletedDeviceWrite(
            ITensor *tensor,
            DeviceId device);

        /// Smart-pointer convenience preserving the same publication contract.
        template <typename SmartPointer>
        static auto publishCompletedDeviceWrite(
            const SmartPointer &tensor,
            DeviceId device)
            -> decltype(tensor.get(), void())
        {
            publishCompletedDeviceWrite(tensor.get(), device);
        }

        /**
         * @brief Publish a GPU write using the tensor's current device.
         *
         * This convenience is intended for isolated kernel harnesses whose
         * tensor allocation already fixes the device unambiguously. Production
         * orchestration should prefer the explicit-device overload so placement
         * errors cannot be hidden by ambient tensor state.
         *
         * @throws std::invalid_argument when @p producer_stream is null.
         * @throws std::runtime_error when the tensor has no current GPU device.
         */
        static void publishCurrentDeviceWrite(
            TensorBase *tensor,
            void *producer_stream);

        /// ITensor overload; see the TensorBase overload for the contract.
        static void publishCurrentDeviceWrite(
            ITensor *tensor,
            void *producer_stream);

        /// Smart-pointer convenience preserving the same publication contract.
        template <typename SmartPointer>
        static auto publishCurrentDeviceWrite(
            const SmartPointer &tensor,
            void *producer_stream)
            -> decltype(tensor.get(), void())
        {
            publishCurrentDeviceWrite(tensor.get(), producer_stream);
        }

        /**
         * @brief Publish a graph-replay write whose completion event is graph-owned.
         *
         * This deliberately performs no per-tensor event record. It is reserved
         * for BufferArena/graph-controller code that has already attached the
         * replay's graph-level completion event to every external consumer.
         *
         * @throws std::invalid_argument for a null tensor or non-GPU device.
         */
        static void publishGraphOwnedDeviceWrite(
            TensorBase *tensor,
            DeviceId device);

        /// ITensor overload; see the TensorBase overload for the contract.
        static void publishGraphOwnedDeviceWrite(
            ITensor *tensor,
            DeviceId device);

        /// Smart-pointer convenience preserving the same publication contract.
        template <typename SmartPointer>
        static auto publishGraphOwnedDeviceWrite(
            const SmartPointer &tensor,
            DeviceId device)
            -> decltype(tensor.get(), void())
        {
            publishGraphOwnedDeviceWrite(tensor.get(), device);
        }

        /**
         * @brief Publish a graph-owned write using current tensor placement.
         *
         * This is the flags-only counterpart to
         * publishCurrentDeviceWrite(). It exists for graph-controller adapters
         * and coherence state-machine tests; ordinary asynchronous producers
         * must publish an event-backed write instead.
         */
        static void publishGraphOwnedCurrentDeviceWrite(TensorBase *tensor);

        /// ITensor overload; see the TensorBase overload for the contract.
        static void publishGraphOwnedCurrentDeviceWrite(ITensor *tensor);

        /// Smart-pointer convenience preserving the same publication contract.
        template <typename SmartPointer>
        static auto publishGraphOwnedCurrentDeviceWrite(
            const SmartPointer &tensor)
            -> decltype(tensor.get(), void())
        {
            publishGraphOwnedCurrentDeviceWrite(tensor.get());
        }

        /**
         * @brief Publish host memory after an external host writer completes.
         *
         * Mapped tensors remain mapped; ordinary tensors make their existing
         * device allocation stale without moving bytes.
         */
        static void publishHostWrite(TensorBase *tensor);

        /// ITensor overload; see the TensorBase overload for the contract.
        static void publishHostWrite(ITensor *tensor);

        /// Smart-pointer convenience preserving the same publication contract.
        template <typename SmartPointer>
        static auto publishHostWrite(const SmartPointer &tensor)
            -> decltype(tensor.get(), void())
        {
            publishHostWrite(tensor.get());
        }

        /**
         * @brief Publish that host and device copies contain identical bytes.
         *
         * This is intended for transfer implementations after a completed copy,
         * not for kernel writers. The method keeps this exceptional state change
         * inside the transfer subsystem.
         */
        static void publishSynchronized(TensorBase *tensor);

        /// ITensor overload; see the TensorBase overload for the contract.
        static void publishSynchronized(ITensor *tensor);

        /// Smart-pointer convenience preserving the same publication contract.
        template <typename SmartPointer>
        static auto publishSynchronized(const SmartPointer &tensor)
            -> decltype(tensor.get(), void())
        {
            publishSynchronized(tensor.get());
        }

        // ========================================================================
        // Singleton access (using default backend resolver)
        // ========================================================================

        /// Get the default TransferEngine instance.
        static TransferEngine &instance();

    private:
        friend class PreparedDevicePeerCopy;
        /** @brief Validate frozen owners and submit exact live bytes; no native discovery or allocation.
         * @param copy Original prepared capability retaining tensors and worker generations.
         * @param source_offset First source byte. @param destination_offset First destination byte.
         * @param live_bytes Logical byte count; zero still validates identity and bounds.
         * @throws std::exception For changed storage/publication, foreign owner, stale generation or native failure.
         */
        static void enqueuePreparedDevicePeerCopy(const PreparedDevicePeerCopy&,std::size_t source_offset,
            std::size_t destination_offset,std::size_t live_bytes);
        friend class PlanningHostDeviceMeasurement;
        /**
         * @brief Shared bounded copy body for admitted lanes and isolated planning calibration.
         * @param device Exact owning GPU of both registered regions.
         * @param stream Non-null original stream whose functions were prepared before capture.
         * @param direction Explicit copy direction.
         * @param device_region Stable bounded device storage owner.
         * @param device_offset First device byte.
         * @param mapped_region Original registered host storage and alias owner.
         * @param mapped_offset First mapped byte.
         * @param bytes Positive live extent within both owners.
         * @throws std::exception For invalid stream, ownership, bounds or failed native enqueue.
         * @details Only the admitted-lane API and the closed planning calibration
         * boundary may call this body; it creates no stream or native resource.
         */
        void enqueueMappedKernelCopyOnPreparedStream(DeviceId device, void *stream,
            MappedTransferDirection direction, DeviceTransferBuffer &device_region, size_t device_offset,
            const MappedHostTransferRegion &mapped_region, size_t mapped_offset, size_t bytes) const;

        friend struct test::ComponentTransferExecutionPoolFixtureAccess;

        /**
         * @brief Named tests-only native component boundary, never original admission.
         * @param lane_count Actual concurrent stream population.
         * @param device Actual GPU endpoint selected by the component fixture.
         * @param pool_name Stable test infrastructure name, isolated from admitted pools.
         * @return Strongly retained component lanes that reject originalContext().
         */
        [[nodiscard]] std::vector<PersistentTransferExecutionLane>
        allocateComponentTransferExecutionLanes(size_t lane_count, DeviceId device,
            const std::string &pool_name) const;

        /**
         * @brief Shared cold native kernel/stream preparation with an explicit creator.
         * @param lane_count Positive physical concurrency, never a graph-family count.
         * @param device Actual GPU owning all streams.
         * @param pool_name Stable complete namespace supplied by the authority-specific caller.
         * @param context Strongly retained exact worker owned by that caller.
         * @param creator Explicit admitted or component-only creator; never chosen from a missing permit.
         * @param created_count Receives the actual number of newly created native streams.
         * @return Exact non-default streams after mapped-copy kernel preparation on their worker.
         */
        [[nodiscard]] std::vector<void*> preparePersistentTransferStreams(size_t lane_count,
            DeviceId device, const std::string &pool_name, IWorkerGPUContext &context,
            const std::function<void*(const std::string&,bool*)> &creator,
            size_t &created_count) const;

        /**
         * @brief Shared native allocation body for closed, typed CPU publication owners.
         * @param payload_bytes Exact useful mapped payload extent.
         * @param physical_bytes Canonical page-rounded admitted extent.
         * @param host_allocator Original CPU allocator.
         * @param consumer Exact GPU mapped alias endpoint.
         * @param owner Typed owner selected only by a closed publication declaration.
         * @param authority Sole allocation issuer, retained until native disposal.
         * @return Actual region retaining its materialized claim.
         */
        [[nodiscard]] std::shared_ptr<MappedHostTransferRegion> allocateAdmittedMappedPublicationRoot(
            size_t payload_bytes, size_t physical_bytes, DeviceId host_allocator,
            DeviceId consumer, PhysicalMemoryOwner owner,
            const std::shared_ptr<PhysicalMemoryAuthority> &authority) const;

        friend class PipelineActivationFanout;
        /** @brief Original fanout owner alone lowers completed-native validation on its exact stream. */
        void enqueuePipelineActivationFanoutValidation(const PipelineActivationFanoutValidation &binding,
            DeviceId device, void *stream) const;
        friend class TensorBase;
        friend class MappedHostTransferArena;

        /**
         * @brief Shared native channel lowering for ordinary or acquired-fork submission.
         * @param binding Frozen message owner and extent.
         * @param stream Exact stream, matching fork->consumerStream() when present.
         * @param fork Acquired input proof for the validated complete exchange, or null for ordinary publication.
         *
         * Only enqueueForkedCapturedExchange may supply the proof; it validates
         * every endpoint before submission and leaves publication to its join.
         */
        void enqueueCapturedTransferImpl(const CapturedTransferBinding &binding,
            void *stream, const AcquiredDeviceTransferInput *fork) const;

        /**
         * @brief Validate one original endpoint and derive immutable aliases without submitting.
         * @param binding Retained exact endpoint and source/count owners.
         * @param stream Exact execution stream.
         * @param fork Original complete-exchange proof, or null for ordinary ownership checks.
         * @return Native by-value entry; its backend fills only copy-grid geometry.
         */
        [[nodiscard]] CapturedTransferChannelBatchEntry resolveCapturedTransferEndpoint(
            const CapturedTransferBinding &binding, void *stream,
            const AcquiredDeviceTransferInput *fork) const;

        /**
         * @brief Reject malformed complete endpoint sets without native submission.
         * @param bindings Original same-role endpoints; rejects duplicates across packets.
         * @param stream Exact execution stream.
         * @param fork Validated original input fork or null for ordinary ownership.
         */
        void validateCapturedTransferBatch(std::span<const CapturedTransferBinding> bindings,
            void *stream, const AcquiredDeviceTransferInput *fork) const;

        /**
         * @brief Validate all independent same-role endpoints before any batch is enqueued.
         * @param bindings Original retained bindings; arbitrary positive cohort size.
         * @param stream Exact execution stream.
         * @param fork Complete acquired-input proof or null for ordinary publication.
         *
         * The packet is stack/native-argument storage, not device progress state.
         * Distinct receive capacities must not overlap, even when current counts are zero.
         */
        void enqueueCapturedTransferBatchImpl(std::span<const CapturedTransferBinding> bindings,
            void *stream, const AcquiredDeviceTransferInput *fork) const;

        /**
         * @brief Submit already authenticated complete phases with exact publication semantics.
         * @param producers Original validated producer set.
         * @param consumers Original validated consumer set.
         * @param scheduling Checked immutable launch grouping.
         * @param stream Exact validated stream.
         * @param fork Paired fork proof, or null for ordinary publication.
         */
        void enqueueCapturedExchangeImpl(std::span<const CapturedTransferBinding> producers,
            std::span<const CapturedTransferBinding> consumers,
            CapturedTransferEndpointScheduling scheduling, void *stream,
            const AcquiredDeviceTransferInput *fork) const;

        /**
         * @brief Register already-owned pages with an allocation-authenticated access contract.
         * @param allocation Stable host pages; their physical owner remains in lifetime.
         * @param bytes Exact mapped byte capacity.
         * @param devices Original endpoint set, never fake consumers to influence allocation.
         * @param lifetime Original backing owner retained through unregister.
         * @param host_access CrossProcessReadable is supplied only by our ordinary-page allocator.
         * @return Bound immutable region, or throws before publication on registration failure.
         */
        [[nodiscard]] std::shared_ptr<MappedHostTransferRegion> registerExternalMappedHostRegionImpl(
            void *allocation, size_t bytes, std::span<const DeviceId> devices,
            std::shared_ptr<void> lifetime, HostTransferAccess host_access) const;

        /**
         * @brief Derive one stable child view without another native mapping.
         *
         * The child retains @p parent, inherits exact endpoint aliases at
         * @p offset, and owns no backend registration of its own.
         */
        [[nodiscard]] std::shared_ptr<MappedHostTransferRegion>
        sliceMappedHostRegion(
            std::shared_ptr<MappedHostTransferRegion> parent,
            size_t offset,
            size_t bytes) const;

        /**
         * @brief Wait for and retire a queued H2D use of tensor host storage.
         *
         * Caller must hold TensorBase::coherence_mutex_, or own the tensor
         * exclusively during destruction. Device-write events are deliberately
         * ignored because they do not read the separate host allocation.
         *
         * @throws std::runtime_error when event ownership or completion is invalid.
         */
        static void waitForPendingHostSourceUseLocked(TensorBase *tensor);

        /// Resolve a backend for the given device.
        /// Uses injected resolver if set, otherwise the global BackendManager.
        IBackend *resolveBackend(DeviceId device) const;

        /**
         * @brief Capture one original canonical ledger for either typed reset entry.
         * @param retention Validated positive model BOM or native-only zero payload.
         * @param intent Exact factory-selected exclusive retirement contract.
         * @return Original observation retained through the existing reset transaction.
         * @throws std::runtime_error when canonical ownership violates the contract.
         * @throws std::logic_error for a capture-time lifecycle transition.
         */
        [[nodiscard]] ExclusiveModelRetirementTicket beginExclusiveRetirement(
            const ModelDeviceMemoryRetention &retention,
            DeviceMemoryReclamationIntent intent) const;

        /**
         * @brief Validate and resolve a mapped signal alias for kernel capture.
         * @return Stable aligned device alias owned by @p region and @p device.
         */
        [[nodiscard]] void *resolveMappedTimelineKernelSignal64(
            const MappedHostTransferRegion &region,
            size_t signal_offset,
            std::uint64_t value,
            DeviceId device,
            const char *operation) const;

        /// Execute HOST_TO_DEVICE transfer
        TransferResult executeHostToDevice(const TransferRequest &req);

        /// Execute DEVICE_TO_HOST transfer
        TransferResult executeDeviceToHost(const TransferRequest &req);

        /// Execute DEVICE_TO_DEVICE_SAME_BACKEND transfer
        TransferResult executeDeviceToDeviceSameBackend(const TransferRequest &req);

        /// Execute HOST_STAGED transfer (generic cross-vendor bounce)
        TransferResult executeHostStaged(const TransferRequest &req);

        /// Log transfer if tracing is enabled
        void traceTransfer(const TransferRequest &req, const TransferResult &result) const;

        /// Wait for a GPU completion event.
        static bool waitForEventWithProxy(IBackend *backend, void *event, int device_id,
                                          const DeviceId &gpu_device);

        BackendResolver resolve_ = nullptr;
    };

    /// Create a MemoryDescriptor from a TensorBase.
    /// This reads all pointer state from the tensor without modifying it.
    MemoryDescriptor makeMemoryDescriptor(const TensorBase *tensor);

} // namespace llaminar2
