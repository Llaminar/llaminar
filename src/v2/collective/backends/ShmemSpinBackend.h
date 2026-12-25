/**
 * @file ShmemSpinBackend.h
 * @brief Shared-memory spin-wait collective backend for N-rank intra-node CPU TP
 *
 * Replaces MPI_Allreduce with a purpose-built spin-wait protocol for N MPI
 * ranks on the same node doing FLOAT32/FP16/BF16 SUM allreduce. Logical
 * payloads of every size use a bounded, chunked shared-memory arena.
 *
 * Protocol:
 *   1. Each rank copies its data to its shared-memory staging buffer
 *   2. Signals "ready" via abort-absorbing release publication
 *   3. Spins on all peers' epoch counters (load-acquire + _mm_pause)
 *   4. AVX-512 reduces all N buffers into caller's output
 *   5. Signals "consumed" before any rank may reuse its staging buffer
 *
 * Native protocols also cover variable packed-record publication to one root
 * and broadcast from one root. Operations with different semantics, such as
 * non-SUM reductions and allgather, delegate to the wrapped UPI backend.
 *
 * @author David Sanftenberg
 * @date April 2026
 */

#pragma once
#include "../RootedFloatRecordRange.h"

#include "../ICollectiveBackend.h"
#include "UPIBackend.h"
#include "utils/MPISessionOwner.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "tensors/AlignedVector.h"
#include <atomic>
#include <limits>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{
    namespace test { struct CPURootedPublicationTransportReplayAccess; }

    /**
     * @brief Shared-memory layout for N-rank spin-wait allreduce
     *
     * Dynamically sized based on rank count. Mapped from an exact file inside the original process-owned shared directory.
     * Layout (all cache-line aligned):
     *   [0, 64)                          → Header (num_ranks)
     *   [64, 64 + N*64)                  → N × EpochSlot (one per rank)
     *   [64 + N*64, end)                   → N rank-local chunk buffers
     *
     * Access epoch slots and buffers via epoch_at(rank) / buffer_at(rank).
     */
    struct alignas(64) ShmemSpinArena
    {
        static constexpr size_t CACHE_LINE = 64;

        /**
         * @brief Maximum elements reduced during one protocol epoch.
         *
         * Larger logical payloads execute as consecutive chunks without
         * changing any output element's arithmetic order. One million FP32
         * elements occupies 4 MiB per rank and covers the Qwen3.6-35B
         * 434-by-2048 prefill payload in one epoch.
         */
        static constexpr size_t CHUNK_CAPACITY = 1u << 20;
        /**
         * @brief Half-arena alternating slot capacity for single-barrier double-buffered allreduce.
         *
         * Splits each participant's existing 4 MiB chunk region into two disjoint
         * 2 MiB slots (`slot & 1`). Because a peer cannot publish epoch `E+1`
         * (writing the alternate slot) until it has completed all reads of the
         * previous slot from epoch `E`, consecutive allreduce calls require only
         * one cross-socket barrier per chunk instead of two, with zero extra RAM.
         */
        static constexpr size_t DOUBLE_BUFFER_SLOT_CAPACITY = CHUNK_CAPACITY / 2u;

        /// Per-rank epoch counters (each on its own cache line)
        struct alignas(CACHE_LINE) EpochSlot
        {
            std::atomic<uint64_t> epoch;
            /**
             * Number of FP32 payload elements offered by this participant for
             * the current rooted packed-record transaction. The owning rank
             * writes the value before publishing `epoch`; readers acquire the
             * epoch before consuming it.
             */
            std::atomic<uint64_t> payload_elements;
            char pad_[CACHE_LINE - 2u * sizeof(std::atomic<uint64_t>)];
        };

        // Header (occupies first cache line)
        int32_t num_ranks;

        // Variable-length data follows — use epoch_at() / buffer_at(rank)

        EpochSlot *epoch_at(int rank)
        {
            auto *base = reinterpret_cast<char *>(this) + sizeof(ShmemSpinArena);
            return reinterpret_cast<EpochSlot *>(base) + rank;
        }
        const EpochSlot *epoch_at(int rank) const
        {
            auto *base = reinterpret_cast<const char *>(this) + sizeof(ShmemSpinArena);
            return reinterpret_cast<const EpochSlot *>(base) + rank;
        }

        float *buffer_at(int rank)
        {
            auto *base = reinterpret_cast<char *>(this) + sizeof(ShmemSpinArena)
                         + static_cast<size_t>(num_ranks) * sizeof(EpochSlot);
            return reinterpret_cast<float *>(base) +
                   static_cast<size_t>(rank) * CHUNK_CAPACITY;
        }
        const float *buffer_at(int rank) const
        {
            auto *base = reinterpret_cast<const char *>(this) + sizeof(ShmemSpinArena)
                         + static_cast<size_t>(num_ranks) * sizeof(EpochSlot);
            return reinterpret_cast<const float *>(base) +
                   static_cast<size_t>(rank) * CHUNK_CAPACITY;
        }
        float *double_buffer_slot_at(int rank, uint64_t slot)
        {
            return buffer_at(rank) + (slot & 1u) * DOUBLE_BUFFER_SLOT_CAPACITY;
        }
        const float *double_buffer_slot_at(int rank, uint64_t slot) const
        {
            return buffer_at(rank) + (slot & 1u) * DOUBLE_BUFFER_SLOT_CAPACITY;
        }

        /** @brief Exact original file extent and page-mapped physical span, one creator only. */
        struct AllocationGeometry { size_t logical_bytes; size_t mapped_bytes; };
        /** @return The same allocation-owner rounding used by native host mappings. */
        static AllocationGeometry allocationGeometry(int ranks) {
            if(ranks<=0)throw std::invalid_argument("Shared CPU expert arena requires positive original membership");
            const auto logical=compute_size(ranks);
            using Bytes=AlignedVector<std::byte>;
            return {logical,Bytes::requiredAllocationBytes(logical,64,Bytes::StorageKind::AnonymousPageMapping)};
        }
        /// Total arena size in bytes for a given rank count
        static size_t compute_size(int num_ranks)
        {
            const auto maximum=std::numeric_limits<size_t>::max();
            const auto per_rank=sizeof(EpochSlot)+CHUNK_CAPACITY*sizeof(float);
            if(num_ranks<=0 || static_cast<size_t>(num_ranks)>(maximum-sizeof(ShmemSpinArena))/per_rank)
                throw std::overflow_error("Shared CPU expert arena original membership byte extent overflows");
            return sizeof(ShmemSpinArena) // header (one cache line)
                   + static_cast<size_t>(num_ranks) * sizeof(EpochSlot)
                   + static_cast<size_t>(num_ranks) * CHUNK_CAPACITY * sizeof(float);
        }
    };

    static_assert(sizeof(ShmemSpinArena) == 64, "ShmemSpinArena header must be one cache line");

    /**
     * @brief Shared-memory spin-wait collective backend for N-rank intra-node allreduce
     *
     * The native path handles every FLOAT32/FP16/BF16 SUM payload size by
     * partitioning it into bounded chunks. Other operations delegate to the
     * wrapped UPI backend because they have different collective semantics.
     *
     * Thread Safety:
     * - Single backend instance should be used from one thread per rank
     * - N instances (one per rank) coordinate via shared memory
     */
    class ShmemSpinBackend : public ICollectiveBackend
    {
    public:
        /**
         * @brief Create shared-memory spin-wait backend
         *
         * @param domain_id  Unique domain identifier (included in generated shm names)
         * @param my_rank    This rank's index (0 to N-1)
         * @param general_backend UPI backend for collective operations outside
         *                        the native shared-memory SUM contract
         */
        ShmemSpinBackend(int domain_id, int my_rank,
                         std::unique_ptr<UPICollectiveBackend> general_backend,
                         std::shared_ptr<PhysicalMemoryAuthority> original_memory = {});

        ~ShmemSpinBackend() override;

        // Non-copyable, non-movable (owns shared memory mapping)
        ShmemSpinBackend(const ShmemSpinBackend &) = delete;
        ShmemSpinBackend &operator=(const ShmemSpinBackend &) = delete;
        ShmemSpinBackend(ShmemSpinBackend &&) = delete;
        ShmemSpinBackend &operator=(ShmemSpinBackend &&) = delete;

        // =====================================================================
        // Identity
        // =====================================================================

        CollectiveBackendType type() const override { return CollectiveBackendType::UPI; }
        std::string name() const override { return "ShmemSpin"; }

        // =====================================================================
        // Capability Queries
        // =====================================================================

        bool supportsDevice(DeviceType type) const override;
        bool supportsDirectTransfer(DeviceId src, DeviceId dst) const override;
        bool isAvailable() const override;

        // =====================================================================
        // Lifecycle
        // =====================================================================

        bool initialize(const DeviceGroup &group) override;
        bool isInitialized() const override;
        void shutdown() override;
        void abort() override;

        // =====================================================================
        // Collective Operations
        // =====================================================================

        bool allreduce(void *buffer, size_t count,
                       CollectiveDataType dtype, CollectiveOp op) override;

        bool allgather(const void *send_buf, void *recv_buf,
                       size_t send_count, CollectiveDataType dtype) override;

        bool allgatherv(const void *send_buf, size_t send_count,
                        void *recv_buf,
                        const std::vector<int> &recv_counts,
                        const std::vector<int> &displacements,
                        CollectiveDataType dtype) override;

        bool reduceScatter(const void *send_buf, void *recv_buf,
                           size_t recv_count, CollectiveDataType dtype,
                           CollectiveOp op) override;

        bool broadcast(void *buffer, size_t count,
                       CollectiveDataType dtype, int root_rank) override;

        /**
         * @brief Native shared-memory FP32 reduce-scatter over contiguous SP row slices.
         *
         * Each rank @c r owns `[slice(r).row_start, slice(r).row_start + slice(r).row_count)`
         * from @c computeQwen4ExpSPRowSlice(total_rows, r, num_ranks_) and receives the
         * canonical rank-ordered FP32 sum in its slice while communicating only `(P-1)/P`
         * of the matrix.
         */
        bool reduceScatterRowSliceFloats(float *full_buffer, int total_rows, int row_width);

        /**
         * @brief Gather variable-width FP32 record blocks through shared memory.
         *
         * Each participant publishes its total element count and streams its
         * payload through its NUMA-local persistent arena buffer. The root
         * appends complete participant blocks to `root_records`, beginning with
         * its own block. The method is total over payload size: records larger
         * than one arena slot are transferred in bounded chunks without MPI
         * payload traffic or hot-path allocation.
         *
         * @param local_records Participant-local packed records.
         * @param local_record_count Number of local records.
         * @param root_records Root receive storage; ignored on non-root ranks.
         * @param root_record_capacity Root storage capacity in records.
         * @param record_width_elements Width of one record in FP32 elements.
         * @param root_rank Root participant index.
         * @param gathered_record_count Total records on root; zero elsewhere.
         * @return true after every participant has completed the transaction.
         */
        bool gatherVariableFloatRecordsToRoot(
            const float *local_records,
            size_t local_record_count,
            float *root_records,
            size_t root_record_capacity,
            size_t record_width_elements,
            int root_rank,
            size_t &gathered_record_count);

        /** @brief Same original gather with root-only authenticated compact source ranges. */
        bool gatherVariableFloatRecordsToRoot(
            const float *, size_t, float *, size_t, size_t, int, size_t &,
            std::span<RootedFloatRecordRange>);

        bool synchronize() override;

        // =====================================================================
        // Diagnostics
        // =====================================================================

        std::string lastError() const override { return last_error_; }

        // =====================================================================
        // Accessors (for testing)
        // =====================================================================

        /// Get the shared-memory arena pointer (nullptr if not initialized)
        ShmemSpinArena *arena() const { return arena_; }

        /// Get this rank's epoch counter value
        uint64_t currentEpoch() const { return my_epoch_; }

        /// Return the exact diagnostic path of this original root-contained backing.
        const std::string &backingPath() const { return shared_file_.descriptor()>=0 ? shared_file_.path() : shm_name_; }

        /**
         * @brief Return whether an allreduce uses the native shared-memory path.
         *
         * @param count Logical element count. Size never removes a supported
         *              SUM reduction from the shared-memory path.
         * @param dtype Element representation.
         * @param op Reduction operation.
         */
        bool usesSharedMemoryAllreduce(
            size_t count,
            CollectiveDataType dtype,
            CollectiveOp op) const;

        // =================================================================
        // Vectorized reduction — public static (pure functions, no state)
        // NOTE: out may alias a (for in-place N-way accumulation).
        // =================================================================

        /// Runtime ISA-dispatched sum: out[i] = a[i] + b[i]
        static void reduce(float *out, const float *a, const float *b,
                           size_t count);

        /// ISA-specific implementations
        static void reduce_scalar(float *out, const float *a, const float *b,
                                  size_t count);
        static void reduce_avx2(float *out, const float *a, const float *b,
                                size_t count);
        static void reduce_avx512(float *out, const float *a, const float *b,
                                  size_t count);
#if defined(__aarch64__) && defined(__ARM_NEON)
        /// Four-lane NEON add; byte-identical to reduce_scalar (one rounding per element).
        static void reduce_neon(float *out, const float *a, const float *b,
                                size_t count);
#endif

        /// FP16 reduce: convert to FP32, add, convert back
        static void reduce_fp16(uint16_t *out, const uint16_t *a,
                                const uint16_t *b, size_t count);
        static void reduce_fp16_scalar(uint16_t *out, const uint16_t *a,
                                       const uint16_t *b, size_t count);
        static void reduce_fp16_avx2(uint16_t *out, const uint16_t *a,
                                     const uint16_t *b, size_t count);
        static void reduce_fp16_avx512(uint16_t *out, const uint16_t *a,
                                       const uint16_t *b, size_t count);

        /// BF16 reduce: bit-shift to FP32, add, truncate back
        static void reduce_bf16(uint16_t *out, const uint16_t *a,
                                const uint16_t *b, size_t count);
        static void reduce_bf16_scalar(uint16_t *out, const uint16_t *a,
                                       const uint16_t *b, size_t count);
        static void reduce_bf16_avx2(uint16_t *out, const uint16_t *a,
                                     const uint16_t *b, size_t count);
        static void reduce_bf16_avx512(uint16_t *out, const uint16_t *a,
                                       const uint16_t *b, size_t count);

    private:
        friend class GlobalTPContext;
        friend struct test::CPURootedPublicationTransportReplayAccess;
        /** @return True only after successful local unmap; original creator backing remains retained. */
        bool closeOriginalExpertMapping() noexcept;
        /** @brief Release creator backing only after the original domain's all-member unmap acknowledgement. */
        void retireOriginalExpertBacking();
        /**
         * @brief Construct, map, first-touch, and anonymize one shared arena.
         *
         * Rank zero creates and sizes a collision-free POSIX object. Every
         * participant maps it, first-touches its NUMA-local payload region,
         * and observes a root-authored unlink-completion publication before
         * this method returns. Open descriptors and mappings retain the
         * anonymous object until teardown; no filesystem name remains that a
         * stale or concurrent process can reopen.
         *
         * @return True only when every participant owns a mapping and has
         *         observed successful name removal.
         */
        bool setupSharedMemory();

        /**
         * @brief Release this rank's mapping and descriptor.
         *
         * Rank zero also removes the POSIX name when setup failed before the
         * normal unlink-completion publication. The operation is idempotent.
         */
        void teardownSharedMemory();

        /**
         * @brief Publish the next native epoch without replacing an abort witness.
         * @return True only if the expected prior epoch was advanced and no local
         *         abort was observed. Failure publishes the absorbing abort state.
         *
         * Only the original protocol caller/master advances my_epoch_. Concurrent
         * abort may replace the shared slot, so normal publication uses one CAS;
         * neither a precheck/store race nor a retry may resurrect that slot.
         */
        bool publishNextEpoch();

        /// Wait for a peer epoch in the shared-memory protocol, with abort/timeout handling.
        bool waitForPeerEpoch(int peer_rank, uint64_t target_epoch, const char *phase, size_t count = 0);

        /**
         * @brief Complete any deferred double-buffered allreduce slot release before a full-arena collective.
         *
         * Consecutive allreduce calls alternate between two disjoint half-arena
         * slots and skip the trailing barrier. Any native collective that uses
         * the full `CHUNK_CAPACITY` region (`broadcast`, `allgather`, rooted
         * `gatherVariableFloatRecordsToRoot`, or native `synchronize`) calls
         * this rank-symmetric barrier first so all peers have finished reading
         * the last allreduce slot.
         */
        bool drainDeferredSlotBarrier(const char *phase);

        int domain_id_;
        int my_rank_;
        int num_ranks_ = 0;                  ///< Total ranks (set during initialize)
        uint64_t my_epoch_ = 0;
        bool has_deferred_slot_barrier_ = false;
        uint64_t next_double_buffer_slot_ = 0;

        std::string shm_name_;               ///< Exact root-relative basename published during setup
        MPISessionOwner::SharedFile shared_file_;
        std::optional<MPISessionOwner::SharedDirectory> shared_directory_;
        bool original_expert_mapping_closed_=false;
        bool original_expert_backing_retired_=false;
        size_t arena_mapping_bytes_ = 0; ///< Page-rounded mapping span; file and protocol keep logical extent.
        std::shared_ptr<PhysicalMemoryAuthority> original_memory_; ///< Same admitted domain PMA, never a second ledger.
        PhysicalMemoryAllocationLease arena_creator_claim_; ///< Only native rank0 owns physical arena pages.
        size_t arena_size_ = 0;              ///< Mapped size in bytes (for munmap)
        ShmemSpinArena *arena_ = nullptr;     ///< Mapped shared-memory arena

        std::unique_ptr<UPICollectiveBackend> general_backend_; ///< UPI implementation for other collective semantics
        std::atomic<bool> abort_requested_{false};       ///< Local abort requested for this backend
        std::atomic<bool> in_team_allgather_ok_{true};   ///< Shared protocol status for collective in-team allgather
        /** Persistent per-rank element counts for rooted publication. */
        std::vector<size_t> rooted_publication_element_counts_;
        /** Persistent root destination offsets in FP32 elements. */
        std::vector<size_t> rooted_publication_element_offsets_;
        bool initialized_ = false;
        mutable std::string last_error_;
    };

} // namespace llaminar2
