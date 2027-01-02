/**
 * @file GlobalTPContext.h
 * @brief Implementation of GLOBAL tensor parallelism context
 *
 * Provides concrete implementation of IGlobalTPContext for managing
 * tensor parallelism across multiple MPI ranks using UPI/MPI.
 * Original CPU shard packets may select parallel shared gathering from their
 * replicated live extent; arbitrary variable-count callers retain fixed policy.
 *
 * @author David Sanftenberg
 * @date February 2026
 */

#pragma once

#include "IGlobalTPContext.h"
#include "NativeCPUCollectiveProgram.h"
#include "ICollectiveBackend.h"
#include "backends/UPIBackend.h"
#include "config/OrchestrationConfig.h" // For CollectiveBackendType
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <optional>
#include <variant>
#include <mpi.h>

namespace llaminar2
{
    namespace test { struct CPURootedPublicationTransportReplayAccess; }
    class MoECPUExpertShardRouteStage;
    class ExpertShardSourceSelection;
    struct MoEOverlaySparseRows;

    /** Communication operation governed by the same-node rooted policy. */
    enum class CPURootedPublicationOperation : uint8_t
    {
        PackedRecordGather,
        CompactOutputBroadcast,
    };

    /** Economical transport regime selected before a rooted transaction. */
    enum class CPURootedPublicationTransport : uint8_t
    {
        SharedMemoryLatency,
        MPIBandwidth,
        SharedMemoryParallel,
    };

    /**
     * @brief Measured transport policy for exact same-node CPU MoE publication.
     *
     * `V2_Perf_CPURootedPublicationTransport` sweeps both protocols from 8 KiB
     * through 32 MiB. The original scalar shared path wins the decode-sized
     * latency regime while MPI wins over its serial large copies. Parallel
     * shared copies have a separately measured full-chunk regime. Boundaries leave margin
     * around the measured crossover instead of dispatching on a noisy tie.
     *
     * Selection is total over payload size and happens before communication;
     * runtime failure never changes transport. Original CPU tensor-shard prefill
     * may additionally use parallel shared copies once every remote participant
     * has one complete physical arena chunk of live records. Its packet contract
     * guarantees identical per-member live counts without a count collective;
     * generic variable-count and broadcast selection remain unchanged.
     */
    struct CPURootedPublicationTransportPolicy
    {
        /**
         * Covers Qwen3.6 (top-8, d=2048) and Qwen3.8-Flash-Next (top-10, d=2560)
         * serial decode (~200 KiB) and grouped M=8 verifier (~1.56 MiB) in one
         * inline pre-staged 2-epoch ShmemSpin chunk (parallelized above 256 KiB).
         */
        static constexpr size_t kPackedGatherSharedMemoryMaxBytes =
            2u * 1024u * 1024u;
        /** Includes compact d=2048 verifier groups through M=4. */
        static constexpr size_t kBroadcastSharedMemoryMaxBytes =
            32u * 1024u;

        /** One physical FP32 participant chunk; statically bound to the arena in the implementation. */
        static constexpr size_t kReplicatedParallelGatherMinMemberBytes = 4u * 1024u * 1024u;

        /**
         * @brief Select from proven replicated live bytes, excluding root's aliased block.
         * @param declared_bytes Common receive declaration used by the original latency policy.
         * @param per_member_live_bytes Exact replicated record prefix of ONE remote member.
         * @return Parallel shared copies only for at least one full remote chunk;
         *         otherwise the unchanged original declared-extent selection.
         * @note Degree does not amplify tiny contributions across this threshold.
         * Geometry checks and replicated-count authority belong to the private native API.
         */
        [[nodiscard]] static constexpr CPURootedPublicationTransport selectReplicatedPrefillGather(
            size_t declared_bytes, size_t per_member_live_bytes) noexcept
        {
            return per_member_live_bytes >= kReplicatedParallelGatherMinMemberBytes
                ? CPURootedPublicationTransport::SharedMemoryParallel
                : select(CPURootedPublicationOperation::PackedRecordGather,declared_bytes);
        }

        /**
         * @brief Select transport for any replicated CPU joint-cohort gather purely from live bytes.
         *
         * Because continuation roots and rank-batch followers may allocate different
         * bucket row capacities (e.g., M=1 decode root vs M=512 follower), transport
         * selection for replicated cohorts MUST derive from the identical live byte
         * count per member rather than local allocation capacity.
         *
         * Same-node `ShmemSpinBackend` already parallelizes gathers above 256 KiB
         * across OpenMP threads in 4 MiB chunks, so all replicated cohort payloads
         * above `kPackedGatherSharedMemoryMaxBytes` stay on `SharedMemoryParallel`
         * instead of detouring through MPI in the 2-4 MiB band.
         *
         * @param per_member_live_bytes Exact replicated live record bytes of ONE member.
         * @return SharedMemoryLatency for <= kPackedGatherSharedMemoryMaxBytes,
         *         SharedMemoryParallel for > kPackedGatherSharedMemoryMaxBytes.
         */
        [[nodiscard]] static constexpr CPURootedPublicationTransport selectReplicatedCohortGather(
            size_t per_member_live_bytes) noexcept
        {
            if (per_member_live_bytes > kPackedGatherSharedMemoryMaxBytes)
                return CPURootedPublicationTransport::SharedMemoryParallel;
            return CPURootedPublicationTransport::SharedMemoryLatency;
        }

        /** @return Stable observation name for the exact selected native protocol. */
        [[nodiscard]] static constexpr const char* name(CPURootedPublicationTransport transport) noexcept
        {
            switch(transport)
            {
            case CPURootedPublicationTransport::SharedMemoryLatency: return "shared_memory_latency";
            case CPURootedPublicationTransport::MPIBandwidth: return "mpi_bandwidth";
            case CPURootedPublicationTransport::SharedMemoryParallel: return "shared_memory_parallel";
            }
            return "invalid";
        }

        /** Select the first-class transport for one common payload size. */
        [[nodiscard]] static constexpr CPURootedPublicationTransport select(
            CPURootedPublicationOperation operation,
            size_t payload_bytes) noexcept
        {
            const size_t shared_memory_max =
                operation ==
                        CPURootedPublicationOperation::PackedRecordGather
                    ? kPackedGatherSharedMemoryMaxBytes
                    : kBroadcastSharedMemoryMaxBytes;
            return payload_bytes <= shared_memory_max
                       ? CPURootedPublicationTransport::SharedMemoryLatency
                       : CPURootedPublicationTransport::MPIBandwidth;
        }
    };

    // Forward declarations
    struct TPDomain;
    struct RankExecutionPlan;

    /**
     * @brief Concrete implementation of GLOBAL tensor parallelism context
     *
     * Manages cross-MPI-rank tensor parallelism for CPU-only TP domains.
     * Uses UPICollectiveBackend for efficient MPI collective operations
     * over UPI interconnect.
     *
     * Creation patterns:
     * - From explicit admitted membership and its resolved local endpoint.
     * - From fixture-owned communicator data for isolated tests.
     *
     * Thread safety: Single thread should use this context. Multiple contexts
     * (different domains) can be used concurrently from different threads.
     */
    class GlobalTPContext : public IGlobalTPContext
    {
    public:
        /**
         * @brief Create from explicit parameters
         *
         * Creates a new domain communicator via MPI_Comm_split.
         *
         * @param base_comm Exact admitted parent communicator, never inferred.
         * @param domain_id Identifier for this global TP domain
         * @param color MPI_Comm_split color (ranks with same color form domain)
         * @param key MPI_Comm_split key (determines ordering within domain)
         * @param local_device Resolved CPU endpoint; absent only on excluded ranks.
         * @param hostfile_path Launch provenance, not a physical-node authority.
         * @param backend_type Explicit collective policy for this domain.
         * @return Unique pointer to GlobalTPContext, or nullptr on error
         */
        /**
         * @brief Create the original declared CPU expert domain under its same-PMA runtime commitment.
         * @param base_comm Existing original parent communicator; every rank enters the same split.
         * @param program Immutable ordered expert partial-routing domain.
         * @param use Exact member-domain or excluded-parent process scope, never fabricated membership.
         * @return Original retained context, or null only for an excluded rank.
         * @throws std::invalid_argument Collectively before native entry for foreign/missing tokens.
         */
        static std::shared_ptr<GlobalTPContext> createAdmittedCPUExpertDomain(
            MPI_Comm base_comm,const NativeCPUCollectiveProgram &program,
            std::variant<NativeCPUCollectiveProgram::DomainUse,NativeCPUCollectiveProgram::ProcessUse> use);
        /**
         * @brief Retire the original domain after all local graph/worker borrowers have stopped.
         * @return True after local unmap, original all-member terminal acknowledgement,
         *         creator-only backing release and actual communicator destruction.
         * @note Explicit shutdown only. Destruction never enters a collective.
         */
        bool retireOriginalCPUExpertDomain();
        /** @return Whether a borrower shares this still-live admitted native domain's original control block. */
        bool authenticatesOriginalCPUExpertBorrow(const std::shared_ptr<IGlobalTPContext>& borrower) const noexcept;
        /**
         * @brief Authenticate an original CPU stage borrow in its parent rank namespace.
         * @param borrower Shared handle to this native owner and its original control block.
         * @param parent Exact live parent communicator used for this domain's original split.
         * @return True only while both the original domain and parent identity match.
         */
        bool authenticatesOriginalCPUExpertBorrow(const std::shared_ptr<IGlobalTPContext>& borrower,
            MPI_Comm parent) const noexcept;

        static std::unique_ptr<GlobalTPContext> createWithSplit(
            MPI_Comm base_comm,
            int domain_id,
            int color,
            int key,
            std::optional<GlobalDeviceAddress> local_device,
            const std::string &hostfile_path = "",
            CollectiveBackendType backend_type = CollectiveBackendType::UPI);

        /**
         * @brief Create for testing (uses existing communicator directly)
         *
         * @param comm Pre-created domain communicator
         * @param domain_id Domain identifier
         * @param world_ranks Vector of world ranks in this domain
         * @param node_ids Optional per-rank node IDs. If empty, auto-detected via
         *                 hostname gathering over the domain communicator. Ranks with
         *                 the same node_id are on the same physical node.
         * @return Unique pointer to GlobalTPContext
         */
        static std::unique_ptr<GlobalTPContext> createForTest(
            MPI_Comm comm,
            int domain_id,
            std::vector<int> world_ranks,
            std::vector<int> node_ids = {},
            CollectiveBackendType backend_type = CollectiveBackendType::UPI);

        ~GlobalTPContext() override;

        // Disable copy (owns MPI communicator potentially)
        GlobalTPContext(const GlobalTPContext &) = delete;
        GlobalTPContext &operator=(const GlobalTPContext &) = delete;

        // Enable move
        GlobalTPContext(GlobalTPContext &&other) noexcept;
        GlobalTPContext &operator=(GlobalTPContext &&other) noexcept;

        // =========================================================================
        // ITPContext Implementation
        // =========================================================================

        int degree() const override;
        int myIndex() const override;

        /**
         * @brief Dynamic scope based on node placement
         *
         * Returns NODE_LOCAL if all participating ranks are on the same physical
         * node, GLOBAL otherwise. This replaces the hardcoded GLOBAL from
         * IGlobalTPContext, enabling the same GlobalTPContext class to serve
         * both NodeTP (cross-socket, same machine) and true GlobalTP
         * (cross-machine) use cases.
         */
        TPScope scope() const override;

        CollectiveBackendType backend() const override { return backend_type_; }
        bool allreduce(TensorBase *tensor) override;
        bool allreduce(TensorBase *tensor, const std::string &stage_name, size_t count = 0) override;
        bool allreduceFloats(float *data, size_t count) override;
        bool allreduceWithPrecision(TensorBase *tensor, const std::string &stage_name, size_t count,
                                    const std::string &precision) override;
        bool allreduceFloatsWithPrecision(float *data, size_t count,
                                          const std::string &precision) override;
        bool broadcast(TensorBase *tensor, int source_index) override;
        bool allgather(const TensorBase *local_shard, TensorBase *global_tensor) override;
        bool allgatherFloats(const float *send_data, float *recv_data, size_t send_count) override;
        bool hasFastInTeamShmemAllgather() const noexcept override;
        bool reduceScatterRowSliceFloats(float *full_buffer, int total_rows, int row_width) override;
        bool allgatherRowSlicesFloats(float *full_buffer, int total_rows, int row_width) override;
        bool broadcastFloats(float *data, size_t count, int root_rank) override;
        void requestAbort() override;
        bool isAbortRequested() const override { return abort_requested_.load(std::memory_order_acquire); }

        // =========================================================================
        // IGlobalTPContext Implementation
        // =========================================================================

        MPI_Comm communicator() const override;
        int domainId() const override;
        const std::vector<int> &worldRanks() const override;
        GlobalDeviceAddress localDevice() const override;
        void barrier() const override;
        bool allgatherBytes(const void *send_data, void *recv_data, size_t byte_count) const override;
        bool gatherVariableFloatRecordsToRoot(
            const float *local_records,
            size_t local_record_count,
            float *root_records,
            size_t root_record_capacity,
            size_t record_width_elements,
            int root_index,
            size_t &gathered_record_count,
            const std::string &stage_name) override;
        /** @copydoc IGlobalTPContext::gatherVariableFloatRecordsToRoot */
        bool gatherVariableFloatRecordsToRoot(
            const float *, size_t, float *, size_t, size_t, int,
            size_t &, const std::string &, std::span<RootedFloatRecordRange>) override;
        bool broadcastFloatElements(
            TensorBase *tensor,
            size_t element_count,
            int root_index,
            const std::string &stage_name) override;
        bool send(const TensorBase *tensor, int dest_index) override;
        bool recv(TensorBase *tensor, int source_index) override;

        // =========================================================================
        // Additional Methods
        // =========================================================================

        /**
         * @brief Check if context is valid (has valid communicator)
         * @return true if communicator is not MPI_COMM_NULL
         */
        bool isValid() const;

        // =========================================================================
        // Node Awareness
        // =========================================================================

        /**
         * @brief Check if all domain ranks are on the same physical node
         *
         * When true, this GlobalTPContext is conceptually a NodeTP context:
         * all participants share the same machine and communicate via UPI or
         * shared memory rather than cross-node networking.
         *
         * @return true if all ranks have the same node_id
         */
        bool isAllRanksOnSameNode() const;

        /**
         * @brief Get the node ID for a specific domain rank
         *
         * @param domain_index Index within this TP domain (0 to degree()-1)
         * @return Node ID, or -1 if domain_index is out of range
         */
        int nodeId(int domain_index) const;

        /**
         * @brief Get node IDs for all ranks in this domain
         *
         * Each element corresponds to the physical node of the rank at that
         * domain index. Ranks with the same node_id are co-located.
         *
         * @return Vector of node IDs (size == degree())
         */
        const std::vector<int> &nodeIds() const;

        /**
         * @brief Get the number of distinct physical nodes in this domain
         * @return Number of unique node IDs (1 if all same node)
         */
        int nodeCount() const;

        std::string collectiveBackendNameForDiagnostics() const;

    private:
        /** @brief The named Perf fixture may invoke the retained SharedSpin gather.
         * No public transport override or independent backend lifetime is exposed;
         * the admitted original context still owns allocation and retirement.
         */
        friend struct test::CPURootedPublicationTransportReplayAccess;
        friend class MoECPUExpertShardRouteStage;
        /**
         * @brief Gather the original ordinary-prefill CPU cohort's replicated route set.
         * @param source Original immutable cohort/member/source selection, never a shape guess.
         * @param packet Original acquired sparse packet; it alone supplies live count and phase.
         * @param owner Exact retained native domain borrower authenticated for this call.
         * @param local Original packed partial prefix, validated against packet before entry.
         * @param root Original root receive allocation; aliases local on root.
         * @param capacity Original common admitted receive capacity in records.
         * @param root_index Original cohort gather root.
         * @param gathered Completed live records on root, zero elsewhere.
         * @param stage Original stage identity for observations/errors.
         * @param ranges Original root-only participant provenance scratch.
         * @param selected Receives actual native policy, including explicit MPI domains.
         * @return Native result; no alternate protocol is attempted after failure.
         * @note Private: arbitrary callers cannot assert replication or pass a count.
         * The stage authenticates the original prepared bank and packet epoch first.
         */
        bool gatherReplicatedCPUExpertPrefillRoutesToRoot(
            const ExpertShardSourceSelection& source,const MoEOverlaySparseRows& packet,
            const std::shared_ptr<IGlobalTPContext>& owner,const float* local,float* root,
            size_t capacity,int root_index,size_t& gathered,const std::string& stage,
            std::span<RootedFloatRecordRange> ranges,CPURootedPublicationTransport& selected);

        /**
         * @brief Gather replicated CPU joint-cohort routes across all execution phases
         *        (`PrefillChunk`, `DecodeToken`, `GroupedVerifier`), selecting transport
         *        strictly from live replicated bytes rather than local buffer capacity.
         */
        bool gatherReplicatedCPUExpertRoutesToRoot(
            const ExpertShardSourceSelection& source,const MoEOverlaySparseRows& packet,
            const std::shared_ptr<IGlobalTPContext>& owner,const float* local,float* root,
            size_t capacity,int root_index,size_t& gathered,const std::string& stage,
            std::span<RootedFloatRecordRange> ranges,CPURootedPublicationTransport& selected,
            std::optional<size_t> record_count_override = std::nullopt);

        /** @brief Shared original gather body; ranges never alter the wire protocol. */
        bool gatherVariableFloatRecordsToRootImpl(
            const float *, size_t, float *, size_t, size_t, int,
            size_t &, const std::string &, std::span<RootedFloatRecordRange>,
            std::optional<CPURootedPublicationTransport> original_selection=std::nullopt);

        // Private constructor - use factory methods
        GlobalTPContext(
            MPI_Comm domain_comm,
            int domain_id,
            int my_rank_in_domain,
            int domain_size,
            std::vector<int> world_ranks,
            bool owns_communicator,
            CollectiveBackendType backend_type = CollectiveBackendType::UPI,
            std::vector<int> node_ids = {},
            std::optional<GlobalDeviceAddress> local_device = std::nullopt,
            std::shared_ptr<PhysicalMemoryAuthority> original_memory = {});
        /** @brief Shared native constructor path; only the closed admitted factory supplies a PMA. */
        static std::unique_ptr<GlobalTPContext> createWithSplitImpl(MPI_Comm base_comm,int domain_id,
            int color,int key,std::optional<GlobalDeviceAddress> local_device,const std::string& hostfile,
            CollectiveBackendType backend,std::shared_ptr<PhysicalMemoryAuthority> original_memory);

        /// Auto-detect node IDs by gathering hostnames over domain_comm_
        void detectNodeIds();

        std::optional<NativeCPUCollectiveProgram::DomainUse> cpu_program_use_; ///< Original native duty, released only at explicit shutdown.
        bool cpu_program_retired_=false;
        MPI_Comm original_cpu_parent_ = MPI_COMM_NULL; ///< Borrowed identity of the admitted CPU split parent.
        std::weak_ptr<GlobalTPContext> original_cpu_owner_; ///< Original shared control block counts retained graph/worker borrowers.
        MPI_Comm domain_comm_;                        ///< Domain-specific MPI communicator
        /**
         * @brief Private point-to-point lane for rooted canonical publication.
         *
         * Packed MoE records are variable-sized messages rather than an MPI
         * collective.  Giving that protocol its own communicator context makes
         * message matching structural: its fixed tag cannot consume an ordinary
         * pipeline send, and an ordinary send cannot consume a publication
         * message.  The communicator is duplicated once during context setup and
         * is never created or replaced in the execution hot path.
         */
        MPI_Comm rooted_publication_comm_ = MPI_COMM_NULL;
        int domain_id_;                               ///< Domain identifier
        int my_rank_in_domain_;                       ///< Our rank within domain (0 to size-1)
        int domain_size_;                             ///< Number of participants
        std::vector<int> world_ranks_;                ///< World ranks of all domain members
        std::optional<GlobalDeviceAddress> local_device_; ///< Bound endpoint; only test contexts may omit it.
        std::vector<int> node_ids_;                   ///< Per-rank node ID (same ID = same physical node)
        bool all_same_node_;                          ///< Cached: all ranks on same node?
        int node_count_;                              ///< Cached: number of distinct nodes
        bool owns_communicator_;                      ///< Whether we created the communicator
        CollectiveBackendType backend_type_;          ///< Backend type for this context
        std::unique_ptr<ICollectiveBackend> backend_; ///< Backend for collective operations (ShmemSpin or UPI)
        std::atomic<bool> abort_requested_{false};    ///< One-sided failure/cancel flag
        /** Persistent requests for one in-flight packed message per participant. */
        std::vector<MPI_Request> rooted_record_requests_;
        /** Root-side duplicate-source guard reused by every packed gather. */
        std::vector<uint8_t> rooted_record_source_seen_;
        /**
         * @brief Rank-local ordinal for backend allreduce submissions.
         *
         * All ranks in a valid TP transaction must submit the same named
         * collective at the same ordinal. The value is intentionally advanced
         * only after argument validation and immediately before backend entry,
         * making paired diagnostic traces useful for locating the first
         * control-flow divergence without adding another collective.
         */
        std::atomic<uint64_t> allreduce_sequence_{0};
    };

} // namespace llaminar2
