/**
 * @file MoEOverlayInferenceTransactionService.h
 * @brief Fixed-slot MPI control channel and remote ExpertOverlay follower.
 *
 * A heterogeneous continuation graph cannot launch a retained graph on another
 * process or GPU backend directly. The continuation rank therefore publishes
 * one immutable @ref MoEOverlayInferenceTransactionTicket immediately before
 * the first sparse dispatch of that graph transaction. The remote rank consumes
 * the ticket, executes exactly the named retained graph, publishes its terminal
 * receipt, and then waits for the next ticket. Compact activations and expert
 * outputs travel through
 * @ref MoEOverlayMPIRankBatchTransport; this control channel never carries model
 * state.
 *
 * Both directions use setup-owned fixed storage. Publishing a ticket retains its
 * bytes in a ring until transport and authenticated graph completion retire.
 * Receiving actively
 * progresses only the exact request whose bytes are required to choose a graph.
 * No blocking MPI wait or hot-path allocation is permitted.
 */

#pragma once

#include "MoEOverlayInferenceInterferenceProbe.h"
#include "MoEOverlayInferenceTransaction.h"
#include "MoEOverlayResidencyAuthority.h"

#include <mpi.h>

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
    class IMPIContext;

    /**
     * @brief Non-blocking sink for one fully retired prefill transaction.
     *
     * The count comes from the authenticated ticket's real rows, never its
     * padded graph bucket. Production binds this to the process-local device
     * controller's coalescing counter. The sink must not launch policy, perform
     * MPI, allocate, or wait; returning false makes the command terminal.
     */
    using MoEOverlayRetiredPrefillProgressSink =
        std::function<bool(std::uint64_t completed_tokens,
                           std::string *error)>;

    /**
     * @brief Non-blocking sink for device-authenticated decode progress.
     *
     * Hosted HIP generation publishes a cumulative committed-token count in
     * its immutable scheduler ticket.  The transaction coordinator converts
     * consecutive snapshots into an exactly-once positive delta only after
     * the matching sparse graph sequence retires. Production binds this sink
     * to the process-local background maintenance authority: either the
     * topology-wide device controller or the host-authoritative service, never
     * both. It must not run policy, perform MPI, allocate, or wait.
     */
    using MoEOverlayRetiredDecodeProgressSink =
        std::function<bool(std::uint64_t completed_tokens,
                           std::string *error)>;

    /** @brief Exact terminal owned by one continuation graph participant. */
    enum class MoEOverlayInferenceCompletionBoundaryKind : std::uint8_t
    {
        Unspecified = 0,  ///< Invalid setup state; callers must choose.
        HostSynchronous, ///< CPU graph calls return only after execution.
        DeviceEvent,     ///< GPU graph completion is proven by an exact event.
    };

    /** @brief Result of receiving one authenticated fixed-size control ticket. */
    struct MoEOverlayInferenceTransactionReceiveResult
    {
        bool ok = false; ///< True only when exactly one complete ticket arrived.
        MoEOverlayInferenceTransactionTicket ticket{}; ///< Received immutable value.
        std::string error; ///< Stable failure diagnostic; empty on success.
    };

    /**
     * @brief One direct root-to-follower MPI control lane.
     *
     * A source instance publishes and a target instance receives. The class is
     * intentionally rank-pair scoped: multi-rank overlays create one lane for
     * each follower rank, so a slow endpoint cannot make unrelated ranks enter
     * a control collective merely to learn that no work targets them yet.
     */
    class MoEOverlayMPIInferenceTransactionChannel final
    {
    public:
        /** @brief Immutable communicator, rank pair, and fixed send-ring size. */
        struct Config
        {
            std::shared_ptr<IMPIContext> mpi_ctx; ///< Exact control communicator.
            int source_world_rank = -1; ///< Continuation authority publishing tickets.
            int target_world_rank = -1; ///< Remote sparse-graph follower.
            std::size_t send_slot_count = 4; ///< Stable ticket slots retained by source.
        };

        /**
         * @brief Bind one rank-pair control lane and allocate its fixed slots.
         * @throws std::invalid_argument for an invalid context, rank, or capacity.
         */
        explicit MoEOverlayMPIInferenceTransactionChannel(Config config);

        /** @brief Drain endpoint-owned sends; unjoined execution ownership is fatal. */
        ~MoEOverlayMPIInferenceTransactionChannel();

        MoEOverlayMPIInferenceTransactionChannel(
            const MoEOverlayMPIInferenceTransactionChannel &) = delete;
        MoEOverlayMPIInferenceTransactionChannel &operator=(
            const MoEOverlayMPIInferenceTransactionChannel &) = delete;
        MoEOverlayMPIInferenceTransactionChannel(
            MoEOverlayMPIInferenceTransactionChannel &&) = delete;
        MoEOverlayMPIInferenceTransactionChannel &operator=(
            MoEOverlayMPIInferenceTransactionChannel &&) = delete;

        /**
         * @brief Publish one ticket and prepost its exact graph-completion receive.
         *
         * Completion means MPI owns an immutable transport slot. The caller may
         * immediately release or mutate its original ticket value.
         */
        bool publish(
            const MoEOverlayInferenceTransactionTicket &ticket,
            std::string *error = nullptr);

        /**
         * @brief Join the exact remote graph terminal before reusing its source slot.
         * @param ticket Original execution ticket, including command, epoch, and geometry.
         * @param error Optional failure diagnostic.
         * @return True only after the follower's identical completion receipt arrives.
         *
         * Numerical returns are not retirement evidence: an empty route can have
         * no return payload while its follower graph is still using the placement.
         */
        bool awaitCompletion(
            const MoEOverlayInferenceTransactionTicket &ticket,
            std::string *error = nullptr);

        /** @brief Poll one exact remote receipt and local send release without waiting. */
        MoEOverlayInferenceCompletionFenceProgress tryAwaitCompletion(
            const MoEOverlayInferenceTransactionTicket &ticket, std::string *error = nullptr);

        /** @brief Progress one ticket receive without waiting; empty success means pending. */
        [[nodiscard]] MoEOverlayInferenceTransactionReceiveResult tryReceive();

        /** @return Fixed bound on concurrently retained transaction identities. */
        [[nodiscard]] std::size_t slotCapacity() const noexcept { return config_.send_slot_count; }

        /**
         * @brief Receive exactly one ticket required by the follower scheduler.
         *
         * This is a true control dependency: the target cannot choose a retained
         * graph until the ticket arrives. The implementation progresses the
         * non-blocking receive with `MPI_Test` under the standard timeout.
         */
        [[nodiscard]] MoEOverlayInferenceTransactionReceiveResult receive();

        /** @return Continuation authority fixed at construction. */
        [[nodiscard]] int sourceWorldRank() const noexcept
        {
            return config_.source_world_rank;
        }

        /** @return Remote follower rank fixed at construction. */
        [[nodiscard]] int targetWorldRank() const noexcept
        {
            return config_.target_world_rank;
        }

        /** @return MPI world rank of this process on the bound communicator. */
        [[nodiscard]] int localWorldRank() const noexcept;

        /** @return Number of control slots still owned by transport or graph completion. */
        [[nodiscard]] std::size_t inFlightSendCount() const noexcept;

    private:
        // Only the owner that joins executor return and protocol retirement can
        // produce this terminal edge. Graph callers cannot fabricate completion.
        friend class MoEOverlayInferenceTransactionFollower;

        /**
         * @brief Publish completion of the follower's currently executing graph.
         * @param ticket Exact receive identity after executor and protocol retirement.
         * @param error Optional failure diagnostic.
         * @return True once setup-owned storage retains the immutable receipt.
         *
         * This edge carries no sampler, KV, or model state and is private to the
         * follower lifecycle authority rather than an ordinary graph-facing API.
         */
        bool publishCompletion(
            const MoEOverlayInferenceTransactionTicket &ticket,
            std::string *error = nullptr);

        /** @brief A transport send and a graph terminal have distinct lifetimes. */
        enum class SlotLifecycle : std::uint8_t
        {
            Available,
            Sending,
            AwaitingGraphCompletion,
            Failed,
        };

        /** @brief Receiving another ticket must not overwrite an unretired identity. */
        enum class ReceiveLifecycle : std::uint8_t
        {
            Idle,
            Receiving,
            Executing,
            Failed,
        };

        /** @brief Setup-owned immutable ticket, receipt, and their exact MPI requests. */
        struct SendSlot
        {
            MoEOverlayInferenceTransactionTicket ticket{};
            MoEOverlayInferenceTransactionTicket completion_ticket{};
            MPI_Request request = MPI_REQUEST_NULL;
            MPI_Request completion_request = MPI_REQUEST_NULL;
            SlotLifecycle lifecycle = SlotLifecycle::Available;
        };

        /** @brief Retire sends completed by one non-blocking progress pass. */
        void progressSendSlots() const;

        /** @brief Return one reusable send slot, progressing bounded backpressure. */
        SendSlot *acquireSendSlot(std::string *error);

        /** @brief Progress one exact request until completion or timeout. */
        bool progressRequestToCompletion(
            MPI_Request *request,
            MPI_Status *status,
            const char *operation,
            std::string *error) const;

        /** @brief Drain sends on both endpoints; unjoined graph ownership is fatal. */
        void drainNoexcept() noexcept;

        Config config_;
        mutable std::vector<SendSlot> send_slots_;
        std::size_t next_send_slot_ = 0;
        std::vector<MoEOverlayInferenceTransactionTicket> executing_tickets_; ///< Setup-bounded unretired receive identities.
        MoEOverlayInferenceTransactionTicket receive_ticket_{};
        MPI_Request receive_request_ = MPI_REQUEST_NULL;
        ReceiveLifecycle receive_lifecycle_ = ReceiveLifecycle::Idle;
    };

    /**
     * @brief Retained graph authority used by the remote transaction follower.
     *
     * Implementations own graph selection, device streams, prepared weights, and
     * sparse data-plane execution. They must not sample, mutate continuation KV,
     * or manufacture token state merely because a control ticket arrived.
     */
    /** @brief Explicit immediate terminal or retained poll-only native completion ownership. */
    struct MoEOverlayInferenceAsyncSubmission
    {
        MoEOverlayInferenceCompletionFenceProgress progress = MoEOverlayInferenceCompletionFenceProgress::Failed;
        std::shared_ptr<IMoEOverlayInferenceCompletionFence> completion;
    };

    class IMoEOverlayInferenceTransactionExecutor
    {
    public:
        virtual ~IMoEOverlayInferenceTransactionExecutor() = default;

        /** @brief Submit one graph; Pending must retain the actual producer's armed native fence. */
        virtual MoEOverlayInferenceAsyncSubmission submitMoEOverlayInferenceTransaction(
            const MoEOverlayInferenceTransactionTicket &ticket, std::string *error = nullptr)
        {
            return {executeMoEOverlayInferenceTransaction(ticket, error) ?
                MoEOverlayInferenceCompletionFenceProgress::Ready :
                MoEOverlayInferenceCompletionFenceProgress::Failed, {}};
        }

        /**
         * @brief Execute exactly the graph family and geometry named by a ticket.
         * @param ticket Already-authenticated execution ticket.
         * @param error Optional failure diagnostic.
         * @return True after graph work and its return handoff complete.
         */
        virtual bool executeMoEOverlayInferenceTransaction(
            const MoEOverlayInferenceTransactionTicket &ticket,
            std::string *error = nullptr) = 0;
    };

    /** @brief Role and geometry supplied at one root graph-launch boundary. */
    struct MoEOverlayInferenceExecutionDescriptor
    {
        MoEOverlayInferenceGraphRole graph_role =
            MoEOverlayInferenceGraphRole::None; ///< Exact retained graph family.
        std::uint64_t logical_step_id = 0; ///< Sparse data-plane operation id.
        std::uint64_t placement_epoch = 0; ///< Immutable residency bank epoch.
        int request_count = 0; ///< Logical requests represented by this graph.
        int logical_rows_per_request = 0; ///< Live rows per logical request.
        int physical_rows_per_request = 0; ///< Captured/admitted rows per request.
        int draft_depth = -1; ///< Admitted speculative width, when applicable.
        int sidecar_depth = -1; ///< Speculative ordinal, not learned graph depth.
        /**
         * Complete logical prefill schedule containing this graph ticket.
         *
         * The coordinator fills this field from its schedule declaration; an
         * ordinary graph caller must leave it invalid.  Carrying it on every
         * authenticated segment lets a remote follower time the same complete
         * interval without owning tokens or recreating root scheduling policy.
         */
        MoEOverlayInferenceWorkloadIdentity prefill_schedule_workload{};
        /**
         * Coordinator-owned cumulative decode frontier for follower cadence.
         * Ordinary graph callers leave this zero; the rank-wide transaction
         * coordinator overwrites it from the authenticated hosted ticket before
         * comparing symmetric descriptors or publishing remote work.
         */
        std::uint64_t retired_decode_progress_tokens = 0u;

        bool operator==(
            const MoEOverlayInferenceExecutionDescriptor &) const = default;
    };

    /** @brief Source-owned transaction retained through local and remote graph completion. */
    struct MoEOverlayPublishedInferenceTransaction
    {
        bool ok = false; ///< True only after the control ticket was submitted.
        std::size_t slot_index =
            MoEOverlayInferenceAdmission::kNoSlot; ///< Source lifecycle slot.
        MoEOverlayInferenceTransactionTicket ticket{}; ///< Exact published value.
        std::string error; ///< Stable failure diagnostic.
    };

    /**
     * @brief Continuation-side authority for one direct follower lane.
     *
     * A caller opens one outer command, publishes a ticket immediately before
     * launching its matching continuation graph, then retires the returned
     * handle only after that graph has consumed the remote return. This keeps
     * the source slot live for the same interval as the remote data-plane work
     * and makes an early Complete ticket structurally impossible.
     */
    class IMoEOverlayInferenceTransactionPublisher
    {
    public:
        virtual ~IMoEOverlayInferenceTransactionPublisher() = default;

        /** @brief Open one root-authoritative outer inference command. */
        virtual bool beginCommand(
            const MoEOverlayInferenceCommandIdentity &command,
            std::string *error = nullptr) = 0;
        /** @brief Publish one exact retained-graph execution ticket. */
        [[nodiscard]] virtual MoEOverlayPublishedInferenceTransaction publish(
            const MoEOverlayInferenceExecutionDescriptor &descriptor) = 0;
        /** @brief Join remote graph completion after local return consumption, then retire. */
        virtual bool retire(
            const MoEOverlayPublishedInferenceTransaction &transaction,
            std::string *error = nullptr) = 0;
        /** @brief Poll retirement; unsupported publishers fail instead of blocking implicitly. */
        virtual MoEOverlayInferenceCompletionFenceProgress tryRetire(
            const MoEOverlayPublishedInferenceTransaction &, std::string *error = nullptr)
        {
            if (error) *error = "Publisher has no asynchronous retirement implementation";
            return MoEOverlayInferenceCompletionFenceProgress::Failed;
        }
        /** @brief Publish the successful terminal ticket. */
        virtual bool complete(
            std::uint64_t placement_epoch,
            std::uint64_t retired_decode_progress_tokens,
            std::string *error = nullptr) = 0;
        /** @brief Publish a fatal terminal ticket. */
        virtual bool abort(
            std::uint64_t placement_epoch,
            int error_code,
            std::string *error = nullptr) = 0;
        /** @return Immutable source/target topology for this publisher lane. */
        [[nodiscard]] virtual const MoEOverlayInferenceTopologyIdentity &
        topologyIdentity() const noexcept = 0;
    };

    class MoEOverlayInferenceTransactionPublisher final
        : public IMoEOverlayInferenceTransactionPublisher
    {
    public:
        /** @brief Fixed control lane and the identical source-side protocol. */
        struct Config
        {
            std::shared_ptr<MoEOverlayMPIInferenceTransactionChannel> channel;
            MoEOverlayInferenceTransactionProtocol::Config protocol;
        };

        /**
         * @brief Bind a continuation-owned publisher.
         * @throws std::invalid_argument for a missing lane or rank mismatch.
         */
        explicit MoEOverlayInferenceTransactionPublisher(Config config);

        /** @brief Open the next monotonic inference command. */
        bool beginCommand(
            const MoEOverlayInferenceCommandIdentity &command,
            std::string *error = nullptr) override;

        /**
         * @brief Publish one execution ticket and retain its source slot.
         * @return Handle that must be passed exactly once to @ref retire.
         */
        [[nodiscard]] MoEOverlayPublishedInferenceTransaction publish(
            const MoEOverlayInferenceExecutionDescriptor &descriptor) override;

        /** @brief Join the exact follower receipt after local sparse return consumption. */
        bool retire(
            const MoEOverlayPublishedInferenceTransaction &transaction,
            std::string *error = nullptr) override;

        /** @brief Poll exact remote completion and release its protocol slot only when ready. */
        MoEOverlayInferenceCompletionFenceProgress tryRetire(
            const MoEOverlayPublishedInferenceTransaction &transaction, std::string *error = nullptr) override;

        /** @brief Publish the successful terminal after every handle retired. */
        bool complete(
            std::uint64_t placement_epoch,
            std::uint64_t retired_decode_progress_tokens,
            std::string *error = nullptr) override;

        /** @brief Publish a process-fatal terminal for the active command. */
        bool abort(
            std::uint64_t placement_epoch,
            int error_code,
            std::string *error = nullptr) override;

        /** @inheritdoc IMoEOverlayInferenceTransactionPublisher */
        [[nodiscard]] const MoEOverlayInferenceTopologyIdentity &
        topologyIdentity() const noexcept override
        {
            return protocol_.topologyIdentity();
        }

        /** @return Source protocol state for orchestration diagnostics. */
        [[nodiscard]] MoEOverlayInferenceProtocolState state() const noexcept
        {
            return protocol_.state();
        }

        /** @return Original protocol's last authenticated epoch, including transaction advances. */
        [[nodiscard]] std::uint64_t currentPlacementEpoch() const noexcept
        {
            return protocol_.currentPlacementEpoch();
        }

        /** @return Ordinal that the next execution or terminal must use. */
        [[nodiscard]] std::uint64_t nextTransactionOrdinal() const noexcept
        {
            return protocol_.nextTransactionOrdinal();
        }

    private:
        /** @brief Prove the source process owns this channel and topology. */
        void validateConstruction() const;
        /** @brief Publish one terminal action through the shared validator. */
        bool publishTerminal(
            MoEOverlayInferenceTransactionAction action,
            std::uint64_t placement_epoch,
            std::uint64_t retired_decode_progress_tokens,
            int error_code,
            std::string *error);

        std::shared_ptr<MoEOverlayMPIInferenceTransactionChannel> channel_;
        MoEOverlayInferenceTransactionProtocol protocol_;
        MoEOverlayInferenceCommandIdentity active_command_{};
    };

    /** @brief Participant-local lease for one rank-wide published graph ticket. */
    struct MoEOverlayInferenceParticipantGraphBinding
    {
        bool ok = false; ///< False only for a coordinator/protocol defect.
        bool active = false; ///< False when no outer overlay command is open.
        bool owns_ticket_authority = false; ///< This participant owns the one remote publication edge.
        std::uint64_t group_id = 0; ///< Rank-wide graph invocation identity.
        int participant_index = -1; ///< Exact continuation participant owner.
        std::uint64_t request_generation = 0; ///< Wire generation to stamp.
        std::uint64_t sequence_id = 0; ///< Rank-local immutable sequence identity.
        int sequence_graph_ordinal = -1; ///< Zero-based role ordinal in sequence.
        int sequence_graph_count = 0; ///< Complete admitted sequence cardinality.
        MoEOverlayInferenceExecutionDescriptor descriptor{}; ///< Effective geometry.
        std::string error; ///< Stable failure diagnostic.

        /** @return Whether this graph acquires the sequence residency lease. */
        [[nodiscard]] bool beginsSequence() const noexcept
        {
            return active && sequence_id != 0 &&
                   sequence_graph_ordinal == 0 &&
                   sequence_graph_count > 0;
        }

        /** @return Whether this graph publishes the sequence terminal. */
        [[nodiscard]] bool endsSequence() const noexcept
        {
            return active && sequence_id != 0 &&
                   sequence_graph_count > 0 &&
                   sequence_graph_ordinal == sequence_graph_count - 1;
        }
    };

    /** @brief Role owned by one process-local segment of a global transaction. */
    enum class MoEOverlayInferenceCoordinatorSegmentRole : std::uint8_t
    {
        Continuation = 0, ///< Dense continuation graph group and ticket authority.
        ExpertFollower,  ///< Original retained sparse-expert endpoints, local or remote.
    };

    /**
     * @brief Sealed serving-family representation owned by one rank segment.
     *
     * There is deliberately no unresolved value. A segment may enter the
     * coordinator plan only after the rank-synchronized serving-family phase
     * has either materialized every native executable or certified every eager
     * host endpoint. This keeps setup capability discovery out of inference.
     */
    enum class MoEOverlayInferenceSegmentMaterializationKind : std::uint8_t
    {
        NativeDeviceExecutable = 0, ///< CUDA/HIP executable family is resident.
        EagerHostGraph,             ///< CPU declarative endpoints are certified.
    };

    /**
     * @brief Immutable global segment plan for one heterogeneous graph family.
     *
     * A transaction ticket selects one complete process-local retained graph,
     * not an individual MoE layer. Consequently the plan contains one
     * continuation-rank segment and one segment per remote expert-follower
     * rank. `local_participant_count` records the native/CPU endpoints composed
     * by that process-local transaction without pretending they are independent
     * cross-rank ticket boundaries.
     *
     * The plan can be created only through
     * @ref sealAfterSynchronizedMaterialization. The caller must have completed
     * the rank-synchronized serving-family phase first; construction then binds
     * that proof to the exact graph-family generation consumed by every ticket
     * publisher. Runtime PerfStats merely mirrors this production authority.
     */
    class MoEOverlayInferenceCoordinatorGraphPlan final
    {
    public:
        /** @brief One process-local graph transaction in the global schedule. */
        struct Segment
        {
            MoEOverlayInferenceCoordinatorSegmentRole role =
                MoEOverlayInferenceCoordinatorSegmentRole::Continuation;
            MoEOverlayInferenceSegmentMaterializationKind materialization =
                MoEOverlayInferenceSegmentMaterializationKind::
                    NativeDeviceExecutable;
            int world_rank = -1; ///< Exact MPI rank executing this segment.
            std::size_t local_participant_count = 0; ///< Endpoints composed locally.

            bool operator==(const Segment &) const = default;
        };

        /**
         * @brief Seal a complete deterministic plan after graph-family consensus.
         * @param graph_family_generation Exact generation embedded in tickets.
         * @param segments One continuation plus every original local/remote expert endpoint group.
         * @return Valid immutable plan in deterministic role/rank order.
         * @throws std::invalid_argument when the plan is incomplete or aliases a
         *         role on a rank, continuation authority, or follower boundary.
         */
        static MoEOverlayInferenceCoordinatorGraphPlan
        sealAfterSynchronizedMaterialization(
            std::uint64_t graph_family_generation,
            std::vector<Segment> segments);

        /** @return Whether this value contains one complete global plan. */
        [[nodiscard]] bool valid() const noexcept;

        /** @return Exact graph-family generation represented by the plan. */
        [[nodiscard]] std::uint64_t graphFamilyGeneration() const noexcept
        {
            return graph_family_generation_;
        }

        /** @return Number of process-local segments in one global replay. */
        [[nodiscard]] std::size_t segmentCount() const noexcept
        {
            return segments_.size();
        }

        /** @return Number of remote expert-follower rank segments. */
        [[nodiscard]] std::size_t followerSegmentCount() const noexcept;

        /** @return Number of segments backed by native device executables. */
        [[nodiscard]] std::size_t nativeSegmentCount() const noexcept;

        /** @return Number of segments backed by certified eager host graphs. */
        [[nodiscard]] std::size_t eagerHostSegmentCount() const noexcept;

        /** @return Total local endpoints composed by all native segments. */
        [[nodiscard]] std::size_t nativeParticipantCount() const noexcept;

        /** @return Exact continuation authority rank, or -1 when invalid. */
        [[nodiscard]] int continuationWorldRank() const noexcept;

        /**
         * @brief Find the unique segment owned by @p world_rank.
         * @return Stable plan-owned pointer, or null when the rank is absent or ambiguous.
         */
        [[nodiscard]] const Segment *segmentForWorldRank(
            int world_rank) const noexcept;

        /**
         * @brief Find an exact original endpoint role on one actual world rank.
         * @param world_rank Original process rank; no synthetic ranks are introduced.
         * @param role Dense continuation or retained expert endpoint ownership.
         * @return Stable plan-owned pointer, or null for missing/ambiguous membership.
         */
        [[nodiscard]] const Segment *segmentForWorldRank(
            int world_rank, MoEOverlayInferenceCoordinatorSegmentRole role) const noexcept;

        /** @return Deterministically ordered immutable segment inventory. */
        [[nodiscard]] const std::vector<Segment> &segments() const noexcept
        {
            return segments_;
        }

    private:
        std::uint64_t graph_family_generation_ = 0;
        std::vector<Segment> segments_;
    };

    /**
     * @brief Publish one control ticket for a symmetric continuation rank.
     *
     * LocalTP participants enter the same graph invocation independently. Entry
     * reserves one immutable descriptor and operation id but does not publish it.
     * The planner-resolved continuation root reaching its exact executable
     * launch boundary arms the group and publishes one ticket to every remote
     * rank; sibling participants authenticate that same armed descriptor. This
     * prevents a follower from
     * starting its bounded activation epoch while a continuation parent is still
     * undergoing cold native capture. Source protocol slots remain live until the
     * caller presents the exact completion boundary for that graph sequence. All
     * vectors and participant masks are allocated during construction.
     */
    class MoEOverlayInferenceTransactionCoordinator final
    {
    public:
        /**
         * @brief Immutable successor selected by one authenticated hosted ticket.
         *
         * A retained hosted transaction can advance only to an ordinary serial
         * decode sequence, a positive-depth speculative sequence, or the
         * command terminal.  Encoding those alternatives in a type rather than
         * an integer/optional pair prevents ordinary depth zero from being
         * misread as an invalid MTP depth.
         */
        class HostedGraphSequenceTransition final
        {
        public:
            /** @brief Exact semantic successor represented by this transition. */
            enum class Kind : std::uint8_t
            {
                OrdinaryDecode, ///< Open one serial MainDecode graph sequence.
                SpeculativeMTP, ///< Open one positive-depth MTP graph sequence.
                Terminal,       ///< Retire the completed sequence without a successor.
            };

            /** @brief Build the only valid ordinary successor (serial depth zero). */
            [[nodiscard]] static constexpr HostedGraphSequenceTransition ordinaryDecode() noexcept
            {
                return {Kind::OrdinaryDecode, 0, false};
            }

            /**
             * @brief Build a speculative successor with its controller-selected depth.
             * @param draft_depth Positive depth; the coordinator validates family capacity.
             * @param skip_neural_draft True when prompt-suffix speculation bypasses all
             *        neural MTPDraft sidecars and submits only MTPGroupedVerifier.
             */
            [[nodiscard]] static constexpr HostedGraphSequenceTransition speculativeMTP(
                int draft_depth,
                bool skip_neural_draft = false) noexcept
            {
                return {Kind::SpeculativeMTP, draft_depth, skip_neural_draft};
            }

            /** @brief Build the command-terminal successor. */
            [[nodiscard]] static constexpr HostedGraphSequenceTransition terminal() noexcept
            {
                return {Kind::Terminal, -1, false};
            }

            /** @return Semantic successor category without exposing mutable state. */
            [[nodiscard]] constexpr Kind kind() const noexcept { return kind_; }

            /**
             * @return Exact sequence depth, or -1 when @ref kind is Terminal.
             *
             * Ordinary decode deliberately returns zero.  Callers must inspect
             * @ref kind rather than inferring policy from this numeric value.
             */
            [[nodiscard]] constexpr int draftDepth() const noexcept
            {
                return draft_depth_;
            }

            /** @return True when prompt-suffix speculation skips neural MTPDraft graphs. */
            [[nodiscard]] constexpr bool skipNeuralDraft() const noexcept
            {
                return skip_neural_draft_;
            }

            /** @brief Compare two authenticated ticket decisions exactly. */
            [[nodiscard]] constexpr bool operator==(
                const HostedGraphSequenceTransition &) const noexcept = default;

        private:
            /** @brief Construct only through the explicit semantic factories. */
            constexpr HostedGraphSequenceTransition(
                Kind kind,
                int draft_depth,
                bool skip_neural_draft) noexcept
                : kind_(kind),
                  draft_depth_(draft_depth),
                  skip_neural_draft_(skip_neural_draft)
            {
            }

            Kind kind_; ///< Immutable policy selected by the device ticket.
            int draft_depth_; ///< Depth meaningful only for ordinary/MTP successors.
            bool skip_neural_draft_; ///< True when suffix match bypasses MTPDraft graphs.
        };

        /** @brief Setup-owned publishers and fixed command capacities. */
        struct Config
        {
            std::vector<
                std::shared_ptr<IMoEOverlayInferenceTransactionPublisher>>
                publishers; ///< One direct lane per remote follower rank.
            MoEOverlayInferenceCoordinatorGraphPlan
                graph_plan; ///< Sealed complete heterogeneous transaction plan.
            int continuation_participant_count = 0; ///< Symmetric local graph count.
            int ticket_authority_participant_index = -1; ///< Planner-resolved LocalTP child owning the remote packet parent.
            std::vector<MoEOverlayInferenceCompletionBoundaryKind>
                participant_completion_boundaries; ///< Exact CPU/GPU terminal for every continuation child.
            std::size_t max_transactions_per_command = 0; ///< Fixed retained ring.
            int max_mtp_draft_depth = 0; ///< Maximum admitted speculative width.
            /** Optional process-local device-controller wake sideband. */
            MoEOverlayRetiredPrefillProgressSink
                retired_prefill_progress_sink;
            /** Optional process-local maintenance wake for retired hosted sequences. */
            MoEOverlayRetiredDecodeProgressSink
                retired_decode_progress_sink;
            /**
             * Host RCU authority whose current epoch is pinned per sequence.
             * Device-resident homogeneous controllers leave this empty because
             * their captured epoch arena owns the equivalent lease entirely on
             * device.
             */
            std::shared_ptr<MoEOverlayResidencyAuthority>
                residency_authority;
        };

        /** @brief Validate topology and allocate every command-local slot. */
        explicit MoEOverlayInferenceTransactionCoordinator(Config config);

        /**
         * @brief Bind the one-shot calibration probe before command admission.
         *
         * The coordinator owns the only rank-wide view of a heterogeneous
         * prefill graph group.  Binding here lets it time each real retained
         * chunk from first participant entry through last participant finish,
         * while the ordinary RankOrchestrator scope remains responsible for
         * non-segmented phases. Rebinding the same owner is idempotent; changing
         * it or binding after a command starts is rejected.
         *
         * @param probe Model-lifetime lock-free timing authority.
         * @param error Optional stable validation diagnostic.
         * @return True when future prefill groups own the probe boundary.
         */
        bool bindPrefillInterferenceProbe(
            std::shared_ptr<MoEOverlayInferenceInterferenceProbe> probe,
            std::string *error = nullptr);

        /**
         * @brief Declare one complete segmented-prefill calibration interval.
         *
         * This call precedes the first graph of a caller-visible chunk schedule.
         * It claims the probe once for the aggregate workload, stamps the same
         * identity into every remote execution ticket, and defers completion to
         * the final continuation graph's exact participant-event fence.  A
         * declaration is retained even when no probe request is armed, which
         * prevents a request published mid-schedule from timing a misleading
         * tail segment.
         *
         * @param workload Exact complete bucket/chunk schedule identity.
         * @param error Optional stable lifecycle diagnostic.
         * @return True when this schedule exclusively owns the next declared
         *         number of main-prefill transactions.
         */
        bool declarePrefillInterferenceSchedule(
            MoEOverlayInferenceWorkloadIdentity workload,
            std::string *error = nullptr);

        /**
         * @brief Execute finite complete commands under one original host placement.
         * @param body Original synchronous caller; executes outside the coordinator lock.
         * @return Exact parent and fully retired original descendant sequence interval.
         * @throws std::logic_error For unsupported, nested, active or incomplete scope.
         *
         * Ordinary current admission remains unchanged outside this scope. Its
         * checked descendants may enter while publication is reserved because
         * their live parent already owns that original inference boundary.
         * A terminal callback exception releases the parent and is rethrown;
         * missing native completion uses original abort and remains fatal.
         */
        MoEOverlayInferencePlacementScopeObservation withMoEOverlayInferencePlacementScope(
            const std::function<void()> &body);

        /**
         * @brief Admit an outer command only from the original sealed continuation rank.
         * @param world_rank Actual original overlay communicator rank, including world-one publishers.
         * @param command Original request generation, monotonic command identity and admitted epoch floor.
         * @param error Optional stable rejection diagnostic.
         * @return True after existing publisher admission; false before publication for foreign/stale identity.
         * @note The epoch is a scheduling floor. Device packet kernels authenticate the live bank ticket.
         */
        bool beginRootCommand(int world_rank, const MoEOverlayInferenceCommandIdentity &command,
            std::string *error = nullptr);

        /**
         * @brief Open one monotonic command on every target publisher.
         * @param command Original request, command and admitted epoch-floor identity.
         * @param error Optional stable publication diagnostic.
         * @return Whether every original publisher admitted the command.
         */
        bool beginCommand(
            const MoEOverlayInferenceCommandIdentity &command,
            std::string *error = nullptr);

        /**
         * @brief Open one bounded graph sequence inside the outer command.
         *
         * Zero names an ordinary serial transaction. A positive value names one
         * complete speculative transaction containing every recurrent sidecar
         * followed by one grouped verifier. Device-resident generation may open
         * many such sequences under one decode command, including different
         * dynamic depths, but only after the previous sequence's sparse return
         * has been proven complete and retired through
         * @ref retireCompletedGraphSequence.
         *
         * @param draft_depth Controller-selected speculative width, or zero.
         * @param error Optional stable failure diagnostic.
         * @return True when the next graph may enter this sequence.
         */
        bool beginGraphSequence(
            int draft_depth,
            std::string *error = nullptr);

        /**
         * @brief Open the one-row decode bridge at a restored-prefix boundary.
         *
         * A prefix harvest schedule may end with a complete prefill chunk and
         * then one real token. Retire that chunk through the ordinary publisher
         * completion contract before opening the depth-zero decode sequence.
         * A direct one-row suffix has no preceding chunk and opens from idle.
         * Any declared finite prefill interval closes at its exact terminal
         * ordinal before the suffix starts; decode is outside that interval.
         * Live, incomplete, speculative and non-prefill sequences are rejected;
         * this transition never discards slots or synchronizes a device.
         *
         * @param error Optional stable rejection or retirement diagnostic.
         * @return True when the restored-prefix serial decode graph may enter.
         */
        bool beginRestoredPrefixDecodeSequence(std::string *error = nullptr);

        /**
         * @brief Admit the current participant into a serial prefill sequence.
         *
         * Every continuation participant calls this immediately before its
         * matching main-prefill graph scope. The first participant opens the
         * depth-zero sequence. When a bounded prefill schedule advances to its
         * next chunk, the first entrant retires the fully submitted prior
         * sequence and opens the next one; symmetric siblings then join that
         * same sequence. Decode and MTP callers remain explicitly controlled by
         * @ref beginGraphSequence and cannot use this prefill-only transition.
         *
         * An ahead participant whose previous graph has already been submitted
         * waits here until every sibling has submitted that same graph. This is
         * a rank-local host submission barrier at an explicitly heterogeneous
         * graph boundary; it never synchronizes a GPU stream or copies model
         * state to the host.
         *
         * @param participant_index Stable continuation participant ordinal.
         * @param error Optional stable failure diagnostic.
         * @return True when one current MainPrefill graph group may enter.
         */
        bool admitSerialPrefillGraph(
            int participant_index,
            std::string *error = nullptr);

        /**
         * @brief Enter one participant into the current symmetric graph group.
         *
         * The first entrant allocates a command-local operation id and reserves
         * every target handle. Publication is deferred to the designated ticket
         * authority's @ref armParticipantGraph call so cold capture cannot
         * consume a follower epoch. An ahead participant waits, with the
         * standard bounded collective timeout, for every sibling to submit the
         * current graph before entering the next one. This wait protects only
         * rank-local host metadata; device streams continue asynchronously.
         */
        [[nodiscard]] MoEOverlayInferenceParticipantGraphBinding
        beginParticipantGraph(
            MoEOverlayInferenceExecutionDescriptor descriptor,
            int participant_index);

        /**
         * @brief Publish the reserved graph ticket at an executable launch edge.
         *
         * Only the planner-resolved ticket-authority binding may publish every
         * target lane. Repeated calls from that same binding are idempotent;
         * sibling and stale bindings are rejected. The authority invokes it
         * immediately before its GPU executable launch, after capture and
         * instantiation have completed.
         *
         * @param binding Exact binding returned by @ref beginParticipantGraph.
         * @param error Optional stable failure diagnostic.
         * @return True when the group is armed or was already armed by a sibling.
         */
        bool armParticipantGraph(
            const MoEOverlayInferenceParticipantGraphBinding &binding,
            std::string *error = nullptr);

        /** @brief Finish one participant; the last finisher seals the group. */
        bool finishParticipantGraph(
            const MoEOverlayInferenceParticipantGraphBinding &binding,
            bool execution_succeeded,
            std::string *error = nullptr);

        /**
         * @brief Bind an active prefill probe to its exact GPU terminal event.
         *
         * Every GPU participant calls this from the forward engine's
         * post-launch hook on its exact producer stream. If no probe claimed
         * this graph, the call is an allocation-free no-op and does not record
         * the reusable event. The coordinator publishes one aggregate probe
         * fence only after every continuation participant has supplied its
         * configured CPU-call or GPU-event terminal.
         *
         * @param logical_step_id Active graph descriptor operation id.
         * @param participant_index Exact continuation participant caller.
         * @param event Setup-owned participant-local persistent backend event.
         * @param producer_stream Exact non-null graph terminal stream.
         * @param error Optional precise lifecycle/backend diagnostic.
         * @return True when no sample was active or device completion owns it.
         */
        bool deferPrefillInterferenceCompletionAtDeviceTerminal(
            std::uint64_t logical_step_id,
            int participant_index,
            std::shared_ptr<IMoEOverlayInferenceCompletionEvent> event,
            void *producer_stream,
            std::string *error = nullptr);

        /**
         * @brief Recycle the current fixed slots after an exact return fence.
         *
         * The caller may invoke this only after the submitted continuation graph
         * has consumed every remote sparse return. For hosted retained generation,
         * observing the next authenticated device dispatch ticket is that fence;
         * for the terminal sequence, terminal-result publication is the fence.
         * No MPI wait is introduced here: each publisher merely advances its
         * already-completed protocol slots back to Available.
         *
         * @param error Optional stable failure diagnostic.
         * @return True when all sequence slots were retired and may be reused.
         */
        bool retireCompletedGraphSequence(std::string *error = nullptr);

        /**
         * @brief Idempotently advance one hosted device-generation sequence.
         *
         * Every symmetric continuation participant presents the same
         * authenticated dispatch-ticket transaction id before submitting its
         * retained branch. The first caller retires the completed sparse graph
         * sequence and, for a non-terminal ticket, opens the controller-selected
         * next depth. Later callers carrying that exact transition observe the
         * already-published result. Participant order is therefore irrelevant:
         * no child is elected as a host-side lifecycle authority.
         *
         * The first ordinary ticket may contain only the scalar sample of a
         * fully restored prefix. In that one typed initial state there is no
         * sparse graph to retire; the ticket still opens the first serial
         * decode sequence. Later tickets always retire the sequence whose
         * forward produced their sampled logits. This keeps prefix restore in
         * the same production controller without inventing a fake graph group.
         *
         * A different decision for an already observed id, or a stale id, is a
         * fatal protocol disagreement. The transition never waits for device
         * work; the authenticated ticket is itself the proof that every sparse
         * return and controller publication in the prior sequence completed.
         *
         * @param transaction_id Positive monotonically increasing ticket id.
         * @param transition Typed next graph-sequence policy named by the
         *        authenticated device ticket.
         * @param committed_output_tokens Cumulative logical response count in
         *        the same authenticated ticket.
         * @param error Optional stable lifecycle diagnostic.
         * @return True when this exact transition was applied or had already
         *         been applied by a symmetric participant.
         */
        /**
         * @brief Open the first retained sequence named by an authenticated ContinueResponse ticket zero.
         * @param transition Exact nonterminal speculative depth from the device admission ticket.
         * @param error Receives the first lifecycle or symmetric-decision disagreement.
         * @return True once per command, or idempotently for matching symmetric participants.
         * No predecessor is retired and no committed-token progress is reported.
         */
        bool beginHostedContinuationGraphSequence(HostedGraphSequenceTransition transition,
            std::string *error = nullptr);

        /**
         * @brief Open the first graph sequence of a host-scheduled window whose width the device just selected.
         * @param transition Ordinary decode for one row, or a speculative depth. Never terminal.
         * @param error Receives a lifecycle error or a disagreement between symmetric participants.
         * @return True once per command, or again for a participant with the same transition.
         * @details Unlike @ref beginHostedContinuationGraphSequence, a window may start with a single target row.
         */
        bool beginHostedWindowGraphSequence(HostedGraphSequenceTransition transition,
            std::string *error = nullptr);
        /**
         * @brief Wait until the graph of the previous transaction retired, before @ref advanceHostedGraphSequence.
         * @param transaction_id Transaction that the caller is about to retire.
         * @param error Receives the failure of the command or the timeout.
         * @return True when no graph is in flight, or a sibling already advanced past @p transaction_id.
         * @details Participants that schedule from their own workers read their tickets at different times. The first one
         * must not retire a graph that a sibling has launched but not finished.
         */
        bool awaitHostedGraphCompletion(std::uint64_t transaction_id, std::string *error = nullptr);

        bool advanceHostedGraphSequence(
            std::uint64_t transaction_id,
            HostedGraphSequenceTransition transition,
            std::uint64_t committed_output_tokens,
            std::string *error = nullptr);

        /** @brief Retire all graph slots and publish Complete to every target. */
        bool completeCommand(
            std::uint64_t placement_epoch,
            std::string *error = nullptr);

        /** @brief Publish a fatal command terminal to every target. */
        bool abortCommand(
            std::uint64_t placement_epoch,
            int error_code,
            std::string *error = nullptr) noexcept;

        /** @return Number of symmetric continuation participants. */
        [[nodiscard]] int continuationParticipantCount() const noexcept
        {
            return config_.continuation_participant_count;
        }

        /** @return Planner-selected participant owning remote ticket publication. */
        [[nodiscard]] int ticketAuthorityParticipantIndex() const noexcept
        {
            return config_.ticket_authority_participant_index;
        }

        /**
         * @brief Return the exact terminal required from one participant.
         * @param participant_index Stable continuation participant ordinal.
         * @return Planner-resolved CPU-call or GPU-event boundary.
         */
        [[nodiscard]] MoEOverlayInferenceCompletionBoundaryKind
        participantCompletionBoundary(int participant_index) const noexcept
        {
            if (participant_index < 0 ||
                static_cast<std::size_t>(participant_index) >=
                    config_.participant_completion_boundaries.size())
            {
                return MoEOverlayInferenceCompletionBoundaryKind::Unspecified;
            }
            return config_.participant_completion_boundaries[
                static_cast<std::size_t>(participant_index)];
        }

        /** @return Current coordinator lifecycle. */
        [[nodiscard]] MoEOverlayInferenceProtocolState state() const noexcept;

        /** @return Active command placement epoch including graph advances. */
        [[nodiscard]] std::uint64_t currentPlacementEpoch() const noexcept;

        /** @return Controller-selected MTP width, or -1 before declaration. */
        [[nodiscard]] int activeMTPDraftDepth() const noexcept;

        /** @return Immutable global graph plan governing every command. */
        [[nodiscard]] const MoEOverlayInferenceCoordinatorGraphPlan &
        graphPlan() const noexcept
        {
            return config_.graph_plan;
        }

        /**
         * @brief Bind whether speculative MTP draft sidecars require remote follower tickets.
         *
         * Setup-only contract called by symmetric continuation participants
         * before any outer command starts. When every routed MTP predictor
         * layer has frozen zero quota on all external tiers (100% resident in
         * the continuation tier), draft sidecars execute purely locally and
         * speculative sequences contain only the grouped verifier follower
         * transaction. Symmetric participants must declare identical intent.
         *
         * @param required True when MTPDraft graphs publish remote follower tickets.
         * @param error Optional stable rejection diagnostic.
         * @return True when bound cleanly or matched an identical prior binding.
         */
        bool bindMTPDraftRemoteParticipation(
            bool required,
            std::string *error = nullptr);

        /** @return Whether speculative sequences expect remote MTPDraft tickets. */
        [[nodiscard]] bool mtpDraftRequiresRemoteFollower() const noexcept;

    private:
        /** @brief Preallocated poll-only fence aggregating participant events. */
        class CompletionFenceSet;

        /** @brief Complete lifecycle of one serial or speculative sequence. */
        enum class ExecutionSequenceState : std::uint8_t
        {
            Idle = 0,     ///< No residency-owning execution sequence exists.
            Open,         ///< The next graph role may be admitted.
            GraphInFlight,///< One symmetric graph group owns the sequence.
            Releasing,    ///< Every graph is terminal and slots are retiring.
            Failed,       ///< An invalid transition made the sequence unusable.
        };

        /**
         * @brief Immutable shape and single cursor for one execution sequence.
         *
         * Depth zero admits exactly one main prefill or decode graph. Positive
         * depth admits exactly `depth` MTP draft graphs followed by one grouped
         * verifier. The first graph pins the placement epoch for the sequence;
         * every later graph must name that same epoch. This replaces independent
         * depth, sidecar ordinal, and per-role counters whose combinations could
         * describe impossible partial sequences.
         */
        struct ExecutionSequencePlan
        {
            ExecutionSequenceState state = ExecutionSequenceState::Idle;
            int draft_depth = -1;
            int next_graph_ordinal = 0;
            bool mtp_draft_remote = true;
            std::uint64_t placement_epoch = 0;
            std::uint64_t sequence_id = 0;
            /** Host RCU lifetime matching @ref placement_epoch. */
            std::optional<MoEOverlayResidencyAuthority::TicketLease>
                placement_epoch_lease;

            /** @return Whether a sequence currently owns lifecycle state. */
            [[nodiscard]] bool active() const noexcept
            {
                return state != ExecutionSequenceState::Idle;
            }

            /** @return Whether a participant graph currently owns the cursor. */
            [[nodiscard]] bool graphInFlight() const noexcept
            {
                return state == ExecutionSequenceState::GraphInFlight;
            }

            /** @return Exact number of graph groups required by this shape. */
            [[nodiscard]] int expectedGraphCount() const noexcept
            {
                if (draft_depth == 0)
                    return 1;
                return mtp_draft_remote ? draft_depth + 1 : 1;
            }

            /** @brief Reset to the only reusable state. */
            void reset() noexcept
            {
                state = ExecutionSequenceState::Idle;
                draft_depth = -1;
                next_graph_ordinal = 0;
                mtp_draft_remote = true;
                placement_epoch = 0;
                sequence_id = 0;
                placement_epoch_lease.reset();
            }
        };

        /** @brief Typed lifecycle of one setup-owned graph-group slot. */
        enum class GraphGroupSlotState : std::uint8_t
        {
            Available = 0, ///< Slot contains no live descriptor or handles.
            Admitting,     ///< Participants may enter; ticket is not armed.
            Armed,         ///< Remote tickets are published; terminals may arrive.
            AdmittingFailed, ///< A participant failed before ticket publication.
            ArmedFailed,   ///< A participant failed after ticket publication.
            Terminal,      ///< Every participant published its submission terminal.
            Failed,        ///< Every participant retired a failed execution.
        };

        /** @brief One preallocated command slot containing all target handles. */
        struct GraphGroupSlot
        {
            GraphGroupSlotState state = GraphGroupSlotState::Available;
            std::uint64_t group_id = 0;
            std::uint64_t sequence_id = 0;
            int sequence_graph_ordinal = -1;
            int sequence_graph_count = 0;
            MoEOverlayInferenceExecutionDescriptor descriptor{};
            /** One entry mark per symmetric continuation participant. */
            std::vector<std::uint8_t> entered_participants;
            /** One submission-terminal mark per symmetric participant. */
            std::vector<std::uint8_t> terminal_participants;
            /** Rank-wide interval claimed only by a matching prefill group. */
            MoEOverlayInterferenceProbeTicket interference_ticket{};
            /** True after every local terminal owns the probe completion. */
            bool interference_completion_published = false;
            /** Setup-sized participant-local GPU events; null for CPU children. */
            std::vector<std::shared_ptr<IMoEOverlayInferenceCompletionEvent>>
                participant_completion_events;
            /** One mark per exact CPU-call or GPU-event terminal. */
            std::vector<std::uint8_t> participant_completion_recorded;
            std::vector<MoEOverlayPublishedInferenceTransaction>
                target_transactions;

            /** @return Whether this slot is the currently admitted group. */
            [[nodiscard]] bool inFlight() const noexcept
            {
                return state == GraphGroupSlotState::Admitting ||
                       state == GraphGroupSlotState::Armed ||
                       state == GraphGroupSlotState::AdmittingFailed ||
                       state == GraphGroupSlotState::ArmedFailed;
            }

            /** @return Whether remote execution tickets were published. */
            [[nodiscard]] bool armed() const noexcept
            {
                return state == GraphGroupSlotState::Armed ||
                       state == GraphGroupSlotState::ArmedFailed ||
                       state == GraphGroupSlotState::Terminal;
            }

            /** @return Whether any participant reported execution failure. */
            [[nodiscard]] bool failed() const noexcept
            {
                return state == GraphGroupSlotState::AdmittingFailed ||
                       state == GraphGroupSlotState::ArmedFailed ||
                       state == GraphGroupSlotState::Failed;
            }
        };

        /** @brief Transition to Failed while preserving the first diagnostic. */
        bool failLocked(std::string message, std::string *error);
        /** @brief Return whether every local participant has the supplied bit. */
        bool allParticipantsMarked(const std::vector<std::uint8_t> &marks) const;
        /** @brief Validate and retire one completed sequence while mutex_ is held. */
        bool retireCompletedGraphSequenceLocked(std::string *error);
        /**
         * @brief Close a declared prefill interval at its exact retired frontier.
         * @param error Optional cardinality or terminal-publication diagnostic.
         * @return True for no declaration or a completely retired interval.
         * @note Called with mutex_ held after graph retirement. Published device
         * events retain their existing owners; this never waits on a device.
         */
        bool closeCompletedPrefillScheduleLocked(std::string *error);
        /** @brief Open one graph sequence while mutex_ is already held. */
        bool beginGraphSequenceLocked(
            int draft_depth,
            std::string *error,
            bool skip_neural_draft = false);
        /** @brief Publish the probe terminal once every local boundary exists. */
        bool tryPublishPrefillInterferenceCompletionLocked(
            GraphGroupSlot &transaction,
            std::string *error);
        /** @brief Clear fixed slots and sequence-local role counters. */
        void resetGraphSequenceLocked() noexcept;

        Config config_;
        /** Optional model-lifetime probe; policy/calibration remain host-owned. */
        std::shared_ptr<MoEOverlayInferenceInterferenceProbe>
            prefill_interference_probe_;
        /**
         * @brief Perform existing command publication while the original coordinator mutex is held.
         * @param command Checked command identity; publishers retain their original validation.
         * @param error Optional stable diagnostic.
         * @return Whether every original publisher admitted the command.
         */
        bool beginCommandLocked(const MoEOverlayInferenceCommandIdentity &command, std::string *error);
        mutable std::mutex mutex_;
        /** Wakes an ahead prefill submitter after the last sibling seals a group. */
        std::condition_variable graph_group_completion_cv_;
        std::vector<GraphGroupSlot> graph_group_slots_;
        /** One reusable aggregate because the probe admits one sample at a time. */
        std::shared_ptr<CompletionFenceSet> prefill_completion_fence_set_;
        MoEOverlayInferenceProtocolState state_ =
            MoEOverlayInferenceProtocolState::Idle;
        MoEOverlayInferenceCommandIdentity active_command_{};
        std::size_t transaction_count_ = 0;
        std::size_t total_transaction_count_ = 0;
        std::size_t graph_sequence_count_ = 0;
        /** Last authenticated hosted transition accepted in this command. */
        std::uint64_t last_hosted_sequence_transition_id_ = 0;
        /** Typed decision paired with @ref last_hosted_sequence_transition_id_. */
        std::optional<HostedGraphSequenceTransition>
            last_hosted_sequence_transition_;
        /** Cumulative token count paired with the last hosted transition. */
        std::uint64_t last_hosted_sequence_committed_output_tokens_ = 0u;
        ExecutionSequencePlan execution_sequence_{};
        std::uint64_t next_group_id_ = 1;
        std::uint64_t next_sequence_id_ = 1;
        std::uint64_t next_logical_step_id_ = 1;
        std::uint64_t current_placement_epoch_ = 0;
        /** Current aggregate prefill schedule, if explicitly declared. */
        std::optional<MoEOverlayInferenceWorkloadIdentity>
            declared_prefill_schedule_;
        /** Absolute one-based transaction ordinals covered by the declaration. */
        std::size_t declared_prefill_schedule_begin_ordinal_ = 0;
        std::size_t declared_prefill_schedule_end_ordinal_ = 0;
        /** One probe ticket transferred to the final graph's event fence. */
        MoEOverlayInterferenceProbeTicket declared_prefill_probe_ticket_{};
        bool declared_prefill_probe_released_ = false;
        bool declared_prefill_terminal_published_ = false;
        std::optional<bool> bound_mtp_draft_remote_participation_;
        std::string failure_;
        /**
         * Original host parent; survives command/request reset. Declared after
         * config_ so its lease retires before the original shared authority.
         */
        std::optional<MoEOverlayResidencyAuthority::TicketLease> placement_scope_parent_;

    };

    /**
     * @brief RAII participant entry around one real graph submission.
     *
     * Destruction reports a failed graph when a throwing or early-return path
     * did not explicitly call @ref finish. This keeps the coordinator from
     * accepting a later graph after one local participant abandoned its slot.
     */
    class MoEOverlayInferenceParticipantGraphScope final
    {
    public:
        /** @brief Enter the coordinator, or create an inert successful scope. */
        MoEOverlayInferenceParticipantGraphScope(
            std::shared_ptr<MoEOverlayInferenceTransactionCoordinator>
                coordinator,
            MoEOverlayInferenceExecutionDescriptor descriptor,
            int participant_index);
        /**
         * @brief Publish the original failed terminal for an unfinished active graph.
         * @note Failure to publish that terminal is process-fatal before worker
         *       collection or graph-owner release can wait on unproven work.
         *       A successfully published failed terminal retains normal cancellation.
         */
        ~MoEOverlayInferenceParticipantGraphScope() noexcept;

        MoEOverlayInferenceParticipantGraphScope(
            const MoEOverlayInferenceParticipantGraphScope &) = delete;
        MoEOverlayInferenceParticipantGraphScope &operator=(
            const MoEOverlayInferenceParticipantGraphScope &) = delete;

        /** @return Whether coordinator entry succeeded. */
        [[nodiscard]] bool ready() const noexcept { return binding_.ok; }
        /** @return Whether a live outer command owns this graph. */
        [[nodiscard]] bool active() const noexcept { return binding_.active; }
        /** @return Whether this participant owns the one remote ticket edge. */
        [[nodiscard]] bool ownsTicketAuthority() const noexcept
        {
            return binding_.active && binding_.owns_ticket_authority;
        }
        /** @return Effective generation, operation id, role, and geometry. */
        [[nodiscard]] const MoEOverlayInferenceParticipantGraphBinding &
        binding() const noexcept
        {
            return binding_;
        }
        /** @return Entry failure diagnostic, if any. */
        [[nodiscard]] const std::string &error() const noexcept
        {
            return binding_.error;
        }

        /**
         * @brief Arm this graph at its exact executable launch boundary.
         *
         * Inert scopes succeed without side effects. The designated authority
         * provides the non-null stream about to submit its executable; the stream
         * is validated here so ticket publication cannot drift back to graph
         * entry. Sibling scopes must not call this method. Repeated authority
         * calls are idempotent.
         *
         * @param execution_stream Exact non-null GPU executable stream.
         * @param error Optional stable failure diagnostic.
         * @return True once the remote transaction ticket is published.
         */
        bool armForExecutableLaunch(
            void *execution_stream,
            std::string *error = nullptr);

        /**
         * @brief Arm an explicitly synchronous CPU continuation transaction.
         *
         * CPU execution has no device stream or native graph launch. Its typed
         * heterogeneous boundary is the call into the host-owned compute graph,
         * so CPU callers invoke this method immediately before that call. GPU
         * callers must use @ref armForExecutableLaunch instead.
         */
        bool armForHostExecution(std::string *error = nullptr);

        /** @brief Publish this participant's exact success/failure once. */
        bool finish(bool execution_succeeded, std::string *error = nullptr);

    private:
        std::shared_ptr<MoEOverlayInferenceTransactionCoordinator> coordinator_;
        MoEOverlayInferenceParticipantGraphBinding binding_{};
        bool armed_ = false;
        bool finished_ = false;
    };

    /** @brief Terminal result of one outer follower command. */
    struct MoEOverlayInferenceFollowerCommandResult
    {
        bool ok = false; ///< True only for a successful Complete terminal.
        bool aborted = false; ///< True when root published an Abort terminal.
        int error_code = 0; ///< Positive root error code for an abort.
        std::size_t executed_transactions = 0; ///< Retained graphs completed.
        /** Cumulative device-authenticated decode progress on Complete. */
        std::uint64_t retired_decode_progress_tokens = 0u;
        std::string error; ///< Protocol, transport, or executor diagnostic.
    };

    /**
     * @brief Authenticate and execute one root-published transaction sequence.
     *
     * The follower has one authority for slot lifecycle. Each execution ticket
     * transitions `Accepted -> Submitted -> ReturnReady -> Available` around the
     * exact retained graph invocation. Complete is accepted only after every
     * slot has retired; stale or divergent control state fails before device work.
     */
    class MoEOverlayInferenceTransactionFollower final
    {
    public:
        /** @brief Fixed protocol capacities and process-owned collaborators. */
        struct Config
        {
            std::shared_ptr<MoEOverlayMPIInferenceTransactionChannel> channel;
            IMoEOverlayInferenceTransactionExecutor *executor = nullptr;
            MoEOverlayInferenceTransactionProtocol::Config protocol;
            /** Sole timing owner for complete follower-side transactions. */
            std::shared_ptr<MoEOverlayInferenceInterferenceProbe>
                interference_probe;
            /** Optional process-local device-controller wake sideband. */
            MoEOverlayRetiredPrefillProgressSink
                retired_prefill_progress_sink;
            /** Optional process-local maintenance wake from the source frontier. */
            MoEOverlayRetiredDecodeProgressSink
                retired_decode_progress_sink;
        };

        /**
         * @brief Bind one fixed follower.
         * @throws std::invalid_argument for a missing channel/executor or rank mismatch.
         */
        explicit MoEOverlayInferenceTransactionFollower(Config config);

        /** @brief Retain every failed command's native fence until its producer is proven terminal. */
        ~MoEOverlayInferenceTransactionFollower();

        /**
         * @brief Receive and execute tickets until Complete or Abort arrives.
         *
         * The method performs no token, sampler, logits, or KV coordination. It
         * is intended to run inside the remote rank's coordinated worker command.
         * @param admitted_command Original outer command provenance when already
         * published by the global-rank owner; tickets must retain that authority.
         * @return Completed command or the first protocol/native failure.
         */
        [[nodiscard]] MoEOverlayInferenceFollowerCommandResult runOneCommand(
            std::optional<MoEOverlayInferenceCommandIdentity> admitted_command = std::nullopt);

        /** @return Protocol state for diagnostics and adversarial tests. */
        [[nodiscard]] MoEOverlayInferenceProtocolState state() const noexcept
        {
            return protocol_.state();
        }

    private:
        /** @brief Prove channel, protocol, and local follower ownership agree. */
        void validateConstruction() const;

        /** @brief One cold-capacity slot owns its native producer and optional timing sample. */
        struct PendingExecution
        {
            MoEOverlayInferenceTransactionTicket ticket;
            std::size_t slot_index;
            MoEOverlayInferenceCompletionFenceProgress submission_progress; ///< Typed immediate/native submission proof.
            std::shared_ptr<IMoEOverlayInferenceCompletionFence> fence;
            std::optional<MoEOverlayInferenceInterferenceScope> scope;
            std::chrono::steady_clock::time_point execution_begin;

            /** @brief Transfer a retained execution into a setup-capacity queue slot. */
            PendingExecution(MoEOverlayInferenceTransactionTicket value, std::size_t slot,
                MoEOverlayInferenceAsyncSubmission terminal,
                std::optional<MoEOverlayInferenceInterferenceScope> sample,
                std::chrono::steady_clock::time_point begin)
                : ticket(value), slot_index(slot), submission_progress(terminal.progress),
                  fence(std::move(terminal.completion)), scope(std::move(sample)), execution_begin(begin) {}
            PendingExecution(PendingExecution &&) noexcept = default;
            /** @brief Compact only after the old slot's sample and native ownership retire. */
            PendingExecution &operator=(PendingExecution &&other) noexcept
            {
                if (this == &other) return *this;
                scope.reset();
                ticket = other.ticket;
                slot_index = other.slot_index;
                submission_progress = other.submission_progress;
                fence = std::move(other.fence);
                if (other.scope) scope.emplace(std::move(*other.scope));
                other.scope.reset();
                execution_begin = other.execution_begin;
                return *this;
            }
        };
        std::vector<PendingExecution> pending_; ///< Allocated once; failure never drops native ownership.
        std::shared_ptr<MoEOverlayMPIInferenceTransactionChannel> channel_;
        IMoEOverlayInferenceTransactionExecutor *executor_ = nullptr;
        MoEOverlayInferenceTransactionProtocol protocol_;
        std::shared_ptr<MoEOverlayInferenceInterferenceProbe>
            interference_probe_;
        MoEOverlayRetiredPrefillProgressSink
            retired_prefill_progress_sink_;
        MoEOverlayRetiredDecodeProgressSink
            retired_decode_progress_sink_;
    };

} // namespace llaminar2
