/**
 * @file ComputeGraph.h
 * @brief Compute graph data structure (DAG of ComputeNodes)
 * @author David Sanftenberg
 * @date December 2025
 *
 * Extracted from DeviceGraphExecutor.h to allow consumers that only need
 * graph/node types to avoid pulling in the full executor dependency tree.
 * Cold local-region lowering explicitly names every exported intermediate
 * completion edge; it never hides an outside consumer behind a node alias.
 */

#pragma once
#include "collective/LocalTPCaptureSourceDefinition.h"
#include "IRetainedGraphParticipants.h"

#include "../../compute_stages/ComputeStages.h"
#include "../../../backends/DeviceId.h"
#include "../../../backends/GPUGraphMemoryContract.h"
#include "IRetainedGraphStorageBoundary.h"
#include "ReadAheadScheduling.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include <stdexcept>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace llaminar2
{

    /**
     * @brief Exact outside users of one public output preserved by a fused local region.
     *
     * The replacement stage owns the original output buffers and their leases.
     * This declaration changes only completion dependencies: every named reader
     * waits for the retained region terminal, which publishes all its outputs.
     * Missing, extra and duplicate producer/consumer edges are rejected cold.
     */
    struct LocalRegionExport
    {
        std::string producer; ///< Original interior producer, distinct from the retained terminal.
        std::vector<std::string> consumers; ///< Exact existing outside readers on this participant.
    };

    /**
     * @brief Two opposing mapped ticket roles replaced by a single resident producer/consumer.
     *
     * The CPU service survives contraction. GPU-to-CPU becomes submission
     * order, not device completion. CPU-to-GPU is consumed by the replacement's
     * original system-acquire, not an ordinary capture-time dependency.
     */
    struct HostedLocalRegionTicket
    {
        std::string dispatch;      ///< Original GPU mapped publisher inside the region.
        std::string cutpoint;     ///< Original BeforeManualBoundary, moved to the new GPU terminal.
        std::string acquire;      ///< Original GPU canonical return consumer inside the region.
        std::string return_publisher; ///< Sole CPU owner of the release, before any final CPU-only retirement.
        std::vector<std::string> service; ///< Topologically ordered colocated CPU service through its final retirement.
        std::vector<std::string> submission_fences; ///< Exact additional original pre-service completion edges already ordered before the cut.
    };

    /** @brief Capture lifecycle under which a cold local region may be contracted. */
    enum class LocalRegionCapturePolicy : uint8_t
    {
        Unannotated, ///< Original region and exports own no capture metadata.
        HeterogeneousTicketLocal, ///< Ticket units own segmentation; retire active wave labels and preserve a retained sink's cutpoint.
        WaveAnnotatedLocal, ///< Single native timeline transaction; retire active wave labels and allow wave-annotated outside readers.
    };

    /** @brief Select the complete DAG or only nodes executed by its main native units. */
    enum class GraphLeafScope : uint8_t
    {
        All,           ///< Include the separately retained finite auxiliary body.
        MainExecution, ///< Exclude auxiliary nodes and their outgoing dependency edges.
    };

    /**
     * @brief Typed Layer-2 compute-node budget policy for a recorded model graph.
     *
     * Every CUDA/HIP graph unconditionally obeys the Layer-1 hard ceiling
     * (`kGPUGraphComputeNodeHardLimit = 1024`). Models migrated to persistent
     * per-layer megakernels (default) additionally enforce the Layer-2 per-layer
     * formula `min(1024, 32 + 8 * L)`. Legacy un-migrated models (such as
     * non-`flash_next` Qwen35MoE) opt into `LegacyFragmentedModelCeiling1024`,
     * which still enforces Layer-1 `<= 1024` without applying the megakernel
     * per-layer formula.
     */
    enum class GraphComputeNodeBudgetMode : uint8_t
    {
        PersistentMegakernelPerLayer = 0,  ///< Default: enforce Layer-1 (<= 1024) and Layer-2 (min(1024, 32 + 8*L)).
        LegacyFragmentedModelCeiling1024,  ///< Legacy non-megakernel model: enforce Layer-1 (<= 1024) only.
    };

    /**
     * @brief Domain-wide identity for one participant-local capture unit.
     *
     * Heterogeneous graphs may legitimately contain different work on sibling
     * devices.  Native CUDA/HIP capture is nevertheless a domain lifecycle:
     * every LocalTP participant must enter and leave the same ordered capture
     * waves. The identity names the shared wave and the typed participation
     * role says whether this graph records work or joins without work. A
     * passive follower names a later sibling-only wave that this graph must
     * likewise join.
     *
     * The contract is graph topology, not compute-stage behavior.  Keeping it
     * on the node lets model lowering declare role asymmetry without teaching a
     * generic kernel stage about LocalTP scheduling.
     */
    enum class GraphCaptureWaveParticipation : uint8_t
    {
        Active,  ///< Record and launch the node as part of this native wave.
        Passive, ///< Join the wave without recording device work for this node.
    };

    /**
     * @brief Immutable participation contract for one graph node and its followers.
     *
     * Passive node participation is admitted only when the concrete stage
     * certifies @ref IComputeStage::isPassiveGraphCaptureNoOp. Following waves
     * have no local graph node; they represent later sibling-only work between
     * this node and the next participant-common device operation.
     */
    struct GraphCaptureWaveContract
    {
        std::string identity; ///< Shared cross-participant identity for this wave.
        GraphCaptureWaveParticipation participation =
            GraphCaptureWaveParticipation::Active; ///< This graph's immutable role in the wave.
        std::vector<std::string> passive_following_identities; ///< Ordered sibling-only waves joined after the active segment launches.
    };

    /**
     * @brief State why one heterogeneous captured unit ends at a graph node.
     *
     * Authority and follower graphs attach the same identity to different
     * participant-local terminal nodes. The authority then executes its manual
     * CPU ticket segment while the follower waits at the next LocalTP capture
     * rendezvous. The final disposition instead names the last captured unit
     * without manufacturing an empty successor. This contract deliberately
     * does not expose the fine-grained mapped GPU packet waves inside a unit:
     * their multi-stream event DAG must remain in one native executable.
     */
    enum class GraphHeterogeneousTicketUnitDisposition : uint8_t
    {
        BeforeManualBoundary, ///< Close this unit and start another after participant-local manual work.
        TransactionTerminal, ///< Name the final unit without creating an empty successor.
    };

    /** @brief Exact participant-local manual chain authenticated by hosted region contraction. */
    struct RetainedConcurrentTicketService
    {
        std::vector<std::string> ordered_nodes; ///< Original dependency order, including device ingress publication and lease retirement.
    };

    /** @brief Identity and closure semantics for one heterogeneous captured unit. */
    struct GraphHeterogeneousTicketUnitContract
    {
        std::string identity; ///< Cross-participant identity of the captured unit being closed.
        GraphHeterogeneousTicketUnitDisposition disposition =
            GraphHeterogeneousTicketUnitDisposition::BeforeManualBoundary; ///< Whether another captured unit must follow.
        std::optional<RetainedConcurrentTicketService> retained_service; ///< Logical contiguity for the separate CPU service program, not a CUDA completion edge.
    };

    /**
     * @brief Graph-wide native-capture envelope selected by declarative lowering.
     *
     * Ordinary graphs may use per-node wave contracts to describe explicitly
     * segmented, role-asymmetric capture. A device-owned timeline transaction
     * instead embeds every heterogeneous wait/publication edge directly in the
     * endpoint stream capture. Splitting such a graph would reintroduce host
     * dispatch between those edges, so all participants must record one native
     * executable and legacy per-wave annotations become documentation only.
     *
     * A heterogeneous ticket lifecycle is the deliberately segmented case.
     * Its authority graph publishes one fixed immutable ticket, executes the
     * explicitly manual participant, and imports the result into a following
     * captured device unit. Every same-domain sibling uses the follower
     * envelope: it performs no manual work, but closes corresponding captured
     * units at typed participant-local cutpoints. Keeping those roles distinct
     * makes a missing ticket boundary, an accidental sibling CPU stage, or an
     * indivisible sibling graph invalid before capture begins.
     * Neither role permits generic eager replay.
     */
    enum class GraphNativeCaptureEnvelope : uint8_t
    {
        Ordinary = 0, ///< Per-node capture-wave and segment contracts apply.
        DeviceOwnedTimelineTransaction, ///< One indivisible native executable owns all ordering edges.
        HeterogeneousTicketAuthorityTransaction, ///< Captured device units surround one or more authenticated host-ticket boundaries.
        HeterogeneousTicketFollowerTransaction, ///< A no-manual-work sibling closes matching captured units around authority tickets.
    };

    /**
     * @brief Return whether an envelope requires exactly one native executable.
     * @param envelope Declarative graph-wide capture lifecycle.
     * @return True only for an indivisible device-owned timeline.
     */
    [[nodiscard]] constexpr bool requiresSingleNativeExecutable(
        GraphNativeCaptureEnvelope envelope) noexcept
    {
        return envelope ==
               GraphNativeCaptureEnvelope::DeviceOwnedTimelineTransaction;
    }

    /**
     * @brief Return whether an envelope requires an explicit ticketed boundary.
     * @param envelope Declarative graph-wide capture lifecycle.
     * @return True for either typed role in a heterogeneous ticket lifecycle.
     */
    [[nodiscard]] constexpr bool requiresHeterogeneousTicketSegmentation(
        GraphNativeCaptureEnvelope envelope) noexcept
    {
        return envelope ==
                   GraphNativeCaptureEnvelope::
                       HeterogeneousTicketAuthorityTransaction ||
               envelope ==
                   GraphNativeCaptureEnvelope::
                       HeterogeneousTicketFollowerTransaction;
    }

    /**
     * @brief Return whether this graph owns the manual ticket boundary.
     * @param envelope Declarative graph-wide capture lifecycle.
     * @return True only for the heterogeneous ticket authority role.
     */
    [[nodiscard]] constexpr bool ownsHeterogeneousTicketBoundary(
        GraphNativeCaptureEnvelope envelope) noexcept
    {
        return envelope ==
               GraphNativeCaptureEnvelope::
                   HeterogeneousTicketAuthorityTransaction;
    }

    /**
     * @brief Return whether this graph follows a sibling ticket authority.
     * @param envelope Declarative graph-wide capture lifecycle.
     * @return True only for the no-manual-work heterogeneous follower role.
     */
    [[nodiscard]] constexpr bool followsHeterogeneousTicketBoundary(
        GraphNativeCaptureEnvelope envelope) noexcept
    {
        return envelope ==
               GraphNativeCaptureEnvelope::
                   HeterogeneousTicketFollowerTransaction;
    }

    class ReadAheadNativeResourceFamily;

    /**
     * @brief One immutable participant-local GPU read-ahead fork/gather/join.
     *
     * Hash publishes query IDs on the primary lane. Exactly one producer runs
     * on the admitted side lane while independent primary work proceeds; the
     * consumer imports its exact event. This is scheduling topology, never
     * execution state. All source/output storage remains owned by graph stages.
     */
    struct GraphReadAheadBranch
    {
        std::string fork_node; ///< Primary producer of the complete device query.
        std::string producer_node; ///< Sole independent side-lane gather/transfer stage.
        std::string consume_node; ///< First primary reader of the side result.
        std::shared_ptr<ReadAheadNativeResourceFamily> resources; ///< Shared native parent lifetime.
        ReadAheadJoinPolicy join_policy=ReadAheadJoinPolicy::AtConsumer; ///< Explicit cold native-unit closure rule.
        std::string join_node; ///< Frozen exact join anchor; actual PLE consumption remains distinct.
    };

    /**
     * @brief Explicit semantic role of one directed graph dependency edge.
     *
     * Separating data flow from scratch ordering, manual host submission order,
     * and cross-participant collective ordering lets declarative builders
     * reject miswired edges (such as coupling CPU ticket wake-up behind a
     * GPU-overlap branch) at graph construction time instead of discovering
     * deadlocks or latency regressions at runtime.
     */
    enum class GraphDependencyKind : uint8_t
    {
        DataFlow = 0,        ///< Consumer reads tensor or device state published by producer.
        ScratchOrder,        ///< Same-device scratch/alias ordering without logical data transfer.
        HostSubmissionOrder, ///< Orders a manual host stage after a captured GPU cutpoint (no GPU wait).
        CollectiveOrder,     ///< Symmetric cross-participant collective entry ordering.
    };

    /** @brief Immutable producer edge with its explicit semantic role. */
    struct GraphDependencyEdge
    {
        std::string producer;                                    ///< Upstream node name.
        GraphDependencyKind kind = GraphDependencyKind::DataFlow; ///< Semantic edge role.
        bool operator==(const GraphDependencyEdge &) const = default;
    };

    /**
     * @brief Represents a node in the compute graph
     */
    struct ComputeNode
    {
        std::string name;                      ///< Node identifier
        std::unique_ptr<IComputeStage> stage;  ///< The compute stage
        std::vector<std::string> dependencies; ///< Names of nodes this depends on
        std::vector<GraphDependencyKind> dependency_kinds; ///< Semantic kind parallel to @ref dependencies.
        DeviceId device;                       ///< Target device for execution
        bool completed;                        ///< Execution complete flag
        std::optional<GraphCaptureWaveContract> graph_capture_wave; ///< Optional cross-participant capture schedule contract.
        std::optional<GraphHeterogeneousTicketUnitContract>
            heterogeneous_ticket_unit_contract; ///< Optional captured-unit identity aligned across authority and follower.

        // =====================================================================
        // Coherence fast-path flags (mutable for use in const execution context)
        // Once weights are on-device and outputs are allocated, subsequent
        // iterations can skip the entire coherence check + vector extraction.
        // =====================================================================
        mutable bool weights_cohered = false; ///< Weights confirmed on device
        mutable bool is_final_output = false; ///< Outputs will be read by CPU (needs event sync)

        ComputeNode() : device(DeviceId::cpu()), completed(false) {}
        ComputeNode(std::string n, std::unique_ptr<IComputeStage> s, DeviceId dev = DeviceId::cpu())
            : name(std::move(n)), stage(std::move(s)), device(dev), completed(false) {}
    };

    /**
     * @brief Shared rendezvous identity of one indivisible native graph transaction.
     * This names the logical transaction only; participant-local stage/pointer
     * signatures remain separate. It never turns internal packet waves into cuts.
     */
    struct GraphNativeTransactionCaptureContract
    {
        std::string identity; ///< Original source/invocation/geometry identity shared by participants.
        std::string terminal_node; ///< Original sealed logical terminal retained in this complete graph.
        bool operator==(const GraphNativeTransactionCaptureContract &) const = default;
    };

    /**
     * @brief Compute graph for execution
     *
     * A directed acyclic graph (DAG) of ComputeNodes with dependency tracking.
     * Enables parallel execution of independent nodes and proper ordering of
     * dependent operations.
     */
    class ComputeGraph
    {
    public:
        ComputeGraph() = default;
        ~ComputeGraph() = default;

        // Non-copyable
        ComputeGraph(const ComputeGraph &) = delete;
        ComputeGraph &operator=(const ComputeGraph &) = delete;

        // Movable
        ComputeGraph(ComputeGraph &&) = default;
        ComputeGraph &operator=(ComputeGraph &&) = default;

        /** @brief Execution permission belongs to graph topology, not current request data. */
        enum class ExecutionPurpose { Executable, WorkspaceDeclaration };
        /** @brief Permanently classify this topology as a geometry-only workspace declaration until clear(). */
        void markWorkspaceDeclaration()
        {
            if(purpose_!=ExecutionPurpose::WorkspaceDeclaration){purpose_=ExecutionPurpose::WorkspaceDeclaration;noteTopologyMutation();}
        }
        /** @return Whether this graph is forbidden from every execution/capture path. */
        bool isWorkspaceDeclaration() const noexcept {return purpose_==ExecutionPurpose::WorkspaceDeclaration;}
        /** @brief Fail before context/cache/native access if geometry-only topology reaches execution. */
        void requireExecutable() const
        {
            if(isWorkspaceDeclaration())throw std::invalid_argument("Workspace declaration graph is not executable or capturable");
        }

        /** @brief Declare one exclusive immutable-storage lane before graph capture.
         * @param boundary Stable participant-local lifetime shared by serialized graph variants.
         * @details Rebinding a declared lane is forbidden; concurrent graphs
         * require distinct lanes. This declaration cannot submit model work.
         */
        void setRetainedStorageBoundary(std::shared_ptr<IRetainedGraphStorageBoundary> boundary)
        {
            if(!boundary||!boundary->device().is_gpu()||!boundary->captureIdentity()||
                (storage_boundary_&&storage_boundary_!=boundary))
                throw std::invalid_argument("ComputeGraph immutable storage boundary is invalid or was rebound");
            if(!storage_boundary_){storage_boundary_=std::move(boundary);noteTopologyMutation();}
        }
        /** @brief Retain complete I/O lifetime when exporting this graph into a native parent. */
        const std::shared_ptr<IRetainedGraphStorageBoundary> &retainedStorageBoundary() const noexcept
        {return storage_boundary_;}

        /** @brief Declare the actual source/reader transport relation; this is metadata, not query authority. */
        void setRetainedParticipantDefinitionDomain(RetainedGraphParticipantDefinitionDomain domain){
            if(!domain.source.is_gpu() || !domain.authority ||
               (participant_definition_domain_ && *participant_definition_domain_!=domain))
                throw std::invalid_argument("Graph changed its original source definition domain");
            if(!participant_definition_domain_){participant_definition_domain_=domain;noteTopologyMutation();}
        }
        /**
         * @brief Associate exact source signature variants with one original expert follower parent.
         * @param definitions Complete checked source variants of the same finite family/row shape.
         * Every token retains the same original transport domain. This cold
         * graph metadata grants neither an independent enqueue nor a source permit.
         * A source-free family leaves this association absent.
         */
        void setRetainedParticipantSourceVariants(
            std::vector<std::shared_ptr<const RetainedGraphParticipantPreparationStream>> definitions)
        {
            if (definitions.empty() || !participant_source_variants_.empty() || participant_source_plan_)
                throw std::invalid_argument("Expert parent source variants are missing or already bound");
            const auto domain = definitions.front() ? definitions.front()->definition().domain
                : RetainedGraphParticipantDefinitionDomain{};
            for (const auto& definition : definitions)
            {
                if (!definition || definition->definition().domain != domain)
                    throw std::invalid_argument("Expert parent source variants have foreign original domains");
                definition->requireCurrentDefinition();
            }
            if (participant_definition_domain_ && *participant_definition_domain_ != domain)
                throw std::invalid_argument("Expert parent source variants changed the declared domain");
            setRetainedParticipantDefinitionDomain(domain);
            participant_source_variants_ = std::move(definitions);
            noteTopologyMutation();
        }
        /** @return Original cold source associations, never a newest-token lookup. */
        const auto& retainedParticipantSourceVariants() const noexcept { return participant_source_variants_; }

        /**
         * @brief Declare one finite participant-local body beside the model timeline.
         * @param range Actual source/reader stages and exact model-ready/retirement frontiers.
         * @throws std::invalid_argument For incomplete, cross-device, repeated or foreign declarations.
         * The existing parent owns this graph-only body; it is never an independent executable.
         */
        void setRetainedParticipantAuxiliaryRange(RetainedGraphParticipantAuxiliaryRange range);
        /** @return Immutable auxiliary stages, absent for the ordinary shared-only path. */
        const auto& retainedParticipantAuxiliaryRange() const noexcept { return participant_auxiliary_range_; }
        /** @brief Revalidate the full declared range only at cold construction/capture boundaries. */
        void requireRetainedParticipantAuxiliaryRange() const;
        /**
         * @brief Authenticate the original rank-local mixed-GPU native-parent declaration.
         * @throws std::invalid_argument If the envelope, original execution ownership,
         * participant or stage topology cannot form one complete native executable.
         * This cold eligibility check never grants source or native storage authority.
         */
        void requireRetainedParticipantNativeAuxiliaryParent() const;
        /** @return Whether a named stage belongs exclusively to the declared finite body. */
        bool isRetainedParticipantAuxiliaryNode(const std::string& name) const noexcept;

        /** @return Original graph-declared source relation; no-PLE graphs have none. */
        const auto& retainedParticipantDefinitionDomain()const noexcept{return participant_definition_domain_;}

        /** @brief Declare one actual collective participant plan before source capture.
         * @param plan Original closed source/participant declaration, never a substitute source executable.
         * @throws std::invalid_argument For null, incomplete or conflicting invocation declarations.
         */
        void setRetainedParticipantSourcePlan(std::shared_ptr<const IRetainedGraphParticipantSourcePlan> plan)
        {
            if(!plan || !plan->captureIdentity() || (participant_source_plan_ && participant_source_plan_!=plan))
                throw std::invalid_argument("ComputeGraph retained participant source plan is invalid or duplicated");
            if(!participant_source_plan_){participant_source_plan_=std::move(plan);noteTopologyMutation();}
        }
        /** @return Original collective metadata; it never launches or captures model work. */
        const std::shared_ptr<const IRetainedGraphParticipantSourcePlan>& retainedParticipantSourcePlan()const noexcept
        {return participant_source_plan_;}

        /** @brief Freeze explicit phase/implementation selection in native capture identity.
         * @throws std::logic_error If a graph attempts to change an existing phase policy.
         */
        void setReadAheadPhasePolicy(ForwardExecutionPhase phase,ImmutableLookupInvocationSchedule selected)
        {
            const auto identity=immutableLookupPhaseIdentity(phase,selected);
            if(read_ahead_phase_identity_ && read_ahead_phase_identity_!=identity)
                throw std::logic_error("Graph cannot replace its immutable lookup phase policy");
            if(!read_ahead_phase_identity_){read_ahead_phase_identity_=identity;noteTopologyMutation();}
        }
        /** @brief Declare and seal one admitted branch before capture.
         * @param branch Exact existing nodes and original native resource owner.
         * @throws std::invalid_argument On invalid topology, device or rebinding.
         */
        void setReadAheadBranch(GraphReadAheadBranch branch);
        /** @return Frozen branch declaration; absent means the ordinary main lane. */
        const std::optional<GraphReadAheadBranch>& readAheadBranch() const noexcept
        {return read_ahead_branch_;}
        /** @brief Plan the exact cache-owned recording stream before identity/preparation. */
        void planReadAheadRecordingStream(void* recording);
        /** @brief Freeze the source-derived native-unit join before preparation/cache identity. */
        void resolveReadAheadJoin();
        /**
         * @brief Seal the exact parent auxiliary processor budget before native stage admission.
         * @param reservation Physical processor holdback of the captured auxiliary branch.
         * @throws std::logic_error When an existing graph is asked to use a different budget.
         */
        void bindCoResidentProcessors(NativeCoResidencyReservation reservation);

        /** @brief Seal only the actual native capture owner's recording stream. */
        void sealReadAheadRecordingStream(void* actual)
        {if(read_ahead_branch_)read_ahead_recording_binding_.seal(actual);}
        /** @brief Reject unsealed/mismatched recording before native event emission. */
        void requireReadAheadRecordingSealed(void* actual)const
        {if(read_ahead_branch_)read_ahead_recording_binding_.requireSealed(actual);}
        /** @brief Declarative two-lane concurrent side branch (fork -> side producer -> join) inside one native graph. */
        struct GraphConcurrentSideBranch
        {
            std::string fork_node;     ///< Primary-lane node whose completion forks the side producer.
            std::string producer_node; ///< Side-lane node recorded concurrently with primary-lane siblings.
            std::string join_node;     ///< Primary-lane node that waits for @ref producer_node before executing.
        };

        /** @brief Declare one memory-disjoint side-lane branch to overlap within a single native graph. */
        void addConcurrentSideBranch(GraphConcurrentSideBranch branch);
        /** @return All declared concurrent side-lane branches in registration order. */
        const std::vector<GraphConcurrentSideBranch>& concurrentSideBranches() const noexcept
        {return concurrent_side_branches_;}
        /** @brief Bind the cache-owned primary and side streams before capture preparation. */
        void bindConcurrentSideLaneStream(void* primary, void* side_stream);
        /** @brief Clear any bound concurrent side-lane stream (e.g., when a graph is segmented). */
        void clearConcurrentSideLaneStream() noexcept
        {concurrent_side_primary_stream_ = nullptr; concurrent_side_stream_ = nullptr;}
        /** @return True when @p name executes on a declared side lane (read-ahead or concurrent branch). */
        bool isSideLaneProducer(const std::string& name) const noexcept;

        /** @brief Resolve the executor-owned exact lane, rejecting parent-stream drift.
         * @param name Existing stage name.
         * @param primary Exact current native recording stream; parent submission is a separate authority.
         * @return Exact non-null primary or admitted side stream.
         */
        void* executionStreamForNode(const std::string& name,void* primary) const;
        /** @return Complete immutable native read-ahead closure identity, or zero. */
        std::uint64_t readAheadCaptureIdentity() const noexcept;

        /**
         * @brief Add a node to the graph
         * @param name Unique node identifier
         * @param stage The compute stage to execute
         * @param device Target device (DeviceId::cpu() for auto/CPU)
         * @return Reference to this graph for chaining
         */
        ComputeGraph &addNode(const std::string &name,
                              std::unique_ptr<IComputeStage> stage,
                              DeviceId device = DeviceId::cpu());

        /**
         * @brief Replace a cold producer stage and bypass exactly one direct successor.
         * @param producer Existing stage retained under its original node name and device.
         * @param successor Existing single-predecessor node whose work the replacement includes.
         * @param replacement Complete combined stage, already numerically and hazard-validated by its builder.
         * @return This graph after every successor consumer is rewired to the retained producer.
         * @throws std::invalid_argument Before mutation for live schedules, unsupported metadata or a non-direct edge.
         * @details All original producer consumers/dependencies remain intact.
         * Cached topology/stage views are invalidated atomically. Capture-wave,
         * ticket, read-ahead and retained-auxiliary anchors cannot be removed or
         * relabeled implicitly; their owners must perform an explicit lowering.
         */
        ComputeGraph &replaceProducerAndBypassSuccessor(const std::string &producer,
            const std::string &successor,std::unique_ptr<IComputeStage> replacement);

        /** @brief Replace one unsealed stage while preserving its exact dependency edges and identity. */
        ComputeGraph &replaceColdLocalStage(const std::string &name, std::unique_ptr<IComputeStage> replacement);

        /**
         * @brief Replace a declared cold local region while retaining its sole external output node.
         * @param region Exact original node names, including the retained terminal.
         * @param terminal Original region sink, whose name and outside consumers remain unchanged.
         * @param replacement Complete participant-local stage owning all original public outputs.
         * @return This graph with one replacement depending on the union of original external producers.
         * @throws std::invalid_argument Before mutation for foreign devices, collectives, outside
         * interior consumers, disconnected regions, live schedules or sealed capture metadata.
         * @details The typed builder proves arithmetic and buffer hazards. This operation proves
         * graph closure: every removed node reaches the terminal inside the region and no other
         * region node has outside consumers. It never absorbs communication or retained frontiers.
         * All allocations precede the non-throwing ownership change, preserving the original graph
         * on failure. No execution, allocation planning or runtime decision occurs here.
         */
        ComputeGraph &replaceClosedLocalRegion(const std::vector<std::string> &region,
            const std::string &terminal,std::unique_ptr<IComputeStage> replacement);

        /**
         * @brief Lower a cold local region with explicitly preserved interior publications.
         * @param region Exact original nodes, including terminal and exported producers.
         * @param terminal Retained completion node for every output of the replacement.
         * @param replacement Complete local stage retaining the original public buffers and leases.
         * @param exports Exact original interior-producer/outside-consumer edges to redirect.
         * @param capture_policy Original ownership of capture segmentation; ticket boundaries remain external.
         * @return This graph after one atomic topology mutation.
         * @throws std::invalid_argument Before mutation for incomplete exports, foreign readers,
         * disconnected work, forbidden metadata or any cycle introduced by region contraction.
         * @details Every member must reach the terminal or an explicitly exported producer
         * through region-only edges. This admits independent publication branches without
         * inventing an original dependency. The complete proposed DAG is validated before
         * mutation, so a path leaving and re-entering the region cannot deadlock capture.
         * Empty exports retain the strict single-output contract of the other overload.
         */
        ComputeGraph &replaceClosedLocalRegion(const std::vector<std::string> &region,
            const std::string &terminal,std::unique_ptr<IComputeStage> replacement,
            std::span<const LocalRegionExport> exports,LocalRegionCapturePolicy capture_policy);
        /**
         * @brief Contract a local producer/consumer through its independent mapped CPU service.
         * @param region Exact original local compute and mapped device roles to retire.
         * @param terminal Original GPU completion identity which survives.
         * @param replacement Local resident stage that owns both original mapped device roles.
         * @param exports Exact original interior publications.
         * @param ticket Closed set of concurrent CPU service stages and original packet frontiers.
         * @details Only the one identified mapped return edge may stop acting
         * as an ordinary DAG dependency. The CPU chain may wait only on the
         * resident submission and other members of the same host service.
         * A different GPU ancestor, collective, ordinary host boundary, or
         * additional return consumer prevents this contraction.
         */
        ComputeGraph &replaceHostedLocalRegion(const std::vector<std::string> &region,
            const std::string &terminal, std::unique_ptr<IComputeStage> replacement,
            std::span<const LocalRegionExport> exports, const HostedLocalRegionTicket &ticket);

        /** @copydoc replaceClosedLocalRegion
         * @details The original strict policy requires unannotated member and reader nodes.
         */
        ComputeGraph &replaceClosedLocalRegion(const std::vector<std::string> &region,
            const std::string &terminal,std::unique_ptr<IComputeStage> replacement,
            std::span<const LocalRegionExport> exports);

        /**
         * @brief Add a dependency between nodes
         * @param node_name The dependent node
         * @param depends_on The node that must complete first
         * @return Reference to this graph for chaining
         */
        ComputeGraph &addDependency(const std::string &node_name,
                                    const std::string &depends_on);

        /**
         * @brief Add a strictly validated typed dependency edge between existing nodes.
         * @param consumer Existing dependent node name.
         * @param producer Existing upstream node name.
         * @param kind Explicit semantic dependency role.
         * @return Reference to this graph for chaining.
         * @throws std::out_of_range If @p consumer or @p producer does not exist.
         * @throws std::invalid_argument On self-loop, cycle creation, conflicting duplicate role,
         *         or invalid @ref GraphDependencyKind::HostSubmissionOrder endpoints.
         * @details Validates completely before mutation so a rejected edge leaves the graph intact.
         */
        ComputeGraph &addTypedDependency(
            const std::string &consumer,
            const std::string &producer,
            GraphDependencyKind kind = GraphDependencyKind::DataFlow);

        /**
         * @brief Replace a cold unsealed node's stage in place while preserving its identity and edges.
         * @throws std::invalid_argument If graph is live/sealed, node is missing, or replacement device mismatches.
         */
        ComputeGraph &replaceNodeStage(
            const std::string &node_name,
            std::unique_ptr<IComputeStage> replacement);

        /**
         * @brief Redirect one direct incoming dependency of a cold node from @p old_producer to @p new_producer.
         * @throws std::invalid_argument If graph is live/sealed, endpoints are invalid, or redirection introduces a cycle.
         */
        ComputeGraph &redirectDependency(
            const std::string &consumer,
            const std::string &old_producer,
            const std::string &new_producer);

        /**
         * @brief Remove one cold unannotated interior node and forward its consumers to its direct predecessors.
         * @throws std::invalid_argument If graph is live/sealed or node owns protected/terminal/capture metadata.
         */
        ComputeGraph &removeNodeAndBypass(const std::string &node_name);

        /**
         * @brief Return all incoming dependency edges and their semantic kinds for @p node_name.
         * @param node_name Existing node name.
         * @return Ordered list of typed upstream edges.
         * @throws std::out_of_range If @p node_name does not exist.
         */
        [[nodiscard]] std::vector<GraphDependencyEdge> dependencyEdges(
            const std::string &node_name) const;

        /**
         * @brief Return direct consumers of @p producer in topological execution order.
         * @param producer Existing upstream node name.
         * @return Names of nodes with a direct dependency on @p producer.
         * @throws std::out_of_range If @p producer does not exist.
         */
        [[nodiscard]] std::vector<std::string> directConsumersOf(
            const std::string &producer) const;

        /**
         * @brief Check whether @p consumer directly depends on @p producer.
         * @param consumer Dependent node name.
         * @param producer Upstream node name.
         * @return True iff both exist and @p producer is in @p consumer's dependency list.
         */
        [[nodiscard]] bool hasDependency(
            const std::string &consumer,
            const std::string &producer) const noexcept;

        /**
         * @brief Check whether a directed producer-to-consumer path exists from @p from to @p to.
         * @param from Upstream source node name.
         * @param to Downstream target node name.
         * @return True iff @p from reaches @p to through one or more dependency edges.
         */
        [[nodiscard]] bool hasPath(
            const std::string &from,
            const std::string &to) const;

        /**
         * @brief Discover all exact outside consumers of non-terminal interior nodes in @p region.
         * @param region Distinct existing nodes belonging to the region, including @p terminal.
         * @param terminal Retained region sink whose own outside consumers need no export entry.
         * @return Exact non-empty @ref LocalRegionExport list in topological order.
         * @throws std::invalid_argument If @p region is empty, has duplicates, lacks @p terminal,
         *         or names a missing node.
         */
        [[nodiscard]] std::vector<LocalRegionExport> discoverLocalRegionExports(
            std::span<const std::string> region,
            const std::string &terminal) const;

        /**
         * @brief Return the capture policy appropriate for local region contraction under this graph's envelope.
         * @return @ref LocalRegionCapturePolicy::HeterogeneousTicketLocal when the graph uses a
         *         heterogeneous ticket envelope, @ref LocalRegionCapturePolicy::WaveAnnotatedLocal when
         *         it uses a single device-owned timeline transaction, otherwise @ref LocalRegionCapturePolicy::Unannotated.
         */
        [[nodiscard]] LocalRegionCapturePolicy defaultLocalRegionCapturePolicy() const noexcept
        {
            if (requiresHeterogeneousTicketSegmentation(native_capture_envelope_))
                return LocalRegionCapturePolicy::HeterogeneousTicketLocal;
            if (requiresSingleNativeExecutable(native_capture_envelope_))
                return LocalRegionCapturePolicy::WaveAnnotatedLocal;
            return LocalRegionCapturePolicy::Unannotated;
        }

        /**
         * @brief Validate structural DAG and typed-dependency invariants across the entire graph.
         * @throws std::logic_error On missing dependency targets, self-loops, cycles, misaligned
         *         dependency metadata, invalid host-submission edges, or ticket-unit contracts
         *         outside a heterogeneous ticket envelope.
         */
        void validateDeclarativeInvariants() const;

        /**
         * @brief Name the whole native transaction without enabling internal segmentation.
         * @param contract Original shared transaction identity and exact sealed terminal.
         * @return This original graph for declarative composition.
         * @throws std::invalid_argument For empty/foreign terminal or conflicting identity/envelope.
         * @note Merging changes transaction scope and drops standalone contracts on both graphs.
         */
        ComputeGraph &setNativeTransactionCaptureContract(GraphNativeTransactionCaptureContract contract);
        /** @return Original whole-transaction contract, separate from per-node packet waves. */
        const std::optional<GraphNativeTransactionCaptureContract> &nativeTransactionCaptureContract() const noexcept
        { return native_transaction_capture_contract_; }

        /**
         * @brief Attach an explicit LocalTP capture-wave contract to one node.
         *
         * @param node_name Existing graph node that owns the contract.
         * @param contract Non-empty identity, an explicit participation role,
         *        and zero or more distinct non-empty passive follower identities.
         * @return Reference to this graph for fluent construction.
         * @throws std::invalid_argument when the contract is malformed.
         * @throws std::out_of_range when @p node_name does not exist.
         *
         * Contracts are consumed only while building a native graph replay
         * plan. They do not add a compute operation or alter dependency order.
         */
        ComputeGraph &setGraphCaptureWaveContract(
            const std::string &node_name,
            GraphCaptureWaveContract contract);

        /**
         * @brief Close a heterogeneous captured unit after one graph node.
         *
         * The boundary changes capture topology, not graph dependency order.
         * It is consumed only by the two heterogeneous ticket envelopes and is
         * rejected for ordinary or indivisible device-owned graphs.
         *
         * @param node_name Existing participant-local terminal node.
         * @param contract Non-empty identity plus boundary or terminal role.
         * @return Reference to this graph for fluent construction.
         * @throws std::invalid_argument when the identity is empty.
         * @throws std::out_of_range when @p node_name does not exist.
         */
        ComputeGraph &setHeterogeneousTicketUnitContract(
            const std::string &node_name,
            GraphHeterogeneousTicketUnitContract contract);

        /**
         * @brief Keep each authenticated CPU program contiguous at its logical cutpoint.
         * @return Stable topological recording order with original GPU order unchanged.
         * @throws std::logic_error If the sealed service has lost ownership or the schedule violates an original edge.
         * @note This orders capture templates and CPU program declarations only; the retained GPU
         *       parent does not wait on CPU completion events added by this planner.
         */
        [[nodiscard]] std::vector<std::string> retainedConcurrentTicketRecordingOrder() const;

        /**
         * @brief Move the sole heterogeneous transaction terminal to a new leaf.
         *
         * Graph decorators may append a captured control-only terminal after a
         * model builder has sealed its logical tensor output. The ticket-unit
         * terminal must follow that extension or capture planning would close
         * the transaction before the appended control operation. This typed
         * transition moves the existing terminal contract and graph-terminal
         * identity together; it never changes dependency order.
         *
         * @param current_terminal Existing explicit graph terminal carrying a
         *        `TransactionTerminal` ticket-unit contract.
         * @param replacement_terminal Existing sole graph leaf that will own
         *        the moved contract and terminal identity.
         * @return Reference to this graph for fluent construction.
         * @throws std::logic_error when the graph envelope, terminal contract,
         *         destination contract, or leaf frontier is inconsistent.
         * @throws std::out_of_range when either named node is absent.
         */
        ComputeGraph &moveHeterogeneousTicketTransactionTerminal(
            const std::string &current_terminal,
            const std::string &replacement_terminal);
        /**
         * @brief Make a node appended after the current terminal the new terminal.
         * @param current_terminal Current terminal of this graph.
         * @param replacement_terminal Existing node that completes after it.
         * @return This graph.
         * @details In a heterogeneous ticket graph the terminal also owns the transaction contract, which moves with it.
         * An ordinary graph may still have its implicit terminal (the first leaf); the replacement then becomes the explicit one.
         */
        ComputeGraph &advanceTerminal(const std::string &current_terminal, const std::string &replacement_terminal);

        /**
         * @brief Select the typed native-capture lifecycle for this graph.
         *
         * Repeated selection of the same envelope is idempotent. Merging graph
         * fragments propagates the stronger envelope; incompatible future
         * non-ordinary envelopes must be rejected rather than guessed.
         *
         * @param envelope Declarative graph-wide native-capture contract.
         * @return Reference to this graph for fluent construction.
         */
        ComputeGraph &setNativeCaptureEnvelope(
            GraphNativeCaptureEnvelope envelope);

        /** @return Graph-wide native-capture contract. */
        [[nodiscard]] GraphNativeCaptureEnvelope nativeCaptureEnvelope() const noexcept
        {
            return native_capture_envelope_;
        }

        /**
         * @brief Get execution order respecting dependencies
         * @return Reference to cached vector of node names in valid execution order
         *
         * The execution order is computed via topological sort on the first call
         * and cached until the graph is modified (addNode, addDependency, merge, clear).
         */
        const std::vector<std::string> &getExecutionOrder() const;

        /**
         * @brief Return direct stage pointers in finalized execution order.
         *
         * The graph owns both the stages and this cached view. Graph mutation
         * invalidates the view alongside the topological order; repeated decode
         * and MTP publication therefore avoid rebuilding a temporary vector and
         * hashing every node name on each transaction.
         *
         * Null stage pointers remain represented in the returned vector so
         * execution/publication boundaries can fail hard with the exact index
         * instead of silently changing graph cardinality.
         *
         * @return Stable direct-pointer view valid until the next graph mutation.
         */
        const std::vector<IComputeStage *> &getExecutionStages();

        /**
         * @brief Get nodes that can execute in parallel (no unmet dependencies)
         * @return Vector of names of ready nodes
         */
        std::vector<std::string> getReadyNodes() const;

        /**
         * @brief Get a node by name
         * @param name Node identifier
         * @return Pointer to node (nullptr if not found)
         */
        ComputeNode *getNode(const std::string &name);
        const ComputeNode *getNode(const std::string &name) const;

        /**
         * @brief Mark a node as completed
         * @param name Node identifier
         */
        void markCompleted(const std::string &name);

        /**
         * @brief Reset all completion flags
         */
        void reset();

        /**
         * @brief Check if all nodes are completed
         */
        bool allCompleted() const;

        /**
         * @brief Get number of nodes
         */
        size_t size() const { return nodes_.size(); }

        /**
         * @brief Get total estimated FLOPs for all stages
         */
        size_t totalEstimatedFlops() const;

        /**
         * @brief Discover every graph node whose concrete stage participates in a collective.
         *
         * Collective behavior is an instance-level stage contract. Composite
         * stages such as phase-split MoE maintenance may contain NCCL/RCCL
         * operations even though their broad `ComputeStageType` is not one of
         * the dedicated collective enum values. Keeping discovery on the graph
         * prevents forward, verifier, and auxiliary maintenance launchers from
         * inventing separate and eventually inconsistent collective-node lists.
         *
         * @return Node names for which `IComputeStage::isCollectiveStage()`
         *         reports true.
         */
        std::unordered_set<std::string> collectiveNodeNames() const;
        /** @return Whether cold planning contains a collective requiring runtime-backend capture support, preserving all semantic collective identities. */
        bool requiresCollectiveRuntimeCapture(const std::unordered_set<std::string>* named=nullptr)const;

        /**
         * @brief Clear the graph
         */
        void clear();

        /**
         * @brief Merge another graph into this one
         *
         * Moves all nodes from the source graph into this graph.
         * If connect_from is specified, adds dependencies from nodes in the source
         * graph that have no dependencies to the connect_from node in this graph.
         *
         * @param other The graph to merge (will be emptied)
         * @param connect_from Optional node name to connect source graph roots to
         * @return Reference to this graph for chaining
         */
        ComputeGraph &merge(ComputeGraph &&other, const std::string &connect_from = "");

        /**
         * @brief Get the names of all root nodes (nodes with no dependencies)
         * @return Vector of root node names
         */
        std::vector<std::string> getRootNodes() const;

        /**
         * @brief Get leaf names in the selected execution projection
         * @param scope Complete DAG by default; main decorators exclude finite auxiliary work.
         * @return Names with no dependents inside the selected projection.
         */
        std::vector<std::string> getLeafNodes(GraphLeafScope scope = GraphLeafScope::All) const;

        /**
         * @brief Set the terminal node name for this graph
         *
         * Sub-graph builders (buildAttentionGraph, buildFFNGraph) set this to
         * indicate which node is the logical output of the sub-graph. Callers
         * use this instead of getLeafNodes() + name search.
         *
         * @param name Node name that represents the sub-graph's terminal output
         */
        void setTerminalNode(const std::string &name)
        {
            if (terminal_node_ == name)
                return;
            terminal_node_ = name;
            noteTopologyMutation();
        }

        /**
         * @brief Return the monotonic identity of this graph's declarative topology.
         *
         * Captured executables retain stage pointers, dependency order, and buffer
         * addresses derived from one finalized graph.  A retained replay plan can
         * compare this scalar instead of re-walking names and edges on every launch;
         * any graph mutation makes the old executable identity stale immediately.
         * Completion flags and request data deliberately do not advance it.
         */
        [[nodiscard]] uint64_t topologyGeneration() const noexcept
        {
            return topology_generation_;
        }

        /**
         * @brief Declare the native executable shape priced by admission.
         * @param executable_class Certified class shared with the owner's BOM.
         * @return This graph for declarative builder chaining.
         * @throws std::invalid_argument for an unknown class.
         *
         * This is topology, not request state. Mutation invalidates captured
         * identity; reset preserves it. Capture checks the actual native nodes
         * before instantiation so a helper cannot silently consume full-graph
         * storage after its owner received the smaller admission charge.
         */
        ComputeGraph &setExecutableMemoryClass(GPUGraphExecutableClass executable_class)
        {
            (void)GPUGraphMemoryContract::requiresBoundedFlatShape(executable_class);
            if (executable_memory_class_ != executable_class)
            {
                executable_memory_class_ = executable_class;
                noteTopologyMutation();
            }
            return *this;
        }

        /** @return Immutable shape obligation consumed by native capture. */
        [[nodiscard]] GPUGraphExecutableClass executableMemoryClass() const noexcept
        {
            return executable_memory_class_;
        }

        /** @brief Declare the Layer-2 compute-node budget policy for this model graph. */
        void setComputeNodeBudgetMode(GraphComputeNodeBudgetMode mode) noexcept
        {
            compute_node_budget_mode_ = mode;
        }

        /** @return Typed Layer-2 compute-node budget policy for this graph. */
        [[nodiscard]] GraphComputeNodeBudgetMode computeNodeBudgetMode() const noexcept
        {
            return compute_node_budget_mode_;
        }

        /**
         * @brief Get the terminal node name
         *
         * Returns the terminal node set by setTerminalNode(), or falls back to
         * getLeafNodes().front() if not explicitly set.
         *
         * @return Terminal node name, or empty string if graph is empty
         */
        std::string terminalNode() const
        {
            if (!terminal_node_.empty())
                return terminal_node_;
            auto leaves = getLeafNodes();
            return leaves.empty() ? std::string{} : leaves.front();
        }

        // =====================================================================
        // Fast Schedule — pre-computed flat array for zero-overhead decode loops
        // Eliminates string hash lookups, markCompleted calls, and virtual
        // type() dispatch from the per-token hot path.
        // =====================================================================

        struct FastScheduleEntry
        {
            ComputeNode *node;  ///< Direct pointer (no hash lookup needed)
            bool is_collective; ///< Pre-computed: ALLREDUCE / ALLGATHER / ALLGATHER_V
        };

        /**
         * @brief Build a pre-computed fast schedule from the execution order
         *
         * Must be called after the graph is finalized. The collective_nodes set
         * (if non-null) takes priority for collective classification; otherwise
         * falls back to stage->type().
         *
         * Also marks the last node as is_final_output for event-based dirty marking.
         */
        void buildFastSchedule(const std::unordered_set<std::string> *collective_nodes = nullptr);

        const std::vector<FastScheduleEntry> &fastSchedule() const { return fast_schedule_; }
        bool hasFastSchedule() const { return !fast_schedule_.empty(); }

    private:
        /** @brief Validate and install one ordinary or independently hosted contraction atomically. */
        ComputeGraph &contractLocalRegion(const std::vector<std::string> &region,
            const std::string &terminal, std::unique_ptr<IComputeStage> replacement,
            std::span<const LocalRegionExport> exports, LocalRegionCapturePolicy policy,
            const HostedLocalRegionTicket *hosted, bool single_stage = false);
        /** @brief Advance the capture identity after one declarative mutation. */
        void noteTopologyMutation();

        std::vector<std::unique_ptr<ComputeNode>> nodes_;
        std::unordered_map<std::string, size_t> node_index_;
        mutable std::vector<std::string> cached_order_; ///< Cached topological order
        mutable bool order_dirty_ = true;               ///< Invalidated on graph mutation
        std::vector<IComputeStage *> cached_execution_stages_; ///< Direct stage view in topological order.
        bool execution_stages_dirty_ = true;                    ///< Invalidated whenever graph topology/ownership changes.
        std::vector<FastScheduleEntry> fast_schedule_;   ///< Pre-computed decode schedule
        std::string terminal_node_;                      ///< Explicit terminal node (set by sub-graph builders)
        std::optional<NativeCoResidencyReservation> co_residency_; ///< Immutable native occupancy identity.
        std::optional<GraphNativeTransactionCaptureContract> native_transaction_capture_contract_; ///< Graph-scoped logical parent identity, never inherited from a merged child.
        GraphNativeCaptureEnvelope native_capture_envelope_ =
            GraphNativeCaptureEnvelope::Ordinary;        ///< Typed graph-wide capture lifecycle selected by lowering.
        uint64_t topology_generation_ = 1;               ///< Monotonic captured-topology identity; zero is never published.
        GPUGraphExecutableClass executable_memory_class_ =
            GPUGraphExecutableClass::General; ///< Admission/capture shape, preserved across request reset.
        GraphComputeNodeBudgetMode compute_node_budget_mode_ =
            GraphComputeNodeBudgetMode::PersistentMegakernelPerLayer; ///< Default fail-closed Layer-2 budget policy.
        ExecutionPurpose purpose_=ExecutionPurpose::Executable; ///< Monotone non-executable purpose; moves/merges preserve it.
        std::shared_ptr<const IRetainedGraphParticipantSourcePlan> participant_source_plan_;
        std::shared_ptr<IRetainedGraphStorageBoundary> storage_boundary_;
        ReadAheadRecordingBinding read_ahead_recording_binding_; ///< Exact recording/submission lifecycle, not GPU execution state.
        std::uint64_t read_ahead_phase_identity_=0; ///< Typed phase and selected implementation, independent of M.
        std::optional<RetainedGraphParticipantAuxiliaryRange> participant_auxiliary_range_; ///< Immutable same-parent finite body, never live cache state.
        std::optional<GraphReadAheadBranch> read_ahead_branch_; ///< Immutable native stream/event topology. ///< Explicit retained native I/O lane.
        std::vector<GraphConcurrentSideBranch> concurrent_side_branches_; ///< Declarative two-lane overlap branches.
        std::unordered_set<std::string> concurrent_side_producers_;       ///< Fast lookup of side-lane producer nodes.
        void* concurrent_side_primary_stream_ = nullptr;                  ///< Bound primary capture stream when active.
        void* concurrent_side_stream_ = nullptr;                          ///< Bound side stream owned by GraphSegmentCache.
        std::optional<RetainedGraphParticipantDefinitionDomain> participant_definition_domain_;
        std::vector<std::shared_ptr<const RetainedGraphParticipantPreparationStream>> participant_source_variants_;
    };

} // namespace llaminar2
