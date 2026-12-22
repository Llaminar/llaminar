/**
 * @file MoEOverlayInferenceTransactionService.cpp
 * @brief Fixed-slot MPI control transport and remote transaction execution.
 *
 * An outer command owns one or more bounded execution sequences. Each sequence
 * pins its placement epoch and admits symmetric graph groups, whose follower
 * slots retire only after local graph completion and the follower's authenticated
 * terminal receipt. Numerical returns cannot prove empty-route retirement. Observability uses
 * those existing protocol identities in fixed-width sequence witnesses, never
 * per-command map keys. Chunked prefill and ticketed generation may retire many
 * sequences under one command; bounded evidence preserves their exact ordered
 * identities and aggregate work without retaining an unbounded event history.
 */

#include <exception>
#include "MoEOverlayInferenceTransactionService.h"

#include "collective/CollectiveTimeoutPolicy.h"
#include "interfaces/IMPIContext.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace llaminar2
{
    namespace
    {
        /** MPI guarantees at least 32767 as the maximum valid tag. */
        constexpr int kInferenceTransactionTicketTag = 32742;
        /** Separate direction/tag prevents a scheduler ticket matching a receipt. */
        constexpr int kInferenceTransactionCompletionTag = 32743;

        /**
         * @brief Bounded pause-then-yield backoff for active MPI/fence poll loops.
         *
         * Active cross-NUMA pipeline transactions often complete within a few
         * microseconds. Spinning with a short bounded CPU pause window absorbs
         * that round-trip without immediate sched_yield descheduling jitter,
         * then yields cleanly when a wait extends beyond the hot window so
         * idle or long-running phases do not burn CPU.
         */
        class AdaptivePollBackoff
        {
        public:
            static constexpr std::uint32_t kHotSpinIterations = 65536u;

            void reset() noexcept { empty_polls_ = 0u; }

            void pause() noexcept
            {
                if (empty_polls_ < kHotSpinIterations)
                {
                    ++empty_polls_;
                    cpuRelax();
                    return;
                }
                std::this_thread::yield();
            }

        private:
            static void cpuRelax() noexcept
            {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
                asm volatile("yield" ::: "memory");
#else
                std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
            }

            std::uint32_t empty_polls_ = 0u;
        };

        /** @brief Observe exact graph retirement on each endpoint, independently of numerical traffic. */
        void recordGraphCompletion(
            const MoEOverlayInferenceTransactionTicket &ticket, const char *endpoint)
        {
            if (!PerfStatsCollector::isDomainEnabled("forward_graph"))
                return;
            PerfStatsCollector::recordOrderedSequenceStep(
                "forward_graph", "moe_overlay_graph_completion_sequence",
                {ticket.workspace_generation, ticket.request_generation,
                 ticket.command_id, ticket.transaction_ordinal, ticket.logical_step_id,
                 ticket.placement_epoch, ticket.topology_fingerprint_low,
                 ticket.topology_fingerprint_high,
                 static_cast<uint64_t>(ticket.graph_role),
                 static_cast<uint64_t>(ticket.request_count),
                 static_cast<uint64_t>(ticket.logical_rows_per_request),
                 static_cast<uint64_t>(ticket.physical_rows_per_request),
                 static_cast<uint64_t>(ticket.draft_depth),
                 static_cast<uint64_t>(ticket.sidecar_depth)},
                "inference", "mpi",
                {{"source_world_rank", std::to_string(ticket.source_world_rank)},
                 {"target_world_rank", std::to_string(ticket.target_world_rank)},
                 {"endpoint_role", endpoint}});
        }

        /** @brief Store a diagnostic only when requested. */
        bool fail(std::string message, std::string *error)
        {
            if (error)
                *error = std::move(message);
            return false;
        }

        /**
         * @brief Publish a bounded control witness without model-state payloads.
         * @param ticket Authenticated command, logical-step and ordinal identity.
         * @param endpoint Stable producer or follower role.
         * @param result Stable protocol outcome, never a free-form diagnostic.
         */
        void recordTicket(
            const MoEOverlayInferenceTransactionTicket &ticket,
            const char *endpoint,
            const char *result)
        {
            /*
             * A ticket is the only host-visible edge in heterogeneous graph
             * execution.  Keep its DEBUG witness beside the PerfStats record:
             * if a device timeline stalls, this establishes whether control
             * publication, remote receipt, or retained execution was the last
             * completed edge without polling any device-owned model state.
             */
            LOG_DEBUG(
                "[ExpertOverlay][Transaction] endpoint=" << endpoint
                << " result=" << result
                << " action="
                << static_cast<std::uint32_t>(ticket.action)
                << " role="
                << static_cast<std::uint32_t>(ticket.graph_role)
                << " command=" << ticket.command_id
                << " ordinal=" << ticket.transaction_ordinal
                << " logical_step=" << ticket.logical_step_id
                << " rows=" << ticket.request_count << "x"
                << ticket.logical_rows_per_request << "/"
                << ticket.physical_rows_per_request
                << " target_rank=" << ticket.target_world_rank);
            PerfStatsCollector::addCounterWithSequence(
                "moe_overlay_transaction",
                "control_tickets",
                1.0,
                {ticket.command_id, ticket.logical_step_id, ticket.transaction_ordinal},
                "inference",
                "mpi",
                {{"action", std::to_string(static_cast<std::uint32_t>(ticket.action))},
                 {"draft_depth", std::to_string(ticket.draft_depth)},
                 {"endpoint", endpoint},
                 {"result", result},
                 {"role", std::to_string(static_cast<std::uint32_t>(ticket.graph_role))},
                 {"target_world_rank", std::to_string(ticket.target_world_rank)}});
        }

        /**
         * @brief Attribute one follower interval without retaining per-ticket rows.
         * @param ticket Authenticated identity folded into ordered numeric evidence.
         * @param name Stable timing family for this protocol boundary.
         * @param endpoint Stable producer or follower role.
         * @param begin Host control interval start; no device state is sampled.
         * @param end Completed host interval frontier.
         */
        void recordTicketTiming(
            const MoEOverlayInferenceTransactionTicket &ticket,
            const char *name,
            const char *endpoint,
            std::chrono::steady_clock::time_point begin,
            std::chrono::steady_clock::time_point end)
        {
            if (!PerfStatsCollector::isDomainEnabled(
                    "moe_overlay_transaction"))
            {
                return;
            }
            const auto elapsed =
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    end - begin)
                    .count();
            PerfStatsCollector::recordTimingNsWithSequence(
                "moe_overlay_transaction",
                name,
                static_cast<std::uint64_t>(std::max<std::int64_t>(1, elapsed)),
                {ticket.command_id, ticket.logical_step_id, ticket.transaction_ordinal},
                "inference",
                "mpi",
                {{"endpoint", endpoint},
                 {"role", std::to_string(
                              static_cast<std::uint32_t>(ticket.graph_role))},
                 {"target_world_rank",
                  std::to_string(ticket.target_world_rank)}});
        }
    } // namespace

    MoEOverlayInferenceCoordinatorGraphPlan
    MoEOverlayInferenceCoordinatorGraphPlan::
        sealAfterSynchronizedMaterialization(
            std::uint64_t graph_family_generation,
            std::vector<Segment> segments)
    {
        /* Stable role/rank order is part of the setup certificate. It keeps
         * diagnostics and publisher validation independent of the order in
         * which declarative domains happened to be visited. */
        std::sort(
            segments.begin(),
            segments.end(),
            [](const Segment &left, const Segment &right)
            {
                if (left.role != right.role)
                {
                    return static_cast<std::uint8_t>(left.role) <
                           static_cast<std::uint8_t>(right.role);
                }
                return left.world_rank < right.world_rank;
            });

        MoEOverlayInferenceCoordinatorGraphPlan result;
        result.graph_family_generation_ = graph_family_generation;
        result.segments_ = std::move(segments);
        if (!result.valid())
        {
            throw std::invalid_argument(
                "ExpertOverlay coordinator graph plan requires one unique continuation rank, at least one unique follower rank, sealed materialization, and positive participant counts");
        }
        return result;
    }

    bool MoEOverlayInferenceCoordinatorGraphPlan::valid() const noexcept
    {
        if (graph_family_generation_ == 0 || segments_.size() < 2u)
            return false;

        std::size_t continuation_count = 0u;
        std::size_t follower_count = 0u;
        for (std::size_t index = 0u; index < segments_.size(); ++index)
        {
            const Segment &segment = segments_[index];
            const bool valid_role =
                segment.role ==
                    MoEOverlayInferenceCoordinatorSegmentRole::Continuation ||
                segment.role ==
                    MoEOverlayInferenceCoordinatorSegmentRole::ExpertFollower;
            const bool valid_materialization =
                segment.materialization ==
                    MoEOverlayInferenceSegmentMaterializationKind::
                        NativeDeviceExecutable ||
                segment.materialization ==
                    MoEOverlayInferenceSegmentMaterializationKind::
                        EagerHostGraph;
            if (!valid_role || !valid_materialization ||
                segment.world_rank < 0 ||
                segment.local_participant_count == 0u)
            {
                return false;
            }
            for (std::size_t earlier = 0u; earlier < index; ++earlier)
            {
                if (segments_[earlier].world_rank == segment.world_rank &&
                    segments_[earlier].role == segment.role)
                    return false;
            }
            if (segment.role ==
                MoEOverlayInferenceCoordinatorSegmentRole::Continuation)
            {
                ++continuation_count;
            }
            else
            {
                ++follower_count;
            }
        }
        if (continuation_count != 1u || follower_count == 0u)
            return false;
        const int source_rank = continuationWorldRank();
        return std::none_of(segments_.begin(), segments_.end(),
            [source_rank](const Segment &segment)
            {
                return segment.role == MoEOverlayInferenceCoordinatorSegmentRole::ExpertFollower &&
                       segment.world_rank == source_rank &&
                       segment.materialization !=
                           MoEOverlayInferenceSegmentMaterializationKind::NativeDeviceExecutable;
            });
    }

    std::size_t
    MoEOverlayInferenceCoordinatorGraphPlan::followerSegmentCount()
        const noexcept
    {
        return static_cast<std::size_t>(std::count_if(
            segments_.begin(),
            segments_.end(),
            [](const Segment &segment)
            {
                return segment.role ==
                       MoEOverlayInferenceCoordinatorSegmentRole::
                           ExpertFollower;
            }));
    }

    std::size_t
    MoEOverlayInferenceCoordinatorGraphPlan::nativeSegmentCount()
        const noexcept
    {
        return static_cast<std::size_t>(std::count_if(
            segments_.begin(),
            segments_.end(),
            [](const Segment &segment)
            {
                return segment.materialization ==
                       MoEOverlayInferenceSegmentMaterializationKind::
                           NativeDeviceExecutable;
            }));
    }

    std::size_t
    MoEOverlayInferenceCoordinatorGraphPlan::eagerHostSegmentCount()
        const noexcept
    {
        return static_cast<std::size_t>(std::count_if(
            segments_.begin(),
            segments_.end(),
            [](const Segment &segment)
            {
                return segment.materialization ==
                       MoEOverlayInferenceSegmentMaterializationKind::
                           EagerHostGraph;
            }));
    }

    std::size_t
    MoEOverlayInferenceCoordinatorGraphPlan::nativeParticipantCount()
        const noexcept
    {
        std::size_t count = 0u;
        for (const Segment &segment : segments_)
        {
            if (segment.materialization ==
                MoEOverlayInferenceSegmentMaterializationKind::
                    NativeDeviceExecutable)
            {
                count += segment.local_participant_count;
            }
        }
        return count;
    }

    int MoEOverlayInferenceCoordinatorGraphPlan::continuationWorldRank()
        const noexcept
    {
        const auto found = std::find_if(
            segments_.begin(),
            segments_.end(),
            [](const Segment &segment)
            {
                return segment.role ==
                       MoEOverlayInferenceCoordinatorSegmentRole::Continuation;
            });
        return found == segments_.end() ? -1 : found->world_rank;
    }

    const MoEOverlayInferenceCoordinatorGraphPlan::Segment *
    MoEOverlayInferenceCoordinatorGraphPlan::segmentForWorldRank(
        int world_rank) const noexcept
    {
        const Segment *result = nullptr;
        for (const auto &segment : segments_)
        {
            if (segment.world_rank != world_rank)
                continue;
            if (result)
                return nullptr;
            result = &segment;
        }
        return result;
    }

    const MoEOverlayInferenceCoordinatorGraphPlan::Segment *
    MoEOverlayInferenceCoordinatorGraphPlan::segmentForWorldRank(
        int world_rank, MoEOverlayInferenceCoordinatorSegmentRole role) const noexcept
    {
        const Segment *result = nullptr;
        for (const auto &segment : segments_)
        {
            if (segment.world_rank != world_rank || segment.role != role)
                continue;
            if (result)
                return nullptr;
            result = &segment;
        }
        return result;
    }

    /**
     * @brief Setup-sized poll-only conjunction of participant GPU events.
     *
     * The coordinator arms this object only after every configured local
     * completion boundary has arrived. CPU participants contribute their
     * synchronous return mark to that admission decision; only GPU events are
     * retained here. The maintenance thread may poll a ready leaf repeatedly
     * while another device remains pending, so leaf events deliberately retain
     * their Ready state until the next independently admitted sample records
     * them again.
     */
    class MoEOverlayInferenceTransactionCoordinator::CompletionFenceSet final
        : public IMoEOverlayInferenceCompletionFence
    {
    public:
        /** @brief Allocate the fixed participant slots during coordinator setup. */
        explicit CompletionFenceSet(std::size_t participant_count)
            : fences_(participant_count)
        {
            if (participant_count == 0)
            {
                throw std::invalid_argument(
                    "ExpertOverlay completion fence set requires participants");
            }
        }

        /**
         * @brief Publish one complete immutable set of recorded GPU events.
         * @param events Participant-indexed events; CPU participant slots are null.
         * @param error Optional precise lifecycle diagnostic.
         * @return True when at least one recorded GPU event now owns the set.
         */
        bool arm(
            const std::vector<
                std::shared_ptr<IMoEOverlayInferenceCompletionEvent>> &events,
            std::string *error) noexcept
        {
            if (error)
                error->clear();
            if (events.size() != fences_.size() ||
                active_.load(std::memory_order_acquire))
            {
                if (error)
                {
                    *error =
                        "ExpertOverlay aggregate completion fence is active or has divergent participant geometry";
                }
                return false;
            }

            std::size_t event_count = 0;
            for (std::size_t index = 0; index < events.size(); ++index)
            {
                fences_[index] = events[index];
                event_count += events[index] ? 1u : 0u;
            }
            if (event_count == 0)
            {
                if (error)
                    *error = "ExpertOverlay aggregate completion fence has no GPU events";
                return false;
            }

            /*
             * Every shared event reference and backend record is complete
             * before this release. Probe publication supplies the matching
             * cross-thread ownership edge to maintenance.
             */
            active_.store(true, std::memory_order_release);
            return true;
        }

        /** @copydoc IMoEOverlayInferenceCompletionFence::poll */
        [[nodiscard]] MoEOverlayInferenceCompletionFenceProgress poll(
            std::string *error) noexcept override
        {
            if (error)
                error->clear();
            if (!active_.load(std::memory_order_acquire))
            {
                if (error)
                    *error = "ExpertOverlay aggregate completion fence is not armed";
                return MoEOverlayInferenceCompletionFenceProgress::Failed;
            }

            bool pending = false;
            for (const auto &fence : fences_)
            {
                if (!fence)
                    continue;
                std::string participant_error;
                const auto progress = fence->poll(&participant_error);
                if (progress ==
                    MoEOverlayInferenceCompletionFenceProgress::Failed)
                {
                    if (error)
                    {
                        *error = participant_error.empty()
                                     ? "ExpertOverlay participant completion event query failed"
                                     : std::move(participant_error);
                    }
                    return progress;
                }
                pending = pending ||
                          progress ==
                              MoEOverlayInferenceCompletionFenceProgress::Pending;
            }
            if (pending)
                return MoEOverlayInferenceCompletionFenceProgress::Pending;

            active_.store(false, std::memory_order_release);
            return MoEOverlayInferenceCompletionFenceProgress::Ready;
        }

    private:
        /** Participant-indexed, setup-sized event references. */
        std::vector<std::shared_ptr<IMoEOverlayInferenceCompletionFence>>
            fences_;
        /** True from immutable publication until every leaf reports Ready. */
        std::atomic<bool> active_{false};
    };

    MoEOverlayMPIInferenceTransactionChannel::
        MoEOverlayMPIInferenceTransactionChannel(Config config)
        : config_(std::move(config))
    {
        if (!config_.mpi_ctx || config_.source_world_rank < 0 ||
            config_.target_world_rank < 0 ||
            config_.source_world_rank == config_.target_world_rank ||
            config_.source_world_rank >= config_.mpi_ctx->world_size() ||
            config_.target_world_rank >= config_.mpi_ctx->world_size() ||
            (config_.mpi_ctx->rank() != config_.source_world_rank &&
             config_.mpi_ctx->rank() != config_.target_world_rank) ||
            config_.send_slot_count == 0)
        {
            throw std::invalid_argument(
                "ExpertOverlay inference transaction channel requires one valid rank pair and fixed send ring");
        }
        send_slots_.resize(config_.send_slot_count);
        executing_tickets_.reserve(config_.send_slot_count);
    }

    MoEOverlayMPIInferenceTransactionChannel::
        ~MoEOverlayMPIInferenceTransactionChannel()
    {
        drainNoexcept();
    }

    void MoEOverlayMPIInferenceTransactionChannel::progressSendSlots() const
    {
        for (auto &slot : send_slots_)
        {
            if (slot.lifecycle == SlotLifecycle::Available ||
                slot.lifecycle == SlotLifecycle::Failed)
                continue;
            if (config_.mpi_ctx->test(&slot.request))
            {
                slot.request = MPI_REQUEST_NULL;
                // MPI delivery alone never releases an execution ticket's slot.
                if (slot.lifecycle == SlotLifecycle::Sending)
                    slot.lifecycle = SlotLifecycle::Available;
            }
        }
    }

    bool MoEOverlayMPIInferenceTransactionChannel::
        progressRequestToCompletion(
            MPI_Request *request,
            MPI_Status *status,
            const char *operation,
            std::string *error) const
    {
        if (!request || !operation)
            return fail("ExpertOverlay ticket progress request is invalid", error);

        const auto deadline =
            std::chrono::steady_clock::now() +
            std::chrono::milliseconds(
                collective_timeout_policy::kDefaultCollectiveTimeoutMs);
        while (!config_.mpi_ctx->test(request, status))
        {
            /*
             * MPI_Test is the progress engine on the deployed Open MPI build.
             * This loop exists only for a true graph-selection dependency; a
             * publisher never enters it unless its fixed ring is backpressured.
             */
            if (std::chrono::steady_clock::now() >= deadline)
            {
                return fail(
                    std::string(operation) + " timed out after " +
                        std::to_string(
                            collective_timeout_policy::
                                kDefaultCollectiveTimeoutMs) +
                        "ms",
                    error);
            }
        }
        return true;
    }

    MoEOverlayMPIInferenceTransactionChannel::SendSlot *
    MoEOverlayMPIInferenceTransactionChannel::acquireSendSlot(
        std::string *error)
    {
        const auto find_available = [this]() -> SendSlot *
        {
            progressSendSlots();
            for (std::size_t offset = 0; offset < send_slots_.size(); ++offset)
            {
                const std::size_t index =
                    (next_send_slot_ + offset) % send_slots_.size();
                if (send_slots_[index].lifecycle == SlotLifecycle::Available)
                {
                    next_send_slot_ = (index + 1u) % send_slots_.size();
                    return &send_slots_[index];
                }
            }
            return nullptr;
        };

        if (auto *slot = find_available())
            return slot;

        // Only transport-owned sends can become reusable through MPI progress.
        // Execution slots require the caller's explicit join; spinning cannot
        // fix an undersized graph sequence and would hide an admission defect.
        if (std::none_of(send_slots_.begin(), send_slots_.end(),
                [](const SendSlot &slot) {
                    return slot.lifecycle == SlotLifecycle::Sending;
                }))
        {
            fail("ExpertOverlay control ring requires joining live graph completions before publishing more work", error);
            return nullptr;
        }

        const auto begin = std::chrono::steady_clock::now();
        const auto deadline =
            begin + std::chrono::milliseconds(
                        collective_timeout_policy::
                            kDefaultCollectiveTimeoutMs);
        while (std::chrono::steady_clock::now() < deadline)
        {
            if (auto *slot = find_available())
            {
                PerfStatsCollector::recordTimingNs(
                    "moe_overlay_transaction",
                    "control_send_ring_backpressure",
                    static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - begin)
                            .count()),
                    "inference",
                    "mpi",
                    {{"slots", std::to_string(send_slots_.size())}});
                return slot;
            }
        }
        fail(
            "ExpertOverlay transaction control ring timed out waiting for a reusable slot",
            error);
        return nullptr;
    }

    bool MoEOverlayMPIInferenceTransactionChannel::publish(
        const MoEOverlayInferenceTransactionTicket &ticket,
        std::string *error)
    {
        if (config_.mpi_ctx->rank() != config_.source_world_rank)
        {
            return fail(
                "Only the continuation authority may publish an ExpertOverlay transaction ticket",
                error);
        }
        if (!ticket.valid() ||
            ticket.source_world_rank != config_.source_world_rank ||
            ticket.target_world_rank != config_.target_world_rank)
        {
            return fail(
                "ExpertOverlay transaction ticket does not match its control lane",
                error);
        }

        SendSlot *slot = acquireSendSlot(error);
        if (!slot)
            return false;
        slot->ticket = ticket;
        try
        {
            if (ticket.action == MoEOverlayInferenceTransactionAction::Execute)
            {
                // Post before dispatch: the peer may finish immediately, and the
                // fixed receipt buffer must outlive the entire graph transaction.
                slot->lifecycle = SlotLifecycle::AwaitingGraphCompletion;
                slot->completion_ticket = {};
                slot->completion_request = config_.mpi_ctx->irecv(
                    &slot->completion_ticket, sizeof(slot->completion_ticket),
                    MPI_BYTE, config_.target_world_rank,
                    kInferenceTransactionCompletionTag);
            }
            else
            {
                slot->lifecycle = SlotLifecycle::Sending;
            }
            slot->request = config_.mpi_ctx->isend(
                &slot->ticket,
                sizeof(slot->ticket),
                MPI_BYTE,
                config_.target_world_rank,
                kInferenceTransactionTicketTag);
            recordTicket(ticket, "publisher", "submitted");
            return true;
        }
        catch (const std::exception &exception)
        {
            // Never recycle storage that MPI may still reference after failure.
            slot->lifecycle = SlotLifecycle::Failed;
            return fail(
                std::string("ExpertOverlay transaction ticket send failed: ") +
                    exception.what(),
                error);
        }
    }

    bool MoEOverlayMPIInferenceTransactionChannel::awaitCompletion(
        const MoEOverlayInferenceTransactionTicket &ticket, std::string *error)
    {
        const auto begin = std::chrono::steady_clock::now();
        const auto deadline = begin + std::chrono::milliseconds(
            collective_timeout_policy::effectiveCollectTimeoutMs(0));
        AdaptivePollBackoff poll_backoff;
        while (true)
        {
            const auto progress = tryAwaitCompletion(ticket, error);
            if (progress == MoEOverlayInferenceCompletionFenceProgress::Failed) return false;
            if (progress == MoEOverlayInferenceCompletionFenceProgress::Ready)
            {
                recordTicketTiming(ticket, "graph_completion_wait", "publisher", begin,
                    std::chrono::steady_clock::now());
                return true;
            }
            if (std::chrono::steady_clock::now() >= deadline)
                return fail("Timed out awaiting exact follower graph completion", error);
            poll_backoff.pause();
        }
    }

    MoEOverlayInferenceCompletionFenceProgress
    MoEOverlayMPIInferenceTransactionChannel::tryAwaitCompletion(
        const MoEOverlayInferenceTransactionTicket &ticket, std::string *error)
    {
        using Progress = MoEOverlayInferenceCompletionFenceProgress;
        const auto found = std::find_if(send_slots_.begin(), send_slots_.end(),
            [&](const SendSlot &slot) { return slot.lifecycle == SlotLifecycle::AwaitingGraphCompletion && slot.ticket == ticket; });
        if (localWorldRank() != sourceWorldRank() || found == send_slots_.end())
        {
            fail("Asynchronous completion has no matching live source ticket", error);
            return Progress::Failed;
        }
        auto &slot = *found;
        try
        {
            if (slot.completion_request != MPI_REQUEST_NULL)
            {
                MPI_Status status{};
                if (!config_.mpi_ctx->test(&slot.completion_request, &status)) return Progress::Pending;
                if (config_.mpi_ctx->getCount(status, MPI_BYTE) != static_cast<int>(sizeof(slot.completion_ticket)) ||
                    slot.completion_ticket != slot.ticket)
                {
                    slot.lifecycle = SlotLifecycle::Failed;
                    fail("Asynchronous completion failed exact ticket authentication", error);
                    return Progress::Failed;
                }
            }
            if (slot.request != MPI_REQUEST_NULL && !config_.mpi_ctx->test(&slot.request)) return Progress::Pending;
            slot.lifecycle = SlotLifecycle::Available;
            recordGraphCompletion(ticket, "source");
            return Progress::Ready;
        }
        catch (const std::exception &exception)
        {
            slot.lifecycle = SlotLifecycle::Failed;
            fail(exception.what(), error);
            return Progress::Failed;
        }
    }

    bool MoEOverlayMPIInferenceTransactionChannel::publishCompletion(
        const MoEOverlayInferenceTransactionTicket &ticket,
        std::string *error)
    {
        if (localWorldRank() != targetWorldRank() ||
            std::find(executing_tickets_.begin(), executing_tickets_.end(), ticket) == executing_tickets_.end())
        {
            return fail("ExpertOverlay completion must name the follower's exact executing ticket", error);
        }
        SendSlot *slot = acquireSendSlot(error);
        if (!slot)
            return false;
        slot->ticket = ticket;
        slot->lifecycle = SlotLifecycle::Sending;
        try
        {
            // One fixed receipt per complete graph, never a per-layer barrier.
            slot->request = config_.mpi_ctx->isend(
                &slot->ticket, sizeof(slot->ticket), MPI_BYTE,
                sourceWorldRank(), kInferenceTransactionCompletionTag);
            executing_tickets_.erase(std::find(executing_tickets_.begin(), executing_tickets_.end(), ticket));
            recordGraphCompletion(ticket, "target");
            return true;
        }
        catch (const std::exception &exception)
        {
            slot->lifecycle = SlotLifecycle::Failed;
            receive_lifecycle_ = ReceiveLifecycle::Failed;
            return fail(std::string("ExpertOverlay completion publication failed: ") +
                        exception.what(), error);
        }
    }

    MoEOverlayInferenceTransactionReceiveResult
    MoEOverlayMPIInferenceTransactionChannel::tryReceive()
    {
        MoEOverlayInferenceTransactionReceiveResult result;
        if (localWorldRank() != targetWorldRank() || receive_lifecycle_ == ReceiveLifecycle::Failed)
        {
            result.error = "Invalid asynchronous follower receive lifecycle";
            return result;
        }
        try
        {
            if (receive_lifecycle_ == ReceiveLifecycle::Idle)
            {
                if (executing_tickets_.size() == config_.send_slot_count) return result;
                receive_ticket_ = {};
                receive_request_ = config_.mpi_ctx->irecv(&receive_ticket_, sizeof(receive_ticket_),
                    MPI_BYTE, sourceWorldRank(), kInferenceTransactionTicketTag);
                receive_lifecycle_ = ReceiveLifecycle::Receiving;
            }
            MPI_Status status{};
            if (!config_.mpi_ctx->test(&receive_request_, &status)) return result;
            if (config_.mpi_ctx->getCount(status, MPI_BYTE) != static_cast<int>(sizeof(receive_ticket_)) ||
                !receive_ticket_.valid() || receive_ticket_.source_world_rank != sourceWorldRank() ||
                receive_ticket_.target_world_rank != targetWorldRank())
            {
                receive_lifecycle_ = ReceiveLifecycle::Failed;
                result.error = "Asynchronous ticket receive failed fixed-size lane authentication";
                return result;
            }
            receive_lifecycle_ = ReceiveLifecycle::Idle;
            result.ok = true;
            result.ticket = receive_ticket_;
            if (result.ticket.action == MoEOverlayInferenceTransactionAction::Execute)
                executing_tickets_.push_back(result.ticket);
            recordTicket(result.ticket, "follower", "received");
        }
        catch (const std::exception &exception)
        {
            receive_lifecycle_ = ReceiveLifecycle::Failed;
            result.error = exception.what();
        }
        return result;
    }

    MoEOverlayInferenceTransactionReceiveResult
    MoEOverlayMPIInferenceTransactionChannel::receive()
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
            collective_timeout_policy::effectiveCollectTimeoutMs(0));
        AdaptivePollBackoff poll_backoff;
        while (true)
        {
            auto result = tryReceive();
            if (result.ok || !result.error.empty()) return result;
            if (std::chrono::steady_clock::now() >= deadline)
            {
                result.error = "Timed out receiving an inference transaction ticket";
                return result;
            }
            poll_backoff.pause();
        }
    }

    std::size_t MoEOverlayMPIInferenceTransactionChannel::
        inFlightSendCount() const noexcept
    {
        try
        {
            progressSendSlots();
        }
        catch (...)
        {
            return send_slots_.size();
        }
        std::size_t count = 0;
        for (const auto &slot : send_slots_)
            count += slot.lifecycle != SlotLifecycle::Available ? 1u : 0u;
        return count;
    }

    int MoEOverlayMPIInferenceTransactionChannel::localWorldRank() const noexcept
    {
        return config_.mpi_ctx ? config_.mpi_ctx->rank() : -1;
    }

    void MoEOverlayMPIInferenceTransactionChannel::drainNoexcept() noexcept
    {
        if (!config_.mpi_ctx)
            return;
        try
        {
            if (receive_lifecycle_ != ReceiveLifecycle::Idle || !executing_tickets_.empty())
            {
                LOG_ERROR("ExpertOverlay control channel destroyed with an unretired follower graph or receive");
                std::terminate();
            }
            for (auto &slot : send_slots_)
            {
                if (slot.lifecycle == SlotLifecycle::Available)
                    continue;
                if (slot.lifecycle != SlotLifecycle::Sending)
                {
                    LOG_ERROR("ExpertOverlay control channel destroyed with an unjoined graph completion");
                    std::terminate();
                }
                std::string error;
                if (!progressRequestToCompletion(
                        &slot.request,
                        nullptr,
                        "ExpertOverlay transaction ticket teardown",
                        &error))
                {
                    LOG_ERROR(error);
                    std::terminate();
                }
                slot.request = MPI_REQUEST_NULL;
                slot.lifecycle = SlotLifecycle::Available;
            }
        }
        catch (const std::exception &exception)
        {
            LOG_ERROR(
                "ExpertOverlay transaction ticket teardown failed: "
                << exception.what());
            std::terminate();
        }
    }

    MoEOverlayInferenceTransactionPublisher::
        MoEOverlayInferenceTransactionPublisher(Config config)
        : channel_(std::move(config.channel)),
          protocol_(std::move(config.protocol))
    {
        validateConstruction();
    }

    void MoEOverlayInferenceTransactionPublisher::
        validateConstruction() const
    {
        if (!channel_)
        {
            throw std::invalid_argument(
                "ExpertOverlay transaction publisher requires a control channel");
        }
        const auto &topology = protocol_.topologyIdentity();
        if (channel_->localWorldRank() != channel_->sourceWorldRank() ||
            topology.source_world_rank != channel_->sourceWorldRank() ||
            topology.target_world_rank != channel_->targetWorldRank())
        {
            throw std::invalid_argument(
                "ExpertOverlay transaction publisher channel and protocol topology must name this source rank");
        }
    }

    bool MoEOverlayInferenceTransactionPublisher::beginCommand(
        const MoEOverlayInferenceCommandIdentity &command,
        std::string *error)
    {
        if (!protocol_.beginCommand(command, error))
            return false;
        active_command_ = command;
        return true;
    }

    MoEOverlayPublishedInferenceTransaction
    MoEOverlayInferenceTransactionPublisher::publish(
        const MoEOverlayInferenceExecutionDescriptor &descriptor)
    {
        MoEOverlayPublishedInferenceTransaction result;
        if (protocol_.state() != MoEOverlayInferenceProtocolState::Active ||
            !active_command_.valid())
        {
            result.error =
                "ExpertOverlay transaction publisher has no active command";
            return result;
        }

        try
        {
            result.ticket = makeMoEOverlayInferenceExecutionTicket(
                protocol_.topologyIdentity(),
                active_command_,
                protocol_.nextTransactionOrdinal(),
                descriptor.logical_step_id,
                descriptor.placement_epoch,
                descriptor.graph_role,
                descriptor.request_count,
                descriptor.logical_rows_per_request,
                descriptor.physical_rows_per_request,
                descriptor.draft_depth,
                descriptor.sidecar_depth,
                descriptor.prefill_schedule_workload,
                descriptor.retired_decode_progress_tokens);
        }
        catch (const std::exception &exception)
        {
            result.error = exception.what();
            return result;
        }

        const MoEOverlayInferenceAdmission admission =
            protocol_.accept(result.ticket);
        if (!admission.accepted())
        {
            result.error = admission.error.empty()
                               ? "ExpertOverlay source protocol rejected its next execution ticket"
                               : admission.error;
            return result;
        }
        result.slot_index = admission.slot_index;
        if (!protocol_.markSubmitted(
                result.slot_index, result.ticket, &result.error))
        {
            return result;
        }
        if (!channel_->publish(result.ticket, &result.error))
        {
            return result;
        }
        result.ok = true;
        recordTicket(result.ticket, "publisher_authority", "graph_admitted");
        return result;
    }

    bool MoEOverlayInferenceTransactionPublisher::retire(
        const MoEOverlayPublishedInferenceTransaction &transaction,
        std::string *error)
    {
        if (!transaction.ok ||
            transaction.slot_index ==
                MoEOverlayInferenceAdmission::kNoSlot)
        {
            return fail(
                "ExpertOverlay transaction publisher cannot retire an unpublished handle",
                error);
        }
        if (!channel_->awaitCompletion(transaction.ticket, error) ||
            !protocol_.markReturnReady(
                transaction.slot_index, transaction.ticket, error) ||
            !protocol_.retire(
                transaction.slot_index, transaction.ticket, error))
        {
            return false;
        }
        recordTicket(
            transaction.ticket,
            "publisher_authority",
            "data_return_retired");
        return true;
    }

    MoEOverlayInferenceCompletionFenceProgress MoEOverlayInferenceTransactionPublisher::tryRetire(
        const MoEOverlayPublishedInferenceTransaction &transaction, std::string *error)
    {
        using Progress = MoEOverlayInferenceCompletionFenceProgress;
        if (!transaction.ok || transaction.slot_index == MoEOverlayInferenceAdmission::kNoSlot)
        {
            fail("Cannot poll an unpublished transaction", error);
            return Progress::Failed;
        }
        const auto progress = channel_->tryAwaitCompletion(transaction.ticket, error);
        if (progress != Progress::Ready) return progress;
        if (!protocol_.markReturnReady(transaction.slot_index, transaction.ticket, error) ||
            !protocol_.retire(transaction.slot_index, transaction.ticket, error)) return Progress::Failed;
        return Progress::Ready;
    }

    bool MoEOverlayInferenceTransactionPublisher::publishTerminal(
        MoEOverlayInferenceTransactionAction action,
        std::uint64_t placement_epoch,
        std::uint64_t retired_decode_progress_tokens,
        int error_code,
        std::string *error)
    {
        if (protocol_.state() != MoEOverlayInferenceProtocolState::Active ||
            !active_command_.valid())
        {
            return fail(
                "ExpertOverlay transaction publisher has no active command to close",
                error);
        }

        MoEOverlayInferenceTransactionTicket ticket;
        try
        {
            ticket = makeMoEOverlayInferenceTerminalTicket(
                protocol_.topologyIdentity(),
                active_command_,
                protocol_.nextTransactionOrdinal(),
                placement_epoch,
                action,
                error_code,
                retired_decode_progress_tokens);
        }
        catch (const std::exception &exception)
        {
            return fail(exception.what(), error);
        }

        const MoEOverlayInferenceAdmission admission =
            protocol_.accept(ticket);
        const bool expected_terminal =
            (action == MoEOverlayInferenceTransactionAction::Complete &&
             admission.status ==
                 MoEOverlayInferenceAdmissionStatus::Complete) ||
            (action == MoEOverlayInferenceTransactionAction::Abort &&
             admission.status ==
                 MoEOverlayInferenceAdmissionStatus::Aborted);
        if (!expected_terminal)
        {
            return fail(
                admission.error.empty()
                    ? "ExpertOverlay source protocol rejected its terminal ticket"
                    : admission.error,
                error);
        }
        if (!channel_->publish(ticket, error))
            return false;
        recordTicket(ticket, "publisher_authority", "command_terminal");
        return true;
    }

    bool MoEOverlayInferenceTransactionPublisher::complete(
        std::uint64_t placement_epoch,
        std::uint64_t retired_decode_progress_tokens,
        std::string *error)
    {
        return publishTerminal(
            MoEOverlayInferenceTransactionAction::Complete,
            placement_epoch,
            retired_decode_progress_tokens,
            /*error_code=*/0,
            error);
    }

    bool MoEOverlayInferenceTransactionPublisher::abort(
        std::uint64_t placement_epoch,
        int error_code,
        std::string *error)
    {
        return publishTerminal(
            MoEOverlayInferenceTransactionAction::Abort,
            placement_epoch,
            /*retired_decode_progress_tokens=*/0u,
            error_code,
            error);
    }

    MoEOverlayInferenceTransactionCoordinator::
        MoEOverlayInferenceTransactionCoordinator(Config config)
        : config_(std::move(config))
    {
        if (config_.publishers.empty() || !config_.graph_plan.valid() ||
            config_.continuation_participant_count <= 0 ||
            config_.ticket_authority_participant_index < 0 ||
            config_.ticket_authority_participant_index >=
                config_.continuation_participant_count ||
            config_.participant_completion_boundaries.size() !=
                static_cast<std::size_t>(
                    config_.continuation_participant_count) ||
            std::any_of(
                config_.participant_completion_boundaries.begin(),
                config_.participant_completion_boundaries.end(),
                [](MoEOverlayInferenceCompletionBoundaryKind boundary)
                {
                    return boundary ==
                           MoEOverlayInferenceCompletionBoundaryKind::Unspecified;
                }) ||
            config_.max_transactions_per_command == 0 ||
            config_.max_mtp_draft_depth < 0)
        {
            throw std::invalid_argument(
                "ExpertOverlay transaction coordinator requires publishers, one sealed global graph plan, continuation participants, one in-range ticket authority, and fixed command capacity");
        }

        int source_rank = -1;
        std::vector<int> target_ranks;
        target_ranks.reserve(config_.publishers.size());
        for (const auto &publisher : config_.publishers)
        {
            if (!publisher || !publisher->topologyIdentity().valid())
            {
                throw std::invalid_argument(
                    "ExpertOverlay transaction coordinator received an invalid publisher topology");
            }
            const auto &topology = publisher->topologyIdentity();
            if (source_rank < 0)
                source_rank = topology.source_world_rank;
            if (topology.source_world_rank != source_rank ||
                std::find(
                    target_ranks.begin(), target_ranks.end(),
                    topology.target_world_rank) != target_ranks.end())
            {
                throw std::invalid_argument(
                    "ExpertOverlay transaction coordinator publishers must share one source and have unique targets");
            }
            target_ranks.push_back(topology.target_world_rank);
        }

        const auto *const continuation_segment =
            config_.graph_plan.segmentForWorldRank(
                source_rank, MoEOverlayInferenceCoordinatorSegmentRole::Continuation);
        if (!continuation_segment ||
            continuation_segment->role !=
                MoEOverlayInferenceCoordinatorSegmentRole::Continuation ||
            continuation_segment->local_participant_count !=
                static_cast<std::size_t>(
                    config_.continuation_participant_count) ||
            config_.graph_plan.graphFamilyGeneration() !=
                config_.publishers.front()
                    ->topologyIdentity()
                    .workspace_generation ||
            config_.graph_plan.followerSegmentCount() !=
                config_.publishers.size() ||
            config_.graph_plan.segmentCount() !=
                config_.publishers.size() + 1u)
        {
            throw std::invalid_argument(
                "ExpertOverlay transaction coordinator graph plan disagrees with its continuation rank, participant count, graph generation, or follower cardinality");
        }
        for (const auto &publisher : config_.publishers)
        {
            const auto &topology = publisher->topologyIdentity();
            const auto *const follower_segment =
                config_.graph_plan.segmentForWorldRank(
                    topology.target_world_rank, MoEOverlayInferenceCoordinatorSegmentRole::ExpertFollower);
            if (!follower_segment ||
                follower_segment->role !=
                    MoEOverlayInferenceCoordinatorSegmentRole::
                        ExpertFollower ||
                topology.workspace_generation !=
                    config_.graph_plan.graphFamilyGeneration())
            {
                throw std::invalid_argument(
                    "ExpertOverlay transaction coordinator publisher is absent from the sealed global graph plan");
            }
        }

        graph_group_slots_.resize(
            config_.max_transactions_per_command);
        for (auto &transaction : graph_group_slots_)
        {
            transaction.target_transactions.resize(
                config_.publishers.size());
            transaction.entered_participants.resize(
                static_cast<std::size_t>(
                    config_.continuation_participant_count));
            transaction.terminal_participants.resize(
                static_cast<std::size_t>(
                    config_.continuation_participant_count));
            transaction.participant_completion_events.resize(
                static_cast<std::size_t>(
                    config_.continuation_participant_count));
            transaction.participant_completion_recorded.resize(
                static_cast<std::size_t>(
                    config_.continuation_participant_count));
        }
        prefill_completion_fence_set_ =
            std::make_shared<CompletionFenceSet>(
                static_cast<std::size_t>(
                    config_.continuation_participant_count));

        /* These records mirror the immutable plan constructed only after the
         * synchronized serving-family phase. PerfStats is not consulted by
         * admission or replay; it merely exposes that production authority to
         * integration certification and operational diagnostics. */
        const PerfStatsCollector::Tags plan_tags{
            {"authority", "typed_overlay_transaction_plan"},
            {"continuation_rank", std::to_string(source_rank)},
            {"eager_host_segments",
             std::to_string(config_.graph_plan.eagerHostSegmentCount())},
            {"follower_segments",
             std::to_string(config_.graph_plan.followerSegmentCount())},
            {"graph_family_generation",
             std::to_string(config_.graph_plan.graphFamilyGeneration())},
            {"native_participants",
             std::to_string(config_.graph_plan.nativeParticipantCount())},
            {"native_segments",
             std::to_string(config_.graph_plan.nativeSegmentCount())},
            {"scope", "cross_rank_expert_overlay"},
        };
        PerfStatsCollector::addCounter(
            "forward_graph",
            "segmented_plan_segments",
            static_cast<double>(config_.graph_plan.segmentCount()),
            "setup",
            "continuation_rank",
            plan_tags);
        if (config_.graph_plan.nativeSegmentCount() != 0u)
        {
            PerfStatsCollector::addCounter(
                "forward_graph",
                "segmented_graph_capture_segments",
                static_cast<double>(
                    config_.graph_plan.nativeSegmentCount()),
                "setup",
                "continuation_rank",
                plan_tags);
        }
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        bindPrefillInterferenceProbe(
            std::shared_ptr<MoEOverlayInferenceInterferenceProbe> probe,
            std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (error)
            error->clear();
        if (!probe)
        {
            return fail(
                "ExpertOverlay prefill calibration requires a non-null probe",
                error);
        }
        if (state_ != MoEOverlayInferenceProtocolState::Idle ||
            execution_sequence_.graphInFlight())
        {
            return fail(
                "ExpertOverlay prefill calibration probe must bind before command admission",
                error);
        }
        if (prefill_interference_probe_ &&
            prefill_interference_probe_ != probe)
        {
            return fail(
                "ExpertOverlay transaction coordinator cannot replace its prefill calibration probe",
                error);
        }
        prefill_interference_probe_ = std::move(probe);
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        declarePrefillInterferenceSchedule(
            MoEOverlayInferenceWorkloadIdentity workload,
            std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (error)
            error->clear();
        if (!workload.valid() ||
            workload.source != ExpertHistogramSource::PrefillChunk ||
            workload.speculative_depth != 0)
        {
            return failLocked(
                "ExpertOverlay aggregate prefill declaration requires one valid non-speculative prefill workload",
                error);
        }
        if (state_ != MoEOverlayInferenceProtocolState::Active ||
            execution_sequence_.graphInFlight())
        {
            return failLocked(
                "ExpertOverlay aggregate prefill declaration requires an active command between graph groups",
                error);
        }

        const std::size_t completed_transactions =
            total_transaction_count_ + transaction_count_;
        if (declared_prefill_schedule_)
        {
            if (completed_transactions <
                    declared_prefill_schedule_end_ordinal_ ||
                (declared_prefill_probe_ticket_.valid() &&
                 !declared_prefill_probe_released_))
            {
                return failLocked(
                    "ExpertOverlay cannot replace an incomplete aggregate prefill calibration schedule",
                    error);
            }
            if (declared_prefill_probe_ticket_.valid() &&
                !declared_prefill_terminal_published_)
            {
                return failLocked(
                    "ExpertOverlay completed an aggregate prefill schedule without publishing its exact terminal fence",
                    error);
            }
        }

        const auto schedule_transactions = static_cast<std::size_t>(
            workload.transaction_count);
        if (schedule_transactions == 0 ||
            completed_transactions >
                std::numeric_limits<std::size_t>::max() -
                    schedule_transactions)
        {
            return failLocked(
                "ExpertOverlay aggregate prefill transaction cardinality overflowed",
                error);
        }

        declared_prefill_schedule_ = workload;
        declared_prefill_schedule_begin_ordinal_ =
            completed_transactions + 1u;
        declared_prefill_schedule_end_ordinal_ =
            completed_transactions + schedule_transactions;
        declared_prefill_probe_ticket_ =
            prefill_interference_probe_
                ? prefill_interference_probe_->beginSample(workload)
                : MoEOverlayInterferenceProbeTicket{};
        declared_prefill_probe_released_ =
            !declared_prefill_probe_ticket_.valid();
        declared_prefill_terminal_published_ = false;

        PerfStatsCollector::addCounterWithSequence(
            "moe_overlay_residency",
            "aggregate_prefill_calibration_schedules",
            1.0,
            {static_cast<std::uint64_t>(workload.real_rows),
             static_cast<std::uint64_t>(workload.execution_rows),
             static_cast<std::uint64_t>(workload.transaction_count)},
            "prefill",
            "continuation_rank",
            {{"probe_claimed",
              declared_prefill_probe_ticket_.valid() ? "true" : "false"}});
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::failLocked(
        std::string message,
        std::string *error)
    {
        if (failure_.empty())
            failure_ = std::move(message);
        state_ = MoEOverlayInferenceProtocolState::Failed;
        execution_sequence_.state = ExecutionSequenceState::Failed;
        graph_group_completion_cv_.notify_all();
        if (error)
            *error = failure_;
        return false;
    }

    bool MoEOverlayInferenceTransactionCoordinator::allParticipantsMarked(
        const std::vector<std::uint8_t> &marks) const
    {
        return std::all_of(
            marks.begin(), marks.end(),
            [](std::uint8_t marked) { return marked != 0; });
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        tryPublishPrefillInterferenceCompletionLocked(
            GraphGroupSlot &transaction,
            std::string *error)
    {
        if (!transaction.interference_ticket.valid() ||
            transaction.interference_completion_published ||
            !allParticipantsMarked(
                transaction.participant_completion_recorded))
        {
            return true;
        }
        if (!prefill_interference_probe_ ||
            !prefill_completion_fence_set_)
        {
            return failLocked(
                "ExpertOverlay prefill completion lost its setup-owned probe or aggregate fence",
                error);
        }

        bool has_device_event = false;
        for (std::size_t participant = 0;
             participant <
             config_.participant_completion_boundaries.size();
             ++participant)
        {
            const auto boundary =
                config_.participant_completion_boundaries[participant];
            const bool has_event = static_cast<bool>(
                transaction.participant_completion_events[participant]);
            if (boundary ==
                MoEOverlayInferenceCompletionBoundaryKind::DeviceEvent)
            {
                if (!has_event)
                {
                    return failLocked(
                        "ExpertOverlay GPU participant terminal mark has no recorded event",
                        error);
                }
                has_device_event = true;
            }
            else if (has_event)
            {
                return failLocked(
                    "ExpertOverlay CPU participant published a GPU completion event",
                    error);
            }
        }

        bool published = false;
        if (has_device_event)
        {
            std::string publication_error;
            published = prefill_completion_fence_set_->arm(
                            transaction.participant_completion_events,
                            &publication_error) &&
                        prefill_interference_probe_->deferSampleCompletion(
                            transaction.interference_ticket,
                            prefill_completion_fence_set_,
                            &publication_error);
            if (!published)
            {
                return failLocked(
                    publication_error.empty()
                        ? "ExpertOverlay could not publish its aggregate participant completion fence"
                        : std::move(publication_error),
                    error);
            }
        }
        else
        {
            published = prefill_interference_probe_->finishSample(
                transaction.interference_ticket);
            if (!published)
            {
                return failLocked(
                    "ExpertOverlay CPU participants could not publish their exact synchronous completion interval",
                    error);
            }
        }
        transaction.interference_completion_published = true;
        LOG_DEBUG(
            "[ExpertOverlay][Calibration] Published rank-wide prefill terminal sequence="
            << transaction.interference_ticket.calibration_sequence
            << " participants="
            << transaction.participant_completion_recorded.size()
            << " device_events=" << (has_device_event ? "true" : "false")
            << " logical_step=" << transaction.descriptor.logical_step_id);
        return true;
    }

    MoEOverlayInferencePlacementScopeObservation
    MoEOverlayInferenceTransactionCoordinator::withMoEOverlayInferencePlacementScope(
        const std::function<void()> &body)
    {
        if (!body || !config_.residency_authority)
            throw std::logic_error("Finite placement scope requires its original host authority and body");
        const auto require_idle = [&] {
            if (placement_scope_parent_ || execution_sequence_.active() || transaction_count_ != 0 ||
                (state_ != MoEOverlayInferenceProtocolState::Idle &&
                 state_ != MoEOverlayInferenceProtocolState::Complete))
                throw std::logic_error("Finite placement scope cannot overlap a scope or unretired command");
        };
        { std::lock_guard lock(mutex_); require_idle(); }
        // Normal admission may wait behind an existing publisher. No parent or
        // coordinator lock is held while that original boundary makes progress.
        auto parent = config_.residency_authority->tryAcquireGraphSequenceSnapshot();
        if (!parent || !*parent)
            throw std::logic_error("Finite placement scope could not retain its original current epoch");
        MoEOverlayInferencePlacementScopeObservation observation;
        {
            std::lock_guard lock(mutex_);
            require_idle();
            observation = {parent->epoch(), next_sequence_id_, 0};
            placement_scope_parent_ = std::move(parent);
        }
        try
        {
            body();
            std::lock_guard lock(mutex_);
            if (state_ != MoEOverlayInferenceProtocolState::Complete ||
                execution_sequence_.active() || transaction_count_ != 0 ||
                next_sequence_id_ <= observation.first_sequence_id)
                throw std::logic_error("Finite placement scope lacks complete original descendant terminals");
            observation.next_sequence_id = next_sequence_id_;
            placement_scope_parent_.reset();
            return observation;
        }
        catch (...)
        {
            const auto original = std::current_exception();
            bool terminal = false;
            {
                std::lock_guard lock(mutex_);
                terminal = !execution_sequence_.active() && transaction_count_ == 0 &&
                    (state_ == MoEOverlayInferenceProtocolState::Idle ||
                     state_ == MoEOverlayInferenceProtocolState::Complete);
                if (terminal)
                    placement_scope_parent_.reset();
            }
            if (terminal)
                std::rethrow_exception(original);
            // Existing MPI abort submission alone is not a peer native-drain
            // receipt. Never release this parent or report a reusable scope on
            // that basis. Attempt original failure fan-out, preserve the first
            // exception in the fatal diagnostic, and retain ownership to exit.
            std::string abort_error;
            (void)abortCommand(observation.placement_epoch, 1, &abort_error);
            try { std::rethrow_exception(original); }
            catch (const std::exception &error) {
                std::fprintf(stderr, "[FATAL] Finite placement scope has unproven descendant retirement: %s; abort=%s\n",
                             error.what(), abort_error.c_str());
            }
            catch (...) {
                std::fprintf(stderr, "[FATAL] Finite placement scope has unproven descendant retirement (non-standard exception); abort=%s\n",
                             abort_error.c_str());
            }
            std::fflush(stderr);
            std::terminate();
        }
    }

    bool MoEOverlayInferenceTransactionCoordinator::beginCommand(
        const MoEOverlayInferenceCommandIdentity &command,
        std::string *error)
    {
        std::lock_guard lock(mutex_);
        return beginCommandLocked(command, error);
    }

    bool MoEOverlayInferenceTransactionCoordinator::beginRootCommand(
        int world_rank, const MoEOverlayInferenceCommandIdentity &command, std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (world_rank != config_.graph_plan.continuationWorldRank() || !command.valid() ||
            (active_command_.valid() &&
             (command.request_generation < active_command_.request_generation ||
              (command.request_generation == active_command_.request_generation &&
               command.command_id <= active_command_.command_id))))
        {
            if (error) *error = "ExpertOverlay root command changed its original continuation rank or request/command generation";
            return false;
        }
        return beginCommandLocked(command, error);
    }

    bool MoEOverlayInferenceTransactionCoordinator::beginCommandLocked(
        const MoEOverlayInferenceCommandIdentity &command, std::string *error)
    {
        if (error)
            error->clear();
        if (!command.valid())
            return failLocked(
                "ExpertOverlay coordinator received an invalid command identity",
                error);
        if (state_ == MoEOverlayInferenceProtocolState::Active)
        {
            return failLocked(
                "ExpertOverlay coordinator cannot overlap outer commands",
                error);
        }
        if (state_ == MoEOverlayInferenceProtocolState::Failed)
        {
            if (error)
                *error = failure_;
            return false;
        }

        resetGraphSequenceLocked();
        active_command_ = command;
        total_transaction_count_ = 0;
        graph_sequence_count_ = 0;
        last_hosted_sequence_transition_id_ = 0;
        last_hosted_sequence_transition_.reset();
        last_hosted_sequence_committed_output_tokens_ = 0u;
        current_placement_epoch_ = command.initial_placement_epoch;
        failure_.clear();

        std::size_t begun = 0;
        for (; begun < config_.publishers.size(); ++begun)
        {
            std::string publisher_error;
            if (!config_.publishers[begun]->beginCommand(
                    command, &publisher_error))
            {
                for (std::size_t index = 0; index < begun; ++index)
                {
                    std::string ignored;
                    (void)config_.publishers[index]->abort(
                        command.initial_placement_epoch,
                        /*error_code=*/1,
                        &ignored);
                }
                return failLocked(
                    publisher_error.empty()
                        ? "ExpertOverlay target publisher rejected command admission"
                        : publisher_error,
                    error);
            }
        }
        state_ = MoEOverlayInferenceProtocolState::Active;
        PerfStatsCollector::addCounterWithSequence(
            "moe_overlay_transaction",
            "coordinator_commands",
            1.0,
            {command.command_id, command.request_generation},
            "inference",
            "continuation_rank",
            {{"action", "begin"},
             {"participants",
              std::to_string(config_.continuation_participant_count)},
             {"ticket_authority_participant",
              std::to_string(
                  config_.ticket_authority_participant_index)},
             {"targets", std::to_string(config_.publishers.size())}});
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::beginGraphSequence(
        int draft_depth,
        std::string *error)
    {
        std::lock_guard lock(mutex_);
        return beginGraphSequenceLocked(draft_depth, error);
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        beginRestoredPrefixDecodeSequence(std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (error)
            error->clear();
        if (state_ != MoEOverlayInferenceProtocolState::Active)
            return failLocked(
                "ExpertOverlay restored-prefix decode requires an active command",
                error);

        if (execution_sequence_.active())
        {
            const bool completed_prefill =
                execution_sequence_.state == ExecutionSequenceState::Open &&
                execution_sequence_.draft_depth == 0 &&
                execution_sequence_.next_graph_ordinal == 1 &&
                transaction_count_ == 1 &&
                graph_group_slots_.front().descriptor.graph_role ==
                    MoEOverlayInferenceGraphRole::MainPrefill;
            if (!completed_prefill)
                return failLocked(
                    "ExpertOverlay restored-prefix decode cannot replace a live, "
                    "incomplete or non-prefill graph sequence",
                    error);

            // The prefill chunk and its one-row suffix share one outer command.
            // Reuse the authenticated sparse-return retirement before replacing
            // its bounded slot; resetting bookkeeping alone would lose follower
            // completion and count the prefill progress incorrectly.
            if (!retireCompletedGraphSequenceLocked(error))
                return false;
        }
        // The calibration declaration describes only its finite MainPrefill
        // interval, not the whole outer command. Validate and close it here so
        // the suffix cannot be mistaken for a missing/extra prefill chunk at
        // command completion. A mere >= check would conceal oversubmission.
        if (!closeCompletedPrefillScheduleLocked(error))
            return false;
        return beginGraphSequenceLocked(/*draft_depth=*/0, error);
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        beginGraphSequenceLocked(
            int draft_depth,
            std::string *error,
            bool skip_neural_draft)
    {
        if (error)
            error->clear();
        if (state_ != MoEOverlayInferenceProtocolState::Active)
            return failLocked(
                "ExpertOverlay graph sequence requires an active command", error);
        if (execution_sequence_.active() || transaction_count_ != 0)
            return failLocked(
                "ExpertOverlay graph sequence cannot overlap live graph slots",
                error);
        if (draft_depth < 0 ||
            draft_depth > config_.max_mtp_draft_depth ||
            next_sequence_id_ == 0 ||
            next_sequence_id_ ==
                std::numeric_limits<std::uint64_t>::max())
        {
            return failLocked(
                "ExpertOverlay MTP depth or sequence identity exceeds the retained graph family",
                error);
        }

        std::optional<MoEOverlayResidencyAuthority::TicketLease>
            placement_epoch_lease;
        std::uint64_t placement_epoch = current_placement_epoch_;
        if (config_.residency_authority)
        {
            if (placement_scope_parent_)
                placement_epoch_lease = config_.residency_authority
                    ->borrowGraphSequenceSnapshot(*placement_scope_parent_);
            else
                placement_epoch_lease = config_.residency_authority
                    ->tryAcquireGraphSequenceSnapshot();
            if (!placement_epoch_lease || !*placement_epoch_lease ||
                placement_epoch_lease->epoch() == 0 ||
                placement_epoch_lease->epoch() < current_placement_epoch_)
            {
                return failLocked(
                    "ExpertOverlay graph sequence could not pin a monotonic host residency epoch",
                    error);
            }
            placement_epoch = placement_epoch_lease->epoch();
        }
        execution_sequence_.state = ExecutionSequenceState::Open;
        execution_sequence_.draft_depth = draft_depth;
        execution_sequence_.next_graph_ordinal = 0;
        execution_sequence_.mtp_draft_remote =
            !skip_neural_draft &&
            bound_mtp_draft_remote_participation_.value_or(true);
        execution_sequence_.placement_epoch = placement_epoch;
        execution_sequence_.sequence_id = next_sequence_id_++;
        execution_sequence_.placement_epoch_lease =
            std::move(placement_epoch_lease);
        current_placement_epoch_ = placement_epoch;
        ++graph_sequence_count_;
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        bindMTPDraftRemoteParticipation(bool required, std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (error)
            error->clear();
        if (state_ != MoEOverlayInferenceProtocolState::Idle ||
            execution_sequence_.active())
        {
            if (error)
            {
                *error =
                    "ExpertOverlay MTP draft remote participation is setup-only and cannot change once inference has begun";
            }
            return false;
        }
        if (bound_mtp_draft_remote_participation_.has_value() &&
            *bound_mtp_draft_remote_participation_ != required)
        {
            if (error)
            {
                *error =
                    "ExpertOverlay symmetric continuation participants disagreed on whether MTP draft sidecars require remote follower tickets";
            }
            return false;
        }
        bound_mtp_draft_remote_participation_ = required;
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        mtpDraftRequiresRemoteFollower() const noexcept
    {
        std::lock_guard lock(mutex_);
        return bound_mtp_draft_remote_participation_.value_or(true);
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        admitSerialPrefillGraph(
            int participant_index,
            std::string *error)
    {
        std::unique_lock lock(mutex_);
        if (error)
            error->clear();
        if (state_ != MoEOverlayInferenceProtocolState::Active)
        {
            return failLocked(
                "ExpertOverlay serial prefill requires an active command",
                error);
        }
        if (participant_index < 0 ||
            participant_index >= config_.continuation_participant_count)
        {
            return failLocked(
                "ExpertOverlay serial prefill received an out-of-range participant",
                error);
        }

        const std::size_t participant =
            static_cast<std::size_t>(participant_index);
        if (execution_sequence_.graphInFlight() &&
            transaction_count_ < graph_group_slots_.size() &&
            graph_group_slots_[transaction_count_]
                    .entered_participants[participant] != 0)
        {
            /*
             * GPU graph submission is asynchronous, so one LocalTP worker may
             * return from chunk N and request chunk N+1 while a sibling is
             * still submitting N.  It cannot join the active group twice or
             * reserve the next descriptor early.  Wait only for rank-local
             * host submission bookkeeping; the device streams continue
             * independently and preserve their already-enqueued graph order.
             */
            const auto timeout = std::chrono::milliseconds(
                collective_timeout_policy::kDefaultCollectiveTimeoutMs);
            const bool aligned = graph_group_completion_cv_.wait_for(
                lock,
                timeout,
                [&]
                {
                    return state_ !=
                               MoEOverlayInferenceProtocolState::Active ||
                           !execution_sequence_.graphInFlight() ||
                           (transaction_count_ < graph_group_slots_.size() &&
                            graph_group_slots_[transaction_count_]
                                    .entered_participants[participant] == 0);
                });
            if (!aligned)
            {
                return failLocked(
                    "ExpertOverlay serial prefill timed out waiting for "
                    "symmetric LocalTP chunk submission alignment",
                    error);
            }
            if (state_ != MoEOverlayInferenceProtocolState::Active)
            {
                if (error)
                {
                    *error = failure_.empty()
                                 ? "ExpertOverlay serial prefill alignment "
                                   "observed a terminal coordinator"
                                 : failure_;
                }
                return false;
            }
        }

        if (execution_sequence_.graphInFlight())
        {
            /*
             * LocalTP siblings call this independently before joining the same
             * graph group. Once the first participant has reserved the group,
             * every later participant must observe exactly a MainPrefill group.
             * Ticket publication remains deferred until the first exact launch
             * edge, and no sequence transition is needed until all siblings
             * finish.
             */
            if (transaction_count_ >= graph_group_slots_.size() ||
                !graph_group_slots_[transaction_count_].inFlight() ||
                graph_group_slots_[transaction_count_]
                        .descriptor.graph_role !=
                    MoEOverlayInferenceGraphRole::MainPrefill)
            {
                return failLocked(
                    "ExpertOverlay serial prefill attempted to join a non-prefill graph group",
                    error);
            }
            return true;
        }

        if (!execution_sequence_.active())
            return beginGraphSequenceLocked(/*draft_depth=*/0, error);

        if (execution_sequence_.draft_depth != 0)
        {
            return failLocked(
                "ExpertOverlay serial prefill cannot enter an MTP graph sequence",
                error);
        }
        if (transaction_count_ == 0)
        {
            /* Another symmetric participant opened this sequence first. */
            return true;
        }

        const bool complete_prefill_chunk =
            execution_sequence_.state == ExecutionSequenceState::Open &&
            execution_sequence_.next_graph_ordinal == 1 &&
            transaction_count_ == 1;
        if (!complete_prefill_chunk)
        {
            return failLocked(
                "ExpertOverlay serial prefill cannot advance an incomplete or non-prefill graph sequence",
                error);
        }

        /*
         * A bounded prefill schedule is an ordered series of complete serial
         * transactions under one outer MPI command. Retire the previous fixed
         * control slot before the first participant reserves the next chunk;
         * the follower and continuation endpoint streams preserve device-side
         * graph order independently of this CPU metadata transition.
         */
        if (!retireCompletedGraphSequenceLocked(error))
            return false;
        return beginGraphSequenceLocked(/*draft_depth=*/0, error);
    }

    MoEOverlayInferenceParticipantGraphBinding
    MoEOverlayInferenceTransactionCoordinator::beginParticipantGraph(
        MoEOverlayInferenceExecutionDescriptor descriptor,
        int participant_index)
    {
        std::unique_lock lock(mutex_);
        MoEOverlayInferenceParticipantGraphBinding result;
        result.participant_index = participant_index;
        if (state_ == MoEOverlayInferenceProtocolState::Idle ||
            state_ == MoEOverlayInferenceProtocolState::Complete)
        {
            result.ok = true;
            return result;
        }
        if (state_ == MoEOverlayInferenceProtocolState::Failed)
        {
            result.error = failure_.empty()
                               ? "ExpertOverlay coordinator is failed"
                               : failure_;
            return result;
        }
        if (!execution_sequence_.active())
        {
            failLocked(
                "ExpertOverlay graph entered before graph-sequence admission",
                &result.error);
            return result;
        }

        /*
         * The device generation ticket is the sole authority for committed
         * output.  Every symmetric participant descriptor is therefore
         * stamped here, under the coordinator lock, rather than trusting an
         * ordinary graph caller to mirror that device-owned frontier.  All
         * graph tickets in one retained sequence intentionally carry the same
         * value; the remote follower turns only strict advances into wakes.
         */
        descriptor.retired_decode_progress_tokens =
            last_hosted_sequence_committed_output_tokens_;
        if (participant_index < 0 ||
            participant_index >= config_.continuation_participant_count ||
            descriptor.graph_role == MoEOverlayInferenceGraphRole::None ||
            descriptor.placement_epoch == 0 ||
            descriptor.request_count <= 0 ||
            descriptor.logical_rows_per_request <= 0 ||
            descriptor.physical_rows_per_request <
                descriptor.logical_rows_per_request)
        {
            failLocked(
                "ExpertOverlay participant graph descriptor is invalid",
                &result.error);
            return result;
        }

        const std::size_t participant =
            static_cast<std::size_t>(participant_index);
        if (execution_sequence_.graphInFlight() &&
            transaction_count_ < graph_group_slots_.size() &&
            graph_group_slots_[transaction_count_]
                    .entered_participants[participant] != 0)
        {
            /*
             * Retained graph launch is asynchronous. A faster LocalTP worker
             * can therefore finish submitting graph N and request graph N+1
             * while a sibling is still publishing N's completion boundary.
             * Keep both workers alive and wait only on coordinator metadata;
             * already-enqueued device work remains fully asynchronous. This is
             * the same bounded heterogeneous-boundary admission used by serial
             * prefill, generalized to every sparse graph role.
             */
            const auto timeout = std::chrono::milliseconds(
                collective_timeout_policy::kDefaultCollectiveTimeoutMs);
            const bool aligned = graph_group_completion_cv_.wait_for(
                lock,
                timeout,
                [&]
                {
                    return state_ !=
                               MoEOverlayInferenceProtocolState::Active ||
                           !execution_sequence_.graphInFlight() ||
                           (transaction_count_ < graph_group_slots_.size() &&
                            graph_group_slots_[transaction_count_]
                                    .entered_participants[participant] == 0);
                });
            if (!aligned)
            {
                failLocked(
                    "ExpertOverlay participant timed out waiting for symmetric retained-graph submission alignment",
                    &result.error);
                return result;
            }
            if (state_ != MoEOverlayInferenceProtocolState::Active)
            {
                result.error = failure_.empty()
                                   ? "ExpertOverlay participant alignment observed a terminal coordinator"
                                   : failure_;
                return result;
            }
        }

        const bool joining_active_group =
            execution_sequence_.graphInFlight();
        if (!joining_active_group)
        {
            const int ordinal = execution_sequence_.next_graph_ordinal;
            const int expected_count =
                execution_sequence_.expectedGraphCount();
            const bool serial_role =
                descriptor.graph_role ==
                    MoEOverlayInferenceGraphRole::MainPrefill ||
                descriptor.graph_role ==
                    MoEOverlayInferenceGraphRole::MainDecode;
            const bool expected_role =
                execution_sequence_.draft_depth == 0
                    ? ordinal == 0 && serial_role
                    : !execution_sequence_.mtp_draft_remote
                          ? ordinal == 0 &&
                                descriptor.graph_role ==
                                    MoEOverlayInferenceGraphRole::
                                        MTPGroupedVerifier
                          : ordinal < execution_sequence_.draft_depth
                                ? descriptor.graph_role ==
                                      MoEOverlayInferenceGraphRole::MTPDraft
                                : ordinal == execution_sequence_.draft_depth &&
                                      descriptor.graph_role ==
                                          MoEOverlayInferenceGraphRole::
                                              MTPGroupedVerifier;
            if (ordinal < 0 || ordinal >= expected_count || !expected_role)
            {
                failLocked(
                    "ExpertOverlay graph role is out of order for its immutable execution-sequence plan",
                    &result.error);
                return result;
            }
        }

        switch (descriptor.graph_role)
        {
        case MoEOverlayInferenceGraphRole::MTPDraft:
        {
            const int group_sidecar_ordinal =
                joining_active_group &&
                        transaction_count_ < graph_group_slots_.size()
                    ? graph_group_slots_[transaction_count_]
                          .descriptor.sidecar_depth
                    : execution_sequence_.next_graph_ordinal;
            if (execution_sequence_.draft_depth <= 0 ||
                group_sidecar_ordinal < 0 ||
                group_sidecar_ordinal >= execution_sequence_.draft_depth)
            {
                failLocked(
                    "ExpertOverlay sidecar count exceeds the admitted MTP depth",
                    &result.error);
                return result;
            }
            descriptor.draft_depth = execution_sequence_.draft_depth;
            descriptor.sidecar_depth = group_sidecar_ordinal;
            break;
        }
        case MoEOverlayInferenceGraphRole::MTPGroupedVerifier:
            if (execution_sequence_.draft_depth <= 0 ||
                descriptor.draft_depth != execution_sequence_.draft_depth ||
                descriptor.sidecar_depth != -1)
            {
                failLocked(
                    "ExpertOverlay grouped verifier width disagrees with command admission",
                    &result.error);
                return result;
            }
            break;
        case MoEOverlayInferenceGraphRole::MainPrefill:
        case MoEOverlayInferenceGraphRole::MainDecode:
            if (execution_sequence_.draft_depth != 0 ||
                descriptor.draft_depth != -1 ||
                descriptor.sidecar_depth != -1)
            {
                failLocked(
                    "ExpertOverlay main graph cannot carry MTP sidecar geometry",
                    &result.error);
                return result;
            }
            break;
        case MoEOverlayInferenceGraphRole::MTPConditionSpeculativeContinuation:
        case MoEOverlayInferenceGraphRole::MTPConditionCommittedSerialToken:
            failLocked("Explicit pipeline conditions require their original pipeline publisher, not the sparse graph coordinator", &result.error);
            return result;
        case MoEOverlayInferenceGraphRole::None:
            break;
        }

        if (descriptor.prefill_schedule_workload.valid())
        {
            failLocked(
                "ExpertOverlay graph caller attempted to inject coordinator-owned aggregate prefill identity",
                &result.error);
            return result;
        }
        const std::size_t absolute_transaction_ordinal =
            total_transaction_count_ + transaction_count_ + 1u;
        const bool inside_declared_prefill_schedule =
            declared_prefill_schedule_ &&
            absolute_transaction_ordinal >=
                declared_prefill_schedule_begin_ordinal_ &&
            absolute_transaction_ordinal <=
                declared_prefill_schedule_end_ordinal_;
        if (inside_declared_prefill_schedule)
        {
            if (descriptor.graph_role !=
                MoEOverlayInferenceGraphRole::MainPrefill)
            {
                failLocked(
                    "ExpertOverlay aggregate prefill schedule encountered a non-prefill graph before its terminal ordinal",
                    &result.error);
                return result;
            }
            descriptor.prefill_schedule_workload =
                *declared_prefill_schedule_;
        }

        GraphGroupSlot *transaction = nullptr;
        if (joining_active_group)
        {
            if (transaction_count_ >= graph_group_slots_.size())
            {
                failLocked(
                    "ExpertOverlay active graph group exceeds fixed transaction storage",
                    &result.error);
                return result;
            }
            transaction = &graph_group_slots_[transaction_count_];
            descriptor.logical_step_id =
                transaction->descriptor.logical_step_id;
            if (!transaction->inFlight() ||
                transaction->descriptor != descriptor)
            {
                failLocked(
                    "ExpertOverlay LocalTP participants entered divergent graph descriptors",
                    &result.error);
                return result;
            }
        }
        else
        {
            if (transaction_count_ >= graph_group_slots_.size() ||
                next_logical_step_id_ == 0 ||
                next_logical_step_id_ ==
                    std::numeric_limits<std::uint64_t>::max())
            {
                failLocked(
                    "ExpertOverlay command exhausted fixed transaction or operation-id capacity",
                    &result.error);
                return result;
            }
            transaction = &graph_group_slots_[transaction_count_];
            descriptor.logical_step_id = next_logical_step_id_++;
            transaction->state = GraphGroupSlotState::Admitting;
            transaction->group_id = next_group_id_++;
            transaction->sequence_id = execution_sequence_.sequence_id;
            transaction->sequence_graph_ordinal =
                execution_sequence_.next_graph_ordinal;
            transaction->sequence_graph_count =
                execution_sequence_.expectedGraphCount();
            transaction->descriptor = descriptor;
            transaction->interference_ticket = {};
            transaction->interference_completion_published = false;
            std::fill(
                transaction->participant_completion_events.begin(),
                transaction->participant_completion_events.end(),
                nullptr);
            std::fill(
                transaction->participant_completion_recorded.begin(),
                transaction->participant_completion_recorded.end(),
                std::uint8_t{0});
            std::fill(
                transaction->entered_participants.begin(),
                transaction->entered_participants.end(), std::uint8_t{0});
            std::fill(
                transaction->terminal_participants.begin(),
                transaction->terminal_participants.end(), std::uint8_t{0});

            execution_sequence_.state =
                ExecutionSequenceState::GraphInFlight;
            if (execution_sequence_.placement_epoch == 0)
            {
                execution_sequence_.placement_epoch =
                    descriptor.placement_epoch;
            }
            else if (execution_sequence_.placement_epoch !=
                     descriptor.placement_epoch)
            {
                failLocked(
                    "ExpertOverlay graph changed residency epoch inside one execution sequence",
                    &result.error);
                return result;
            }
            current_placement_epoch_ = std::max(
                current_placement_epoch_, descriptor.placement_epoch);

            if (descriptor.graph_role ==
                    MoEOverlayInferenceGraphRole::MainPrefill &&
                inside_declared_prefill_schedule)
            {
                /*
                 * Earlier segments carry the authenticated aggregate identity
                 * but no timing terminal.  The final segment alone inherits
                 * the schedule ticket so its exact participant event set closes
                 * the complete interval without a host synchronization.
                 */
                if (absolute_transaction_ordinal ==
                    declared_prefill_schedule_end_ordinal_)
                {
                    transaction->interference_ticket =
                        declared_prefill_probe_ticket_;
                }
            }
            else if (descriptor.graph_role ==
                         MoEOverlayInferenceGraphRole::MainPrefill &&
                     prefill_interference_probe_)
            {
                const std::int64_t real_rows =
                    static_cast<std::int64_t>(descriptor.request_count) *
                    descriptor.logical_rows_per_request;
                const std::int64_t execution_rows =
                    static_cast<std::int64_t>(descriptor.request_count) *
                    descriptor.physical_rows_per_request;
                if (real_rows <= 0 || execution_rows < real_rows ||
                    real_rows > std::numeric_limits<int>::max() ||
                    execution_rows > std::numeric_limits<int>::max())
                {
                    failLocked(
                        "ExpertOverlay prefill calibration workload geometry overflowed",
                        &result.error);
                    return result;
                }
                transaction->interference_ticket =
                    prefill_interference_probe_->beginSample(
                        makeMoEOverlayInferenceWorkloadIdentity(
                            ExpertHistogramSource::PrefillChunk,
                            static_cast<int>(real_rows),
                            static_cast<int>(execution_rows),
                            /*transaction_count=*/1,
                            /*speculative_depth=*/0));
            }
        }

        if (transaction->entered_participants[participant] != 0)
        {
            failLocked(
                "ExpertOverlay continuation participant entered one graph twice",
                &result.error);
            return result;
        }
        transaction->entered_participants[participant] = 1;
        result.ok = true;
        result.active = true;
        result.owns_ticket_authority =
            participant_index ==
            config_.ticket_authority_participant_index;
        result.group_id = transaction->group_id;
        result.request_generation = active_command_.request_generation;
        result.sequence_id = transaction->sequence_id;
        result.sequence_graph_ordinal =
            transaction->sequence_graph_ordinal;
        result.sequence_graph_count = transaction->sequence_graph_count;
        result.descriptor = transaction->descriptor;
        return result;
    }

    bool MoEOverlayInferenceTransactionCoordinator::armParticipantGraph(
        const MoEOverlayInferenceParticipantGraphBinding &binding,
        std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (error)
            error->clear();
        if (!binding.ok || !binding.active ||
            state_ != MoEOverlayInferenceProtocolState::Active ||
            !execution_sequence_.graphInFlight() ||
            transaction_count_ >= graph_group_slots_.size())
        {
            return failLocked(
                "ExpertOverlay participant attempted to arm an inactive graph group",
                error);
        }

        GraphGroupSlot &transaction =
            graph_group_slots_[transaction_count_];
        if (!transaction.inFlight() || transaction.failed() ||
            binding.group_id != transaction.group_id ||
            binding.sequence_id != transaction.sequence_id ||
            binding.sequence_graph_ordinal !=
                transaction.sequence_graph_ordinal ||
            binding.sequence_graph_count !=
                transaction.sequence_graph_count ||
            binding.descriptor != transaction.descriptor ||
            binding.participant_index < 0 ||
            binding.participant_index >=
                config_.continuation_participant_count ||
            binding.participant_index !=
                config_.ticket_authority_participant_index ||
            !binding.owns_ticket_authority)
        {
            return failLocked(
                "ExpertOverlay executable launch rejected a non-authority, stale, or aliasing participant binding",
                error);
        }
        const std::size_t participant =
            static_cast<std::size_t>(binding.participant_index);
        if (transaction.entered_participants[participant] == 0 ||
            transaction.terminal_participants[participant] != 0)
        {
            return failLocked(
                "ExpertOverlay executable launch occurred outside its participant graph scope",
                error);
        }
        if (transaction.armed())
            return true;

        /*
         * Ticket publication is intentionally the final host action before the
         * continuation executable launch. The descriptor and every fixed source
         * slot were reserved at graph entry, so this loop allocates no graph or
         * payload state and introduces no new collective.
         */
        for (std::size_t target = 0;
             target < config_.publishers.size(); ++target)
        {
            auto published =
                config_.publishers[target]->publish(transaction.descriptor);
            transaction.target_transactions[target] = published;
            if (!published.ok)
            {
                return failLocked(
                    published.error.empty()
                        ? "ExpertOverlay target ticket publication failed at executable launch"
                        : published.error,
                    error);
            }
        }
        transaction.state = GraphGroupSlotState::Armed;
        PerfStatsCollector::addCounterWithSequence(
            "moe_overlay_transaction",
            "coordinator_graph_arms",
            1.0,
            {active_command_.command_id, transaction.group_id},
            "inference",
            "continuation_rank",
            {{"role", std::to_string(static_cast<std::uint32_t>(
                          transaction.descriptor.graph_role))},
             {"participant", std::to_string(binding.participant_index)}});
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        deferPrefillInterferenceCompletionAtDeviceTerminal(
            std::uint64_t logical_step_id,
            int participant_index,
            std::shared_ptr<IMoEOverlayInferenceCompletionEvent> event,
            void *producer_stream,
            std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (error)
            error->clear();
        if (state_ != MoEOverlayInferenceProtocolState::Active ||
            !execution_sequence_.graphInFlight() ||
            transaction_count_ >= graph_group_slots_.size())
        {
            return failLocked(
                "ExpertOverlay device terminal reached an inactive graph group",
                error);
        }

        GraphGroupSlot &transaction =
            graph_group_slots_[transaction_count_];
        if (!transaction.inFlight() ||
            transaction.descriptor.graph_role !=
                MoEOverlayInferenceGraphRole::MainPrefill ||
            transaction.descriptor.logical_step_id != logical_step_id ||
            participant_index < 0 ||
            participant_index >=
                config_.continuation_participant_count ||
            config_.participant_completion_boundaries[
                static_cast<std::size_t>(participant_index)] !=
                MoEOverlayInferenceCompletionBoundaryKind::DeviceEvent ||
            !event || !producer_stream)
        {
            return failLocked(
                "ExpertOverlay prefill device terminal disagrees with its active participant or completion policy",
                error);
        }

        /*
         * Most graphs run while no calibration request is armed. Avoid even
         * recording the reusable event in that ordinary path. A claimed ticket
         * is single-shot, so duplicate terminal publication is a protocol bug.
         */
        if (!transaction.interference_ticket.valid())
            return true;
        const std::size_t participant =
            static_cast<std::size_t>(participant_index);
        if (transaction.participant_completion_recorded[participant] != 0)
        {
            return failLocked(
                "ExpertOverlay prefill participant published its device terminal twice",
                error);
        }
        std::string record_error;
        if (!event->record(producer_stream, &record_error))
        {
            return failLocked(
                record_error.empty()
                    ? "ExpertOverlay prefill participant could not record its device-terminal calibration event"
                    : std::move(record_error),
                error);
        }
        transaction.participant_completion_events[participant] =
            std::move(event);
        transaction.participant_completion_recorded[participant] = 1;
        return tryPublishPrefillInterferenceCompletionLocked(
            transaction, error);
    }

    bool MoEOverlayInferenceTransactionCoordinator::finishParticipantGraph(
        const MoEOverlayInferenceParticipantGraphBinding &binding,
        bool execution_succeeded,
        std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (error)
            error->clear();
        if (!binding.ok || !binding.active ||
            state_ != MoEOverlayInferenceProtocolState::Active ||
            !execution_sequence_.graphInFlight() ||
            transaction_count_ >= graph_group_slots_.size())
        {
            return failLocked(
                "ExpertOverlay participant attempted to finish an inactive graph group",
                error);
        }
        GraphGroupSlot &transaction =
            graph_group_slots_[transaction_count_];
        if (binding.group_id != transaction.group_id ||
            binding.sequence_id != transaction.sequence_id ||
            binding.sequence_graph_ordinal !=
                transaction.sequence_graph_ordinal ||
            binding.sequence_graph_count !=
                transaction.sequence_graph_count ||
            binding.descriptor != transaction.descriptor ||
            binding.participant_index < 0 ||
            binding.participant_index >=
                config_.continuation_participant_count)
        {
            return failLocked(
                "ExpertOverlay participant graph finish rejected a stale or aliasing binding",
                error);
        }
        const std::size_t participant =
            static_cast<std::size_t>(binding.participant_index);
        if (!transaction.inFlight() ||
            transaction.entered_participants[participant] == 0 ||
            transaction.terminal_participants[participant] != 0)
        {
            return failLocked(
                "ExpertOverlay participant graph finish lifecycle is out of order",
                error);
        }
        if (execution_succeeded &&
            binding.participant_index ==
                config_.ticket_authority_participant_index &&
            !transaction.armed())
        {
            return failLocked(
                "ExpertOverlay ticket authority reported successful graph execution before its launch ticket was armed",
                error);
        }

        if (execution_succeeded &&
            transaction.interference_ticket.valid())
        {
            const auto boundary =
                config_.participant_completion_boundaries[participant];
            if (boundary ==
                MoEOverlayInferenceCompletionBoundaryKind::HostSynchronous)
            {
                transaction.participant_completion_recorded[participant] = 1;
            }
            else if (
                transaction.participant_completion_recorded[participant] == 0)
            {
                return failLocked(
                    "ExpertOverlay GPU prefill participant returned before publishing its exact device-terminal event",
                    error);
            }
            if (!tryPublishPrefillInterferenceCompletionLocked(
                    transaction, error))
            {
                return false;
            }
        }
        transaction.terminal_participants[participant] = 1;
        if (!execution_succeeded)
        {
            transaction.state = transaction.armed()
                                    ? GraphGroupSlotState::ArmedFailed
                                    : GraphGroupSlotState::AdmittingFailed;
        }

        if (allParticipantsMarked(transaction.terminal_participants))
        {
            if (!allParticipantsMarked(transaction.entered_participants))
            {
                return failLocked(
                    "ExpertOverlay graph group finished without every continuation participant",
                    error);
            }
            if (!transaction.failed() && !transaction.armed())
            {
                return failLocked(
                    "ExpertOverlay graph group completed successfully without its ticket authority arming the remote transaction",
                    error);
            }
            if (transaction.interference_ticket.valid())
            {
                const bool aggregate_prefill_terminal =
                    declared_prefill_schedule_ &&
                    transaction.descriptor.prefill_schedule_workload ==
                        *declared_prefill_schedule_ &&
                    total_transaction_count_ + transaction_count_ + 1u ==
                        declared_prefill_schedule_end_ordinal_ &&
                    transaction.interference_ticket.probe_generation ==
                        declared_prefill_probe_ticket_.probe_generation;
                bool probe_ok = true;
                if (transaction.failed())
                {
                    if (transaction.interference_completion_published)
                    {
                        return failLocked(
                            "ExpertOverlay graph failed after publishing its aggregate calibration terminal",
                            error);
                    }
                    probe_ok = prefill_interference_probe_->discardSample(
                        transaction.interference_ticket);
                }
                else
                {
                    probe_ok =
                        transaction.interference_completion_published;
                }
                transaction.interference_ticket = {};
                if (aggregate_prefill_terminal)
                {
                    declared_prefill_probe_released_ = probe_ok;
                    declared_prefill_terminal_published_ =
                        probe_ok && !transaction.failed();
                }
                if (!probe_ok)
                {
                    return failLocked(
                        "ExpertOverlay prefill graph group finished without every participant publishing its exact calibration terminal",
                        error);
                }
            }
            if (transaction.failed())
            {
                transaction.state = GraphGroupSlotState::Failed;
                execution_sequence_.state = ExecutionSequenceState::Failed;
            }
            else
            {
                transaction.state = GraphGroupSlotState::Terminal;
                ++execution_sequence_.next_graph_ordinal;
                execution_sequence_.state = ExecutionSequenceState::Open;
            }
            ++transaction_count_;
            graph_group_completion_cv_.notify_all();
        }
        return true;
    }

    void MoEOverlayInferenceTransactionCoordinator::resetGraphSequenceLocked()
        noexcept
    {
        for (auto &transaction : graph_group_slots_)
        {
            transaction.state = GraphGroupSlotState::Available;
            transaction.group_id = 0;
            transaction.sequence_id = 0;
            transaction.sequence_graph_ordinal = -1;
            transaction.sequence_graph_count = 0;
            transaction.descriptor = {};
            transaction.interference_ticket = {};
            transaction.interference_completion_published = false;
            std::fill(
                transaction.entered_participants.begin(),
                transaction.entered_participants.end(),
                std::uint8_t{0});
            std::fill(
                transaction.terminal_participants.begin(),
                transaction.terminal_participants.end(),
                std::uint8_t{0});
            std::fill(
                transaction.participant_completion_events.begin(),
                transaction.participant_completion_events.end(),
                nullptr);
            std::fill(
                transaction.participant_completion_recorded.begin(),
                transaction.participant_completion_recorded.end(),
                std::uint8_t{0});
            std::fill(
                transaction.target_transactions.begin(),
                transaction.target_transactions.end(),
                MoEOverlayPublishedInferenceTransaction{});
        }
        transaction_count_ = 0;
        execution_sequence_.reset();
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        retireCompletedGraphSequenceLocked(std::string *error)
    {
        if (state_ != MoEOverlayInferenceProtocolState::Active ||
            execution_sequence_.state != ExecutionSequenceState::Open ||
            transaction_count_ == 0 ||
            execution_sequence_.next_graph_ordinal !=
                execution_sequence_.expectedGraphCount() ||
            transaction_count_ != static_cast<std::size_t>(
                                      execution_sequence_.expectedGraphCount()))
        {
            return failLocked(
                "ExpertOverlay graph sequence cannot retire before every local graph and sparse return complete",
                error);
        }

        execution_sequence_.state = ExecutionSequenceState::Releasing;
        const int retired_draft_depth = execution_sequence_.draft_depth;
        const std::size_t retired_count = transaction_count_;
        std::uint64_t retired_prefill_tokens = 0u;
        bool all_prefill = true;
        bool all_serial_decode = true;
        for (std::size_t transaction_index = 0;
             transaction_index < retired_count;
             ++transaction_index)
        {
            auto &transaction = graph_group_slots_[transaction_index];
            if (transaction.state != GraphGroupSlotState::Terminal ||
                !transaction.armed())
            {
                return failLocked(
                    "ExpertOverlay graph sequence contains an uninitialized or unarmed retained transaction",
                    error);
            }
            if (transaction.descriptor.graph_role ==
                MoEOverlayInferenceGraphRole::MainPrefill)
            {
                retired_prefill_tokens +=
                    static_cast<std::uint64_t>(
                        transaction.descriptor.request_count) *
                    static_cast<std::uint64_t>(
                        transaction.descriptor.logical_rows_per_request);
            }
            else
            {
                all_prefill = false;
            }
            if (transaction.descriptor.graph_role !=
                MoEOverlayInferenceGraphRole::MainDecode)
            {
                all_serial_decode = false;
            }
            for (std::size_t target = 0;
                 target < config_.publishers.size(); ++target)
            {
                std::string publisher_error;
                if (!config_.publishers[target]->retire(
                        transaction.target_transactions[target],
                        &publisher_error))
                {
                    return failLocked(
                        publisher_error.empty()
                            ? "ExpertOverlay target source slot retirement failed"
                            : publisher_error,
                        error);
                }
            }
        }
        if (retired_prefill_tokens != 0u &&
            config_.retired_prefill_progress_sink)
        {
            std::string progress_error;
            if (!config_.retired_prefill_progress_sink(
                    retired_prefill_tokens, &progress_error))
            {
                return failLocked(
                    progress_error.empty()
                        ? "ExpertOverlay continuation prefill progress sideband rejected a retired transaction"
                        : std::move(progress_error),
                    error);
            }
        }
        if (retired_count >
            std::numeric_limits<std::size_t>::max() /
                config_.graph_plan.segmentCount())
        {
            return failLocked(
                "ExpertOverlay completed segment replay cardinality overflowed",
                error);
        }
        const std::size_t completed_segments =
            retired_count * config_.graph_plan.segmentCount();
        total_transaction_count_ += retired_count;
        const char *const replay_phase =
            all_prefill ? "prefill"
                        : (all_serial_decode ? "decode" : "mtp");

        /* Slot retirement follows the continuation graph's exact sparse-return
         * fence. Reaching this edge proves both the local captured submissions
         * and every authenticated follower transaction completed; earlier arm
         * or terminal-submission states are deliberately insufficient. The
         * sequence ID already authenticates each graph binding and increases
         * across commands. Fold its exact value into bounded ordered evidence;
         * the record count still names every distinct retired sequence. Keep a
         * common owner-wide witness so consumers can reconcile all phase/depth
         * families with the complete contiguous sequence span. */
        PerfStatsCollector::addCounterWithSequence(
            "forward_graph",
            "segmented_replay_segments",
            static_cast<double>(completed_segments),
            {active_command_.command_id, execution_sequence_.sequence_id},
            replay_phase,
            "continuation_rank",
            {{"authority", "typed_overlay_transaction_plan"},
             {"draft_depth", std::to_string(retired_draft_depth)},
             {"graph_groups", std::to_string(retired_count)},
             {"plan_segments",
              std::to_string(config_.graph_plan.segmentCount())},
             {"scope", "cross_rank_expert_overlay"},
             {"terminal", "sparse_return_retired"}});
        PerfStatsCollector::addCounterWithSequence(
            "forward_graph", "segmented_retirement_sequence", 1.0,
            {active_command_.command_id, execution_sequence_.sequence_id},
            "inference", "continuation_rank",
            {{"authority", "typed_overlay_transaction_plan"},
             {"scope", "cross_rank_expert_overlay"},
             {"terminal", "sparse_return_retired"}});
        PerfStatsCollector::addCounterWithSequence(
            "moe_overlay_transaction",
            "coordinator_graph_sequences",
            1.0,
            {active_command_.command_id, execution_sequence_.sequence_id},
            "inference",
            "continuation_rank",
            {{"action", "retire"},
             {"draft_depth", std::to_string(retired_draft_depth)},
             {"transactions", std::to_string(retired_count)}});
        resetGraphSequenceLocked();
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        retireCompletedGraphSequence(std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (error)
            error->clear();
        return retireCompletedGraphSequenceLocked(error);
    }

    bool MoEOverlayInferenceTransactionCoordinator::beginHostedContinuationGraphSequence(
        HostedGraphSequenceTransition transition, std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (error) error->clear();
        if (transition.kind() != HostedGraphSequenceTransition::Kind::SpeculativeMTP ||
            transition.draftDepth() <= 0 || transition.draftDepth() > config_.max_mtp_draft_depth ||
            last_hosted_sequence_transition_id_ != 0 || last_hosted_sequence_committed_output_tokens_ != 0)
            return failLocked("ExpertOverlay continuation admission requires one fresh speculative ticket-zero decision", error);
        if (last_hosted_sequence_transition_)
        {
            if (transition != *last_hosted_sequence_transition_)
                return failLocked("ExpertOverlay symmetric continuation admission decisions diverged", error);
            return true;
        }
        if (execution_sequence_.active() || transaction_count_ != 0 ||
            !beginGraphSequenceLocked(transition.draftDepth(), error, transition.skipNeuralDraft()))
            return failLocked("ExpertOverlay continuation admission cannot retire or replace an existing sequence", error);
        last_hosted_sequence_transition_ = transition;
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::awaitHostedGraphCompletion(
        std::uint64_t transaction_id, std::string *error)
    {
        std::unique_lock lock(mutex_);
        if (error) error->clear();
        const bool retired = graph_group_completion_cv_.wait_for(lock,
            std::chrono::milliseconds(collective_timeout_policy::kDefaultCollectiveTimeoutMs), [&] {
                return state_ != MoEOverlayInferenceProtocolState::Active || !execution_sequence_.graphInFlight() ||
                    last_hosted_sequence_transition_id_ >= transaction_id;
            });
        if (!retired) return failLocked("ExpertOverlay participant did not finish its graph before the collective timeout", error);
        if (state_ == MoEOverlayInferenceProtocolState::Active) return true;
        if (error) *error = failure_.empty() ? "ExpertOverlay command is no longer active" : failure_;
        return false;
    }

    bool MoEOverlayInferenceTransactionCoordinator::beginHostedWindowGraphSequence(
        HostedGraphSequenceTransition transition, std::string *error)
    {
        if (transition.kind() == HostedGraphSequenceTransition::Kind::SpeculativeMTP)
            return beginHostedContinuationGraphSequence(transition, error);
        std::lock_guard lock(mutex_);
        if (error) error->clear();
        if (transition != HostedGraphSequenceTransition::ordinaryDecode() ||
            last_hosted_sequence_transition_id_ != 0 || last_hosted_sequence_committed_output_tokens_ != 0)
            return failLocked("ExpertOverlay window admission requires one fresh nonterminal decision", error);
        if (last_hosted_sequence_transition_)
            return transition == *last_hosted_sequence_transition_ ||
                failLocked("ExpertOverlay symmetric window admission decisions diverged", error);
        if (execution_sequence_.active() || transaction_count_ != 0 || !beginGraphSequenceLocked(/*draft_depth=*/0, error))
            return failLocked("ExpertOverlay window admission cannot retire or replace an existing sequence", error);
        last_hosted_sequence_transition_ = transition;
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        advanceHostedGraphSequence(
            std::uint64_t transaction_id,
            HostedGraphSequenceTransition transition,
            std::uint64_t committed_output_tokens,
            std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (error)
            error->clear();

        if (transaction_id == 0)
        {
            return failLocked(
                "ExpertOverlay hosted graph transition requires a positive authenticated transaction id",
                error);
        }
        switch (transition.kind())
        {
        case HostedGraphSequenceTransition::Kind::OrdinaryDecode:
            if (transition.draftDepth() != 0)
            {
                return failLocked(
                    "ExpertOverlay ordinary hosted graph transition must select serial depth zero",
                    error);
            }
            break;
        case HostedGraphSequenceTransition::Kind::SpeculativeMTP:
            if (transition.draftDepth() <= 0 ||
                transition.draftDepth() > config_.max_mtp_draft_depth)
            {
                return failLocked(
                    "ExpertOverlay hosted graph transition selected a depth outside the retained MTP family",
                    error);
            }
            break;
        case HostedGraphSequenceTransition::Kind::Terminal:
            if (transition.draftDepth() != -1)
            {
                return failLocked(
                    "ExpertOverlay terminal hosted graph transition carries a successor depth",
                    error);
            }
            break;
        }

        /*
         * Rank-local participants enter independently on persistent workers.
         * Once one participant applies a ticket, every sibling must observe the
         * exact same decision as an idempotent read. This replaces the former
         * participant-zero mutation/sibling-sampling race.
         */
        if (transaction_id == last_hosted_sequence_transition_id_)
        {
            if (!last_hosted_sequence_transition_ ||
                transition != *last_hosted_sequence_transition_ ||
                committed_output_tokens !=
                    last_hosted_sequence_committed_output_tokens_)
            {
                return failLocked(
                    "ExpertOverlay symmetric participants presented divergent hosted graph transitions",
                    error);
            }
            return true;
        }
        if (transaction_id < last_hosted_sequence_transition_id_)
        {
            return failLocked(
                "ExpertOverlay hosted graph transition replayed a stale transaction id",
                error);
        }
        if (committed_output_tokens <=
            last_hosted_sequence_committed_output_tokens_)
        {
            return failLocked(
                "ExpertOverlay hosted graph transition did not advance its authenticated committed-token frontier",
                error);
        }

        const bool initial_sample_without_sparse_graph =
            last_hosted_sequence_transition_id_ == 0u &&
            !execution_sequence_.active() && transaction_count_ == 0u;
        if (!initial_sample_without_sparse_graph &&
            !retireCompletedGraphSequenceLocked(error))
        {
            return false;
        }
        if (transition.kind() !=
                HostedGraphSequenceTransition::Kind::Terminal &&
            !beginGraphSequenceLocked(
                transition.draftDepth(), error, transition.skipNeuralDraft()))
        {
            return false;
        }

        const std::uint64_t completed_delta =
            committed_output_tokens -
            last_hosted_sequence_committed_output_tokens_;
        if (config_.retired_decode_progress_sink)
        {
            std::string progress_error;
            if (!config_.retired_decode_progress_sink(
                    completed_delta, &progress_error))
            {
                return failLocked(
                    progress_error.empty()
                        ? "ExpertOverlay hosted decode progress sideband rejected a retired transaction"
                        : std::move(progress_error),
                    error);
            }
        }

        last_hosted_sequence_transition_id_ = transaction_id;
        last_hosted_sequence_transition_ = transition;
        last_hosted_sequence_committed_output_tokens_ =
            committed_output_tokens;
        const char *const successor = [&transition]() noexcept
        {
            switch (transition.kind())
            {
            case HostedGraphSequenceTransition::Kind::OrdinaryDecode:
                return "ordinary_decode";
            case HostedGraphSequenceTransition::Kind::SpeculativeMTP:
                return "speculative_mtp";
            case HostedGraphSequenceTransition::Kind::Terminal:
                return "terminal";
            }
            std::terminate();
        }();
        PerfStatsCollector::addCounterWithSequence(
            "moe_overlay_transaction",
            "hosted_sequence_transitions",
            1.0,
            {transaction_id, completed_delta, committed_output_tokens},
            "decode",
            "continuation_rank",
            {{"terminal", transition.kind() ==
                     HostedGraphSequenceTransition::Kind::Terminal
                 ? "true" : "false"},
             {"successor", successor},
             {"next_depth", transition.kind() ==
                     HostedGraphSequenceTransition::Kind::Terminal
                 ? "terminal" : std::to_string(transition.draftDepth())},
             {"retired_sparse_sequence",
              initial_sample_without_sparse_graph ? "false" : "true"},
             {"authority", "idempotent_ticket"}});
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::
        closeCompletedPrefillScheduleLocked(std::string *error)
    {
        if (!declared_prefill_schedule_)
            return true;
        if (execution_sequence_.active() || transaction_count_ != 0 ||
            total_transaction_count_ != declared_prefill_schedule_end_ordinal_)
        {
            return failLocked(
                "ExpertOverlay prefill interval did not retire its exact declared aggregate schedule cardinality",
                error);
        }
        if (declared_prefill_probe_ticket_.valid() &&
            (!declared_prefill_probe_released_ ||
             !declared_prefill_terminal_published_))
        {
            return failLocked(
                "ExpertOverlay prefill interval closed before publishing its exact final-device terminal",
                error);
        }
        declared_prefill_schedule_.reset();
        declared_prefill_schedule_begin_ordinal_ = 0;
        declared_prefill_schedule_end_ordinal_ = 0;
        declared_prefill_probe_ticket_ = {};
        declared_prefill_probe_released_ = false;
        declared_prefill_terminal_published_ = false;
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::completeCommand(
        std::uint64_t placement_epoch,
        std::string *error)
    {
        std::lock_guard lock(mutex_);
        if (error)
            error->clear();
        if (state_ != MoEOverlayInferenceProtocolState::Active ||
            execution_sequence_.state ==
                ExecutionSequenceState::GraphInFlight ||
            execution_sequence_.state == ExecutionSequenceState::Releasing ||
            execution_sequence_.state == ExecutionSequenceState::Failed ||
            placement_epoch < current_placement_epoch_)
        {
            return failLocked(
                "ExpertOverlay command cannot complete with unfinished or failed graph work",
                error);
        }

        if (execution_sequence_.active() &&
            !retireCompletedGraphSequenceLocked(error))
        {
            return false;
        }

        if (!closeCompletedPrefillScheduleLocked(error))
            return false;

        for (const auto &publisher : config_.publishers)
        {
            std::string publisher_error;
            if (!publisher->complete(
                    current_placement_epoch_,
                    last_hosted_sequence_committed_output_tokens_,
                    &publisher_error))
            {
                return failLocked(
                    publisher_error.empty()
                        ? "ExpertOverlay target command terminal failed"
                        : publisher_error,
                    error);
            }
        }
        state_ = MoEOverlayInferenceProtocolState::Complete;
        PerfStatsCollector::addCounterWithSequence(
            "moe_overlay_transaction",
            "coordinator_commands",
            1.0,
            {active_command_.command_id, total_transaction_count_, graph_sequence_count_},
            "inference",
            "continuation_rank",
            {{"action", "complete"}});
        return true;
    }

    bool MoEOverlayInferenceTransactionCoordinator::abortCommand(
        std::uint64_t placement_epoch,
        int error_code,
        std::string *error) noexcept
    {
        try
        {
            std::lock_guard lock(mutex_);
            if (error)
                error->clear();
            if (state_ == MoEOverlayInferenceProtocolState::Idle ||
                state_ == MoEOverlayInferenceProtocolState::Complete ||
                !active_command_.valid())
            {
                return false;
            }
            const std::uint64_t terminal_epoch = std::max(
                current_placement_epoch_, placement_epoch);
            bool ok = true;
            std::string first_error;
            if (declared_prefill_probe_ticket_.valid() &&
                !declared_prefill_probe_released_ &&
                prefill_interference_probe_)
            {
                if (!prefill_interference_probe_->discardSample(
                        declared_prefill_probe_ticket_))
                {
                    ok = false;
                    first_error =
                        "ExpertOverlay abort could not release its aggregate prefill probe ticket";
                }
                else
                {
                    declared_prefill_probe_released_ = true;
                }
            }
            for (const auto &publisher : config_.publishers)
            {
                std::string publisher_error;
                if (!publisher->abort(
                        terminal_epoch,
                        std::max(1, error_code),
                        &publisher_error))
                {
                    ok = false;
                    if (first_error.empty())
                        first_error = std::move(publisher_error);
                }
            }
            state_ = MoEOverlayInferenceProtocolState::Failed;
            resetGraphSequenceLocked();
            graph_group_completion_cv_.notify_all();
            if (failure_.empty())
            {
                failure_ = first_error.empty()
                               ? "ExpertOverlay command aborted"
                               : first_error;
            }
            if (error)
                *error = failure_;
            return ok;
        }
        catch (const std::exception &exception)
        {
            if (error)
                *error = exception.what();
            return false;
        }
        catch (...)
        {
            if (error)
                *error = "Unknown ExpertOverlay command abort failure";
            return false;
        }
    }

    MoEOverlayInferenceProtocolState
    MoEOverlayInferenceTransactionCoordinator::state() const noexcept
    {
        std::lock_guard lock(mutex_);
        return state_;
    }

    std::uint64_t
    MoEOverlayInferenceTransactionCoordinator::currentPlacementEpoch() const
        noexcept
    {
        std::lock_guard lock(mutex_);
        return current_placement_epoch_;
    }

    int MoEOverlayInferenceTransactionCoordinator::activeMTPDraftDepth() const
        noexcept
    {
        std::lock_guard lock(mutex_);
        return execution_sequence_.state == ExecutionSequenceState::Idle
                   ? -1
                   : execution_sequence_.draft_depth;
    }

    MoEOverlayInferenceParticipantGraphScope::
        MoEOverlayInferenceParticipantGraphScope(
            std::shared_ptr<MoEOverlayInferenceTransactionCoordinator>
                coordinator,
            MoEOverlayInferenceExecutionDescriptor descriptor,
            int participant_index)
        : coordinator_(std::move(coordinator))
    {
        if (!coordinator_)
        {
            binding_.ok = true;
            return;
        }
        binding_ = coordinator_->beginParticipantGraph(
            std::move(descriptor), participant_index);
    }

    bool MoEOverlayInferenceParticipantGraphScope::armForExecutableLaunch(
        void *execution_stream,
        std::string *error)
    {
        if (error)
            error->clear();
        if (finished_)
        {
            if (error)
                *error =
                    "ExpertOverlay graph scope cannot arm after it has finished";
            return false;
        }
        if (!binding_.ok)
        {
            if (error)
                *error = binding_.error;
            return false;
        }
        if (!binding_.active)
            return true;
        if (!binding_.owns_ticket_authority)
        {
            if (error)
                *error =
                    "ExpertOverlay sibling graph cannot arm the ticket authority's executable edge";
            return false;
        }
        if (!execution_stream)
        {
            if (error)
                *error =
                    "ExpertOverlay GPU graph launch arm requires an exact non-null execution stream";
            return false;
        }
        if (armed_)
            return true;
        if (!coordinator_ ||
            !coordinator_->armParticipantGraph(binding_, error))
        {
            return false;
        }
        armed_ = true;
        return true;
    }

    bool MoEOverlayInferenceParticipantGraphScope::armForHostExecution(
        std::string *error)
    {
        if (error)
            error->clear();
        if (finished_)
        {
            if (error)
                *error =
                    "ExpertOverlay graph scope cannot arm after it has finished";
            return false;
        }
        if (!binding_.ok)
        {
            if (error)
                *error = binding_.error;
            return false;
        }
        if (!binding_.active || armed_)
            return true;
        if (!binding_.owns_ticket_authority)
        {
            if (error)
                *error =
                    "ExpertOverlay sibling CPU graph cannot arm the ticket authority's host boundary";
            return false;
        }
        if (!coordinator_ ||
            !coordinator_->armParticipantGraph(binding_, error))
        {
            return false;
        }
        armed_ = true;
        return true;
    }

    MoEOverlayInferenceParticipantGraphScope::
        ~MoEOverlayInferenceParticipantGraphScope() noexcept
    {
        if (!coordinator_ || !binding_.active || finished_)
            return;
        std::string error;
        if (!coordinator_->finishParticipantGraph(
                binding_, /*execution_succeeded=*/false, &error))
        {
            LOG_ERROR(
                "ExpertOverlay participant graph scope could not publish its failed terminal: "
                << error);
            // A sibling can already own an accepted native parent and be in
            // diagnostic publication behind it. Without this original terminal
            // there is no safe proof that joining workers or releasing graph
            // owners can progress. Preserve the error and terminate at the
            // original process boundary; never return a reusable worker result.
            std::terminate();
        }
    }

    bool MoEOverlayInferenceParticipantGraphScope::finish(
        bool execution_succeeded,
        std::string *error)
    {
        if (error)
            error->clear();
        if (finished_)
            return fail(
                "ExpertOverlay participant graph scope was finished twice",
                error);
        if (!binding_.ok)
            return fail(binding_.error, error);
        if (!binding_.active)
        {
            finished_ = true;
            return true;
        }
        if (!coordinator_->finishParticipantGraph(
                binding_, execution_succeeded, error))
        {
            return false;
        }
        finished_ = true;
        return true;
    }

    MoEOverlayInferenceTransactionFollower::
        MoEOverlayInferenceTransactionFollower(Config config)
        : channel_(std::move(config.channel)),
          executor_(config.executor),
          protocol_(std::move(config.protocol)),
          interference_probe_(std::move(config.interference_probe)),
          retired_prefill_progress_sink_(
              std::move(config.retired_prefill_progress_sink)),
          retired_decode_progress_sink_(
              std::move(config.retired_decode_progress_sink))
    {
        validateConstruction();
        pending_.reserve(channel_->slotCapacity());
    }

    MoEOverlayInferenceTransactionFollower::~MoEOverlayInferenceTransactionFollower()
    {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
            collective_timeout_policy::effectiveCollectTimeoutMs(0));
        for (auto &entry : pending_)
        {
            if (entry.scope) entry.scope->discard();
            if (entry.submission_progress == MoEOverlayInferenceCompletionFenceProgress::Ready) continue;
            AdaptivePollBackoff poll_backoff;
            while (true)
            {
                std::string error;
                const auto progress = entry.fence->poll(&error);
                if (progress == MoEOverlayInferenceCompletionFenceProgress::Ready) break;
                if (progress != MoEOverlayInferenceCompletionFenceProgress::Pending ||
                    std::chrono::steady_clock::now() >= deadline)
                {
                    LOG_ERROR("Follower teardown cannot prove retained native producer terminal: " << error);
                    std::terminate();
                }
                poll_backoff.pause();
            }
        }
    }

    void MoEOverlayInferenceTransactionFollower::validateConstruction() const
    {
        if (!channel_ || !executor_)
        {
            throw std::invalid_argument(
                "ExpertOverlay transaction follower requires a channel and retained-graph executor");
        }

        const auto &topology = protocol_.topologyIdentity();
        if (channel_->localWorldRank() != channel_->targetWorldRank() ||
            topology.source_world_rank != channel_->sourceWorldRank() ||
            topology.target_world_rank != channel_->targetWorldRank())
        {
            throw std::invalid_argument(
                "ExpertOverlay transaction follower channel and protocol topology must name this target rank");
        }
    }

    MoEOverlayInferenceFollowerCommandResult
    MoEOverlayInferenceTransactionFollower::runOneCommand(
        std::optional<MoEOverlayInferenceCommandIdentity> admitted_command)
    {
        MoEOverlayInferenceFollowerCommandResult result;
        // Original global-rank commands have already authenticated provenance
        // before opening their directed channels. Bind that same identity before
        // any ticket can submit model work; a ticket cannot choose another mode.
        if (admitted_command && !protocol_.beginCommand(*admitted_command, &result.error))
            return result;
        std::optional<MoEOverlayInferenceWorkloadIdentity>
            active_prefill_schedule;
        std::optional<MoEOverlayInferenceInterferenceScope>
            active_prefill_scope;
        int active_prefill_transactions = 0;
        std::uint64_t last_retired_decode_progress_tokens = 0u;
        const auto discard_active_prefill = [&]() noexcept
        {
            if (active_prefill_scope)
                active_prefill_scope->discard();
            active_prefill_scope.reset();
            active_prefill_schedule.reset();
            active_prefill_transactions = 0;
        };
        const auto publish_retired_decode_progress =
            [&](const MoEOverlayInferenceTransactionTicket &ticket,
                const char *boundary) -> bool
        {
            const std::uint64_t frontier =
                ticket.retired_decode_progress_tokens;
            if (frontier < last_retired_decode_progress_tokens)
            {
                result.error =
                    "ExpertOverlay follower observed a regressing retired-decode frontier at " +
                    std::string(boundary) + ": previous=" +
                    std::to_string(last_retired_decode_progress_tokens) +
                    ", received=" + std::to_string(frontier);
                return false;
            }
            if (frontier == last_retired_decode_progress_tokens)
                return true;

            const std::uint64_t delta =
                frontier - last_retired_decode_progress_tokens;
            if (retired_decode_progress_sink_ &&
                !retired_decode_progress_sink_(delta, &result.error))
            {
                if (result.error.empty())
                {
                    result.error =
                        "ExpertOverlay follower decode progress sideband rejected a retired transaction";
                }
                return false;
            }
            last_retired_decode_progress_tokens = frontier;
            PerfStatsCollector::addCounterWithSequence(
                "moe_overlay_transaction",
                "follower_decode_progress_notifications",
                static_cast<double>(delta),
                {frontier},
                "decode",
                "expert_follower_rank",
                {{"boundary", boundary},
                 {"blocking", "false"},
                 {"sideband", "existing_transaction_ticket"}});
            return true;
        };
        // The fixed ring owns native fences until their exact event and protocol
        // retirement complete. Receiving later immutable tickets never acknowledges
        // earlier GPU work and never overwrites its event identity.
        auto &pending = pending_;
        if (!pending.empty())
        {
            result.error = "A failed follower command still owns native completion fences";
            return result;
        }
        /** @brief Failed commands never publish timing samples for unfinished device work. */
        struct PendingScopeGuard
        {
            std::vector<PendingExecution> &entries;
            ~PendingScopeGuard() { for (auto &entry : entries) if (entry.scope) entry.scope->discard(); }
        } pending_scope_guard{pending};
        const auto retire_execution = [&](const MoEOverlayInferenceTransactionTicket &ticket,
            std::size_t slot_index,
            std::optional<MoEOverlayInferenceInterferenceScope> &transaction_scope,
            std::chrono::steady_clock::time_point execution_begin) -> bool
        {
            const auto prefill_schedule = ticket.prefillScheduleWorkload();
            const auto execution_end = std::chrono::steady_clock::now();
            transaction_scope.reset();
            if (prefill_schedule.valid())
            {
                ++active_prefill_transactions;
                if (active_prefill_transactions ==
                    prefill_schedule.transaction_count)
                {
                    /*
                     * The immediate CPU return or exact native completion fence
                     * proves the graph and sparse return handoff are terminal.
                     * Only that proof closes the logical schedule sample.
                     */
                    active_prefill_scope.reset();
                    active_prefill_schedule.reset();
                    active_prefill_transactions = 0;
                }
            }
            recordTicketTiming(
                ticket,
                "follower_graph_execution",
                "follower",
                execution_begin,
                execution_end);
            if (!protocol_.markReturnReady(
                    slot_index, ticket, &result.error) ||
                !protocol_.retire(
                    slot_index, ticket, &result.error))
            {
                discard_active_prefill();
                return false;
            }
            if (ticket.graph_role ==
                    MoEOverlayInferenceGraphRole::MainPrefill &&
                retired_prefill_progress_sink_)
            {
                const std::uint64_t completed_tokens =
                    static_cast<std::uint64_t>(ticket.request_count) *
                    static_cast<std::uint64_t>(
                        ticket.logical_rows_per_request);
                if (!retired_prefill_progress_sink_(
                        completed_tokens, &result.error))
                {
                    discard_active_prefill();
                    if (result.error.empty())
                    {
                        result.error =
                            "ExpertOverlay follower prefill progress sideband rejected a retired transaction";
                    }
                    return false;
                }
            }
            recordTicketTiming(
                ticket,
                "follower_protocol_retirement",
                "follower",
                execution_end,
                std::chrono::steady_clock::now());
            // The exact executor terminal and local protocol retirement precede
            // the receipt; empty numerical routes cannot erase this lifetime edge.
            if (!channel_->publishCompletion(ticket, &result.error))
                return false;
            ++result.executed_transactions;
            recordTicket(ticket, "follower", "executed");
            return true;
        };
        auto progress_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
            collective_timeout_policy::effectiveCollectTimeoutMs(0));
        AdaptivePollBackoff poll_backoff;
        while (true)
        {
            while (!pending.empty())
            {
                auto &front = pending.front();
                const auto progress = front.submission_progress == MoEOverlayInferenceCompletionFenceProgress::Ready ?
                    MoEOverlayInferenceCompletionFenceProgress::Ready : front.fence->poll(&result.error);
                if (progress == MoEOverlayInferenceCompletionFenceProgress::Pending) break;
                if (progress != MoEOverlayInferenceCompletionFenceProgress::Ready ||
                    !retire_execution(front.ticket, front.slot_index, front.scope, front.execution_begin))
                {
                    for (auto &entry : pending) if (entry.scope) entry.scope->discard();
                    discard_active_prefill();
                    return result;
                }
                pending.erase(pending.begin());
                poll_backoff.reset();
                progress_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                    collective_timeout_policy::effectiveCollectTimeoutMs(0));
            }
            const auto received = channel_->tryReceive();
            if (!received.ok)
            {
                if (!received.error.empty() || std::chrono::steady_clock::now() >= progress_deadline)
                {
                    for (auto &entry : pending) if (entry.scope) entry.scope->discard();
                    discard_active_prefill();
                    result.error = received.error.empty() ? "Timed out progressing follower transaction events/tickets" : received.error;
                    return result;
                }
                poll_backoff.pause();
                continue;
            }
            poll_backoff.reset();
            progress_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(
                collective_timeout_policy::effectiveCollectTimeoutMs(0));

            const auto &ticket = received.ticket;
            const auto protocol_begin = std::chrono::steady_clock::now();
            if (protocol_.state() == MoEOverlayInferenceProtocolState::Idle ||
                protocol_.state() ==
                    MoEOverlayInferenceProtocolState::Complete)
            {
                if (!protocol_.beginCommand(
                        ticket.commandIdentity(), &result.error))
                {
                    discard_active_prefill();
                    return result;
                }
            }

            const MoEOverlayInferenceAdmission admission =
                protocol_.accept(ticket);
            if (admission.status ==
                MoEOverlayInferenceAdmissionStatus::Complete)
            {
                if (!pending.empty())
                {
                    result.error = "Complete arrived before native follower events retired";
                    return result;
                }
                if (active_prefill_schedule)
                {
                    discard_active_prefill();
                    result.error =
                        "ExpertOverlay follower received Complete before its aggregate prefill schedule terminal";
                    return result;
                }
                if (!publish_retired_decode_progress(ticket, "complete"))
                    return result;
                result.retired_decode_progress_tokens =
                    last_retired_decode_progress_tokens;
                result.ok = true;
                return result;
            }
            if (admission.status ==
                MoEOverlayInferenceAdmissionStatus::Aborted)
            {
                discard_active_prefill();
                result.aborted = true;
                result.error_code = ticket.error_code;
                result.error = "Continuation authority aborted ExpertOverlay transaction command";
                return result;
            }
            if (!admission.accepted())
            {
                discard_active_prefill();
                result.error = admission.error.empty()
                                   ? "ExpertOverlay follower rejected a transaction ticket"
                                   : admission.error;
                return result;
            }

            /*
             * A strict frontier advance names graph work retired before this
             * ticket. Wake maintenance before submitting the next graph so
             * staging overlaps useful inference without touching the live
             * placement epoch pinned by that graph sequence.
             */
            if (!publish_retired_decode_progress(ticket, "execute"))
            {
                discard_active_prefill();
                return result;
            }

            if (!protocol_.markSubmitted(
                    admission.slot_index, ticket, &result.error))
            {
                discard_active_prefill();
                return result;
            }
            const auto protocol_end = std::chrono::steady_clock::now();
            recordTicketTiming(
                ticket,
                "follower_protocol_admission",
                "follower",
                protocol_begin,
                protocol_end);

            const auto prefill_schedule =
                ticket.prefillScheduleWorkload();
            if (prefill_schedule.valid())
            {
                if (!active_prefill_schedule)
                {
                    active_prefill_schedule = prefill_schedule;
                    active_prefill_transactions = 0;
                    active_prefill_scope.emplace(
                        interference_probe_.get(), prefill_schedule);
                }
                else if (*active_prefill_schedule != prefill_schedule)
                {
                    discard_active_prefill();
                    result.error =
                        "ExpertOverlay follower observed a changing aggregate prefill workload before its declared terminal";
                    return result;
                }
                if (active_prefill_transactions >=
                    prefill_schedule.transaction_count)
                {
                    discard_active_prefill();
                    result.error =
                        "ExpertOverlay follower aggregate prefill schedule exceeded its authenticated transaction count";
                    return result;
                }
            }
            else if (active_prefill_schedule)
            {
                discard_active_prefill();
                result.error =
                    "ExpertOverlay follower aggregate prefill schedule was interrupted by an unscoped transaction";
                return result;
            }

            std::optional<MoEOverlayInferenceInterferenceScope>
                transaction_scope;
            if (!prefill_schedule.valid())
            {
                ExpertHistogramSource source =
                    ExpertHistogramSource::SyntheticTest;
                int speculative_depth = 0;
                if (ticket.graph_role ==
                    MoEOverlayInferenceGraphRole::MainPrefill)
                {
                    source = ExpertHistogramSource::PrefillChunk;
                }
                else if (ticket.graph_role == MoEOverlayInferenceGraphRole::MainDecode ||
                         ticket.graph_role == MoEOverlayInferenceGraphRole::MTPConditionSpeculativeContinuation ||
                         ticket.graph_role == MoEOverlayInferenceGraphRole::MTPConditionCommittedSerialToken)
                {
                    source = ExpertHistogramSource::DecodeToken;
                }
                else if (ticket.graph_role ==
                         MoEOverlayInferenceGraphRole::MTPGroupedVerifier)
                {
                    source = ExpertHistogramSource::GroupedVerifier;
                    speculative_depth = ticket.draft_depth;
                }
                if (source != ExpertHistogramSource::SyntheticTest)
                {
                    transaction_scope.emplace(
                        interference_probe_.get(),
                        makeMoEOverlayInferenceWorkloadIdentity(
                            source,
                            ticket.request_count *
                                ticket.logical_rows_per_request,
                            ticket.request_count *
                                ticket.physical_rows_per_request,
                            /*transaction_count=*/1,
                            speculative_depth));
                }
            }
            const auto execution_begin = protocol_end;
            const auto submission = executor_->submitMoEOverlayInferenceTransaction(ticket, &result.error);
            if ((submission.progress != MoEOverlayInferenceCompletionFenceProgress::Ready &&
                 submission.progress != MoEOverlayInferenceCompletionFenceProgress::Pending) ||
                (submission.progress == MoEOverlayInferenceCompletionFenceProgress::Pending && !submission.completion) ||
                (submission.progress == MoEOverlayInferenceCompletionFenceProgress::Ready && submission.completion))
            {
                if (transaction_scope)
                    transaction_scope->discard();
                discard_active_prefill();
                if (result.error.empty())
                {
                    result.error =
                        "Remote retained ExpertOverlay graph transaction failed";
                }
                recordTicket(ticket, "follower", "execution_failed");
                return result;
            }
            if (submission.progress == MoEOverlayInferenceCompletionFenceProgress::Pending || !pending.empty())
            {
                if (pending.size() == channel_->slotCapacity())
                {
                    result.error = "Follower native completion ring exceeded admitted capacity";
                    return result;
                }
                // MPI matches same-tag completion receives in admission order.
                // An immediate CPU/metadata completion behind a native pending
                // producer retains its typed Ready proof in the same queue; it
                // must not publish ACK(n+1) before ACK(n). No event is invented.
                pending.push_back({ticket, admission.slot_index, submission,
                    std::move(transaction_scope), execution_begin});
            }
            else if (!retire_execution(ticket, admission.slot_index, transaction_scope, execution_begin))
                return result;
        }
    }

} // namespace llaminar2
