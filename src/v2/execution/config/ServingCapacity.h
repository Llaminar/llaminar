/**
 * @file ServingCapacity.h
 * @brief One typed serving-capacity input and its qualified resolution.
 *
 * The serving capacity of a server is one number, --parallel N: the
 * requests that run at the same time. The server additionally holds up to
 * kServingWaitingRequests requests that wait or are still being delivered,
 * and one response buffer per accepted request. These are ownership counts:
 * this file owns no bytes, and `PhysicalMemoryAuthority` prices the
 * resolved counts.
 *
 * Semantics:
 * - `ServingCapacityRequest` carries the counts derived from N: running
 *   requests S = N, waiting/delivering Q, response buffers R = S + Q. N is
 *   exact: it is never silently reduced or clamped.
 * - `ServingCapacityCapability` names what the implementation is admitted to
 *   serve. `capacityOnePreset()` is a minimal self-consistent fixture
 *   (S = 1, R = 1, Q = 0) for device-free contract tests.
 * - `resolveServingCapacity` validates the invariant envelope until
 *   `ResolvedServingCapacity` is immutable and every consumer borrows the same
 *   typed result. Constraints: S >= 1, Q >= 0, R >= S + Q.
 * - The runtime hard total (preparing-or-queued + execution-attached +
 *   detached-delivering responses <= R) is an admission-time invariant checked
 *   by the lifecycle authority against one resolved capacity. `admits()`
 *   checks every axis explicitly: queue capacity Q bounds preparing-or-queued,
 *   resident slots S bound execution-attached, and response leases R bound the
 *   total including detached delivery.
 */
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace llaminar2
{
    class SerializedInferenceExecutor; // device-free executor binding (friend below)
    struct ServingCapacityTestIssuer;  // isolated device-free test authority (friend below)

    /** @brief Canonical preserved serving response pool (accepted including active and queued). */
    inline constexpr int kDefaultServingResponsePool = 32;

    /**
     * @brief Requests the server holds besides the N running ones: waiting in
     * arrival order or still being delivered. Fixed in code; beyond it the
     * server answers HTTP 503.
     */
    inline constexpr int kServingWaitingRequests = 32;

    /** @brief Shared installed serving response-pool ceiling (executor and qualification agree). */
    inline constexpr int kServingResponsePoolCeiling = 1024;

    /** @brief Typed rejection of a structurally valid but unqualified capacity request. */
    class ServingCapacityUnqualified : public std::invalid_argument
    {
    public:
        /** @brief Preserve the incompatible axis and requested/qualified values. */
        explicit ServingCapacityUnqualified(const std::string &message);
    };

    /**
     * @brief Immutable intent for resident slots, response leases, and queue capacity.
     *
     * Values are interpreted as exact ownership counts. Zero is a valid queue
     * capacity (no additional preparing/queued requests) but never a valid
     * resident or response count. The intent cannot be reassigned: it is
     * constructed once through a checked factory and borrowed thereafter.
     */
    class ServingCapacityRequest final
    {
    public:
        /**
         * @brief The serving capacity of --parallel N.
         * @param parallel Requests that run at the same time (N >= 1).
         * @return N running, kServingWaitingRequests waiting or delivering, and
         *         N + kServingWaitingRequests response buffers.
         * @throws std::invalid_argument For N < 1 or an unrepresentable total.
         */
        [[nodiscard]] static ServingCapacityRequest forParallel(int parallel);

        /**
         * @brief Author exact ownership counts.
         * @param resident_slots Positive resident execution slots.
         * @param response_leases Positive bounded response/output leases.
         * @param queue_capacity Nonnegative preparing-or-queued capacity.
         * @return Immutable exact request.
         * @throws std::invalid_argument For a nonpositive resident/response count or
         *         a negative queue capacity.
         */
        [[nodiscard]] static ServingCapacityRequest authored(int resident_slots, int response_leases,
                                                             int queue_capacity);

        /** @return Requests that run at the same time. */
        [[nodiscard]] constexpr int residentSlots() const noexcept { return resident_slots_; }

        /** @return Response buffers (running plus waiting or delivering). */
        [[nodiscard]] constexpr int responseLeases() const noexcept { return response_leases_; }

        /** @return Requests that may wait or still be delivered. */
        [[nodiscard]] constexpr int queueCapacity() const noexcept { return queue_capacity_; }

        friend constexpr bool operator==(const ServingCapacityRequest &, const ServingCapacityRequest &) noexcept = default;

        /** @brief Intent is immutable after construction (value copies only). */
        ServingCapacityRequest(const ServingCapacityRequest &) = default;
        ServingCapacityRequest(ServingCapacityRequest &&) = default;
        ServingCapacityRequest &operator=(const ServingCapacityRequest &) = delete;
        ServingCapacityRequest &operator=(ServingCapacityRequest &&) = delete;

    private:
        /** @brief Only the checked factories may construct intent. */
        constexpr ServingCapacityRequest(int resident_slots, int response_leases,
                                         int queue_capacity) noexcept
            : resident_slots_(resident_slots), response_leases_(response_leases),
              queue_capacity_(queue_capacity)
        {
        }

        int resident_slots_;
        int response_leases_;
        int queue_capacity_;
    };

    /**
     * @brief Qualified envelope the implementation is admitted to serve.
     *
     * Only the qualification owner may mint a production envelope: a general
     * public arithmetic factory is deliberately absent. `capacityOnePreset()`
     * is a minimal self-consistent fixture (S = 1, R = 1, Q = 0) used by the
     * A-1 contract tests; the installed production envelope is issued through
     * `ServingCapacityQualificationOwner`. This file asserts no native/gate
     * certification.
     */
    class ServingCapacityCapability final
    {
    public:
        /** @brief Minimal self-consistent capacity-one preset for the A-1 contract. */
        [[nodiscard]] static constexpr ServingCapacityCapability capacityOnePreset() noexcept
        {
            return ServingCapacityCapability(1, 1, 0);
        }

        /** @return Largest admitted resident slot count. */
        [[nodiscard]] constexpr int maxResidentSlots() const noexcept { return max_resident_slots_; }

        /** @return Largest admitted response-lease count. */
        [[nodiscard]] constexpr int maxResponseLeases() const noexcept { return max_response_leases_; }

        /** @return Largest admitted queue capacity. */
        [[nodiscard]] constexpr int maxQueueCapacity() const noexcept { return max_queue_capacity_; }

        /** @return Whether the envelope is self-consistent (R >= S + Q). */
        [[nodiscard]] constexpr bool isSelfConsistent() const noexcept
        {
            return max_resident_slots_ >= 1 && max_response_leases_ >= 1 && max_queue_capacity_ >= 0 &&
                   max_response_leases_ >= checkedSum(max_resident_slots_, max_queue_capacity_);
        }

        friend constexpr bool operator==(const ServingCapacityCapability &, const ServingCapacityCapability &) noexcept = default;

        /** @brief The envelope is immutable after construction (value copies only). */
        ServingCapacityCapability(const ServingCapacityCapability &) = default;
        ServingCapacityCapability(ServingCapacityCapability &&) = default;
        ServingCapacityCapability &operator=(const ServingCapacityCapability &) = delete;
        ServingCapacityCapability &operator=(ServingCapacityCapability &&) = delete;

    private:
        /** @brief Only the preset and the qualification owner may create an envelope. */
        constexpr explicit ServingCapacityCapability(int max_resident_slots, int max_response_leases,
                                                     int max_queue_capacity) noexcept
            : max_resident_slots_(max_resident_slots), max_response_leases_(max_response_leases),
              max_queue_capacity_(max_queue_capacity)
        {
        }

        friend struct ServingCapacityQualificationOwner;

        /** @brief Overflow-checked S + Q for the self-consistency invariant. */
        [[nodiscard]] static constexpr std::int64_t checkedSum(int left, int right) noexcept
        {
            return static_cast<std::int64_t>(left) + static_cast<std::int64_t>(right);
        }

        int max_resident_slots_;
        int max_response_leases_;
        int max_queue_capacity_;
    };

    /** @brief Sole owner of the installed qualified serving envelope. */
    struct ServingCapacityQualificationOwner final
    {
        /**
         * @brief Envelope of continuous-batching capacity.
         *
         * Counts are bounded only by integer representation (R >= S + Q must
         * stay representable); physical admission of the resolved counts is
         * PMA's, not this envelope's.
         */
        [[nodiscard]] static ServingCapacityCapability continuousBatchingEnvelope() noexcept;
    };

    /**
     * @brief Immutable resolved serving capacity borrowed by every consumer.
     *
     * The resolved object is the single ownership-count contract for planning,
     * PMA BOM consumers, admission, and runtime diagnostics. It never owns
     * bytes, never grows or shrinks behind a consumer, and cannot be
     * reassigned: consumers may only read it or hold a copy of its value.
     */
    class ResolvedServingCapacity final
    {
    public:
        /** @brief Resolved resident execution slots (S). Always >= 1. */
        [[nodiscard]] constexpr int residentSlots() const noexcept { return resident_slots_; }

        /** @return Resolved response leases (R). Always >= S + Q. */
        [[nodiscard]] constexpr int responseLeases() const noexcept { return response_leases_; }

        /** @return Resolved queue/preparing capacity (Q). Always >= 0. */
        [[nodiscard]] constexpr int queueCapacity() const noexcept { return queue_capacity_; }

        /** @return Whether this is the minimal capacity-one preset (S=1,R=1,Q=0). */
        [[nodiscard]] constexpr bool isCapacityOnePreset() const noexcept
        {
            return resident_slots_ == 1 && queue_capacity_ == 0 && response_leases_ == 1;
        }

        /** @return Whether the preparing-or-queued count fits the Q axis. */
        [[nodiscard]] bool fitsPreparingOrQueued(int preparing_or_queued) const;

        /** @return Whether the execution-attached count fits the S axis. */
        [[nodiscard]] bool fitsExecutionAttached(int execution_attached) const;

        /** @return Whether the total response ownership fits the R axis. */
        [[nodiscard]] bool fitsResponseLeaseTotal(std::int64_t total) const;

        /**
         * @brief Check the hard admission-time ownership invariant on every axis.
         * @param preparing_or_queued Nonnegative preparing-or-queued response count.
         * @param execution_attached Nonnegative execution-attached response count.
         * @param detached_delivering Nonnegative detached-delivering response count.
         * @return True while the Q axis, the S axis, and the R total all fit.
         * @throws std::invalid_argument For a negative counter.
         */
        [[nodiscard]] bool admits(int preparing_or_queued, int execution_attached, int detached_delivering) const;

        friend constexpr bool operator==(const ResolvedServingCapacity &, const ResolvedServingCapacity &) noexcept = default;

        /** @brief The resolved value is immutable after construction (value copies only). */
        ResolvedServingCapacity(const ResolvedServingCapacity &) = default;
        ResolvedServingCapacity(ResolvedServingCapacity &&) = default;
        ResolvedServingCapacity &operator=(const ResolvedServingCapacity &) = delete;
        ResolvedServingCapacity &operator=(ResolvedServingCapacity &&) = delete;

    private:
        /** @brief Checked private mint: SAME structural invariants as resolved
         *         admission, computed in WIDENED 64-bit arithmetic (S+Q can never
         *         overflow). Only the executor (device-free binding) and the
         *         isolated device-free test issuer are friends; there is NO public
         *         resolved-capacity mint. Production admission still uses
         *         resolveServingCapacity (authenticated). */
        static ResolvedServingCapacity fromComponentsChecked(int resident_slots,
                                                             int response_leases,
                                                             int queue_capacity);
        friend class SerializedInferenceExecutor;
        friend struct ServingCapacityTestIssuer;
        /** @brief Only resolveServingCapacity may construct a resolved result. */
        constexpr explicit ResolvedServingCapacity(int resident_slots, int response_leases, int queue_capacity) noexcept
            : resident_slots_(resident_slots), response_leases_(response_leases), queue_capacity_(queue_capacity)
        {
        }

        friend ResolvedServingCapacity resolveServingCapacity(const ServingCapacityRequest &,
                                                              const ServingCapacityCapability &);

        int resident_slots_;
        int response_leases_;
        int queue_capacity_;
    };

    /**
     * @brief Resolve one immutable serving capacity from intent and the quality envelope.
     *
     * The request is exact: it is validated against the invariant envelope
     * and the capability, and is rejected with `ServingCapacityUnqualified`
     * when the envelope cannot serve it — never silently reduced.
     *
     * @param request Immutable request.
     * @param capability Qualified envelope of the installed implementation.
     * @return Immutable resolved ownership counts.
     * @throws std::invalid_argument For a structurally invalid, overflowed request.
     * @throws ServingCapacityUnqualified For valid intent the envelope cannot serve.
     */
    ResolvedServingCapacity resolveServingCapacity(const ServingCapacityRequest &request,
                                                   const ServingCapacityCapability &capability);
    /**
     * @brief Typed control-plane headroom above the accepted response leases.
     *
     * The HTTP listener needs one worker per accepted response that may be
     * mid-publication, plus bounded headroom so control-plane requests
     * (discovery, passive /stats) are never starved by generation traffic.
     * This is the single authority for the pool width; callers must not keep a
     * second arithmetic rule (the former "capacity + 2" ad hoc expression).
     */
    inline constexpr int kDefaultServingHttpControlHeadroom = 2;

    /**
     * @brief HTTP serving pool width derived from the typed serving capacity.
     *
     * @param capacity Resolved serving capacity (R already envelope-checked).
     * @param control_headroom Bounded control-plane headroom (default 2).
     * @return R + control_headroom.
     * @throws std::invalid_argument For a non-positive headroom.
     */
    [[nodiscard]] int servingHttpWorkerCount(
        const ResolvedServingCapacity &capacity,
        int control_headroom = kDefaultServingHttpControlHeadroom);

    /**
     * @brief Resolve intent against the installed implementation.
     *
     * The request is exact against the continuous-batching envelope: running
     * requests are served by OrchestrationRunner's serving rows and response
     * buffers by the detached per-request mailboxes, so the envelope adds no
     * count limit of its own — the runner's PMA admission (KV and serving-pool
     * bytes) is the physical bound, and unsupported runner topologies fail at
     * serving startup.
     */
    ResolvedServingCapacity resolveInstalledServingCapacity(const ServingCapacityRequest &request);
} // namespace llaminar2
