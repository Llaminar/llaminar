/**
 * @file ServingCapacity.cpp
 * @brief Resolve and enforce the serving ownership-count envelope.
 *
 * These checks own admission counts and diagnostics, not memory reservations.
 * The physical-memory authority prices the resolved counts separately.
 */

#include "ServingCapacity.h"

#include <limits>

namespace llaminar2
{
    ServingCapacityUnqualified::ServingCapacityUnqualified(const std::string &message)
        : std::invalid_argument(message)
    {
    }

    ServingCapacityRequest ServingCapacityRequest::automatic() noexcept
    {
        return ServingCapacityRequest(ServingCapacityIntentKind::Automatic, 0, 0, 0);
    }

    ServingCapacityRequest ServingCapacityRequest::authored(int resident_slots, int response_leases,
                                                            int queue_capacity)
    {
        if (resident_slots <= 0)
            throw std::invalid_argument("Serving capacity resident slots must be positive");
        if (response_leases <= 0)
            throw std::invalid_argument("Serving capacity response leases must be positive");
        if (queue_capacity < 0)
            throw std::invalid_argument("Serving capacity queue capacity must be nonnegative");
        return ServingCapacityRequest(ServingCapacityIntentKind::Authored, resident_slots,
                                      response_leases, queue_capacity);
    }

    ServingCapacityCapability ServingCapacityQualificationOwner::installedEnvelope() noexcept
    {
        return ServingCapacityCapability(1, kDefaultServingResponsePool,
                                         kDefaultServingResponsePool - 1);
    }

    ServingCapacityCapability ServingCapacityQualificationOwner::continuousBatchingEnvelope() noexcept
    {
        constexpr int kAxis = std::numeric_limits<int>::max() / 4;
        return ServingCapacityCapability(kAxis, 2 * kAxis, kAxis);
    }

    bool ResolvedServingCapacity::fitsPreparingOrQueued(int preparing_or_queued) const
    {
        if (preparing_or_queued < 0)
            throw std::invalid_argument("Serving capacity preparing-or-queued counter must be nonnegative");
        return preparing_or_queued <= queue_capacity_;
    }

    bool ResolvedServingCapacity::fitsExecutionAttached(int execution_attached) const
    {
        if (execution_attached < 0)
            throw std::invalid_argument("Serving capacity execution-attached counter must be nonnegative");
        return execution_attached <= resident_slots_;
    }

    bool ResolvedServingCapacity::fitsResponseLeaseTotal(std::int64_t total) const
    {
        if (total < 0)
            throw std::invalid_argument("Serving capacity response total must be nonnegative");
        return total <= static_cast<std::int64_t>(response_leases_);
    }

    bool ResolvedServingCapacity::admits(int preparing_or_queued, int execution_attached,
                                         int detached_delivering) const
    {
        if (preparing_or_queued < 0 || execution_attached < 0 || detached_delivering < 0)
            throw std::invalid_argument("Serving capacity admission counters must be nonnegative");
        return fitsPreparingOrQueued(preparing_or_queued) && fitsExecutionAttached(execution_attached) &&
               fitsResponseLeaseTotal(static_cast<std::int64_t>(preparing_or_queued) +
                                      static_cast<std::int64_t>(execution_attached) +
                                      static_cast<std::int64_t>(detached_delivering));
    }

    ResolvedServingCapacity ResolvedServingCapacity::fromComponentsChecked(
        int resident_slots, int response_leases, int queue_capacity)
    {
        if (resident_slots < 1)
            throw std::invalid_argument("Resident slots must be at least 1");
        if (queue_capacity < 0)
            throw std::invalid_argument("Queue capacity must be nonnegative");
        const std::int64_t minimum = static_cast<std::int64_t>(resident_slots) + queue_capacity;
        if (static_cast<std::int64_t>(response_leases) < minimum)
            throw std::invalid_argument(
                "Response leases must cover resident + queue (R >= S + Q)");
        if (response_leases > kServingResponsePoolCeiling)
            throw std::invalid_argument(
                "Response leases exceed the installed ceiling (1024)");
        return ResolvedServingCapacity(resident_slots, response_leases, queue_capacity);
    }

    ResolvedServingCapacity resolveServingCapacity(const ServingCapacityRequest &request,
                                                  const ServingCapacityCapability &capability)
    {
        if (!capability.isSelfConsistent())
            throw std::logic_error("Serving capacity capability envelope is self-inconsistent");

        int resident = request.isAutomatic() ? capability.maxResidentSlots() : request.residentSlots();
        int responses = request.isAutomatic() ? capability.maxResponseLeases() : request.responseLeases();
        int queue = request.isAutomatic() ? capability.maxQueueCapacity() : request.queueCapacity();

        if (resident <= 0)
            throw std::invalid_argument("Resolved serving capacity resident slots must be positive");
        if (responses <= 0)
            throw std::invalid_argument("Resolved serving capacity response leases must be positive");
        if (queue < 0)
            throw std::invalid_argument("Resolved serving capacity queue capacity must be nonnegative");
        if (static_cast<std::int64_t>(responses) <
            static_cast<std::int64_t>(resident) + static_cast<std::int64_t>(queue))
            throw std::invalid_argument(
                "Resolved serving capacity response leases must cover resident slots plus queue capacity");

        if (resident > capability.maxResidentSlots())
            throw ServingCapacityUnqualified("Serving capacity resident slots " + std::to_string(resident) +
                                             " exceed the qualified envelope (" +
                                             std::to_string(capability.maxResidentSlots()) + ")");
        if (queue > capability.maxQueueCapacity())
            throw ServingCapacityUnqualified("Serving capacity queue capacity " + std::to_string(queue) +
                                             " exceeds the qualified envelope (" +
                                             std::to_string(capability.maxQueueCapacity()) + ")");
        if (responses > capability.maxResponseLeases())
            throw ServingCapacityUnqualified("Serving capacity response leases " + std::to_string(responses) +
                                             " exceed the qualified envelope (" +
                                             std::to_string(capability.maxResponseLeases()) + ")");

        return ResolvedServingCapacity(resident, responses, queue);
    }

    int servingHttpWorkerCount(const ResolvedServingCapacity &capacity, int control_headroom)
    {
        if (control_headroom <= 0)
            throw std::invalid_argument("Serving HTTP control headroom must be positive");
        if (control_headroom > std::numeric_limits<int>::max() - capacity.responseLeases())
            throw std::overflow_error("Serving HTTP pool width overflows int");
        return capacity.responseLeases() + control_headroom;
    }

    ResolvedServingCapacity resolveInstalledServingCapacity(const ServingCapacityRequest &request)
    {
        return resolveServingCapacity(request, request.isAutomatic()
                                                   ? ServingCapacityQualificationOwner::installedEnvelope()
                                                   : ServingCapacityQualificationOwner::continuousBatchingEnvelope());
    }
} // namespace llaminar2
