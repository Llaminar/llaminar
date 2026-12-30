/**
 * @file UnlimitedServingSeats.h
 * @brief Seats with room for every request, for tests of the serving session alone.
 */
#pragma once

#include "execution/serving/PooledServingSlotOwner.h"

#include <functional>
#include <numeric>

namespace llaminar2::test
{
    class UnlimitedServingSeats : public IPooledServingSeats
    {
    public:
        /** Prompt tokens that a new request finds in the cache; none by default. */
        std::function<int(const PooledSeatRequest &)> restored;

        PooledAdmission admissionVerdict(int, int, std::string &) override { return PooledAdmission::Admit; }
        PooledSeatState open(const PooledSeatRequest &request, PooledServingObservation &seen, std::string &) override
        {
            if (restored) seen.restored_rows = restored(request);
            return PooledSeatState::Ready;
        }
        PooledSeatState resume(int, PooledServingObservation &, std::string &) override { return PooledSeatState::Ready; }
        std::vector<std::size_t> planStep(const std::vector<int> &slots, const std::vector<std::vector<int>> &) override
        {
            std::vector<std::size_t> all(slots.size());
            std::iota(all.begin(), all.end(), 0u);
            return all;
        }
        std::size_t prefillChunk(int, std::size_t, std::size_t chunk) const override { return chunk; }
        void publishTerminal(int, std::span<const float>) override {}
        bool retire(int, std::string &) override { return true; }
        std::string failure(int) const override { return {}; }
        PooledSuspensions suspensions() const override { return {}; }
        void poll() override {}
        bool ready() const override { return false; }
        bool busy() const override { return false; }
        void wait() const override {}
    };
} // namespace llaminar2::test
