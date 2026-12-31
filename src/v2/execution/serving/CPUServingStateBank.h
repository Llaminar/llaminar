/**
 * @file CPUServingStateBank.h
 * @brief Fixed-size request state of a model that lays it out itself.
 */
#pragma once

#include "execution/serving/ServingSeatState.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "tensors/AlignedVector.h"

#include <cstddef>
#include <span>
#include <vector>

namespace llaminar2
{
    /** @brief One zero-initialized array per region and seat, all in one admitted allocation. */
    class CPUServingStateBank final : public IServingSeatState
    {
    public:
        /**
         * @param regions FP32 extent of every region, in the order the model declares.
         * @param seats Requests that run at the same time.
         * @param device CPU participant that executes the graph.
         * @param authority Admits the bytes on the RecurrentLiveState line.
         */
        CPUServingStateBank(std::vector<std::size_t> regions, int seats, DeviceId device,
                            PhysicalMemoryAuthority &authority);

        /** @return Bytes that the bank claims. */
        static std::size_t physicalBytes(std::span<const std::size_t> regions, int seats);

        /** @return One region of one seat. */
        float *region(int seat, std::size_t index);

        int seats() const noexcept override { return seats_; }
        std::size_t seatFloats() const noexcept override { return seat_floats_; }
        bool copySeat(int seat, std::span<float> image) const noexcept override;
        bool loadSeat(int seat, std::span<const float> image) noexcept override;
        bool resetSeat(int seat) noexcept override;
        void resetAll() noexcept override;
        std::vector<std::uint64_t> layoutIdentity() const override { return {regions_.begin(), regions_.end()}; }

    private:
        bool valid(int seat) const noexcept { return seat >= 0 && seat < seats_; }

        PhysicalMemoryAllocationLease lease_; ///< Declared first: released after the values are freed.
        std::vector<std::size_t> regions_, offsets_;
        std::size_t seat_floats_ = 0;
        int seats_ = 0;
        AlignedVector<float> values_;
    };
} // namespace llaminar2
