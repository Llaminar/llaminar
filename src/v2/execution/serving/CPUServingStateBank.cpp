/**
 * @file CPUServingStateBank.cpp
 * @brief Admission, addressing and copies of the flat request state bank.
 */
#include "execution/serving/CPUServingStateBank.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
    std::size_t CPUServingStateBank::physicalBytes(std::span<const std::size_t> regions, int seats)
    {
        if (regions.empty() || seats <= 0)
            throw std::invalid_argument("Serving state needs at least one region and one seat");
        std::size_t left = std::numeric_limits<std::size_t>::max() / sizeof(float) / static_cast<std::size_t>(seats);
        for (const auto floats : regions)
        {
            if (!floats) throw std::invalid_argument("A serving state region cannot be empty");
            if (floats > left) throw std::overflow_error("Serving state size overflows");
            left -= floats;
        }
        std::size_t total = 0;
        for (const auto floats : regions) total += floats;
        return total * static_cast<std::size_t>(seats) * sizeof(float);
    }

    CPUServingStateBank::CPUServingStateBank(std::vector<std::size_t> regions, int seats, DeviceId device,
                                             PhysicalMemoryAuthority &authority)
    {
        if (!device.is_cpu())
            throw std::invalid_argument("The serving state bank is CPU-owned");
        const auto bytes = physicalBytes(regions, seats);
        lease_ = authority.claimNewAllocation(device, PhysicalMemoryOwner::RecurrentLiveState, bytes);
        for (const auto floats : regions)
        {
            offsets_.push_back(seat_floats_);
            seat_floats_ += floats;
        }
        regions_ = std::move(regions);
        seats_ = seats;
        values_.resize(bytes / sizeof(float));
        resetAll();
    }

    float *CPUServingStateBank::region(int seat, std::size_t index)
    {
        if (!valid(seat)) throw std::out_of_range("Serving state seat is outside the admitted range");
        return values_.data() + static_cast<std::size_t>(seat) * seat_floats_ + offsets_.at(index);
    }

    bool CPUServingStateBank::copySeat(int seat, std::span<float> image) const noexcept
    {
        if (!valid(seat) || image.size() != seat_floats_) return false;
        std::copy_n(values_.data() + static_cast<std::size_t>(seat) * seat_floats_, seat_floats_, image.data());
        return true;
    }

    bool CPUServingStateBank::loadSeat(int seat, std::span<const float> image) noexcept
    {
        if (!valid(seat) || image.size() != seat_floats_) return false;
        std::copy(image.begin(), image.end(), values_.data() + static_cast<std::size_t>(seat) * seat_floats_);
        return true;
    }

    bool CPUServingStateBank::resetSeat(int seat) noexcept
    {
        if (!valid(seat)) return false;
        std::fill_n(values_.data() + static_cast<std::size_t>(seat) * seat_floats_, seat_floats_, 0.0f);
        return true;
    }

    void CPUServingStateBank::resetAll() noexcept { std::fill(values_.begin(), values_.end(), 0.0f); }
} // namespace llaminar2
