/**
 * @file ServingSeatState.h
 * @brief The state of a serving request that does not grow with its context.
 *
 * Rows that a request keeps per token live in the pages of the pool. Whatever
 * has a fixed size per request, such as recurrent state, lives in one bank per
 * server with a place for every seat. The prefix cache copies complete seats:
 * such state cannot be rewound, so a prefix is reusable only where it was saved.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace llaminar2
{
    class IServingSeatState
    {
    public:
        virtual ~IServingSeatState() = default;

        /** @return Admitted seats. */
        virtual int seats() const noexcept = 0;
        /** @return FP32 extent of one complete seat. */
        virtual std::size_t seatFloats() const noexcept = 0;
        /** @brief Copy a committed seat. @return False on a wrong seat or extent. */
        virtual bool copySeat(int seat, std::span<float> image) const noexcept = 0;
        /** @brief Replace a seat with a copySeat() image. @return False, seat unchanged, on a wrong seat or extent. */
        virtual bool loadSeat(int seat, std::span<const float> image) noexcept = 0;
        /** @brief Give a seat the state of a request without tokens. @return False on a wrong seat. */
        virtual bool resetSeat(int seat) noexcept = 0;
        virtual void resetAll() noexcept = 0;
        /** @return What gives the values of an image their meaning; part of the identity of stored images. */
        virtual std::vector<std::uint64_t> layoutIdentity() const = 0;
    };
} // namespace llaminar2
