/**
 * @file JoinedServingSeatState.h
 * @brief Fixed-size state of serving seats that lies in more than one place.
 *
 * A model can keep part of the state of a request in a bank of its own and part
 * in tensors of its graph's arena. Saving, restoring and clearing a seat treat
 * both as one state.
 */
#pragma once

#include "ServingSeatState.h"

namespace llaminar2
{
    /** @brief The same piece of state of every seat, in one tensor of the arena. */
    struct ServingSeatPiece
    {
        float *first = nullptr;  ///< Of seat 0.
        std::size_t floats = 0;  ///< Of one seat.
        std::size_t stride = 0;  ///< From one seat to the next.
        float empty = 0.0f;      ///< Value of every element for a request without tokens.
    };

    class JoinedServingSeatState final : public IServingSeatState
    {
    public:
        /** @param bank Keeps the rest of the state; it outlives this object, as the arena does. */
        JoinedServingSeatState(IServingSeatState &bank, std::vector<ServingSeatPiece> pieces);

        int seats() const noexcept override { return bank_.seats(); }
        std::size_t seatFloats() const noexcept override;
        bool copySeat(int seat, std::span<float> image) const noexcept override;
        bool loadSeat(int seat, std::span<const float> image) noexcept override;
        bool resetSeat(int seat) noexcept override;
        void resetAll() noexcept override;
        std::vector<std::uint64_t> layoutIdentity() const override;

    private:
        IServingSeatState &bank_;
        std::vector<ServingSeatPiece> pieces_;
    };
} // namespace llaminar2
