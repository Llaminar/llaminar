/**
 * @file JoinedServingSeatState.cpp
 * @brief Fixed-size state of serving seats that lies in more than one place.
 */
#include "JoinedServingSeatState.h"

#include <algorithm>
#include <stdexcept>

namespace llaminar2
{
    JoinedServingSeatState::JoinedServingSeatState(IServingSeatState &bank, std::vector<ServingSeatPiece> pieces)
        : bank_(bank), pieces_(std::move(pieces))
    {
        if (!std::ranges::all_of(pieces_, [](const auto &piece) {
                return piece.first && piece.floats && piece.stride >= piece.floats; }))
            throw std::invalid_argument("The state of a serving seat needs whole pieces that do not overlap");
        resetAll();
    }

    std::size_t JoinedServingSeatState::seatFloats() const noexcept
    {
        auto floats = bank_.seatFloats();
        for (const auto &piece : pieces_) floats += piece.floats;
        return floats;
    }

    bool JoinedServingSeatState::copySeat(int seat, std::span<float> image) const noexcept
    {
        if (seat < 0 || seat >= seats() || image.size() != seatFloats() ||
            !bank_.copySeat(seat, image.first(bank_.seatFloats())))
            return false;
        auto *out = image.data() + bank_.seatFloats();
        for (const auto &piece : pieces_)
            out = std::copy_n(piece.first + static_cast<std::size_t>(seat) * piece.stride, piece.floats, out);
        return true;
    }

    bool JoinedServingSeatState::loadSeat(int seat, std::span<const float> image) noexcept
    {
        if (seat < 0 || seat >= seats() || image.size() != seatFloats() ||
            !bank_.loadSeat(seat, image.first(bank_.seatFloats())))
            return false;
        const auto *in = image.data() + bank_.seatFloats();
        for (const auto &piece : pieces_)
        {
            std::copy_n(in, piece.floats, piece.first + static_cast<std::size_t>(seat) * piece.stride);
            in += piece.floats;
        }
        return true;
    }

    bool JoinedServingSeatState::resetSeat(int seat) noexcept
    {
        if (!bank_.resetSeat(seat)) return false;
        for (const auto &piece : pieces_)
            std::fill_n(piece.first + static_cast<std::size_t>(seat) * piece.stride, piece.floats, piece.empty);
        return true;
    }

    void JoinedServingSeatState::resetAll() noexcept
    {
        for (int seat = 0; seat < seats(); ++seat) (void)resetSeat(seat);
    }

    std::vector<std::uint64_t> JoinedServingSeatState::layoutIdentity() const
    {
        auto identity = bank_.layoutIdentity();
        for (const auto &piece : pieces_) identity.push_back(piece.floats);
        return identity;
    }
} // namespace llaminar2
