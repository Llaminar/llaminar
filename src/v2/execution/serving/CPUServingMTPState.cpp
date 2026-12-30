/**
 * @file CPUServingMTPState.cpp
 * @brief Claim, addressing and retirement of the pooled-serving MTP state bank.
 */
#include "execution/serving/CPUServingMTPState.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
    void CPUServingMTPGeometry::validate() const
    {
        if (seats <= 0 || verifier_rows <= 0 || residual_width <= 0)
            throw std::invalid_argument("Serving MTP state needs positive seat, row and width geometry");
    }

    std::size_t CPUServingMTPGeometry::pendingElements() const
    {
        validate();
        return static_cast<std::size_t>(verifier_rows) * static_cast<std::size_t>(residual_width);
    }

    std::size_t CPUServingMTPGeometry::physicalBytes() const
    {
        const auto per_seat = pendingElements();
        if (per_seat > std::numeric_limits<std::size_t>::max() / sizeof(float) / static_cast<std::size_t>(seats))
            throw std::overflow_error("Serving MTP state size overflows");
        return per_seat * sizeof(float) * static_cast<std::size_t>(seats);
    }

    CPUServingMTPState::CPUServingMTPState(const CPUServingMTPGeometry &geometry, DeviceId device,
                                           PhysicalMemoryAuthority &authority)
        : geometry_(geometry)
    {
        if (!device.is_cpu())
            throw std::invalid_argument("Serving MTP state bank is CPU-owned");
        const auto bytes = geometry.physicalBytes();
        // Claim before allocating: an allocation failure unwinds the lease,
        // and the ledger never shows storage that does not exist.
        lease_ = authority.claimNewAllocation(device, PhysicalMemoryOwner::RecurrentCheckpointState, bytes);
        const auto seats = static_cast<std::size_t>(geometry.seats);
        pending_.assign(seats * geometry.pendingElements(), 0.0f);
        pending_rows_.assign(seats, geometry.zeroStart() ? 1 : 0);
    }

    std::size_t CPUServingMTPState::checkedSeat(int seat) const
    {
        if (seat < 0 || seat >= geometry_.seats)
            throw std::invalid_argument("Serving MTP state seat is outside the admitted range");
        return static_cast<std::size_t>(seat);
    }

    void CPUServingMTPState::setPending(int seat, std::span<const float> source)
    {
        const auto index = checkedSeat(seat);
        const auto width = static_cast<std::size_t>(geometry_.residual_width);
        if (source.empty() || source.size() % width != 0 ||
            source.size() / width > static_cast<std::size_t>(geometry_.verifier_rows))
            throw std::invalid_argument("Serving MTP pending rows exceed the admitted verifier rows");
        std::copy(source.begin(), source.end(),
                  pending_.begin() + static_cast<std::ptrdiff_t>(index * geometry_.pendingElements()));
        pending_rows_[index] = static_cast<int>(source.size() / width);
    }

    void CPUServingMTPState::keepPending(int seat, int rows)
    {
        const auto index = checkedSeat(seat);
        if (rows < 0 || rows > pending_rows_[index])
            throw std::invalid_argument("Serving MTP state can keep only rows that are pending");
        pending_rows_[index] = rows;
    }

    std::span<const float> CPUServingMTPState::pending(int seat) const
    {
        const auto index = checkedSeat(seat);
        return std::span<const float>(pending_).subspan(index * geometry_.pendingElements(),
            static_cast<std::size_t>(pending_rows_[index]) * static_cast<std::size_t>(geometry_.residual_width));
    }

    int CPUServingMTPState::pendingRows(int seat) const
    {
        return pending_rows_[checkedSeat(seat)];
    }

    void CPUServingMTPState::resetSeat(int seat)
    {
        const auto index = checkedSeat(seat);
        pending_rows_[index] = geometry_.zeroStart() ? 1 : 0;
        std::fill_n(pending_.begin() + static_cast<std::ptrdiff_t>(index * geometry_.pendingElements()),
                    pending_rows_[index] * geometry_.residual_width, 0.0f);
    }

    ServingSeatPiece CPUServingMTPState::waitingRow() noexcept
    {
        return {.first = pending_.data(), .floats = static_cast<std::size_t>(geometry_.residual_width),
                .stride = static_cast<std::size_t>(geometry_.verifier_rows) * static_cast<std::size_t>(geometry_.residual_width)};
    }
} // namespace llaminar2
