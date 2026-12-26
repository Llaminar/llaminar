/**
 * @file SeatStateScope.h
 * @brief Recurrent state that is kept by seat, while a launch has its live requests in any seats.
 *
 * A serving step computes requests 0 to n - 1 of a captured body. Which seat each of them has is device
 * data and changes from step to step. While a stage records inside this scope, the kernels of recurrent
 * state read the seat of a request from the list and find its state there. Outside, request i owns state i.
 *
 * In a body with drafts they leave the state as it is and write a trace of each row, see ServingDraftTypes.h.
 */
#pragma once

#include <cstdint>

namespace llaminar2
{
/**
 * Rows up to which a piece of a prompt is computed by the kernels for several decode rows. The tests that compare those
 * kernels with single decodes cover this many.
 */
inline constexpr int kServingDecodeRows = 16;

class SeatStateScope final
{
public:
    /** @param seats Device list with the seat of each request in the body. Null changes nothing. */
    explicit SeatStateScope(const std::uint32_t *seats, bool drafts = false) noexcept : previous_(current_), previous_drafts_(drafts_) { if (seats) { current_ = seats; drafts_ = drafts; } }
    ~SeatStateScope() { current_ = previous_; drafts_ = previous_drafts_; }
    SeatStateScope(const SeatStateScope &) = delete;
    SeatStateScope &operator=(const SeatStateScope &) = delete;
    /** @return The list for launches on this thread, or null. */
    static const std::uint32_t *seats() noexcept { return current_; }
    /** @return Whether it is open which rows count. */
    static bool drafts() noexcept { return drafts_; }

private:
    const std::uint32_t *previous_;
    bool previous_drafts_;
    inline static thread_local const std::uint32_t *current_ = nullptr;
    inline static thread_local bool drafts_ = false;
};
} // namespace llaminar2
