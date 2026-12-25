/**
 * @file DeepSeekV4SpeculativeTicket.h
 * @brief Host side of a speculative transaction whose target forward needs a CPU expert service.
 *
 * A homogeneous GPU target runs the whole request in one captured loop. With
 * CPU experts the host must arm the service before each target forward, so the
 * device publishes one small ticket per transaction. The ticket only selects a
 * retained forward: acceptance, state and output are decided on the device.
 */
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4
{
/** @brief Device words observed after a proposal or a commit. */
struct SpeculativeTicket
{
    bool healthy;      ///< The device controller reported no error.
    bool complete;     ///< The window ended; no forward may follow.
    int transactions;  ///< Transactions committed by this request.
    int committedRows; ///< Target rows committed by this request.
    int width;         ///< Rows of the next target forward, anchor included; zero if complete.
};

/** @brief Accept each ticket of one window exactly once and in order. */
class SpeculativeTicketCursor final
{
public:
    /**
     * @param retainedRows Largest retained target width.
     * @param transactions Transactions committed before this window.
     * @param committedRows Target rows committed before this window.
     */
    SpeculativeTicketCursor(int retainedRows, int transactions, int committedRows)
        : retained_(retainedRows), firstTransaction_(transactions), firstRow_(committedRows),
          transactions_(transactions), committed_(committedRows)
    {
        if (retainedRows <= 0 || transactions < 0 || committedRows < 0) fail("invalid window");
    }

    /**
     * @brief Authenticate the next ticket.
     * @return Width of the forward to launch, or zero when the window ended.
     * @throws std::runtime_error For an unhealthy, repeated, skipped or impossible ticket.
     */
    int accept(const SpeculativeTicket &ticket)
    {
        if (ended_) fail("ticket after the window ended");
        if (!ticket.healthy) fail("device controller reported an error");
        const int rows = ticket.committedRows - committed_;
        if (ticket.transactions != transactions_ + (width_ > 0 ? 1 : 0)) fail("transaction was repeated or skipped");
        // A transaction commits its anchor and the accepted prefix of the launched rows, never more.
        if (width_ > 0 ? rows < 1 || rows > width_ : rows != 0) fail("committed rows do not match the launched width");
        // A fresh or resumed window has output budget, so its first ticket always selects a forward.
        if (ticket.complete ? ticket.width != 0 || width_ == 0 : ticket.width < 1 || ticket.width > retained_)
            fail("selected width does not match the window state");
        transactions_ = ticket.transactions;
        committed_ = ticket.committedRows;
        width_ = ticket.width;
        ended_ = ticket.complete;
        return width_;
    }

    [[nodiscard]] bool ended() const noexcept { return ended_; }
    [[nodiscard]] int transactions() const noexcept { return transactions_; }
    [[nodiscard]] int committedRows() const noexcept { return committed_; }
    /** @return Transactions retired inside this window. */
    [[nodiscard]] int windowTransactions() const noexcept { return transactions_ - firstTransaction_; }
    /** @return Target rows committed inside this window; grows with every transaction. */
    [[nodiscard]] int windowRows() const noexcept { return committed_ - firstRow_; }

private:
    [[noreturn]] static void fail(const char *why)
    {
        throw std::runtime_error(std::string("DeepSeek-V4 speculative ticket: ") + why);
    }
    const int retained_, firstTransaction_, firstRow_;
    int transactions_, committed_, width_ = 0;
    bool ended_ = false;
};
} // namespace llaminar2::deepseek4
