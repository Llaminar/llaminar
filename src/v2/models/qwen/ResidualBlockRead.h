/**
 * @file ResidualBlockRead.h
 * @brief Single-use read/write pairing for Qwen4Exp widened residual trunks.
 *
 * A widened residual trunk (4H copies of the hidden state) is read before each
 * block and written after it using Qwen4Exp's low-rank gated mixer
 * (`Qwen4ExpHyperconnectionBuilder::BlockRead`). The capability is move-only
 * and consumed exactly once by the paired write.
 */
#pragma once

#include "../../execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"

#include <string>
#include <utility>

namespace llaminar2
{
/** @brief Single-use residual-trunk read capability for Qwen4Exp. */
class ResidualBlockRead final
{
public:
    explicit ResidualBlockRead(Qwen4ExpHyperconnectionBuilder::BlockRead &&read) : value_(std::move(read)) {}
    ResidualBlockRead(ResidualBlockRead &&) noexcept = default;
    ResidualBlockRead(const ResidualBlockRead &) = delete;
    ResidualBlockRead &operator=(const ResidualBlockRead &) = delete;
    ResidualBlockRead &operator=(ResidualBlockRead &&) = delete;

    /** @brief Producer of the compute-width block input. */
    const std::string &terminal() const noexcept { return value_.terminal(); }
    /** @brief Mutable access for the paired write. */
    Qwen4ExpHyperconnectionBuilder::BlockRead &value() noexcept { return value_; }

private:
    Qwen4ExpHyperconnectionBuilder::BlockRead value_;
};
} // namespace llaminar2
