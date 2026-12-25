/**
 * @file IServingLowerTier.h
 * @brief RAM and disk below the page pool of a GPU, as its serving session uses them.
 *
 * The tier has a slot for each seat of the device. A slot holds the rows of its request that are in RAM: what an earlier
 * prompt left there, what the session has copied down since, or everything while the request is suspended. Rows are
 * exchanged through the page buffers of the device. All calls come from the thread of the session.
 */
#pragma once

#include <cstdint>
#include <span>
#include <string>

namespace llaminar2
{
struct ServingBatchRequest;
struct ServingPageBuffer;

class IServingLowerTier
{
public:
    enum class Opening
    {
        Ready,   ///< The slot holds what the tier has of the prompt.
        Waiting, ///< That comes from disk. Ask again with resume().
        Refused, ///< It cannot be read, for the reported reason.
    };
    /** @brief What a prompt can start with. */
    struct Found
    {
        std::uint32_t rows = 0;     ///< From its first token on, with recurrent state behind them if the model has any.
        bool whole = false;         ///< That is the whole prompt, and its last logits are there as well.
        std::string source = "-";   ///< "ram", or "disk" if any part came from there.
    };
    virtual ~IServingLowerTier() = default;

    /** @brief Open the slot of @p seat for a request, with the longest prefix that is in the tier. */
    virtual Opening open(int seat, const ServingBatchRequest &request, Found &found, std::string &error) = 0;
    virtual Opening resume(int seat, Found &found, std::string &error) = 0;
    /** @return Rows of the request in the slot, from the first on. */
    virtual std::uint32_t rows(int seat) const = 0;

    /**
     * @brief Copy rows for the device, from the start of a page on.
     * @param image Also the recurrent state behind the last row of the slot. @param logits Also those behind its prompt.
     */
    virtual bool read(int seat, std::uint32_t first, std::uint32_t rows, ServingPageBuffer &to, bool image, bool logits, std::string &error) = 0;
    /** @brief Take rows from the device. They start at a page that the slot has reached, and replace what it had from there on. */
    virtual bool write(int seat, std::uint32_t first, std::uint32_t rows, const ServingPageBuffer &from, std::string &error) = 0;
    /** @brief Take the recurrent state behind the last row of the slot. */
    virtual void writeState(int seat, std::span<const std::uint8_t> image) = 0;
    /** @brief Take the logits behind a prompt whose rows are all in the slot. */
    virtual void writeLogits(int seat, std::span<const float> logits) = 0;
    /**
     * @brief The device has the prompt, and the slot has what is worth keeping. Later requests can start with it, also
     * while this one runs. The slot may be empty afterwards; a request that is suspended later is copied anew.
     */
    virtual void publish(int seat) = 0;
    /** @brief The request has ended. What was published stays. */
    virtual void close(int seat) = 0;

    /** @brief Install finished disk work. */
    virtual void poll() = 0;
    /** @brief Block until poll() has something to do, or until no disk work is in progress. */
    virtual void wait() = 0;
};
} // namespace llaminar2
