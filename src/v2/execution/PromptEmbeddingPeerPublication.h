/**
 * @file PromptEmbeddingPeerPublication.h
 * @brief Rooted native-TP publication of one request's prompt-embedding rows.
 *
 * Under dense tensor parallelism every participant's text graph reads its own
 * admitted prompt-embedding bank, but the vision tower exists exactly once, on
 * the original continuation GPU (participant 0). Request admission therefore
 * runs one explicit rooted collective on each member's exact admission stream:
 *
 *  - the producer (root) encodes the live compact rows into its bank, publishes
 *    that write, joins it, and enters the rooted broadcast as the sender;
 *  - every consumer enters the same broadcast with the identical FP32 element
 *    count, receiving only `rowCount * width` live floats into its bank;
 *  - each member writes its own position map (host staged words) and publishes
 *    both roots through TransferEngine before its admission readiness event.
 *
 * The plan below is the fail-closed admission contract. It is a pure function
 * of the request payload and the sealed route, so every member derives the same
 * verdict and either all enter the collective with one shape and root, or none
 * does. A request without live rows (text, cleared map, full warm restore)
 * plans no transfer on any member: no tower, no collective, only the map
 * clear. Host rows are never uploaded or copied between members under TP.
 *
 * Ownership: the route borrows the participant's LocalTP context; the bank
 * roots are the participant's PMA-admitted arena roots. Nothing here
 * allocates, synchronizes, or reads device state.
 */
#pragma once

#include "PromptEmbeddingRows.h"
#include "../backends/DeviceId.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>

namespace llaminar2
{
class ILocalTPContext;

/** @brief Sealed native-TP route by which one participant's bank receives request rows. */
struct PromptEmbeddingPeerRoute
{
    ILocalTPContext *context = nullptr; ///< Original LocalTP communicator of the dense roster.
    int participant = -1;               ///< This member's index in the roster.
    int participants = 0;               ///< Roster size (== context degree, checked at construction).
    int root = 0;                       ///< Producer member: the original continuation GPU.
    DeviceId root_device;               ///< Exact device whose tower encodes the rows once.
    DeviceId device;                    ///< Exact device owning this member's bank.
};

/** @brief This member's leg of the rooted publication. */
enum class PromptEmbeddingPeerRole : std::uint8_t
{
    Producer, ///< Encodes with the original tower, then sends.
    Consumer, ///< Receives the producer's live rows into its own bank.
};

/** @brief One member's validated transfer: identical shape and root on every member. */
struct PromptEmbeddingPeerTransfer
{
    PromptEmbeddingPeerRole role = PromptEmbeddingPeerRole::Consumer;
    int root = 0;              ///< Rooted broadcast source member.
    std::size_t rows = 0;      ///< Live compact bank rows of the request.
    std::size_t elements = 0;  ///< FP32 elements broadcast: rows * width (never bank capacity).

    /** @return Exact bytes this member sends or receives. */
    [[nodiscard]] std::size_t bytes() const noexcept { return elements * sizeof(float); }
};

/**
 * @brief Validate a request against the sealed route and plan this member's leg.
 * @param route Sealed route of this participant.
 * @param rows Staged (compact suffix) payload, or null for a text request.
 * @param bank_width Admitted bank row width (d_model).
 * @param bank_row_capacity Admitted bank rows.
 * @return The member's transfer, or nullopt when the request has no live rows.
 * @throws std::invalid_argument For a malformed route, a host-row payload, a
 *         producer that is not the original continuation tower, a width or
 *         capacity mismatch, or images the producer rejects.
 * @details Deterministic in its inputs, which every member shares, so a
 * rejection happens on all members before any of them enqueues work.
 */
[[nodiscard]] inline std::optional<PromptEmbeddingPeerTransfer> planPromptEmbeddingPeerTransfer(
    const PromptEmbeddingPeerRoute &route, const PromptEmbeddingRows *rows, int bank_width,
    std::size_t bank_row_capacity)
{
    if (!route.context || route.participants < 2 || route.participant < 0 || route.participant >= route.participants ||
        route.root < 0 || route.root >= route.participants || !route.root_device.is_gpu() || !route.device.is_gpu() ||
        (route.participant == route.root) != (route.device == route.root_device))
        throw std::invalid_argument("Prompt-embedding peer route is not one sealed native TP roster member");
    if (bank_width <= 0 || bank_row_capacity == 0)
        throw std::invalid_argument("Prompt-embedding peer route has no admitted bank");
    if (!rows)
        return std::nullopt;
    if (!rows->valid() || rows->width != bank_width)
        throw std::invalid_argument("Prompt-embedding peer rows are malformed or have a foreign width");
    if (rows->source() != PromptEmbeddingRowSource::Device)
        throw std::invalid_argument("Dense TP prompt images are produced only by the original device tower; host rows are rejected");
    const auto &device_rows = *rows->device_rows;
    if (device_rows.encoder->device() != route.root_device)
        throw std::invalid_argument("Prompt-embedding producer " + device_rows.encoder->device().toString() +
                                    " is not the original continuation tower on " + route.root_device.toString());
    device_rows.encoder->validate(device_rows.images);
    const std::size_t count = rows->rowCount();
    if (count > bank_row_capacity)
        throw std::invalid_argument("Prompt-embedding peer rows exceed the admitted bank");
    if (count == 0)
        return std::nullopt;
    if (count > std::numeric_limits<std::size_t>::max() / static_cast<std::size_t>(bank_width) / sizeof(float))
        throw std::invalid_argument("Prompt-embedding peer transfer overflows");
    return PromptEmbeddingPeerTransfer{
        .role = route.participant == route.root ? PromptEmbeddingPeerRole::Producer : PromptEmbeddingPeerRole::Consumer,
        .root = route.root,
        .rows = count,
        .elements = count * static_cast<std::size_t>(bank_width)};
}
} // namespace llaminar2
