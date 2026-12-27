/**
 * @file NativeCollectiveQualifiedLimits.h
 * @brief Conservative device memory of a native communicator, known before one exists.
 *
 * One row per backend with headroom, not per card or library build. It is checked before a communicator is created and it
 * prices candidates of the automatic placement. After creation the plan carries the observed amount instead.
 * A backend without a row has no measurement: it is not checked beforehand, and its observed amount is still planned.
 */
#pragma once

#include "collective/NativeCollectiveProcessMemory.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace llaminar2
{
    /** @brief Upper bytes on each card, with the digest of the measurement behind them. */
    struct NativeCollectiveQualifiedLimit final
    {
        DeviceType backend;
        std::size_t first_communicator_bytes;   ///< The first one of a process, for any number of cards.
        std::size_t first_pair_bytes;           ///< The first one of a process if it joins exactly two cards.
        std::size_t further_communicator_bytes; ///< Each one beside or after it.
        std::string_view evidence_sha256;
    };

    /**
     * Measured on two H100: 710 MiB for the first communicator, 292 MiB for a further one. More than two cards have no measurement,
     * so only a pair gets the closer bound.
     */
    inline constexpr std::array kNativeCollectiveQualifiedLimits{
        NativeCollectiveQualifiedLimit{
            .backend = DeviceType::CUDA,
            .first_communicator_bytes = std::size_t{1024} << 20,
            .first_pair_bytes = std::size_t{768} << 20,
            .further_communicator_bytes = std::size_t{512} << 20,
            .evidence_sha256 = "1811bdc4d55bcf6b56d2614b7bc18adc032f760b327c4e8b8957e7981e3f31e5"},
    };

    /**
     * @param only_pairs Every one of them joins exactly two cards.
     * @return The bound for @p created communicators that a card gets, or nothing without a measurement for its backend.
     */
    [[nodiscard]] constexpr std::optional<std::size_t> nativeCollectiveUpperBytes(
        DeviceType backend, std::size_t created, bool library_already_holds_memory = false, bool only_pairs = false)
    {
        for (const auto &row : kNativeCollectiveQualifiedLimits)
            if (row.backend == backend)
                return !created ? 0u
                    : (library_already_holds_memory ? row.further_communicator_bytes : only_pairs ? row.first_pair_bytes : row.first_communicator_bytes) +
                          (created - 1u) * row.further_communicator_bytes;
        return std::nullopt;
    }

    /**
     * @param communicators The cards of each communicator that one process will create and keep.
     * @return The bound for each card over all of its communicators. A group of one card, a group with a CPU and a backend
     *         without a measurement get no entry: the first two create no native communicator.
     */
    [[nodiscard]] inline std::vector<NativeCollectiveDeviceMemory> nativeCollectiveBounds(
        const std::vector<std::vector<DeviceId>> &communicators)
    {
        std::vector<NativeCollectiveDeviceMemory> cards; // Holds counts first.
        std::vector<DeviceId> wide;                      // Cards of a larger group: any of its communicators may come first.
        for (const auto &group : communicators)
        {
            if (group.size() < 2 || !std::all_of(group.begin(), group.end(), [](DeviceId d) { return d.is_gpu(); })) continue;
            for (const auto device : group)
            {
                if (!nativeCollectiveUpperBytes(device.type, 1)) continue;
                if (group.size() != 2) wide.push_back(device);
                const auto card = std::find_if(cards.begin(), cards.end(), [&](const auto &c) { return c.device == device; });
                if (card == cards.end()) cards.push_back({device, 1});
                else ++card->bytes;
            }
        }
        for (auto &card : cards)
            card.bytes = *nativeCollectiveUpperBytes(card.device.type, card.bytes, false, std::find(wide.begin(), wide.end(), card.device) == wide.end());
        return cards;
    }
}
