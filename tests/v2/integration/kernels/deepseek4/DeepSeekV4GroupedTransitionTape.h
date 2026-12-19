#pragma once
/** @file DeepSeekV4GroupedTransitionTape.h
 * @brief Device-free test oracle for the grouped BF16 CTA stripe schedule.
 */
#include "kernels/common/MoEGroupedDirectory.h"
#include <algorithm>
#include <array>
#include <span>
#include <optional>
#include <vector>

namespace llaminar2::test::grouped_transition
{
inline constexpr unsigned experts = 256, topK = 6, capacity = 256, wgRows = 64, ticketRows = 3 * wgRows;
inline constexpr unsigned singleRows = 64, pairedRows = 65;
inline constexpr std::array<unsigned, 2> stripes{8, 16};

inline auto histogram(std::span<const int> routes, unsigned rows)
{
    std::array<int, experts> counts{};
    for (const int e : routes.first(rows * topK)) ++counts.at(e);
    return counts;
}

inline std::vector<std::uint32_t> directory(const std::array<int, experts> &counts)
{
    std::vector<std::uint32_t> result;
    for (unsigned e = 0; e < experts; ++e)
        for (unsigned first = 0; first < static_cast<unsigned>(counts[e]); first += ticketRows)
            result.push_back(e | (first << moe_grouped_directory::kExpertBits));
    return result;
}

/** @brief Find same-phase P,S,P, optionally producing the flat ticket witnesses. */
inline bool alternates(std::span<const std::uint32_t> words, const std::array<int, experts> &counts,
                       unsigned grid, unsigned width, std::array<unsigned, 3> *witness = nullptr)
{
    if (!grid || !width) return false;
    const auto live = [&](unsigned t) {
        const auto word = words[t / width];
        const auto first = word >> moe_grouped_directory::kExpertBits;
        return std::min(ticketRows, static_cast<unsigned>(counts.at(word & moe_grouped_directory::kExpertMask)) - first);
    };
    const auto extent = words.size() * width;
    for (unsigned cta = 0; cta < grid; ++cta)
        for (unsigned t = cta; t + 2 * grid < extent; t += grid)
            if (live(t) == pairedRows && live(t + grid) == 1 && live(t + 2 * grid) == pairedRows)
            {
                if (witness) *witness = {t, t + grid, t + 2 * grid};
                return true;
            }
    return false;
}

inline constexpr unsigned hidden = 4096, threads = 384;
inline constexpr unsigned minStride = stripes.back() / 2 + 1;
inline constexpr unsigned maxStride = (singleRows * hidden / 4 + threads - 1) / threads;

/** @brief Exact common-tape domain within the 64-row saturated grid bound.
 * Two stripe boundaries need a ticket separation of at least width+1.
 * For stride 8u the narrow endpoint distance is 2u, the wide distance u.
 * Equal starts or ends make a wide endpoint the narrow midpoint. Sharing
 * opposite ends needs at least 3u+1 words; three 65-row pins allow only 198
 * words (390 assignments minus 3*64). Using four pins allows only 134
 * words but needs 2u+1. Both are impossible from u=67 onward. Off-resonance
 * and the remaining strides are constructively covered by makeTape's search.
 * Above maxStride the four-column HC/fold lanes do not prove a common saturated grid.
 */
inline constexpr bool supportsStride(unsigned grid) noexcept
{
    constexpr unsigned maxWordsWithFourPins = pairedRows * topK - 4 * (pairedRows - 1);
    const unsigned narrow = stripes.front();
    return grid >= minStride && grid <= maxStride &&
        (grid % narrow != 0 || 2 * (grid / narrow) + 1 <= maxWordsWithFourPins);
}

/** @brief Construct both witnesses in one ascending, gap-free directory. */
inline std::optional<std::vector<int>> makeTape(unsigned grid)
{
    if (!supportsStride(grid)) return std::nullopt;
    using Triple = std::array<unsigned, 3>;
    const auto candidates = [grid](unsigned width) {
        std::vector<Triple> result;
        for (unsigned t = 0; t + 2 * grid < experts * width; ++t)
        {
            const Triple triple{t / width, (t + grid) / width, (t + 2 * grid) / width};
            if (triple[0] < triple[1] && triple[1] < triple[2] &&
                (result.empty() || result.back() != triple)) result.push_back(triple);
        }
        return result;
    };
    const auto narrow = candidates(stripes[0]), wide = candidates(stripes[1]);
    for (const auto &a : narrow)
        for (const auto &b : wide)
        {
            if (a[0] == b[1] || a[2] == b[1] || b[0] == a[1] || b[2] == a[1]) continue;
            std::array pins{a[0], a[2], b[0], b[2]};
            std::sort(pins.begin(), pins.end());
            const auto end = std::unique(pins.begin(), pins.end());
            const unsigned heavy = end - pins.begin();
            const unsigned lightPerRow = topK - heavy;
            // Each heavy consumes 65 assignments but contributes one directory
            // word. Need enough light assignments to fill all preceding words.
            const unsigned entries = std::min(experts, heavy + pairedRows * lightPerRow);
            if (std::max(a[2], b[2]) >= entries) continue;
            std::vector<int> light, repeat, routes;
            for (unsigned e = 0; e < entries; ++e)
                if (!std::binary_search(pins.begin(), end, e))
                {
                    light.push_back(e);
                    if (e != a[1] && e != b[1]) repeat.push_back(e);
                }
            for (unsigned row = 0; row < capacity; ++row)
            {
                routes.insert(routes.end(), pins.begin(), end);
                for (unsigned k = 0; k < lightPerRow; ++k)
                {
                    const unsigned i = row * lightPerRow + k;
                    if (i < light.size()) routes.push_back(light[i]);
                    else
                    {
                        auto j = (i - light.size()) % repeat.size();
                        while (std::find(routes.end() - (heavy + k), routes.end(), repeat[j]) != routes.end())
                            j = (j + 1) % repeat.size();
                        routes.push_back(repeat[j]);
                    }
                }
            }
            return routes;
        }
    // An in-domain construction failure is a regression, not reduced coverage.
    return std::nullopt;
}
} // namespace llaminar2::test::grouped_transition
