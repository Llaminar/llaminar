/**
 * @file DeepSeekV4SpeculativePrice.h
 * @brief Measured relative transaction costs behind the adaptive verification depth.
 *
 * Entry K is the cost of one transaction that verifies K proposals: its draft
 * work, K + 1 target rows and the accepted-state publication. Only ratios
 * matter. The tables are compiled in, never measured at startup, so a seeded
 * request selects the same depths, and therefore the same tokens, on every run.
 */
#pragma once

#include "backends/DeviceType.h"
#include "kernels/deepseek4/DeepSeekV4DSparkDepthPolicy.h"
#include "loaders/DrafterDirectory.h"

#include <array>
#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @brief Largest K any price table covers. */
inline constexpr int kMaxPricedProposals = 15;

/** @return Whether adaptive depth has a cost curve for @p method on @p backend. */
[[nodiscard]] constexpr bool hasSpeculativeTransactionPrice(DrafterMethod, DeviceType backend) noexcept
{ return backend == DeviceType::CPU; }

/**
 * @brief Return the static cost curve of one method and backend.
 * @throws std::invalid_argument If no curve was measured for the combination.
 */
[[nodiscard]] inline DSparkVerificationPrice speculativeTransactionPrice(DrafterMethod method, DeviceType backend)
{
    // CPU: stage times of real layers at every fixed depth from zero to five on 32 AVX-512 cores, scaled to the 43-layer target
    // (docs/v2/projects/2026-12/DEEPSEEK_V4_SPECULATIVE_EVIDENCE.md). Entry zero still pays the draft that was not worth
    // verifying. Entries above five continue the linear fit of the measured ones.
    static constexpr std::array<std::uint64_t, kMaxPricedProposals + 1> cpuBlock{
        1000, 1090, 1230, 1345, 1601, 1701, 1848, 1995,
        2142, 2289, 2436, 2583, 2730, 2877, 3024, 3171};
    static constexpr std::array<std::uint64_t, kMaxPricedProposals + 1> cpuNextN{
        1000, 1129, 1449, 1651, 1987, 2200, 2451, 2702,
        2953, 3204, 3455, 3706, 3957, 4208, 4459, 4710};
    if (!hasSpeculativeTransactionPrice(method, backend))
        throw std::invalid_argument("DeepSeek-V4 speculation: adaptive depth has no measured price on this backend; use --mtp-depth-policy fixed");
    const auto &table = method == DrafterMethod::DSparkBlock ? cpuBlock : cpuNextN;
    return {table.data(), static_cast<int>(table.size())};
}
} // namespace llaminar2::deepseek4
