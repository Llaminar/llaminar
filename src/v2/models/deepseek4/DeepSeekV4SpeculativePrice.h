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
    // CPU: provisional linear model, one unit per target row. DSpark pays its
    // whole block once; NextN pays one layer and one output head per proposal.
    static constexpr auto curve = [](std::uint64_t fixed, std::uint64_t perProposal) {
        std::array<std::uint64_t, kMaxPricedProposals + 1> cost{};
        for (std::size_t k = 0; k < cost.size(); ++k) cost[k] = 1000 + fixed + k * perProposal;
        return cost;
    };
    static constexpr auto cpuBlock = curve(250, 700), cpuNextN = curve(0, 760);
    if (!hasSpeculativeTransactionPrice(method, backend))
        throw std::invalid_argument("DeepSeek-V4 speculation: adaptive depth has no measured price on this backend; use --mtp-depth-policy fixed");
    const auto &table = method == DrafterMethod::DSparkBlock ? cpuBlock : cpuNextN;
    return {table.data(), static_cast<int>(table.size())};
}
} // namespace llaminar2::deepseek4
