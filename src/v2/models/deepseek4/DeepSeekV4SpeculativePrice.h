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

#include "kernels/deepseek4/DeepSeekV4DSparkDepthPolicy.h"
#include "loaders/DrafterDirectory.h"

#include <array>
#include <cstdint>
#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @brief Largest K any price table covers. */
inline constexpr int kMaxPricedProposals = 15;

/** @brief The machine and drafter layout behind a cost curve. Rank resolution names it once, and the plan carries it. */
enum class SpeculativeCostCurve : std::uint8_t
{
    None,             ///< Nobody measured this placement. Only a fixed depth is available.
    CPU,              ///< Target and drafter on one CPU device.
    SplitOnCUDAPair,  ///< Two CUDA cards that share target and drafter. A whole drafter costs several times more and has no curve.
};

/** @return Whether adaptive depth has a measured cost curve for @p method on @p curve. */
[[nodiscard]] constexpr bool hasSpeculativeTransactionPrice(DrafterMethod, SpeculativeCostCurve curve) noexcept
{ return curve == SpeculativeCostCurve::CPU || curve == SpeculativeCostCurve::SplitOnCUDAPair; }

/**
 * @brief Return the static cost curve of one method.
 * @throws std::invalid_argument If no curve was measured for the combination.
 */
[[nodiscard]] inline DSparkVerificationPrice speculativeTransactionPrice(DrafterMethod method, SpeculativeCostCurve curve)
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
    // Two H100 NVL, UD-Q8_K_XL targets with BF16 drafters, microseconds: stage times of the captured graphs at fixed depths (Integration build with
    // stage clock, one prompt). Verifier passes of one to six rows take 5.75, 6.45, 7.39, 8.56, 10.01 and 11.05 ms; the one-row pass was seen twice.
    // Every entry adds the whole draft up to the automatic cap, publication and gaps: 1.35 ms for a DSpark block of five, 1.23 ms for two NextN
    // steps of 0.43 ms each. Entries above five continue with the mean step of the measured passes.
    static constexpr std::array<std::uint64_t, kMaxPricedProposals + 1> cudaPairBlock{
        7100, 7800, 8740, 9910, 11360, 12400, 13460, 14520,
        15580, 16640, 17700, 18760, 19820, 20880, 21940, 23000};
    static constexpr std::array<std::uint64_t, kMaxPricedProposals + 1> cudaPairNextN{
        6980, 7680, 8620, 9790, 11240, 12280, 13340, 14400,
        15460, 16520, 17580, 18640, 19700, 20760, 21820, 22880};
    if (!hasSpeculativeTransactionPrice(method, curve))
        throw std::invalid_argument("DeepSeek-V4 speculation: adaptive depth has no measured price on this placement; use --mtp-depth-policy fixed");
    const bool block = method == DrafterMethod::DSparkBlock;
    const auto &table = curve == SpeculativeCostCurve::CPU ? (block ? cpuBlock : cpuNextN) : (block ? cudaPairBlock : cudaPairNextN);
    return {table.data(), static_cast<int>(table.size())};
}
} // namespace llaminar2::deepseek4
