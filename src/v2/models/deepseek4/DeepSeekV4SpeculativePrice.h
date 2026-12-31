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
    SingleCUDA,       ///< Whole target and drafter on one CUDA card (ExactQ8 serving).
    SplitOnCUDAPair,  ///< Two CUDA cards that share target and drafter. A whole drafter costs several times more and has no curve.
};

/** @return Whether adaptive depth has a measured cost curve for @p method on @p curve. */
[[nodiscard]] constexpr bool hasSpeculativeTransactionPrice(DrafterMethod, SpeculativeCostCurve curve) noexcept
{ return curve == SpeculativeCostCurve::CPU || curve == SpeculativeCostCurve::SingleCUDA || curve == SpeculativeCostCurve::SplitOnCUDAPair; }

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
    // Single H100 80GB (ExactQ8 IQ1_S 43-layer target + BF16 DSpark drafter), microseconds.
    // Measured Release p=1 step times across K=1..5 (27.56, 30.45, 32.48, 34.83, 37.18 ms; K=0 adds 4.73 ms
    // draft+commit to the 20.08 ms M=1 target step; K>=6 continues the linear fit +2.405 ms/row).
    static constexpr std::array<std::uint64_t, kMaxPricedProposals + 1> cudaSingleBlock{
        24805, 27559, 30455, 32482, 34832, 37181, 39586, 41992,
        44397, 46802, 49208, 51613, 54019, 56424, 58830, 61235};
    static constexpr std::array<std::uint64_t, kMaxPricedProposals + 1> cudaSingleNextN{
        24000, 26750, 29650, 31680, 34030, 36380, 38785, 41190,
        43595, 46000, 48405, 50810, 53215, 55620, 58025, 60430};
    // Two H100 NVL, UD-Q8_K_XL targets with BF16 drafters, microseconds: stage times of the captured graphs at every fixed depth (60e728664, Integration
    // build with stage clock, one prompt per model). Verifier passes of one to six rows take 5.39, 6.00, 6.93, 8.04, 9.38 and 10.34 ms with DSpark, and up to
    // four rows 5.39, 5.97, 6.92 and 8.01 ms with NextN; the one-row pass was seen once, with NextN. Every entry adds the whole draft up to the automatic cap,
    // publication and gaps: 0.96 ms for a DSpark block of five, 0.74 ms for two NextN steps. NextN takes the passes of five and six rows from DSpark.
    // Entries above five continue with the mean step of the measured passes.
    static constexpr std::array<std::uint64_t, kMaxPricedProposals + 1> cudaPairBlock{
        6350, 6960, 7890, 9000, 10340, 11300, 12290, 13280,
        14270, 15260, 16250, 17240, 18230, 19220, 20210, 21200};
    static constexpr std::array<std::uint64_t, kMaxPricedProposals + 1> cudaPairNextN{
        6130, 6710, 7660, 8750, 10120, 11080, 12070, 13060,
        14050, 15040, 16030, 17020, 18010, 19000, 19990, 20980};
    if (!hasSpeculativeTransactionPrice(method, curve))
        throw std::invalid_argument("DeepSeek-V4 speculation: adaptive depth has no measured price on this placement; use --mtp-depth-policy fixed");
    const bool block = method == DrafterMethod::DSparkBlock;
    const auto &table = curve == SpeculativeCostCurve::CPU ? (block ? cpuBlock : cpuNextN)
        : curve == SpeculativeCostCurve::SingleCUDA ? (block ? cudaSingleBlock : cudaSingleNextN)
        : (block ? cudaPairBlock : cudaPairNextN);
    return {table.data(), static_cast<int>(table.size())};
}
} // namespace llaminar2::deepseek4
