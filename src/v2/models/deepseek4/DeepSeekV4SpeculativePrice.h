/**
 * @file DeepSeekV4SpeculativePrice.h
 * @brief Cost-curve provenance behind adaptive speculative verification depth.
 *
 * CPU keeps a compiled-in static baseline (used when --deterministic disables live CPU
 * calibration). CUDA serving placements never hardcode per-GPU tables: they advertise
 * SpeculativeCostCurve::RuntimeCalibrated and measure their exact affine step cost ledger
 * once at runtime startup on whatever GPU(s), model weights, and quantization are live.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4DSparkDepthPolicy.h"
#include "loaders/DrafterDirectory.h"

#include <array>
#include <cstdint>
#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @brief Largest K any static CPU price table covers. */
inline constexpr int kMaxPricedProposals = 15;

/** @brief Cost-curve source for adaptive verification depth. Rank resolution names it once, and the plan carries it. */
enum class SpeculativeCostCurve : std::uint8_t
{
    None,               ///< No cost source for this placement. Only a fixed depth is available.
    CPU,                ///< Target and drafter on one CPU device (static deterministic baseline + optional live CPU calibration).
    RuntimeCalibrated,  ///< Homogeneous CUDA serving placement; measured once at startup on the live GPU(s).
};

/** @return Whether adaptive depth has a cost source (static CPU table or startup GPU calibration) for @p method on @p curve. */
[[nodiscard]] constexpr bool hasSpeculativeTransactionPrice(DrafterMethod, SpeculativeCostCurve curve) noexcept
{
    return curve == SpeculativeCostCurve::CPU || curve == SpeculativeCostCurve::RuntimeCalibrated;
}

/**
 * @brief Return the compiled-in static cost curve for CPU deterministic execution.
 * @throws std::invalid_argument If @p curve has no static table (including RuntimeCalibrated GPU placements,
 *         which calibrate their cost curve once at startup in the serving window).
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
    if (curve != SpeculativeCostCurve::CPU)
        throw std::invalid_argument("DeepSeek-V4 speculation: no static transaction price table for this placement "
            "(CUDA serving placements calibrate their cost curve at runtime startup)");
    const auto &table = method == DrafterMethod::DSparkBlock ? cpuBlock : cpuNextN;
    return {table.data(), static_cast<int>(table.size())};
}
} // namespace llaminar2::deepseek4
