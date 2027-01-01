/**
 * @file MoERoutedExpertStartupSeedingConfig.h
 * @brief Setup-only multi-domain startup seeding and routing-prior export config (Track 72B).
 *
 * Kept separate from `RuntimeConfig.h` so setup-time placement seeding stays
 * decoupled from low-level GPU/CPU kernel headers and never forces kernel
 * recompilation or mixes startup policy with hot-path execution state.
 */

#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>

namespace llaminar2
{
    /**
     * @brief Multi-domain startup residency seeding mode (Track 72B).
     *
     * Controls how a validated multi-domain routing prior seeds epoch-one
     * `tier_0` expert membership after physical capacity resolution and before
     * `MoERoutedExpertPlacementPlanner::plan()` freezes concrete placements.
     */
    enum class MoERoutedExpertStartupSeedingMode : uint8_t
    {
        /**
         * Minimax balanced domain union (`1/D` per-domain quota floor plus
         * pooled mixture backfill), preserving Track 72 Theorem 2 worst-domain
         * guarantees across domains while keeping `0-ULP` arithmetic equivalence.
         */
        BalancedDomainUnion = 0,
        /**
         * Normalized weighted mixture `q_bar(e) = sum_d w_d * q^(d)(e)` with
         * deterministic ascending expert-ID tie-break.
         */
        PooledWeightedMixture = 1,
        /**
         * Explicitly disable startup seeding, including model-adjacent sidecar
         * auto-discovery, preserving raw ordinal `StaticById` startup order.
         */
        Disabled = 2,
    };

    inline const char *moeRoutedExpertStartupSeedingModeToString(
        MoERoutedExpertStartupSeedingMode mode)
    {
        switch (mode)
        {
        case MoERoutedExpertStartupSeedingMode::BalancedDomainUnion:
            return "balanced-domain-union";
        case MoERoutedExpertStartupSeedingMode::PooledWeightedMixture:
            return "pooled-weighted-mixture";
        case MoERoutedExpertStartupSeedingMode::Disabled:
            return "off";
        default:
            return "unknown";
        }
    }

    inline std::optional<MoERoutedExpertStartupSeedingMode>
    parseMoERoutedExpertStartupSeedingMode(const std::string &value)
    {
        std::string lower = value;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c)
                       { return static_cast<char>(std::tolower(c)); });
        std::replace(lower.begin(), lower.end(), '_', '-');

        if (lower == "balanced-domain-union" || lower == "balanced-union" ||
            lower == "minimax" || lower == "auto")
            return MoERoutedExpertStartupSeedingMode::BalancedDomainUnion;
        if (lower == "pooled-weighted-mixture" || lower == "pooled-mixture" ||
            lower == "pooled")
            return MoERoutedExpertStartupSeedingMode::PooledWeightedMixture;
        if (lower == "off" || lower == "disabled" || lower == "none" ||
            lower == "false")
            return MoERoutedExpertStartupSeedingMode::Disabled;
        return std::nullopt;
    }

    /**
     * @brief Setup-only multi-domain startup seeding and calibration export policy.
     *
     * Startup seeding consumes an explicit or model-adjacent validated routing
     * prior JSON after physical capacity quotas are installed and before
     * epoch-one concrete placements are frozen. Optional export writes observed
     * host-owned `DecodeExpertHistogram` counts once at shutdown without adding
     * hot-path transfers or host mirrors.
     */
    struct MoERoutedExpertStartupSeedingConfig
    {
        MoERoutedExpertStartupSeedingMode mode =
            MoERoutedExpertStartupSeedingMode::BalancedDomainUnion;
        /// Explicit multi-domain routing prior JSON path (empty permits sidecar discovery).
        std::string prior_path;
        /// Optional shutdown-time routing prior JSON export path (host-owned Observe/Dynamic only).
        std::string export_prior_path;
        /// Domain label recorded into @ref export_prior_path (required when exporting).
        std::string export_domain_name;
        /// Positive finite mixture weight recorded for @ref export_domain_name.
        double export_domain_weight = 1.0;
        /// Optional idle-between-requests periodic export interval in seconds (0 = shutdown only).
        double export_interval_seconds = 0.0;

        bool operator==(const MoERoutedExpertStartupSeedingConfig &) const = default;
    };

    /**
     * @brief Decide whether a periodic idle-between-requests routing-prior export is due.
     *
     * Never writes when periodic export is disabled (`interval_seconds <= 0`), when no
     * new routed activations have been observed since the last export, or before
     * `interval_seconds` have elapsed since startup / the previous export.
     */
    [[nodiscard]] inline bool moeRoutedExpertPeriodicExportDue(
        double interval_seconds,
        double elapsed_seconds,
        uint64_t current_activations,
        uint64_t last_exported_activations) noexcept
    {
        if (!(interval_seconds > 0.0) || !(elapsed_seconds >= interval_seconds))
            return false;
        return current_activations > last_exported_activations;
    }

} // namespace llaminar2
