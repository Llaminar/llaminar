/**
 * @file MoERoutedExpertStartupSeeding.h
 * @brief Live multi-domain startup seeding and routing-prior I/O (Track 72B).
 *
 * Consumes a validated versioned multi-domain routing prior JSON (either
 * explicitly configured or discovered as a model-adjacent sidecar) after
 * `MoEOverlayCapacityResolver::installResolvedQuotas()` resolves exact
 * per-layer hot-tier capacities `C_l`, and invokes
 * `MoERoutedExpertPlacementPlanner::buildMultiDomainStartupLayerOrderOverrides()`
 * to populate `MoERoutedExpertPlacementPlan::initial_layer_order_overrides`
 * before epoch-one placements are frozen.
 *
 * Works uniformly across `TieredOverlay` (`StaticById` and initial
 * `RoutedTierRebalanced` / `Dynamic`), `GPU+CPU` hybrid overlays, and
 * multi-stage `MoEPipeline` stages while preserving strict `0-ULP` arithmetic
 * equivalence, rank symmetry, and zero silent fallbacks.
 */

#pragma once

#include "DecodeExpertHistogram.h"
#include "MoERoutedExpertPlacementPlanner.h"
#include "MoERoutedExpertStartupSeedingConfig.h"
#include "execution/config/RuntimeConfig.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace llaminar2
{
    inline constexpr const char *kMoERoutedExpertRoutingPriorSchemaKind =
        "llaminar.moe-routing-prior";
    inline constexpr int kMoERoutedExpertRoutingPriorSchemaVersion = 1;

    /** @brief Provenance of a resolved multi-domain routing prior path. */
    enum class MoERoutedExpertStartupSeedingSource : uint8_t
    {
        None = 0,         ///< No explicit prior or model-adjacent sidecar found (or disabled).
        ExplicitPath = 1, ///< Explicitly configured via CLI/YAML/config document.
        ModelSidecar = 2, ///< Automatically discovered validated sidecar in the model directory.
    };

    inline const char *moeRoutedExpertStartupSeedingSourceToString(
        MoERoutedExpertStartupSeedingSource source) noexcept
    {
        switch (source)
        {
        case MoERoutedExpertStartupSeedingSource::None:
            return "none";
        case MoERoutedExpertStartupSeedingSource::ExplicitPath:
            return "explicit";
        case MoERoutedExpertStartupSeedingSource::ModelSidecar:
            return "model_sidecar";
        default:
            return "unknown";
        }
    }

    /**
     * @brief Validated multi-domain routing frequency prior (`llaminar.moe-routing-prior.v1`).
     *
     * Every domain stores exact row-major `[num_layers][num_experts]` finite
     * non-negative scores starting at @ref first_model_layer.
     */
    struct MoERoutedExpertRoutingPrior
    {
        int first_model_layer = 0;
        int num_layers = 0;
        int num_experts = 0;
        std::vector<MoERoutedExpertDomainSeedEvidence> domains;
        /// Deterministic 64-bit FNV-1a fingerprint of canonical parsed values.
        uint64_t content_fingerprint = 0;
    };

    /** @brief Resolved routing prior file path and provenance before loading. */
    struct ResolvedMoERoutedExpertRoutingPriorPath
    {
        std::string path;
        MoERoutedExpertStartupSeedingSource source =
            MoERoutedExpertStartupSeedingSource::None;
    };

    /** @brief Typed observability summary emitted when startup seeding runs. */
    struct MoERoutedExpertStartupSeedingSummary
    {
        bool applied = false;
        MoERoutedExpertStartupSeedingSource source =
            MoERoutedExpertStartupSeedingSource::None;
        MoERoutedExpertStartupSeedingPolicy policy =
            MoERoutedExpertStartupSeedingPolicy::BalancedDomainUnion;
        std::string resolved_prior_path;
        uint64_t content_fingerprint = 0;
        size_t domain_count = 0;
        size_t seeded_layers = 0;
        double avg_hot_capacity = 0.0;
        double avg_expected_pooled_hit_rate = 0.0;
        double avg_expected_baseline_hit_rate = 0.0;
        double min_domain_expected_hit_rate = 0.0;
        double min_domain_baseline_hit_rate = 0.0;
        double min_domain_oracle_ratio = 0.0;
    };

    /** @brief Empirical tier-0 hit-rate summary computed from a host-owned histogram. */
    struct MoEObservedTierZeroHitSummary
    {
        uint64_t total_activations = 0;
        uint64_t tier_zero_activations = 0;
        size_t layers_with_counts = 0;
        double hit_rate = 0.0;
    };

    /**
     * @brief Validate startup seeding and export configuration fields.
     * @param config Author-supplied startup seeding policy.
     * @param rebalance_mode Accompanying MoE rebalance runtime mode.
     * @return Empty vector if valid; otherwise user-facing diagnostic strings.
     */
    [[nodiscard]] std::vector<std::string> validateMoERoutedExpertStartupSeedingConfig(
        const MoERoutedExpertStartupSeedingConfig &config,
        MoERebalanceRuntimeMode rebalance_mode);

    /**
     * @brief Compute deterministic 64-bit FNV-1a content fingerprint over a validated prior.
     * @throws std::invalid_argument if geometry, weights, or scores are invalid.
     */
    [[nodiscard]] uint64_t computeMoERoutedExpertRoutingPriorFingerprint(
        const MoERoutedExpertRoutingPrior &prior);

    /**
     * @brief Serialize a validated multi-domain routing prior to strict JSON v1.
     * @throws std::invalid_argument for invalid geometry, duplicate/empty domain names,
     *         non-positive/non-finite weights, or negative/non-finite scores.
     */
    [[nodiscard]] std::string serializeMoERoutedExpertRoutingPrior(
        const MoERoutedExpertRoutingPrior &prior);

    /**
     * @brief Parse and strictly validate a multi-domain routing prior JSON document.
     * @throws std::invalid_argument on malformed JSON, unknown keys, wrong schema/version,
     *         mismatched dimensions, duplicate/empty domain names, or invalid weights/scores.
     */
    [[nodiscard]] MoERoutedExpertRoutingPrior deserializeMoERoutedExpertRoutingPrior(
        std::string_view document);

    /**
     * @brief Load and strictly validate a multi-domain routing prior from disk.
     * @throws std::runtime_error if the file cannot be opened or read.
     * @throws std::invalid_argument if the file fails strict schema validation.
     */
    [[nodiscard]] MoERoutedExpertRoutingPrior loadMoERoutedExpertRoutingPrior(
        const std::string &path);

    /**
     * @brief Atomically create or update one domain inside a routing prior JSON file.
     *
     * When @p path already exists, validates that its geometry (`first_model_layer`,
     * `num_layers`, `num_experts`) matches exactly and replaces (if @p domain.name
     * exists) or appends @p domain, then writes via temp-file + rename so partial
     * writes can never corrupt an existing calibration prior.
     */
    void upsertMoERoutedExpertRoutingPriorDomain(
        const std::string &path,
        int first_model_layer,
        int num_layers,
        int num_experts,
        const MoERoutedExpertDomainSeedEvidence &domain);

    /**
     * @brief Resolve the routing prior file path from explicit config or model sidecar.
     *
     * Precedence:
     * 1. If `config` has `mode == Disabled`: returns `std::nullopt`.
     * 2. If `config` has non-empty `prior_path`: returns `{prior_path, ExplicitPath}`
     *    without suppressing missing-file errors (caller fails fast on load).
     * 3. Otherwise searches `model_path`'s own directory in deterministic order:
     *    - `<dir>/<stem>.moe-routing-prior.json`
     *    - `<dir>/<sharded_base_stem>.moe-routing-prior.json` (stripping `-NNNNN-of-NNNNN`)
     *    - `<dir>/moe-routing-prior.json`
     *    Returns the first existing regular file with `ModelSidecar`, or `std::nullopt`.
     */
    [[nodiscard]] std::optional<ResolvedMoERoutedExpertRoutingPriorPath>
    resolveMoERoutedExpertRoutingPriorPath(
        std::string_view model_path,
        const std::optional<MoERoutedExpertStartupSeedingConfig> &config);

    /**
     * @brief Apply Track 72B multi-domain startup seeding to an unfrozen overlay plan.
     *
     * Populates `plan.initial_layer_order_overrides` for every overlapping layer
     * using exact capacity-resolved `hot_tier_capacity_per_layer` (`C_l`) from
     * the highest-priority routed tier. Leaves plans untouched when:
     * - `!plan.enabled`, `!plan.placements.empty()`, or `!plan.initial_layer_order_overrides.empty()`
     * - `plan.residency_policy` is `ExplicitMasks` or `Disabled`
     * - `plan.routed_tiers.size() < 2` (single-tier plan has no hot/cold boundary)
     * - startup seeding is `Disabled` or no prior path/sidecar resolves.
     *
     * Fails fast (throws `std::invalid_argument` / `std::runtime_error`) if a
     * resolved explicit or sidecar prior is unreadable, malformed, disagrees on
     * `num_experts`, has zero layer overlap with @p metadata, or lacks resolved
     * positive hot-tier capacity when `BalancedDomainUnion` is requested.
     */
    [[nodiscard]] MoERoutedExpertStartupSeedingSummary applyMoERoutedExpertStartupSeeding(
        MoERoutedExpertPlacementPlan &plan,
        const MoERoutedExpertModelMetadata &metadata,
        std::string_view model_path,
        const std::optional<MoERoutedExpertStartupSeedingConfig> &config);

    /**
     * @brief Compute empirical tier-0 hit rate over a host-owned histogram and frozen plan.
     */
    [[nodiscard]] MoEObservedTierZeroHitSummary computeObservedTierZeroHitRate(
        const DecodeExpertHistogram &histogram,
        const MoERoutedExpertPlacementPlan &plan,
        int main_inference_layer_count = -1);

    /**
     * @brief Export observed host-owned routing counts into a multi-domain prior file.
     *
     * Invoked only once at shutdown on the continuation authority rank when
     * `config.export_prior_path` is set. Exports main inference layers
     * (`[first_model_layer, main_inference_layer_count)`). Fails fast if the
     * histogram has zero recorded activations so an unpopulated topology never
     * emits a silent all-zero prior.
     */
    [[nodiscard]] MoEObservedTierZeroHitSummary exportMoERoutedExpertRoutingPriorFromHistogram(
        const DecodeExpertHistogram &histogram,
        const MoERoutedExpertPlacementPlan &plan,
        const MoERoutedExpertStartupSeedingConfig &config,
        int main_inference_layer_count = -1);

} // namespace llaminar2
