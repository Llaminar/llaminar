/**
 * @file ModelContextConfig.h
 * @brief Metadata-time model source and rank-local weight ownership configuration.
 *
 * Optional predictor binding precedes WeightManager creation so every consumer
 * observes one immutable source inventory and the original main global identities.
 */
#pragma once

#include "ModelPayloadAccessPattern.h"
#include "SharedPredictorGGUFSource.h"
#include <optional>
#include "WeightManager.h"
#include "../utils/MPIContext.h"
#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{

    // Forward declarations to avoid circular dependency
    struct RankExecutionPlan;
    class TensorFactory;

    /**
     * @brief Configuration for ModelContext creation
     *
     * Unified configuration that supports all scenarios:
     * - Single device (full model)
     * - Tensor Parallelism (sharded weights)
     * - Pipeline Parallelism (layer partitions)
     * - Combined TP + PP
     */
    struct ModelContextConfig
    {
        // Core Settings
        std::shared_ptr<IMPIContext> mpi_ctx;
        WeightDistributionStrategy strategy = WeightDistributionStrategy::REPLICATED;
        WeightPrecision weight_precision = WeightPrecision::NATIVE;

        // Pipeline Parallelism (Layer Range)
        int first_layer = 0;       // First layer to load (inclusive, 0-indexed)
        int last_layer = -1;       // Last layer to load (inclusive, -1 = all)
        bool has_embedding = true; // Load embedding weights?
        bool has_lm_head = true;   // Load output_norm and lm_head?

        // Tensor Parallelism (Weight Sharding)
        int shard_index = 0;        // Which shard (0-indexed)
        int total_shards = 1;       // Total shards (1 = no sharding)
        float work_fraction = 1.0f; // For proportional TP

        /** Exact user-selected shared predictor; absent means the original main-only source set. */
        std::optional<SharedPredictorGGUFSource> shared_predictor;
        /** Explicit usage resolved before the source set is sealed; absent source owns no predictor bytes. */
        SharedPredictorMaterialization predictor_materialization = SharedPredictorMaterialization::Inactive;
        /** Track 77 Lever C: repack consumed external predictor Q8_0 matrices to Q4_0 once at load. */
        bool predictor_repack_q4_0 = false;

        // Advanced Settings
        std::shared_ptr<WeightPlacementMap> placement_map;
        TensorFactory *factory = nullptr;
        bool use_mmap = true;                  ///< Use mmap for file loading (false = ifstream fallback)
        bool skip_mmap_cache_eviction = false; ///< Skip POSIX_FADV_DONTNEED after an explicit dense prewarm.
        ModelPayloadAccessPattern payload_access_pattern =
            ModelPayloadAccessPattern::DenseCpuResident; ///< Payload lifetime and mmap residency contract.

        // Factory Helpers
        static ModelContextConfig defaults();
        static ModelContextConfig forPPStage(int stage_idx, int total_stages, int n_layers);
        static ModelContextConfig forTPShard(int shard_idx, int total_shards);
        static ModelContextConfig fromExecutionPlan(const RankExecutionPlan &plan);

        // Validation
        std::vector<std::string> validate() const;
        bool isLayerPartitioned() const;
        bool isSharded() const;
        std::string toString() const;
    };

} // namespace llaminar2
