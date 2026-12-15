/**
 * @file AutomaticOrchestrationCandidates.h
 * @brief Declarative candidate construction over the observed MPI inventory.
 *
 * Candidate construction does not rank devices, admit memory, load weights or
 * promise an executable graph. Each proposal must subsequently pass the shared
 * model-aware compiler and PhysicalMemoryAuthority. Keeping those steps separate
 * prevents enumeration order, VRAM size or vendor-specific core counts from
 * becoming an accidental performance policy.
 */
#pragma once

#include "config/OrchestrationConfig.h"
#include "planning/ExecutionRankMembership.h"
#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace llaminar2
{
    class PlanningModelMetadata;
    /**
     * @brief Assign positive contiguous main-layer counts proportionally to stage cardinalities.
     * @param main_layers Exact main-model count; appended predictors remain final-stage-owned.
     * @param stage_widths Positive participant counts in semantic pipeline order.
     * @return One deterministic cardinal partition; equal widths give earlier stages remainder layers.
     * @throws std::invalid_argument for empty/nonpositive geometry or more stages than main layers.
     *
     * Integral quotas use largest deficits with earlier-stage ties and a one-layer
     * minimum. This policy replaces boundary search only in automatic proposals;
     * explicit manually authored intervals retain their existing semantics.
     */
    std::vector<int> automaticPipelineLayerCounts(int main_layers,std::span<const int> stage_widths);

    /**
     * @brief Assign positive contiguous main-layer counts proportionally to positive 64-bit stage weights.
     * @param main_layers Exact main-model count; appended predictors remain final-stage-owned.
     * @param stage_weights Positive per-stage capacity or resource weights in semantic pipeline order.
     * @return One deterministic proportional partition using exact 128-bit deficit ties.
     * @throws std::invalid_argument for empty/nonpositive geometry or more stages than main layers.
     *
     * Generalizes @ref automaticPipelineLayerCounts from device cardinalities to
     * observed per-stage memory capacities (and tail-overhead-adjusted capacities)
     * without floating rounding or backend-specific heuristics.
     */
    std::vector<int> automaticPipelineLayerCountsWeighted(
        int main_layers, std::span<const std::uint64_t> stage_weights);

    /** @brief Measured per-stage timing and layer-capacity profile for K-stage PP DP (Track 85). */
    struct PlanningPipelineStageProfile
    {
        int max_layers = 0;            ///< Maximum layers admitted by this stage's memory budget (>= 1).
        double prefill_per_layer_s = 0.0; ///< Prefill slope a_{p,i} > 0 per assigned layer (seconds).
        double decode_per_layer_s = 0.0;  ///< Decode slope a_{d,i} > 0 per assigned layer (seconds).
        double prefill_fixed_s = 0.0;     ///< Fixed stage prefill work b_{p,i} >= 0 (embeddings/head/MTP).
        double decode_fixed_s = 0.0;      ///< Fixed stage decode work b_{d,i} >= 0.
    };

    /** @brief Optimal integer layer split and exact chunk-pipelined request cost (Track 85). */
    struct PlanningPipelineSplitResult
    {
        std::vector<int> layer_counts;
        double request_seconds = 0.0;
        double prefill_bottleneck_seconds = 0.0;
    };

    /**
     * @brief Exact Pareto-pruned K-stage DP optimizing chunk-pipelined prefill + serial decode (Track 85).
     * @param total_layers Indivisible main transformer layer count L >= K.
     * @param prefill_chunks Number of prefill chunks C >= 1.
     * @param generation_tokens Number of serial decode passes N >= 0.
     * @param boundary_seconds Inter-stage transfer time per chunk/token (>= 0).
     * @param stages Ordered K >= 2 stage profiles with positive caps and slopes.
     * @return Optimal positive integer partition minimizing J = sum(p_i + N*d_i) + (C-1)*B + (K-1)*(C+N)*b_comm,
     *         or std::nullopt if sum(max_layers) < total_layers.
     */
    std::optional<PlanningPipelineSplitResult> planningOptimalPipelineSplitDP(
        int total_layers, int prefill_chunks, int generation_tokens, double boundary_seconds,
        std::span<const PlanningPipelineStageProfile> stages);

    /**
     * @brief Decode-optimal greedy split: 1 layer per stage, then saturate ascending decode slope (Track 85).
     */
    std::optional<std::vector<int>> planningGreedyDecodePipelineSplit(
        int total_layers, std::span<const PlanningPipelineStageProfile> stages);

    /**
     * @brief Prefill-balanced rounded water-filling split within additive max(a_i) of continuous optimum (Track 85).
     */
    std::optional<std::vector<int>> planningRoundedWaterFillingPipelineSplit(
        int total_layers, std::span<const PlanningPipelineStageProfile> stages);

    /**
     * @brief One complete placement proposal in its selected rank namespace.
     *
     * The configuration retains the request's inference policy, but replaces
     * automatic intent with explicit placement. Membership maps its compact
     * rank IDs back to discovery. Neither field is an allocation certificate.
     */
    struct AutomaticOrchestrationCandidate
    {
        OrchestrationStrategy strategy;
        ExecutionRankMembership membership;
        OrchestrationConfig config;
    };

    /**
     * @brief Visit the deterministic, hardware-derived topology search space.
     * @param request Automatic request with no explicit placement.
     * @param model Exact main-layer boundary and model family.
     * @param inventory Canonical rank-indexed hardware observation.
     * @param visit Synchronous consumer; it may compile/price and discard each
     *        proposal so enumeration does not retain a Cartesian product.
     * @throws std::invalid_argument for malformed observation or non-auto intent.
     *
     * Search includes individual endpoints, every rank-local homogeneous GPU
     * subset, observed CPU pools per node and across nodes, two-domain pipelines
     * with cardinal contiguous layers (including stage-owned MoE), and GPU-
     * continuation/CPU-expert overlays. An explicit positive stage-width vector
     * instead enumerates its exact arbitrary ordered groups with one positive
     * proportional main-layer partition, without replacing an infeasible request.
     * Overlay CPU pools exclude the continuation's physical node when remote
     * peers exist in that pool, permitting actual offload rather than including
     * an idle local CPU rank. GPU-only multi-tier candidates pair disjoint GPU
     * domains in both priority orders. This is an explicit search space, not a
     * claim to enumerate every possible partition of an arbitrary cluster.
     *
     * Hard filters and stage-width constraints apply before publication. Soft hints affect later cost ranking,
     * never construction. No expert quota, hardware speed or byte reserve is
     * invented here. Immutable GDN ownership and native projection partition
     * constraints exclude nonrepresentable topology proposals through their
     * canonical geometry authorities, without substituting a compute mode.
     * User-selectable execution support remains the compiler's
     * responsibility; rejection must be reported by its consumer.
     */
    void visitAutomaticOrchestrationCandidates(
        const OrchestrationConfig &request,
        const PlanningModelMetadata &model,
        const ClusterInventory &inventory,
        const std::function<void(AutomaticOrchestrationCandidate)> &visit);
}
