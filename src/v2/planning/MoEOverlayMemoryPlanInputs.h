/**
 * @file MoEOverlayMemoryPlanInputs.h
 * @brief Shared production ExpertOverlay graph/host/transfer BOM input assembly.
 *
 * Candidate search and runner admission must price the same retained graph
 * families. This pure adapter translates existing immutable policies into the
 * local capacity planner's input. It neither selects a topology/shape nor owns
 * memory, free-byte arithmetic, MPI consensus or a second admission ledger.
 */
#pragma once

#include "execution/config/ServingPoolMemoryDemand.h"
#include "config/OrchestrationConfig.h"
#include "execution/factory/FactoryPPStageConfig.h"
#include "execution/moe/MoEOverlayInferenceTransaction.h"
#include "execution/moe/MoEOverlayLocalCapacityPlanner.h"
#include <span>

namespace llaminar2
{
/**
 * @brief Project the original complete declared allocator registry before local native birth.
 * @param execution Same canonical rank-role/device resolution used by capacity admission.
 * @param inventory Original complete startup observations; no fresh memory query occurs.
 * @param config Original memory-limit and routed policy declaration.
 * @param policy Same original capacity owner policy, including physical residency fabric.
 * @param ngram Original explicit lookup placement; only declared storage-only GPUs are added.
 * @return Canonically ordered immutable observations, with no unused visible GPUs or unowned relay CPU rows.
 * @throws std::invalid_argument For missing/foreign rank, device or observations.
 */
[[nodiscard]] std::vector<PhysicalMemoryResource> originalMoEOverlayNativePreparationResources(
    const MoEExpertOverlayExecutionPlan&,const ClusterInventory&,const OrchestrationConfig&,
    const MoEOverlayCapacityAdmissionPolicy&,const ImmutableRowTablePolicy&);

/** @brief Explicit capture-cache policy; callers freeze environment intent once. */
struct MoEOverlayPrefillMemoryPolicy
{
    std::span<const int> bucket_rows;
    int minimum_sequence_rows = 0;
    int maximum_cached_buckets = 0;
    bool maximum_cached_buckets_explicit = false; ///< User ceiling rather than the unrelated default cache limit.
    bool exact_fixed_pipeline_widths = false; ///< Original fixed-head native pipeline uses exact retained widths.
};

/**
 * @brief Immutable setup inputs for one already compiled rank topology.
 *
 * References outlive the returned local planner input. The retained MTP policy
 * may be wider than the current request, exactly as in production runner reuse.
 * Graph-family identity comes from the model manifest, never a guessed count.
 */
/** @brief MANDATORY pipeline contribution plan (typed pipeline entry).
 *  Derived by the pipeline admission from the parent topology + stage ownership
 *  (the vocabulary-head stage on the parent authority contributes); the
 *  pipeline-only entry function REQUIRES it — no self-declared boolean on the
 *  request, no possible default-to-child-root path. */
struct MoEOverlayPipelineStageContribution
{
    int parent_authority = -1;
    bool contributes = false;
};

struct MoEOverlayMemoryPlanInputRequest
{
    const ModelMemoryProfile &model;
    const RankExecutionPlan &rank_plan;
    const OrchestrationConfig &config;
    const ClusterInventory &inventory;
    const MoEExpertOverlayExecutionPlan &execution;
    const MoEOverlayCapacityAdmissionPolicy &capacity_policy;
    const MTPRuntimeConfig &retained_mtp;
    const MoEOverlayInferenceGraphFamilyIdentity &graph_family;
    MoEOverlayPrefillMemoryPolicy prefill;
    MoEOverlayGPUWeightLoadCapacityInput gpu_weight_load;
    GraphSnapshotMemoryCapacity snapshot_capacity;
    std::size_t model_graph_topology_variant_count = 1;
    /** Local child boundary; required when pricing a projected pipeline stage. */
    std::optional<FactoryPPStageConfig> pipeline_stage;
    /** Original source-native manifest for joint CPU geometry before expert quota selection. */
    std::span<const MoEOverlayLayerWeightManifest> original_expert_manifest;
    /** Same original consumer representation and source allocation policy used by loading. */
    WeightPrecision weight_precision=WeightPrecision::NATIVE;
    std::optional<CPUStoragePlacement> native_source_placement;
    /** Original local pipeline demand, resolved across every authored stage before per-stage solves. */
    bool native_pipeline_maintenance_budget = false;


    /** Original checked CPU pipeline program; borrowed through this complete planning transaction only. */
    const OriginalCPUPipelineProgram* original_cpu_stage_program=nullptr;
    /** Request vision tower (--mmproj) of this rank; absent without one. */
    std::optional<VisionTowerMemoryDemand> vision_tower;
};

/** @brief Complete local BOM input and the exact schedule/cache identity it prices. */
struct MoEOverlayMemoryPlanInputs
{
    MoEOverlayLocalCapacityPlannerInput local_capacity;
    int prefill_segment_rows = 0;
    std::size_t model_graph_identity_count = 0;
};

/**
 * @brief Assemble one candidate's complete production BOM without admitting bytes.
 * @param request Model, exact rank topology and retained execution policies.
 * @param resident_prefill_rows Positive candidate chosen by the caller's shape search.
 * @return Inputs consumed unchanged by MoEOverlayLocalCapacityPlanner/PMA.
 * @throws std::invalid_argument for missing/mismatched geometry or incomplete capture policy.
 * @throws std::overflow_error for row or explicit memory-limit overflow.
 *
 * Prefill scheduling, retained MTP rows and channel rows are distinct capacities.
 * Snapshot variants, helper executables and host histogram publication remain
 * named owners. The caller still owns collective readiness and quota selection.
 */
[[nodiscard]] MoEOverlayMemoryPlanInputs buildMoEOverlayMemoryPlanInputs(
    const MoEOverlayMemoryPlanInputRequest &request,
    int resident_prefill_rows);

[[nodiscard]] MoEOverlayMemoryPlanInputs buildMoEOverlayMemoryPlanInputs(
    const MoEOverlayMemoryPlanInputRequest &request,
    int resident_prefill_rows);

/** @brief PIPELINE-ONLY typed entry (out-of-line): REQUIRES a VALIDATED
 *  contribution plan (negative or non-member parent authority is REJECTED —
 *  the checked entry is the ONLY pipeline path; the shared assembly is
 *  file-local, so no unchecked public Impl exists). */
[[nodiscard]] MoEOverlayMemoryPlanInputs buildMoEOverlayPipelineStageInputs(
    const MoEOverlayMemoryPlanInputRequest &request,
    int resident_prefill_rows,
    const MoEOverlayPipelineStageContribution &contribution);




} // namespace llaminar2
