/**
 * @file MoERoutedExpertPlacementPlan.h
 * @brief Declarative same-layer placement plans for routed MoE experts.
 *
 * Routed-expert placement is independent from both dense tensor parallelism
 * and the compute distribution used inside a routed domain.  A tiered overlay
 * may therefore contain whole-expert-apportioned, replicated, or
 * tensor-sharded domains without changing its topology name. Automatic compute
 * intent remains unresolved until hardware binding; one homogeneous native GPU
 * tier then defaults to gate/up ownership with fixed down-column shards.
 * Pipeline stages retain compact quota/placement rows and a model-global origin;
 * preceding stages never contribute padding to this authority's storage.
 */

#pragma once

#include "config/ExecutionDomainDefinition.h"
#include "execution/config/RuntimeConfig.h"
#include "execution/moe/CpuRoutedExpertStoragePolicy.h"
#include "execution/moe/GPUExpertIntermediateTiling.h"
#include "execution/moe/MoEOverlayAuthorityExecution.h"
#include "execution/moe/MoEOverlayNodeLocalRouteTransport.h"
#include "execution/moe/MoEOverlayReplicaCacheCapacity.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llaminar2
{

    /** @brief Topology of routed-expert placement domains. */
    enum class RoutedExpertPlacementTopology
    {
        SingleDomain,
        TieredOverlay,
    };

    /** @brief Model role assigned to an execution domain. */
    enum class RoutedExpertPlacementRole
    {
        SharedExpert,
        RoutedExpertTier,
    };

    enum class MoEContinuationActivationLayout
    {
        ReplicatedHidden,
        RootOnlyHidden,
        ShardedHiddenRequiresGather,
    };

    /** @brief Policy controlling which complete routed experts are resident. */
    enum class RoutedExpertResidencyPolicy
    {
        Disabled,
        StaticById,
        HistogramTieredCache,
        ExplicitMasks,
        RoutedTierRebalanced,
    };

    /**
     * @brief Resolve the default placement policy from durable maintenance intent.
     *
     * Dynamic and observe configurations need a histogram-capable placement
     * plan even though only Dynamic may publish physical movement.  An
     * explicitly disabled maintenance controller instead receives the stable
     * expert-id layout.  Keeping this mapping beside the typed policy prevents
     * CLI, automatic-planning, and implicit-LocalTP entry points from choosing
     * different defaults.
     *
     * @param mode Requested durable residency-maintenance mode.
     * @return Canonical default routed-expert placement policy.
     */
    [[nodiscard]] inline RoutedExpertResidencyPolicy
    defaultRoutedExpertResidencyPolicy(
        MoERebalanceRuntimeMode mode) noexcept
    {
        return mode == MoERebalanceRuntimeMode::Off
                   ? RoutedExpertResidencyPolicy::StaticById
                   : RoutedExpertResidencyPolicy::RoutedTierRebalanced;
    }

    /**
     * @brief One hardware domain that owns routed-expert compute.
     *
     * `routed_compute_policy` describes whether full experts are replicated,
     * apportioned by expert id, or tensor-sharded. `routed_phase_policy`
     * describes whether prefill and decode schedule those physical residents
     * differently. Decode and prefill assignment are independent because MTP
     * verifier rows are decode work even when grouped, while paper-aligned LLEP
     * is normally economical only for large current-batch prefill work. `scope`
     * describes participant topology and carries no compute semantics.
     */
    struct RoutedExpertDomain
    {
        std::string name;
        ExecutionDomainScope scope = ExecutionDomainScope::SINGLE;
        CollectiveBackendType backend = CollectiveBackendType::AUTO;
        std::vector<GlobalDeviceAddress> participants;
        /**
         * Participant-indexed MPI owner map; repeated ranks mean one process
         * owns multiple devices in this domain.
         */
        std::vector<int> world_ranks;
        int owner_rank = -1;
        RoutedExpertComputePolicy routed_compute_policy =
            RoutedExpertComputePolicy::Apportioned;
        RoutedExpertPhasePolicy routed_phase_policy =
            RoutedExpertPhasePolicy::Uniform;
        RoutedExpertAssignmentPolicy routed_decode_assignment_policy =
            RoutedExpertAssignmentPolicy::StaticOwner;
        RoutedExpertAssignmentPolicy routed_prefill_assignment_policy =
            RoutedExpertAssignmentPolicy::StaticOwner;
        std::vector<float> weights;

        ExecutionDomainDefinition toExecutionDomainDefinition() const
        {
            ExecutionDomainDefinition domain;
            domain.name = name;
            domain.participants = participants;
            domain.weights = weights;
            domain.backend = backend;
            domain.owner_rank = owner_rank >= 0 ? std::optional<int>(owner_rank) : std::nullopt;
            domain.ranks = world_ranks;

            domain.scope = scope;
            domain.routed_compute_policy = routed_compute_policy;
            domain.routed_phase_policy = routed_phase_policy;
            domain.routed_decode_assignment_policy =
                routed_decode_assignment_policy;
            domain.routed_prefill_assignment_policy =
                routed_prefill_assignment_policy;

            return domain;
        }

        static RoutedExpertDomain fromExecutionDomainDefinition(
            const ExecutionDomainDefinition &domain)
        {
            RoutedExpertDomain result;
            result.name = domain.name;
            result.backend = domain.backend;
            result.participants = domain.participants;
            result.world_ranks = domain.ranks;
            result.owner_rank = domain.owner_rank.value_or(-1);
            result.weights = domain.weights;
            /*
             * Preserve AUTO as topology intent. Participant count alone cannot
             * distinguish several devices on one MPI rank from a NodeTP pool;
             * inventory binding owns that decision once physical locality is
             * known.
             */
            result.scope = domain.scope;
            // Omission inherits the global request during normalization. Do
            // not erase it here: an explicit whole-expert choice must remain
            // distinguishable from topology-dependent automatic intent.
            result.routed_compute_policy = domain.routed_compute_policy;
            result.routed_phase_policy =
                domain.routed_phase_policy == RoutedExpertPhasePolicy::Unspecified
                    ? RoutedExpertPhasePolicy::Uniform
                    : domain.routed_phase_policy;
            result.routed_decode_assignment_policy =
                resolveRoutedExpertAssignmentPolicy(
                    domain.routed_decode_assignment_policy);
            result.routed_prefill_assignment_policy =
                resolveRoutedExpertAssignmentPolicy(
                    domain.routed_prefill_assignment_policy);

            return result;
        }

        bool isCollectiveDomain() const
        {
            return scope == ExecutionDomainScope::RANK_LOCAL ||
                   scope == ExecutionDomainScope::NODE_LOCAL ||
                   scope == ExecutionDomainScope::GLOBAL;
        }

        bool hasMultipleParticipants() const
        {
            return participants.size() > 1;
        }

        /**
         * @brief Resolve the domain's primary MPI rank across both legal encodings.
         *
         * Inventory-bound collective domains carry a participant-indexed rank
         * vector. A rank-local/AUTO single-owner domain may instead retain only
         * owner_rank. Consumers that need the domain authority must use this
         * method rather than assuming one representation is populated.
         *
         * @return First participant rank, explicit owner rank, or nullopt when
         *         neither representation names a valid rank.
         */
        std::optional<int> primaryWorldRank() const
        {
            if (!world_ranks.empty() && world_ranks.front() >= 0)
                return world_ranks.front();
            if (owner_rank >= 0)
                return owner_rank;
            return std::nullopt;
        }

        /** @return Canonical original domain geometry, including CPU TP1 and rank-local GPU TP1. */
        bool supportsRoutedExpertTensorSharding() const
        {
            // The public domain declaration owns this rule. Duplicating it
            // here previously rejected GPU TP1 after its canonical admission.
            return toExecutionDomainDefinition().supportsRoutedExpertTensorSharding();
        }

        bool supportsWholeExpertApportionment() const
        {
            return !participants.empty();
        }

        /**
         * @brief Return whether ordinary prefill assigns complete experts to participants.
         *
         * A uniformly apportioned domain uses participant-assigned routed
         * experts in every phase.  LLEP's phase-split policy deliberately uses
         * the same whole-expert assignment during prefill while retaining a
         * complete local replica for grouped decode.  Callers that reason about
         * prefill graph topology must use this semantic predicate instead of
         * inspecting `routed_compute_policy` alone, otherwise the phase-split
         * policy is incorrectly treated as replicated prefill.
         */
        bool usesParticipantAssignedPrefill() const
        {
            return routed_compute_policy == RoutedExpertComputePolicy::Apportioned ||
                   (routed_compute_policy == RoutedExpertComputePolicy::Replicated &&
                    routed_phase_policy ==
                        RoutedExpertPhasePolicy::PrefillApportionedDecodeReplicated);
        }

        bool supportsLeastLoadedResidentAssignment() const
        {
            return usesParticipantAssignedPrefill() &&
                   isCollectiveDomain() &&
                   hasMultipleParticipants();
        }

    };

    /**
     * @brief One named residency tier with an explicit integer preference.
     *
     * `name` is an opaque user-facing identity used for configuration joins,
     * diagnostics, and distributed-plan hashing. It has no placement meaning:
     * production code must never infer a device class or preference from it.
     * Smaller `priority` values are preferred, priorities are unique within a
     * plan, and neither declaration order nor tier index participates in that
     * ordering. `fallback` is derived at the configuration boundary for the
     * greatest numeric priority and records final-coverage responsibility for
     * resolved runtime plans. It is not user-authored and does not imply CPU
     * placement, unbounded capacity, or any thermal tier category.
     */
    struct RoutedExpertTier
    {
        std::string name;
        std::string domain;
        RoutedExpertTierKind kind = RoutedExpertTierKind::Compute;
        int priority = 0;
        int max_experts_per_layer = 0;
        size_t memory_budget_bytes = 0;
        bool fallback = false;
        /**
         * Exact setup-resolved live quota for every model layer.
         *
         * This vector is empty in user configuration. Once the physical BOM
         * resolver installs it, its values are authoritative rather than
         * hints: placement must assign exactly this many experts to the tier
         * in each layer. It is indexed by model layer, never by declaration
         * order or tier priority.
         */
        std::vector<int> resolved_live_experts_per_layer;

        [[nodiscard]] bool isStorageTier() const noexcept
        {
            return kind == RoutedExpertTierKind::Storage;
        }
    };

    /** @brief Configuration provenance, resolved before execution plan admission. */
    enum class MoEContinuationDensePolicyIntent
    {
        Resolved,  ///< A programmatic/expanded plan already owns its dense policy.
        Automatic, ///< Compact input derives policy from continuation cardinality.
        Explicit,  ///< User override wins, irrespective of declaration order.
    };

    /**
     * @brief Choose the economical dense policy for a resolved MoE continuation domain.
     *
     * A rank-local accelerator group can tensor-parallelize the wide prefill
     * matrices while retaining complete decode weights on every participant.
     * That removes the per-layer decode collective without serializing prompt
     * ingestion. Cross-rank domains retain tensor parallel decode because a
     * complete dense replica per MPI participant is not yet a supported
     * continuation transaction. A single participant is simply replicated.
     *
     * The physical memory authority subsequently admits or rejects the exact
     * replicated-decode BOM. Automatic planning may compare this policy with
     * an explicit all-phase TP candidate; this function never performs its own
     * capacity arithmetic.
     *
     * @param scope Inventory-resolved physical domain scope.
     * @param participant_count Number of physical continuation participants.
     * @return Canonical topology default, before any explicit user override.
     */
    [[nodiscard]] inline DenseParallelPolicy
    defaultMoEContinuationDensePolicy(
        ExecutionDomainScope scope,
        std::size_t participant_count) noexcept
    {
        if (participant_count <= 1u)
            return DenseParallelPolicy::Replicated;
        if (scope == ExecutionDomainScope::RANK_LOCAL)
            return DenseParallelPolicy::PrefillTensorParallelDecodeReplicated;
        return DenseParallelPolicy::TensorParallel;
    }

    struct MoEContinuationDomainSpec
    {
        std::string domain;
        int logical_root_participant = 0;
        bool dense_tp_enabled = false;
        bool dense_decode_replicated = false;
        bool dense_decode_mirrored_embedding = false;
        DenseParallelPolicy dense_policy = DenseParallelPolicy::Replicated;
        MoEContinuationActivationLayout hidden_layout = MoEContinuationActivationLayout::ReplicatedHidden;
        bool shared_expert_uses_dense_tp = true;

        DenseParallelPolicy effectiveDensePolicy() const
        {
            return denseParallelPolicyFromFlags(
                dense_tp_enabled,
                dense_decode_replicated,
                dense_decode_mirrored_embedding);
        }

        void setDensePolicy(DenseParallelPolicy policy)
        {
            dense_policy = policy;
            dense_tp_enabled = denseParallelPolicyEnablesTP(policy);
            dense_decode_replicated = denseParallelPolicyReplicatesDecode(policy);
            dense_decode_mirrored_embedding =
                denseParallelPolicyMirrorsDecodeEmbedding(policy) &&
                !dense_decode_replicated;
        }

        void refreshDensePolicyFromFlags()
        {
            dense_policy = effectiveDensePolicy();
        }
    };

    struct RoutedExpertLayerPlacement
    {
        int layer = -1;

        /// Dense primary ownership: index = routed expert id, value = routed tier index.
        /// This representation assigns each routed expert to exactly one tier.
        std::vector<int> routed_expert_tier;
    };

    /**
     * @brief Setup-time complete expert permutation for one routed layer.
     *
     * Automatic capacity is resolved from the live physical BOM before this
     * order is consumed. The placement planner then fills integer-priority
     * tiers in this exact order, so callers may declare a deterministic warm
     * start without guessing hardware-dependent tier quotas. The order is a
     * permutation of every model expert and is removed once concrete
     * placements have been frozen.
     */
    struct RoutedExpertInitialLayerOrder
    {
        int layer = -1; ///< Model-global routed layer receiving this order.
        std::vector<int> expert_ids; ///< Complete first-to-last fill order.
    };

    struct MoERoutedExpertPlacementPlan
    {
        bool enabled = false;
        RoutedExpertPlacementTopology topology =
            RoutedExpertPlacementTopology::TieredOverlay;
        std::string continuation_domain;
        std::string base_model_domain;
        std::string shared_expert_domain;
        MoEContinuationDomainSpec continuation_domain_spec;
        RoutedExpertResidencyPolicy residency_policy =
            RoutedExpertResidencyPolicy::Disabled;

        /**
         * Topology-frozen execution location for the sole residency authority.
         *
         * User configuration leaves this unresolved. Model-aware freezing
         * derives it from tier cardinality and participant device types; a
         * caller-provided non-matching value is invalid rather than a hint.
         */
        MoEOverlayAuthorityExecutionKind authority_execution =
            MoEOverlayAuthorityExecutionKind::Unresolved;

        /** Original-inventory-resolved local GPU route policy; absent outside a multi-GPU local continuation.
         * This derived hardware binding is shared by BOM and Rank construction; it is not user input. */
        std::optional<MoEOverlayNodeLocalRouteTransportPolicy> observed_route_transport;
        /** Typed startup diagnostic consumed when the same hardware binding was produced. */
        std::optional<MoEOverlayNodeLocalRouteTransport> observed_route_diagnostic;

        /** @brief Original model and inventory-derived kernel qualification for the local cohort. */
        LocalGPUExpertKernelPolicy local_gpu_expert_kernel_policy = LocalGPUExpertKernelPolicy::Generic;
        /** @brief Effective source tiling, including the independent diagnostic override. */
        GPUExpertIntermediateTiling gpu_expert_intermediate_tiling = GPUExpertIntermediateTiling::Coarse128;

        /** @return Whether the complete immutable QFN MI50 TP4 domain was qualified. */
        bool usesQFNMI50TP4() const noexcept
        { return local_gpu_expert_kernel_policy == LocalGPUExpertKernelPolicy::QFNMI50TP4; }

        /** @return Whether the continuation domain is a qualified gfx906 MI50 cohort (any valid width/tier count). */
        bool usesGFX906MI50Kernels() const noexcept
        { return llaminar2::usesGFX906MI50Kernels(local_gpu_expert_kernel_policy); }

        /** Setup-owned replica geometry; absent before admission or without a directory. */
        std::optional<MoEOverlayReplicaCacheCapacity> replica_cache_capacity;

        /** Static whole-expert owner ordering within each routed tier. */
        RoutedExpertOwnerOrder owner_order = RoutedExpertOwnerOrder::Ordinal;

        /// Generic dense execution domains for continuation/base/shared model flow.
        /// These may use SINGLE, LOCAL, NODE_LOCAL, or GLOBAL scope and are
        /// validated separately from routed whole-expert ownership domains.
        std::vector<ExecutionDomainDefinition> dense_domains;

        std::vector<RoutedExpertDomain> domains;
        std::vector<RoutedExpertTier> routed_tiers;
        /**
         * Setup-only per-layer order overrides consumed after quota resolution.
         * Every supplied row is a complete permutation; omitted layers use the
         * deterministic expert-id order. This lets model-authenticated main
         * layers coexist with trailing MTP layers discovered only while loading
         * the GGUF, without guessing that auxiliary topology at configuration
         * time. Supplying overrides and concrete placements together remains
         * invalid because that would create two epoch-one authorities.
         */
        std::vector<RoutedExpertInitialLayerOrder>
            initial_layer_order_overrides;
        std::vector<RoutedExpertLayerPlacement> placements;

        /**
         * Input provenance only: runtime still consumes continuation_domain_spec.
         * Keeping explicitness typed prevents a default-valued user override
         * from being mistaken for omission during compact CLI/YAML expansion.
         */
        MoEContinuationDensePolicyIntent continuation_dense_policy_intent =
            MoEContinuationDensePolicyIntent::Resolved;

        /** Model-global origin of compact per-layer quotas and runtime banks. */
        int first_model_layer = 0;

        bool isTieredOverlay() const
        {
            return enabled && topology == RoutedExpertPlacementTopology::TieredOverlay;
        }

        /**
         * @brief Return whether this plan selects the ExpertOverlay authority.
         *
         * `SingleDomain` and `TieredOverlay` describe placement cardinality,
         * not competing runtime implementations. Every enabled routed-expert
         * placement plan is therefore consumed by the same epoch, owner-map,
         * preparation, and sparse-collective authority. A one-domain plan has
         * one integer-priority tier and cannot promote or demote experts, but
         * it may still change exact same-tier participants to correct skew.
         */
        bool usesExpertOverlayAuthority() const
        {
            return enabled;
        }

        /**
         * @brief Return storage capacity for every declared routed layer.
         *
         * Runtime placement banks use model-global layer id minus stage origin.
         * Qwen NextN/MTP weights may occupy routed layers after the ordinary
         * transformer interval, so sizing a canonical authority from only the
         * main graph's layer count would make its child sidecar table depend on
         * graph-construction order. The returned capacity covers the caller's
         * minimum and the greatest stage-local placement index.
         *
         * @param minimum_layers Minimum graph-family layer capacity.
         * @return Number of addressable layer slots required by the plan.
         * @throws std::invalid_argument for a negative minimum or placement.
         * @throws std::overflow_error when a placement cannot be represented
         *         as an `int` slot count.
         */
        [[nodiscard]] int placementLayerCapacity(
            int minimum_layers = 0) const
        {
            if (minimum_layers < 0 || first_model_layer < 0 ||
                minimum_layers > std::numeric_limits<int>::max() - first_model_layer)
            {
                throw std::invalid_argument(
                    "routed expert placement layer capacity requires a valid stage interval");
            }

            int capacity = minimum_layers;
            for (const auto &placement : placements)
            {
                if (placement.layer < first_model_layer)
                {
                    throw std::invalid_argument(
                        "routed expert placement layer capacity cannot include a layer before its stage origin");
                }
                if (placement.layer == std::numeric_limits<int>::max())
                {
                    throw std::overflow_error(
                        "routed expert placement layer capacity overflows int");
                }
                capacity = std::max(capacity, placement.layer - first_model_layer + 1);
            }
            return capacity;
        }

        /**
         * @brief Return whether @p tier_index can hold routed experts on @p model_layer.
         *
         * Per-layer resolved tier quotas are immutable across both static and
         * dynamic ExpertOverlay execution: dynamic rebalancing preserves each
         * tier's per-layer capacity quota and never moves an expert into a
         * tier whose frozen quota for @p model_layer is zero. When quotas have
         * not yet been resolved, this predicate conservatively returns true.
         */
        [[nodiscard]] bool tierHasFrozenResidencyForLayer(
            std::size_t tier_index,
            int model_layer) const noexcept
        {
            if (tier_index >= routed_tiers.size())
                return false;
            const auto &quotas =
                routed_tiers[tier_index].resolved_live_experts_per_layer;
            if (quotas.empty())
                return true;
            if (model_layer < first_model_layer)
                return false;
            const std::size_t offset =
                static_cast<std::size_t>(model_layer - first_model_layer);
            if (offset >= quotas.size())
                return false;
            return quotas[offset] > 0;
        }

        /**
         * @brief Return whether any non-continuation tier holds frozen quota on @p model_layer.
         *
         * A layer whose experts are 100% resident in the continuation tier
         * (frozen quota zero on every external tier) needs no remote sparse
         * dispatch/return stages or follower graph transactions.
         */
        [[nodiscard]] bool layerHasExternalTierResidency(
            int model_layer) const noexcept
        {
            for (std::size_t tier_index = 0;
                 tier_index < routed_tiers.size();
                 ++tier_index)
            {
                if (routed_tiers[tier_index].domain == continuation_domain)
                    continue;
                if (tierHasFrozenResidencyForLayer(tier_index, model_layer))
                    return true;
            }
            return false;
        }

        /**
         * @brief Find the final routed layer in a semantic layer interval.
         *
         * Placement storage may retain auxiliary NextN/MTP layers after the
         * ordinary decoder.  Histogram windows, request boundaries, and other
         * main-inference lifecycles must therefore select a routed layer inside
         * the main interval explicitly instead of using the greatest resident
         * placement identity.
         *
         * @param exclusive_layer_limit First layer outside the interval.
         * @return Greatest declared placement below the limit, or no value
         *         when the interval contains no routed placement.
         * @throws std::invalid_argument for a non-positive limit or a negative
         *         placement identity.
         */
        [[nodiscard]] std::optional<int> lastPlacementLayerBefore(
            int exclusive_layer_limit) const
        {
            if (exclusive_layer_limit <= 0)
            {
                throw std::invalid_argument(
                    "routed expert main-inference layer limit must be positive");
            }

            std::optional<int> result;
            for (const auto &placement : placements)
            {
                if (placement.layer < 0)
                {
                    throw std::invalid_argument(
                        "routed expert placement interval cannot include a negative layer index");
                }
                if (placement.layer < exclusive_layer_limit &&
                    (!result || placement.layer > *result))
                {
                    result = placement.layer;
                }
            }
            return result;
        }

        std::string effectiveBaseModelDomain() const
        {
            return base_model_domain.empty() ? continuation_domain : base_model_domain;
        }
    };

    /**
     * @brief Derive the only valid live-authority owner for a frozen plan.
     *
     * Tier count, GPU vendor mix, collective backend, and use of a host-staged
     * byte transport do not make GPU execution state host-owned. Every all-GPU
     * overlay therefore selects the device-resident authority. A plan with any
     * CPU routed participant selects the host-resident authority because CPU
     * runtime state is host-owned. Later controller-topology validation must
     * fail setup when the selected locus lacks a certified transport; it must
     * never change this answer as a fallback.
     *
     * @param plan Declarative or model-frozen ExpertOverlay plan.
     * @return State-ownership-required execution kind.
     * @throws std::invalid_argument when a tier cannot resolve a non-empty
     *         routed domain.
     */
    [[nodiscard]] inline MoEOverlayAuthorityExecutionKind
    resolveMoEOverlayAuthorityExecutionKind(
        const MoERoutedExpertPlacementPlan &plan)
    {
        if (!plan.usesExpertOverlayAuthority())
            return MoEOverlayAuthorityExecutionKind::Unresolved;

        bool observed_participant = false;
        bool observed_storage_tier = false;
        bool all_gpu = true;
        for (const RoutedExpertTier &tier : plan.routed_tiers)
        {
            if (tier.isStorageTier())
            {
                observed_storage_tier = true;
                all_gpu = false;
                continue;
            }
            const auto domain_it = std::find_if(
                plan.domains.begin(),
                plan.domains.end(),
                [&](const RoutedExpertDomain &domain)
                {
                    return domain.name == tier.domain;
                });
            if (domain_it == plan.domains.end())
            {
                throw std::invalid_argument(
                    "ExpertOverlay authority execution cannot resolve routed tier '" +
                    tier.name + "' domain '" + tier.domain + "'");
            }
            if (domain_it->participants.empty())
            {
                throw std::invalid_argument(
                    "ExpertOverlay authority execution requires at least one participant in domain '" +
                    domain_it->name + "'");
            }
            for (const GlobalDeviceAddress &participant :
                 domain_it->participants)
            {
                observed_participant = true;
                all_gpu = all_gpu && participant.isGPU();
            }
        }
        if (!observed_participant && !observed_storage_tier)
        {
            throw std::invalid_argument(
                "ExpertOverlay authority execution requires at least one routed participant");
        }
        return all_gpu
                   ? MoEOverlayAuthorityExecutionKind::DeviceResident
                   : MoEOverlayAuthorityExecutionKind::HostResident;
    }

    struct MoERoutedExpertPlacementValidationOptions
    {
        /// When positive, require exactly this many layers from the plan's origin.
        int layer_count = 0;

        /// When > 0 and placements are provided, each placement must cover exactly this many experts.
        int routed_expert_count = 0;

    };

    struct MoERoutedExpertPlacementValidationResult
    {
        std::vector<std::string> errors;

        bool ok() const
        {
            return errors.empty();
        }

        explicit operator bool() const
        {
            return ok();
        }
    };

    inline const char *toString(RoutedExpertPlacementTopology topology)
    {
        switch (topology)
        {
        case RoutedExpertPlacementTopology::SingleDomain:
            return "single-domain";
        case RoutedExpertPlacementTopology::TieredOverlay:
            return "tiered-overlay";
        }
        return "Unknown";
    }

    inline const char *toString(MoEContinuationActivationLayout layout)
    {
        switch (layout)
        {
        case MoEContinuationActivationLayout::ReplicatedHidden:
            return "ReplicatedHidden";
        case MoEContinuationActivationLayout::RootOnlyHidden:
            return "RootOnlyHidden";
        case MoEContinuationActivationLayout::ShardedHiddenRequiresGather:
            return "ShardedHiddenRequiresGather";
        }
        return "Unknown";
    }

    inline const char *toString(RoutedExpertResidencyPolicy policy)
    {
        switch (policy)
        {
        case RoutedExpertResidencyPolicy::Disabled:
            return "Disabled";
        case RoutedExpertResidencyPolicy::StaticById:
            return "StaticById";
        case RoutedExpertResidencyPolicy::HistogramTieredCache:
            return "HistogramTieredCache";
        case RoutedExpertResidencyPolicy::ExplicitMasks:
            return "ExplicitMasks";
        case RoutedExpertResidencyPolicy::RoutedTierRebalanced:
            return "RoutedTierRebalanced";
        }
        return "Unknown";
    }

    inline std::string renderMoERoutedExpertPlacementPlanExplanation(
        const MoERoutedExpertPlacementPlan &plan,
        int model_routed_expert_count = 0)
    {
        auto memoryText = [](size_t bytes)
        {
            if (bytes == 0)
                return std::string("auto/model-aware");
            return std::to_string(bytes) + " bytes";
        };

        auto appendDevices = [](std::ostringstream &out,
                                const std::vector<GlobalDeviceAddress> &participants)
        {
            out << "[";
            for (size_t index = 0; index < participants.size(); ++index)
            {
                if (index > 0)
                    out << ",";
                out << participants[index].toShortString();
            }
            out << "]";
        };

        auto appendStringList = [](std::ostringstream &out,
                                   const std::vector<std::string> &values)
        {
            out << "[";
            for (size_t index = 0; index < values.size(); ++index)
            {
                if (index > 0)
                    out << ",";
                out << values[index];
            }
            out << "]";
        };

        auto findRoutedExpertDomain = [&](const std::string &name) -> const RoutedExpertDomain *
        {
            for (const auto &domain : plan.domains)
            {
                if (domain.name == name)
                    return &domain;
            }
            return nullptr;
        };

        auto addUnique = [](std::vector<std::string> &values, const std::string &value)
        {
            if (std::find(values.begin(), values.end(), value) == values.end())
                values.push_back(value);
        };

        std::ostringstream out;
        out << "  moe_routed_expert_placement:\n";
        out << "    enabled: " << (plan.enabled ? "true" : "false") << "\n";
        if (!plan.enabled)
        {
            out << "    execution: disabled\n";
            return out.str();
        }

        out << "    topology: graph-native " << toString(plan.topology) << "\n";
        out << "    residency_policy: " << toString(plan.residency_policy) << "\n";
        out << "    authority_execution: "
            << toString(plan.authority_execution) << "\n";
        out << "    owner_order: "
            << routedExpertOwnerOrderToString(plan.owner_order) << "\n";
        out << "    continuation_domain: " << plan.continuation_domain
            << " root_participant=" << plan.continuation_domain_spec.logical_root_participant
            << " dense_policy=" << denseParallelPolicyToString(plan.continuation_domain_spec.effectiveDensePolicy())
            << " dense_tp=" << (plan.continuation_domain_spec.dense_tp_enabled ? "true" : "false")
            << " dense_decode_replicated=" << (plan.continuation_domain_spec.dense_decode_replicated ? "true" : "false")
            << " hidden_layout=" << toString(plan.continuation_domain_spec.hidden_layout) << "\n";
        out << "    base_model_domain: " << plan.effectiveBaseModelDomain() << "\n";
        out << "    shared_expert_domain: " << plan.shared_expert_domain << "\n";

        if (!plan.dense_domains.empty())
        {
            out << "    dense_domains:\n";
            for (const auto &domain : plan.dense_domains)
            {
                out << "      - " << domain.toString() << "\n";
            }
        }

        if (!plan.domains.empty())
        {
            out << "    routed_domains:\n";
            for (const auto &domain : plan.domains)
            {
                out << "      - " << domain.name << " devices=";
                appendDevices(out, domain.participants);
                out << " scope=" << executionDomainScopeToString(domain.scope)
                    << " expert_compute="
                    << routedExpertComputePolicyToString(domain.routed_compute_policy)
                    << " expert_phase="
                    << routedExpertPhasePolicyToString(domain.routed_phase_policy)
                    << " expert_decode_assignment="
                    << routedExpertAssignmentPolicyToString(
                           domain.routed_decode_assignment_policy)
                    << " expert_prefill_assignment="
                    << routedExpertAssignmentPolicyToString(
                           domain.routed_prefill_assignment_policy)
                    << " backend=" << collectiveBackendTypeToString(domain.backend);
                if (domain.owner_rank >= 0)
                    out << " owner=" << domain.owner_rank;
                if (!domain.world_ranks.empty())
                {
                    out << " ranks=[";
                    for (size_t index = 0; index < domain.world_ranks.size(); ++index)
                    {
                        if (index > 0)
                            out << ",";
                        out << domain.world_ranks[index];
                    }
                    out << "]";
                }
                out << "\n";
            }
        }

        size_t total_non_fallback_capacity = 0;
        bool total_capacity_model_dependent = false;
        int fallback_count = 0;
        bool has_cpu_fallback = false;
        std::vector<std::string> fallback_domains;

        if (!plan.routed_tiers.empty())
        {
            out << "    routed_tiers:\n";
            for (const auto &tier : plan.routed_tiers)
            {
                out << "      - " << tier.name
                    << " domain=" << tier.domain
                    << " priority=" << tier.priority
                    << " capacity=";

                if (!tier.resolved_live_experts_per_layer.empty())
                {
                    out << "resolved[";
                    for (size_t layer = 0;
                         layer < tier.resolved_live_experts_per_layer.size();
                         ++layer)
                    {
                        if (layer != 0)
                            out << ',';
                        out << tier.resolved_live_experts_per_layer[layer];
                    }
                    out << "] experts/layer";
                }
                else if (tier.max_experts_per_layer > 0)
                    out << tier.max_experts_per_layer << " experts/layer";
                else
                    out << "model-dependent";

                out << " memory=" << memoryText(tier.memory_budget_bytes)
                    << " fallback=" << (tier.fallback ? "true" : "false") << "\n";

                if (tier.fallback)
                {
                    ++fallback_count;
                    addUnique(fallback_domains, tier.domain);
                    if (const auto *domain = findRoutedExpertDomain(tier.domain))
                    {
                        has_cpu_fallback = has_cpu_fallback ||
                                           std::any_of(domain->participants.begin(),
                                                       domain->participants.end(),
                                                       [](const GlobalDeviceAddress &device)
                                                       {
                                                           return device.isCPU();
                                                       });
                    }
                    continue;
                }

                if (model_routed_expert_count > 0)
                {
                    size_t tier_capacity = static_cast<size_t>(model_routed_expert_count);
                    if (tier.max_experts_per_layer > 0)
                    {
                        tier_capacity = std::min(
                            tier_capacity,
                            static_cast<size_t>(tier.max_experts_per_layer));
                    }
                    if (tier.memory_budget_bytes > 0)
                        total_capacity_model_dependent = true;
                    total_non_fallback_capacity += tier_capacity;
                }
                else if (tier.max_experts_per_layer > 0 && tier.memory_budget_bytes == 0)
                {
                    total_non_fallback_capacity += static_cast<size_t>(tier.max_experts_per_layer);
                }
                else
                {
                    total_capacity_model_dependent = true;
                }
            }
        }

        out << "    total_non_fallback_capacity: ";
        if (total_capacity_model_dependent && model_routed_expert_count <= 0)
            out << "model-dependent";
        else
            out << total_non_fallback_capacity << " experts/layer";
        if (total_capacity_model_dependent)
            out << " (memory/model-aware resolution may reduce usable capacity)";
        out << "\n";

        out << "    fallback: count=" << fallback_count << " domains=";
        appendStringList(out, fallback_domains);
        out << " cpu_fallback=" << (has_cpu_fallback ? "true" : "false") << "\n";

        if (model_routed_expert_count > 0)
        {
            if (fallback_count > 0)
            {
                out << "    coverage: fallback present; uncovered routed experts can use fallback domains for "
                    << model_routed_expert_count << " model experts\n";
            }
            else if (total_capacity_model_dependent)
            {
                out << "    coverage: non-fallback capacity upper bound "
                    << total_non_fallback_capacity << "/" << model_routed_expert_count
                    << "; final coverage is validated during model-aware resolution\n";
            }
            else
            {
                out << "    coverage: "
                    << (total_non_fallback_capacity >= static_cast<size_t>(model_routed_expert_count)
                            ? "all routed experts covered"
                            : "incomplete without fallback")
                    << " (" << total_non_fallback_capacity << "/"
                    << model_routed_expert_count << ")\n";
            }
        }
        else
        {
            out << "    coverage: model expert count is not known at config parse time; "
                << "coverage is validated during model-aware resolution\n";
        }

        out << "    rebalance_hint: ";
        switch (plan.residency_policy)
        {
        case RoutedExpertResidencyPolicy::RoutedTierRebalanced:
            out << "uses histogram-aware routed tier rebalancing at safe step boundaries";
            break;
        case RoutedExpertResidencyPolicy::HistogramTieredCache:
            out << "uses histogram tier ordering when model-aware planning has histogram data";
            break;
        case RoutedExpertResidencyPolicy::StaticById:
            out << "uses deterministic expert-id ordering across routed tiers";
            break;
        case RoutedExpertResidencyPolicy::ExplicitMasks:
            out << "uses explicit masks/placements supplied by configuration or caller";
            break;
        case RoutedExpertResidencyPolicy::Disabled:
            out << "requires precomputed placements for enabled routed-expert plans";
            break;
        }
        out << "\n";

        return out.str();
    }

    inline bool isAllowedMoEContinuationDenseScope(ExecutionDomainScope scope)
    {
        switch (scope)
        {
        case ExecutionDomainScope::SINGLE:
        case ExecutionDomainScope::RANK_LOCAL:
        case ExecutionDomainScope::NODE_LOCAL:
        case ExecutionDomainScope::GLOBAL:
        case ExecutionDomainScope::AUTO:
            return true;
        }
        return false;
    }

    inline MoERoutedExpertPlacementValidationResult validateMoEContinuationDomainSpec(
        const MoEContinuationDomainSpec &spec,
        const ExecutionDomainDefinition &domain,
        const std::string &role_name = "continuation")
    {
        MoERoutedExpertPlacementValidationResult result;
        auto addError = [&](const std::string &message)
        {
            result.errors.push_back(message);
        };

        if (spec.domain.empty())
            addError(role_name + " domain spec must not be empty");
        else if (spec.domain != domain.name)
            addError(role_name + " domain spec references '" + spec.domain +
                     "' but was validated against domain '" + domain.name + "'");

        for (const auto &error : domain.validate())
            addError(role_name + " dense domain '" + domain.name + "': " + error);

        if (!isAllowedMoEContinuationDenseScope(domain.scope))
        {
            addError(role_name + " dense domain '" + domain.name +
                     "' must use scope=auto, single, local, node_local, or global; got scope=" +
                     executionDomainScopeToString(domain.scope));
        }

        if (spec.logical_root_participant < 0 ||
            spec.logical_root_participant >= static_cast<int>(domain.participants.size()))
        {
            addError(role_name + " domain '" + domain.name +
                     "' logical_root_participant " + std::to_string(spec.logical_root_participant) +
                     " is outside participant range [0, " +
                     std::to_string(domain.participants.size()) + ")");
        }

        if (spec.dense_tp_enabled && domain.participants.size() <= 1)
        {
            addError(role_name + " domain '" + domain.name +
                     "' enables dense TP but declares fewer than two participants");
        }

        return result;
    }

    inline MoERoutedExpertPlacementValidationResult validateMoERoutedExpertPlacementPlan(
        const MoERoutedExpertPlacementPlan &plan,
        const MoERoutedExpertPlacementValidationOptions &options = {})
    {
        MoERoutedExpertPlacementValidationResult result;
        auto addError = [&](const std::string &message)
        {
            result.errors.push_back(message);
        };

        if (!plan.enabled)
            return result;

        if (plan.first_model_layer < 0 || options.layer_count < 0 ||
            options.layer_count > std::numeric_limits<int>::max() - plan.first_model_layer)
        {
            addError("routed expert plan has an invalid model-layer interval");
            return result;
        }

        std::unordered_map<std::string, const ExecutionDomainDefinition *> execution_domains_by_name;
        for (const auto &domain : plan.dense_domains)
        {
            for (const auto &error : domain.validate())
            {
                addError("dense execution domain '" + domain.name + "': " + error);
            }

            if (domain.name.empty())
            {
                addError("dense execution domain name must not be empty");
                continue;
            }

            execution_domains_by_name.emplace(domain.name, &domain);
        }

        std::vector<ExecutionDomainDefinition> canonical_expert_domains;
        canonical_expert_domains.reserve(plan.domains.size());

        std::unordered_map<std::string, const RoutedExpertDomain *> domains_by_name;
        for (const auto &domain : plan.domains)
        {
            canonical_expert_domains.push_back(domain.toExecutionDomainDefinition());
            const auto &canonical_domain = canonical_expert_domains.back();
            for (const auto &error : canonical_domain.validate())
            {
                addError("expert compute domain '" + domain.name + "': " + error);
            }

            if (domain.name.empty())
            {
                addError("expert compute domain name must not be empty");
                continue;
            }
            auto inserted = domains_by_name.emplace(domain.name, &domain).second;
            if (!inserted)
            {
                addError("duplicate expert compute domain name: " + domain.name);
            }

            execution_domains_by_name.emplace(domain.name, &canonical_domain);

            if (domain.participants.empty())
            {
                addError("expert compute domain '" + domain.name + "' must declare at least one participant");
            }

            if (!domain.world_ranks.empty())
            {
                if (domain.world_ranks.size() != domain.participants.size())
                {
                    addError("expert compute domain '" + domain.name + "' declares " +
                             std::to_string(domain.world_ranks.size()) +
                             " world ranks but " + std::to_string(domain.participants.size()) +
                             " participants");
                }

                std::unordered_set<int> participating_ranks;
                for (int rank : domain.world_ranks)
                {
                    if (rank < 0)
                    {
                        addError("expert compute domain '" + domain.name + "' has a negative world rank");
                    }
                    else
                        participating_ranks.insert(rank);
                }

                if (domain.owner_rank >= 0 &&
                    participating_ranks.find(domain.owner_rank) ==
                        participating_ranks.end())
                {
                    addError("expert compute domain '" + domain.name + "' owner rank " +
                             std::to_string(domain.owner_rank) + " is not in its world rank list");
                }
            }

            if (domain.owner_rank < -1)
            {
                addError("expert compute domain '" + domain.name + "' has invalid owner rank");
            }

            if (domain.scope == ExecutionDomainScope::SINGLE &&
                domain.participants.size() > 1)
            {
                addError("routed expert domain '" + domain.name +
                         "' has scope=single but declares multiple participants");
            }

            if (domain.routed_compute_policy == RoutedExpertComputePolicy::Apportioned && !domain.supportsWholeExpertApportionment())
            {
                addError("routed expert domain '" + domain.name +
                         "' uses expert_compute=apportioned but declares no participants");
            }

            const bool apportioned_prefill_over_replicated_weights =
                domain.routed_compute_policy ==
                    RoutedExpertComputePolicy::Replicated &&
                domain.routed_phase_policy ==
                    RoutedExpertPhasePolicy::
                        PrefillApportionedDecodeReplicated;

            if (domain.routed_phase_policy ==
                    RoutedExpertPhasePolicy::
                        PrefillApportionedDecodeReplicated &&
                domain.routed_compute_policy !=
                    RoutedExpertComputePolicy::Replicated)
            {
                addError(
                    "routed expert domain '" + domain.name +
                    "' uses expert_phase=prefill-apportioned-decode-replicated "
                    "but expert_compute is not replicated");
            }

            if (domain.routed_phase_policy ==
                    RoutedExpertPhasePolicy::
                        PrefillApportionedDecodeReplicated &&
                !domain.supportsLeastLoadedResidentAssignment())
            {
                addError(
                    "routed expert domain '" + domain.name +
                    "' uses expert_phase=prefill-apportioned-decode-replicated "
                    "but is not a multi-participant collective domain");
            }

            const auto validate_assignment =
                [&](RoutedExpertAssignmentPolicy assignment,
                    const char *configuration_key,
                    bool phase_allows_replicated_apportionment)
            {
                if (assignment !=
                    RoutedExpertAssignmentPolicy::LeastLoadedResident)
                {
                    return;
                }

                if (domain.routed_compute_policy !=
                        RoutedExpertComputePolicy::Apportioned &&
                    domain.routed_compute_policy != RoutedExpertComputePolicy::Automatic &&
                    domain.routed_compute_policy != RoutedExpertComputePolicy::Unspecified &&
                    !(phase_allows_replicated_apportionment &&
                      apportioned_prefill_over_replicated_weights))
                {
                    addError(
                        "routed expert domain '" + domain.name + "' uses " +
                        configuration_key +
                        "=least-loaded-resident but that workload does not "
                        "use participant-assigned complete experts");
                }

                // The ownership check above accepts unresolved request intent;
                // only inventory binding may seal it. Validate its independent
                // collective geometry here, not a physical mode that does not
                // exist yet. The bound plan is validated again before admission.
                if (!domain.toExecutionDomainDefinition().supportsLeastLoadedResidentAssignment())
                {
                    addError(
                        "routed expert domain '" + domain.name + "' uses " +
                        configuration_key +
                        "=least-loaded-resident but is not a "
                        "multi-participant collective domain");
                }
            };
            validate_assignment(
                domain.routed_decode_assignment_policy,
                "expert_decode_assignment",
                false);
            validate_assignment(
                domain.routed_prefill_assignment_policy,
                "expert_prefill_assignment",
                true);

            if (domain.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded && !domain.supportsRoutedExpertTensorSharding())
            {
                addError("routed expert domain '" + domain.name +
                         "' uses expert_compute=tensor-sharded but has no positive original domain-scoped TP membership");
            }
        }

        auto requireDenseDomain = [&](const std::string &field_name, const std::string &domain_name)
        {
            if (domain_name.empty())
            {
                addError(field_name + " domain must not be empty");
                return;
            }
            if (execution_domains_by_name.find(domain_name) == execution_domains_by_name.end())
            {
                addError(field_name + " domain references unknown execution domain: " + domain_name);
            }
        };

        requireDenseDomain("continuation", plan.continuation_domain);
        if (!plan.base_model_domain.empty())
        {
            requireDenseDomain("base/non-expert model", plan.base_model_domain);
        }
        requireDenseDomain("shared expert", plan.shared_expert_domain);

        auto validateDenseRole = [&](const std::string &role_name,
                                     const MoEContinuationDomainSpec &spec)
        {
            auto it = execution_domains_by_name.find(spec.domain);
            if (it == execution_domains_by_name.end() || !it->second)
                return;

            auto role_result = validateMoEContinuationDomainSpec(spec, *it->second, role_name);
            for (const auto &error : role_result.errors)
                addError(error);
        };

        MoEContinuationDomainSpec continuation_spec = plan.continuation_domain_spec;
        if (continuation_spec.domain.empty())
            continuation_spec.domain = plan.continuation_domain;
        validateDenseRole("continuation", continuation_spec);

        MoEContinuationDomainSpec base_spec;
        base_spec.domain = plan.effectiveBaseModelDomain();
        validateDenseRole("base/non-expert model", base_spec);

        MoEContinuationDomainSpec shared_spec;
        shared_spec.domain = plan.shared_expert_domain;
        shared_spec.dense_tp_enabled = continuation_spec.dense_tp_enabled &&
                                       continuation_spec.shared_expert_uses_dense_tp &&
                                       shared_spec.domain == continuation_spec.domain;
        validateDenseRole("shared expert", shared_spec);

        if (plan.routed_tiers.empty())
        {
            addError("enabled routed-expert placement plan must declare at least one routed tier");
        }

        std::unordered_map<std::string, size_t> tiers_by_name;
        std::unordered_map<int, size_t> tiers_by_priority;
        std::unordered_set<std::string> routed_domain_names;
        int fallback_count = 0;
        int fallback_priority = 0;
        bool any_resolved_quota = false;
        for (size_t tier_idx = 0; tier_idx < plan.routed_tiers.size(); ++tier_idx)
        {
            const auto &tier = plan.routed_tiers[tier_idx];
            if (tier.name.empty())
            {
                addError("routed tier name must not be empty");
            }
            else
            {
                auto inserted = tiers_by_name.emplace(tier.name, tier_idx).second;
                if (!inserted)
                {
                    addError("duplicate routed tier name: " + tier.name);
                }
            }

            const auto priority_inserted =
                tiers_by_priority.emplace(tier.priority, tier_idx).second;
            if (!priority_inserted)
            {
                addError(
                    "duplicate routed tier priority " +
                    std::to_string(tier.priority) +
                    "; priorities must be unique because tier names and "
                    "declaration order carry no preference semantics");
            }

            if (!tier.resolved_live_experts_per_layer.empty())
            {
                any_resolved_quota = true;
                if (options.layer_count > 0 &&
                    tier.resolved_live_experts_per_layer.size() !=
                        static_cast<size_t>(options.layer_count))
                {
                    addError(
                        "routed tier '" + tier.name +
                        "' resolved live quota does not cover every model layer");
                }
                for (size_t layer = 0;
                     layer < tier.resolved_live_experts_per_layer.size();
                     ++layer)
                {
                    const int quota =
                        tier.resolved_live_experts_per_layer[layer];
                    if (quota < 0 ||
                        (options.routed_expert_count > 0 &&
                         quota > options.routed_expert_count))
                    {
                        addError(
                            "routed tier '" + tier.name +
                            "' has invalid resolved live quota at layer " +
                            std::to_string(layer));
                    }
                    if (tier.max_experts_per_layer > 0 &&
                        quota > tier.max_experts_per_layer)
                    {
                        addError(
                            "routed tier '" + tier.name +
                            "' resolved live quota exceeds max_experts_per_layer at layer " +
                            std::to_string(layer));
                    }
                }
            }

            if (tier.isStorageTier())
            {
                if (!tier.domain.empty())
                {
                    addError("storage routed tier '" + tier.name +
                             "' holds no compute participants and must not reference a compute domain");
                }
                if (!tier.fallback)
                {
                    addError("storage routed tier '" + tier.name +
                             "' must be declared as a fallback tier");
                }
                if (tier.priority <= 0)
                {
                    addError("storage routed tier '" + tier.name +
                             "' must have positive numeric priority (> 0)");
                }
            }
            else if (tier.domain.empty())
            {
                addError("routed tier '" + tier.name + "' domain must not be empty");
            }
            else if (domains_by_name.find(tier.domain) == domains_by_name.end())
            {
                addError("routed tier '" + tier.name +
                         "' references unknown routed expert domain: " + tier.domain);
            }
            else
            {
                routed_domain_names.insert(tier.domain);
            }

            if (tier.fallback)
            {
                ++fallback_count;
                fallback_priority = tier.priority;
            }
        }

        int storage_tier_count = 0;
        int storage_tier_priority = 0;
        for (const auto &tier : plan.routed_tiers)
        {
            if (tier.isStorageTier())
            {
                ++storage_tier_count;
                storage_tier_priority = tier.priority;
            }
        }
        if (storage_tier_count > 1)
        {
            addError("enabled routed-expert placement plan must declare at most one storage tier");
        }
        if (storage_tier_count == 1)
        {
            for (const auto &tier : plan.routed_tiers)
            {
                if (!tier.isStorageTier() && tier.priority >= storage_tier_priority)
                {
                    addError(
                        "storage tier can only be the final-coverage tier with the strictly greatest numeric priority");
                    break;
                }
            }
        }

        if (fallback_count > 1)
        {
            addError("enabled routed-expert placement plan must declare at most one fallback tier");
        }

        if (fallback_count == 1)
        {
            for (const auto &tier : plan.routed_tiers)
            {
                if (!tier.fallback && tier.priority >= fallback_priority)
                {
                    addError(
                        "fallback tier must have the greatest numeric priority; "
                        "integer priority is the sole tier preference ordering");
                    break;
                }
            }
        }

        if (any_resolved_quota)
        {
            bool complete_resolved_quotas = true;
            const size_t resolved_layer_count =
                plan.routed_tiers.empty()
                    ? 0u
                    : plan.routed_tiers.front()
                          .resolved_live_experts_per_layer.size();
            for (const auto &tier : plan.routed_tiers)
            {
                if (tier.resolved_live_experts_per_layer.size() !=
                    resolved_layer_count)
                {
                    complete_resolved_quotas = false;
                    addError(
                        "every routed tier must carry the same complete resolved live-quota geometry");
                    break;
                }
            }
            if (options.routed_expert_count > 0 && complete_resolved_quotas)
            {
                for (size_t layer = 0; layer < resolved_layer_count; ++layer)
                {
                    size_t total = 0;
                    for (const auto &tier : plan.routed_tiers)
                    {
                        const int quota =
                            tier.resolved_live_experts_per_layer[layer];
                        if (quota >= 0)
                            total += static_cast<size_t>(quota);
                    }
                    if (total != static_cast<size_t>(
                                     options.routed_expert_count))
                    {
                        addError(
                            "resolved routed tier quotas do not cover every expert at layer " +
                            std::to_string(layer));
                    }
                }
            }
        }

        if (fallback_count == 0 && options.routed_expert_count > 0 && !plan.routed_tiers.empty())
        {
            bool all_non_fallback_capacity_known = true;
            size_t non_fallback_capacity = 0;
            for (const auto &tier : plan.routed_tiers)
            {
                if (tier.fallback)
                    continue;
                if (tier.max_experts_per_layer <= 0)
                {
                    all_non_fallback_capacity_known = false;
                    break;
                }
                non_fallback_capacity += static_cast<size_t>(tier.max_experts_per_layer);
            }

            if (all_non_fallback_capacity_known &&
                non_fallback_capacity < static_cast<size_t>(options.routed_expert_count))
            {
                addError("graph-native whole-expert routed placement has no fallback tier and non-fallback routed tier capacity covers only " +
                         std::to_string(non_fallback_capacity) + " of " +
                         std::to_string(options.routed_expert_count) +
                         " routed experts; increase routed tier capacity or configure one fallback tier");
            }
        }

        if (!plan.initial_layer_order_overrides.empty())
        {
            if (!plan.placements.empty())
            {
                addError(
                    "routed expert plan cannot declare both deferred initial "
                    "orders and concrete placements");
            }
            if (plan.residency_policy ==
                    RoutedExpertResidencyPolicy::ExplicitMasks ||
                plan.residency_policy ==
                    RoutedExpertResidencyPolicy::Disabled)
            {
                addError(
                    "deferred initial expert orders require a planner-owned "
                    "residency policy");
            }

            std::unordered_set<int> ordered_layers;
            for (const auto &order : plan.initial_layer_order_overrides)
            {
                if (order.layer < plan.first_model_layer)
                {
                    addError(
                        "deferred initial expert order precedes its model-layer interval");
                    continue;
                }
                if (options.layer_count > 0 &&
                    (order.layer < plan.first_model_layer ||
                     order.layer - plan.first_model_layer >= options.layer_count))
                {
                    addError(
                        "deferred initial expert order references layer "
                        "outside validation range: " +
                        std::to_string(order.layer));
                }
                if (!ordered_layers.insert(order.layer).second)
                {
                    addError(
                        "duplicate deferred initial expert order for layer: " +
                        std::to_string(order.layer));
                }
                if (order.expert_ids.empty())
                {
                    addError(
                        "deferred initial expert order for layer " +
                        std::to_string(order.layer) +
                        " must contain at least one expert");
                    continue;
                }
                if (options.routed_expert_count > 0 &&
                    static_cast<int>(order.expert_ids.size()) !=
                        options.routed_expert_count)
                {
                    addError(
                        "deferred initial expert order for layer " +
                        std::to_string(order.layer) +
                        " does not contain every routed expert");
                }

                std::unordered_set<int> ordered_experts;
                for (const int expert_id : order.expert_ids)
                {
                    if (expert_id < 0 ||
                        (options.routed_expert_count > 0 &&
                         expert_id >= options.routed_expert_count))
                    {
                        addError(
                            "deferred initial expert order for layer " +
                            std::to_string(order.layer) +
                            " references expert outside validation range: " +
                            std::to_string(expert_id));
                        continue;
                    }
                    if (!ordered_experts.insert(expert_id).second)
                    {
                        addError(
                            "deferred initial expert order for layer " +
                            std::to_string(order.layer) +
                            " repeats expert " +
                            std::to_string(expert_id));
                    }
                }
            }

        }

        if (!plan.placements.empty())
        {
            std::unordered_set<int> covered_layers;
            for (const auto &placement : plan.placements)
            {
                if (placement.layer < plan.first_model_layer)
                {
                    addError("expert layer placement precedes its model-layer interval");
                    continue;
                }

                if (options.layer_count > 0 && placement.layer - plan.first_model_layer >= options.layer_count)
                {
                    addError("expert layer placement references layer outside validation range: " + std::to_string(placement.layer));
                }

                if (!covered_layers.insert(placement.layer).second)
                {
                    addError("duplicate expert layer placement for layer: " + std::to_string(placement.layer));
                }

                if (options.routed_expert_count > 0 &&
                    static_cast<int>(placement.routed_expert_tier.size()) != options.routed_expert_count)
                {
                    addError("expert layer placement for layer " + std::to_string(placement.layer) +
                             " does not cover every routed expert");
                }

                if (placement.routed_expert_tier.empty())
                {
                    addError("expert layer placement for layer " + std::to_string(placement.layer) +
                             " must assign at least one routed expert");
                }

                std::vector<int> tier_assignment_counts(plan.routed_tiers.size(), 0);
                for (size_t expert_id = 0; expert_id < placement.routed_expert_tier.size(); ++expert_id)
                {
                    const int tier_idx = placement.routed_expert_tier[expert_id];
                    if (tier_idx < 0)
                    {
                        addError("expert layer placement for layer " + std::to_string(placement.layer) +
                                 " leaves routed expert " + std::to_string(expert_id) + " without a tier");
                    }
                    else if (tier_idx >= static_cast<int>(plan.routed_tiers.size()))
                    {
                        addError("expert layer placement for layer " + std::to_string(placement.layer) +
                                 " routes expert " + std::to_string(expert_id) + " to unknown tier index " +
                                 std::to_string(tier_idx));
                    }
                    else
                    {
                        ++tier_assignment_counts[static_cast<size_t>(tier_idx)];
                    }
                }

                for (size_t tier_idx = 0; tier_idx < plan.routed_tiers.size(); ++tier_idx)
                {
                    const auto &tier = plan.routed_tiers[tier_idx];
                    if (!tier.resolved_live_experts_per_layer.empty() &&
                        placement.layer >= 0 &&
                        static_cast<size_t>(placement.layer - plan.first_model_layer) <
                            tier.resolved_live_experts_per_layer.size() &&
                        tier_assignment_counts[tier_idx] !=
                            tier.resolved_live_experts_per_layer[
                                static_cast<size_t>(placement.layer - plan.first_model_layer)])
                    {
                        addError(
                            "expert layer placement for layer " +
                            std::to_string(placement.layer) +
                            " assigns " +
                            std::to_string(tier_assignment_counts[tier_idx]) +
                            " routed experts to tier '" + tier.name +
                            "' but its resolved live quota is " +
                            std::to_string(
                                tier.resolved_live_experts_per_layer[
                                    static_cast<size_t>(placement.layer - plan.first_model_layer)]));
                    }
                    if (tier.max_experts_per_layer > 0 &&
                        tier_assignment_counts[tier_idx] > tier.max_experts_per_layer)
                    {
                        addError("expert layer placement for layer " + std::to_string(placement.layer) +
                                 " assigns " + std::to_string(tier_assignment_counts[tier_idx]) +
                                 " routed experts to tier '" + tier.name +
                                 "' but max_experts_per_layer is " +
                                 std::to_string(tier.max_experts_per_layer));
                    }
                }
            }

            if (options.layer_count > 0)
            {
                for (int layer = plan.first_model_layer;
                     layer < plan.first_model_layer + options.layer_count; ++layer)
                {
                    if (covered_layers.find(layer) == covered_layers.end())
                    {
                        addError("missing expert layer placement for layer: " + std::to_string(layer));
                    }
                }
            }
        }

        if (plan.topology == RoutedExpertPlacementTopology::SingleDomain)
        {
            std::unordered_set<std::string> routed_domains;
            for (const auto &tier : plan.routed_tiers)
            {
                if (!tier.domain.empty())
                    routed_domains.insert(tier.domain);
            }

            if (routed_domains.size() > 1)
            {
                addError("SingleDomain routed-expert plans must use one routed compute domain");
            }
        }

        if (plan.authority_execution !=
            MoEOverlayAuthorityExecutionKind::Unresolved)
        {
            try
            {
                const auto required =
                    resolveMoEOverlayAuthorityExecutionKind(plan);
                if (plan.authority_execution != required)
                {
                    addError(
                        "authority execution '" +
                        std::string(toString(plan.authority_execution)) +
                        "' does not match topology-required '" +
                        std::string(toString(required)) + "'");
                }
            }
            catch (const std::invalid_argument &error)
            {
                addError(error.what());
            }
        }

        return result;
    }

    inline bool isValidMoERoutedExpertPlacementPlan(
        const MoERoutedExpertPlacementPlan &plan,
        const MoERoutedExpertPlacementValidationOptions &options = {})
    {
        return validateMoERoutedExpertPlacementPlan(plan, options).ok();
    }

    inline void validateMoERoutedExpertPlacementPlanOrThrow(
        const MoERoutedExpertPlacementPlan &plan,
        const MoERoutedExpertPlacementValidationOptions &options = {})
    {
        auto result = validateMoERoutedExpertPlacementPlan(plan, options);
        if (result.ok())
            return;

        std::ostringstream message;
        message << "Invalid routed-expert placement plan:";
        for (const auto &error : result.errors)
        {
            message << "\n - " << error;
        }
        throw std::invalid_argument(message.str());
    }

} // namespace llaminar2
