/**
 * @file OrchestrationStartupPolicy.cpp
 * @brief Shared setup-only publication for CLI, saved config, and MPI admission.
 *
 * Serialize the canonical bucket ladder, never a second arithmetic estimate.
 * Refresh DebugEnv after publication because logging may have read its snapshot
 * before argument parsing. Kernels and capacity planning then observe exactly
 * the same policy as newly exec'd MPI children inheriting the environment.
 */
#include "OrchestrationStartupPolicy.h"
#include "OrchestrationConfig.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"
#include "execution/mtp/MTPWeightManifest.h"
#include "planning/ModelMemoryProfile.h"
#include "models/GraphTypes.h"
#include "models/ModelCapabilities.h"
#include "utils/DebugEnv.h"
#include "utils/Logger.h"
#include "utils/PrefillGraphBucketDefaults.h"
#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace llaminar2
{
    void resolveMTPStartupPolicy(OrchestrationConfig &config, const ModelMemoryProfile &model)
    {
        switch (config.mtp_activation_policy)
        {
        case MTPActivationPolicy::Automatic:
            // A programmatically supplied enabled runtime policy is explicit.
            // Otherwise the learned-block count selects the automatic intent;
            // directory completeness is required before any BOM is admitted.
            config.mtp.enabled = config.mtp.enabled || model.mtp_layer_count > 0;
            break;
        case MTPActivationPolicy::Enabled:
            config.mtp.enabled = true;
            break;
        case MTPActivationPolicy::Disabled:
            config.mtp.enabled = false;
            break;
        }
        if (retainsMTPGraphCapacity(config.mtp))
        {
            const auto manifest = discoverMTPWeightManifest(model, true);
            if (!manifest.available)
            {
                auto diagnostic = manifest.diagnostic;
                if (!manifest.missing_required.empty())
                    diagnostic += "; missing required tensor: " + manifest.missing_required.front();
                throw std::invalid_argument(diagnostic +
                    "; supply complete learned MTP/NextN weights or use --no-mtp "
                    "without retained MTP graph capacity");
            }
        }
        config.mtp_activation_policy = config.mtp.enabled
            ? MTPActivationPolicy::Enabled : MTPActivationPolicy::Disabled;
    }

    namespace
    {
        bool isCPUOnlyDenseConfig(const OrchestrationConfig &config, bool cpu_only_cluster)
        {
            if (config.moe_routed_expert_plan && !config.moe_routed_expert_plan->domains.empty())
            {
                const auto &plan = *config.moe_routed_expert_plan;
                const RoutedExpertDomain *cont = &plan.domains.front();
                if (!plan.continuation_domain.empty())
                {
                    for (const auto &d : plan.domains)
                    {
                        if (d.name == plan.continuation_domain)
                        {
                            cont = &d;
                            break;
                        }
                    }
                }
                if (!cont->participants.empty())
                {
                    for (const auto &p : cont->participants)
                        if (!p.isCPU()) return false;
                    return true;
                }
            }
            if (!config.tp_devices.empty())
            {
                for (const auto &p : config.tp_devices)
                    if (!p.isCPU()) return false;
                return true;
            }
            if (!config.domain_definitions.empty())
            {
                bool saw_device = false;
                for (const auto &d : config.domain_definitions)
                {
                    for (const auto &p : d.devices)
                    {
                        saw_device = true;
                        if (!p.isCPU()) return false;
                    }
                }
                if (saw_device) return true;
            }
            return cpu_only_cluster;
        }
    } // namespace

    void resolveModelCollectiveStartupPolicy(
        OrchestrationConfig &config,
        const ModelMemoryProfile &model,
        bool cpu_only_cluster)
    {
        const auto caps = modelCapabilitiesOf(model.architecture);
        if (!caps.requiresFP32DenseCollectives())
            return;
        const auto precision = GraphConfig::normalizeAllreducePrecisionOverride(config.tp_allreduce_precision_override);
        if (caps.cpu_dense_collectives_any_precision && isCPUOnlyDenseConfig(config, cpu_only_cluster))
        {
            config.tp_allreduce_precision_override = precision.empty() ? "fp16" : precision;
            return;
        }
        if (!precision.empty() && precision != "fp32")
            throw std::invalid_argument("DeepSeek V4: dense TP collectives are FP32; --tp-allreduce-precision " +
                config.tp_allreduce_precision_override + " is not admitted");
        config.tp_allreduce_precision_override = "fp32";
    }

    void resolveModelPlacementStartupPolicy(OrchestrationConfig &config, const ModelMemoryProfile &model)
    {
        const auto caps = modelCapabilitiesOf(model.architecture);
        if (auto &storage = config.ngram_table_policy.storage; caps.automatic_row_table_in_ram && storage == ImmutableRowStoragePreference::Automatic)
            storage = ImmutableRowStoragePreference::RAM;
        if (auto &prefix = config.prefix_cache; caps.prefix_slots == 0 && prefix.slots)
            throw std::invalid_argument("--prefix-cache-slots: only DeepSeek V4.1 keeps whole conversations on its devices; the budgets --prefix-cache-*-budget-mb size the prefix cache of this model");
        else if (caps.prefix_slots > 0 && prefix.slots == 0)
            prefix.enabled = false; // No slot is no cache, whichever option came last.
        else if (caps.prefix_slots > 0 && prefix.enabled)
        {
            if (prefix.storage_authored && prefix.storage_mode != PrefixCacheStorageMode::Device) throw std::invalid_argument(std::string(caps.prefix_slots_message));
            prefix.storage_mode = PrefixCacheStorageMode::Device;
            if (!prefix.slots) prefix.slots = caps.prefix_slots;
        }
        // Cards that compute its dense layers do so together: a copy of them on every card would leave less room for experts and save nothing.
        if (caps.participants == ModelParticipants::CardsWithCPUExperts && config.moe_routed_expert_plan &&
            config.moe_routed_expert_plan->continuation_dense_policy_intent == MoEContinuationDensePolicyIntent::Automatic)
        {
            auto plan = std::make_shared<MoERoutedExpertPlacementPlan>(*config.moe_routed_expert_plan);
            const auto cards = std::ranges::find(plan->domains, plan->continuation_domain, &RoutedExpertDomain::name);
            if (cards != plan->domains.end() && cards->participants.size() > 1)
            {
                plan->continuation_domain_spec.setDensePolicy(DenseParallelPolicy::TensorParallel);
                plan->continuation_dense_policy_intent = MoEContinuationDensePolicyIntent::Explicit;
                config.moe_routed_expert_plan = std::move(plan);
            }
        }
        if (!caps.reassigned_routed_rows && config.moe_routed_expert_plan)
            for (const auto &domain : config.moe_routed_expert_plan->domains)
                if (domain.routed_prefill_assignment_policy == RoutedExpertAssignmentPolicy::LeastLoadedResident ||
                    domain.routed_decode_assignment_policy == RoutedExpertAssignmentPolicy::LeastLoadedResident)
                    throw std::invalid_argument(std::string(caps.reassigned_routed_rows_message));
        if (!caps.sharded_routed_experts)
        {
            const auto whole = [](RoutedExpertComputePolicy policy) {
                return policy == RoutedExpertComputePolicy::Unspecified || policy == RoutedExpertComputePolicy::Automatic || policy == RoutedExpertComputePolicy::Apportioned;
            };
            if (!whole(config.routed_expert_compute_policy) ||
                (config.moe_routed_expert_plan && !std::ranges::all_of(config.moe_routed_expert_plan->domains, whole, &RoutedExpertDomain::routed_compute_policy)))
                throw std::invalid_argument(std::string(caps.sharded_routed_experts_message));
            config.routed_expert_compute_policy = RoutedExpertComputePolicy::Apportioned;
            // An unspecified domain of several cards would otherwise cut its experts.
            if (config.moe_routed_expert_plan)
            {
                auto plan = std::make_shared<MoERoutedExpertPlacementPlan>(*config.moe_routed_expert_plan);
                const auto keepWhole = [](auto &domain) { domain.routed_compute_policy = RoutedExpertComputePolicy::Apportioned; };
                std::ranges::for_each(plan->domains, keepWhole);
                std::ranges::for_each(plan->dense_domains, keepWhole);
                std::ranges::for_each(config.domain_definitions, keepWhole);
                config.moe_routed_expert_plan = std::move(plan);
            }
        }
        if (!caps.moving_routed_experts)
        {
            auto &mode = config.moe_rebalance.mode;
            const bool tiers = config.moe_routed_expert_plan && config.moe_routed_expert_plan->enabled;
            if (mode == MoERebalanceRuntimeMode::Observe && !tiers) throw std::invalid_argument(std::string(caps.observed_routes_message));
            if (mode == MoERebalanceRuntimeMode::Dynamic)
            {
                if (tiers) throw std::invalid_argument(std::string(caps.moving_routed_experts_message));
                // Without a tier there is no other place for an expert, and the default of dynamic maintenance has nothing to do.
                LOG_INFO("[" << model.architecture << "] without an --expert-tier no expert can move; --moe-residency-maintenance dynamic is off");
                mode = MoERebalanceRuntimeMode::Off;
            }
        }
    }

    void publishOrchestrationStartupPolicy(const OrchestrationConfig &config)
    {
        // A lossless metadata document may describe an internal runtime scope;
        // public startup must reject it before publishing any process policy.
        if (config.mtp.depth_policy.scope != MTPDepthPolicyScope{})
            throw std::invalid_argument("MTP learned-policy scope is runtime-derived and cannot be authored in startup configuration");
        std::optional<std::string> buckets;
        if (config.prefill_max_bucket_size)
        {
            // Validate before any publication, including deterministic policy.
            std::ostringstream serialized;
            for (const int rows : prefillGraphBucketSizes(*config.prefill_max_bucket_size))
            {
                if (serialized.tellp() > 0) serialized << ',';
                serialized << rows;
            }
            buckets = serialized.str();
        }
        if (buckets && setenv("LLAMINAR_PREFILL_GRAPH_BUCKET_SIZES", buckets->c_str(), 1) != 0)
            throw std::runtime_error("Could not publish captured-prefill startup policy");
        if (config.deterministic && setenv("LLAMINAR_DETERMINISTIC", "1", 1) != 0)
            throw std::runtime_error("Could not publish deterministic startup policy");
        if (buckets || config.deterministic) mutableDebugEnv().reload();
    }
}
