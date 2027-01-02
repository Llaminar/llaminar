/**
 * @file ExecutionPlanBuilder.cpp
 * @brief Implementation of ExecutionPlanBuilder
 *
 * Translates OrchestrationConfig into per-rank RankExecutionPlans.
 *
 * Two modes of operation:
 * 1. Named domains: Uses --define-domain and --pp-stage for complex configs
 * 2. Simple TP/PP: Uses --tp, --pp, --device for straightforward cases
 * Physical CPU locality comes only from the gathered observation, never from
 * communicator rank order or a presumed contiguous NUMA numbering scheme.
 * Automatic terminal-head placement is bounded by authenticated model geometry,
 * complete physical membership, ordinary terminal-row demand and measured
 * retained verifier families.
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#include "ExecutionPlanBuilder.h"
#include "planning/RankHardwareOwnership.h"
#include "../moe/MoERoutedExpertPlacementPlan.h"
#include "../../utils/Logger.h"
#include "../../backends/ComputeBackend.h"
#include <optional>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include "models/ModelCapabilities.h"

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Classify only card identities with measured MTP defaults.
         * @param device Startup inventory, never a hot-path backend query.
         * @return Portable for CPU, unknown cards, or ambiguous marketing names.
         */
        MTPDepthDefaultsProfile mtpProfileForCard(const DeviceInfo &device)
        {
            std::string name = device.name;
            std::transform(name.begin(), name.end(), name.begin(),
                           [](unsigned char c) { return std::toupper(c); });
            if (device.type == DeviceType::CUDA && name.ends_with("RTX 3090"))
                return MTPDepthDefaultsProfile::CUDARTX3090;
            // HIP reports "AMD Instinct MI60 / MI50" on the measured MI50.
            // Its 60-CU inventory disambiguates that shared marketing string;
            // the MI60 and other gfx906 cards must not inherit this result.
            if (device.type == DeviceType::ROCm &&
                name.find("MI50") != std::string::npos && device.compute_units == 60)
                return MTPDepthDefaultsProfile::ROCmMI50;
            return MTPDepthDefaultsProfile::Portable;
        }

        /**
         * @brief Resolve a profile only when every domain participant agrees.
         * @param devices Complete continuation membership, including remote GPUs.
         * @param ranks Aligned inventory owners, or empty for address-only lookup.
         * @param inventory Canonical gathered hardware inventory.
         * @return One measured card profile, or Portable for uncharacterized mixes.
         * @throws std::invalid_argument for malformed participant/owner geometry.
         *
         * Never classify from the first GPU or include unrelated expert tiers.
         * Missing identity is uncharacterized hardware, not evidence that the
         * rest of a domain is homogeneous. Placement validation separately owns
         * missing-device rejection.
         */
        MTPDepthDefaultsProfile mtpProfileForDomain(
            const std::vector<GlobalDeviceAddress> &devices,
            const std::vector<int> &ranks,
            const ClusterInventory &inventory)
        {
            if (!ranks.empty() && ranks.size() != devices.size())
                throw std::invalid_argument("MTP default domain has mismatched device/rank membership");
            std::optional<MTPDepthDefaultsProfile> common;
            for (std::size_t index = 0; index < devices.size(); ++index)
            {
                const auto &address = devices[index];
                if (!address.isGPU())
                    return MTPDepthDefaultsProfile::Portable;
                bool found = false;
                for (const auto &rank : inventory.ranks)
                {
                    if ((!ranks.empty() && ranks[index] != rank.rank) ||
                        (!address.isLocal() && address.hostname != rank.hostname))
                        continue;
                    for (const auto &device : rank.gpus)
                    {
                        if (device.type != address.device_type ||
                            device.local_device_id != address.device_ordinal ||
                            (device.numa_node >= 0 && address.numa_node >= 0 &&
                             device.numa_node != address.numa_node))
                            continue;
                        const auto profile = mtpProfileForCard(device);
                        if (profile == MTPDepthDefaultsProfile::Portable ||
                            (common && *common != profile))
                            return MTPDepthDefaultsProfile::Portable;
                        common = profile;
                        found = true;
                    }
                }
                if (!found)
                    return MTPDepthDefaultsProfile::Portable;
            }
            return common.value_or(MTPDepthDefaultsProfile::Portable);
        }

        /** @brief Closed measured ordinary domain, derived from existing plan owners. */
        enum class OrdinaryHeadDomain
        {
            Unmeasured,
            EqualLocalFullModelSingleRow
        };

        /**
         * @brief Classify the measured ordinary domain without another placement ledger.
         * @param config Authored batch and all-phase dense TP intent; no KV extent is a logit-row count.
         * @param model Authenticated complete transformer interval.
         * @param plans Already-built runtime owners, including typed output-row demand.
         * @param weights Actual terminal-domain vocabulary shares; empty means equal.
         * @param single_full_stage Whether the exact terminal domain owns one full model stage.
         * @return The measured single-request equal local domain, or Unmeasured.
         *
         * This startup decision inspects the demand present in the returned plan.
         * A later diagnostic declaration cannot retroactively re-resolve Auto;
         * callers requiring another head policy retain the explicit override.
         */
        OrdinaryHeadDomain ordinaryHeadDomain(
            const OrchestrationConfig &config, const ModelConfig &model,
            const std::vector<RankExecutionPlan> &plans,
            const std::vector<float> &weights, bool single_full_stage)
        {
            if (plans.empty() || config.batch_size != 1 ||
                config.disable_gpu_tp || config.heterogeneous_mode)
                return OrdinaryHeadDomain::Unmeasured;
            if (config.moe_routed_expert_plan && config.moe_routed_expert_plan->enabled &&
                config.moe_routed_expert_plan->continuation_domain_spec.effectiveDensePolicy() !=
                    DenseParallelPolicy::TensorParallel)
                return OrdinaryHeadDomain::Unmeasured;

            const RankExecutionPlan *terminal_plan = nullptr;
            if (single_full_stage)
            {
                if (plans.size() != 1)
                    return OrdinaryHeadDomain::Unmeasured;
                const auto &plan = plans.front();
                if (!plan.has_embedding || !plan.has_lm_head || plan.first_layer != 0 ||
                    plan.last_layer != model.n_layers - 1 || plan.usesPipelineParallel() ||
                    plan.usesLocalPP() || plan.usesGlobalTP())
                    return OrdinaryHeadDomain::Unmeasured;
                terminal_plan = &plan;
            }
            else
            {
                // Multi-rank cross-domain full-model pipeline: every rank owns
                // one contiguous non-overlapping stage slice with no local-PP or
                // global-TP, covering [0, n_layers - 1] cleanly so the terminal
                // homogeneous local GPU TP domain can run VocabularySharded
                // LM_HEAD + compact 8B shard-local argmax on ordinary decode.
                if (plans.size() < 2)
                    return OrdinaryHeadDomain::Unmeasured;
                std::vector<const RankExecutionPlan *> stage_plans;
                stage_plans.reserve(plans.size());
                for (const auto &plan : plans)
                {
                    if (!plan.usesPipelineParallel() || plan.usesLocalPP() ||
                        plan.usesGlobalTP() || plan.first_layer < 0 ||
                        plan.last_layer < plan.first_layer ||
                        plan.last_layer >= model.n_layers)
                        return OrdinaryHeadDomain::Unmeasured;
                    stage_plans.push_back(&plan);
                }
                std::sort(stage_plans.begin(), stage_plans.end(),
                    [](const RankExecutionPlan *a, const RankExecutionPlan *b)
                    { return a->first_layer < b->first_layer; });
                if (stage_plans.front()->first_layer != 0 ||
                    !stage_plans.front()->has_embedding ||
                    stage_plans.front()->has_lm_head ||
                    stage_plans.back()->last_layer != model.n_layers - 1 ||
                    !stage_plans.back()->has_lm_head ||
                    stage_plans.back()->has_embedding)
                    return OrdinaryHeadDomain::Unmeasured;
                for (std::size_t i = 0; i < stage_plans.size(); ++i)
                {
                    if (i > 0 && stage_plans[i - 1]->last_layer + 1 != stage_plans[i]->first_layer)
                        return OrdinaryHeadDomain::Unmeasured;
                    if (i > 0 && i + 1 < stage_plans.size() &&
                        (stage_plans[i]->has_embedding || stage_plans[i]->has_lm_head))
                        return OrdinaryHeadDomain::Unmeasured;
                }
                terminal_plan = stage_plans.back();
            }

            if ((terminal_plan->local_tp_backend != CollectiveBackendType::RCCL &&
                 terminal_plan->local_tp_backend != CollectiveBackendType::NCCL) ||
                terminal_plan->runtime.ordinary_terminal_projection.hasExplicitRows())
                return OrdinaryHeadDomain::Unmeasured;
            if (!weights.empty() && (weights.size() != terminal_plan->local_tp_devices.size() ||
                !std::isfinite(weights.front()) || weights.front() <= 0 ||
                !std::all_of(weights.begin(), weights.end(),
                    [&](float weight) { return weight == weights.front(); })))
                return OrdinaryHeadDomain::Unmeasured;
            return OrdinaryHeadDomain::EqualLocalFullModelSingleRow;
        }

        /**
         * @brief Seal terminal-head intent using its complete execution domain.
         * @param requested Automatic intent or an explicit physical policy.
         * @param devices Terminal/continuation participants, excluding expert-only tiers.
         * @param ranks Aligned physical owners, including repeated remote ordinals.
         * @param inventory Canonical gathered hardware facts.
         * @param model Authenticated architecture, geometry, and terminal format.
         * @param mtp Requested retained graph/sidecar policy.
         * @param ordinary_domain Existing plan's ordinary demand and terminal ownership.
         * @return CPU shards, measured GPU families' shards, or accelerator mirrors.
         * @throws std::invalid_argument if automatic intent has no domain to inspect.
         *
         * CPU projection work benefits from sharing the vocabulary across sockets.
         * The RTX 3090 and MI50 results are bounded to the native Q6_K head and
         * three-/sixteen-row dynamic verifier families on one rank. Both retain
         * the replicated sidecar and prove their native vocabulary publication.
         * Ordinary and single-request MTP QFN heads across all native quantised
         * terminal-head codebooks (`Q8_0`, `Q6_K`, etc.) on homogeneous rank-local
         * MI50 and RTX 3090 domains use `VocabularySharded` with native local
         * vocabulary gather (ordinary non-MTP remains bounded to an equal full-model
         * local domain, one selected final row, and no retained MTP capacity).
         * Other architectures, unauthenticated/absent sources, distributed cliques
         * and explicit choices retain their own policies. No model path or filename participates.
         */
        /** @return Whether one participant computes the dense layers and, beside a CUDA card, only CPUs hold routed experts. */
        bool isCardsWithCPUExperts(const std::vector<RankExecutionPlan> &plans, const MoERoutedExpertPlacementPlan *experts)
        {
            const auto cuda = [](const GlobalDeviceAddress &member) { return member.device_type == DeviceType::CUDA; };
            if (!experts || !experts->enabled)
                return plans.size() == 1u && plans.front().local_tp_devices.size() <= 1u && plans.front().local_pp_devices.empty() && plans.front().my_domains.empty();
            const auto domain = std::ranges::find(experts->domains, experts->continuation_domain, &RoutedExpertDomain::name);
            if (domain == experts->domains.end() || domain->participants.empty() ||
                (domain->participants.size() > 1u && !std::ranges::all_of(domain->participants, cuda)) ||
                (!experts->shared_expert_domain.empty() && experts->shared_expert_domain != domain->name) ||
                (!experts->base_model_domain.empty() && experts->base_model_domain != domain->name))
                return false;
            return experts->domains.size() == 1u ||
                   (domain->participants.front().device_type == DeviceType::CUDA && std::ranges::all_of(experts->domains, [&](const RoutedExpertDomain &other) {
                       return &other == &*domain || std::ranges::all_of(other.participants, [&](const GlobalDeviceAddress &member) {
                                  return member.isCPU() && member.sameHost(domain->participants.front());
                              });
                   }));
        }

        /** @brief Return true when a domain owns >=2 distinct homogeneous local GPUs on one rank. */
        bool isDistinctLocalGPUDomain(
            const std::vector<GlobalDeviceAddress> &devices,
            const std::vector<int> &ranks) noexcept
        {
            if (devices.size() < 2 || ranks.size() != devices.size())
                return false;
            for (std::size_t index = 0; index < devices.size(); ++index)
            {
                if ((devices[index].device_type != DeviceType::ROCm &&
                     devices[index].device_type != DeviceType::CUDA) ||
                    devices[index].device_type != devices.front().device_type ||
                    ranks[index] != ranks.front())
                    return false;
                for (std::size_t prior = 0; prior < index; ++prior)
                    if (devices[prior].device_type == devices[index].device_type &&
                        devices[prior].device_ordinal == devices[index].device_ordinal)
                        return false;
            }
            return true;
        }

        /**
         * @brief Seal sidecar dense/KV placement intent using the terminal execution domain.
         * @param requested Automatic intent or an explicit physical policy.
         * @param devices Terminal/continuation participants, excluding expert-only tiers.
         * @param ranks Aligned physical owners, including repeated remote ordinals.
         * @param model Authenticated architecture and geometry.
         * @return TensorParallel for homogeneous multi-GPU QFN domains, else ReplicatedPerParticipant.
         * @throws std::invalid_argument if automatic intent has no domain to inspect.
         *
         * Qwen4Exp (QFN) predictor `blk.48` dense Q/K/V/Wo and shifted KV cache are
         * already TP-sharded in the primary weight set; replicating them in
         * `AdditionalModelWeights` duplicates ~97 MiB/GPU and doubles/quadruples
         * predictor Q/Wo DRAM traffic. Homogeneous multi-GPU QFN domains therefore
         * default to `TensorParallel`, while non-QFN architectures (Qwen3.5/3.6) and
         * single-device/CPU domains retain `ReplicatedPerParticipant`.
         */
        MTPSidecarDensePolicy mtpSidecarDensePolicyForDomain(
            MTPSidecarDensePolicy requested,
            const std::vector<GlobalDeviceAddress> &devices,
            const std::vector<int> &ranks,
            const ModelConfig &model)
        {
            if (requested != MTPSidecarDensePolicy::Automatic)
            {
                (void)mtpSidecarDenseIsReplicated(requested); // Reject invalid enum values.
                return requested;
            }
            if (devices.empty())
                throw std::invalid_argument("MTP sidecar-dense defaults require a resolved execution domain");
            if (model.name == "qwen4exp" && isDistinctLocalGPUDomain(devices, ranks))
                return MTPSidecarDensePolicy::TensorParallel;
            return MTPSidecarDensePolicy::ReplicatedPerParticipant;
        }

        MTPTerminalHeadPolicy mtpHeadPolicyForDomain(
            MTPTerminalHeadPolicy requested,
            const std::vector<GlobalDeviceAddress> &devices,
            const std::vector<int> &ranks, const ClusterInventory &inventory,
            const ModelConfig &model, const MTPRuntimeConfig &mtp,
            OrdinaryHeadDomain ordinary_domain)
        {
            if (requested != MTPTerminalHeadPolicy::Automatic)
            {
                (void)mtpTerminalHeadIsMirrored(requested); // Reject invalid enum values.
                return requested;
            }
            if (devices.empty())
                throw std::invalid_argument("MTP terminal-head defaults require a resolved execution domain");
            const bool measured_model = model.name == "qwen35" && model.n_layers == 64 &&
                model.hidden_size == 5120 && model.intermediate_size == 17408 && model.vocab_size == 248320 &&
                model.n_heads == 24 && model.n_kv_heads == 4 && model.head_dim == 256 &&
                model.terminal_head_source.present && model.terminal_head_source.is_superblock &&
                model.terminal_head_source.codebook_id == native_quantised_formats::Q6_K.codebook_id;
            const int graph_maximum = resolveMTPMaximumDraftDepth(mtp);
            const bool measured_verifier = (graph_maximum == 2 || graph_maximum == 15) &&
                resolveMTPMaximumExecutionDraftDepth(mtp) == graph_maximum;
            const auto profile = mtpProfileForDomain(devices, ranks, inventory);
            const bool ordinary_qfn = model.name == "qwen4exp" &&
                ((model.n_layers == 48 && model.hidden_size == 2560 && model.intermediate_size == 640 &&
                  model.n_heads == 24) ||
                 (model.n_layers == 40 && model.hidden_size == 2048 && model.intermediate_size == 512 &&
                  model.n_heads == 16)) &&
                model.vocab_size == 248320 && model.n_kv_heads == 2 && model.head_dim == 256 &&
                model.terminal_head_source.present;
            const bool ordinary_nemochonk = model.name == "nemochonk" && model.n_layers == 40 &&
                model.hidden_size == 3072 && model.vocab_size == 262144 &&
                model.terminal_head_source.present;
            const bool distinct_local_gpu_domain = isDistinctLocalGPUDomain(devices, ranks);
            const bool measured_cards = profile == MTPDepthDefaultsProfile::CUDARTX3090 ||
                profile == MTPDepthDefaultsProfile::ROCmMI50;
            // Any homogeneous rank-local MI50 / RTX 3090 domain (>=2 distinct GPUs) benefits from
            // VocabularySharded LM_HEAD + NativeVocabularyAllGather on both ordinary and MTP decode
            // across all authenticated native quantised terminal-head codebooks (Q8_0, Q6_K, etc.).
            if ((ordinary_qfn || ordinary_nemochonk) && distinct_local_gpu_domain &&
                measured_cards &&
                ((!mtp.enabled && !retainsMTPGraphCapacity(mtp) &&
                  ordinary_domain == OrdinaryHeadDomain::EqualLocalFullModelSingleRow) ||
                 (mtp.enabled && mtp.max_request_batch == 1)))
                return MTPTerminalHeadPolicy::VocabularySharded;
            // The DeepSeek-V4 head is one gigabyte of floating-point weights, a sixth of the bytes that a decode step reads. In an equal local
            // domain every card projects its share of the vocabulary, and greedy decode exchanges one (value, id) pair per card. Measured on
            // two H100 cards. This model has no ROCm implementation yet; when it gets one, this choice needs its own measurement there.
            if (model.name == "deepseek4" && distinct_local_gpu_domain && devices.front().device_type == DeviceType::CUDA &&
                !mtp.enabled && !retainsMTPGraphCapacity(mtp) &&
                ordinary_domain == OrdinaryHeadDomain::EqualLocalFullModelSingleRow)
                return MTPTerminalHeadPolicy::VocabularySharded;
            // Its cards always compute every dense layer together. A whole head on each of them would take the place of 34 routed experts per card.
            if (model.name == "deepseek41" && distinct_local_gpu_domain && devices.front().device_type == DeviceType::CUDA)
                return MTPTerminalHeadPolicy::VocabularySharded;
            const auto resolved_sidecar_policy = mtpSidecarDensePolicyForDomain(
                mtp.sidecar_dense_policy, devices, ranks, model);
            if (measured_model && mtp.enabled && mtp.max_request_batch == 1 &&
                mtp.depth_policy.mode == MTPDepthPolicyMode::Dynamic && measured_verifier &&
                resolved_sidecar_policy == MTPSidecarDensePolicy::ReplicatedPerParticipant &&
                distinct_local_gpu_domain && measured_cards)
                return MTPTerminalHeadPolicy::VocabularySharded;
            return std::all_of(devices.begin(), devices.end(), [](const auto &device)
                { return device.device_type == DeviceType::CPU; })
                ? MTPTerminalHeadPolicy::VocabularySharded
                : MTPTerminalHeadPolicy::MirroredFullVocabulary;
        }
    }

    // =========================================================================
    // Factory Function
    // =========================================================================

    std::unique_ptr<IExecutionPlanBuilder> createExecutionPlanBuilder()
    {
        return std::make_unique<ExecutionPlanBuilder>();
    }

    // =========================================================================
    // Public Methods
    // =========================================================================

    std::vector<RankExecutionPlan> ExecutionPlanBuilder::buildAllPlans(
        const OrchestrationConfig &config,
        const ModelConfig &model_config,
        const ClusterInventory &cluster_inventory)
    {
        // Automatic admission revisits this geometry for many candidates.
        // Keep participant details at TRACE; the selected orchestration
        // reports lifecycle summaries through its owning runner.
        LOG_TRACE("Building execution plans for " << cluster_inventory.world_size
                                                  << " ranks, model " << model_config.name);

        std::vector<RankExecutionPlan> plans;
        plans.reserve(cluster_inventory.world_size);

        if (config.usesNamedDomains())
        {
            LOG_TRACE("Using named domains mode");
            auto domains = resolveDomains(config, cluster_inventory);
            auto pp_stages = resolvePPStages(config, model_config, domains, cluster_inventory);

            for (int rank = 0; rank < cluster_inventory.world_size; ++rank)
            {
                plans.push_back(buildPlanWithDomains(
                    rank, config, model_config, cluster_inventory, domains, pp_stages));
            }

            // One immutable profile follows the continuation authority even on
            // ranks that host only sparse expert endpoints of another vendor.
            const ResolvedDomain *continuation = nullptr;
            if (config.moe_routed_expert_plan && config.moe_routed_expert_plan->enabled)
            {
                const auto &name = config.moe_routed_expert_plan->continuation_domain;
                const auto found = std::find_if(domains.begin(), domains.end(),
                    [&](const ResolvedDomain &domain) { return domain.name == name; });
                if (found == domains.end())
                    throw std::invalid_argument("MTP defaults cannot resolve the overlay continuation domain");
                continuation = &*found;
            }
            else if (!pp_stages.empty() && std::all_of(
                         pp_stages.begin(), pp_stages.end(),
                         [&](const ResolvedPPStage &stage)
                         { return stage.domain_name == pp_stages.front().domain_name; }))
            {
                // Unused declarations are not model participants. A single
                // execution domain may coexist with other named definitions.
                const auto found = std::find_if(domains.begin(), domains.end(),
                    [&](const ResolvedDomain &domain)
                    { return domain.name == pp_stages.front().domain_name; });
                if (found != domains.end())
                    continuation = &*found;
            }
            const auto profile = continuation
                ? mtpProfileForDomain(continuation->devices,
                                      continuation->device_ranks, cluster_inventory)
                : MTPDepthDefaultsProfile::Portable;

            // In a pipeline, terminal weights belong to the final stage, not
            // necessarily the first rank's primary device. An overlay instead
            // uses its declared continuation authority, never expert tiers.
            const ResolvedDomain *terminal = continuation;
            if (!terminal && !pp_stages.empty())
            {
                const auto &last = *std::max_element(pp_stages.begin(), pp_stages.end(),
                    [](const auto &left, const auto &right) { return left.stage_id < right.stage_id; });
                const auto found = std::find_if(domains.begin(), domains.end(),
                    [&](const auto &domain) { return domain.name == last.domain_name; });
                if (found != domains.end()) terminal = &*found;
            }
            const auto head_policy = mtpHeadPolicyForDomain(config.mtp.terminal_head_policy,
                terminal ? terminal->devices : std::vector<GlobalDeviceAddress>{},
                terminal ? terminal->device_ranks : std::vector<int>{}, cluster_inventory, model_config, config.mtp,
                ordinaryHeadDomain(config, model_config, plans,
                    terminal ? terminal->weights : std::vector<float>{},
                    terminal && pp_stages.size() == 1 &&
                        pp_stages.front().domain_name == terminal->name &&
                        pp_stages.front().first_layer == 0 &&
                        pp_stages.front().last_layer == model_config.n_layers - 1));
            const auto sidecar_policy = mtpSidecarDensePolicyForDomain(
                config.mtp.sidecar_dense_policy,
                terminal ? terminal->devices : std::vector<GlobalDeviceAddress>{},
                terminal ? terminal->device_ranks : std::vector<int>{},
                model_config);
            for (auto &plan : plans)
            {
                plan.runtime.mtp.depth_defaults_profile = profile;
                plan.runtime.mtp.sidecar_dense_policy = sidecar_policy;
                plan.runtime.mtp.terminal_head_policy = head_policy;
            }
        }
        else
        {
            LOG_TRACE("Using simple TP/PP mode");
            for (int rank = 0; rank < cluster_inventory.world_size; ++rank)
            {
                plans.push_back(buildSimplePlan(
                    rank, config, model_config, cluster_inventory));
                auto &plan = plans.back();
                plan.runtime.mtp.depth_defaults_profile = MTPDepthDefaultsProfile::Portable;
                if (!plan.usesPipelineParallel() && !plan.usesLocalPP() && !plan.usesGlobalTP())
                {
                    const auto devices = plan.local_tp_devices.empty()
                        ? std::vector<GlobalDeviceAddress>{plan.primary_device}
                        : plan.local_tp_devices;
                    plan.runtime.mtp.depth_defaults_profile = mtpProfileForDomain(
                        devices, std::vector<int>(devices.size(), rank), cluster_inventory);
                }
            }

            // Include every terminal TP peer before sealing policy. Earlier PP
            // stages may execute on another backend, but cannot change the head.
            std::vector<GlobalDeviceAddress> terminal_devices;
            std::vector<int> terminal_ranks;
            for (const auto &plan : plans)
            {
                if (!plan.has_lm_head) continue;
                if (!plan.local_pp_devices.empty())
                {
                    terminal_devices.push_back(plan.local_pp_devices.back());
                    terminal_ranks.push_back(plan.rank);
                }
                else if (!plan.local_tp_devices.empty())
                {
                    terminal_devices.insert(terminal_devices.end(),
                        plan.local_tp_devices.begin(), plan.local_tp_devices.end());
                    terminal_ranks.insert(terminal_ranks.end(), plan.local_tp_devices.size(), plan.rank);
                }
                else
                {
                    terminal_devices.push_back(plan.primary_device);
                    terminal_ranks.push_back(plan.rank);
                }
            }
            std::vector<float> terminal_weights;
            for (const auto &plan : plans)
            {
                if (plan.has_lm_head)
                {
                    terminal_weights = plan.local_tp_weights;
                    break;
                }
            }
            const auto head_policy = mtpHeadPolicyForDomain(
                config.mtp.terminal_head_policy, terminal_devices, terminal_ranks,
                cluster_inventory, model_config, config.mtp,
                ordinaryHeadDomain(config, model_config, plans,
                    terminal_weights,
                    config.pp_degree == 1));
            for (auto &plan : plans)
                plan.runtime.mtp.terminal_head_policy = head_policy;
            const auto sidecar_policy = mtpSidecarDensePolicyForDomain(
                config.mtp.sidecar_dense_policy, terminal_devices, terminal_ranks, model_config);
            for (auto &plan : plans)
                plan.runtime.mtp.sidecar_dense_policy = sidecar_policy;
        }

        const auto caps = modelCapabilitiesOf(model_config.name);
        // Every compute role, routed expert tiers included, must run on a
        // backend the model declares. Checked here, before any weight loads.
        const auto any_device = [&](const auto &predicate) {
            const bool planned = std::any_of(plans.begin(), plans.end(), [&](const auto &plan) {
                return predicate(plan.primary_device) || std::ranges::any_of(plan.local_tp_devices, predicate) ||
                    std::ranges::any_of(plan.local_pp_devices, predicate) ||
                    std::ranges::any_of(plan.local_pp_stage_tp_info, [&](const auto &stage) {
                        return std::ranges::any_of(stage.devices, predicate);
                    }) || std::ranges::any_of(plan.my_domains, [&](const auto &domain) {
                        return std::ranges::any_of(domain.devices, predicate);
                    });
            });
            return planned || (config.moe_routed_expert_plan &&
                std::ranges::any_of(config.moe_routed_expert_plan->domains, [&](const auto &domain) {
                    return std::ranges::any_of(domain.participants, predicate);
                }));
        };
        if (caps.compute != ModelBackendSupport{} && any_device([&](const GlobalDeviceAddress &device) {
                return !caps.compute.admits(device.device_type);
            }))
            throw std::invalid_argument(std::string(caps.unsupported_backend_message));
        for (const auto &plan : plans)
        {
            const auto &table = plan.runtime.ngram_table_policy;
            if (caps.row_table_whole_on_host && table.storage != ImmutableRowStoragePreference::RAM && table.storage != ImmutableRowStoragePreference::MemoryMapped)
                throw std::invalid_argument(std::string(caps.row_table_storage_message));
            if (caps.row_table_whole_on_host && table.isFixedHeadSharded())
                throw std::invalid_argument(model_config.name + ": the n-gram table stays whole; remove --ngram-distribution fixed-head-sharded");
            if (!caps.routed_expert_ssd_storage && plan.runtime.moe_expert_storage_policy.enabled())
                throw std::invalid_argument(std::string(caps.routed_expert_storage_message));
        }
        if (caps.prefix_slots > 0 && config.prefix_cache.enabled && (config.prefix_cache.storage_mode != PrefixCacheStorageMode::Device || config.prefix_cache.slots.value_or(0) < 1))
            throw std::invalid_argument(std::string(caps.prefix_slots_message));
        if (caps.participants == ModelParticipants::CardsWithCPUExperts && !isCardsWithCPUExperts(plans, config.moe_routed_expert_plan.get()))
            throw std::invalid_argument(std::string(caps.participants_message));
        if (!caps.several_requests && (config.batch_size != 1 || config.parallel > 1)) throw std::invalid_argument(std::string(caps.single_request_message));
        if (caps.rocm_whole_model_only)
        {
            std::optional<GlobalDeviceAddress> rocm;
            (void)any_device([&](const GlobalDeviceAddress &device) {
                if (device.device_type == DeviceType::ROCm) rocm = device;
                return rocm.has_value();
            });
            if (rocm && (plans.size() != 1u || any_device([&](const GlobalDeviceAddress &device) {
                    return device.device_type != DeviceType::ROCm || device.device_ordinal != rocm->device_ordinal;
                })))
                throw std::invalid_argument(std::string(caps.rocm_whole_model_message));
        }
        // The vision tower runs on the dense continuation; expert-only tiers
        // never execute it. Reject an unsupported continuation backend here,
        // before the tower or any weight loads.
        if (!config.mmproj_path.empty() &&
            std::any_of(plans.begin(), plans.end(), [&](const auto &plan) {
                const auto unsupported = [&](const GlobalDeviceAddress &device) {
                    return !caps.prompt_images.admits(device.device_type);
                };
                return unsupported(plan.primary_device) || std::ranges::any_of(plan.local_tp_devices, unsupported) ||
                    std::ranges::any_of(plan.local_pp_devices, unsupported);
            }))
            throw std::invalid_argument(std::string(caps.prompt_images_message));
        // A CUDA participant must be servable by the objects in this binary;
        // capability comes from the observed card the address names.
        if (caps.cuda_build_requirement != ModelCUDABuildRequirement::None && any_device([&](const GlobalDeviceAddress &device) {
                if (device.device_type != DeviceType::CUDA) return false;
                return std::ranges::any_of(cluster_inventory.ranks, [&](const RankInventory &rank) {
                    if (!device.isLocal() && rank.hostname != device.hostname) return false;
                    return std::ranges::any_of(rank.gpus, [&](const DeviceInfo &gpu) {
                        return gpu.type == DeviceType::CUDA && gpu.local_device_id == device.device_ordinal &&
                            !caps.admitsCUDACapability(gpu.compute_capability_major, gpu.compute_capability_minor);
                    });
                });
            }))
            throw std::invalid_argument(std::string(caps.cuda_build_message));

        // Declared ngram source/cache roles may be outside compute domains,
        // including opposite-vendor storage-only GPUs. Authenticate their
        // authored owner independently of which rank owns model arithmetic.
        if (config.ngram_table_policy.isGPUAdaptive())
            for (const auto &endpoint : config.ngram_table_policy.gpu_adaptive.placement.declaredParticipants())
            {
                const auto owner = std::find_if(cluster_inventory.ranks.begin(), cluster_inventory.ranks.end(),
                    [&](const RankInventory &rank) { return rank.rank == endpoint.world_rank; });
                if (owner == cluster_inventory.ranks.end())
                    throw std::invalid_argument("Declared ngram GPU owner rank is absent from the original inventory");
                requireRankLocalGPUOwnership(*owner, endpoint.device(), "Declared ngram GPU role");
            }
        // Validate actual emitted owners, including simple explicit device maps
        // and PP participants that do not pass through named-domain resolution.
        for (const auto &plan : plans)
        {
            const auto validate = [&](const GlobalDeviceAddress &device) {
                if (!device.isGPU()) return;
                if (findRankForDevice(device, cluster_inventory, plan.rank) < 0)
                    throw std::invalid_argument("Execution plan GPU is absent from its declared owner rank");
            };
            validate(plan.primary_device);
            for (const auto &device : plan.local_tp_devices) validate(device);
            for (const auto &device : plan.local_pp_devices) validate(device);
        }
        return plans;
    }

    RankExecutionPlan ExecutionPlanBuilder::buildPlanForRank(
        const OrchestrationConfig &config,
        const ModelConfig &model_config,
        const ClusterInventory &cluster_inventory,
        int rank)
    {
        auto all_plans = buildAllPlans(config, model_config, cluster_inventory);
        if (rank < 0 || rank >= static_cast<int>(all_plans.size()))
        {
            LOG_ERROR("Invalid rank " << rank << " (world_size=" << all_plans.size() << ")");
            return RankExecutionPlan{};
        }
        return all_plans[rank];
    }

    std::vector<std::string> ExecutionPlanBuilder::validateConfig(
        const OrchestrationConfig &config,
        const ModelConfig &model_config,
        const ClusterInventory &cluster_inventory)
    {
        std::vector<std::string> errors;

        // Validate model config
        auto model_errors = model_config.validate();
        errors.insert(errors.end(), model_errors.begin(), model_errors.end());

        // Validate orchestration config
        auto config_errors = config.validate();
        errors.insert(errors.end(), config_errors.begin(), config_errors.end());

        // Validate cluster has ranks
        if (cluster_inventory.world_size <= 0)
        {
            errors.push_back("ClusterInventory has no ranks");
        }

        // Check PP degree doesn't exceed ranks for implicit/simple PP.
        // Explicit named-domain PP stages may be local to one MPI rank, so
        // their stage count is validated through the stage definitions below.
        if (config.pp_stage_definitions.empty() &&
            config.pp_degree > cluster_inventory.world_size)
        {
            errors.push_back("PP degree (" + std::to_string(config.pp_degree) +
                             ") exceeds world_size (" +
                             std::to_string(cluster_inventory.world_size) + ")");
        }

        // Check PP degree doesn't exceed layers
        if (config.pp_degree > model_config.n_layers)
        {
            errors.push_back("PP degree (" + std::to_string(config.pp_degree) +
                             ") exceeds n_layers (" +
                             std::to_string(model_config.n_layers) + ")");
        }

        // Validate named domains if used
        if (config.usesNamedDomains())
        {
            // Check all PP stages reference defined domains
            std::set<std::string> domain_names;
            for (const auto &domain : config.domain_definitions)
            {
                domain_names.insert(domain.name);
            }
            for (const auto &stage : config.pp_stage_definitions)
            {
                if (domain_names.find(stage.domain_name) == domain_names.end())
                {
                    errors.push_back("PP stage " + std::to_string(stage.stage_id) +
                                     " references undefined domain '" + stage.domain_name + "'");
                }
            }

            // Check layer ranges don't overlap and cover all layers
            if (!config.pp_stage_definitions.empty())
            {
                std::vector<bool> layer_covered(model_config.n_layers, false);
                for (const auto &stage : config.pp_stage_definitions)
                {
                    for (int l = stage.first_layer; l <= stage.last_layer && l < model_config.n_layers; ++l)
                    {
                        if (layer_covered[l])
                        {
                            errors.push_back("Layer " + std::to_string(l) +
                                             " assigned to multiple PP stages");
                        }
                        layer_covered[l] = true;
                    }
                }
                for (int l = 0; l < model_config.n_layers; ++l)
                {
                    if (!layer_covered[l])
                    {
                        errors.push_back("Layer " + std::to_string(l) +
                                         " not assigned to any PP stage");
                    }
                }
            }
        }

        return errors;
    }

    // =========================================================================
    // Domain Resolution
    // =========================================================================

    std::vector<ResolvedDomain> ExecutionPlanBuilder::resolveDomains(
        const OrchestrationConfig &config,
        const ClusterInventory &cluster_inventory)
    {
        std::vector<ResolvedDomain> resolved;

        for (size_t i = 0; i < config.domain_definitions.size(); ++i)
        {
            const auto &def = config.domain_definitions[i];
            const auto canonical = def.toExecutionDomainDefinition();
            ResolvedDomain domain;
            domain.id = static_cast<int>(i);
            domain.name = canonical.name;
            domain.devices = canonical.participants;
            domain.weights = canonical.weights;
            domain.backend = canonical.backend;
            domain.scope = canonical.scope;

            // Find ranks for each device
            std::set<int> rank_set;
            std::vector<std::string> missing_devices;
            if (!canonical.ranks.empty() && canonical.ranks.size() != domain.devices.size())
                throw std::invalid_argument("Execution domain '" + domain.name + "' needs one owner rank per participant");
            for (std::size_t index = 0; index < domain.devices.size(); ++index)
            {
                auto &device = domain.devices[index];
                // Local ordinals may repeat on different MPI ranks. An explicit
                // owner is authoritative, not a hint to the discovery heuristic.
                const int required_rank = canonical.ranks.empty()
                    ? canonical.owner_rank.value_or(-1) : canonical.ranks[index];
                int rank = findRankForDevice(device, cluster_inventory, required_rank);
                domain.device_ranks.push_back(rank);
                if (rank >= 0)
                {
                    rank_set.insert(rank);
                    const auto &owner = cluster_inventory.ranks.at(rank);
                    if (device.isLocal()) device.hostname = owner.hostname;
                    if (device.numa_node < 0)
                    {
                        if (device.isCPU())
                        {
                            if (owner.cpu.numa_node < 0)
                                throw std::invalid_argument("CPU domain endpoint on a whole-host rank requires an explicit NUMA node");
                            device.numa_node = owner.cpu.numa_node;
                        }
                        else
                        {
                            const auto gpu = std::find_if(owner.gpus.begin(), owner.gpus.end(), [&](const auto &observed) {
                                return observed.type == device.device_type && observed.local_device_id == device.device_ordinal;
                            });
                            if (gpu != owner.gpus.end()) device.numa_node = gpu->numa_node;
                        }
                    }
                }
                else
                {
                    LOG_WARN("Device " << device.toString()
                                       << " not found in cluster inventory");
                    missing_devices.push_back(device.toString());
                }
            }
            if (!missing_devices.empty())
            {
                std::ostringstream oss;
                oss << "Execution domain '" << domain.name
                    << "' references device(s) not found in cluster inventory: ";
                for (size_t idx = 0; idx < missing_devices.size(); ++idx)
                {
                    if (idx > 0)
                        oss << ", ";
                    oss << missing_devices[idx];
                }
                oss << ". Check that GPU domains use visible local device "
                       "ordinals (for example cuda:0,cuda:1) and CPU domains "
                       "use rank/NUMA-qualified addresses when spanning MPI "
                       "ranks (for example 0:cpu:0,1:cpu:0 with "
                       "scope=node_local).";
                throw std::invalid_argument(oss.str());
            }
            domain.ranks.assign(rank_set.begin(), rank_set.end());

            // Domain indices and shard indices use parent-rank order. Move
            // device/owner/work-share tuples together, retaining declaration
            // order within a rank-local group. Sorting ranks alone misbinds a
            // reversed cross-rank declaration to another participant's CPU.
            std::vector<size_t> order(domain.devices.size());
            std::iota(order.begin(), order.end(), size_t{0});
            std::stable_sort(order.begin(), order.end(), [&](size_t left, size_t right) {
                return domain.device_ranks[left] < domain.device_ranks[right];
            });
            const auto devices = domain.devices;
            const auto owners = domain.device_ranks;
            const auto weights = domain.weights;
            for (size_t index = 0; index < order.size(); ++index)
            {
                domain.devices[index] = devices[order[index]];
                domain.device_ranks[index] = owners[order[index]];
                if (!weights.empty()) domain.weights[index] = weights.at(order[index]);
            }

            // Build rank-to-index mapping
            int idx = 0;
            for (int rank : domain.ranks)
            {
                domain.rank_to_index[rank] = idx++;
            }

            LOG_TRACE("Resolved domain '" << domain.name << "' with "
                                          << domain.devices.size() << " devices on "
                                          << domain.ranks.size() << " ranks");

            resolved.push_back(std::move(domain));
        }

        return resolved;
    }

    ResolvedDomain ExecutionPlanBuilder::createImplicitDomain(
        const OrchestrationConfig &config,
        const ClusterInventory &cluster_inventory)
    {
        ResolvedDomain domain;
        domain.id = 0;
        domain.name = "default";
        domain.backend = config.default_backend;
        switch (config.tp_scope)
        {
        case TPScope::RANK_LOCAL:
            domain.scope = ExecutionDomainScope::RANK_LOCAL;
            break;
        case TPScope::NODE_LOCAL:
            domain.scope = ExecutionDomainScope::NODE_LOCAL;
            break;
        case TPScope::GLOBAL:
            domain.scope = ExecutionDomainScope::GLOBAL;
            break;
        default:
            domain.scope = ExecutionDomainScope::AUTO;
            break;
        }

        // Use explicit TP devices if provided
        if (!config.tp_devices.empty())
        {
            domain.devices = config.tp_devices;
            domain.weights = config.tp_weights;
        }
        else
        {
            // Auto-detect: use all GPUs in cluster, or CPUs if no GPUs
            for (const auto &rank_inv : cluster_inventory.ranks)
            {
                for (const auto &gpu : rank_inv.gpus)
                {
                    if (!rankOwnsGPUDevice(rank_inv, gpu)) continue;
                    domain.devices.push_back(GlobalDeviceAddress::fromLocalDeviceId(
                        DeviceId(gpu.type, gpu.local_device_id),
                        rank_inv.hostname,
                        gpu.numa_node));
                }
            }

            // If no GPUs, use CPUs
            if (domain.devices.empty())
            {
                for (const auto &rank_inv : cluster_inventory.ranks)
                {
                    domain.devices.push_back(GlobalDeviceAddress::cpu(
                        rank_inv.cpu.numa_node,
                        rank_inv.hostname));
                }
            }
        }

        // Find participating ranks
        std::set<int> rank_set;
        for (const auto &device : domain.devices)
        {
            int rank = findRankForDevice(device, cluster_inventory);
            domain.device_ranks.push_back(rank);
            if (rank >= 0)
            {
                rank_set.insert(rank);
            }
        }
        domain.ranks.assign(rank_set.begin(), rank_set.end());

        // Build rank-to-index mapping
        int idx = 0;
        for (int rank : domain.ranks)
        {
            domain.rank_to_index[rank] = idx++;
        }

        return domain;
    }

    int ExecutionPlanBuilder::findRankForDevice(
        const GlobalDeviceAddress &device,
        const ClusterInventory &cluster_inventory,
        int required_rank)
    {
        const RankInventory *ineligible_rank = nullptr;
        const DeviceInfo *ineligible_gpu = nullptr;
        for (const auto &rank_inv : cluster_inventory.ranks)
        {
            if (required_rank >= 0 && rank_inv.rank != required_rank)
                continue;
            // Match hostname
            if (!device.isLocal() && rank_inv.hostname != device.hostname)
            {
                continue;
            }

            // For CPU devices, match by NUMA node
            if (device.isCPU())
            {
                // A one-process invocation can be bound too. Only a genuine
                // whole-host observation permits all explicitly observed nodes.
                if (rankOwnsCPUNode(rank_inv, device.numa_node))
                    return rank_inv.rank;
            }
            else
            {
                // For GPU devices, match by type and ordinal
                for (const auto &gpu : rank_inv.gpus)
                {
                    if (gpu.type == device.device_type &&
                        gpu.local_device_id == device.device_ordinal)
                    {
                        // Check NUMA if both sides specify it
                        if (gpu.numa_node < 0 || device.numa_node < 0 ||
                            gpu.numa_node == device.numa_node)
                        {
                            if (rankOwnsGPUDevice(rank_inv, gpu)) return rank_inv.rank;
                            ineligible_rank = &rank_inv;
                            ineligible_gpu = &gpu;
                        }
                    }
                }
            }
        }
        if (ineligible_gpu)
            requireRankLocalGPUOwnership(*ineligible_rank, *ineligible_gpu, "Execution domain");
        return -1; // Not found
    }

    // =========================================================================
    // PP Stage Resolution
    // =========================================================================

    std::vector<ResolvedPPStage> ExecutionPlanBuilder::resolvePPStages(
        const OrchestrationConfig &config,
        const ModelConfig &model_config,
        const std::vector<ResolvedDomain> &domains,
        const ClusterInventory &cluster_inventory)
    {
        std::vector<ResolvedPPStage> stages;

        if (!config.pp_stage_definitions.empty())
        {
            // Use explicit PP stage definitions
            for (const auto &def : config.pp_stage_definitions)
            {
                ResolvedPPStage stage;
                stage.stage_id = def.stage_id;
                stage.domain_name = def.domain_name;
                stage.first_layer = def.first_layer;
                stage.last_layer = def.last_layer;

                // Find domain by name
                for (const auto &domain : domains)
                {
                    if (domain.name == def.domain_name)
                    {
                        stage.domain_id = domain.id;
                        stage.ranks = domain.ranks;
                        break;
                    }
                }

                stages.push_back(std::move(stage));
            }

            // Sort by stage_id
            std::sort(stages.begin(), stages.end(),
                      [](const ResolvedPPStage &a, const ResolvedPPStage &b)
                      { return a.stage_id < b.stage_id; });
        }
        else if (config.pp_degree > 1)
        {
            // Create simple PP stages with equal layer split
            stages = createSimplePPStages(
                config.pp_degree, model_config.n_layers, cluster_inventory);
        }
        else
        {
            // Single stage covering all layers
            ResolvedPPStage stage;
            stage.stage_id = 0;
            stage.domain_id = domains.empty() ? -1 : 0;
            stage.domain_name = domains.empty() ? "default" : domains[0].name;
            stage.first_layer = 0;
            stage.last_layer = model_config.n_layers - 1;
            for (int r = 0; r < cluster_inventory.world_size; ++r)
            {
                stage.ranks.push_back(r);
            }
            stages.push_back(std::move(stage));
        }

        return stages;
    }

    std::vector<ResolvedPPStage> ExecutionPlanBuilder::createSimplePPStages(
        int pp_degree,
        int n_layers,
        const ClusterInventory &cluster_inventory)
    {
        std::vector<ResolvedPPStage> stages;

        int layers_per_stage = n_layers / pp_degree;
        int remainder = n_layers % pp_degree;
        int ranks_per_stage = cluster_inventory.world_size / pp_degree;

        int layer = 0;
        int rank = 0;
        for (int s = 0; s < pp_degree; ++s)
        {
            ResolvedPPStage stage;
            stage.stage_id = s;
            stage.domain_id = s;
            stage.domain_name = "stage_" + std::to_string(s);
            stage.first_layer = layer;

            // Distribute extra layers to first stages
            int stage_layers = layers_per_stage + (s < remainder ? 1 : 0);
            stage.last_layer = layer + stage_layers - 1;
            layer += stage_layers;

            // Assign ranks to this stage
            for (int i = 0; i < ranks_per_stage && rank < cluster_inventory.world_size; ++i)
            {
                stage.ranks.push_back(rank++);
            }

            stages.push_back(std::move(stage));
        }

        // Distribute any remaining ranks to last stage
        while (rank < cluster_inventory.world_size)
        {
            if (!stages.empty())
            {
                stages.back().ranks.push_back(rank++);
            }
            else
            {
                ++rank;
            }
        }

        return stages;
    }

    // =========================================================================
    // Weight Sharding
    // =========================================================================

    WeightShardInfo ExecutionPlanBuilder::calculateWeightShard(
        int rank,
        const ResolvedDomain *primary_domain,
        const OrchestrationConfig &config)
    {
        WeightShardInfo shard;

        if (!primary_domain || primary_domain->ranks.size() <= 1)
        {
            // No TP sharding - this rank loads full weights
            shard.shard_index = 0;
            shard.total_shards = 1;
            shard.work_fraction = 1.0f;
        }
        else
        {
            // Find this rank's position in the domain
            auto it = primary_domain->rank_to_index.find(rank);
            if (it != primary_domain->rank_to_index.end())
            {
                shard.shard_index = it->second;
                shard.total_shards = static_cast<int>(primary_domain->ranks.size());

                // Calculate work fraction
                if (!primary_domain->weights.empty() &&
                    shard.shard_index < static_cast<int>(primary_domain->weights.size()))
                {
                    shard.work_fraction = primary_domain->weights[shard.shard_index];
                }
                else
                {
                    shard.work_fraction = 1.0f / shard.total_shards;
                }
            }
            else
            {
                // Rank not in domain - shouldn't happen
                LOG_WARN("Rank " << rank << " not found in primary domain");
                shard.shard_index = 0;
                shard.total_shards = 1;
                shard.work_fraction = 1.0f;
            }
        }

        return shard;
    }

    // =========================================================================
    // Plan Building
    // =========================================================================

    RankExecutionPlan ExecutionPlanBuilder::buildPlanWithDomains(
        int rank,
        const OrchestrationConfig &config,
        const ModelConfig &model_config,
        const ClusterInventory &cluster_inventory,
        const std::vector<ResolvedDomain> &domains,
        const std::vector<ResolvedPPStage> &pp_stages)
    {
        RankExecutionPlan plan;

        // Identity
        plan.rank = rank;
        if (rank < static_cast<int>(cluster_inventory.ranks.size()))
        {
            const auto &rank_inv = cluster_inventory.ranks[rank];
            plan.hostname = rank_inv.hostname;
            plan.numa_node = rank_inv.cpu.numa_node;
        }

        // Collect ALL PP stages this rank participates in (sorted by stage_id)
        std::vector<const ResolvedPPStage *> my_stages;
        for (const auto &stage : pp_stages)
        {
            for (int r : stage.ranks)
            {
                if (r == rank)
                {
                    my_stages.push_back(&stage);
                    break;
                }
            }
        }
        std::sort(my_stages.begin(), my_stages.end(),
                  [](const auto *a, const auto *b)
                  { return a->stage_id < b->stage_id; });

        if (!my_stages.empty())
        {
            const auto *first_stage = my_stages.front();
            const auto *last_stage = my_stages.back();

            plan.pp_stage_id = first_stage->stage_id;
            plan.first_layer = first_stage->first_layer;
            plan.last_layer = last_stage->last_layer;

            // First stage has embedding
            plan.has_embedding = (first_stage->stage_id == 0);

            // Last stage has LM head
            bool is_last = true;
            for (const auto &stage : pp_stages)
            {
                if (stage.stage_id > last_stage->stage_id)
                {
                    is_last = false;
                    break;
                }
            }
            plan.has_lm_head = is_last;

            // PP neighbors (relative to outermost stages of this rank)
            for (const auto &stage : pp_stages)
            {
                if (stage.stage_id == first_stage->stage_id - 1 && !stage.ranks.empty())
                {
                    plan.prev_rank = stage.ranks[0];
                }
                if (stage.stage_id == last_stage->stage_id + 1 && !stage.ranks.empty())
                {
                    plan.next_rank = stage.ranks[0];
                }
            }

            // LOCAL PP: multiple PP stages on the same rank → populate local_pp_devices
            if (my_stages.size() > 1)
            {
                for (const auto *stage : my_stages)
                {
                    // Find the domain for this stage
                    for (const auto &domain : domains)
                    {
                        if (domain.name == stage->domain_name && !domain.devices.empty())
                        {
                            // Use primary device for flat PP device list
                            plan.local_pp_devices.push_back(domain.devices[0]);

                            // Preserve full domain info for TP-in-PP composition
                            RankExecutionPlan::LocalPPStageTPInfo tp_info;
                            tp_info.devices = domain.devices;
                            tp_info.tp_weights = domain.weights;
                            tp_info.tp_backend = domain.backend;
                            tp_info.domain_name = domain.name;
                            plan.local_pp_stage_tp_info.push_back(std::move(tp_info));
                            break;
                        }
                    }
                    plan.local_pp_layer_boundaries.push_back(stage->first_layer);
                }
                // Final sentinel: total layers
                plan.local_pp_layer_boundaries.push_back(model_config.n_layers);

                plan.local_pp_backend = selectBackend(plan.local_pp_devices);
            }
        }
        else
        {
            // Rank not in any stage - give it all layers (shouldn't happen)
            plan.first_layer = 0;
            plan.last_layer = model_config.n_layers - 1;
            plan.has_embedding = true;
            plan.has_lm_head = true;
        }

        // Find domains this rank participates in
        const ResolvedDomain *primary_domain = nullptr;
        for (const auto &domain : domains)
        {
            auto it = domain.rank_to_index.find(rank);
            if (it != domain.rank_to_index.end())
            {
                TPDomainParticipation participation;
                participation.domain_id = domain.id;
                participation.domain_name = domain.name;
                participation.devices = domain.devices;
                participation.weights = domain.weights;
                participation.backend = domain.backend;
                participation.my_index_in_domain = it->second;
                plan.my_domains.push_back(std::move(participation));

                if (!primary_domain)
                {
                    primary_domain = &domain;
                }
            }
        }

        // Set up local TP devices (devices within this rank)
        // IMPORTANT: When LOCAL PP with TP domains is active, TP is per-stage
        // (handled by nested MDOs), so we must NOT populate global local_tp_devices.
        // Populating it here would cause buildComputeGraph() to dispatch to the TP
        // path instead of the PP path, losing the pipeline parallelism entirely.
        bool has_tp_in_pp = false;
        for (const auto &tp_info : plan.local_pp_stage_tp_info)
        {
            if (tp_info.devices.size() > 1)
            {
                has_tp_in_pp = true;
                break;
            }
        }

        if (primary_domain && !has_tp_in_pp)
        {
            /*
             * A named domain already resolved one exact owner rank for every
             * participant. Hostname-only selection is insufficient on a
             * multi-socket node: it made cpu:0 and cpu:1 appear local to both
             * ranks and accidentally composed LOCAL TP inside NODE_LOCAL TP.
             * Preserve the aligned device-to-rank mapping as the authority.
             */
            for (size_t device_index = 0;
                 device_index < primary_domain->devices.size();
                 ++device_index)
            {
                if (device_index >= primary_domain->device_ranks.size() ||
                    primary_domain->device_ranks[device_index] != rank)
                    continue;
                plan.local_tp_devices.push_back(
                    primary_domain->devices[device_index]);
            }

            plan.local_tp_backend = selectLocalTPBackend(
                plan.local_tp_devices,
                primary_domain->backend);
        }

        // Set primary device
        if (!plan.local_tp_devices.empty())
        {
            plan.primary_device = plan.local_tp_devices[0];
        }
        else if (!plan.local_pp_devices.empty())
        {
            plan.primary_device = plan.local_pp_devices[0];
        }
        else if (rank < static_cast<int>(cluster_inventory.ranks.size()))
        {
            const auto &rank_inv = cluster_inventory.ranks[rank];
            const auto local_gpu = std::find_if(rank_inv.gpus.begin(), rank_inv.gpus.end(),
                [&](const auto &gpu) { return rankOwnsGPUDevice(rank_inv, gpu); });
            if (local_gpu != rank_inv.gpus.end())
            {
                const auto &gpu = *local_gpu;
                plan.primary_device = GlobalDeviceAddress::fromLocalDeviceId(
                    DeviceId(gpu.type, gpu.local_device_id),
                    rank_inv.hostname,
                    gpu.numa_node);
            }
            else
            {
                plan.primary_device = GlobalDeviceAddress::cpu(rank_inv.cpu.numa_node, rank_inv.hostname);
            }
        }

        // Global TP configuration
        if (primary_domain && primary_domain->ranks.size() > 1)
        {
            plan.global_tp_domain_id = primary_domain->id;
            auto it = primary_domain->rank_to_index.find(rank);
            plan.global_tp_rank_in_domain = (it != primary_domain->rank_to_index.end()) ? it->second : 0;
            plan.global_tp_domain_size = static_cast<int>(primary_domain->ranks.size());
        }

        // Weight sharding
        plan.weight_shard = calculateWeightShard(rank, primary_domain, config);

        // TP scope
        if (plan.usesLocalTP() && plan.usesGlobalTP())
        {
            plan.tp_scope = TPScope::HYBRID;
        }
        else if (plan.usesGlobalTP())
        {
            plan.tp_scope =
                primary_domain &&
                        primary_domain->scope ==
                            ExecutionDomainScope::NODE_LOCAL
                    ? TPScope::NODE_LOCAL
                    : TPScope::GLOBAL;
        }
        else if (plan.usesLocalTP())
        {
            plan.tp_scope = TPScope::RANK_LOCAL;
        }
        else
        {
            plan.tp_scope = TPScope::AUTO;
        }

        // Cross-rank backend
        plan.cross_rank_backend = selectCrossRankBackend(cluster_inventory);

        // Runtime config: parse once from OrchestrationConfig raw strings
        plan.runtime = RuntimeConfig::fromOrchestrationConfig(
            config.max_seq_len,
            config.batch_size,
            config.activation_precision,
            config.kv_cache_precision,
            config.fused_attention_backend,
            config.routed_expert_compute_policy,
            config.moe_hot_expert_cache,
            config.moe_routed_prefill,
            config.moe_rebalance,
            config.prefix_cache,
            config.mtp,
            config.tp_allreduce_precision_override,
            config.ngram_table_policy);
        plan.runtime.routed_expert_owner_order =
            config.routed_expert_owner_order;
        plan.runtime.moe_expert_storage_policy =
            config.moe_expert_storage_policy;

        return plan;
    }

    RankExecutionPlan ExecutionPlanBuilder::buildSimplePlan(
        int rank,
        const OrchestrationConfig &config,
        const ModelConfig &model_config,
        const ClusterInventory &cluster_inventory)
    {
        RankExecutionPlan plan;

        // Identity
        plan.rank = rank;
        if (rank < static_cast<int>(cluster_inventory.ranks.size()))
        {
            const auto &rank_inv = cluster_inventory.ranks[rank];
            plan.hostname = rank_inv.hostname;
            plan.numa_node = rank_inv.cpu.numa_node;
        }

        // PP configuration
        int pp_degree = std::max(1, config.pp_degree);
        int ranks_per_stage = cluster_inventory.world_size / pp_degree;
        if (ranks_per_stage < 1)
            ranks_per_stage = 1;

        int stage_id = rank / ranks_per_stage;
        if (stage_id >= pp_degree)
            stage_id = pp_degree - 1;

        plan.pp_stage_id = stage_id;

        // Layer assignment
        int layers_per_stage = model_config.n_layers / pp_degree;
        int remainder = model_config.n_layers % pp_degree;

        plan.first_layer = 0;
        for (int s = 0; s < stage_id; ++s)
        {
            plan.first_layer += layers_per_stage + (s < remainder ? 1 : 0);
        }
        int stage_layers = layers_per_stage + (stage_id < remainder ? 1 : 0);
        plan.last_layer = plan.first_layer + stage_layers - 1;

        // Embedding and LM head
        plan.has_embedding = (stage_id == 0);
        plan.has_lm_head = (stage_id == pp_degree - 1);

        // PP neighbors
        if (stage_id > 0)
        {
            plan.prev_rank = (stage_id - 1) * ranks_per_stage;
        }
        if (stage_id < pp_degree - 1)
        {
            plan.next_rank = (stage_id + 1) * ranks_per_stage;
        }

        // Local TP devices
        // IMPORTANT: Do not implicitly enable LOCAL TP in pure GLOBAL mode.
        // Mixed local/global TP should only happen when tp_scope=HYBRID or explicit local configuration.
        const bool allows_local_tp =
            config.tp_scope == TPScope::RANK_LOCAL ||
            config.tp_scope == TPScope::HYBRID ||
            config.tp_scope == TPScope::AUTO;

        if (allows_local_tp)
        {
            if (!config.tp_devices.empty())
            {
                plan.local_tp_devices = config.tp_devices;
                plan.local_tp_weights = config.tp_weights;
            }
            else if (config.tp_degree > 1)
            {
                // Use GPUs on this rank if available
                if (rank < static_cast<int>(cluster_inventory.ranks.size()))
                {
                    const auto &rank_inv = cluster_inventory.ranks[rank];
                    for (const auto &gpu : rank_inv.gpus)
                    {
                        if (!rankOwnsGPUDevice(rank_inv, gpu)) continue;
                        if (plan.local_tp_devices.size() >= static_cast<std::size_t>(config.tp_degree)) break;
                        plan.local_tp_devices.push_back(GlobalDeviceAddress::fromLocalDeviceId(
                            DeviceId(gpu.type, gpu.local_device_id),
                            rank_inv.hostname,
                            gpu.numa_node));
                    }
                }
            }
        }

        // Resolve rank-specific explicit device-map entry (if any)
        std::optional<GlobalDeviceAddress> mapped_device_for_rank;
        bool mapped_device_numa_explicit = false;
        if (config.device_mode == DeviceAssignmentMode::EXPLICIT)
        {
            for (const auto &[mapped_rank, mapped_addr] : config.device_map)
            {
                if (mapped_rank == rank)
                {
                    mapped_device_for_rank = mapped_addr;
                    break;
                }
            }
            if (mapped_device_for_rank.has_value())
            {
                for (const auto &[mapped_rank, explicit_numa] : config.device_map_numa_explicit)
                {
                    if (mapped_rank == rank)
                    {
                        mapped_device_numa_explicit = explicit_numa;
                        break;
                    }
                }
            }
        }

        // Primary device
        if (!plan.local_tp_devices.empty())
        {
            plan.primary_device = plan.local_tp_devices[0];
        }
        else if (mapped_device_for_rank.has_value())
        {
            plan.primary_device = *mapped_device_for_rank;

            // For ambiguous short-form GPU specs from --device-map (e.g., "rocm:0"),
            // pick first matching device across NUMA nodes, preferring lower NUMA IDs.
            if (!mapped_device_numa_explicit && plan.primary_device.isGPU() &&
                rank < static_cast<int>(cluster_inventory.ranks.size()))
            {
                const auto &rank_inv = cluster_inventory.ranks[rank];
                std::vector<GlobalDeviceAddress> candidates;
                for (const auto &gpu : rank_inv.gpus)
                {
                    if (gpu.type == plan.primary_device.device_type &&
                        gpu.local_device_id == plan.primary_device.device_ordinal)
                    {
                        candidates.push_back(GlobalDeviceAddress::fromLocalDeviceId(
                            DeviceId(gpu.type, gpu.local_device_id),
                            rank_inv.hostname,
                            gpu.numa_node));
                    }
                }

                if (!candidates.empty())
                {
                    std::sort(candidates.begin(), candidates.end(),
                              [](const GlobalDeviceAddress &a, const GlobalDeviceAddress &b)
                              {
                                  return a.numa_node < b.numa_node;
                              });
                    plan.primary_device = candidates.front();
                }
            }
        }
        else if (config.device_for_this_rank.has_value() && cluster_inventory.world_size == 1)
        {
            const auto &requested = *config.device_for_this_rank;
            plan.primary_device = requested;

            // For ambiguous short-form GPU specs (e.g., "rocm:0"), pick the first
            // matching device across NUMA nodes, preferring lower NUMA IDs.
            if (!config.device_for_this_rank_numa_explicit && requested.isGPU() &&
                rank < static_cast<int>(cluster_inventory.ranks.size()))
            {
                const auto &rank_inv = cluster_inventory.ranks[rank];
                std::vector<GlobalDeviceAddress> candidates;
                for (const auto &gpu : rank_inv.gpus)
                {
                    if (gpu.type == requested.device_type &&
                        gpu.local_device_id == requested.device_ordinal)
                    {
                        candidates.push_back(GlobalDeviceAddress::fromLocalDeviceId(
                            DeviceId(gpu.type, gpu.local_device_id),
                            rank_inv.hostname,
                            gpu.numa_node));
                    }
                }

                if (!candidates.empty())
                {
                    std::sort(candidates.begin(), candidates.end(),
                              [](const GlobalDeviceAddress &a, const GlobalDeviceAddress &b)
                              {
                                  return a.numa_node < b.numa_node;
                              });
                    plan.primary_device = candidates.front();
                }
            }
        }
        else if (rank < static_cast<int>(cluster_inventory.ranks.size()))
        {
            const auto &rank_inv = cluster_inventory.ranks[rank];
            const auto local_gpu = std::find_if(rank_inv.gpus.begin(), rank_inv.gpus.end(),
                [&](const auto &gpu) { return rankOwnsGPUDevice(rank_inv, gpu); });
            if (local_gpu != rank_inv.gpus.end())
            {
                const auto &gpu = *local_gpu;
                plan.primary_device = GlobalDeviceAddress::fromLocalDeviceId(
                    DeviceId(gpu.type, gpu.local_device_id),
                    rank_inv.hostname,
                    gpu.numa_node);
            }
            else
            {
                plan.primary_device = GlobalDeviceAddress::cpu(rank_inv.cpu.numa_node, rank_inv.hostname);
            }
        }

        // TP scope
        plan.tp_scope = config.tp_scope;
        if (plan.tp_scope == TPScope::AUTO)
        {
            if (plan.usesLocalTP())
            {
                plan.tp_scope = TPScope::RANK_LOCAL;
            }
            else if (cluster_inventory.world_size > 1 && config.tp_degree > 1)
            {
                plan.tp_scope = TPScope::GLOBAL;
            }
        }

        // Global TP for multi-rank TP
        if ((config.tp_scope == TPScope::GLOBAL ||
             config.tp_scope == TPScope::NODE_LOCAL) &&
            cluster_inventory.world_size > 1)
        {
            plan.global_tp_domain_id = 0;
            plan.global_tp_rank_in_domain = rank % config.tp_degree;
            plan.global_tp_domain_size = std::min(config.tp_degree, cluster_inventory.world_size);
        }

        // Weight sharding
        int total_shards = 1;
        int shard_index = 0;

        if (plan.usesLocalTP())
        {
            total_shards = static_cast<int>(plan.local_tp_devices.size());
            shard_index = 0; // For local TP, this rank manages all local shards
        }
        else if (plan.usesGlobalTP())
        {
            total_shards = plan.global_tp_domain_size;
            shard_index = plan.global_tp_rank_in_domain;
        }

        plan.weight_shard.total_shards = total_shards;
        plan.weight_shard.shard_index = shard_index;
        plan.weight_shard.work_fraction = 1.0f / total_shards;

        // Local TP backend
        plan.local_tp_backend = selectLocalTPBackend(
            plan.local_tp_devices,
            config.default_backend);

        // Cross-rank backend
        plan.cross_rank_backend = selectCrossRankBackend(cluster_inventory);

        // Runtime config: parse once from OrchestrationConfig raw strings
        plan.runtime = RuntimeConfig::fromOrchestrationConfig(
            config.max_seq_len,
            config.batch_size,
            config.activation_precision,
            config.kv_cache_precision,
            config.fused_attention_backend,
            config.routed_expert_compute_policy,
            config.moe_hot_expert_cache,
            config.moe_routed_prefill,
            config.moe_rebalance,
            config.prefix_cache,
            config.mtp,
            config.tp_allreduce_precision_override,
            config.ngram_table_policy);
        plan.runtime.routed_expert_owner_order =
            config.routed_expert_owner_order;
        plan.runtime.moe_expert_storage_policy =
            config.moe_expert_storage_policy;

        return plan;
    }

    // =========================================================================
    // Backend Selection
    // =========================================================================

    CollectiveBackendType ExecutionPlanBuilder::selectBackend(
        const std::vector<GlobalDeviceAddress> &devices)
    {
        if (devices.size() <= 1)
        {
            return CollectiveBackendType::AUTO;
        }

        // Check for heterogeneous GPU types
        bool has_cuda = false;
        bool has_rocm = false;
        bool has_cpu = false;
        bool same_numa = true;
        bool same_host = true;

        int first_numa = -1;
        std::string first_host;

        for (const auto &dev : devices)
        {
            if (dev.isCUDA())
                has_cuda = true;
            if (dev.isROCm())
                has_rocm = true;
            if (dev.isCPU())
                has_cpu = true;

            if (first_numa < 0)
            {
                first_numa = dev.numa_node;
                first_host = dev.hostname;
            }
            else
            {
                if (dev.numa_node != first_numa)
                    same_numa = false;
                if (dev.hostname != first_host)
                    same_host = false;
            }
        }

        // Cross-host requires MPI
        if (!same_host)
        {
            return CollectiveBackendType::MPI;
        }

        // Heterogeneous GPUs on same host: use HETEROGENEOUS backend
        if (has_cuda && has_rocm)
        {
            return CollectiveBackendType::HETEROGENEOUS;
        }

        // GPU + CPU mix uses HOST staging
        if ((has_cuda || has_rocm) && has_cpu)
        {
            return CollectiveBackendType::HOST;
        }

        // Homogeneous CUDA uses NCCL
        if (has_cuda && !has_rocm && !has_cpu)
        {
            return CollectiveBackendType::NCCL;
        }

        // Homogeneous ROCm uses RCCL
        if (has_rocm && !has_cuda && !has_cpu)
        {
            return CollectiveBackendType::RCCL;
        }

        // Cross-NUMA CPUs use UPI
        if (has_cpu && !same_numa)
        {
            return CollectiveBackendType::UPI;
        }

        return CollectiveBackendType::AUTO;
    }

    CollectiveBackendType ExecutionPlanBuilder::selectLocalTPBackend(
        const std::vector<GlobalDeviceAddress> &devices,
        CollectiveBackendType requested_backend)
    {
        if (requested_backend != CollectiveBackendType::AUTO)
        {
            return requested_backend;
        }
        return selectBackend(devices);
    }

    CollectiveBackendType ExecutionPlanBuilder::selectCrossRankBackend(
        const ClusterInventory &cluster_inventory)
    {
        if (cluster_inventory.world_size <= 1)
        {
            return CollectiveBackendType::AUTO;
        }

        // Check if all ranks are on same host
        bool same_host = true;
        std::string first_host;
        for (const auto &rank_inv : cluster_inventory.ranks)
        {
            if (first_host.empty())
            {
                first_host = rank_inv.hostname;
            }
            else if (rank_inv.hostname != first_host)
            {
                same_host = false;
                break;
            }
        }

        // Cross-host always uses MPI
        if (!same_host)
        {
            return CollectiveBackendType::MPI;
        }

        // Same-host with GPUs could use NCCL/RCCL
        // But for cross-rank, MPI is typically used
        return CollectiveBackendType::MPI;
    }

    // =========================================================================
    // GlobalPPTopology Emission (Phase 5)
    // =========================================================================

    GlobalPPTopology ExecutionPlanBuilder::buildGlobalPPTopology(
        const OrchestrationConfig &config,
        const ModelConfig &model_config,
        const ClusterInventory &cluster_inventory)
    {
        auto domains = resolveDomains(config, cluster_inventory);
        auto pp_stages = resolvePPStages(config, model_config, domains, cluster_inventory);

        // Sort by stage_id
        std::sort(pp_stages.begin(), pp_stages.end(),
                  [](const ResolvedPPStage &a, const ResolvedPPStage &b)
                  { return a.stage_id < b.stage_id; });

        std::vector<GlobalPPStageSpec> specs;
        specs.reserve(pp_stages.size());

        for (size_t i = 0; i < pp_stages.size(); ++i)
        {
            const auto &stage = pp_stages[i];

            // Find matching DomainDefinition for scope/owner/ranks
            const DomainDefinition *dom_def = nullptr;
            for (const auto &dd : config.domain_definitions)
            {
                if (dd.name == stage.domain_name)
                {
                    dom_def = &dd;
                    break;
                }
            }

            // Find resolved domain
            const ResolvedDomain *resolved = nullptr;
            for (const auto &d : domains)
            {
                if (d.id == stage.domain_id)
                {
                    resolved = &d;
                    break;
                }
            }

            GlobalPPStageSpec spec;
            spec.stage_id = stage.stage_id;
            spec.domain_name = stage.domain_name;
            spec.first_layer = stage.first_layer;
            spec.last_layer = stage.last_layer;
            spec.has_embedding = (i == 0);
            spec.has_lm_head = (i + 1 == pp_stages.size());
            if (dom_def)
            {
                spec.backend = dom_def->backend;
            }
            else if (resolved)
            {
                spec.backend = resolved->backend;
            }

            // Determine effective scope
            TPScope effective_scope = dom_def ? dom_def->scope : TPScope::AUTO;

            bool is_local;
            if (effective_scope == TPScope::RANK_LOCAL)
            {
                is_local = true;
            }
            else if (effective_scope == TPScope::GLOBAL || effective_scope == TPScope::NODE_LOCAL)
            {
                is_local = false;
            }
            else
            {
                // AUTO: single-rank resolved domain → local; multi-rank → global
                is_local = (!resolved || resolved->ranks.size() <= 1);
            }

            if (is_local)
            {
                spec.is_global_tp = false;

                // Owner rank
                if (dom_def && dom_def->owner_rank.has_value())
                {
                    spec.owning_rank = *dom_def->owner_rank;
                }
                else if (resolved && !resolved->ranks.empty())
                {
                    spec.owning_rank = resolved->ranks.front();
                }
                else
                {
                    spec.owning_rank = 0;
                }

                // Devices and weights from resolved domain
                if (resolved)
                {
                    spec.devices = resolved->devices;
                    spec.tp_weights = resolved->weights;
                }
                else if (dom_def)
                {
                    spec.devices = dom_def->devices;
                    spec.tp_weights = dom_def->weights;
                }

                spec.inner_mode = (spec.devices.size() > 1)
                                      ? InnerParallelism::LOCAL_TP
                                      : InnerParallelism::SINGLE_DEVICE;
            }
            else
            {
                spec.is_global_tp = true;

                // The domain compiler owns aligned rank/device membership.
                // Re-reading requested declarations here loses normalized
                // physical endpoints and can independently reorder TP shards.
                if (!resolved || resolved->ranks.empty() ||
                    resolved->devices.size() != resolved->ranks.size())
                    throw std::invalid_argument("Global TP stage requires one resolved endpoint per rank");
                spec.participating_ranks = resolved->ranks;
                spec.per_rank_devices = resolved->devices;
                spec.per_rank_device = resolved->devices.front();
            }

            // This public topology entrypoint can be called without
            // buildAllPlans. A local stage may not move another rank's
            // resolved GPU onto its first owner during topology emission.
            if (!spec.is_global_tp)
                for (const auto &device : spec.devices)
                    if (device.isGPU() && findRankForDevice(device, cluster_inventory, spec.owning_rank) < 0)
                        throw std::invalid_argument("Local PP stage GPU is absent from its declared owner rank");
            specs.push_back(std::move(spec));
        }

        if (specs.empty())
        {
            // Degenerate: single stage covering all layers
            GlobalPPStageSpec single;
            single.stage_id = 0;
            single.first_layer = 0;
            single.last_layer = model_config.n_layers - 1;
            single.has_embedding = true;
            single.has_lm_head = true;
            single.is_global_tp = false;
            single.owning_rank = 0;
            single.inner_mode = InnerParallelism::SINGLE_DEVICE;
            specs.push_back(std::move(single));
        }

        return GlobalPPTopology::build(std::move(specs), model_config.n_layers, cluster_inventory);
    }

    // =========================================================================
    // Free Function: renderMultiDomainTopologyInfo (Phase 5)
    // =========================================================================

    std::string renderMultiDomainTopologyInfo(const GlobalPPTopology &topo, int world_size)
    {
        std::ostringstream oss;
        oss << topo.toTable();
        oss << "\nPer-rank stage runner counts:\n";

        for (int r = 0; r < world_size; ++r)
        {
            auto stage_ids = topo.stagesForRank(r);
            oss << "  rank " << r << ": " << stage_ids.size() << " stage runner(s) [";
            bool first = true;
            for (int sid : stage_ids)
            {
                if (!first)
                    oss << ", ";
                first = false;
                oss << "stage" << sid;
                for (const auto &s : topo.stages)
                {
                    if (s.stage_id == sid && !s.domain_name.empty())
                    {
                        oss << "(" << s.domain_name << ")";
                        break;
                    }
                }
            }
            oss << "]\n";
        }

        return oss.str();
    }

} // namespace llaminar2
