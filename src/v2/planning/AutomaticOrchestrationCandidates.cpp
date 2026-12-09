/**
 * @file AutomaticOrchestrationCandidates.cpp
 * @brief Observed endpoint pools expressed through existing domain/role types.
 *
 * Physical endpoints and discovery ranks travel together until one proposal
 * selects its execution membership. Domains are then rebased once; CPU NUMA
 * IDs and GPU ordinals never undergo rank arithmetic. The model compiler, not
 * this enumerator, decides whether each proposed graph can execute. Memory and
 * performance admission remain separate and cannot short-circuit on first fit.
 *
 * QFN source-format and complete original GDN consumer declarations constrain
 * canonical head assignments before candidate publication. Expert output-column
 * integrality remains an independent topology requirement.
 * Pipeline width constraints select complete ordered stage groups with one
 * cardinal main-layer partition; routed stages use the shared typed authority
 * normalizer rather than excluding MoE models from automatic PP discovery.
 */
#include "planning/AutomaticOrchestrationCandidates.h"
#include "config/GDNHeadAssignment.h"
#include "config/TensorParallelConfig.h"
#include "planning/TensorParallelSourceDeclaration.h"
#include "execution/moe/MoEProjectionArenaGeometry.h"
#include "execution/moe/MoEIntermediateShardStaticGraphAdmission.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/RankHardwareOwnership.h"
#include <algorithm>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <cstdint>
#include <limits>

namespace llaminar2
{
    std::vector<int> automaticPipelineLayerCounts(int main_layers,std::span<const int> widths)
    {
        if(main_layers<=0 || widths.empty() || widths.size()>static_cast<size_t>(main_layers))
            throw std::invalid_argument("Automatic PP requires positive main layers and nonempty stages");
        std::uint64_t total=0;
        for(const int width:widths) {
            if(width<=0)throw std::invalid_argument("Automatic PP stage cardinality must be positive");
            if(total>std::numeric_limits<std::uint64_t>::max()-static_cast<unsigned>(width))
                throw std::overflow_error("Automatic PP stage cardinality sum overflow");
            total+=static_cast<unsigned>(width);
        }
        std::vector<int> counts(widths.size()),floors(widths.size());
        std::vector<std::uint64_t> remainders(widths.size());
        std::int64_t assigned=0;
        for(size_t stage=0;stage<widths.size();++stage) {
            const auto numerator=std::uint64_t(main_layers)*static_cast<unsigned>(widths[stage]);
            floors[stage]=static_cast<int>(numerator/total);remainders[stage]=numerator%total;
            counts[stage]=std::max(1,floors[stage]);assigned+=counts[stage];
        }
        // Compare exact quota deficits as integer/fraction pairs. Products of
        // count*total and floating rounding are unnecessary, even for wide groups.
        while(assigned!=main_layers) {
            size_t selected=widths.size();
            std::pair<std::int64_t,std::uint64_t> best;
            for(size_t stage=0;stage<widths.size();++stage) {
                if(assigned>main_layers && counts[stage]==1)continue;
                const auto score=assigned<main_layers
                    ?std::pair{std::int64_t(floors[stage])-counts[stage],remainders[stage]}
                    :std::pair{std::int64_t(counts[stage])-floors[stage],std::numeric_limits<std::uint64_t>::max()-remainders[stage]};
                if(selected==widths.size() || score>best){selected=stage;best=score;}
            }
            if(selected==widths.size())throw std::logic_error("Automatic PP cannot satisfy its positive layer partition");
            if(assigned<main_layers){++counts[selected];++assigned;}
            else {--counts[selected];--assigned;}
        }
        return counts;
    }

    namespace
    {
        /** @brief One observed endpoint and its owning discovery process. */
        struct Endpoint
        {
            int rank;
            int node;
            GlobalDeviceAddress address;
            std::string physical_identity;
        };
        using Pool = std::vector<Endpoint>;

        /**
         * @brief Apply cardinality to disjoint physical pools before compiling candidates.
         * @param policy Validated public automatic filters.
         * @param strategy Complete candidate family, not an individual domain's role.
         * @param pools Disjoint pools; repeated discovery visibility is already deduplicated.
         * @return Whether this membership satisfies every hard compute constraint.
         */
        bool permitsPools(const AutomaticOrchestrationRequest &policy,
                          OrchestrationStrategy strategy, const std::vector<Pool> &pools)
        {
            std::vector<DeviceType> backends;
            for (const auto &pool : pools)
                for (const auto &endpoint : pool)
                    backends.push_back(endpoint.address.device_type);
            return policy.allows(strategy, backends);
        }

        /** @return Whether two domains would execute on any same physical endpoint. */
        bool overlaps(const Pool &left, const Pool &right)
        {
            return std::any_of(left.begin(), left.end(), [&](const auto &a) {
                return std::any_of(right.begin(), right.end(), [&](const auto &b) {
                    return a.node == b.node && a.physical_identity == b.physical_identity;
                });
            });
        }

        /**
         * @brief Require a real participant executor for every foreign GPU tier.
         * @param domains Continuation pool followed by any number of expert tiers.
         * @return Whether graph lowering can execute every declared GPU pool.
         *
         * A foreign GPU visible only from continuation ranks has no separate
         * participant executor: the continuation graph would try to lower its
         * expert work into its own device graph. Each GPU tier therefore needs
         * a rank outside the continuation domain. CPU tiers have their own
         * host execution path and may share those ranks.
         */
        bool hasExecutableOverlayBoundary(const std::vector<Pool> &domains)
        {
            if (domains.size() < 2 ||
                std::any_of(domains.begin(), domains.end(),
                    [](const Pool &pool) { return pool.empty(); }))
                throw std::invalid_argument("Automatic overlay boundary requires at least two nonempty domains");
            std::set<int> continuation_ranks;
            for (const auto &endpoint : domains[0]) continuation_ranks.insert(endpoint.rank);
            for (std::size_t index = 1; index < domains.size(); ++index)
            {
                if (domains[index].front().address.isCPU()) continue;
                if (std::none_of(domains[index].begin(), domains[index].end(),
                    [&](const Endpoint &endpoint)
                    { return !continuation_ranks.contains(endpoint.rank); }))
                    return false;
            }
            return true;
        }

        /**
         * @brief Keep only maximal ownership pools for unconstrained deep search.
         *
         * Pair search still considers every GPU subset. Deeper search needs a
         * finite representative for each rank/backend group; otherwise every
         * subset partition of a rank's GPUs becomes a redundant tier sequence.
         * Exact device-count requests retain smaller pools that may be needed
         * to satisfy the user's physical cardinality.
         */
        std::vector<Pool> deeperOverlayPools(const std::vector<Pool> &pools,
            const AutomaticOrchestrationRequest &policy)
        {
            std::vector<Pool> selected;
            for (const auto &pool : pools)
            {
                const DeviceType backend = pool.front().address.device_type;
                const auto &counts = policy.options().device_counts;
                std::optional<int> required_count;
                if (counts)
                    for (const auto &entry : *counts)
                        if (entry.backend == backend)
                            required_count = entry.count;
                if (required_count && backend != DeviceType::CPU &&
                    pool.size() > static_cast<std::size_t>(*required_count))
                    continue;
                const bool needs_maximal_pool = !required_count ||
                    (backend == DeviceType::CPU &&
                     pool.size() != static_cast<std::size_t>(*required_count));
                if (needs_maximal_pool && std::any_of(pools.begin(), pools.end(),
                    [&](const Pool &other)
                    {
                        return other.size() > pool.size() &&
                               other.front().address.device_type == backend &&
                               std::all_of(pool.begin(), pool.end(),
                                   [&](const Endpoint &endpoint)
                                   {
                                       return std::any_of(other.begin(), other.end(),
                                           [&](const Endpoint &candidate)
                                           {
                                               return candidate.rank == endpoint.rank &&
                                                      candidate.node == endpoint.node &&
                                                      candidate.physical_identity == endpoint.physical_identity;
                                           });
                                   });
                    }))
                    continue;
                selected.push_back(pool);
            }
            return selected;
        }

        /**
         * @brief Reject extra tiers that merely repartition one observed domain.
         * @param domains Current disjoint tier prefix.
         * @param observed_pools Every physical pool available to auto search.
         * @return Whether repeated-backend tiers have an equivalent one-domain pool.
         *
         * A rank-local homogeneous pool is already an executable TP domain.
         * Splitting exactly those physical GPUs across ranks cannot add memory
         * or backend coverage, but multiplies graph/collective candidates.
         * Truly separate ownership groups remain eligible at any depth.
         */
        bool repartitionsOneObservedDomain(const std::vector<Pool> &domains,
            const std::vector<Pool> &observed_pools)
        {
            using PhysicalKey = std::pair<int, std::string>;
            std::map<DeviceType, std::set<PhysicalKey>> identities;
            std::map<DeviceType, std::size_t> domain_counts;
            for (const auto &domain : domains)
            {
                const DeviceType backend = domain.front().address.device_type;
                ++domain_counts[backend];
                for (const auto &endpoint : domain)
                    identities[backend].emplace(endpoint.node,
                                                endpoint.physical_identity);
            }
            for (const auto &[backend, count] : domain_counts)
            {
                if (count < 2u) continue;
                const auto &physical = identities.at(backend);
                if (std::any_of(observed_pools.begin(), observed_pools.end(),
                    [&](const Pool &pool)
                    {
                        return pool.front().address.device_type == backend &&
                               pool.size() == physical.size() &&
                               std::all_of(pool.begin(), pool.end(),
                                   [&](const Endpoint &endpoint)
                                   {
                                       return physical.contains({endpoint.node,
                                                                 endpoint.physical_identity});
                                   });
                    }))
                    return true;
            }
            return false;
        }

        /**
         * @brief Create the exact selected namespace, preserving first domain authority.
         * @param pools Domain participants in semantic role order.
         * @param inventory Discovery namespace to project without rediscovery.
         * @return Membership whose rank zero owns the first domain's first endpoint.
         */
        ExecutionRankMembership membershipFor(const std::vector<Pool> &pools,
                                              const ClusterInventory &inventory)
        {
            std::vector<int> ranks;
            for (const auto &pool : pools)
                for (const auto &endpoint : pool)
                    if (std::find(ranks.begin(), ranks.end(), endpoint.rank) == ranks.end())
                        ranks.push_back(endpoint.rank);
            return ExecutionRankMembership(inventory, std::move(ranks));
        }

        /**
         * @brief Express one pool using the existing canonical domain contract.
         * @param pool Discovery-bound endpoints; never empty.
         * @param membership Exact selected namespace for the whole proposal.
         * @param name Role-local name without vendor or priority semantics.
         * @return Explicit physical scope and participant ownership, no collective guess.
         */
        ExecutionDomainDefinition domainFor(const Pool &pool,
            const ExecutionRankMembership &membership, std::string name)
        {
            ExecutionDomainDefinition domain;
            domain.name = std::move(name);
            std::set<int> ranks, nodes;
            for (const auto &endpoint : pool)
            {
                const int rank = membership.executionRank(endpoint.rank).value();
                ranks.insert(rank);
                nodes.insert(endpoint.node);
                domain.participants.push_back(endpoint.address);
                domain.ranks.push_back(rank);
            }
            domain.owner_rank = domain.ranks.front();
            domain.scope = pool.size() == 1 ? ExecutionDomainScope::SINGLE :
                ranks.size() == 1 ? ExecutionDomainScope::RANK_LOCAL :
                nodes.size() == 1 ? ExecutionDomainScope::NODE_LOCAL : ExecutionDomainScope::GLOBAL;
            // Rank-local domains have one owner, not an independent per-device
            // communicator. Repeated cross-rank owners remain participant-indexed.
            if (domain.scope == ExecutionDomainScope::RANK_LOCAL) domain.ranks.clear();
            return domain;
        }

        /** @return Private apply-only copy; all serving/numerical policies survive. */
        OrchestrationConfig explicitRequest(const OrchestrationConfig &request)
        {
            auto result = request;
            result.planning_mode = OrchestrationPlanningMode::Apply;
            result.automatic_planning = {};
            result.config_file_path.clear();
            return result;
        }

        /**
         * @brief Append a pool once, deduplicating topology rather than memory totals.
         * @param pools Retained building blocks, not compiled candidate products.
         * @param pool Endpoints in canonical order.
         */
        void addPool(std::vector<Pool> &pools, Pool pool)
        {
            if (pool.empty()) return;
            const auto same = [&](const Pool &other) {
                return other.size() == pool.size() && std::equal(other.begin(), other.end(), pool.begin(),
                    [](const auto &a, const auto &b) {
                        return a.rank == b.rank && a.node == b.node && a.physical_identity == b.physical_identity;
                    });
            };
            if (std::none_of(pools.begin(), pools.end(), same)) pools.push_back(std::move(pool));
        }

        /**
         * @brief Return whether every actual TP participant owns a usable model shard.
         *
         * Automatic search may discard an optional topology which cannot ever
         * compile without changing model arithmetic.  The test deliberately
         * uses TensorParallelConfig rather than division by pool size because
         * its proportional split is the exact geometry later used by loading
         * and graph construction, including GQA alignment and remainders.
         *
         * @param profile Immutable model geometry.
         * @param pool Proposed homogeneous or CPU tensor-parallel participants.
         * @param mtp Retained MTP policy used by the canonical source partition.
         * @param dense Dense prefill/decode policy to be admitted.
         * @param single_domain Whether this is a complete local main-model domain.
         * @return True when every participant has positive Q/KV/FFN/vocabulary
         *         slices and every present GDN slice has integral key-head boundaries.
         * @throws std::invalid_argument for incomplete or invalid GDN geometry.
         */
        bool preservesModelShardOwnership(const ModelMemoryProfile &profile, const Pool &pool,
            const MTPRuntimeConfig &mtp,DenseParallelPolicy dense=DenseParallelPolicy::TensorParallel,
            bool single_domain=true)
        {
            if (pool.size() <= 1)
                return true;
            const bool has_gdn = profile.gdn_group_count != 0 || profile.gdn_time_step_rank != 0;
            if (has_gdn && (profile.gdn_group_count <= 0 || profile.gdn_time_step_rank <= 0))
            {
                throw std::invalid_argument(
                    "Automatic planning requires both GDN key and value head counts");
            }

            // The canonical partition constructor rejects this infeasible
            // positive geometry before it can produce an assignment to validate.
            // Keep that model constraint local to tensor-shard candidates.
            if (profile.n_heads > 0 && pool.size() > static_cast<std::size_t>(profile.n_heads))
                return false;

            const auto sharding = [&]
            {
                if(!profile.flash_next)
                    return TensorParallelConfig::equalSplit(static_cast<int>(pool.size()),profile.n_heads,
                        profile.n_kv_heads,profile.d_ff,profile.vocab_size);
                std::vector<DeviceId> devices;
                for(const auto &endpoint:pool)devices.push_back(endpoint.address.toLocalDeviceId());
                const bool local=std::all_of(pool.begin(),pool.end(),[&](const Endpoint &endpoint)
                    {return endpoint.rank==pool.front().rank;});
                const auto source=resolveProfileTPDeclaration(profile,
                    local && single_domain?TensorParallelMainPlacement::FullMainRankLocal:TensorParallelMainPlacement::OtherDeclared,
                    mtp,dense,devices);
                return source.partition(devices,{},profile.d_ff,profile.vocab_size);
            }();
            // The original partition authority owns nonempty-slice and coverage
            // validity. Candidate enumeration adds only model-specific GDN rules.
            if (!sharding.validate()) return false;
            return !has_gdn || std::all_of(sharding.assignments().begin(), sharding.assignments().end(),
                [&](const DeviceShardingAssignment &assignment) {
                    return GDNHeadAssignment::hasIntegralKeyHeadBoundaries(
                        profile.gdn_group_count, profile.gdn_time_step_rank,
                        assignment.head_start, assignment.head_count, profile.n_heads);
                });
        }

        /**
         * @brief Enumerate GPU subsets without a machine-specific cardinality cap.
         * @param endpoints One rank's observed same-backend devices, sorted by ordinal.
         * @param offset Next endpoint considered for inclusion.
         * @param current Working subset, restored before returning.
         * @param pools Destination building blocks; no inference resources are created.
         */
        void gpuSubsets(const Pool &endpoints, size_t offset, Pool &current, std::vector<Pool> &pools)
        {
            for (size_t index = offset; index < endpoints.size(); ++index)
            {
                current.push_back(endpoints[index]);
                addPool(pools, current);
                gpuSubsets(endpoints, index + 1, current, pools);
                current.pop_back();
            }
        }

        /**
         * @brief Build observed CPU pools and homogeneous rank-local GPU subsets.
         * @param inventory Authenticated discovery records.
         * @param policy Hard backend constraints; no performance hints.
         * @return Pools retaining physical identity and exact discovery ownership.
         * @throws std::invalid_argument for missing/duplicate physical endpoint identity.
         */
        std::vector<Pool> endpointPools(const ClusterInventory &inventory,
                                      const AutomaticOrchestrationRequest &policy)
        {
            std::vector<Pool> pools;
            const bool needs_domains = policy.allows(OrchestrationStrategy::TensorParallel) ||
                policy.allows(OrchestrationStrategy::PipelineParallel) || policy.allows(OrchestrationStrategy::ExpertOverlay);
            std::map<int, Pool> node_cpus;
            std::set<std::pair<int, int>> cpu_nodes;
            for (const auto &rank : inventory.ranks)
            {
                if (rank.hostname.empty()) throw std::invalid_argument("Automatic planning requires observed hostnames");
                if (policy.allows(DeviceType::CPU))
                {
                    std::set<int> numa_nodes;
                    if (rank.cpu.numa_node >= 0) numa_nodes.insert(rank.cpu.numa_node);
                    else for (const auto &socket : rank.cpu_socket_info)
                        if (rankOwnsCPUNode(rank, socket.numa_node)) numa_nodes.insert(socket.numa_node);
                    if (numa_nodes.empty()) throw std::invalid_argument("Automatic planning requires observed CPU NUMA ownership");
                    for (const int numa : numa_nodes)
                    {
                        Endpoint cpu{rank.rank, rank.node_id,
                            GlobalDeviceAddress::cpu(numa, rank.hostname),
                            "cpu:" + std::to_string(numa)};
                        addPool(pools, {cpu});
                        // Repeated rank visibility is an alternate process owner,
                        // not another socket or another RAM capacity contribution.
                        if (cpu_nodes.emplace(rank.node_id, numa).second)
                            node_cpus[rank.node_id].push_back(std::move(cpu));
                    }
                }
                for (const auto backend : {DeviceType::CUDA, DeviceType::ROCm})
                {
                    if (!policy.allows(backend)) continue;
                    Pool devices;
                    std::set<int> ordinals;
                    std::set<std::string> uuids;
                    for (const auto &gpu : rank.gpus)
                    {
                        if (gpu.type != backend) continue;
                        if (gpu.local_device_id < 0 || gpu.uuid.empty() ||
                            !ordinals.insert(gpu.local_device_id).second || !uuids.insert(gpu.uuid).second)
                            throw std::invalid_argument("Automatic planning requires unique observed GPU ordinals and UUIDs");
                        // Discovery remains complete; only NUMA-local ranks may execute this GPU.
                        if (!rankOwnsGPUDevice(rank, gpu)) continue;
                        devices.push_back({rank.rank, rank.node_id,
                            GlobalDeviceAddress::fromLocalDeviceId(DeviceId(backend, gpu.local_device_id),
                                rank.hostname, gpu.numa_node),
                            std::string(deviceTypeToString(backend)) + ":" + gpu.uuid});
                    }
                    std::sort(devices.begin(), devices.end(), [](const auto &a, const auto &b) {
                        return a.address.device_ordinal < b.address.device_ordinal;
                    });
                    Pool current;
                    if (needs_domains) gpuSubsets(devices, 0, current, pools);
                    else for (const auto &device : devices) addPool(pools, {device});
                }
            }
            Pool cluster_cpus;
            for (const auto &[node, cpus] : node_cpus)
            {
                (void)node;
                addPool(pools, cpus);
                cluster_cpus.insert(cluster_cpus.end(), cpus.begin(), cpus.end());
            }
            addPool(pools, std::move(cluster_cpus));
            return pools;
        }

        /**
         * @brief Seal the joint intermediate shard choice on a normalized automatic overlay.
         * @param config Automatic candidate carrying its original authored domains.
         * @param profile Original model metadata, before preparation.
         * @param pools Original endpoint pools, including physical node identity.
         */
        void selectAutomaticIntermediateShardLayout(OrchestrationConfig &config,
            const ModelMemoryProfile &profile, const std::vector<Pool> &pools)
        {
            if (profile.expert_count <= 0 ||
                config.routed_expert_compute_policy != RoutedExpertComputePolicy::Automatic)
                return;
            auto &plan = *config.moe_routed_expert_plan;
            const auto &gpu = plan.domains.front();
            if (pools.size() > 2 || gpu.name != plan.continuation_domain ||
                gpu.scope != ExecutionDomainScope::RANK_LOCAL || gpu.participants.size() < 2 ||
                !std::all_of(gpu.participants.begin(), gpu.participants.end(), [&](const auto &member) {
                    return member.isGPU() && member.device_type == gpu.participants.front().device_type;
                }))
                return;
            const auto uniform = [](const auto &domain) {
                return domain.routed_phase_policy == RoutedExpertPhasePolicy::Uniform &&
                       domain.routed_decode_assignment_policy == RoutedExpertAssignmentPolicy::StaticOwner &&
                       domain.routed_prefill_assignment_policy == RoutedExpertAssignmentPolicy::StaticOwner;
            };
            if (!std::all_of(plan.domains.begin(), plan.domains.end(), uniform))
                return;

            auto sharded = plan;
            for (auto &domain : sharded.domains)
                domain.routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
            if (pools.size() == 2)
            {
                // The counted mapped service is node-local and serves one
                // request through the original all-phase GPU TP continuation.
                if (config.batch_size != 1 || pools.front().front().node != pools.back().front().node ||
                    !hasMappedGPUCPUIntermediateShardTopology(sharded))
                    return;
            }
            if (!supportsGPUIntermediateShardMaintenance(config.moe_rebalance.mode, pools.size() == 2))
                return;
            sharded.continuation_dense_policy_intent = MoEContinuationDensePolicyIntent::Resolved;
            sharded.continuation_domain_spec.setDensePolicy(DenseParallelPolicy::TensorParallel);

            plan = std::move(sharded);
            config.routed_expert_compute_policy = RoutedExpertComputePolicy::TensorSharded;
            for (auto &domain : config.domain_definitions)
                domain.routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
        }

        /**
         * @brief Build explicit MoE domains without choosing a quota or physical reserve.
         * @param request Policy to retain, including Static/Dynamic and MTP capacity.
         * @param pools Continuation followed by optional expert-only domains; one pool expresses MoE TP.
         * @param membership Selected rank namespace.
         * @param profile Original source model geometry.
         * @param dense_policy Optional declared dense phase policy.
         * @return Existing normalized overlay config, ready for model-aware compilation.
         */
        OrchestrationConfig overlayConfig(const OrchestrationConfig &request,
            const std::vector<Pool> &pools, const ExecutionRankMembership &membership,
            const ModelMemoryProfile &profile, std::optional<DenseParallelPolicy> dense_policy = std::nullopt)
        {
            auto config = explicitRequest(request);
            auto overlay = std::make_shared<MoERoutedExpertPlacementPlan>();
            overlay->enabled = true;
            overlay->owner_order = request.routed_expert_owner_order;
            overlay->residency_policy =
                defaultRoutedExpertResidencyPolicy(
                    request.moe_rebalance.mode);
            overlay->continuation_dense_policy_intent = dense_policy
                ? MoEContinuationDensePolicyIntent::Resolved
                : MoEContinuationDensePolicyIntent::Automatic;
            if (dense_policy)
                overlay->continuation_domain_spec.setDensePolicy(*dense_policy);
            for (size_t index = 0; index < pools.size(); ++index)
            {
                const auto name = "domain_" + std::to_string(index);
                auto domain = domainFor(pools[index], membership, name);
                // Preserve public compute intent, including Automatic. Physical
                // ownership is sealed only after inventory binding knows the
                // exact scope/tier count; explicit modes remain immutable.
                domain.routed_compute_policy = request.routed_expert_compute_policy;
                overlay->domains.push_back(RoutedExpertDomain::fromExecutionDomainDefinition(domain));
                overlay->routed_tiers.push_back({.name = "tier_" + std::to_string(index),
                    .domain = name, .priority = static_cast<int>(index)});
            }
            config.moe_routed_expert_plan = std::move(overlay);
            // Roles, dense TP defaults and final-coverage selection belong to
            // shared normalization, just as they do for compact CLI tiers.
            const auto errors = normalizeMoERoutedExpertPlacementDomains(config);
            if (!errors.empty())
            {
                std::string message = "Automatic overlay construction failed";
                for (const auto &error : errors) message += "\n  - " + error;
                throw std::invalid_argument(message);
            }
            selectAutomaticIntermediateShardLayout(config, profile, pools);
            return config;
        }
    }

    void visitAutomaticOrchestrationCandidates(const OrchestrationConfig &request,
        const PlanningModelMetadata &model, const ClusterInventory &inventory,
        const std::function<void(AutomaticOrchestrationCandidate)> &visit)
    {
        const auto intent = resolveOrchestrationIntent(request);
        const auto *policy = std::get_if<AutomaticOrchestrationRequest>(&intent);
        if (!policy || !visit) throw std::invalid_argument("Candidate enumeration requires automatic intent and a visitor");
        // Reuse the canonical namespace validator before touching any records.
        std::vector<int> all_ranks(inventory.ranks.size());
        std::iota(all_ranks.begin(), all_ranks.end(), 0);
        const ExecutionRankMembership validated(inventory, std::move(all_ranks));
        (void)validated;
        // Membership contains only ranks owning the proposal's compute pools,
        // not idle discovery/control ranks. Compare physical node identities,
        // never hostfile aliases or process counts: one host can own many ranks.
        // Original node IDs may be sparse. Their indexed summary extent is
        // not the number of actual hosts; compare the observed identity sets.
        std::set<int> required_nodes;
        for (const auto &rank : inventory.ranks) required_nodes.insert(rank.node_id);
        bool emitted = false;
        std::optional<std::pair<bool, int>> rejected_shard_degree;
        std::map<std::pair<bool, int>, bool> source_degree_support;
        const auto rejectUnsliceableExactRequest = [&] {
            if (!emitted && policy->options().device_counts && rejected_shard_degree)
            {
                const auto [gpu, degree] = *rejected_shard_degree;
                throw std::invalid_argument(std::string("Original routed or shared expert sources cannot form ") +
                    std::to_string(degree) + " positive native intermediate shards for the requested " +
                    (gpu ? "GPU" : "CPU") + " tensor-parallel tier. Change the device count or explicitly choose another expert compute policy.");
            }
        };
        const auto publish = [&](AutomaticOrchestrationCandidate proposal) {
            // A positive stage-width request constrains topology, not merely a
            // ranking hint; no single-device/TP/overlay proposal may replace it.
            if (policy->options().pipeline_stage_widths &&
                proposal.strategy != OrchestrationStrategy::PipelineParallel) return;
            if (policy->options().host_participation == AutomaticHostParticipation::AllDiscovered)
            {
                std::set<int> nodes;
                for (const int rank : proposal.membership.discoveryRanks())
                    nodes.insert(inventory.ranks.at(rank).node_id);
                if (nodes != required_nodes) return;
            }
            emitted = true;
            visit(std::move(proposal));
        };
        const auto publishOverlay = [&](OrchestrationStrategy strategy,
                                        const std::vector<Pool> &domains,
                                        ExecutionRankMembership membership) {
            auto default_config = overlayConfig(request, domains, membership, model.memoryProfile());
            const auto &placement = *default_config.moe_routed_expert_plan;
            for (const auto &domain : placement.domains)
            {
                // Resolve the same topology rule that installation will seal,
                // then ask the arena geometry authority about source columns.
                // Never publish an impossible equal-column proposal and catch
                // its compiler error as though it were a capacity rejection.
                const auto declaration = domain.toExecutionDomainDefinition();
                const auto compute = declaration.resolveRoutedComputePolicy(placement.routed_tiers.size());
                if (compute == RoutedExpertComputePolicy::TensorSharded)
                {
                    const bool cpu = declaration.participants.front().isCPU();
                    const bool valid_scope = cpu
                        ? declaration.participants.size() == 1 || declaration.scope == ExecutionDomainScope::NODE_LOCAL
                        : declaration.scope == ExecutionDomainScope::RANK_LOCAL &&
                            domain.name == placement.continuation_domain;
                    if (!valid_scope || !declaration.supportsRoutedExpertTensorSharding())
                        return;
                    if (request.routed_expert_compute_policy == RoutedExpertComputePolicy::Automatic &&
                        default_config.routed_expert_compute_policy == RoutedExpertComputePolicy::TensorSharded)
                    {
                        const auto key = std::pair{!cpu, static_cast<int>(declaration.participants.size())};
                        auto [support, inserted] = source_degree_support.try_emplace(key, false);
                        if (inserted)
                        {
                            support->second = supportsOriginalRoutedIntermediateShardDegree(model, key.second, key.first);
                            if (support->second && key.first)
                            {
                                const auto shared_source = originalSharedExpertTPGeometry(model.memoryProfile(), request.mtp);
                                support->second = shared_source && shared_source->supportsDegree(key.second);
                            }
                        }
                        if (!support->second)
                        {
                            rejected_shard_degree = key;
                            return;
                        }
                    }
                }
                if (compute == RoutedExpertComputePolicy::GateUpOwnedDownColumns &&
                    !MoEProjectionArenaGeometry::hasIntegralOutputPartition(
                        model.memoryProfile().d_model,
                        static_cast<int>(declaration.participants.size())))
                    return;
            }
            const auto default_policy = default_config.moe_routed_expert_plan
                ->continuation_domain_spec.effectiveDensePolicy();
            if(preservesModelShardOwnership(model.memoryProfile(),domains.front(),request.mtp,default_policy,domains.size()==1))
                publish({strategy, membership, std::move(default_config)});
            if (default_policy == DenseParallelPolicy::PrefillTensorParallelDecodeReplicated)
            {
                // Full decode replicas are faster only when their complete
                // physical BOM fits. Admit all-phase TP independently so the
                // planner can choose it when replicas crowd out migration or
                // expert residency; neither policy is a hidden runtime fallback.
                auto tp_config = overlayConfig(request, domains, membership, model.memoryProfile(),
                    DenseParallelPolicy::TensorParallel);
                if(preservesModelShardOwnership(model.memoryProfile(),domains.front(),request.mtp,DenseParallelPolicy::TensorParallel,domains.size()==1))
                    publish({strategy, std::move(membership), std::move(tp_config)});
            }
        };
        const auto pools = endpointPools(inventory, *policy);
        for (const auto &pool : pools)
        {
            const auto strategy = pool.size() == 1 ? OrchestrationStrategy::SingleDevice : OrchestrationStrategy::TensorParallel;
            if (!permitsPools(*policy, strategy, {pool})) continue;
            if (strategy == OrchestrationStrategy::TensorParallel &&
                !preservesModelShardOwnership(model.memoryProfile(), pool,request.mtp)) continue;
            auto membership = membershipFor({pool}, inventory);
            auto config = explicitRequest(request);
            if (pool.size() == 1)
            {
                config.device_for_this_rank = pool.front().address;
                // This is an observed endpoint, not the user's unbound CPU
                // shorthand. Preserve that binding after its discovery rank
                // becomes rank zero of a single-process execution context.
                config.device_for_this_rank_numa_explicit =
                    pool.front().address.isCPU() && pool.front().address.hasValidNuma();
            }
            else
            {
                const auto domain = domainFor(pool, membership, "compute");
                if (model.memoryProfile().expert_count > 0)
                {
                    /* MoE always enters through its sole ExpertOverlay
                     * authority before admission, including one rank-local
                     * tier. This lets the physical memory authority account
                     * phase-specific dense replicas instead of discovering
                     * them only after a simple-TP candidate was admitted. */
                    publishOverlay(strategy, {pool}, std::move(membership));
                    continue;
                }
                if (domain.scope == ExecutionDomainScope::RANK_LOCAL)
                {
                    // A whole-model local TP proposal is not a one-stage
                    // pipeline. The shared compiler must be free to install
                    // the sole ExpertOverlay authority for a MoE model.
                    config.tp_devices = domain.participants;
                }
                else
                {
                    config.domain_definitions.push_back(DomainDefinition::fromExecutionDomainDefinition(domain));
                    config.pp_stage_definitions.push_back({0, domain.name, 0, model.mainLayerCount() - 1});
                }
            }
            publish({strategy, std::move(membership), std::move(config)});
        }
        const bool routed_model = model.memoryProfile().expert_count > 0;
        // The installed resolver lowers each MoE PP stage into its own typed
        // expert authority. Parent PP remains declarative and owns no overlay.
        const bool pipelines = policy->allows(OrchestrationStrategy::PipelineParallel);
        const bool overlays =
            routed_model &&
            policy->allows(OrchestrationStrategy::ExpertOverlay);
        if (!pipelines && !overlays)
        {
            rejectUnsliceableExactRequest();
            return;
        }
        if (pipelines)
        {
            const auto& widths=policy->options().pipeline_stage_widths;
            const std::size_t stage_count=widths?widths->size():2u;
            // Main transformer layers are indivisible and every stage owns a
            // positive interval. An impossible constraint emits no replacement.
            if(stage_count<=static_cast<std::size_t>(model.mainLayerCount()))
            {
                std::vector<Pool> stages;
                const auto emit=[&] {
                    if(!permitsPools(*policy,OrchestrationStrategy::PipelineParallel,stages))return;
                    auto membership=membershipFor(stages,inventory);
                    auto config=explicitRequest(request);
                    for(std::size_t index=0;index<stages.size();++index)
                    {
                        auto domain=domainFor(stages[index],membership,"stage_"+std::to_string(index));
                        if(routed_model)
                        {
                            domain.routed_compute_policy = request.routed_expert_compute_policy;
                            // The existing CPU pipeline fragment service owns an
                            // original node-local MPI cohort under Off. Dynamic
                            // CPU pipeline maintenance still has a scalar
                            // calibration contract and cannot admit this child.
                            if (domain.routed_compute_policy == RoutedExpertComputePolicy::Automatic &&
                                request.moe_rebalance.mode == MoERebalanceRuntimeMode::Off &&
                                domain.scope == ExecutionDomainScope::NODE_LOCAL &&
                                domain.participants.size() > 1 &&
                                std::all_of(domain.participants.begin(), domain.participants.end(),
                                    [](const auto &member) { return member.isCPU(); }))
                            {
                                const auto degree = static_cast<int>(domain.participants.size());
                                auto [support, inserted] = source_degree_support.try_emplace(std::pair{false, degree}, false);
                                if (inserted)
                                    support->second = supportsOriginalRoutedIntermediateShardDegree(model, degree, false);
                                if (support->second)
                                    domain.routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
                            }
                            else if (domain.routed_compute_policy == RoutedExpertComputePolicy::Automatic &&
                                supportsGPUIntermediateShardMaintenance(request.moe_rebalance.mode, /*mapped_ticket=*/false) &&
                                domain.scope == ExecutionDomainScope::RANK_LOCAL &&
                                domain.participants.size() > 1 &&
                                std::all_of(domain.participants.begin(), domain.participants.end(), [&](const auto &member) {
                                    return member.isGPU() && member.device_type == domain.participants.front().device_type;
                                }) &&
                                (domain.routed_phase_policy == RoutedExpertPhasePolicy::Unspecified ||
                                 domain.routed_phase_policy == RoutedExpertPhasePolicy::Uniform) &&
                                resolveRoutedExpertAssignmentPolicy(domain.routed_decode_assignment_policy) ==
                                    RoutedExpertAssignmentPolicy::StaticOwner &&
                                resolveRoutedExpertAssignmentPolicy(domain.routed_prefill_assignment_policy) ==
                                    RoutedExpertAssignmentPolicy::StaticOwner)
                            {
                                // Homogeneous rank-local GPU pipeline stages share the
                                // same stationary TensorSharded megakernel path and
                                // BoundedMegakernel admission as single-stage GPU TP.
                                const auto key = std::pair{true, static_cast<int>(domain.participants.size())};
                                auto [support, inserted] = source_degree_support.try_emplace(key, false);
                                if (inserted)
                                {
                                    support->second = supportsOriginalRoutedIntermediateShardDegree(model, key.second, true);
                                    if (support->second)
                                    {
                                        const auto shared_source = originalSharedExpertTPGeometry(model.memoryProfile(), request.mtp);
                                        support->second = shared_source && shared_source->supportsDegree(key.second);
                                    }
                                }
                                if (support->second)
                                    domain.routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
                            }
                            const auto compute=domain.resolveRoutedComputePolicy(1);
                            // These are necessary physical-mode constraints,
                            // not a backend/card-count capability advertisement.
                            if (compute == RoutedExpertComputePolicy::TensorSharded)
                            {
                                const bool cpu = domain.participants.front().isCPU();
                                const bool valid_scope = cpu
                                    ? domain.scope == ExecutionDomainScope::NODE_LOCAL && domain.participants.size() > 1 &&
                                        std::all_of(domain.participants.begin(), domain.participants.end(),
                                            [](const auto &member) { return member.isCPU(); })
                                    : domain.scope == ExecutionDomainScope::RANK_LOCAL && domain.participants.size() > 1 &&
                                        std::all_of(domain.participants.begin(), domain.participants.end(), [&](const auto &device) {
                                            return device.isGPU() && device.device_type == domain.participants.front().device_type;
                                        }) &&
                                        supportsGPUIntermediateShardMaintenance(request.moe_rebalance.mode, /*mapped_ticket=*/false);
                                if (!valid_scope || !domain.supportsRoutedExpertTensorSharding())
                                    return;
                            }
                            if(compute==RoutedExpertComputePolicy::GateUpOwnedDownColumns &&
                               (domain.scope!=ExecutionDomainScope::RANK_LOCAL ||
                                !std::all_of(domain.participants.begin(),domain.participants.end(),[&](const auto& device){
                                    return device.isGPU() && device.device_type==domain.participants.front().device_type;
                                }) || !MoEProjectionArenaGeometry::hasIntegralOutputPartition(
                                    model.memoryProfile().d_model,static_cast<int>(domain.participants.size()))))return;
                        }
                        config.domain_definitions.push_back(DomainDefinition::fromExecutionDomainDefinition(domain));
                    }
                    // Automatic PP fixes one cardinal contiguous partition.
                    // Predictors remain the final stage's separate model-owned
                    // family; manual Apply ranges never enter this policy.
                    std::vector<int> cardinalities;
                    for(const auto &stage:stages)cardinalities.push_back(static_cast<int>(stage.size()));
                    const auto counts=automaticPipelineLayerCounts(model.mainLayerCount(),cardinalities);
                    int first=0;
                    for(size_t stage=0;stage<stages.size();++stage) {
                        config.pp_stage_definitions.push_back({static_cast<int>(stage),config.domain_definitions[stage].name,
                            first,first+counts[stage]-1});
                        first+=counts[stage];
                    }
                    publish({OrchestrationStrategy::PipelineParallel,std::move(membership),std::move(config)});
                };
                const auto groups=[&](const auto& self,std::size_t stage)->void {
                    if(stage==stage_count){emit();return;}
                    for(const auto& pool:pools)
                    {
                        if(widths && pool.size()!=static_cast<std::size_t>((*widths)[stage]))continue;
                        if(std::any_of(stages.begin(),stages.end(),[&](const auto& existing){return overlaps(existing,pool);}))continue;
                        if(!preservesModelShardOwnership(model.memoryProfile(),pool,request.mtp,
                            DenseParallelPolicy::TensorParallel,false))continue;
                        stages.push_back(pool);self(self,stage+1);stages.pop_back();
                    }
                };
                groups(groups,0);
            }
        }
        if (!overlays)
        {
            rejectUnsliceableExactRequest();
            return;
        }
        using PoolKey = std::vector<std::pair<int, std::string>>;
        std::set<std::vector<PoolKey>> emitted_overlays;
        const auto projectRemoteCPU = [](std::vector<Pool> &domains)
        {
            const int continuation_node = domains.front().front().node;
            for (std::size_t index = 1; index < domains.size(); ++index)
            {
                auto &cpu_pool = domains[index];
                if (cpu_pool.empty() || !cpu_pool.front().address.isCPU()) continue;
                if (std::any_of(cpu_pool.begin(), cpu_pool.end(),
                    [&](const Endpoint &cpu) { return cpu.node != continuation_node; }))
                    std::erase_if(cpu_pool,
                        [&](const Endpoint &cpu) { return cpu.node == continuation_node; });
            }
        };
        const auto emitOverlay = [&](std::vector<Pool> domains)
        {
            projectRemoteCPU(domains);
            if (std::any_of(domains.begin(), domains.end(),
                    [](const Pool &pool) { return pool.empty(); }) ||
                !permitsPools(*policy, OrchestrationStrategy::ExpertOverlay, domains) ||
                !hasExecutableOverlayBoundary(domains))
                return;
            // Rank visibility aliases and the remote-CPU projection can lead
            // to the same physical topology through different search paths.
            std::vector<PoolKey> key;
            for (const auto &pool : domains)
            {
                PoolKey participants;
                for (const auto &endpoint : pool)
                    participants.emplace_back(endpoint.rank, endpoint.physical_identity);
                key.push_back(std::move(participants));
            }
            if (!emitted_overlays.insert(std::move(key)).second) return;
            auto membership = membershipFor(domains, inventory);
            publishOverlay(OrchestrationStrategy::ExpertOverlay,
                domains, std::move(membership));
        };
        for (const auto &first : pools)
            for (const auto &second : pools)
            {
                if (overlaps(first, second)) continue;
                const std::vector<Pool> domains{first, second};
                if (first.front().address.device_type == DeviceType::CPU) continue;
                if (!preservesModelShardOwnership(model.memoryProfile(), first,request.mtp)) continue;
                emitOverlay(domains);
            }

        // Two-domain search above retains every existing subset and ordering.
        // For deeper overlays, extend disjoint observed pools recursively. The
        // depth is bounded only by actual physical ownership, not by a tier
        // constant. Maximal unconstrained pools avoid exploring every partition
        // of GPUs within one rank; exact counts retain needed smaller pools.
        const auto deep_pools = deeperOverlayPools(pools, *policy);
        std::vector<Pool> selected;
        const auto visitDeeper = [&](const auto &self) -> void
        {
            if (selected.size() > 2)
                emitOverlay(selected);
            for (const auto &next : deep_pools)
            {
                if (selected.empty())
                {
                    if (next.front().address.isCPU() ||
                        !preservesModelShardOwnership(model.memoryProfile(), next,request.mtp))
                        continue;
                }
                else if (std::any_of(selected.begin(), selected.end(),
                    [&](const Pool &existing)
                    {
                        if (overlaps(existing, next)) return true;
                        // A homogeneous rank already has one TP-capable pool.
                        // Splitting it into several same-backend tiers adds
                        // equivalent partitions and factorial search paths.
                        if (existing.front().address.device_type !=
                            next.front().address.device_type)
                            return false;
                        return std::any_of(existing.begin(), existing.end(),
                            [&](const Endpoint &left)
                            {
                                return std::any_of(next.begin(), next.end(),
                                    [&](const Endpoint &right)
                                    { return left.rank == right.rank; });
                            });
                    }))
                    continue;
                selected.push_back(next);
                auto projected = selected;
                projectRemoteCPU(projected);
                bool exceeds_requested_count = false;
                if (policy->options().device_counts)
                {
                    for (const auto &required : *policy->options().device_counts)
                    {
                        std::size_t count = 0;
                        for (const auto &pool : projected)
                            count += std::count_if(pool.begin(), pool.end(),
                                [&](const Endpoint &endpoint)
                                { return endpoint.address.device_type == required.backend; });
                        if (count > static_cast<std::size_t>(required.count))
                        {
                            exceeds_requested_count = true;
                            break;
                        }
                    }
                }
                if (!exceeds_requested_count &&
                    !repartitionsOneObservedDomain(selected, pools) &&
                    (projected.size() < 2 ||
                     hasExecutableOverlayBoundary(projected)))
                    self(self);
                selected.pop_back();
            }
        };
        visitDeeper(visitDeeper);
        rejectUnsliceableExactRequest();
    }
}
