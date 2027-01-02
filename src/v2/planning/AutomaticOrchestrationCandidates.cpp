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
 * DeepSeek-V4 full-depth CUDA TP uses the authored domain and original-source
 * admission contract, not equal head splitting. Single-device continuations
 * and their expert-only tiers compete independently. No pipeline split.
 */
#include "planning/AutomaticOrchestrationCandidates.h"
#include "planning/DeepSeekV4DenseTPAdmission.h"
#include "planning/PersistentStateMemoryEstimator.h"
#include "config/OrchestrationStartupPolicy.h"
#include "execution/config/GPUServingSelection.h"
#include "execution/config/PackedCPUServingSelection.h"
#include "planning/ResolvedRankOrchestration.h"
#include "config/GDNHeadAssignment.h"
#include "models/ModelCapabilities.h"
#include "config/TensorParallelConfig.h"
#include "planning/TensorParallelSourceDeclaration.h"
#include "execution/moe/MoEProjectionArenaGeometry.h"
#include "execution/moe/MoEIntermediateShardStaticGraphAdmission.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/PlanningForwardWeightWork.h"
#include "planning/RankHardwareOwnership.h"
#include "utils/Logger.h"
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
    std::vector<int> automaticPipelineLayerCountsWeighted(
        int main_layers, std::span<const std::uint64_t> stage_weights)
    {
        if (main_layers <= 0 || stage_weights.empty() ||
            stage_weights.size() > static_cast<std::size_t>(main_layers))
            throw std::invalid_argument("Automatic PP requires positive main layers and nonempty stages");
        unsigned __int128 total = 0;
        for (const std::uint64_t weight : stage_weights)
        {
            if (weight == 0u)
                throw std::invalid_argument("Automatic PP stage weight must be positive");
            total += static_cast<unsigned __int128>(weight);
        }
        std::vector<int> counts(stage_weights.size()), floors(stage_weights.size());
        std::vector<unsigned __int128> remainders(stage_weights.size());
        std::int64_t assigned = 0;
        for (std::size_t stage = 0; stage < stage_weights.size(); ++stage)
        {
            const unsigned __int128 numerator =
                static_cast<unsigned __int128>(main_layers) * static_cast<unsigned __int128>(stage_weights[stage]);
            floors[stage] = static_cast<int>(numerator / total);
            remainders[stage] = numerator % total;
            counts[stage] = std::max(1, floors[stage]);
            assigned += counts[stage];
        }
        // Compare exact quota deficits as integer/fraction pairs without floating rounding.
        while (assigned != main_layers)
        {
            std::size_t selected = stage_weights.size();
            std::pair<std::int64_t, unsigned __int128> best{0, 0};
            for (std::size_t stage = 0; stage < stage_weights.size(); ++stage)
            {
                if (assigned > main_layers && counts[stage] == 1) continue;
                const auto score = assigned < main_layers
                    ? std::pair{std::int64_t(floors[stage]) - counts[stage], remainders[stage]}
                    : std::pair{std::int64_t(counts[stage]) - floors[stage], total - remainders[stage]};
                if (selected == stage_weights.size() || score > best)
                {
                    selected = stage;
                    best = score;
                }
            }
            if (selected == stage_weights.size())
                throw std::logic_error("Automatic PP cannot satisfy its positive layer partition");
            if (assigned < main_layers) { ++counts[selected]; ++assigned; }
            else { --counts[selected]; --assigned; }
        }
        return counts;
    }

    std::vector<int> automaticPipelineLayerCounts(int main_layers,std::span<const int> widths)
    {
        if(main_layers<=0 || widths.empty() || widths.size()>static_cast<size_t>(main_layers))
            throw std::invalid_argument("Automatic PP requires positive main layers and nonempty stages");
        std::uint64_t total=0;
        std::vector<std::uint64_t> weights;
        weights.reserve(widths.size());
        for(const int width:widths) {
            if(width<=0)throw std::invalid_argument("Automatic PP stage cardinality must be positive");
            if(total>std::numeric_limits<std::uint64_t>::max()-static_cast<unsigned>(width))
                throw std::overflow_error("Automatic PP stage cardinality sum overflow");
            total+=static_cast<unsigned>(width);
            weights.push_back(static_cast<std::uint64_t>(width));
        }
        return automaticPipelineLayerCountsWeighted(main_layers,weights);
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

        /** @return Observed per-endpoint available memory bytes, or zero when unobserved. */
        std::uint64_t observedEndpointMemoryBytes(
            const Endpoint &endpoint,
            const ClusterInventory &inventory,
            const OrchestrationConfig &request)
        {
            if (endpoint.rank < 0 || static_cast<std::size_t>(endpoint.rank) >= inventory.ranks.size())
                return 0;
            const auto &rank = inventory.ranks[endpoint.rank];
            std::uint64_t avail = 0;
            if (endpoint.address.isCPU())
            {
                if (endpoint.address.hasValidNuma())
                {
                    for (const auto &socket : rank.cpu_socket_info)
                        if (socket.numa_node == endpoint.address.numa_node)
                        {
                            avail = socket.available_memory_bytes ? socket.available_memory_bytes : socket.memory_bytes;
                            break;
                        }
                }
                if (avail == 0)
                    avail = rank.cpu.free_memory_bytes ? rank.cpu.free_memory_bytes
                        : (rank.cpu.memory_bytes ? rank.cpu.memory_bytes : rank.cpu_memory_bytes);
            }
            else
            {
                for (const auto &gpu : rank.gpus)
                    if (gpu.type == endpoint.address.device_type &&
                        gpu.local_device_id == endpoint.address.device_ordinal)
                    {
                        avail = gpu.free_memory_bytes ? gpu.free_memory_bytes : gpu.memory_bytes;
                        break;
                    }
            }
            const std::uint64_t limit = request.memoryLimitBytes(endpoint.address.device_type).value_or(0);
            if (limit > 0 && avail > limit) avail = limit;
            return avail;
        }

        /**
         * @brief Uniform-TP bottleneck memory capacity of one pipeline stage.
         * @return stage.size() * min(available_i), or zero if any participant lacks memory evidence.
         */
        std::uint64_t observedStageBottleneckMemoryBytes(
            const Pool &stage,
            const ClusterInventory &inventory,
            const OrchestrationConfig &request)
        {
            if (stage.empty()) return 0;
            std::uint64_t min_avail = std::numeric_limits<std::uint64_t>::max();
            for (const auto &endpoint : stage)
            {
                const std::uint64_t avail = observedEndpointMemoryBytes(endpoint, inventory, request);
                if (avail == 0) return 0;
                min_avail = std::min(min_avail, avail);
            }
            const std::uint64_t width = static_cast<std::uint64_t>(stage.size());
            if (min_avail > std::numeric_limits<std::uint64_t>::max() / width)
                return std::numeric_limits<std::uint64_t>::max();
            return min_avail * width;
        }

        /** @return Observed hardware-class signature for heterogeneity detection, never vendor heuristics. */
        struct StageHardwareClass
        {
            DeviceType backend = DeviceType::CPU;
            std::string native_isa;
            std::uint64_t per_device_total_bytes = 0;
            int compute_units = 0;
            bool operator==(const StageHardwareClass &) const = default;
        };

        StageHardwareClass observedStageHardwareClass(
            const Pool &stage, const ClusterInventory &inventory)
        {
            StageHardwareClass result{};
            if (stage.empty()) return result;
            const auto &first = stage.front();
            result.backend = first.address.device_type;
            if (first.rank < 0 || static_cast<std::size_t>(first.rank) >= inventory.ranks.size())
                return result;
            const auto &rank = inventory.ranks[first.rank];
            if (first.address.isCPU())
            {
                result.per_device_total_bytes = rank.cpu.memory_bytes ? rank.cpu.memory_bytes : rank.cpu_memory_bytes;
                result.compute_units = rank.cpu_cores;
                return result;
            }
            for (const auto &gpu : rank.gpus)
                if (gpu.type == first.address.device_type &&
                    gpu.local_device_id == first.address.device_ordinal)
                {
                    result.native_isa = gpu.native_isa;
                    result.per_device_total_bytes = gpu.memory_bytes;
                    result.compute_units = gpu.compute_units;
                    break;
                }
            return result;
        }

        /** @return Whether pipeline stages differ in observed hardware class (backend, ISA, VRAM, or CUs). */
        bool stagesAreHeterogeneous(const std::vector<Pool> &stages, const ClusterInventory &inventory)
        {
            if (stages.size() < 2) return false;
            const auto first = observedStageHardwareClass(stages.front(), inventory);
            for (std::size_t i = 1; i < stages.size(); ++i)
            {
                const auto cur = observedStageHardwareClass(stages[i], inventory);
                if (cur.backend != first.backend ||
                    cur.native_isa != first.native_isa ||
                    cur.compute_units != first.compute_units)
                    return true;
                if (cur.backend == DeviceType::CPU &&
                    cur.per_device_total_bytes > 0 && first.per_device_total_bytes > 0)
                {
                    // Identical Linux VM SKUs routinely differ by ~100 MiB in MemTotal
                    // due to kernel/firmware e820 reservations; require >5% RAM difference.
                    const std::uint64_t hi = std::max(cur.per_device_total_bytes, first.per_device_total_bytes);
                    const std::uint64_t lo = std::min(cur.per_device_total_bytes, first.per_device_total_bytes);
                    if ((hi - lo) * 20u > hi)
                        return true;
                }
                else if (cur.per_device_total_bytes != first.per_device_total_bytes)
                {
                    return true;
                }
            }
            return false;
        }

        /**
         * @brief Native source bytes of fixed final-stage weights (terminal head + retained MTP predictors).
         *
         * Used only to propose a tail-headroom-adjusted layer partition candidate
         * alongside cardinal and raw-memory splits; PhysicalMemoryAuthority
         * remains the sole memory admission authority.
         */
        std::uint64_t estimatedTailFixedModelBytes(
            const PlanningModelMetadata &model,
            const OrchestrationConfig &request,
            std::size_t tail_width)
        {
            const auto &profile = model.memoryProfile();
            const int main_layers = model.mainLayerCount();
            const bool retain_mtp = retainsMTPGraphCapacity(request.mtp) ||
                (request.mtp_activation_policy == MTPActivationPolicy::Automatic && profile.mtp_layer_count > 0);
            const bool full_head = !retain_mtp ||
                request.mtp.terminal_head_policy == MTPTerminalHeadPolicy::MirroredFullVocabulary;
            const bool replicated_sidecar_dense =
                request.mtp.sidecar_dense_policy == MTPSidecarDensePolicy::ReplicatedPerParticipant;
            const std::uint64_t width = static_cast<std::uint64_t>(std::max<std::size_t>(1u, tail_width));
            std::uint64_t total = 0;
            const auto add = [&](std::uint64_t bytes, std::uint64_t copies) {
                if (bytes == 0 || copies == 0) return;
                const std::uint64_t term = bytes > std::numeric_limits<std::uint64_t>::max() / copies
                    ? std::numeric_limits<std::uint64_t>::max() : bytes * copies;
                total = total > std::numeric_limits<std::uint64_t>::max() - term
                    ? std::numeric_limits<std::uint64_t>::max() : total + term;
            };
            for (std::size_t i = 0; i < profile.tensors.size(); ++i)
            {
                const auto classified = model.classifiedTensor(i);
                const auto &tensor = classified.tensor();
                const auto role = classified.role();
                if (tensor.layer_index < 0 && planningTerminalWeight(role, tensor.layer_index, tensor.name))
                {
                    const bool replicated = role != WeightRole::LMHead || full_head;
                    add(tensor.native_bytes, replicated ? width : 1u);
                }
                else if (retain_mtp && role == WeightRole::Embedding)
                {
                    // Terminal MTP stages retain token embeddings locally (MemoryPlanner::retains_embedding_weights).
                    add(tensor.native_bytes, width);
                }
                else if (retain_mtp && tensor.layer_index >= main_layers)
                {
                    const bool replicated = !isRoutedExpertRole(role) && replicated_sidecar_dense;
                    add(tensor.native_bytes, replicated ? width : 1u);
                }
            }
            return total;
        }

        /**
         * @brief Build a bounded, deduplicated set of positive contiguous PP layer partitions.
         *
         * Preserves the exact cardinal partition when observed memory is absent
         * (including synthetic topology tests). When observed per-stage memory
         * is positive, also proposes observed available-memory-proportional and
         * tail-fixed-weight-adjusted partitions (valid for arbitrary K >= 2
         * stages), plus a bounded quartile refinement for heterogeneous 2-stage
         * pipelines so measured compute/VRAM balance can be selected by the cost
         * model and PhysicalMemoryAuthority.
         */
        std::vector<std::vector<int>> automaticPipelineLayerPartitions(
            const PlanningModelMetadata &model,
            const OrchestrationConfig &request,
            const std::vector<Pool> &stages,
            const ClusterInventory &inventory)
        {
            const int main_layers = model.mainLayerCount();
            std::vector<int> cardinalities;
            cardinalities.reserve(stages.size());
            for (const auto &stage : stages) cardinalities.push_back(static_cast<int>(stage.size()));

            std::vector<std::vector<int>> partitions;
            const auto addPartition = [&](std::vector<int> counts) {
                if (counts.size() != stages.size()) return;
                int sum = 0;
                for (const int count : counts)
                {
                    if (count <= 0) return;
                    sum += count;
                }
                if (sum != main_layers) return;
                if (std::find(partitions.begin(), partitions.end(), counts) == partitions.end())
                    partitions.push_back(std::move(counts));
            };

            addPartition(automaticPipelineLayerCounts(main_layers, cardinalities));

            std::vector<std::uint64_t> stage_memory;
            stage_memory.reserve(stages.size());
            bool all_memory_known = true;
            for (const auto &stage : stages)
            {
                const std::uint64_t mem = observedStageBottleneckMemoryBytes(stage, inventory, request);
                if (mem == 0) { all_memory_known = false; break; }
                stage_memory.push_back(mem);
            }
            if (!all_memory_known) return partitions;

            addPartition(automaticPipelineLayerCountsWeighted(main_layers, stage_memory));

            const std::uint64_t tail_fixed =
                estimatedTailFixedModelBytes(model, request, stages.back().size());
            if (tail_fixed > 0 && stage_memory.back() > tail_fixed)
            {
                auto tail_adjusted = stage_memory;
                tail_adjusted.back() -= tail_fixed;
                addPartition(automaticPipelineLayerCountsWeighted(main_layers, tail_adjusted));
            }

            if (stages.size() == 2u && main_layers >= 8)
            {
                // Bounded fine balance neighborhood around the midpoint (40/45/55/60%)
                // lets measured calibration automatically compensate for cloud CPU/GPU
                // turbo-bin skew, PLE head-stage overhead, or asymmetric per-layer quants
                // even when two nodes report identical nominal hardware specs.
                for (const int num : {8, 9, 11, 12})
                {
                    const int first = std::clamp((main_layers * num) / 20, 1, main_layers - 1);
                    addPartition({first, main_layers - first});
                }
                if (stagesAreHeterogeneous(stages, inventory))
                {
                    // Bounded symmetric eighth ladder for heterogeneous 2-stage PP:
                    // lets cost/BOM admission shift layers toward either a faster or
                    // higher-capacity stage without hardcoding any hardware ratio.
                    for (const int num : {1, 2, 3, 4, 5, 6, 7})
                    {
                        const int first = std::clamp((main_layers * num) / 8, 1, main_layers - 1);
                        addPartition({first, main_layers - first});
                    }
                }
            }

            if (stages.size() == 3u && main_layers >= 9)
            {
                // Bounded fine balance neighborhood for 3-stage PP: lets calibrated
                // cost modeling shift 1-3 layers off a slower clock-bin host or PLE
                // head stage onto faster peers without combinatorial blowup.
                const int q = main_layers / 3;
                const int r = main_layers - 2 * q;
                const int d = std::max(1, main_layers / 16);
                const int d_big = std::max(2, main_layers / 13);
                addPartition({q - 1, q + 1, r});
                addPartition({q + 1, q - 1, r});
                addPartition({q + 1, q + 1, r - 2});
                addPartition({q - d, q + 1, r + d - 1});
                addPartition({q - d, q + d, r});
                addPartition({q + d, q - 1, r - d + 1});
                addPartition({q + d, q, r - d});
                addPartition({q + d_big, q - 1, r - d_big + 1});
                addPartition({q - d_big, q + 2, r + d_big - 2});
                addPartition({q, q - d, r + d});
                addPartition({q, q + d, r - d});
            }

            if (stages.size() == 4u && main_layers >= 12)
            {
                // Bounded fine balance neighborhood for 4-stage PP: lets calibrated
                // cost modeling shift 1-2 layers across stages for cloud CPU clock-bin
                // skew or PLE head-stage overhead without combinatorial blowup.
                const int q = main_layers / 4;
                const int r = main_layers - 3 * q;
                const int d = std::max(1, main_layers / 20);
                addPartition({q + d, q - d, q, r});
                addPartition({q + d, q - 1, q - 1, r + 2 - d});
                addPartition({q - d, q + d, q, r});
                addPartition({q - d, q + 1, q + 1, r + d - 2});
                addPartition({q + 1, q - 1, q - 1, r + 1});
                addPartition({q - 1, q + 1, q + 1, r - 1});
                addPartition({q + 1, q - d, q, r + d - 1});
                addPartition({q, q - d, q + 1, r + d - 1});
            }

            if (stages.size() >= 2u && main_layers >= static_cast<int>(stages.size()) &&
                stagesAreHeterogeneous(stages, inventory))
            {
                // Track 85: propose capacity-capped GPU-saturating greedy splits and
                // rounded harmonic splits across arbitrary K >= 2 heterogeneous stages
                // so a high-RAM CPU stage never starves faster GPUs (eliminating the
                // memory-only 3.4x and eighth-ladder 1.63x failure modes).
                std::uint64_t total_main_bytes = 0;
                for (std::size_t i = 0; i < model.memoryProfile().tensors.size(); ++i)
                {
                    const auto &t = model.classifiedTensor(i).tensor();
                    if (t.layer_index >= 0 && t.layer_index < main_layers)
                        total_main_bytes += t.native_bytes;
                }
                const std::uint64_t per_layer_bytes =
                    main_layers > 0 ? std::max<std::uint64_t>(1u, total_main_bytes / static_cast<std::uint64_t>(main_layers)) : 0u;
                if (per_layer_bytes > 0)
                {
                    std::vector<PlanningPipelineStageProfile> gpu_first_profiles;
                    gpu_first_profiles.reserve(stages.size());
                    for (std::size_t i = 0; i < stages.size(); ++i)
                    {
                        const std::uint64_t avail = (i + 1u == stages.size() && stage_memory[i] > tail_fixed)
                            ? (stage_memory[i] - tail_fixed) : stage_memory[i];
                        // Conservative 85% headroom factor for KV/activation/scratch overhead;
                        // PhysicalMemoryAuthority remains sole exact admission authority.
                        const std::uint64_t usable = (avail / 100u) * 85u;
                        const int cap = std::clamp(
                            static_cast<int>(std::min<std::uint64_t>(static_cast<std::uint64_t>(main_layers),
                                std::max<std::uint64_t>(1u, usable / per_layer_bytes))),
                            1, main_layers);
                        const bool is_cpu = stages[i].front().address.isCPU();
                        const double slope = is_cpu ? 10.0 : (1.0 / static_cast<double>(std::max<std::size_t>(1u, stages[i].size())));
                        gpu_first_profiles.push_back({cap, slope, slope, 0.0, 0.0});
                    }
                    if (const auto greedy = planningGreedyDecodePipelineSplit(main_layers, gpu_first_profiles))
                        addPartition(*greedy);
                    if (const auto harmonic = planningRoundedWaterFillingPipelineSplit(main_layers, gpu_first_profiles))
                        addPartition(*harmonic);
                }
            }
            return partitions;
        }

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
         *         DeepSeek-V4 defers whole-group validation to DenseTPAdmission
         *         once the full-depth tier has its original rank and participants.
         *         Never reinterpret a multi-tier proposal as that unified tier.
         * @throws std::invalid_argument for incomplete or invalid GDN geometry.
         */
        bool preservesModelShardOwnership(const ModelMemoryProfile &profile, const Pool &pool,
            const MTPRuntimeConfig &mtp,DenseParallelPolicy dense=DenseParallelPolicy::TensorParallel,
            bool single_domain=true)
        {
            if (pool.size() <= 1)
                return true;
            if (profile.deepseek_v4)
                return single_domain && dense == DenseParallelPolicy::TensorParallel;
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
         * @param caps Model capability record: declared backends and the CUDA
         *        capabilities this binary can serve for the model.
         * @return Pools retaining physical identity and exact discovery ownership.
         * @throws std::invalid_argument for missing/duplicate physical endpoint identity.
         */
        std::vector<Pool> endpointPools(const ClusterInventory &inventory,
                                      const AutomaticOrchestrationRequest &policy,
                                      const ModelCapabilities &caps)
        {
            std::vector<Pool> pools;
            const bool needs_domains = policy.allows(OrchestrationStrategy::TensorParallel) ||
                policy.allows(OrchestrationStrategy::PipelineParallel) || policy.allows(OrchestrationStrategy::ExpertOverlay);
            std::map<int, Pool> node_cpus;
            std::set<std::pair<int, int>> cpu_nodes;
            for (const auto &rank : inventory.ranks)
            {
                if (rank.hostname.empty()) throw std::invalid_argument("Automatic planning requires observed hostnames");
                if (policy.allows(DeviceType::CPU) && caps.compute.cpu)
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
                    if (!policy.allows(backend) || !caps.compute.admits(backend)) continue;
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
                        // Never propose a card admission rejects for this binary.
                        if (backend == DeviceType::CUDA &&
                            !caps.admitsCUDACapability(gpu.compute_capability_major, gpu.compute_capability_minor))
                            continue;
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
            if (needs_domains && node_cpus.size() >= 3u && node_cpus.size() <= 4u)
            {
                std::vector<const Pool *> node_list;
                node_list.reserve(node_cpus.size());
                for (const auto &[node, cpus] : node_cpus)
                {
                    (void)node;
                    node_list.push_back(&cpus);
                }
                for (std::size_t i = 0; i < node_list.size(); ++i)
                {
                    for (std::size_t j = i + 1; j < node_list.size(); ++j)
                    {
                        Pool pair_pool = *node_list[i];
                        pair_pool.insert(pair_pool.end(), node_list[j]->begin(), node_list[j]->end());
                        addPool(pools, std::move(pair_pool));
                    }
                }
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
            const auto &lead = plan.domains.front();
            const bool homogeneous_gpu =
                pools.size() <= 2 && lead.name == plan.continuation_domain &&
                lead.scope == ExecutionDomainScope::RANK_LOCAL && lead.participants.size() >= 2 &&
                std::all_of(lead.participants.begin(), lead.participants.end(), [&](const auto &member) {
                    return member.isGPU() && member.device_type == lead.participants.front().device_type;
                });
            // Single-pool pure multi-CPU NODE_LOCAL/GLOBAL TP cohorts permanently
            // intermediate-shard all routed experts across CPU sockets/hosts,
            // eliminating EP load imbalance and sparse overlay dispatch/return.
            const bool homogeneous_cpu =
                pools.size() == 1 && lead.name == plan.continuation_domain &&
                (lead.scope == ExecutionDomainScope::NODE_LOCAL ||
                 lead.scope == ExecutionDomainScope::GLOBAL) &&
                lead.participants.size() >= 2 &&
                std::all_of(lead.participants.begin(), lead.participants.end(), [](const auto &member) {
                    return member.isCPU();
                });
            if (!homogeneous_gpu && !homogeneous_cpu)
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
            if (homogeneous_gpu)
            {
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
            }
            else
            {
                if (config.moe_rebalance.mode != MoERebalanceRuntimeMode::Off &&
                    config.moe_rebalance.mode != MoERebalanceRuntimeMode::Dynamic)
                    return;
            }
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
            const bool whole_groups = profile.deepseek_v4 && pools.size() == 1;
            if (whole_groups)
            {
                // Match the explicit `main=...;expert_compute=tensor-sharded` tier.
                // Only this tier owns dense, shared and routed work in both phases.
                overlay->continuation_dense_policy_intent = MoEContinuationDensePolicyIntent::Explicit;
                overlay->continuation_domain_spec.setDensePolicy(DenseParallelPolicy::TensorParallel);
            }
            std::optional<int> continuation_owner_rank;
            for (size_t index = 0; index < pools.size(); ++index)
            {
                const auto name = whole_groups ? "main" : "domain_" + std::to_string(index);
                auto domain = domainFor(pools[index], membership, name);
                if (index == 0)
                {
                    continuation_owner_rank = domain.owner_rank;
                }
                else if (continuation_owner_rank.has_value() &&
                         domain.scope == ExecutionDomainScope::NODE_LOCAL &&
                         domain.owner_rank != *continuation_owner_rank)
                {
                    // Colocate NODE_LOCAL capacity tier roots with the continuation rank
                    // so root-to-continuation publication uses direct colocated canonical
                    // tickets instead of a double cross-socket UPI+PCIe round-trip.
                    for (size_t i = 0; i < domain.ranks.size(); ++i)
                    {
                        if (domain.ranks[i] == *continuation_owner_rank)
                        {
                            if (i > 0 && domain.participants.size() == domain.ranks.size())
                            {
                                std::swap(domain.ranks[0], domain.ranks[i]);
                                std::swap(domain.participants[0], domain.participants[i]);
                            }
                            domain.owner_rank = *continuation_owner_rank;
                            break;
                        }
                    }
                }
                // Preserve public compute intent, including Automatic. Physical
                // ownership is sealed only after inventory binding knows the
                // exact scope/tier count; explicit modes remain immutable.
                domain.routed_compute_policy = request.routed_expert_compute_policy;
                if (whole_groups)
                {
                    if (!pools[index].front().address.isCPU())
                        domain.backend = CollectiveBackendType::NCCL;
                    if (domain.routed_compute_policy == RoutedExpertComputePolicy::Automatic)
                        domain.routed_compute_policy = RoutedExpertComputePolicy::TensorSharded;
                }
                overlay->domains.push_back(RoutedExpertDomain::fromExecutionDomainDefinition(domain));
                overlay->routed_tiers.push_back({.name = whole_groups ? name : "tier_" + std::to_string(index),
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
            if (!whole_groups) selectAutomaticIntermediateShardLayout(config, profile, pools);
            return config;
        }

        /**
         * @brief Return why @p proposal cannot open a paged continuous-batching serving pool, or empty if it can.
         *
         * Mirrors OrchestrationRunner and ResolvedRankOrchestration's serving pool admission rules so
         * automatic planning with --parallel > 1 never selects a ring-only placement that ServerMode
         * would reject or crash when opening multi-seat serving.
         */
        std::string continuousBatchingUnsupportedReason(
            const AutomaticOrchestrationCandidate &proposal,
            const PlanningModelMetadata &model,
            const ClusterInventory &inventory)
        {
            const auto &profile = model.memoryProfile();
            const auto &cfg = proposal.config;
            const int world_ranks = static_cast<int>(proposal.membership.discoveryRanks().size());
            const auto &leader = inventory.ranks.at(proposal.membership.discoveryRanks().front());

            bool drafter_active = false;
            bool block_drafter_active = false;
            if (model.drafterPair() && cfg.mtp_activation_policy != MTPActivationPolicy::Disabled)
            {
                auto spec_cfg = cfg;
                spec_cfg.batch_size = std::max(cfg.parallel, cfg.batch_size);
                drafter_active = !ResolvedRankOrchestration::speculationUnsupported(
                    spec_cfg, model, world_ranks, leader).has_value();
                block_drafter_active = drafter_active &&
                    (model.drafterPair()->method == DrafterMethod::DSparkBlock ||
                     model.drafterPair()->method == DrafterMethod::LearnedNextN);
            }
            const bool retains_mtp = !model.drafterPair() && retainsMTPGraphCapacity(cfg.mtp);

            // Single-device continuation (CPU, CUDA, or ROCm).
            if (cfg.device_for_this_rank && !cfg.moe_routed_expert_plan)
            {
                if (cfg.device_for_this_rank->isCPU())
                {
                    const auto sel = resolvePackedCPUServingRoute({
                        .serving = true,
                        .single_cpu_participant = true,
                        .drafter = drafter_active,
                        .ranks = 1,
                        .unsharded_feature = "",
                        .architecture = profile.architecture,
                    });
                    return sel.packed() ? std::string{} : sel.ring_reason;
                }
                if (cfg.device_for_this_rank->isCUDA())
                {
                    return gpuServingRefusal({
                        .serving = true,
                        .cuda_cards = 1,
                        .mtp = retains_mtp,
                        .drafter = drafter_active,
                        .block_drafter = drafter_active && model.drafterPair()->method == DrafterMethod::DSparkBlock,
                        .architecture = profile.architecture,
                    });
                }
                return gpuServingRefusal({
                    .serving = true,
                    .cuda_cards = 0,
                    .mtp = retains_mtp,
                    .drafter = drafter_active,
                    .block_drafter = false,
                    .architecture = profile.architecture,
                });
            }

            // MoE overlay or single-tier local TP overlay.
            if (const auto *overlay = cfg.moe_routed_expert_plan.get())
            {
                const bool whole_cuda_group =
                    world_ranks == 1 &&
                    overlay->domains.size() == 1 &&
                    overlay->routed_tiers.size() == 1 &&
                    overlay->domains.front().scope == ExecutionDomainScope::RANK_LOCAL &&
                    !overlay->domains.front().participants.empty() &&
                    std::ranges::all_of(overlay->domains.front().participants, [](const auto &member) {
                        return member.isCUDA();
                    });
                return gpuServingRefusal({
                    .serving = true,
                    .cuda_cards = whole_cuda_group
                        ? static_cast<int>(overlay->domains.front().participants.size()) : 0,
                    .mtp = retains_mtp,
                    .drafter = drafter_active,
                    .block_drafter = whole_cuda_group && block_drafter_active,
                    .architecture = profile.architecture,
                });
            }

            // Non-MoE local GPU tensor parallel.
            if (!cfg.tp_devices.empty())
            {
                const bool all_cuda = world_ranks == 1 &&
                    std::ranges::all_of(cfg.tp_devices, [](const auto &member) { return member.isCUDA(); });
                return gpuServingRefusal({
                    .serving = true,
                    .cuda_cards = all_cuda ? static_cast<int>(cfg.tp_devices.size()) : 0,
                    .mtp = retains_mtp,
                    .drafter = drafter_active,
                    .block_drafter = all_cuda && block_drafter_active,
                    .architecture = profile.architecture,
                });
            }

            // Cross-rank named domains (multi-rank CPU TP / PP vs GPU or mixed PP).
            if (!cfg.domain_definitions.empty())
            {
                const bool all_cpu = std::ranges::all_of(cfg.domain_definitions, [](const auto &domain) {
                    return !domain.devices.empty() &&
                        std::ranges::all_of(domain.devices, [](const auto &member) { return member.isCPU(); });
                });
                if (all_cpu)
                {
                    const bool stages = cfg.pp_stage_definitions.size() > 1;
                    const auto attentionLayers = [&profile](int first, int last) {
                        int count = 0;
                        const int bounded = last >= 0 ? std::min(last, profile.mainLayerCount() - 1)
                                                      : profile.mainLayerCount() - 1;
                        for (int layer = first; layer <= bounded; ++layer)
                            count += PersistentStateMemoryEstimator::isFullAttentionLayer(profile, layer) ? 1 : 0;
                        return count;
                    };
                    const bool stage_without_pages = stages && std::any_of(
                        cfg.pp_stage_definitions.begin(), cfg.pp_stage_definitions.end(),
                        [&](const PPStageDefinition &stage) {
                            return attentionLayers(stage.first_layer, stage.last_layer) == 0;
                        });
                    const auto sel = resolvePackedCPUServingRoute({
                        .serving = true,
                        .single_cpu_participant = true,
                        .drafter = drafter_active,
                        .ranks = world_ranks,
                        .unsharded_feature =
                            profile.expert_count > 0 ? "routed experts"
                            : profile.servingState() || profile.sparseServingState()
                                ? "state besides K and V"
                            : stage_without_pages ? "a pipeline stage without attention layers"
                            : stages && retains_mtp ? "MTP with pipeline stages"
                            : stages && packedCPUServingUsesDisk(cfg.prefix_cache)
                                ? "a disk tier with pipeline stages (--prefix-cache-storage ram)"
                            : "",
                        .architecture = profile.architecture,
                    });
                    return sel.packed() ? std::string{} : sel.ring_reason;
                }
            }

            return gpuServingRefusal({
                .serving = true,
                .cuda_cards = 0,
                .mtp = retains_mtp,
                .drafter = drafter_active,
                .block_drafter = false,
                .architecture = profile.architecture,
            });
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
        // A demanded drafter constrains the placement like any other hard request.
        const bool speculation_required = ResolvedRankOrchestration::speculationRequired(request, model);
        std::vector<std::string> rejected_speculation; ///< Every distinct reason: the placement the user meant need not be the last one tried.
        // Serving with --parallel > 1 requires a paged continuous-batching pool.
        const int requested_serving_parallel = std::max(request.parallel, request.batch_size);
        const bool continuous_batching_required =
            request.servesRequests() && !request.benchmark_mode && requested_serving_parallel > 1;
        std::vector<std::string> rejected_continuous_batching;
        const auto rejectUnsupportedExactRequest = [&] {
            if (!emitted && !rejected_speculation.empty())
            {
                std::string reasons;
                for (const auto &reason : rejected_speculation) reasons += (reasons.empty() ? "" : "; or: ") + reason;
                throw std::invalid_argument("DeepSeek V4: no automatic placement can use the requested drafter: " + reasons +
                    ". Name one supported device, or use --no-mtp");
            }
            if (!emitted && !rejected_continuous_batching.empty())
            {
                std::string reasons;
                for (const auto &reason : rejected_continuous_batching)
                    reasons += (reasons.empty() ? "" : "; or: ") + reason;
                throw std::invalid_argument("--parallel " + std::to_string(requested_serving_parallel) +
                    " requests continuous batching, which is unavailable on any admissible placement: " + reasons +
                    ". Use --parallel 1, or choose a backend/model configuration that supports paged serving");
            }
            if (!emitted && policy->options().device_counts && rejected_shard_degree)
            {
                const auto [gpu, degree] = *rejected_shard_degree;
                throw std::invalid_argument(std::string("Original routed or shared expert sources cannot form ") +
                    std::to_string(degree) + " positive native intermediate shards for the requested " +
                    (gpu ? "GPU" : "CPU") + " tensor-parallel tier. Change the device count or explicitly choose another expert compute policy.");
            }
        };
        const auto &profile_for_ple = model.memoryProfile();
        const bool has_ple_table = profile_for_ple.flash_next.has_value() &&
            profile_for_ple.flash_next->ple_table_rows > 0 &&
            profile_for_ple.flash_next->ple_table_native_bytes > 0 &&
            std::any_of(profile_for_ple.tensors.begin(), profile_for_ple.tensors.end(), [](const auto &t) {
                return inferWeightRole(t.name) == WeightRole::ImmutableRowTable;
            });
        const bool auto_ple_policy = has_ple_table &&
            request.ngram_table_policy.storage == ImmutableRowStoragePreference::Automatic &&
            request.ngram_table_policy.distribution == ImmutableRowTableDistribution::Replicated;
        const auto cpuPLETopology = [&](const AutomaticOrchestrationCandidate &proposal) -> std::pair<bool, std::size_t> {
            if (!auto_ple_policy) return {false, 0u};
            const auto &cfg = proposal.config;
            if (proposal.strategy == OrchestrationStrategy::SingleDevice)
                return {cfg.device_for_this_rank.has_value() && cfg.device_for_this_rank->isCPU(), 1u};
            if (proposal.strategy == OrchestrationStrategy::PipelineParallel)
            {
                const int ple_layer = static_cast<int>(profile_for_ple.flash_next->ple_decoder_layer);
                for (const auto &st : cfg.pp_stage_definitions)
                {
                    if (st.first_layer <= ple_layer && ple_layer <= st.last_layer)
                    {
                        for (const auto &dom : cfg.domain_definitions)
                        {
                            if (dom.name == st.domain_name)
                            {
                                const bool all_cpu = !dom.devices.empty() &&
                                    std::all_of(dom.devices.begin(), dom.devices.end(),
                                        [](const auto &p) { return p.isCPU(); });
                                return {all_cpu, 1u};
                            }
                        }
                    }
                }
                return {false, 0u};
            }
            if (proposal.strategy == OrchestrationStrategy::TensorParallel)
            {
                if (cfg.moe_routed_expert_plan && !cfg.moe_routed_expert_plan->domains.empty())
                {
                    const auto &dom = cfg.moe_routed_expert_plan->domains.front();
                    const bool all_cpu = !dom.participants.empty() &&
                        std::all_of(dom.participants.begin(), dom.participants.end(),
                            [](const auto &p) { return p.isCPU(); });
                    const bool global_distinct = all_cpu &&
                        (dom.scope == ExecutionDomainScope::GLOBAL ||
                         dom.scope == ExecutionDomainScope::NODE_LOCAL) &&
                        dom.world_ranks.size() == dom.participants.size() &&
                        std::set<int>(dom.world_ranks.begin(), dom.world_ranks.end()).size() == dom.participants.size();
                    return {all_cpu, global_distinct ? dom.participants.size() : 1u};
                }
                if (!cfg.domain_definitions.empty())
                {
                    const auto &dom = cfg.domain_definitions.front();
                    const bool all_cpu = !dom.devices.empty() &&
                        std::all_of(dom.devices.begin(), dom.devices.end(),
                            [](const auto &p) { return p.isCPU(); });
                    const bool global_distinct = all_cpu &&
                        (dom.scope == TPScope::GLOBAL ||
                         dom.scope == TPScope::NODE_LOCAL) &&
                        dom.explicit_ranks.size() == dom.devices.size() &&
                        std::set<int>(dom.explicit_ranks.begin(), dom.explicit_ranks.end()).size() == dom.devices.size();
                    return {all_cpu, global_distinct ? dom.devices.size() : 1u};
                }
            }
            return {false, 0u};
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
            if (speculation_required)
                if (auto reason = ResolvedRankOrchestration::speculationUnsupported(proposal.config, model,
                        static_cast<int>(proposal.membership.discoveryRanks().size()),
                        inventory.ranks.at(proposal.membership.discoveryRanks().front())))
                {
                    if (std::ranges::find(rejected_speculation, *reason) == rejected_speculation.end())
                        rejected_speculation.push_back(std::move(*reason));
                    return;
                }
            if (continuous_batching_required)
            {
                if (std::string reason = continuousBatchingUnsupportedReason(proposal, model, inventory);
                    !reason.empty())
                {
                    if (std::ranges::find(rejected_continuous_batching, reason) == rejected_continuous_batching.end())
                        rejected_continuous_batching.push_back(std::move(reason));
                    return;
                }
            }
            emitted = true;
            const auto [cpu_ple, cpu_tp_degree] = cpuPLETopology(proposal);
            if (!cpu_ple)
            {
                visit(std::move(proposal));
                return;
            }
            // Emit baseline (Automatic -> WholeRAM or mmap fallback) first.
            visit(proposal);
            // Option 1: HostAdaptiveRAMSSD (local SSD + PMA-sized adaptive RAM hot cache
            // so PLE never squeezes resident_graph_rows or forces MoE expert spill).
            {
                auto adaptive = proposal;
                adaptive.config.ngram_table_policy.storage = ImmutableRowStoragePreference::HostAdaptiveRAMSSD;
                adaptive.config.ngram_table_policy.distribution = ImmutableRowTableDistribution::Replicated;
                adaptive.config.ngram_table_policy.host_adaptive.maximum_cache_rows =
                    std::min<std::uint64_t>(profile_for_ple.flash_next->ple_table_rows,
                        static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max()) - 1u);
                adaptive.config.ngram_table_policy.host_adaptive.cache_physical_byte_limit =
                    static_cast<std::size_t>(profile_for_ple.flash_next->ple_table_native_bytes);
                visit(std::move(adaptive));
            }
            // Option 2: Cross-node head-sharded CPU RAM PLE (FixedHeadSharded + RAM)
            // when Global/Node-Local CPU TP degree evenly divides the 16 n-gram heads.
            if (proposal.strategy == OrchestrationStrategy::TensorParallel &&
                cpu_tp_degree >= 2u && cpu_tp_degree <= 16u && (16u % cpu_tp_degree) == 0u &&
                profile_for_ple.flash_next->ple_heads == 16u &&
                profile_for_ple.flash_next->ple_head_offsets.size() == 16u &&
                profile_for_ple.flash_next->ple_head_vocab_sizes.size() == 16u)
            {
                auto sharded = std::move(proposal);
                sharded.config.ngram_table_policy.storage = ImmutableRowStoragePreference::RAM;
                sharded.config.ngram_table_policy.distribution = ImmutableRowTableDistribution::FixedHeadSharded;
                visit(std::move(sharded));
            }
        };
        const auto publishOverlay = [&](OrchestrationStrategy strategy,
                                        const std::vector<Pool> &domains,
                                        ExecutionRankMembership membership) {
            auto default_config = overlayConfig(request, domains, membership, model.memoryProfile());
            const auto &placement = *default_config.moe_routed_expert_plan;
            if (model.memoryProfile().deepseek_v4 && domains.size() == 1)
            {
                const bool is_cpu_pool = domains.front().front().address.isCPU();
                if (!is_cpu_pool && !supportsGPUIntermediateShardMaintenance(request.moe_rebalance.mode, false)) return;
                resolveModelCollectiveStartupPolicy(default_config, model.memoryProfile());
                // Filter only unsupported optional geometries. Never catch a visitor,
                // PMA or cost-model failure as an ordinary topology rejection.
                const auto tryPublishDSv4TP = [&](OrchestrationConfig candidate_config, ExecutionRankMembership candidate_membership)
                {
                    try
                    {
                        // A server has one request outside its session, see ResolvedRankOrchestration::resolve().
                        // A DeepSeek-V4 drafter replaces the recurrent MTP projection; resolveSpeculation() clears config.mtp.
                        (void)deepseek4::DenseTPAdmission::bind(*candidate_config.moe_routed_expert_plan, model, candidate_config,
                            candidate_config.servesRequests() ? 1 : candidate_config.batch_size,
                            model.drafterPair() ? MTPRuntimeConfig{} : candidate_config.mtp);
                    }
                    catch (const std::invalid_argument &) { return; }
                    publish({strategy, std::move(candidate_membership), std::move(candidate_config)});
                };
                if (is_cpu_pool && request.routed_expert_compute_policy == RoutedExpertComputePolicy::Automatic)
                {
                    auto apportioned_request = request;
                    apportioned_request.routed_expert_compute_policy = RoutedExpertComputePolicy::Apportioned;
                    auto apportioned_config = overlayConfig(apportioned_request, domains, membership, model.memoryProfile());
                    resolveModelCollectiveStartupPolicy(apportioned_config, model.memoryProfile());
                    tryPublishDSv4TP(std::move(default_config), membership);
                    tryPublishDSv4TP(std::move(apportioned_config), std::move(membership));
                    return;
                }
                tryPublishDSv4TP(std::move(default_config), std::move(membership));
                return;
            }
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
                        ? declaration.participants.size() == 1 ||
                              declaration.scope == ExecutionDomainScope::NODE_LOCAL ||
                              declaration.scope == ExecutionDomainScope::GLOBAL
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
        const auto caps = modelCapabilitiesOf(model.memoryProfile().architecture);
        // A backend the model does not implement is never replaced by another
        // one. Naming it in a hard constraint or preference is an error, and
        // excluded observed endpoints fail planning when nothing else remains.
        const auto &options = policy->options();
        const auto names = [&](DeviceType backend) {
            return (options.only_backends && std::ranges::find(*options.only_backends, backend) != options.only_backends->end()) ||
                options.prefer_backend == backend ||
                (options.device_counts && std::ranges::any_of(*options.device_counts,
                    [&](const auto &count) { return count.backend == backend; }));
        };
        for (const auto backend : {DeviceType::CPU, DeviceType::CUDA, DeviceType::ROCm})
            if (!caps.compute.admits(backend) && names(backend))
                throw std::invalid_argument(std::string(caps.unsupported_backend_message));
        std::size_t excluded_endpoints = 0;
        for (const auto &rank : inventory.ranks)
        {
            excluded_endpoints += policy->allows(DeviceType::CPU) && !caps.compute.cpu;
            for (const auto &gpu : rank.gpus)
                excluded_endpoints += policy->allows(gpu.type) && !caps.compute.admits(gpu.type) && rankOwnsGPUDevice(rank, gpu);
        }
        if (excluded_endpoints > 0)
            LOG_INFO("[Planning] " << model.memoryProfile().architecture << ": " << excluded_endpoints
                     << " observed compute endpoint(s) excluded (" << caps.unsupported_backend_message << ")");
        // CUDA cards of a capability this binary cannot serve for the model
        // (endpointPools skips them) are likewise logged, never substituted.
        std::size_t unservable_cuda = 0;
        for (const auto &rank : inventory.ranks)
            for (const auto &gpu : rank.gpus)
                unservable_cuda += gpu.type == DeviceType::CUDA && policy->allows(DeviceType::CUDA) &&
                    caps.compute.cuda && rankOwnsGPUDevice(rank, gpu) &&
                    !caps.admitsCUDACapability(gpu.compute_capability_major, gpu.compute_capability_minor);
        if (unservable_cuda > 0)
            LOG_INFO("[Planning] " << model.memoryProfile().architecture << ": " << unservable_cuda
                     << " observed CUDA endpoint(s) excluded (" << caps.cuda_build_message << ")");
        auto pools = endpointPools(inventory, *policy, caps);
        const auto usesROCm = [](const Pool &pool) {
            return std::ranges::any_of(pool, [](const auto &member) { return member.address.device_type == DeviceType::ROCm; });
        };
        for (const auto &pool : pools)
        {
            if (pool.size() > 1u && (caps.participants != ModelParticipants::Any || (caps.rocm_whole_model_only && usesROCm(pool)))) continue;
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
                if (model.memoryProfile().expert_count > 0 &&
                    model.memoryProfile().architecture != "nemochonk")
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
            const bool cpu_single_moe =
                pool.size() == 1 &&
                pool.front().address.isCPU() &&
                model.memoryProfile().expert_count > 0 &&
                caps.routed_expert_ssd_storage;
            const auto requested_storage_mode = request.moe_expert_storage_policy.mode;
            const auto publishSsdVariants = [&](const OrchestrationConfig &base_config,
                                                const ExecutionRankMembership &base_membership) {
                auto ssd_config = base_config;
                ssd_config.moe_expert_storage_policy.mode = MoERoutedExpertStorageMode::StorageBackedSSD;
                publish({strategy, base_membership, ssd_config});
                constexpr std::size_t kAutoSsdMoEPrefixRamBudgetBytes = 256ULL * 1024ULL * 1024ULL;
                if (!request.prefix_cache.ram_budget_authored &&
                    ssd_config.prefix_cache.enabled &&
                    ssd_config.prefix_cache.ram_budget_bytes > kAutoSsdMoEPrefixRamBudgetBytes)
                {
                    auto trimmed_prefix_ssd = ssd_config;
                    trimmed_prefix_ssd.prefix_cache.ram_budget_bytes = kAutoSsdMoEPrefixRamBudgetBytes;
                    publish({strategy, base_membership, std::move(trimmed_prefix_ssd)});
                }
            };
            if (cpu_single_moe && requested_storage_mode == MoERoutedExpertStorageMode::StorageBackedSSD)
            {
                publishSsdVariants(config, membership);
            }
            else if (cpu_single_moe && requested_storage_mode == MoERoutedExpertStorageMode::Automatic)
            {
                auto ssd_base_config = config;
                auto ssd_base_membership = membership;
                config.moe_expert_storage_policy.mode = MoERoutedExpertStorageMode::Resident;
                publish({strategy, std::move(membership), std::move(config)});
                publishSsdVariants(ssd_base_config, ssd_base_membership);
            }
            else
            {
                publish({strategy, std::move(membership), std::move(config)});
            }
        }
        // Pipelines and overlays combine pools, so a whole-model-only backend leaves the search here.
        if (caps.rocm_whole_model_only) std::erase_if(pools, usesROCm);
        const bool routed_model =
            model.memoryProfile().expert_count > 0 &&
            model.memoryProfile().architecture != "nemochonk";
        // The installed resolver lowers each MoE PP stage into its own typed
        // expert authority. Parent PP remains declarative and owns no overlay.
        // A model without a pipeline-stage graph (capability record) is
        // rejected by validation for every split; never propose one.
        const bool pipelines = policy->allows(OrchestrationStrategy::PipelineParallel) &&
            caps.pipeline_parallel;
        const bool overlays =
            routed_model && caps.participants == ModelParticipants::Any &&
            policy->allows(OrchestrationStrategy::ExpertOverlay);
        if (!pipelines && !overlays)
        {
            rejectUnsupportedExactRequest();
            return;
        }
        if (pipelines)
        {
            const auto& widths=policy->options().pipeline_stage_widths;
            std::vector<std::size_t> stage_counts;
            std::set<DeviceType> pool_backends;
            std::set<int> pool_nodes;
            std::map<std::pair<int, DeviceType>, std::size_t> max_single_node_pool_size;
            for (const auto &pool : pools)
            {
                if (pool.empty()) continue;
                pool_backends.insert(pool.front().address.device_type);
                bool single_node = true;
                for (const auto &ep : pool)
                {
                    pool_nodes.insert(ep.node);
                    if (ep.node != pool.front().node) single_node = false;
                }
                if (single_node)
                {
                    auto &slot = max_single_node_pool_size[{pool.front().node, pool.front().address.device_type}];
                    slot = std::max(slot, pool.size());
                }
            }
            const bool multi_backend_3plus = (pool_backends.size() >= 3u);
            const bool multi_node_3plus = (pool_nodes.size() >= 3u);
            if (widths)
            {
                stage_counts.push_back(widths->size());
            }
            else
            {
                stage_counts.push_back(2u);
                // Track 85 + multi-host scaling:
                // 1) When >= 3 distinct backend families (e.g., CUDA + ROCm + CPU) are
                //    present in the admissible pool set, search 3-stage (and 4-stage when
                //    >= 4 distinct pools exist) heterogeneous pipelines.
                // 2) When >= 3 distinct physical nodes are present (e.g., 3- or 4-node
                //    distributed CPU/GPU clusters), also search N-stage distinct-node
                //    pipelines so automatic planning scales cleanly beyond 2 hosts.
                if (multi_backend_3plus)
                {
                    stage_counts.push_back(3u);
                    if (pools.size() >= 4u)
                        stage_counts.push_back(4u);
                }
                else if (multi_node_3plus)
                {
                    stage_counts.push_back(3u);
                    if (pool_nodes.size() >= 4u)
                        stage_counts.push_back(4u);
                }
            }
            // Main transformer layers are indivisible and every stage owns a
            // positive interval. An impossible constraint emits no replacement.
            for (const std::size_t stage_count : stage_counts)
            {
                if(stage_count>static_cast<std::size_t>(model.mainLayerCount())) continue;
                const bool require_hetero_multi_stage = (!widths && stage_count >= 3u && multi_backend_3plus);
                const bool require_distinct_nodes_multi_stage =
                    (!widths && stage_count >= 3u && !multi_backend_3plus && multi_node_3plus);
                std::vector<Pool> stages;
                const auto emit=[&] {
                    if(!permitsPools(*policy,OrchestrationStrategy::PipelineParallel,stages))return;
                    if (require_hetero_multi_stage)
                    {
                        std::set<DeviceType> used_backends;
                        for (const auto &st : stages) used_backends.insert(st.front().address.device_type);
                        if (used_backends.size() < 3u) return;
                    }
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
                                (domain.scope == ExecutionDomainScope::NODE_LOCAL ||
                                 domain.scope == ExecutionDomainScope::GLOBAL) &&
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
                                    ? (domain.scope == ExecutionDomainScope::NODE_LOCAL ||
                                       domain.scope == ExecutionDomainScope::GLOBAL) &&
                                        domain.participants.size() > 1 &&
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
                    // Emit the cardinal partition plus bounded capacity/heterogeneity-
                    // aware partitions (when observed memory is available). Predictors
                    // remain the final stage's separate model-owned family; manual
                    // Apply ranges never enter this policy.
                    const auto partitions =
                        automaticPipelineLayerPartitions(model, request, stages, inventory);
                    for (const auto &counts : partitions)
                    {
                        auto partition_config = config;
                        int first = 0;
                        for (size_t stage = 0; stage < stages.size(); ++stage)
                        {
                            partition_config.pp_stage_definitions.push_back(
                                {static_cast<int>(stage), partition_config.domain_definitions[stage].name,
                                 first, first + counts[stage] - 1});
                            first += counts[stage];
                        }
                        publish({OrchestrationStrategy::PipelineParallel, membership, std::move(partition_config)});
                    }
                };
                const auto groups=[&](const auto& self,std::size_t stage)->void {
                    if(stage==stage_count){emit();return;}
                    for(const auto& pool:pools)
                    {
                        if(caps.cpu_only_pipeline_parallel && !pool.front().address.isCPU())continue;
                        if(widths && pool.size()!=static_cast<std::size_t>((*widths)[stage]))continue;
                        if (pool.size() > 1u && pool.front().address.isCPU())
                        {
                            // ResolvedRankOrchestration requires multi-rank CPU pipeline stages
                            // to stay within a single physical node (NODE_LOCAL NUMA owners).
                            const int first_node = pool.front().node;
                            if (std::any_of(pool.begin(), pool.end(),
                                    [&](const Endpoint &ep) { return ep.node != first_node; }))
                                continue;
                        }
                        if(std::any_of(stages.begin(),stages.end(),[&](const auto& existing){return overlaps(existing,pool);}))continue;
                        if(require_hetero_multi_stage && stage_count == 3u &&
                           std::any_of(stages.begin(),stages.end(),[&](const auto& existing){
                               return existing.front().address.device_type == pool.front().address.device_type;
                           })) continue;
                        if(require_distinct_nodes_multi_stage)
                        {
                            const int pool_node = pool.front().node;
                            if (!std::all_of(pool.begin(), pool.end(),
                                    [&](const Endpoint &ep) { return ep.node == pool_node; }))
                                continue;
                            if (pools.size() > 16u &&
                                pool.size() != max_single_node_pool_size[{pool_node, pool.front().address.device_type}])
                                continue;
                            if (std::any_of(stages.begin(), stages.end(), [&](const auto &existing) {
                                    return existing.front().node == pool_node;
                                }))
                                continue;
                        }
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
            rejectUnsupportedExactRequest();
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
        const bool has_gpu_pool = std::any_of(pools.begin(), pools.end(), [](const Pool &pool) {
            return !pool.empty() && pool.front().address.isGPU();
        });
        for (const auto &first : pools)
            for (const auto &second : pools)
            {
                if (first.front().address.device_type == DeviceType::CPU)
                {
                    if (has_gpu_pool || !second.front().address.isCPU() || first.size() != 1u) continue;
                    const int continuation_node = first.front().node;
                    Pool remote_second;
                    for (const auto &ep : second)
                        if (ep.node != continuation_node)
                            remote_second.push_back(ep);
                    if (remote_second.empty()) continue;
                    emitOverlay({first, std::move(remote_second)});
                    continue;
                }
                if (overlaps(first, second)) continue;
                const std::vector<Pool> domains{first, second};
                if (!preservesModelShardOwnership(model.memoryProfile(), first, request.mtp,
                        DenseParallelPolicy::TensorParallel, false)) continue;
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
                        !preservesModelShardOwnership(model.memoryProfile(), next, request.mtp,
                            DenseParallelPolicy::TensorParallel, false))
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
        rejectUnsupportedExactRequest();
        if (!emitted && excluded_endpoints > 0)
            throw std::invalid_argument(std::string(caps.unsupported_backend_message));
        if (!emitted && unservable_cuda > 0)
            throw std::invalid_argument(std::string(caps.cuda_build_message));
    }

    namespace
    {
        bool validatePipelineProfiles(int total_layers, std::span<const PlanningPipelineStageProfile> stages)
        {
            if (stages.size() < 2u || total_layers < static_cast<int>(stages.size()))
                throw std::invalid_argument("Pipeline split requires K >= 2 stages and L >= K layers");
            std::int64_t cap_sum = 0;
            for (const auto &s : stages)
            {
                if (s.max_layers <= 0 || !std::isfinite(s.prefill_per_layer_s) || s.prefill_per_layer_s <= 0.0 ||
                    !std::isfinite(s.decode_per_layer_s) || s.decode_per_layer_s <= 0.0 ||
                    !std::isfinite(s.prefill_fixed_s) || s.prefill_fixed_s < 0.0 ||
                    !std::isfinite(s.decode_fixed_s) || s.decode_fixed_s < 0.0)
                    throw std::invalid_argument("Pipeline stage profile requires positive cap/slopes and non-negative fixed terms");
                cap_sum += s.max_layers;
            }
            return cap_sum >= total_layers;
        }
    }

    std::optional<std::vector<int>> planningGreedyDecodePipelineSplit(
        int total_layers, std::span<const PlanningPipelineStageProfile> stages)
    {
        if (!validatePipelineProfiles(total_layers, stages))
            return std::nullopt;
        const std::size_t K = stages.size();
        std::vector<int> counts(K, 1);
        int rem = total_layers - static_cast<int>(K);
        std::vector<std::size_t> order(K);
        for (std::size_t i = 0; i < K; ++i) order[i] = i;
        std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
            return stages[a].decode_per_layer_s < stages[b].decode_per_layer_s;
        });
        for (const std::size_t idx : order)
        {
            if (rem <= 0) break;
            const int add = std::min(rem, stages[idx].max_layers - counts[idx]);
            counts[idx] += add;
            rem -= add;
        }
        if (rem != 0) return std::nullopt;
        return counts;
    }

    std::optional<std::vector<int>> planningRoundedWaterFillingPipelineSplit(
        int total_layers, std::span<const PlanningPipelineStageProfile> stages)
    {
        if (!validatePipelineProfiles(total_layers, stages))
            return std::nullopt;
        const std::size_t K = stages.size();
        double lo = 0.0, hi = 0.0;
        for (const auto &s : stages)
        {
            lo = std::max(lo, s.prefill_per_layer_s + s.prefill_fixed_s);
            hi = std::max(hi, s.prefill_per_layer_s * static_cast<double>(s.max_layers) + s.prefill_fixed_s);
        }
        // Binary search the continuous constrained water-filling peak t*: sum min(U_i, max(1, (t - b_i)/a_i)) == L.
        for (int iter = 0; iter < 80; ++iter)
        {
            const double mid = 0.5 * (lo + hi);
            double sum = 0.0;
            for (const auto &s : stages)
            {
                const double q = (mid - s.prefill_fixed_s) / s.prefill_per_layer_s;
                sum += std::clamp(q, 1.0, static_cast<double>(s.max_layers));
            }
            if (sum >= static_cast<double>(total_layers)) hi = mid;
            else lo = mid;
        }
        const double t_star = hi;
        std::vector<int> counts(K, 1);
        int sum_floor = 0;
        for (std::size_t i = 0; i < K; ++i)
        {
            const double q = std::clamp((t_star - stages[i].prefill_fixed_s) / stages[i].prefill_per_layer_s,
                1.0, static_cast<double>(stages[i].max_layers));
            counts[i] = std::clamp(static_cast<int>(std::floor(q)), 1, stages[i].max_layers);
            sum_floor += counts[i];
        }
        // Distribute remaining layers one by one to whichever stage yields the smallest new prefill time.
        while (sum_floor < total_layers)
        {
            std::size_t best_idx = K;
            double best_next_time = std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < K; ++i)
            {
                if (counts[i] >= stages[i].max_layers) continue;
                const double next_t = stages[i].prefill_per_layer_s * static_cast<double>(counts[i] + 1) +
                                      stages[i].prefill_fixed_s;
                if (next_t < best_next_time)
                {
                    best_next_time = next_t;
                    best_idx = i;
                }
            }
            if (best_idx == K) return std::nullopt;
            ++counts[best_idx];
            ++sum_floor;
        }
        while (sum_floor > total_layers)
        {
            std::size_t best_idx = K;
            double best_cur_time = -1.0;
            for (std::size_t i = 0; i < K; ++i)
            {
                if (counts[i] <= 1) continue;
                const double cur_t = stages[i].prefill_per_layer_s * static_cast<double>(counts[i]) +
                                     stages[i].prefill_fixed_s;
                if (cur_t > best_cur_time)
                {
                    best_cur_time = cur_t;
                    best_idx = i;
                }
            }
            if (best_idx == K) return std::nullopt;
            --counts[best_idx];
            --sum_floor;
        }
        return counts;
    }

    std::optional<PlanningPipelineSplitResult> planningOptimalPipelineSplitDP(
        int total_layers, int prefill_chunks, int generation_tokens, double boundary_seconds,
        std::span<const PlanningPipelineStageProfile> stages)
    {
        if (prefill_chunks < 1 || generation_tokens < 0 || !std::isfinite(boundary_seconds) || boundary_seconds < 0.0)
            throw std::invalid_argument("Pipeline DP requires C >= 1, N >= 0, and finite non-negative boundary time");
        if (!validatePipelineProfiles(total_layers, stages))
            return std::nullopt;

        const std::size_t K = stages.size();
        const int L = total_layers;
        const double N = static_cast<double>(generation_tokens);
        const double C_minus_1 = static_cast<double>(prefill_chunks - 1);

        struct DPNode
        {
            double peak_p = 0.0;
            double add_cost = 0.0;
            int prev_layers = 0;
            int prev_state = -1;
            int assigned = 0;
        };

        // dp[stage][assigned_layers] holds Pareto-undominated (peak_p ascending, add_cost strictly descending) states.
        std::vector<std::vector<std::vector<DPNode>>> dp(K, std::vector<std::vector<DPNode>>(static_cast<std::size_t>(L + 1)));

        // Stage 0 initialization: assign x in [1, min(max_layers[0], L - (K - 1))].
        const int max0 = std::min(stages[0].max_layers, L - static_cast<int>(K - 1u));
        for (int x = 1; x <= max0; ++x)
        {
            const double p = stages[0].prefill_per_layer_s * static_cast<double>(x) + stages[0].prefill_fixed_s;
            const double d = stages[0].decode_per_layer_s * static_cast<double>(x) + stages[0].decode_fixed_s;
            dp[0][static_cast<std::size_t>(x)].push_back({p, p + N * d, 0, -1, x});
        }

        for (std::size_t s = 1; s < K; ++s)
        {
            const int min_prev = static_cast<int>(s);
            const int rem_stages = static_cast<int>(K - 1u - s);
            const int max_total = L - rem_stages;
            for (int l = min_prev + 1; l <= max_total; ++l)
            {
                auto &bucket = dp[s][static_cast<std::size_t>(l)];
                const int max_x = std::min(stages[s].max_layers, l - min_prev);
                for (int x = 1; x <= max_x; ++x)
                {
                    const int prev_l = l - x;
                    const auto &prev_states = dp[s - 1u][static_cast<std::size_t>(prev_l)];
                    if (prev_states.empty()) continue;
                    const double p = stages[s].prefill_per_layer_s * static_cast<double>(x) + stages[s].prefill_fixed_s;
                    const double d = stages[s].decode_per_layer_s * static_cast<double>(x) + stages[s].decode_fixed_s;
                    const double step_add = p + N * d;
                    for (int pi = 0; pi < static_cast<int>(prev_states.size()); ++pi)
                    {
                        const auto &ps = prev_states[static_cast<std::size_t>(pi)];
                        bucket.push_back({std::max(ps.peak_p, p), ps.add_cost + step_add, prev_l, pi, x});
                    }
                }
                if (bucket.size() > 1u)
                {
                    std::sort(bucket.begin(), bucket.end(), [](const DPNode &a, const DPNode &b) {
                        if (a.peak_p != b.peak_p) return a.peak_p < b.peak_p;
                        if (a.add_cost != b.add_cost) return a.add_cost < b.add_cost;
                        return a.assigned > b.assigned;
                    });
                    std::vector<DPNode> pruned;
                    pruned.reserve(bucket.size());
                    double best_add = std::numeric_limits<double>::infinity();
                    for (const auto &node : bucket)
                    {
                        if (node.add_cost < best_add)
                        {
                            best_add = node.add_cost;
                            pruned.push_back(node);
                        }
                    }
                    bucket = std::move(pruned);
                }
            }
        }

        const auto &finals = dp[K - 1u][static_cast<std::size_t>(L)];
        if (finals.empty()) return std::nullopt;

        const double boundary_additive =
            static_cast<double>(K - 1u) * (static_cast<double>(prefill_chunks) + N) * boundary_seconds;
        int best_idx = -1;
        double best_total = std::numeric_limits<double>::infinity();
        double best_bn = 0.0;
        for (int i = 0; i < static_cast<int>(finals.size()); ++i)
        {
            const double bn = finals[static_cast<std::size_t>(i)].peak_p;
            const double total = finals[static_cast<std::size_t>(i)].add_cost + C_minus_1 * bn + boundary_additive;
            if (total < best_total)
            {
                best_total = total;
                best_bn = bn;
                best_idx = i;
            }
        }
        if (best_idx < 0) return std::nullopt;

        std::vector<int> counts(K, 0);
        int cur_l = L;
        int cur_idx = best_idx;
        for (int s = static_cast<int>(K) - 1; s >= 0; --s)
        {
            const auto &node = dp[static_cast<std::size_t>(s)][static_cast<std::size_t>(cur_l)][static_cast<std::size_t>(cur_idx)];
            counts[static_cast<std::size_t>(s)] = node.assigned;
            cur_l = node.prev_layers;
            cur_idx = node.prev_state;
        }
        return PlanningPipelineSplitResult{std::move(counts), best_total, best_bn};
    }
}
