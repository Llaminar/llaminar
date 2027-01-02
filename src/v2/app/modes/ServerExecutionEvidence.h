/**
 * @file ServerExecutionEvidence.h
 * @brief Startup-only observation of the admitted execution topology and policy.
 *
 * Auto planning, saved documents and explicit CLI selection all converge on the
 * runner's frozen plans. Certification observes those plans here; it must not
 * reparse command lines, rediscover hardware, or mistake an expert-only rank's
 * CPU control endpoint for its compute devices. These values never drive
 * execution, allocation, sampling or placement decisions.
 * GPU identity includes the original PCI bridge ancestry and observed mutual
 * peers so selected domain locality can be audited without probing live GPUs.
 */
#pragma once

#include "config/OrchestrationConfig.h"
#include "backends/DevicePCIAddress.h"
#include "execution/moe/MoEExpertOverlayExecutionPlan.h"
#include "execution/mpi_orchestration/RankExecutionPlan.h"
#include "execution/mpi_orchestration/DeviceInventory.h"
#include "models/qwen4exp/Qwen4ExpMemoryGeometry.h"
#include "planning/ModelMemoryProfile.h"
#include "planning/PersistentStateMemoryEstimator.h"
#include "planning/ObservedPeerGrouping.h"
#include "utils/PerfStatsCollector.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <map>
#include <set>
#include <vector>
#include <stdexcept>

namespace llaminar2
{
    /** @brief Which model work a selected physical participant owns. */
    enum class ServerParticipantRole { ExpertOnly, ModelGraph };

    /**
     * @brief Project selected participants, not every discoverable device.
     * @param plan Admitted rank plan in the execution communicator.
     * @param config Runner-owned resolved configuration, including frozen overlay.
     * @param world_size Size of that exact execution communicator.
     * @return Unique local devices and their attention/model-graph ownership.
     * @throws std::invalid_argument For missing or inconsistent topology.
     *
     * Overlay role resolution uses the same pure resolver as runner admission.
     * It performs no inventory exchange or allocation. For ordinary execution,
     * PP stage TP membership takes precedence over the stage's primary device.
     */
    inline std::map<DeviceId, ServerParticipantRole> serverExecutionParticipants(
        const RankExecutionPlan &plan, const OrchestrationConfig &config, int world_size)
    {
        if (world_size <= 0 || plan.rank < 0 || plan.rank >= world_size)
            throw std::invalid_argument("Server execution evidence requires exact rank membership");
        std::map<DeviceId, ServerParticipantRole> result;
        const auto add = [&](DeviceId device, ServerParticipantRole role)
        {
            if (!device.is_valid() || (!device.is_cpu() && !device.is_gpu()))
                throw std::invalid_argument("Server execution evidence has an invalid device");
            auto [entry, inserted] = result.emplace(device, role);
            // A device may own both routed experts and the main model. Never
            // let visiting its expert role erase its attention obligation.
            if (!inserted && role == ServerParticipantRole::ModelGraph) entry->second = role;
        };
        if (config.moe_routed_expert_plan && config.moe_routed_expert_plan->usesExpertOverlayAuthority())
        {
            const auto overlay = resolveMoEExpertOverlayExecutionPlan(config.moe_routed_expert_plan,
                MoEExpertOverlayExecutionPlanResolverOptions{
                    .current_world_rank = plan.rank, .world_size = world_size});
            const auto &local = overlay.currentRankPlan();
            for (const auto device : local.local_devices) add(device, ServerParticipantRole::ExpertOnly);
            for (const auto &domain : overlay.domains)
            {
                if (domain.name != overlay.base_model_domain) continue;
                for (const auto &participant : domain.participants)
                    if (participant.world_rank_known && participant.world_rank == plan.rank)
                        add(participant.address.toLocalDeviceId(), ServerParticipantRole::ModelGraph);
            }
            // Relay ranks truthfully own no model device. Their membership
            // record still makes their terminal evidence mandatory.
            return result;
        }
        if (!plan.local_pp_devices.empty())
        {
            if (!plan.local_pp_stage_tp_info.empty() &&
                plan.local_pp_stage_tp_info.size() != plan.local_pp_devices.size())
                throw std::invalid_argument("Server execution evidence has incomplete PP stage membership");
            for (size_t stage = 0; stage < plan.local_pp_devices.size(); ++stage)
            {
                if (!plan.local_pp_stage_tp_info.empty() && !plan.local_pp_stage_tp_info[stage].devices.empty())
                    for (const auto &device : plan.local_pp_stage_tp_info[stage].devices)
                        add(device.toLocalDeviceId(), ServerParticipantRole::ModelGraph);
                else
                    add(plan.local_pp_devices[stage].toLocalDeviceId(), ServerParticipantRole::ModelGraph);
            }
        }
        else if (!plan.local_tp_devices.empty())
            for (const auto &device : plan.local_tp_devices)
                add(device.toLocalDeviceId(), ServerParticipantRole::ModelGraph);
        else
            add(plan.primary_device.toLocalDeviceId(), ServerParticipantRole::ModelGraph);
        return result;
    }

    /**
     * @brief Encode bounded selected-device evidence for one server rank.
     * @param participants Canonical participant projection above.
     * @param plan Frozen layer and predictor ownership of this rank.
     * @param model Geometry and tensor inventory of the already-loaded GGUF.
     * @return Versioned tags for one startup counter, including empty relays.
     * @throws std::invalid_argument For incomplete model or pipeline geometry.
     *
     * Model execution does not imply full attention: an auto-selected pipeline
     * slice may contain only recurrent layers. Reuse the canonical persistent-
     * state classifier, including tensor-authenticated exceptions to a periodic
     * layer map. This is observation only, not another planner or memory ledger.
     */
    inline PerfStatsCollector::Tags serverExecutionTopologyTags(
        const std::map<DeviceId, ServerParticipantRole> &participants,
        const RankExecutionPlan &plan, const ModelMemoryProfile &model)
    {
        // Flash Next declares main blocks separately from its exported predictor;
        // other Qwen exports include that trailing block in n_layers. Reuse the
        // canonical profile boundary rather than subtracting nextn twice.
        const int main_layers = model.mainLayerCount();
        const int total_layers = model.totalLayerCount();
        if (main_layers <= 0 || total_layers < main_layers)
            throw std::invalid_argument("Server attention evidence requires complete model layer geometry");
        const auto has_attention = [&](int first, int end) {
            if (first < 0 || end < first || end > total_layers)
                throw std::invalid_argument("Server attention evidence has an invalid layer interval");
            for (int layer = first; layer < end; ++layer)
                if (PersistentStateMemoryEstimator::isFullAttentionLayer(model, layer)) return true;
            return false;
        };
        const bool predictor_attention = plan.runtime.mtp.enabled && plan.has_lm_head &&
            has_attention(main_layers, total_layers);
        const size_t stages = plan.local_pp_devices.size();
        if (stages && (plan.local_pp_layer_boundaries.size() != stages + 1 ||
            (!plan.local_pp_stage_tp_info.empty() && plan.local_pp_stage_tp_info.size() != stages)))
            throw std::invalid_argument("Server attention evidence requires complete pipeline ownership");
        // Family obligations are independent: a dense MTP sidecar cannot certify
        // missing sparse-trunk work on the same device.
        enum class AttentionFamily { Flash, Sparse };
        const auto has_family = [&](int first, int end, AttentionFamily family) {
            for (int layer = first; layer < end; ++layer)
            {
                if (!PersistentStateMemoryEstimator::isFullAttentionLayer(model, layer)) continue;
                const auto selected = qwen4exp::memoryGeometry(model) &&
                    qwen4exp::layerKind(model, layer) == Qwen4ExpLayerKind::QSA
                    ? AttentionFamily::Sparse : AttentionFamily::Flash;
                if (selected == family) return true;
            }
            return false;
        };
        std::string devices, attention, flash_attention, sparse_attention;
        for (const auto &[device, role] : participants)
        {
            if (!devices.empty()) devices += ',';
            devices += device.toString();
            if (role == ServerParticipantRole::ModelGraph)
            {
                int first = plan.first_layer;
                int end = plan.last_layer < 0 ? main_layers : plan.last_layer + 1;
                bool owns_predictor = predictor_attention;
                if (stages)
                {
                    // Native TP siblings own the same layer interval. Do not
                    // infer it from the backend, device ordinal or stage name.
                    size_t owner = stages;
                    for (size_t stage = 0; stage < stages; ++stage)
                    {
                        const bool selected = !plan.local_pp_stage_tp_info.empty() &&
                            !plan.local_pp_stage_tp_info[stage].devices.empty()
                            ? std::ranges::any_of(plan.local_pp_stage_tp_info[stage].devices,
                                [&](const auto &address) { return address.toLocalDeviceId() == device; })
                            : plan.local_pp_devices[stage].toLocalDeviceId() == device;
                        if (!selected) continue;
                        if (owner != stages)
                            throw std::invalid_argument("Server attention participant has multiple pipeline owners");
                        owner = stage;
                    }
                    if (owner == stages)
                        throw std::invalid_argument("Server attention participant has no pipeline owner");
                    first = plan.local_pp_layer_boundaries[owner];
                    end = plan.local_pp_layer_boundaries[owner + 1];
                    owns_predictor = predictor_attention && owner + 1 == stages;
                }
                if (end > main_layers || first >= end)
                    throw std::invalid_argument("Server attention evidence has invalid main-model bounds");
                if (!has_attention(first, end) && !owns_predictor) continue;
                if (!attention.empty()) attention += ',';
                attention += device.toString();
                const auto append_family = [&](std::string &list, AttentionFamily family) {
                    if (!has_family(first, end, family) &&
                        !(owns_predictor && has_family(main_layers, total_layers, family))) return;
                    if (!list.empty()) list += ',';
                    list += device.toString();
                };
                append_family(flash_attention, AttentionFamily::Flash);
                append_family(sparse_attention, AttentionFamily::Sparse);
            }
        }
        return {{"schema", "1"}, {"source", "resolved_execution_plan"},
                {"devices", devices}, {"attention_devices", attention},
                {"flash_attention_devices", flash_attention},
                {"sparse_attention_devices", sparse_attention}};
    }

    /**
     * @brief Observe local pipeline domains without flattening their TP membership.
     * @param plan Frozen rank plan used to construct the actual stage runners.
     * @return One startup record per ordered domain, with exclusive layer bounds.
     * @throws std::invalid_argument For missing layers or ambiguous device ownership.
     *
     * Four selected GPUs alone do not prove TP-over-PP: four singleton stages
     * and two two-way TP stages use the same devices. Keep the existing plan's
     * domain boundaries in the evidence instead of reconstructing them from
     * timing, device order, or CLI strings. This projection never drives work.
     */
    inline std::vector<PerfStatsCollector::Tags> serverPipelineDomainTags(
        const RankExecutionPlan &plan)
    {
        const size_t count = plan.local_pp_devices.size();
        if (count == 0) return {};
        if (count < 2 || plan.local_pp_layer_boundaries.size() != count + 1 ||
            (!plan.local_pp_stage_tp_info.empty() && plan.local_pp_stage_tp_info.size() != count))
            throw std::invalid_argument("Server pipeline evidence requires complete domain/layer ownership");
        std::vector<PerfStatsCollector::Tags> records;
        std::set<DeviceId> owners;
        for (size_t index = 0; index < count; ++index)
        {
            const int first = plan.local_pp_layer_boundaries[index];
            const int end = plan.local_pp_layer_boundaries[index + 1];
            if (first < 0 || end <= first)
                throw std::invalid_argument("Server pipeline evidence requires nonempty contiguous layer domains");
            std::vector<GlobalDeviceAddress> devices{plan.local_pp_devices[index]};
            if (!plan.local_pp_stage_tp_info.empty() && !plan.local_pp_stage_tp_info[index].devices.empty())
                devices = plan.local_pp_stage_tp_info[index].devices;
            if (std::find(devices.begin(), devices.end(), plan.local_pp_devices[index]) == devices.end())
                throw std::invalid_argument("Server pipeline primary device is outside its domain");
            std::string labels;
            const auto backend = devices.front().toLocalDeviceId().type;
            for (const auto &address : devices)
            {
                const auto device = address.toLocalDeviceId();
                if (!device.is_valid() || device.type != backend || !owners.insert(device).second)
                    throw std::invalid_argument("Server pipeline domains require distinct homogeneous participants");
                if (!labels.empty()) labels += ',';
                labels += device.toString();
            }
            records.push_back({{"schema", "1"}, {"source", "resolved_execution_plan"},
                {"scope", "rank_local"}, {"stage", std::to_string(index)},
                {"stages", std::to_string(count)}, {"first_layer", std::to_string(first)},
                {"end_layer", std::to_string(end)}, {"devices", labels}});
        }
        return records;
    }

    /**
     * @brief Bind one executing device to its already-observed physical identity.
     * @param device Selected local participant, never an idle discoverable GPU.
     * @param inventory Exact execution-communicator rank inventory.
     * @param numa_node CPU binding from the admitted rank plan.
     * @return Startup-only physical identity, PCI ancestry and original mutual-peer facts.
     * @throws std::invalid_argument For incomplete or ambiguous observed identity.
     *
     * Distinct ranks may see the same GPU under different ordinals. UUIDs keep
     * that visibility from inflating E2E device counts. CPU identity is the
     * bound NUMA endpoint, not a process count or a vendor-specific tier role.
     */
    inline PerfStatsCollector::Tags serverExecutionParticipantTags(
        DeviceId device, const RankInventory &inventory, int numa_node)
    {
        if (inventory.rank < 0 || inventory.node_id < 0 ||
            !device.is_valid() || (!device.is_cpu() && !device.is_gpu()))
            throw std::invalid_argument("Server participant evidence requires physical rank/device identity");
        std::string physical_id, pci_bus_address;
        PerfStatsCollector::Tags gpu_tags;
        if (device.is_cpu())
        {
            if (numa_node < 0 || (inventory.cpu.numa_node >= 0 && inventory.cpu.numa_node != numa_node))
                throw std::invalid_argument("Server CPU participant has inconsistent NUMA ownership");
            physical_id = "numa:" + std::to_string(numa_node);
        }
        else
        {
            const auto matches = [&](const DeviceInfo &gpu) {
                return gpu.type == device.type && gpu.local_device_id == device.ordinal;
            };
            if (std::count_if(inventory.gpus.begin(), inventory.gpus.end(), matches) != 1)
                throw std::invalid_argument("Server GPU participant lacks unique inventory ownership");
            const auto &gpu = *std::find_if(inventory.gpus.begin(), inventory.gpus.end(), matches);
            physical_id = gpu.uuid;
            pci_bus_address = DevicePCIAddress::parse(gpu.pci_bus_address).toString();
            if (physical_id.empty())
                throw std::invalid_argument("Server GPU participant lacks a physical UUID");
            // Preserve nearest-bridge-first order. Missing ancestry is unknown;
            // an endpoint's bus prefix must never be interpreted as a switch.
            std::vector<std::string> ancestry;
            std::set<std::string> unique_bridges;
            for (const auto &bridge : gpu.pcie_upstream_bdfs)
            {
                const auto address = DevicePCIAddress::parse(bridge).toString();
                if (!unique_bridges.insert(address).second || address == pci_bus_address)
                    throw std::invalid_argument("Server GPU participant has contradictory PCI ancestry");
                ancestry.push_back(address);
            }
            const auto &matrix = device.type == DeviceType::CUDA ? inventory.p2p_cuda : inventory.p2p_rocm;
            const int count = device.type == DeviceType::CUDA ? inventory.p2p_cuda_count : inventory.p2p_rocm_count;
            const auto observed_count = std::count_if(inventory.gpus.begin(), inventory.gpus.end(),
                [&](const auto &peer) { return peer.type == device.type; });
            const bool observed = count > 0 && count == observed_count &&
                matrix.size() == static_cast<std::size_t>(count) * static_cast<std::size_t>(count);
            std::set<std::string> mutual;
            if (observed)
            {
                const ObservedPeerGrouping facts(inventory);
                for (const auto &peer : inventory.gpus)
                    if (peer.type == device.type && facts.mutuallyAccessible(
                            device, DeviceId{peer.type, peer.local_device_id}))
                        mutual.insert(peer.uuid);
            }
            gpu_tags = {{"numa_node", std::to_string(gpu.numa_node)}, {"native_isa", gpu.native_isa},
                {"pcie_upstream_bdfs", nlohmann::json(ancestry).dump()},
                {"peer_access_matrix_observed", observed ? "true" : "false"},
                {"mutual_peer_physical_ids", nlohmann::json(mutual).dump()}};
        }
        PerfStatsCollector::Tags tags{{"schema", "1"}, {"source", "resolved_execution_plan"},
                {"identity_source", "communicator_cluster_inventory"},
                {"node_id", std::to_string(inventory.node_id)},
                {"backend", deviceTypeToString(device.type)}, {"physical_id", physical_id},
                {"pci_bus_address", pci_bus_address}};
        tags.insert(gpu_tags.begin(), gpu_tags.end());
        return tags;
    }

    /**
     * @brief Observe exact selected CPU endpoints independently of the GPU primary NUMA.
     * @param device Already-selected execution participant.
     * @param inventory Original communicator-owned physical rank observation.
     * @param plan Original admitted rank plan.
     * @param config Frozen resolved configuration, including overlay domain ownership.
     * @param world_size Original execution communicator size.
     * @return One GPU/ordinary record, or deduplicated original overlay CPU NUMA records.
     * @throws std::invalid_argument For unselected, unresolved or conflicting ownership.
     *
     * This startup-only projection never resolves a physical NUMA from a GPU or
     * guesses CPU zero. Every endpoint still passes the existing inventory guard.
     */
    inline std::vector<PerfStatsCollector::Tags> serverExecutionParticipantRecords(
        DeviceId device, const RankInventory &inventory, const RankExecutionPlan &plan,
        const OrchestrationConfig &config, int world_size)
    {
        const auto selected = serverExecutionParticipants(plan, config, world_size);
        if (inventory.rank != plan.rank || !selected.contains(device))
            throw std::invalid_argument("Server participant observation is not owned by this selected rank");
        if (!device.is_cpu() || !config.moe_routed_expert_plan ||
            !config.moe_routed_expert_plan->usesExpertOverlayAuthority())
            return {serverExecutionParticipantTags(device, inventory, plan.numa_node)};
        const auto overlay = resolveMoEExpertOverlayExecutionPlan(config.moe_routed_expert_plan,
            MoEExpertOverlayExecutionPlanResolverOptions{
                .current_world_rank = plan.rank, .world_size = world_size});
        const auto &local = overlay.currentRankPlan();
        std::set<int> endpoints;
        for (const auto &domain : overlay.domains)
        {
            if (!local.ownsDomain(domain.name)) continue;
            for (const auto &participant : domain.participants)
            {
                if (!participant.world_rank_known || participant.world_rank != plan.rank ||
                    !participant.address.isCPU() || participant.address.toLocalDeviceId() != device)
                    continue;
                if (participant.address.numa_node < 0)
                    throw std::invalid_argument("Server overlay CPU participant lacks resolved NUMA ownership");
                endpoints.insert(participant.address.numa_node);
            }
        }
        if (endpoints.empty())
            throw std::invalid_argument("Server overlay CPU participant lacks its original selected endpoint");
        std::vector<PerfStatsCollector::Tags> records;
        for (const auto numa : endpoints)
            records.push_back(serverExecutionParticipantTags(device, inventory, numa));
        return records;
    }

    /**
     * @brief Bind passive host PID observations to this execution rank.
     * @param namespace_pid Native getpid() value in the inference process namespace.
     * @return Startup tags joined to the last Linux NSpid entry by the observer.
     * @throws std::invalid_argument For a missing or non-process identity.
     *
     * Process start ticks and Docker cgroup ownership come from the host observer.
     * No environment rank, PID ordering, or extra MPI collective is consulted.
     */
    inline PerfStatsCollector::Tags serverProcessIdentityTags(int namespace_pid)
    {
        if (namespace_pid <= 0)
            throw std::invalid_argument("Server process evidence requires a positive native PID");
        return {{"schema", "1"}, {"identity_source", "native_pid_namespace"},
                {"pid", std::to_string(namespace_pid)}};
    }

    /**
     * @brief Observe the authority's admitted service feature policy once.
     * @param plan Runner-owned parsed policy; not mutable device request state.
     * @param config Runner-owned frozen overlay declaration.
     * @return Versioned feature tags; actual execution still needs independent counters.
     */
    inline PerfStatsCollector::Tags serverExecutionPolicyTags(
        const RankExecutionPlan &plan, const OrchestrationConfig &config)
    {
        const auto &runtime = plan.runtime;
        const auto &mtp = runtime.mtp;
        bool llep = false;
        const bool overlay = config.moe_routed_expert_plan &&
            config.moe_routed_expert_plan->usesExpertOverlayAuthority();
        std::set<RoutedExpertComputePolicy> routed_policies;
        if (overlay)
            for (const auto &domain : config.moe_routed_expert_plan->domains)
            {
                llep |= domain.routed_prefill_assignment_policy == RoutedExpertAssignmentPolicy::LeastLoadedResident;
                routed_policies.insert(domain.routed_compute_policy);
            }
        // This is an observation of frozen domains, never a controller input.
        // A heterogeneous policy must not masquerade as one uniform mode.
        const char *routed_compute = routed_policies.empty() ? "none" :
            routed_policies.size() == 1 ? routedExpertComputePolicyToString(*routed_policies.begin()) : "mixed";
        // Observe the same execution families as auto search. A single-domain
        // MoE TP candidate still executes through ExpertOverlay; multi-domain
        // expert placement is not a layer pipeline. No decision consumes this
        // display projection.
        const auto strategy = overlay
            ? (config.moe_routed_expert_plan->routed_tiers.size() > 1 ? "expert-overlay" : "tp")
            : (config.pp_stage_definitions.size() > 1 || plan.local_pp_devices.size() > 1 ||
               plan.prev_rank || plan.next_rank) ? "pp"
            : (plan.local_tp_devices.size() > 1 || plan.global_tp_domain_size > 1) ? "tp" : "single";
        return {{"schema", "1"}, {"source", "resolved_execution_plan"},
                {"execution_strategy", strategy},
                {"prefix_cache", runtime.prefix_cache.enabled ? "true" : "false"},
                {"mtp", mtp.enabled ? "true" : "false"},
                {"mtp_verify_mode", mtpVerifyModeToString(mtp.verify_mode)},
                {"mtp_depth_policy", mtpDepthPolicyModeToString(mtp.depth_policy.mode)},
                {"mtp_min_depth", std::to_string(mtp.depth_policy.min_depth)},
                {"mtp_max_depth", std::to_string(resolveMTPMaximumExecutionDraftDepth(mtp))},
                {"expert_overlay", overlay ? "true" : "false"},
                {"routed_compute", routed_compute},
                {"current_batch_llep", llep ? "true" : "false"},
                {"residency_maintenance", moeRebalanceRuntimeModeToString(runtime.moe_rebalance.mode)}};
    }
}
