/**
 * @file Test__CUDAMoEOverlayTrack66ControllerReplay.cpp
 * @brief Real-CUDA captured-graph differential proof for Track 66 device policy.
 *
 * Executes the production CUDA `AuthorDynamicPolicy` controller kernel inside
 * retained CUDA graphs across 6 consecutive waves on CUDA:0 and certifies strict
 * byte-for-byte (`std::memcmp == 0`) agreement with the CPU oracle
 * `MoEOverlayDevicePlacementPolicyReference` across:
 *  - Q8 fixed-point EWMA (`3:1`) demand history,
 *  - Decaying `128 B/layer` 2-hit admission filter (`seen >>= 1` every 4 waves),
 *  - `1.25x` (`1250 per mille`) cross-tier score margin (`0` layer-wide floor),
 *  - Immediate `DynamicPrefill` priming (`prefill_prime_max_cycles_per_layer = 8`),
 *  - 16-cycle shared wave budget and calibrated `H = 256` payoff horizon.
 */

#include "backends/BackendManager.h"
#include "execution/moe/DeviceMoERebalancePolicyShared.h"
#include "execution/moe/MoEOverlayDeviceControllerFabricABI.h"
#include "execution/moe/MoEOverlayDeviceControllerKernels.h"
#include "execution/moe/MoEOverlayDeviceControllerTopology.h"
#include "execution/moe/MoEOverlayDevicePlacementPolicy.h"
#include "execution/moe/MoEOverlayDynamicPolicyWorkspaceOwner.h"
#include "execution/moe/MoEOverlayNodeLocalDeviceControllerFabric.h"
#include "kernels/IMoEKernel.h"
#include "kernels/KernelFactory.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <thread>
#include <vector>

namespace llaminar2::test
{
    namespace
    {
        bool hasCUDADevice()
        {
            int count = 0;
            return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
        }

        template <typename T>
        T *atByteOffset(std::byte *base, std::uint64_t offset) noexcept
        {
            return reinterpret_cast<T *>(base + static_cast<std::size_t>(offset));
        }

        /** Wait on one exact event without calling cudaStreamSynchronize. */
        bool waitEventBounded(cudaEvent_t event)
        {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (std::chrono::steady_clock::now() < deadline)
            {
                const cudaError_t status = cudaEventQuery(event);
                if (status == cudaSuccess)
                    return true;
                if (status != cudaErrorNotReady)
                    return false;
                std::this_thread::yield();
            }
            return false;
        }

        /** Build a minimal 2-tier (priority 0 vs priority 17) controller topology. */
        MoEOverlayDeviceControllerTopology makeTwoTierTopology()
        {
            MoERoutedExpertPlacementPlan plan;
            plan.enabled = true;
            plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
            plan.continuation_domain = "cuda_hot";
            plan.continuation_domain_spec.domain = "cuda_hot";
            plan.continuation_domain_spec.logical_root_participant = 0;
            plan.shared_expert_domain = "cuda_hot";
            plan.residency_policy =
                RoutedExpertResidencyPolicy::RoutedTierRebalanced;
            plan.authority_execution =
                MoEOverlayAuthorityExecutionKind::DeviceResident;

            RoutedExpertDomain hot;
            hot.name = "cuda_hot";
            hot.scope = ExecutionDomainScope::SINGLE;
            hot.backend = CollectiveBackendType::AUTO;
            hot.owner_rank = 0;
            hot.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
            hot.participants = {GlobalDeviceAddress::cuda(0)};

            RoutedExpertDomain cold;
            cold.name = "cuda_cold";
            cold.scope = ExecutionDomainScope::SINGLE;
            cold.backend = CollectiveBackendType::AUTO;
            cold.owner_rank = 0;
            cold.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
            cold.participants = {GlobalDeviceAddress::cuda(1)};

            plan.domains = {hot, cold};
            plan.routed_tiers = {
                {.name = "hot", .domain = "cuda_hot", .priority = 0},
                {.name = "cold", .domain = "cuda_cold", .priority = 17, .fallback = true},
            };
            std::vector<int> initial_tiers(512u, 1);
            std::fill_n(initial_tiers.begin(), 192u, 0);
            plan.placements = {
                {.layer = 0, .routed_expert_tier = initial_tiers},
                {.layer = 1, .routed_expert_tier = initial_tiers},
            };
            const std::array<int, 1> node_ids{0};
            return resolveMoEOverlayDeviceControllerTopology(
                plan,
                MoEExpertOwnerMap::build(plan),
                {.world_rank_node_ids = node_ids});
        }
        void runCapturedCUDATrack66ReplayForLayers(std::uint32_t kLayers)
        {
        if (!hasCUDADevice())
            GTEST_SKIP() << "No CUDA device available";

        ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
        const DeviceId cuda0 = DeviceId::cuda(0);
        auto *backend = getBackendFor(cuda0);
        ASSERT_NE(backend, nullptr);
        auto kernel = llaminar::v2::kernels::KernelFactory::createMoEKernel(
            cuda0);
        ASSERT_NE(kernel, nullptr);

        cudaStream_t cuda_stream = nullptr;
        ASSERT_EQ(
            cudaStreamCreateWithFlags(&cuda_stream, cudaStreamNonBlocking),
            cudaSuccess);
        struct StreamGuard
        {
            cudaStream_t s = nullptr;
            ~StreamGuard()
            {
                if (s)
                    (void)cudaStreamDestroy(s);
            }
        } stream_guard{cuda_stream};
        ASSERT_NE(cuda_stream, nullptr);

        cudaEvent_t done_event = nullptr;
        ASSERT_EQ(
            cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming),
            cudaSuccess);
        struct EventGuard
        {
            cudaEvent_t ev = nullptr;
            ~EventGuard()
            {
                if (ev)
                    (void)cudaEventDestroy(ev);
            }
        } event_guard{done_event};

        constexpr std::uint32_t kExperts = 512u;
        constexpr std::uint32_t kHot = 192u;
        constexpr std::uint32_t kTopK = 10u;
        constexpr std::uint32_t kMaxCycles = 16u;
        constexpr std::uint32_t kDecodeCyclesPerLayer = 4u;
        constexpr std::uint32_t kPrefillCyclesPerLayer = 8u;
        constexpr std::uint32_t kMaxCommands = 32u;
        constexpr std::uint32_t kCommandCapacity = 64u;
        constexpr std::uint64_t kPayloadBytes = 3u * 1024u * 1024u;
        constexpr std::uint64_t kGpuNs = 8'000u;
        constexpr std::uint64_t kCpuNs = 90'000u;
        constexpr std::uint64_t kMigNs = 150'000u;

        const auto topology = makeTwoTierTopology();
        const auto layout = MoEOverlayNodeLocalDeviceControllerFabric::planLayout(
            topology,
            kLayers,
            kExperts,
            kCommandCapacity,
            hostPageBytes(),
            std::vector<std::uint64_t>(kLayers, kPayloadBytes),
            /*minimum_window_activations=*/1u,
            kMaxCycles,
            moe_rebalance_policy::kDefaultDynamicImbalanceThresholdPerMille,
            /*dynamic_minimum_improvement_per_mille=*/0u,
            kDecodeCyclesPerLayer,
            kMaxCommands,
            kTopK,
            /*first_model_layer=*/0);
        ASSERT_TRUE(layout.valid());
        ASSERT_EQ(layout.header.admission_filter_bytes, kLayers * 128u);

        // Allocate mapped host-visible fabric pages and a device policy result.
        void *host_raw = nullptr;
        ASSERT_EQ(
            cudaHostAlloc(&host_raw, layout.mapping_bytes, cudaHostAllocMapped),
            cudaSuccess);
        struct MappedGuard
        {
            void *ptr = nullptr;
            ~MappedGuard()
            {
                if (ptr)
                    (void)cudaFreeHost(ptr);
            }
        } mapped_guard{host_raw};
        std::memset(host_raw, 0, layout.mapping_bytes);

        void *dev_raw = nullptr;
        ASSERT_EQ(cudaHostGetDevicePointer(&dev_raw, host_raw, 0), cudaSuccess);
        auto *const host_base = static_cast<std::byte *>(host_raw);
        auto *const dev_base = static_cast<std::byte *>(dev_raw);

        void *result_host_raw = nullptr;
        ASSERT_EQ(
            cudaHostAlloc(
                &result_host_raw,
                sizeof(MoEOverlayDeviceControllerPolicyResult),
                cudaHostAllocMapped),
            cudaSuccess);
        MappedGuard result_guard{result_host_raw};
        void *result_dev_raw = nullptr;
        ASSERT_EQ(
            cudaHostGetDevicePointer(&result_dev_raw, result_host_raw, 0),
            cudaSuccess);
        auto *const host_result =
            static_cast<MoEOverlayDeviceControllerPolicyResult *>(
                result_host_raw);
        auto *const dev_result =
            static_cast<MoEOverlayDeviceControllerPolicyResult *>(
                result_dev_raw);

        // Admit persistent workspace via PhysicalMemoryAuthority on CUDA:0.
        const MoEOverlayDynamicPolicyShape shape{
            .participants = layout.header.participant_count,
            .targets = layout.header.logical_target_count,
            .tiers = layout.header.tier_count,
            .experts = kExperts,
            .layers = layout.header.num_layers,
        };
        const auto ws_bytes =
            MoEOverlayDynamicPolicyWorkspaceOwner::allocationBytes(shape);
        PhysicalMemoryPlanBuilder budget;
        budget.add(
            {0,
             cuda0,
             backend->deviceMemoryTotal(0),
             backend->deviceMemoryFree(0)},
            PhysicalMemoryOwner::ExecutionWorkspace,
            ws_bytes);
        auto pma = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(
                budget.build()),
            0);
        MoEOverlayDynamicPolicyWorkspaceOwner workspace(
            pma, cuda0, shape, static_cast<void *>(cuda_stream));

        // Populate immutable mapped fabric headers & group metadata.
        *atByteOffset<MoEOverlayDeviceControllerFabricLayoutHeader>(
            host_base, layout.leader_owned_begin) = layout.header;
        auto *const participants =
            atByteOffset<MoEOverlayDeviceControllerParticipantMetadata>(
                host_base, layout.header.participant_metadata_offset);
        for (const auto &p : topology.participants)
        {
            const auto *grp = topology.groupForParticipant(p.participant_id);
            ASSERT_NE(grp, nullptr);
            std::uint32_t flags = 0u;
            if (p.participant_id == topology.leader_participant_id)
                flags |= static_cast<std::uint32_t>(
                    MoEOverlayDeviceControllerParticipantFlags::AuthorityLeader);
            if (p.participant_id == grp->root_participant_id)
                flags |= static_cast<std::uint32_t>(
                    MoEOverlayDeviceControllerParticipantFlags::GroupRoot);
            participants[p.participant_id] = {
                .participant_id = static_cast<std::uint32_t>(p.participant_id),
                .group_id = static_cast<std::uint32_t>(grp->group_id),
                .tier_index = p.tier_idx,
                .tier_priority = grp->tier_priority,
                .world_rank = 0,
                .device_type = static_cast<std::uint32_t>(DeviceType::CUDA),
                .device_ordinal = p.device.ordinal,
                .domain_participant_index =
                    static_cast<std::uint32_t>(p.domain_participant_index),
                .flags = flags,
            };
        }
        auto *const logical_targets =
            atByteOffset<MoEOverlayDeviceControllerLogicalTargetMetadata>(
                host_base, layout.header.logical_target_metadata_offset);
        std::copy(
            layout.logical_targets.begin(),
            layout.logical_targets.end(),
            logical_targets);
        auto *const groups =
            atByteOffset<MoEOverlayDeviceControllerFabricGroupLayout>(
                host_base, layout.header.group_layout_offset);
        for (std::size_t g = 0u; g < layout.groups.size(); ++g)
        {
            groups[g] = layout.groups[g];
            auto *const roster = atByteOffset<std::uint32_t>(
                host_base, layout.groups[g].participant_ids_offset);
            for (std::size_t m = 0u;
                 m < topology.groups[g].participant_ids.size();
                 ++m)
            {
                roster[m] = static_cast<std::uint32_t>(
                    topology.groups[g].participant_ids[m]);
            }
            auto *const grp_rec =
                atByteOffset<MoEOverlayDeviceControllerGroupRecord>(
                    host_base, layout.groups[g].group_record_offset);
            *grp_rec = MoEOverlayDeviceControllerGroupRecord{};
            grp_rec->group_id = static_cast<std::uint32_t>(g);
            grp_rec->topology_fingerprint = layout.header.topology_fingerprint;
            grp_rec->root_participant_id = layout.groups[g].root_participant_id;
            auto *const tr_rec =
                atByteOffset<MoEOverlayDeviceControllerTransportRecord>(
                    host_base, layout.groups[g].transport_record_offset);
            *tr_rec = MoEOverlayDeviceControllerTransportRecord{};
            tr_rec->group_id = static_cast<std::uint32_t>(g);
            tr_rec->topology_fingerprint = layout.header.topology_fingerprint;
            auto *const p_recs =
                atByteOffset<MoEOverlayDeviceControllerParticipantRecord>(
                    host_base, layout.groups[g].participant_records_offset);
            for (std::uint32_t m = 0u; m < layout.groups[g].participant_count; ++m)
            {
                p_recs[m] = MoEOverlayDeviceControllerParticipantRecord{};
                p_recs[m].participant_id = static_cast<std::uint32_t>(
                    topology.groups[g].participant_ids[m]);
                p_recs[m].group_id = static_cast<std::uint32_t>(g);
                p_recs[m].topology_fingerprint =
                    layout.header.topology_fingerprint;
            }
        }

        auto *const controller =
            atByteOffset<MoEOverlayDeviceControllerSharedHeader>(
                host_base, layout.header.controller_header_offset);
        *controller = MoEOverlayDeviceControllerSharedHeader{};
        controller->topology_fingerprint = layout.header.topology_fingerprint;
        controller->group_count = layout.header.group_count;
        controller->leader_group_id = 0u;
        controller->leader_participant_id = 0u;
        controller->current_durable_epoch = 1u;
        controller->admission_epoch = 1u;

        auto *const cmd_hdr =
            atByteOffset<MoEOverlayDeviceControllerCommandHeader>(
                host_base, layout.header.command_header_offset);
        *cmd_hdr = MoEOverlayDeviceControllerCommandHeader{};
        cmd_hdr->topology_fingerprint = layout.header.topology_fingerprint;

        auto *const payload_bytes = atByteOffset<std::uint64_t>(
            host_base, layout.header.payload_bytes_per_layer_offset);
        std::fill_n(payload_bytes, kLayers, kPayloadBytes);

        auto *const last_moved = atByteOffset<std::uint64_t>(
            host_base, layout.header.economy_last_moved_offset);
        std::fill_n(
            last_moved,
            kLayers * kExperts,
            kMoEOverlayDeviceControllerNeverMovedGeneration);

        auto *const service_costs = atByteOffset<std::uint64_t>(
            host_base, layout.header.economy_service_cost_offset);
        for (std::uint32_t t = 0u; t < 2u; ++t)
        {
            for (std::uint32_t l = 0u; l < kLayers; ++l)
            {
                for (std::uint32_t p = 0u;
                     p < kMoEOverlayDeviceControllerEconomyServicePhaseCount;
                     ++p)
                {
                    service_costs
                        [(t * kLayers + l) *
                             kMoEOverlayDeviceControllerEconomyServicePhaseCount +
                         p] = (t == 0u ? kGpuNs : kCpuNs);
                }
            }
        }
        auto *const mig_costs =
            atByteOffset<MoEOverlayDeviceControllerMigrationCost>(
                host_base, layout.header.economy_migration_cost_offset);
        for (std::uint32_t l = 0u; l < kLayers; ++l)
        {
            mig_costs[(0u * 2u + 1u) * kLayers + l] = {kMigNs, 0u};
            mig_costs[(1u * 2u + 0u) * kLayers + l] = {kMigNs, 0u};
        }

        auto *const economy_hdr =
            atByteOffset<MoEOverlayDeviceControllerEconomyHeader>(
                host_base, layout.header.economy_header_offset);
        *economy_hdr = MoEOverlayDeviceControllerEconomyHeader{};
        economy_hdr->tier_count = 2u;
        economy_hdr->logical_target_count = 2u;
        economy_hdr->layer_count = kLayers;
        economy_hdr->active_source_bits = 7u;
        economy_hdr->topology_fingerprint = layout.header.topology_fingerprint;
        economy_hdr->service_identity_fingerprint = 0x1111u;
        economy_hdr->migration_identity_fingerprint = 0x2222u;
        economy_hdr->publication_generation = 1u;
        economy_hdr->historical_window_weight = 3u;
        economy_hdr->current_window_weight = 1u;
        economy_hdr->minimum_residency_generations = 2u;
        economy_hdr->payoff_horizon_tokens = 256u;
        economy_hdr->minimum_net_benefit_ns = 0u;
        economy_hdr->admission_min_hits = 2u;
        economy_hdr->admission_min_seen = 2u;
        economy_hdr->admission_decay_wave_period = 4u;
        economy_hdr->score_margin_permille = 1250u;
        economy_hdr->prefill_prime_max_cycles_per_layer = kPrefillCyclesPerLayer;
        economy_hdr->policy_flags = 0u;
        economy_hdr->state = static_cast<std::uint32_t>(
            MoEOverlayDeviceControllerEconomyState::Ready);

        // Build leader device binding referencing GPU aliases of the mapped fabric.
        MoEOverlayDeviceControllerDeviceBinding binding{
            .mapped_base = dev_base,
            .mapped_bytes = layout.mapping_bytes,
            .layout = atByteOffset<MoEOverlayDeviceControllerFabricLayoutHeader>(
                dev_base, layout.leader_owned_begin),
            .participants =
                atByteOffset<MoEOverlayDeviceControllerParticipantMetadata>(
                    dev_base, layout.header.participant_metadata_offset),
            .groups = atByteOffset<MoEOverlayDeviceControllerFabricGroupLayout>(
                dev_base, layout.header.group_layout_offset),
            .logical_targets =
                atByteOffset<MoEOverlayDeviceControllerLogicalTargetMetadata>(
                    dev_base, layout.header.logical_target_metadata_offset),
            .controller = atByteOffset<MoEOverlayDeviceControllerSharedHeader>(
                dev_base, layout.header.controller_header_offset),
            .inference_epoch_record =
                atByteOffset<MoEOverlayDeviceControllerInferenceEpochRecord>(
                    dev_base, layout.header.inference_epoch_record_offset),
            .command = atByteOffset<MoEOverlayDeviceControllerCommandHeader>(
                dev_base, layout.header.command_header_offset),
            .command_entries = atByteOffset<MoEOverlayDeviceMovementCommand>(
                dev_base, layout.header.command_entries_offset),
            .payload_bytes_per_layer = atByteOffset<std::uint64_t>(
                dev_base, layout.header.payload_bytes_per_layer_offset),
            .initial_route_targets = atByteOffset<MoEOverlayRouteTarget>(
                dev_base, layout.header.initial_route_targets_offset),
            .demand_history = atByteOffset<std::uint64_t>(
                dev_base, layout.header.demand_history_offset),
            .economy = atByteOffset<MoEOverlayDeviceControllerEconomyHeader>(
                dev_base, layout.header.economy_header_offset),
            .economy_service_costs = atByteOffset<std::uint64_t>(
                dev_base, layout.header.economy_service_cost_offset),
            .economy_migration_costs =
                atByteOffset<MoEOverlayDeviceControllerMigrationCost>(
                    dev_base, layout.header.economy_migration_cost_offset),
            .economy_last_moved = atByteOffset<std::uint64_t>(
                dev_base, layout.header.economy_last_moved_offset),
            .admission_filter = atByteOffset<std::uint8_t>(
                dev_base, layout.header.admission_filter_offset),
            .admission_wave_counters = atByteOffset<std::uint32_t>(
                dev_base, layout.header.admission_wave_counters_offset),
            .local_group = atByteOffset<MoEOverlayDeviceControllerGroupRecord>(
                dev_base, layout.groups[0].group_record_offset),
            .local_transport =
                atByteOffset<MoEOverlayDeviceControllerTransportRecord>(
                    dev_base, layout.groups[0].transport_record_offset),
            .group_participant_records =
                atByteOffset<MoEOverlayDeviceControllerParticipantRecord>(
                    dev_base, layout.groups[0].participant_records_offset),
            .local_participant_record =
                atByteOffset<MoEOverlayDeviceControllerParticipantRecord>(
                    dev_base, layout.groups[0].participant_records_offset),
            .group_collected_state = atByteOffset<std::uint64_t>(
                dev_base, layout.groups[0].collected_state_offset),
            .participant_collected_state = atByteOffset<std::uint64_t>(
                dev_base, layout.groups[0].collected_state_offset),
            .topology_fingerprint = layout.header.topology_fingerprint,
            .participant_id = 0u,
            .group_id = 0u,
            .role_flags = static_cast<std::uint32_t>(
                              MoEOverlayDeviceControllerParticipantFlags::
                                  AuthorityLeader) |
                static_cast<std::uint32_t>(
                    MoEOverlayDeviceControllerParticipantFlags::GroupRoot),
        };
        ASSERT_TRUE(binding.valid());

        // Capture Decode and Prefill AuthorDynamicPolicy graphs once (no recapture).
        const auto capture_phase_graph = [&](MoEOverlayDeviceDemandPhase phase)
        {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            EXPECT_EQ(
                cudaStreamBeginCapture(cuda_stream, cudaStreamCaptureModeRelaxed),
                cudaSuccess);
            MoEKernelLaunchContext ctx{};
            ctx.stream = static_cast<void *>(cuda_stream);
            const bool launched = kernel->runMoEOverlayDeviceControllerAction(
                ctx,
                {
                    .binding = binding,
                    .action =
                        MoEOverlayDeviceControllerAction::AuthorDynamicPolicy,
                    .transaction_kind =
                        MoEOverlayDeviceControllerTransactionKind::
                            DynamicPlacement,
                    .demand_phase = phase,
                    .policy_result = dev_result,
                    .policy_workspace = workspace.binding(),
                });
            EXPECT_TRUE(launched);
            EXPECT_EQ(cudaStreamEndCapture(cuda_stream, &graph), cudaSuccess);
            EXPECT_EQ(
                cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0),
                cudaSuccess);
            EXPECT_EQ(cudaGraphDestroy(graph), cudaSuccess);
            return exec;
        };

        cudaGraphExec_t decode_exec =
            capture_phase_graph(MoEOverlayDeviceDemandPhase::Decode);
        cudaGraphExec_t prefill_exec =
            capture_phase_graph(MoEOverlayDeviceDemandPhase::Prefill);
        struct GraphGuard
        {
            cudaGraphExec_t a = nullptr;
            cudaGraphExec_t b = nullptr;
            ~GraphGuard()
            {
                if (a)
                    (void)cudaGraphExecDestroy(a);
                if (b)
                    (void)cudaGraphExecDestroy(b);
            }
        } graph_guard{decode_exec, prefill_exec};
        ASSERT_NE(decode_exec, nullptr);
        ASSERT_NE(prefill_exec, nullptr);

        // Mirror state for the CPU oracle.
        const std::size_t plane = static_cast<std::size_t>(kLayers) * kExperts;
        std::vector<std::int32_t> owners(plane, 1);
        for (std::uint32_t l = 0u; l < kLayers; ++l)
            for (std::uint32_t e = 0u; e < kHot; ++e)
                owners[static_cast<std::size_t>(l) * kExperts + e] = 0;

        MoEOverlayDevicePlacementEconomyInput cpu_economy;
        cpu_economy.tier_count = 2u;
        cpu_economy.routed_experts_per_token = kTopK;
        cpu_economy.phase_expert_demand.assign(
            kMoEOverlayDeviceControllerDemandPhaseCount * plane, 0u);
        cpu_economy.service_costs.assign(
            service_costs,
            service_costs +
                2u * kLayers * kMoEOverlayDeviceControllerEconomyServicePhaseCount);
        cpu_economy.migration_costs.assign(mig_costs, mig_costs + 4u * kLayers);
        cpu_economy.last_moved_generation.assign(
            plane, kMoEOverlayDeviceControllerNeverMovedGeneration);
        cpu_economy.minimum_residency_generations = 2u;
        cpu_economy.payoff_horizon_tokens = 256u;
        cpu_economy.minimum_net_benefit_ns = 0u;
        cpu_economy.historical_window_weight = 3u;
        cpu_economy.current_window_weight = 1u;
        cpu_economy.admission_min_hits = 2u;
        cpu_economy.admission_min_seen = 2u;
        cpu_economy.admission_decay_wave_period = 4u;
        cpu_economy.score_margin_permille = 1250u;
        cpu_economy.prefill_prime_max_cycles_per_layer = kPrefillCyclesPerLayer;

        std::uint64_t current_epoch = 1u;
        std::uint32_t layer_cursor = 0u;
        auto *const host_demand_history = atByteOffset<std::uint64_t>(
            host_base, layout.header.demand_history_offset);
        auto *const host_admission_filter = atByteOffset<std::uint8_t>(
            host_base, layout.header.admission_filter_offset);
        auto *const host_wave_counters = atByteOffset<std::uint32_t>(
            host_base, layout.header.admission_wave_counters_offset);
        auto *const host_commands = atByteOffset<MoEOverlayDeviceMovementCommand>(
            host_base, layout.header.command_entries_offset);
        auto *const g0_state = atByteOffset<std::uint64_t>(
            host_base, layout.groups[0].collected_state_offset);
        auto *const g1_state = atByteOffset<std::uint64_t>(
            host_base, layout.groups[1].collected_state_offset);

        const auto run_and_certify_wave =
            [&](std::uint64_t tx,
                MoEOverlayDeviceDemandPhase phase,
                const std::vector<std::uint64_t> &phase_deltas)
                -> MoEOverlayDevicePlacementPolicyPlan
        {
            // Populate GPU mapped collected snapshots for both groups.
            std::fill_n(
                g0_state,
                static_cast<std::size_t>(layout.groups[0].collected_state_words),
                0u);
            std::fill_n(
                g1_state,
                static_cast<std::size_t>(layout.groups[1].collected_state_words),
                0u);
            for (std::uint32_t l = 0u; l < kLayers; ++l)
            {
                for (std::uint32_t e = 0u; e < kExperts; ++e)
                {
                    const std::size_t idx =
                        static_cast<std::size_t>(l) * kExperts + e;
                    const bool owner0 = owners[idx] == 0;
                    // Publisher (group 0, participant 0) owns all 3 phase planes:
                    // plane 0 carries both residency flags + decode delta,
                    // planes 1..2 carry prefill & verifier deltas.
                    g0_state[idx] = moe_rebalance_policy::packCollectedState(
                        phase_deltas[idx], 0u, owner0, false, owner0);
                    g0_state[plane + idx] =
                        moe_rebalance_policy::packCollectedState(
                            phase_deltas[plane + idx], 0u, false, false, false);
                    g0_state[2u * plane + idx] =
                        moe_rebalance_policy::packCollectedState(
                            phase_deltas[2u * plane + idx],
                            0u,
                            false,
                            false,
                            false);
                    g1_state[idx] = moe_rebalance_policy::packCollectedState(
                        0u, 0u, !owner0, false, !owner0);
                }
            }

            // Prepare controller transaction state & group snapshot receipts.
            controller->transaction_id = tx;
            controller->transaction_kind = static_cast<std::uint32_t>(
                MoEOverlayDeviceControllerTransactionKind::DynamicPlacement);
            controller->transaction_demand_phase =
                static_cast<std::uint32_t>(phase);
            controller->base_epoch = current_epoch;
            controller->candidate_epoch = current_epoch + 1u;
            controller->placement_layer_cursor = layer_cursor;
            controller->state = static_cast<std::uint32_t>(
                MoEOverlayDeviceControllerState::CollectingSnapshots);
            for (std::size_t g = 0u; g < layout.groups.size(); ++g)
            {
                auto *const rec =
                    atByteOffset<MoEOverlayDeviceControllerGroupRecord>(
                        host_base, layout.groups[g].group_record_offset);
                rec->snapshot_transaction = tx;
            }
            *host_result = MoEOverlayDeviceControllerPolicyResult{};

            // Launch retained CUDA graph and wait via event polling.
            EXPECT_EQ(
                cudaGraphLaunch(
                    phase == MoEOverlayDeviceDemandPhase::Prefill ? prefill_exec
                                                                  : decode_exec,
                    cuda_stream),
                cudaSuccess);
            EXPECT_EQ(cudaEventRecord(done_event, cuda_stream), cudaSuccess);
            EXPECT_TRUE(waitEventBounded(done_event));

            // Run CPU oracle on the identical pre-wave state.
            cpu_economy.transaction_generation = tx;
            const auto selected_demand =
                MoEOverlayDevicePlacementPolicyReference::
                    advancePhaseDemandHistory(
                        cpu_economy, kLayers, kExperts, phase_deltas);
            MoEOverlayDevicePlacementPolicyInput oracle_in;
            oracle_in.num_layers = kLayers;
            oracle_in.num_experts = kExperts;
            oracle_in.targets = {
                {0u, 0, 0, MoEOverlayRouteTarget::whole(0)},
                {1u, 17, 1, MoEOverlayRouteTarget::whole(1)},
            };
            oracle_in.collected_state.assign(2u * plane, 0u);
            for (std::size_t idx = 0u; idx < plane; ++idx)
            {
                const auto owner = static_cast<std::size_t>(owners[idx]);
                oracle_in.collected_state[owner * plane + idx] =
                    moe_rebalance_policy::packCollectedState(
                        selected_demand[idx], 0u, true, false, true);
            }
            oracle_in.selected_demand = selected_demand;
            oracle_in.payload_bytes_per_layer.assign(kLayers, kPayloadBytes);
            oracle_in.base_epoch = current_epoch;
            oracle_in.layer_start_cursor = layer_cursor;
            oracle_in.minimum_window_activations = 1u;
            oracle_in.maximum_cycles_per_wave = kMaxCycles;
            oracle_in.dynamic_minimum_improvement_per_mille = 0u;
            oracle_in.dynamic_maximum_cycles_per_layer = kDecodeCyclesPerLayer;
            oracle_in.dynamic_maximum_commands_per_wave = kMaxCommands;
            oracle_in.command_capacity = kCommandCapacity;
            oracle_in.demand_phase = phase;
            oracle_in.economy = cpu_economy;

            const auto expected =
                MoEOverlayDevicePlacementPolicyReference::planDynamic(oracle_in);

            // Certify STRICT bit-for-bit agreement on every output & persistent state!
            EXPECT_TRUE(host_result->valid()) << "wave=" << tx;
            EXPECT_EQ(host_result->command_count, expected.commands.size())
                << "wave=" << tx;
            EXPECT_EQ(host_result->accepted_cycles, expected.evidence.accepted_cycles)
                << "wave=" << tx;
            EXPECT_EQ(host_result->promotions, expected.evidence.promotions)
                << "wave=" << tx;
            EXPECT_EQ(host_result->demotions, expected.evidence.demotions)
                << "wave=" << tx;
            EXPECT_EQ(
                host_result->improvement_floor_rejected_cycles,
                expected.evidence.improvement_floor_rejected_cycles)
                << "wave=" << tx;
            EXPECT_EQ(
                host_result->payoff_rejected_cycles,
                expected.evidence.payoff_rejected_cycles)
                << "wave=" << tx;
            EXPECT_EQ(
                host_result->projected_service_gain_ns,
                expected.evidence.projected_service_gain_ns)
                << "wave=" << tx;
            EXPECT_EQ(
                host_result->projected_net_benefit_ns,
                expected.evidence.projected_net_benefit_ns)
                << "wave=" << tx;
            EXPECT_EQ(host_result->layer_scan_next, expected.evidence.layer_scan_next)
                << "wave=" << tx;
            for (std::size_t i = 0u; i < expected.commands.size(); ++i)
            {
                EXPECT_EQ(
                    std::memcmp(
                        &host_commands[i],
                        &expected.commands[i],
                        sizeof(MoEOverlayDeviceMovementCommand)),
                    0)
                    << "wave=" << tx << " command=" << i;
            }
            EXPECT_EQ(
                std::memcmp(
                    host_demand_history,
                    cpu_economy.phase_expert_demand.data(),
                    cpu_economy.phase_expert_demand.size() *
                        sizeof(std::uint64_t)),
                0)
                << "Q8 EWMA demand_history diverged at wave=" << tx;
            EXPECT_EQ(
                std::memcmp(
                    host_admission_filter,
                    expected.next_admission_filter_state.data(),
                    expected.next_admission_filter_state.size()),
                0)
                << "128 B/layer admission_filter diverged at wave=" << tx;
            EXPECT_EQ(
                std::memcmp(
                    host_wave_counters,
                    expected.next_admission_wave_counters.data(),
                    expected.next_admission_wave_counters.size() *
                        sizeof(std::uint32_t)),
                0)
                << "admission_wave_counters diverged at wave=" << tx;

            // Advance durable state for next wave identically on GPU & CPU.
            cpu_economy.admission_filter_state =
                expected.next_admission_filter_state;
            cpu_economy.admission_wave_counters =
                expected.next_admission_wave_counters;
            layer_cursor = expected.evidence.layer_scan_next;
            if (expected.hasMovement())
            {
                ++current_epoch;
                for (const auto &cmd : expected.commands)
                {
                    const std::size_t idx =
                        static_cast<std::size_t>(cmd.layer) * kExperts +
                        cmd.expert;
                    owners[idx] = cmd.destination_target.word();
                    cpu_economy.last_moved_generation[idx] = tx;
                    last_moved[idx] = tx;
                }
            }
            return expected;
        };

        const auto empty_deltas = [&]()
        {
            return std::vector<std::uint64_t>(
                kMoEOverlayDeviceControllerDemandPhaseCount * plane, 0u);
        };

        // Wave 1 (Decode): 64 one-hit wonders in cold tier -> 0 promotions.
        auto d1 = empty_deltas();
        for (std::uint32_t l = 0u; l < kLayers; ++l)
            for (std::uint32_t e = 200u; e < 264u; ++e)
                d1[l * kExperts + e] = 1u;
        const auto p1 =
            run_and_certify_wave(1u, MoEOverlayDeviceDemandPhase::Decode, d1);
        EXPECT_EQ(p1.evidence.promotions, 0u);

        // Wave 2 (Decode): 4 repeaters per layer (`seen=2`) + 32 new one-hits.
        auto d2 = empty_deltas();
        for (std::uint32_t l = 0u; l < kLayers; ++l)
        {
            for (std::uint32_t e = 200u; e < 204u; ++e)
                d2[l * kExperts + e] = 1u;
            for (std::uint32_t e = 300u; e < 332u; ++e)
                d2[l * kExperts + e] = 1u;
        }
        const auto p2 =
            run_and_certify_wave(2u, MoEOverlayDeviceDemandPhase::Decode, d2);
        EXPECT_EQ(p2.evidence.promotions, std::min<std::uint64_t>(kLayers * 4u, 16u));

        // Wave 3 (DynamicPrefill): 10 hot shifted experts per layer (`delta=30`)
        // unlocks prefill priming cap (8/layer instead of decode's 4/layer!).
        auto d3 = empty_deltas();
        for (std::uint32_t l = 0u; l < kLayers; ++l)
            for (std::uint32_t e = 400u; e < 410u; ++e)
                d3[plane + l * kExperts + e] = 30u;
        const auto p3 =
            run_and_certify_wave(3u, MoEOverlayDeviceDemandPhase::Prefill, d3);
        EXPECT_EQ(p3.evidence.accepted_cycles, 16u);
        EXPECT_EQ(p3.evidence.promotions, 16u);

        // Wave 4 (Decode): triggers 4-wave `>>= 1` admission filter decay.
        auto d4 = empty_deltas();
        for (std::uint32_t l = 0u; l < kLayers; ++l)
            d4[l * kExperts + 400u] = 20u;
        (void)run_and_certify_wave(4u, MoEOverlayDeviceDemandPhase::Decode, d4);
        EXPECT_EQ(
            moe_rebalance_policy::moeOverlayAdmissionFilterGetSeen(
                host_admission_filter[250u >> 2u], 250u & 3u),
            0u);

        // Wave 5 (Decode): reinforce warm GPU residents + add one marginal cold
        // expert below 1.25x ratio to verify score_margin_permille on CUDA.
        auto d5 = empty_deltas();
        for (std::uint32_t l = 0u; l < kLayers; ++l)
        {
            for (std::uint32_t e = 0u; e < kExperts; ++e)
            {
                if (owners[l * kExperts + e] == 0)
                    d5[l * kExperts + e] = 20u;
            }
            d5[l * kExperts + 450u] = 21u; // 1.05x < 1.25x margin!
        }
        const auto p5 =
            run_and_certify_wave(5u, MoEOverlayDeviceDemandPhase::Decode, d5);
        EXPECT_EQ(p5.evidence.accepted_cycles, 0u);
        EXPECT_GT(p5.evidence.improvement_floor_rejected_cycles, 0u);

        // Wave 6 (Decode): strong domain shift on cold tier makes CPU the
        // straggler and clears the 1.25x score margin + H=256 payoff test.
        auto d6 = empty_deltas();
        for (std::uint32_t l = 0u; l < kLayers; ++l)
            d6[l * kExperts + 460u] = 600u;
        const auto p6 =
            run_and_certify_wave(6u, MoEOverlayDeviceDemandPhase::Decode, d6);
        EXPECT_GT(p6.evidence.promotions, 0u);
        }
    } // namespace

    TEST(Test__CUDAMoEOverlayTrack66ControllerReplay,
         CapturedCUDAControllerMatchesCPUOracleBitForBitAcrossMultiWaveTrack66)
    {
        runCapturedCUDATrack66ReplayForLayers(2u);
    }

    TEST(Test__CUDAMoEOverlayTrack66ControllerReplay,
         Parallel48LayerZeroMoveAndActiveShiftReplayMatchesCpuOracle)
    {
        runCapturedCUDATrack66ReplayForLayers(48u);
    }
} // namespace llaminar2::test
