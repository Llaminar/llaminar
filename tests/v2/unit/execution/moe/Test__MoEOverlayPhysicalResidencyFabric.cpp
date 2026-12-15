/**
 * @file Test__MoEOverlayPhysicalResidencyFabric.cpp
 * @brief Device-free production-fabric tests for ExpertOverlay residency moves.
 *
 * These tests use the real CPU NativeQuantised prepared engines, physical inactive
 * slot pools, participant RCU banks, composite transport, and publication
 * authority.  Only the GPU DMA lanes are absent; no scripted transfer provider
 * or identity-only GEMM stands in for the production CPU path.
 */

#include "execution/moe/CpuExpertSlotPool.h"
#include "execution/moe/GpuExpertSlotPool.h"
#include "execution/moe/DeviceMoETransferSlotDirectory.h"
#include "backends/BackendManager.h"
#include "execution/moe/MoEOverlayCPUHostMaintenance.h"
#include "loaders/ModelContext.h"
#include "loaders/WeightManager.h"
#include "execution/moe/MoEOverlayCPUServiceMeasurement.h"
#include "execution/moe/MoEOverlayHostDemandMemoryPlan.h"
#include "execution/compute_stages/stages/MoEExpertComputeStage.h"
#include "execution/moe/DecodeExpertHistogram.h"
#include "execution/moe/ExpertPreparedMemoryGeometry.h"
#include "execution/moe/MoEOverlayDevicePhysicalSlotLedger.h"
#include "execution/moe/MoEOverlayParticipantMigration.h"
#include "../../../fixtures/moe/MoEOverlayParticipantMigrationTestAccess.h"
#include "execution/moe/MoEOverlayPhysicalResidencyFabric.h"
#include "execution/moe/MoEOverlayPreparedWeightSource.h"
#include "execution/moe/MoEOverlayTierMigrationTransport.h"
#include "loaders/ModelLoader.h"
#include "../../../utils/ExpertTierEncodedColumnOracle.h"

#include <gtest/gtest.h>
#include <cstring>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace llaminar2;

namespace
{
    /** @brief Build one metadata-only routed-MoE layer without reading payloads. */
    GGUFModel oneLayerExpertModel(
        GGUFTensorType type,
        std::uint64_t experts = 2,
        int first_model_layer = 0)
    {
        GGUFModel model;
        model.tensors = {
            {
                .name = "blk.0.ffn_gate_exps.weight",
                .dimensions = {64, 32, experts},
                .type = type,
            },
            {
                .name = "blk.0.ffn_up_exps.weight",
                .dimensions = {64, 32, experts},
                .type = type,
            },
            {
                .name = "blk.0.ffn_down_exps.weight",
                .dimensions = {32, 64, experts},
                .type = type,
            },
        };
        for (auto &tensor : model.tensors)
            tensor.name.replace(4, 1, std::to_string(first_model_layer));
        return model;
    }

    /**
     * @brief Build two logical process-local CPU tiers with an explicit order.
     *
     * Unit tests distinguish participants through their typed domain identity,
     * not host NUMA coordinates. Real-node first-touch and cross-socket traffic
     * remain integration concerns; encoding nodes 0/1 here made this device-free
     * gate depend on the socket to which CTest happened to bind its one rank.
     */
    MoERoutedExpertPlacementPlan twoCpuTierPlan(
        std::vector<int> expert_tiers,
        RoutedExpertResidencyPolicy policy,
        int num_layers = 1)
    {
        if (num_layers <= 0)
            throw std::invalid_argument(
                "CPU overlay test requires at least one model layer");
        const int fixed_hot_capacity = static_cast<int>(std::count(
            expert_tiers.begin(), expert_tiers.end(), 0));
        RoutedExpertDomain hot;
        hot.name = "hot_domain";
        hot.scope = ExecutionDomainScope::SINGLE;
        hot.backend = CollectiveBackendType::HOST;
        hot.participants = {GlobalDeviceAddress::cpu()};
        hot.world_ranks = {0};
        hot.owner_rank = 0;
        hot.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;

        RoutedExpertDomain cold;
        cold.name = "cold_domain";
        cold.scope = ExecutionDomainScope::SINGLE;
        cold.backend = CollectiveBackendType::HOST;
        cold.participants = {GlobalDeviceAddress::cpu()};
        cold.world_ranks = {0};
        cold.owner_rank = 0;
        cold.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;

        RoutedExpertTier hot_tier;
        hot_tier.name = "hot";
        hot_tier.domain = hot.name;
        hot_tier.priority = 0;
        hot_tier.max_experts_per_layer = fixed_hot_capacity;

        RoutedExpertTier cold_tier;
        cold_tier.name = "cold";
        cold_tier.domain = cold.name;
        cold_tier.priority = 1;
        cold_tier.fallback = true;

        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan.continuation_domain = hot.name;
        plan.shared_expert_domain = hot.name;
        plan.residency_policy = policy;
        plan.owner_order = RoutedExpertOwnerOrder::Ordinal;
        plan.domains = {std::move(hot), std::move(cold)};
        plan.routed_tiers = {std::move(hot_tier), std::move(cold_tier)};
        plan.placements.reserve(static_cast<std::size_t>(num_layers));
        for (int layer_idx = 0; layer_idx < num_layers; ++layer_idx)
        {
            plan.placements.push_back({
                .layer = layer_idx,
                .routed_expert_tier = expert_tiers,
            });
        }
        return plan;
    }

    /**
     * @brief Gate/up/down shapes for one exact prepared-weight format.
     * @param format NativeQuantised codebook or contiguous floating precision.
     * @return Complete projection geometry matching a 64x32 routed MLP.
     */
    std::vector<CpuExpertSlotPool::ProjectionSpec> sourceProjectionSpecs(
        ExpertWeightFormat format = ExpertWeightFormat::nativeQuantised({
            .codebook_id = native_quantised_formats::Q4_0.codebook_id,
            .is_superblock = native_quantised_formats::Q4_0.is_superblock,
            .present = true,
        }))
    {
        if (!format.valid())
            throw std::invalid_argument(
                "CPU overlay test requires a valid expert weight format");
        return {
            {
                .projection = ExpertTierWeightProjection::Gate,
                .N = 32,
                .K = 64,
                .format = format,
            },
            {
                .projection = ExpertTierWeightProjection::Up,
                .N = 32,
                .K = 64,
                .format = format,
            },
            {
                .projection = ExpertTierWeightProjection::Down,
                .N = 64,
                .K = 32,
                .format = format,
            },
        };
    }

    /** Exact CPU shadow admission paired with its expected live claim. */
    struct CpuShadowAdmission
    {
        std::shared_ptr<PhysicalMemoryAuthority> authority;
        std::size_t bytes = 0u;
    };

    /**
     * @brief Admit all process-local CPU shadow pools used by a fabric test.
     *
     * Both logical participants share the rank's one physical CPU allocator,
     * so their per-layer slot bytes are deliberately coalesced into one owner
     * line before the fabric materializes either pool.
     */
    CpuShadowAdmission admitCpuShadowPools(
        const ExpertWeightFormat &format,
        std::size_t participant_count,
        std::size_t slots_per_participant)
    {
        std::size_t bytes_per_slot = 0u;
        for (const auto &projection : sourceProjectionSpecs(format))
        {
            const std::size_t bytes =
                resolveExpertPreparedProjectionMemoryGeometry(
                    projection.N, projection.K, projection.format)
                    .cpu_bytes;
            if (bytes > std::numeric_limits<std::size_t>::max() -
                            bytes_per_slot)
            {
                throw std::overflow_error(
                    "CPU shadow test slot byte count overflowed");
            }
            bytes_per_slot += bytes;
        }
        if (participant_count != 0u &&
            slots_per_participant >
                std::numeric_limits<std::size_t>::max() /
                    participant_count)
        {
            throw std::overflow_error(
                "CPU shadow test slot count overflowed");
        }
        const std::size_t slot_count =
            participant_count * slots_per_participant;
        if (bytes_per_slot != 0u &&
            slot_count > std::numeric_limits<std::size_t>::max() /
                             bytes_per_slot)
        {
            throw std::overflow_error(
                "CPU shadow test allocation byte count overflowed");
        }
        const std::size_t bytes = slot_count * bytes_per_slot;

        PhysicalMemoryPlanBuilder builder;
        builder.add(
            PhysicalMemoryResource{
                .world_rank = 0,
                .device = DeviceId::cpu(),
                .total_bytes = 1ULL << 30,
                .admission_available_bytes = 1ULL << 30,
            },
            PhysicalMemoryOwner::ExpertShadowSlots,
            bytes);
        auto certificate = std::make_shared<
            const PhysicalMemoryPlanAdmissionCertificate>(builder.build());
        return {
            .authority = std::make_shared<PhysicalMemoryAuthority>(
                std::move(certificate), 0),
            .bytes = bytes,
        };
    }

    /** @brief Allocate and fill one immutable real CPU prepared expert. */
    MoEOverlayPreparedExpertPayload makeSourceExpertAtLayer(
        int participant_id,
        int layer_idx,
        int expert_id,
        std::uint8_t seed,
        ExpertWeightFormat format = ExpertWeightFormat::nativeQuantised({
            .codebook_id = native_quantised_formats::Q4_0.codebook_id,
            .is_superblock = native_quantised_formats::Q4_0.is_superblock,
            .present = true,
        }))
    {
        auto pool = CpuExpertSlotPool::createForTest({
            .participant_id = participant_id,
            .layer_idx = layer_idx,
            .capacity = 1,
            .projections = sourceProjectionSpecs(format),
            .memory_placement =
                CpuExpertSlotPool::MemoryPlacement::aggregateDomain(),
            .perf_device = "cpu-overlay-fabric-test",
        });
        auto lease = pool->acquire(expert_id, /*residency_epoch=*/1);
        if (!lease || lease->projections.size() != 3)
            throw std::runtime_error(
                "CPU overlay test could not acquire a complete source expert");

        std::array<std::shared_ptr<ITensorGemm>, 3> engines{};
        for (const auto &projection : lease->projections)
        {
            for (std::size_t byte = 0;
                 byte < projection.destination_bytes.size();
                 ++byte)
            {
                projection.destination_bytes[byte] =
                    static_cast<std::uint8_t>(
                        seed + static_cast<std::uint8_t>(byte * 13u));
            }
            if (const auto *packed = projection.engine->exportCPUNativeQuantisedPackedWeights())
            {
                // Seed MXFP4's single-byte exponent plane inside its admitted
                // range, including inactive columns that SIMD may read. Coded
                // superblocks have no inline secondary words to normalize.
                using namespace cpu::native_quantised;
                if (packed->scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0)
                    for (int chunk = 0; chunk < packed->N_padded / 64; ++chunk)
                        for (int block = 0; block < packed->blocks_per_row; ++block)
                        {
                            auto *exponents = projection.destination_bytes.data() +
                                packed->geometry().blockOffset(chunk, block) + packed->data_stride;
                            for (int column = 0; column < 64; ++column)
                                exponents[column] = 112 + (exponents[column] % 32);
                        }
                projection.engine->admitCPUNativeQuantisedPublication();
            }
            switch (projection.projection)
            {
            case ExpertTierWeightProjection::Gate:
                engines[0] = projection.engine;
                break;
            case ExpertTierWeightProjection::Up:
                engines[1] = projection.engine;
                break;
            case ExpertTierWeightProjection::Down:
                engines[2] = projection.engine;
                break;
            }
        }
        return MoEOverlayPreparedExpertPayload::fromProjections(
            DeviceMoEProjectionSet::CompleteExpert, std::move(engines));
    }

    /** @brief One-layer compatibility helper for the existing format sweep. */
    MoEOverlayPreparedExpertPayload makeSourceExpert(
        int participant_id,
        int expert_id,
        std::uint8_t seed,
        ExpertWeightFormat format = ExpertWeightFormat::nativeQuantised({
            .codebook_id = native_quantised_formats::Q4_0.codebook_id,
            .is_superblock = native_quantised_formats::Q4_0.is_superblock,
            .present = true,
        }))
    {
        return makeSourceExpertAtLayer(
            participant_id, 0, expert_id, seed, format);
    }

    /** @brief Register exact initial banks, including automatically-empty ones. */
    template <std::size_t ExpertCount>
    std::shared_ptr<MoEOverlayParticipantResidencyRegistry> makeRegistry(
        const std::shared_ptr<const MoEOverlayResidencySnapshot> &snapshot,
        const std::array<MoEOverlayPreparedExpertPayload, ExpertCount> &experts,
        bool service_measurements = false,
        ModelContextId original_model = {})
    {
        static_assert(ExpertCount > 0);
        const int first = snapshot->layered_ownership.firstModelLayer();
        auto registry =
            std::make_shared<MoEOverlayParticipantResidencyRegistry>(
                MoEOverlayParticipantResidencyRegistry::Config{
                    .owner_map = snapshot->owner_map,
                    .local_participant_ids = {0, 1},
                    .num_layers = 1,
                    .num_experts = static_cast<int>(ExpertCount),
                    .initial_epoch = snapshot->epoch,
                    .retained_epoch_capacity = 2,
                    .collect_economy_service_measurements = service_measurements,
                    .first_model_layer = first,
                    .original_model = original_model,
                });

        std::string error;
        for (const int participant_id : std::array<int, 2>{0, 1})
        {
            const auto mask = snapshot->owner_map.expertMaskForParticipant(
                first, participant_id, static_cast<int>(ExpertCount));
            if (std::none_of(mask.begin(), mask.end(), [](bool resident)
                             { return resident; }))
            {
                /* The registry constructor publishes this exact empty bank. */
                continue;
            }
            std::vector<MoEOverlayPreparedExpertPayload> resident_engines(
                ExpertCount);
            for (int expert_id = 0;
                 expert_id < static_cast<int>(ExpertCount);
                 ++expert_id)
            {
                if (mask[static_cast<std::size_t>(expert_id)])
                {
                    resident_engines[static_cast<std::size_t>(expert_id)] =
                        experts[static_cast<std::size_t>(expert_id)];
                }
            }
            if (!registry->registerInitialLayer(
                    participant_id,
                    first,
                    mask,
                    resident_engines,
                    &error))
            {
                throw std::runtime_error(error);
            }
        }
        if (!registry->allInitialBanksReady())
            throw std::runtime_error(
                "CPU overlay test registry did not publish every initial bank");
        return registry;
    }

    /**
     * @brief Register a rectangular multi-layer inventory of real CPU experts.
     *
     * Each layer may have the same prepared geometry while retaining distinct
     * engine objects and bytes. This is the fixture required to prove that the
     * production fabric recycles compatible physical slots across layers.
     */
    template <std::size_t LayerCount, std::size_t ExpertCount>
    std::shared_ptr<MoEOverlayParticipantResidencyRegistry> makeRegistry(
        const std::shared_ptr<const MoEOverlayResidencySnapshot> &snapshot,
        const std::array<
            std::array<MoEOverlayPreparedExpertPayload, ExpertCount>,
            LayerCount> &experts)
    {
        static_assert(LayerCount > 1);
        static_assert(ExpertCount > 0);
        const int first = snapshot->layered_ownership.firstModelLayer();
        auto registry =
            std::make_shared<MoEOverlayParticipantResidencyRegistry>(
                MoEOverlayParticipantResidencyRegistry::Config{
                    .owner_map = snapshot->owner_map,
                    .local_participant_ids = {0, 1},
                    .num_layers = static_cast<int>(LayerCount),
                    .num_experts = static_cast<int>(ExpertCount),
                    .initial_epoch = snapshot->epoch,
                    .retained_epoch_capacity = 2,
                    .first_model_layer = first,
                });

        std::string error;
        for (const int participant_id : std::array<int, 2>{0, 1})
        {
            for (int row = 0; row < static_cast<int>(LayerCount); ++row)
            {
                const int layer_idx = first + row;
                const auto mask = snapshot->owner_map.expertMaskForParticipant(
                    layer_idx,
                    participant_id,
                    static_cast<int>(ExpertCount));
                if (std::none_of(mask.begin(), mask.end(), [](bool resident)
                                 { return resident; }))
                {
                    continue;
                }
                std::vector<MoEOverlayPreparedExpertPayload> resident_engines(
                    ExpertCount);
                for (int expert_id = 0;
                     expert_id < static_cast<int>(ExpertCount);
                     ++expert_id)
                {
                    if (mask[static_cast<std::size_t>(expert_id)])
                    {
                        resident_engines[static_cast<std::size_t>(expert_id)] =
                            experts[static_cast<std::size_t>(row)]
                                   [static_cast<std::size_t>(expert_id)];
                    }
                }
                if (!registry->registerInitialLayer(
                        participant_id,
                        layer_idx,
                        mask,
                        resident_engines,
                        &error))
                {
                    throw std::runtime_error(error);
                }
            }
        }
        if (!registry->allInitialBanksReady())
            throw std::runtime_error(
                "Multi-layer CPU overlay registry did not publish every initial bank");
        return registry;
    }

    /**
     * @brief Snapshot the exact live CPU bytes for a prepared payload.
     *
     * Quantized experts expose every live NativeQuantised column's data, comp,
     * scale, min and grid fields. Inactive SIMD output columns are not weights
     * or transfer extents. Floating experts expose all exact row-major bytes.
     * The independent encoded-column inspector never calls the production
     * gather/scatter/copy path, and slot ownership cannot change this oracle.
     */
    std::array<std::vector<std::uint8_t>, 3> livePreparedBytes(
        const MoEOverlayPreparedExpertPayload &payload)
    {
        std::array<std::vector<std::uint8_t>, 3> result;
        const std::array<std::shared_ptr<ITensorGemm>, 3> engines{
            payload.gate(),
            payload.up(),
            payload.down(),
        };
        for (std::size_t projection = 0;
             projection < engines.size();
             ++projection)
        {
            if (const auto *packed =
                    engines[projection]->exportCPUNativeQuantisedPackedWeights())
            {
                // Native roots are N-padded for SIMD; only [0,N) columns
                // execute or move. Inspect every live plane independently of
                // the production copier, including comp/min/grid fields.
                if(packed->N<=0 || packed->K<=0 || packed->K%32 || packed->preparedBytes() != packed->native_interleaved.size())
                    throw std::runtime_error("Native oracle received invalid physical geometry");
                ExpertTierWeightCPUStorageLayout layout;
                layout.cpu_K=packed->K;layout.cpu_data_stride=packed->data_stride;
                layout.cpu_block_stride=packed->interleaved_block_stride;layout.cpu_encoding=packed->encoding;
                layout.cpu_codebook_id=packed->codebook_id;layout.cpu_is_superblock=packed->is_superblock;
                layout.cpu_is_asymmetric=packed->is_asymmetric;
                const std::span<const uint8_t> root(packed->native_interleaved.data(),packed->native_interleaved.size());
                for(int n=0;n<packed->N;++n)for(int kb=0;kb<packed->K/32;++kb) {
                    auto column=test::encodedTierColumn(root,layout,size_t(n),size_t(kb));
                    if (layout.coded())
                    {
                        const auto field = native_quantised_superblock::superblockFieldBytes(layout.codedCodebook());
                        if (!packed->geometry().closesSuperblock(kb))
                            column.resize(column.size() - field); // Headers are live once per touched superblock.
                    }
                    else if (column.size() != size_t(packed->interleaved_block_stride) / 64)
                        throw std::runtime_error("Independent native oracle omitted a live encoded field");
                    result[projection].insert(result[projection].end(),column.begin(),column.end());
                }
                continue;
            }

            ContiguousFloatingPointWeightDescriptor floating;
            if (!engines[projection]
                     ->exportContiguousFloatingPointWeights(floating) ||
                !floating.valid())
            {
                throw std::runtime_error(
                    "CPU overlay test engine exposes neither a packed nor a floating weight view");
            }
            const auto *begin = static_cast<const std::uint8_t *>(
                floating.data);
            result[projection].assign(begin, begin + floating.bytes);
        }
        return result;
    }

    /** @brief Build one physical owner without touching a real GPU runtime. */
    MoEExpertOwner deviceLedgerOwner(int participant, int expert)
    {
        return {
            .layer_idx = 0,
            .expert_id = expert,
            .tier_idx = 0,
            .owner_participant = participant,
            .device = DeviceId::cuda(participant),
            .resident = true,
            .tier_name = "priority_zero",
            .domain_name = "device_inventory",
            .domain_participant_index = participant,
            .owner_world_rank = 0,
            .owner_world_rank_known = true,
            .address = GlobalDeviceAddress::cuda(participant, 0),
        };
    }

    /**
     * @brief Build one exact two-edge durable swap for the physical ledger.
     *
     * Device ids are inert topology identities in this device-free test; the
     * retained payloads are real CPU engines and no backend is initialized.
     */
    MoEOverlayDevicePhysicalMovementBatch deviceLedgerSwap(
        MoEOverlayDeviceControllerTransactionKind kind,
        std::uint64_t transaction,
        std::uint64_t base_epoch,
        bool restore)
    {
        const int expert_zero_source = restore ? 1 : 0;
        const int expert_one_source = restore ? 0 : 1;
        std::vector<MoEOverlayTierMigration> migrations{
            {
                .layer_idx = 0,
                .expert_id = 0,
                .estimated_weight_bytes = 1,
                .direction =
                    MoEOverlayTierMigrationDirection::SamePriority,
                .axis = MoEOptimizationMovementAxis::ParticipantPlacement,
                .source = deviceLedgerOwner(expert_zero_source, 0),
                .destination = deviceLedgerOwner(1 - expert_zero_source, 0),
            },
            {
                .layer_idx = 0,
                .expert_id = 1,
                .estimated_weight_bytes = 1,
                .direction =
                    MoEOverlayTierMigrationDirection::SamePriority,
                .axis = MoEOptimizationMovementAxis::ParticipantPlacement,
                .source = deviceLedgerOwner(expert_one_source, 1),
                .destination = deviceLedgerOwner(1 - expert_one_source, 1),
            },
        };
        MoEOverlayDevicePhysicalMovementBatch result{
            .kind = kind,
            .topology_fingerprint = 0x51a7e5f42d19c30bULL,
            .transaction_id = transaction,
            .base_epoch = base_epoch,
            .candidate_epoch = base_epoch + 1u,
            .command_digest = transaction ^ 0x9e3779b97f4a7c15ULL,
            .packed_weight_bytes = 2u,
            .command_count = 2u,
            .participant_count = 2u,
            .num_layers = 1u,
            .num_experts = 2u,
            .execution_fingerprint = {
                .low = transaction + 17u,
                .high = transaction + 31u,
            },
            .migrations = std::move(migrations),
            .migration_cycles = {{.layer_idx = 0,
                                  .migration_indices = {0u, 1u}}},
            .shadow_requirements = {
                {.layer_idx = 0,
                 .tier_idx = 0,
                 .destination_participant = 0,
                 .slot_count = 1u},
                {.layer_idx = 0,
                 .tier_idx = 0,
                 .destination_participant = 1,
                 .slot_count = 1u},
            },
        };
        if (!result.valid())
            throw std::logic_error("device ledger test built an invalid swap");
        return result;
    }

    /** @brief Exact production CPU host lifecycle with an offset and two logical local owners. */
    struct CPUHostMaintenanceFixture
    {
        // This explicit component context owns the SAME prepared engine cache;
        // it does not claim GGUF/native model readiness. Genuine tiny-source
        // binding coverage lives in PreparedSourceNonemptyBankContract.inc.
        std::shared_ptr<ModelContext> original_context;
        MoERoutedExpertModelMetadata metadata{.num_layers = 1, .num_experts = 2,
            .d_model = 64, .routed_intermediate_size = 32, .main_inference_layer_count = 33, .first_model_layer = 32};
        std::shared_ptr<PhysicalMemoryAuthority> memory;
        std::shared_ptr<DecodeExpertHistogram> histogram;
        std::shared_ptr<MoEOverlayResidencyAuthority> authority;
        std::shared_ptr<MoEOverlayParticipantResidencyRegistry> residency;
        MoEOverlayCPUHostMaintenance::Config config;

        /** @brief Author exact scratch/demand/shadow BOM before constructing any runtime owner. */
        explicit CPUHostMaintenanceFixture(bool admit_shadow = true)
        {
            if (!hasCPUBackend()) initCPUBackend(-1);
            auto plan = twoCpuTierPlan({0, 1}, RoutedExpertResidencyPolicy::RoutedTierRebalanced);
            plan.first_model_layer = metadata.first_model_layer;
            plan.placements.front().layer = metadata.first_model_layer;
            plan.authority_execution = MoEOverlayAuthorityExecutionKind::HostResident;
            const auto owner_map = MoEExpertOwnerMap::build(plan);
            const auto format = sourceProjectionSpecs().front().format;
            const std::array experts{makeSourceExpertAtLayer(0, 32, 0, 11, format),
                makeSourceExpertAtLayer(1, 32, 1, 93, format)};
            MoEExpertComputeStage::Params sample;
            sample.device_id = DeviceId::cpu(); sample.seq_len = MoEOverlayCPUServiceMeasurement::kMaximumRows;
            sample.d_model = 64; sample.expert_intermediate = 32; sample.num_experts = 1; sample.top_k = 1;
            sample.expert_mask = {true}; sample.prepared_gate_gemm = {experts[0].gate().get()};
            sample.prepared_up_gemm = {experts[0].up().get()}; sample.prepared_down_gemm = {experts[0].down().get()};
            const auto invocation = MoEExpertComputeStage(std::move(sample)).getWorkspaceRequirements(
                MoEOverlayCPUServiceMeasurement::kMaximumRows).named_bytes_with_alignment();
            const MoEOverlayHostDemandMemoryPlan demand({.num_layers = 1, .num_experts = 2, .top_k = 1,
                .initial_window_rows = 4, .maximum_window_rows = 4, .maximum_invocation_rows = 8});
            const auto shadows = admitCpuShadowPools(format, 2, 1);
            const auto &resource = shadows.authority->admission()->plan().resources().front().resource();
            PhysicalMemoryPlanBuilder builder;
            builder.add(resource, PhysicalMemoryOwner::ExpertShadowSlots, admit_shadow ? shadows.bytes : 0);
            builder.add(resource, PhysicalMemoryOwner::ExecutionWorkspace, demand.allocationBytes() +
                MoEOverlayCPUServiceMeasurement::allocationBytes({.d_model = 64, .intermediate = 32}, invocation));
            auto admission = std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(builder.build());
            memory = std::make_shared<PhysicalMemoryAuthority>(admission, 0);
            DecodeExpertHistogramConfig h;
            h.num_layers = 1; h.num_experts = 2; h.top_k = 1; h.window_size = 4;
            h.token_boundary_layer_idx = 32; h.sockets = {DeviceId::cpu(), DeviceId::cpu()};
            h.ownership = owner_map.layeredOwnership(1, 2, 32); h.transaction_demand = demand.bind(h, memory);
            histogram = std::make_shared<DecodeExpertHistogram>(h);
            const auto manifest = buildMoEOverlayLayerWeightManifestFromGGUF(oneLayerExpertModel(GGUFTensorType::Q4_0, 2, 32), 1, 2, 32);
            auto catalog = std::make_shared<const MoEOverlayEconomyCalibrationLayerCatalog>(manifest);
            authority = std::make_shared<MoEOverlayResidencyAuthority>(MoEOverlayResidencyAuthority::Config{
                .initial_plan = plan, .model_metadata = metadata, .maintenance_mode = MoERebalanceRuntimeMode::Dynamic,
                .histogram = histogram.get(), .histogram_max_window_tokens = 4, .economy_layer_catalog = catalog,
                .shadow_slots_per_endpoint_layer = 1, .max_concurrent_cycles = 1});
            original_context = ModelContext::createForTesting(
                "cpu-host-stage32-component", MPIContextFactory::self(), 33, true);
            auto &source_registry = original_context->concreteWeightManager()->expertGemmRegistry();
            for (const auto &owner : authority->snapshot()->owner_map.owners())
            {
                const auto *participant = authority->snapshot()->owner_map.participantForId(owner.owner_participant);
                const auto &payload = experts.at(static_cast<size_t>(owner.expert_id));
                const std::array engines{payload.gate(), payload.up(), payload.down()};
                for (int role = 0; role < 3; ++role)
                    source_registry.registerEngineForParticipant(participant->domain_name, participant->device,
                        participant->world_rank, participant->domain_participant_index, owner.layer_idx,
                        owner.expert_id, static_cast<ExpertGemmRegistry::WeightRole>(role),
                        engines[role].get(), engines[role]);
            }
            residency = makeRegistry(authority->snapshot(), experts, true,
                ModelContextId{reinterpret_cast<uint64_t>(original_context.get())});
            std::string source_error;
            if (!residency->bindOriginalPreparedContext(original_context, {}, &source_error))
                throw std::runtime_error(source_error);
            config.metadata = metadata; config.storage.migration_storage = MoEOverlayMigrationStorageKind::PhysicalResidencyFabric;
            config.storage.overlay_world_size = 1; config.storage.shadow_slots_per_endpoint_layer = 1;
            config.storage.staging_capacity_bytes = 64; config.storage.maximum_concurrent_cycles = 1;
            config.storage.maximum_execution_streams = 1; config.rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
            config.rebalance.window_size = 4; config.rebalance.max_window_size = 4;
            config.rebalance.migration_transfer_slots = 1;
            config.topology = ExpertHistogramProductionTopology::forRetainedExecution(1, 33,
                ExpertHistogramServingRegime::Serial, 32);
            config.memory = memory; config.admission = admission; config.authority = authority;
            config.residency = residency; config.histogram = histogram; config.perf_device = "cpu-host-stage32";
        }
        /** @return Actual retained shadow allocation, never an estimated live count. */
        size_t liveShadows() const
        { return memory->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ExpertShadowSlots,
            PhysicalMemoryMaterializationKind::NewAllocation); }
    };
} // namespace

TEST(Test__MoEOverlayPhysicalResidencyFabric,
     DevicePhysicalInventorySnapshotRequiresQuiescenceAndTracksExactRestore)
{
    const auto expert_zero = makeSourceExpert(0, 0, 19);
    const auto expert_one = makeSourceExpert(1, 1, 137);
    MoEOverlayDevicePhysicalSlotLedger ledger({
        .initial_epoch = 1u,
        .local_participant_ids = {0, 1},
        .initial_slots = {
            {
                .key = {.participant_id = 0,
                        .layer_idx = 0,
                        .expert_id = 0},
                .entered_epoch = 1u,
                .bootstrap_allocation = true,
                .payload = expert_zero,
            },
            {
                .key = {.participant_id = 1,
                        .layer_idx = 0,
                        .expert_id = 1},
                .entered_epoch = 1u,
                .bootstrap_allocation = true,
                .payload = expert_one,
            },
        },
        .num_layers = 1u,
        .num_experts = 2u,
    });

    const auto move = deviceLedgerSwap(
        MoEOverlayDeviceControllerTransactionKind::DynamicPlacement,
        11u,
        1u,
        false);
    std::string error;
    ASSERT_TRUE(ledger.begin(move, &error)) << error;
    ASSERT_TRUE(ledger.stage(
        move,
        {
            {
                .key = {.participant_id = 1,
                        .layer_idx = 0,
                        .expert_id = 0},
                .payload = expert_zero,
            },
            {
                .key = {.participant_id = 0,
                        .layer_idx = 0,
                        .expert_id = 1},
                .payload = expert_one,
            },
        },
        &error)) << error;
    ASSERT_TRUE(ledger.publish(move, &error)) << error;
    EXPECT_FALSE(ledger.snapshot(2u, &error).has_value())
        << "A published wave is not quiescent until old sources retire";
    EXPECT_NE(error.find("wave remains active"), std::string::npos);
    std::vector<MoEOverlayDeviceRetiredPhysicalSlot> retired;
    ASSERT_TRUE(ledger.retire(move, &retired, &error)) << error;
    ASSERT_EQ(retired.size(), 2u);

    const auto moved = ledger.snapshot(2u, &error);
    ASSERT_TRUE(moved.has_value()) << error;
    ASSERT_TRUE(moved->valid());
    ASSERT_EQ(moved->slots.size(), 2u);
    EXPECT_EQ(moved->slots[0].key.participant_id, 0);
    EXPECT_EQ(moved->slots[0].key.expert_id, 1);
    EXPECT_TRUE(moved->slots[0].payload.sameIdentity(expert_one));
    EXPECT_EQ(moved->slots[1].key.participant_id, 1);
    EXPECT_EQ(moved->slots[1].key.expert_id, 0);
    EXPECT_TRUE(moved->slots[1].payload.sameIdentity(expert_zero));

    const auto restore = deviceLedgerSwap(
        MoEOverlayDeviceControllerTransactionKind::PreparedContextRestore,
        12u,
        2u,
        true);
    ASSERT_TRUE(ledger.begin(restore, &error)) << error;
    ASSERT_TRUE(ledger.stage(
        restore,
        {
            {
                .key = {.participant_id = 0,
                        .layer_idx = 0,
                        .expert_id = 0},
                .payload = expert_zero,
            },
            {
                .key = {.participant_id = 1,
                        .layer_idx = 0,
                        .expert_id = 1},
                .payload = expert_one,
            },
        },
        &error)) << error;
    ASSERT_TRUE(ledger.publish(restore, &error)) << error;
    retired.clear();
    ASSERT_TRUE(ledger.retire(restore, &retired, &error)) << error;

    const auto restored = ledger.snapshot(3u, &error);
    ASSERT_TRUE(restored.has_value()) << error;
    ASSERT_TRUE(restored->valid());
    ASSERT_EQ(restored->slots.size(), 2u);
    EXPECT_EQ(restored->slots[0].key.participant_id, 0);
    EXPECT_EQ(restored->slots[0].key.expert_id, 0);
    EXPECT_TRUE(restored->slots[0].payload.sameIdentity(expert_zero));
    EXPECT_EQ(restored->slots[1].key.participant_id, 1);
    EXPECT_EQ(restored->slots[1].key.expert_id, 1);
    EXPECT_TRUE(restored->slots[1].payload.sameIdentity(expert_one));
    EXPECT_FALSE(ledger.snapshot(2u, &error).has_value());
    EXPECT_NE(error.find("exact current durable epoch"), std::string::npos);
}

TEST(Test__MoEOverlayPhysicalResidencyFabric,
     GgufManifestCataloguesEveryQuantizedWeightCodebook)
{
    struct FormatCase
    {
        GGUFTensorType gguf_type;
        const NativeQuantisedFormatInfo *native_format;
    };
    const std::array formats{
        FormatCase{GGUFTensorType::Q4_0, &native_quantised_formats::Q4_0},
        FormatCase{GGUFTensorType::Q4_1, &native_quantised_formats::Q4_1},
        FormatCase{GGUFTensorType::Q5_0, &native_quantised_formats::Q5_0},
        FormatCase{GGUFTensorType::Q5_1, &native_quantised_formats::Q5_1},
        FormatCase{GGUFTensorType::Q8_0, &native_quantised_formats::Q8_0},
        FormatCase{GGUFTensorType::Q2_K, &native_quantised_formats::Q2_K},
        FormatCase{GGUFTensorType::Q3_K, &native_quantised_formats::Q3_K},
        FormatCase{GGUFTensorType::Q4_K, &native_quantised_formats::Q4_K},
        FormatCase{GGUFTensorType::Q5_K, &native_quantised_formats::Q5_K},
        FormatCase{GGUFTensorType::Q6_K, &native_quantised_formats::Q6_K},
        FormatCase{GGUFTensorType::Q8_K, &native_quantised_formats::Q8_K},
        FormatCase{GGUFTensorType::IQ2_XXS, &native_quantised_formats::IQ2_XXS},
        FormatCase{GGUFTensorType::IQ2_XS, &native_quantised_formats::IQ2_XS},
        FormatCase{GGUFTensorType::IQ3_XXS, &native_quantised_formats::IQ3_XXS},
        FormatCase{GGUFTensorType::IQ1_S, &native_quantised_formats::IQ1_S},
        FormatCase{GGUFTensorType::IQ4_NL, &native_quantised_formats::IQ4_NL},
        FormatCase{GGUFTensorType::IQ3_S, &native_quantised_formats::IQ3_S},
        FormatCase{GGUFTensorType::IQ2_S, &native_quantised_formats::IQ2_S},
        FormatCase{GGUFTensorType::IQ4_XS, &native_quantised_formats::IQ4_XS},
        FormatCase{GGUFTensorType::IQ1_M, &native_quantised_formats::IQ1_M},
        FormatCase{GGUFTensorType::MXFP4, &native_quantised_formats::MXFP4},
    };

    for (const auto &format : formats)
    for (const int first : {0, 32, 40})
    {
        SCOPED_TRACE(static_cast<std::uint32_t>(format.gguf_type));
        const auto manifest = buildMoEOverlayLayerWeightManifestFromGGUF(
            oneLayerExpertModel(format.gguf_type, 2, first), 1, 2, first);
        ModelLoader source;
        source.initializeTestModel();
        const_cast<GGUFModel &>(source.getModel())=oneLayerExpertModel(format.gguf_type,2,first);
        EXPECT_EQ(buildMoEOverlayLayerWeightManifestFromLoader(source,1,2,first),manifest);
        ASSERT_EQ(manifest.size(), 1u);
        ASSERT_TRUE(manifest.front().valid());
        EXPECT_EQ(manifest.front().layer_idx, first);

        for (std::size_t role = 0; role < 3; ++role)
        {
            const auto &projection = manifest.front().projections[role];
            EXPECT_EQ(
                projection.projection,
                static_cast<ExpertTierWeightProjection>(role));
            EXPECT_EQ(
                projection.N,
                role == static_cast<std::size_t>(
                            ExpertTierWeightProjection::Down)
                    ? 64
                    : 32);
            EXPECT_EQ(
                projection.K,
                role == static_cast<std::size_t>(
                            ExpertTierWeightProjection::Down)
                    ? 32
                    : 64);
            EXPECT_EQ(
                projection.format.native_quantised.codebook_id,
                format.native_format->codebook_id);
            EXPECT_EQ(
                projection.format.native_quantised.is_superblock,
                format.native_format->is_superblock);
            EXPECT_TRUE(projection.format.native_quantised.present);
            EXPECT_TRUE(projection.format.isNativeQuantised());
        }
    }
}

TEST(Test__MoEOverlayPhysicalResidencyFabric,
     GgufManifestCataloguesEveryFloatingWeightPrecision)
{
    struct FormatCase
    {
        GGUFTensorType gguf_type;
        TensorType tensor_type;
    };
    constexpr std::array formats{
        FormatCase{GGUFTensorType::F16, TensorType::FP16},
        FormatCase{GGUFTensorType::BF16, TensorType::BF16},
        FormatCase{GGUFTensorType::F32, TensorType::FP32},
    };

    for (const auto &format : formats)
    for (const int first : {0, 32, 40})
    {
        SCOPED_TRACE(static_cast<std::uint32_t>(format.gguf_type));
        const auto manifest = buildMoEOverlayLayerWeightManifestFromGGUF(
            oneLayerExpertModel(format.gguf_type, 2, first), 1, 2, first);
        ModelLoader source;
        source.initializeTestModel();
        const_cast<GGUFModel &>(source.getModel())=oneLayerExpertModel(format.gguf_type,2,first);
        EXPECT_EQ(buildMoEOverlayLayerWeightManifestFromLoader(source,1,2,first),manifest);
        ASSERT_EQ(manifest.size(), 1u);
        ASSERT_TRUE(manifest.front().valid());
        EXPECT_EQ(manifest.front().layer_idx, first);
        for (const auto &projection : manifest.front().projections)
        {
            EXPECT_TRUE(projection.format.isFloating());
            EXPECT_EQ(
                projection.format.floatingTensorType(),
                std::optional<TensorType>(format.tensor_type));
            EXPECT_FALSE(projection.format.native_quantised.present);
        }
    }
}

/** @brief Only owned tensor metadata is required; neighboring stages stay opaque. */
TEST(Test__MoEOverlayPhysicalResidencyFabric, PipelineStageManifestExcludesForeignLayers)
{
    auto model = oneLayerExpertModel(GGUFTensorType::Q4_K, 2, 32);
    auto next = oneLayerExpertModel(GGUFTensorType::F16, 2, 33);
    model.tensors.insert(model.tensors.end(), next.tensors.begin(), next.tensors.end());
    model.tensors.push_back({.name = "blk.0.ffn_gate_exps.weight"});
    const auto owned = buildMoEOverlayLayerWeightManifestFromGGUF(model, 2, 2, 32);
    ASSERT_EQ(owned.size(), 2u);
    EXPECT_EQ(owned.front().layer_idx, 32);
    EXPECT_EQ(owned.back().layer_idx, 33);
    EXPECT_TRUE(owned.front().projections.front().format.isNativeQuantised());
    EXPECT_TRUE(owned.back().projections.front().format.isFloating());
    EXPECT_THROW((void)buildMoEOverlayLayerWeightManifestFromGGUF(model, 3, 2, 32), std::invalid_argument);
    EXPECT_THROW((void)buildMoEOverlayLayerWeightManifestFromGGUF(model, 2, 2, -1), std::invalid_argument);
    EXPECT_THROW((void)buildMoEOverlayLayerWeightManifestFromGGUF(model, 2, 2, std::numeric_limits<int>::max()), std::invalid_argument);
}

TEST(Test__MoEOverlayPhysicalResidencyFabric,
     GgufManifestRejectsIncompleteOrIncompatibleMetadata)
{
    auto missing = oneLayerExpertModel(GGUFTensorType::Q4_0);
    missing.tensors.pop_back();
    EXPECT_THROW(
        (void)buildMoEOverlayLayerWeightManifestFromGGUF(missing, 1, 2),
        std::invalid_argument);

    EXPECT_THROW(
        (void)buildMoEOverlayLayerWeightManifestFromGGUF(
            oneLayerExpertModel(GGUFTensorType::Q4_0, 3), 1, 2),
        std::invalid_argument);

    auto bad_k = oneLayerExpertModel(GGUFTensorType::Q4_0);
    bad_k.tensors.front().dimensions[0] = 48;
    EXPECT_THROW(
        (void)buildMoEOverlayLayerWeightManifestFromGGUF(bad_k, 1, 2),
        std::invalid_argument);

    auto bad_float = oneLayerExpertModel(GGUFTensorType::BF16);
    bad_float.tensors.front().dimensions.clear();
    EXPECT_THROW(
        (void)buildMoEOverlayLayerWeightManifestFromGGUF(
            bad_float, 1, 2),
        std::invalid_argument);
}

TEST(Test__MoEOverlayPhysicalResidencyFabric,
     InitiallyEmptyColdTierGetsExactPreallocatedPools)
{
    auto authority = std::make_shared<MoEOverlayResidencyAuthority>(
        MoEOverlayResidencyAuthority::Config{
            .initial_plan = twoCpuTierPlan(
                {0, 0}, RoutedExpertResidencyPolicy::StaticById),
            .model_metadata = {
                .num_layers = 1,
                .num_experts = 2,
                .d_model = 64,
                .routed_intermediate_size = 32,
                .routed_quant_type = "Q4_0",
            },
            .maintenance_mode = MoERebalanceRuntimeMode::Off,
            .histogram = nullptr,
            .perf_device = "cpu-hot/cpu-empty-cold",
        });
    const auto snapshot = authority->snapshot();
    ASSERT_NE(snapshot, nullptr);

    const std::array<MoEOverlayPreparedExpertPayload, 2> experts{
        makeSourceExpert(0, 0, 17),
        makeSourceExpert(0, 1, 93),
    };
    auto registry = makeRegistry(snapshot, experts);
    ASSERT_NE(registry->endpoint(1)->acquire(snapshot->epoch), nullptr)
        << "A fully empty participant still requires its epoch-one bank";

    const auto memory = admitCpuShadowPools(
        sourceProjectionSpecs().front().format,
        /*participant_count=*/2,
        /*slots_per_participant=*/2);
    auto fabric = MoEOverlayPhysicalResidencyFabric::create({
        .memory_authority = memory.authority,
        .registry = registry,
        .initial_snapshot = snapshot,
        .shadow_slots_per_endpoint_layer = 2,
        .staging_capacity_bytes = 64,
        .maximum_concurrent_cycles = 2,
        .perf_device = "cpu-hot/cpu-empty-cold",
    });
    const auto stats = fabric->stats();
    EXPECT_EQ(stats.endpoint_layer_pools, 2u);
    EXPECT_EQ(stats.endpoint_geometry_pools, 2u);
    EXPECT_EQ(stats.cpu_shadow_slots, 4u)
        << "Wave capacity must not be reduced to current endpoint occupancy";
    EXPECT_EQ(stats.gpu_shadow_slots, 0u);
    EXPECT_EQ(stats.persistent_transfer_lanes, 12u)
        << "Two concurrent cycles own gate/up/down workers for both logical "
           "participants sharing the CPU address";
    EXPECT_EQ(stats.maximum_parallel_cpu_copy_lanes, 4u);
    EXPECT_EQ(stats.parallel_cpu_copy_lane_reservations, 0u);
    EXPECT_EQ(stats.parallel_cpu_copy_lane_pool_exhaustions, 0u);
    EXPECT_EQ(stats.inference_stream_waits, 0u);
    EXPECT_EQ(stats.blocking_synchronizations, 0u);
    EXPECT_EQ(
        memory.authority->claimedBytes(
            DeviceId::cpu(),
            PhysicalMemoryOwner::ExpertShadowSlots,
            PhysicalMemoryMaterializationKind::NewAllocation),
        memory.bytes);
    fabric.reset();
    EXPECT_EQ(
        memory.authority->claimedBytes(
            DeviceId::cpu(),
            PhysicalMemoryOwner::ExpertShadowSlots,
            PhysicalMemoryMaterializationKind::NewAllocation),
        0u);
}

TEST(Test__MoEOverlayPhysicalResidencyFabric,
     SharedExactGeometryArenaRecyclesRetiredSlotsAcrossLayers)
{
    constexpr std::size_t kLayerCount = 2u;
    constexpr std::size_t kExpertCount = 3u;
    const ExpertWeightFormat format = ExpertWeightFormat::nativeQuantised({
        .codebook_id = native_quantised_formats::Q4_0.codebook_id,
        .is_superblock = native_quantised_formats::Q4_0.is_superblock,
        .present = true,
    });
    const auto plan = twoCpuTierPlan(
        {0, 0, 1},
        RoutedExpertResidencyPolicy::RoutedTierRebalanced,
        static_cast<int>(kLayerCount));
    const auto owner_map = MoEExpertOwnerMap::build(plan);

    DecodeExpertHistogramConfig histogram_config;
    histogram_config.num_layers = static_cast<int>(kLayerCount);
    histogram_config.num_experts = static_cast<int>(kExpertCount);
    histogram_config.top_k = 1;
    histogram_config.window_size = 2;
    histogram_config.sockets = {DeviceId::cpu(), DeviceId::cpu()};
    histogram_config.ownership = owner_map.layeredOwnership(
        static_cast<int>(kLayerCount), static_cast<int>(kExpertCount));
    auto histogram =
        std::make_shared<DecodeExpertHistogram>(histogram_config);
    auto authority = std::make_shared<MoEOverlayResidencyAuthority>(
        MoEOverlayResidencyAuthority::Config{
            .initial_plan = plan,
            .model_metadata = {
                .num_layers = static_cast<int>(kLayerCount),
                .num_experts = static_cast<int>(kExpertCount),
                .d_model = 64,
                .routed_intermediate_size = 32,
                .routed_quant_type = "Q4_0",
            },
            .maintenance_mode = MoERebalanceRuntimeMode::Dynamic,
            .histogram = histogram.get(),
            .perf_device = "cpu-shared-geometry-arena",
        });
    const auto initial_snapshot = authority->snapshot();
    ASSERT_NE(initial_snapshot, nullptr);

    const std::array<
        std::array<MoEOverlayPreparedExpertPayload, kExpertCount>,
        kLayerCount>
        experts{{
            {
                makeSourceExpertAtLayer(0, 0, 0, 11, format),
                makeSourceExpertAtLayer(0, 0, 1, 53, format),
                makeSourceExpertAtLayer(1, 0, 2, 97, format),
            },
            {
                makeSourceExpertAtLayer(0, 1, 0, 139, format),
                makeSourceExpertAtLayer(0, 1, 1, 181, format),
                makeSourceExpertAtLayer(1, 1, 2, 223, format),
            },
        }};
    auto registry = makeRegistry(initial_snapshot, experts);
    const auto memory = admitCpuShadowPools(
        format,
        /*participant_count=*/2,
        /*slots_per_participant=*/1);
    auto fabric = MoEOverlayPhysicalResidencyFabric::create({
        .memory_authority = memory.authority,
        .registry = registry,
        .initial_snapshot = initial_snapshot,
        .shadow_slots_per_endpoint_layer = 1,
        .staging_capacity_bytes = 64,
        .maximum_concurrent_cycles = 1,
        .perf_device = "cpu-shared-geometry-arena",
    });

    auto factory = test::MoEOverlayParticipantMigrationTestAccess::recordedComponentFactory({
        .registry = registry,
        .transfer_provider = fabric,
        .perf_device = "cpu-shared-geometry-arena",
    });
    MoEOverlayTierMigrationTransport transport({
        .factory = &factory,
        .projections_per_expert = 3,
        .perf_device = "cpu-shared-geometry-arena",
    });

    const auto commit_layer = [&](int layer_idx, std::uint64_t epoch)
    {
        const std::array<std::uint64_t, kExpertCount> counts{1u, 80u, 100u};
        histogram->mergeLayerCounts(
            layer_idx, counts.data(), static_cast<int>(counts.size()), false);
        const auto transaction = authority->proposeFromHistogram();
        ASSERT_TRUE(transaction.valid());
        ASSERT_EQ(transaction.candidate->epoch, epoch);
        ASSERT_EQ(transaction.migrations.size(), 2u);
        ASSERT_EQ(transaction.migration_cycles.size(), 1u);
        EXPECT_TRUE(std::all_of(
            transaction.migrations.begin(),
            transaction.migrations.end(),
            [&](const auto &migration)
            { return migration.layer_idx == layer_idx; }));

        auto progress = authority->beginApply(transaction, transport);
        ASSERT_EQ(progress.status, MoEOverlayResidencyApplyStatus::Started)
            << progress.error;
        bool committed = false;
        for (int poll = 0; poll < 4096; ++poll)
        {
            progress = authority->advanceBackground();
            ASSERT_TRUE(progress.ok()) << progress.error;
            if (progress.status == MoEOverlayResidencyApplyStatus::Published)
            {
                committed = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
        ASSERT_TRUE(committed);
        EXPECT_EQ(authority->pendingRetirementCount(), 0u);

        for (const auto &migration : transaction.migrations)
        {
            const auto bank = registry
                                  ->endpoint(
                                      migration.destination.owner_participant)
                                  ->acquire(epoch);
            ASSERT_NE(bank, nullptr);
            const auto &arrived =
                bank->layers[static_cast<std::size_t>(layer_idx)]
                    .experts[static_cast<std::size_t>(migration.expert_id)];
            ASSERT_TRUE(arrived.complete());
            EXPECT_EQ(
                livePreparedBytes(arrived),
                livePreparedBytes(
                    experts[static_cast<std::size_t>(layer_idx)]
                           [static_cast<std::size_t>(migration.expert_id)]));
        }
    };

    commit_layer(0, 2u);
    commit_layer(1, 3u);

    const auto stats = fabric->stats();
    EXPECT_EQ(stats.endpoint_layer_pools, 4u);
    EXPECT_EQ(stats.endpoint_geometry_pools, 2u)
        << "Each participant owns one exact-geometry arena shared by both layers";
    EXPECT_EQ(stats.cpu_shadow_slots, 2u)
        << "Global wave width, not layer count, owns physical shadow capacity";
    EXPECT_EQ(stats.adopted_initial_slots, 6u);
    EXPECT_EQ(stats.adopted_initial_slots_recycled, 4u);
    EXPECT_EQ(stats.waves_prepared, 2u);
    EXPECT_EQ(stats.waves_deferred, 0u);
    EXPECT_EQ(stats.waves_failed, 0u);
    EXPECT_EQ(
        memory.authority->claimedBytes(
            DeviceId::cpu(),
            PhysicalMemoryOwner::ExpertShadowSlots,
            PhysicalMemoryMaterializationKind::NewAllocation),
        memory.bytes);
}

TEST(Test__MoEOverlayPhysicalResidencyFabric,
     SingleShadowSlotSustainsRepeatedByteExactCpuRebalancingAndReusableSealingForEveryWeightFormat)
{
    struct FormatCase
    {
        const char *name;
        ExpertWeightFormat format;
    };
    const std::array format_cases{
        FormatCase{
            "Q4_0",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q4_0.codebook_id,
                .is_superblock = native_quantised_formats::Q4_0.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q4_1",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q4_1.codebook_id,
                .is_superblock = native_quantised_formats::Q4_1.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q5_0",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q5_0.codebook_id,
                .is_superblock = native_quantised_formats::Q5_0.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q5_1",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q5_1.codebook_id,
                .is_superblock = native_quantised_formats::Q5_1.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q8_0",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q8_0.codebook_id,
                .is_superblock = native_quantised_formats::Q8_0.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q8_1",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q8_1.codebook_id,
                .is_superblock = native_quantised_formats::Q8_1.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q2_K",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q2_K.codebook_id,
                .is_superblock = native_quantised_formats::Q2_K.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q3_K",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q3_K.codebook_id,
                .is_superblock = native_quantised_formats::Q3_K.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q4_K",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q4_K.codebook_id,
                .is_superblock = native_quantised_formats::Q4_K.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q5_K",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q5_K.codebook_id,
                .is_superblock = native_quantised_formats::Q5_K.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q6_K",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q6_K.codebook_id,
                .is_superblock = native_quantised_formats::Q6_K.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q8_K",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q8_K.codebook_id,
                .is_superblock = native_quantised_formats::Q8_K.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "IQ2_XXS",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::IQ2_XXS.codebook_id,
                .is_superblock = native_quantised_formats::IQ2_XXS.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "IQ2_XS",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::IQ2_XS.codebook_id,
                .is_superblock = native_quantised_formats::IQ2_XS.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "IQ3_XXS",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::IQ3_XXS.codebook_id,
                .is_superblock = native_quantised_formats::IQ3_XXS.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "IQ1_S",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::IQ1_S.codebook_id,
                .is_superblock = native_quantised_formats::IQ1_S.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "IQ4_NL",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::IQ4_NL.codebook_id,
                .is_superblock = native_quantised_formats::IQ4_NL.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "IQ3_S",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::IQ3_S.codebook_id,
                .is_superblock = native_quantised_formats::IQ3_S.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "IQ2_S",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::IQ2_S.codebook_id,
                .is_superblock = native_quantised_formats::IQ2_S.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "IQ4_XS",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::IQ4_XS.codebook_id,
                .is_superblock = native_quantised_formats::IQ4_XS.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "IQ1_M",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::IQ1_M.codebook_id,
                .is_superblock = native_quantised_formats::IQ1_M.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "MXFP4",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::MXFP4.codebook_id,
                .is_superblock = native_quantised_formats::MXFP4.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "Q2_0",
            ExpertWeightFormat::nativeQuantised({
                .codebook_id = native_quantised_formats::Q2_0.codebook_id,
                .is_superblock = native_quantised_formats::Q2_0.is_superblock,
                .present = true,
            }),
        },
        FormatCase{
            "FP16", ExpertWeightFormat::floating(TensorType::FP16)},
        FormatCase{
            "BF16", ExpertWeightFormat::floating(TensorType::BF16)},
        FormatCase{
            "FP32", ExpertWeightFormat::floating(TensorType::FP32)},
    };
    static_assert(
        format_cases.size() ==
        native_quantised_formats::kAllSourceFormats.size() + 3u);

    for (const auto &format_case : format_cases)
    {
        SCOPED_TRACE(format_case.name);
        const auto plan = twoCpuTierPlan(
            {0, 0, 1}, RoutedExpertResidencyPolicy::RoutedTierRebalanced);
        const auto owner_map = MoEExpertOwnerMap::build(plan);

        DecodeExpertHistogramConfig histogram_config;
        histogram_config.num_layers = 1;
        histogram_config.num_experts = 3;
        histogram_config.top_k = 1;
        histogram_config.window_size = 2;
        histogram_config.sockets = {DeviceId::cpu(), DeviceId::cpu()};
        histogram_config.ownership = owner_map.layeredOwnership(1, 3);
        auto histogram =
            std::make_shared<DecodeExpertHistogram>(histogram_config);
        auto authority = std::make_shared<MoEOverlayResidencyAuthority>(
            MoEOverlayResidencyAuthority::Config{
                .initial_plan = plan,
                .model_metadata = {
                    .num_layers = 1,
                    .num_experts = 3,
                    .d_model = 64,
                    .routed_intermediate_size = 32,
                    .routed_quant_type = format_case.name,
                },
                .maintenance_mode = MoERebalanceRuntimeMode::Dynamic,
                .histogram = histogram.get(),
                .perf_device = "cpu-hot/cpu-cold",
            });
        const auto initial_snapshot = authority->snapshot();
        ASSERT_NE(initial_snapshot, nullptr);

        const std::array<MoEOverlayPreparedExpertPayload, 3> experts{
            makeSourceExpert(0, 0, 11, format_case.format),
            makeSourceExpert(0, 1, 93, format_case.format),
            makeSourceExpert(1, 2, 177, format_case.format),
        };
        const std::array expected{
            livePreparedBytes(experts[0]),
            livePreparedBytes(experts[1]),
            livePreparedBytes(experts[2]),
        };
        auto registry = makeRegistry(initial_snapshot, experts);
        const auto memory = admitCpuShadowPools(
            format_case.format,
            /*participant_count=*/2,
            /*slots_per_participant=*/1);
        auto fabric = MoEOverlayPhysicalResidencyFabric::create({
            .memory_authority = memory.authority,
            .registry = registry,
            .initial_snapshot = initial_snapshot,
            .shadow_slots_per_endpoint_layer = 1,
            .staging_capacity_bytes = 64,
            .perf_device = "cpu-hot/cpu-cold",
        });

        auto factory = test::MoEOverlayParticipantMigrationTestAccess::recordedComponentFactory({
            .registry = registry,
            .transfer_provider = fabric,
            .perf_device = "cpu-hot/cpu-cold",
        });
        MoEOverlayTierMigrationTransport transport({
            .factory = &factory,
            .projections_per_expert = 3,
            .perf_device = "cpu-hot/cpu-cold",
        });

        const auto commit_window =
            [&](const std::array<std::uint64_t, 3> &counts,
                std::uint64_t expected_epoch)
        {
            /* Rotation clears the previous evidence bank, so each wave is
             * driven solely by this window's deliberately reversed expert
             * temperature. */
            histogram->mergeLayerCounts(0, counts.data(), 3, false);
            const auto transaction = authority->proposeFromHistogram();
            ASSERT_TRUE(transaction.valid());
            ASSERT_EQ(transaction.candidate->epoch, expected_epoch);
            ASSERT_EQ(transaction.migrations.size(), 2u);
            ASSERT_EQ(transaction.migration_cycles.size(), 1u);

            auto progress = authority->beginApply(transaction, transport);
            ASSERT_EQ(
                progress.status,
                MoEOverlayResidencyApplyStatus::Started)
                << progress.error;

            bool committed = false;
            for (int poll = 0; poll < 4096; ++poll)
            {
                progress = authority->advanceBackground();
                ASSERT_TRUE(progress.ok()) << progress.error;
                if (progress.status ==
                    MoEOverlayResidencyApplyStatus::Published)
                {
                    committed = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            }
            ASSERT_TRUE(committed)
                << "Bounded CPU-copy polling did not publish epoch "
                << expected_epoch;
            EXPECT_EQ(authority->pendingRetirementCount(), 0u)
                << "Ticket-free publication must recycle the old physical "
                   "bank before the next wave";

            for (const auto &migration : transaction.migrations)
            {
                const auto bank =
                    registry
                        ->endpoint(
                            migration.destination.owner_participant)
                        ->acquire(transaction.candidate->epoch);
                ASSERT_NE(bank, nullptr);
                const auto &arrived =
                    bank->layers[static_cast<std::size_t>(
                                     migration.layer_idx)]
                        .experts[static_cast<std::size_t>(
                            migration.expert_id)];
                ASSERT_TRUE(arrived.complete());
                EXPECT_EQ(
                    livePreparedBytes(arrived),
                    expected[static_cast<std::size_t>(migration.expert_id)])
                    << "Published destination bytes differ from expert "
                    << migration.expert_id << " at epoch " << expected_epoch;
            }
        };

        /*
         * Expert 1 remains in its loader-owned slot through epoch two and
         * departs only in the second wave. Reaching epoch four with one shadow
         * allocation proves bootstrap retirement keys physical birth at epoch
         * one while the retirement fence may name a later bank. The third
         * arrival then consumes that reclaimed slot and also proves later
         * lease-managed reuse.
         */
        commit_window({1, 80, 100}, 2);
        commit_window({100, 1, 80}, 3);
        commit_window({80, 100, 1}, 4);

        const auto fabric_stats = fabric->stats();
        EXPECT_EQ(fabric_stats.adopted_initial_slots, 3u);
        EXPECT_EQ(fabric_stats.adopted_initial_slots_recycled, 3u);
        EXPECT_EQ(fabric_stats.cpu_shadow_slots, 2u);
        EXPECT_EQ(fabric_stats.waves_prepared, 3u);
        EXPECT_EQ(fabric_stats.waves_deferred, 0u);
        EXPECT_EQ(fabric_stats.waves_failed, 0u);
        EXPECT_EQ(fabric_stats.projection_operations_prepared, 18u);
        EXPECT_EQ(fabric_stats.cpu_copy_operations, 18u);
        EXPECT_EQ(fabric_stats.persistent_transfer_lanes, 6u);
        EXPECT_EQ(fabric_stats.maximum_parallel_cpu_copy_lanes, 2u);
        EXPECT_EQ(fabric_stats.parallel_cpu_copy_lane_reservations, 18u);
        EXPECT_EQ(fabric_stats.parallel_cpu_copy_lane_pool_exhaustions, 0u);
        EXPECT_EQ(fabric_stats.maximum_concurrent_cpu_copy_operations, 6u)
            << "All gate/up/down operations for both cycle edges must reach "
               "the launch barrier before any CPU copy starts";
        EXPECT_EQ(fabric_stats.active_cpu_copy_operations, 0u);
        EXPECT_EQ(fabric_stats.gpu_cpu_operations, 0u);
        EXPECT_EQ(fabric_stats.inference_stream_waits, 0u);
        EXPECT_EQ(fabric_stats.blocking_synchronizations, 0u);

        const auto transport_stats = transport.stats();
        EXPECT_EQ(transport_stats.waves_started, 3u);
        EXPECT_EQ(transport_stats.transfer_operations_completed, 18u);
        EXPECT_EQ(transport_stats.commits_completed, 3u);
        EXPECT_EQ(transport_stats.inference_stream_waits, 0u);
        EXPECT_EQ(transport_stats.blocking_synchronizations, 0u);

        const auto authority_stats = authority->stats();
        EXPECT_EQ(authority_stats.committed_waves, 3u);
        EXPECT_EQ(authority_stats.committed_migrations, 6u);
        EXPECT_EQ(authority_stats.promotions, 3u);
        EXPECT_EQ(authority_stats.demotions, 3u);
        EXPECT_EQ(authority_stats.cross_domain_migrations, 6u);

        const auto restored = authority->snapshot();
        ASSERT_NE(restored, nullptr);
        ASSERT_EQ(restored->epoch, 4u);
        std::string seal_error;
        const auto seal = fabric->sealReusableInitialPlacement(
            restored->epoch, &seal_error);
        ASSERT_TRUE(seal.has_value()) << seal_error;
        ASSERT_TRUE(seal->valid());
        EXPECT_EQ(
            seal->canonical_owner_map.owners().size(),
            initial_snapshot->owner_map.owners().size());
        EXPECT_EQ(
            seal->canonical_owner_map.participants().size(),
            initial_snapshot->owner_map.participants().size());
        EXPECT_EQ(seal->retained_canonical_experts, 2u);
        EXPECT_EQ(seal->compacted_shadow_experts, 1u)
            << "The final closed cycle deliberately leaves one restored expert "
               "in the generic shadow arena; terminal sealing must copy it into "
               "the newly retired loader allocation";

        std::array<bool, 3> observed{};
        for (const auto &bank : seal->local_banks)
        {
            ASSERT_EQ(bank.layers.size(), 1u);
            EXPECT_EQ(
                bank.layers.front().resident_mask,
                seal->canonical_owner_map.expertMaskForParticipant(
                    0, bank.participant_id, 3))
                << "The terminal seal must carry its own exact registry-rebind "
                   "owner map even when its durable epoch differs from setup";
            for (int expert_id = 0; expert_id < 3; ++expert_id)
            {
                if (!bank.layers.front().resident_mask.at(
                        static_cast<std::size_t>(expert_id)))
                {
                    continue;
                }
                const auto &payload = bank.layers.front().experts.at(
                    static_cast<std::size_t>(expert_id));
                ASSERT_TRUE(payload.complete());
                EXPECT_EQ(
                    livePreparedBytes(payload),
                    expected[static_cast<std::size_t>(expert_id)]);
                observed[static_cast<std::size_t>(expert_id)] = true;
            }
        }
        EXPECT_TRUE(std::all_of(
            observed.begin(), observed.end(), [](bool value) { return value; }));

        const auto repeated_seal = fabric->sealReusableInitialPlacement(
            restored->epoch, &seal_error);
        ASSERT_TRUE(repeated_seal.has_value()) << seal_error;
        EXPECT_EQ(
            repeated_seal->compacted_shadow_experts,
            seal->compacted_shadow_experts)
            << "A sealed fabric returns the immutable terminal value instead of "
               "replaying physical copies";
    }
}

/** @test Recycle installed GPU residents using the family's exact allocation identity.
 * The descriptors borrow aligned backing here, without requiring a GPU context.
 * The companion CPU fabric test runs actual resident preparation and slot recycling.
 */
TEST(Test__MoEOverlayPhysicalResidencyFabric, InitialGpuSlotAdoptionUsesExactFamily)
{
    using Pool = GpuExpertSlotPool;
    namespace sb = native_quantised_superblock;
    constexpr int N = 64, K = 256;
    alignas(8) std::array<uint8_t, N * K> payload{}, primary{}, secondary{}, effective{};
    unsigned coded_formats = 0, per_block_formats = 0;
    for (const auto &entry : native_quantised_formats::kAllSourceFormats)
    {
        SCOPED_TRACE(entry.quant_type);
        const auto &source = *entry.metadata;
        const auto format = ExpertWeightFormat::nativeQuantised({source.codebook_id, source.is_superblock, true});
        const auto exec = canonicalDeviceVnniFormat(source);
        const bool coded = cpu::native_quantised::migrationUsesSuperblockCodes(source);
        coded ? ++coded_formats : ++per_block_formats;
        for (const auto phase : {uint8_t{0}, uint8_t{3}})
        {
            if (!coded && phase) continue;
            auto family = Pool::migrationProjectionSpec("gate", N, K, format, phase);
            const auto info = gpuPreparedWeightPoolAllocation(source, GPUPreparedWeightPoolLayout::MigrationReusable);
            const bool in_payload = coded && sb::superblockCodeInPayload(exec.codebook_id);
            const auto layout = coded ? nativeQuantisedMetadataLayout(NativeQuantisedMetadataRepresentation::SuperblockCoded, phase) : uint8_t{0};
            const auto resident = makeGpuExpertPackedDescriptor({
                .payload = payload.data(), .scales = in_payload ? payload.data() : primary.data(),
                .mins = info.has_mins ? secondary.data() : nullptr, .emins = info.has_emins ? effective.data() : nullptr,
                .n = N, .k = K, .blocks_per_row = K / 32, .codebook_id = exec.codebook_id,
                .allocation_payload_bytes_per_block = info.payload_bytes_per_block,
                .allocation_has_mins = uint8_t(info.has_mins), .allocation_has_emins = uint8_t(info.has_emins),
                .metadata_layout = layout}, exec.payload_bytes_per_block, exec.is_asymmetric, exec.has_emins);
            const auto adopted = Pool::adoptResidentProjection(family, resident);
            EXPECT_EQ(adopted.spec, family);
            EXPECT_EQ(adopted.slot.metadata_layout, layout);
            EXPECT_EQ(adopted.slot.payload_bytes, resident.allocationPayloadBytes());
            EXPECT_EQ(adopted.slot.mins_bytes, resident.allocationMinsBytes());
            EXPECT_EQ(adopted.slot.d_native_quantised_payload, payload.data());
            EXPECT_EQ(adopted.slot.d_native_quantised_scales, resident.ptrs.d_scales);
            auto wrong = resident;
            if (coded)
            {
                wrong.metadata_layout = nativeQuantisedMetadataLayout(NativeQuantisedMetadataRepresentation::SuperblockCoded, (phase + 1) % 8);
                EXPECT_THROW((void)Pool::adoptResidentProjection(family, wrong), std::invalid_argument);
                wrong = resident;
                wrong.allocation_has_mins = false; // A legacy symmetric slot cannot hold the coded header.
            }
            else
                wrong.allocation_payload_bytes_per_block = 0; // Immutable, non-recyclable packed root.
            EXPECT_THROW((void)Pool::adoptResidentProjection(family, wrong), std::invalid_argument);
        }
    }
    EXPECT_EQ(coded_formats, 13u);
    EXPECT_EQ(coded_formats + per_block_formats, native_quantised_formats::kAllSourceFormats.size());
    for (const auto type : {TensorType::FP16, TensorType::BF16, TensorType::FP32})
    {
        constexpr int Width = 32;
        const auto format = ExpertWeightFormat::floating(type);
        auto family = Pool::migrationProjectionSpec("down", N, Width, format, 0);
        const ContiguousFloatingPointWeightDescriptor resident{
            payload.data(), type, N, Width, N * Width * format.floatingElementBytes()};
        const auto adopted = Pool::adoptResidentProjection(family, resident);
        EXPECT_EQ(adopted.spec, family);
        EXPECT_EQ(adopted.slot.payload_bytes, resident.bytes);
        EXPECT_EQ(adopted.slot.d_native_quantised_payload, payload.data());
        EXPECT_EQ(adopted.slot.metadata_layout, 0u);
    }
}

/**
 * @brief Every prepared format moves and seals at global stage coordinates.
 *
 * Two owned layers share one shadow slot per participant. The test sends one
 * complete cycle through the real CPU provider and restores it before sealing;
 * exact bytes and PMA charges prove both correctness and compact storage.
 */
TEST(Test__MoEOverlayPhysicalResidencyFabric, PipelineStageTransfersAndSealsEveryPreparedFormat)
{
    std::vector<ExpertWeightFormat> formats;
    for (const auto &source : native_quantised_formats::kAllSourceFormats)
        formats.push_back(ExpertWeightFormat::nativeQuantised({
            .codebook_id = source.metadata->codebook_id,
            .is_superblock = source.metadata->is_superblock, .present = true,
        }));
    for (const auto type : {TensorType::FP16, TensorType::BF16, TensorType::FP32})
        formats.push_back(ExpertWeightFormat::floating(type));
    for (std::size_t format_index = 0; format_index < formats.size(); ++format_index)
    for (const int first : {32, 40})
    {
        SCOPED_TRACE(format_index);
        SCOPED_TRACE(first);
        const auto format = formats[format_index];
        auto make_snapshot = [first](std::uint64_t epoch, bool swapped)
        {
            auto plan = twoCpuTierPlan({0, 1}, RoutedExpertResidencyPolicy::RoutedTierRebalanced, 2);
            plan.first_model_layer = first;
            for (auto &row : plan.placements) row.layer += first;
            if (swapped) plan.placements[1].routed_expert_tier = {1, 0};
            auto snapshot = std::make_shared<MoEOverlayResidencySnapshot>();
            snapshot->epoch = epoch;
            snapshot->placement_plan = std::make_shared<const MoERoutedExpertPlacementPlan>(plan);
            snapshot->owner_map = MoEExpertOwnerMap::build(plan);
            snapshot->layered_ownership = snapshot->owner_map.layeredOwnership(2, 2, first);
            return snapshot;
        };
        const auto initial = make_snapshot(1, false);
        const std::array<std::array<MoEOverlayPreparedExpertPayload, 2>, 2> experts{{
            {makeSourceExpertAtLayer(0, first, 0, 11, format),
             makeSourceExpertAtLayer(1, first, 1, 53, format)},
            {makeSourceExpertAtLayer(0, first + 1, 0, 139, format),
             makeSourceExpertAtLayer(1, first + 1, 1, 223, format)},
        }};
        auto registry = makeRegistry(initial, experts);
        const auto memory = admitCpuShadowPools(format, 2, 1);
        auto fabric = MoEOverlayPhysicalResidencyFabric::create({
            .memory_authority = memory.authority, .registry = registry,
            .initial_snapshot = initial, .shadow_slots_per_endpoint_layer = 1,
            .staging_capacity_bytes = 64, .maximum_concurrent_cycles = 1,
        });
        ASSERT_EQ(fabric->stats().endpoint_layer_pools, 4u);
        EXPECT_EQ(memory.authority->claimedBytes(DeviceId::cpu(),
            PhysicalMemoryOwner::ExpertShadowSlots, PhysicalMemoryMaterializationKind::NewAllocation), memory.bytes);
        {
            auto factory = test::MoEOverlayParticipantMigrationTestAccess::recordedComponentFactory({.registry = registry, .transfer_provider = fabric});
            MoEOverlayTierMigrationTransport transport({.factory = &factory, .projections_per_expert = 3});
            std::shared_ptr<const MoEOverlayResidencySnapshot> previous = initial;
            for (const std::uint64_t epoch : {2u, 3u})
            {
                const auto candidate = make_snapshot(epoch, epoch == 2);
                MoEOverlayResidencyTransaction transaction{
                    .expected_epoch = epoch - 1, .previous = previous, .candidate = candidate,
                };
                for (const int expert : {0, 1})
                {
                    const auto source = *previous->owner_map.ownerFor(first + 1, expert);
                    const auto destination = *candidate->owner_map.ownerFor(first + 1, expert);
                    transaction.migrations.push_back({
                        .layer_idx = first + 1, .expert_id = expert, .estimated_weight_bytes = memory.bytes / 2,
                        .direction = source.tier_idx < destination.tier_idx
                            ? MoEOverlayTierMigrationDirection::Demotion : MoEOverlayTierMigrationDirection::Promotion,
                        .source = source, .destination = destination,
                    });
                    transaction.shadow_requirements.push_back({
                        .layer_idx = first + 1, .tier_idx = destination.tier_idx,
                        .destination_participant = destination.owner_participant, .slot_count = 1,
                    });
                }
                transaction.migration_cycles = {{.layer_idx = first + 1, .migration_indices = {0, 1}}};
                ASSERT_TRUE(transaction.valid());
                auto started = transport.beginStage(transaction);
                ASSERT_EQ(started.status, MoEOverlayResidencyStageStartStatus::Started) << started.error;
                ASSERT_TRUE(started.valid());
                auto &wave = *started.wave;
                std::string error;
                auto progress = MoEOverlayResidencyWaveProgress::Pending;
                for (int poll = 0; poll < 4096 && progress == MoEOverlayResidencyWaveProgress::Pending; ++poll)
                {
                    // The composite transport starts every admitted projection
                    // before waiting for the whole-wave CPU launch barrier.
                    progress = wave.pollStage(&error);
                    if (progress == MoEOverlayResidencyWaveProgress::Pending)
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
                if (progress != MoEOverlayResidencyWaveProgress::Ready)
                {
                    wave.abortStaged();
                    std::string abort_error;
                    for (int poll = 0; poll < 4096 &&
                         wave.pollAbort(&abort_error) == MoEOverlayResidencyWaveProgress::Pending; ++poll)
                        std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
                ASSERT_EQ(progress, MoEOverlayResidencyWaveProgress::Ready) << error;
                ASSERT_TRUE(wave.beginPrepare(&error)) << error;
                ASSERT_EQ(wave.pollPrepare(&error), MoEOverlayResidencyWaveProgress::Ready) << error;
                ASSERT_TRUE(wave.beginPublication(&error)) << error;
                ASSERT_EQ(wave.pollPublication(&error), MoEOverlayResidencyWaveProgress::Ready) << error;
                wave.markAuthorityPublished();
                EXPECT_EQ(wave.pollRetirementFence({
                    .admission = MoEOverlayRetirementAdmissionState::Open,
                    .readers = MoEOverlayRetirementReaderState::Active}, &error),
                    MoEOverlayRetirementFenceProgress::Pending);
                ASSERT_EQ(wave.pollRetirementFence({
                    .admission = MoEOverlayRetirementAdmissionState::Open,
                    .readers = MoEOverlayRetirementReaderState::Drained}, &error),
                    MoEOverlayRetirementFenceProgress::ReadyToCloseAdmission) << error;
                EXPECT_EQ(wave.pollRetirementFence({
                    .admission = MoEOverlayRetirementAdmissionState::Closed,
                    .readers = MoEOverlayRetirementReaderState::Active}, &error),
                    MoEOverlayRetirementFenceProgress::Pending);
                ASSERT_EQ(wave.pollRetirementFence({
                    .admission = MoEOverlayRetirementAdmissionState::Closed,
                    .readers = MoEOverlayRetirementReaderState::Drained}, &error),
                    MoEOverlayRetirementFenceProgress::ReadyToRetire) << error;
                wave.retirePrevious();
                for (const int participant : {0, 1})
                {
                    const auto bank = registry->endpoint(participant)->acquire(epoch);
                    ASSERT_TRUE(bank);
                    EXPECT_EQ(bank->layers.size(), 2u);
                    for (const int row : {0, 1})
                    {
                        const auto &layer = bank->layerForModelLayer(first + row);
                        EXPECT_EQ(layer.resident_mask, candidate->owner_map.expertMaskForParticipant(first + row, participant, 2));
                        for (const int expert : {0, 1})
                            if (layer.resident_mask[expert])
                                EXPECT_EQ(livePreparedBytes(layer.experts[expert]), livePreparedBytes(experts[row][expert]));
                    }
                }
                previous = candidate;
            }
            std::string error;
            const auto seal = fabric->sealReusableInitialPlacement(3, &error);
            ASSERT_TRUE(seal) << error;
            EXPECT_TRUE(seal->valid());
            for (const auto &bank : seal->local_banks)
            {
                EXPECT_EQ(bank.first_model_layer, first);
                EXPECT_EQ(bank.layers.size(), 2u);
            }
            EXPECT_EQ(fabric->stats().cpu_copy_operations, 12u);
            EXPECT_EQ(fabric->stats().blocking_synchronizations, 0u);
        }
        fabric.reset();
        EXPECT_EQ(memory.authority->claimedBytes(DeviceId::cpu(),
            PhysicalMemoryOwner::ExpertShadowSlots, PhysicalMemoryMaterializationKind::NewAllocation), 0u);
    }
}

/** @brief Foreign manifests and registries fail before claiming any physical shadow bytes. */
TEST(Test__MoEOverlayPhysicalResidencyFabric, PipelineStageRejectsForeignFabricAdmission)
{
    const auto make_snapshot = [](int first)
    {
        auto plan = twoCpuTierPlan({0, 1}, RoutedExpertResidencyPolicy::RoutedTierRebalanced);
        plan.first_model_layer = first;
        plan.placements.front().layer = first;
        auto snapshot = std::make_shared<MoEOverlayResidencySnapshot>();
        snapshot->epoch = 1;
        snapshot->placement_plan = std::make_shared<const MoERoutedExpertPlacementPlan>(plan);
        snapshot->owner_map = MoEExpertOwnerMap::build(plan);
        snapshot->layered_ownership = snapshot->owner_map.layeredOwnership(1, 2, first);
        return snapshot;
    };
    const auto initial = make_snapshot(32);
    const auto format = sourceProjectionSpecs().front().format;
    const std::array<MoEOverlayPreparedExpertPayload, 2> experts{
        makeSourceExpertAtLayer(0, 32, 0, 11), makeSourceExpertAtLayer(1, 32, 1, 53)};
    const auto registry = makeRegistry(initial, experts);
    const auto memory = admitCpuShadowPools(format, 2, 1);
    MoEOverlayPhysicalResidencyFabric::Config config{
        .memory_authority = memory.authority, .registry = registry,
        .initial_snapshot = initial, .shadow_slots_per_endpoint_layer = 1,
        .staging_capacity_bytes = 64, .maximum_concurrent_cycles = 1,
    };
    config.layer_weight_manifest = buildMoEOverlayLayerWeightManifestFromGGUF(
        oneLayerExpertModel(GGUFTensorType::Q4_0, 2, 40), 1, 2, 40);
    EXPECT_THROW((void)MoEOverlayPhysicalResidencyFabric::create(config), std::invalid_argument);
    config.layer_weight_manifest = buildMoEOverlayLayerWeightManifestFromGGUF(
        oneLayerExpertModel(GGUFTensorType::Q4_0, 2, 32), 1, 2, 32);
    config.layer_weight_manifest.push_back(config.layer_weight_manifest.front());
    EXPECT_THROW((void)MoEOverlayPhysicalResidencyFabric::create(config), std::invalid_argument);
    config.layer_weight_manifest.clear();
    config.initial_snapshot = make_snapshot(40);
    EXPECT_THROW((void)MoEOverlayPhysicalResidencyFabric::create(config), std::runtime_error);
    EXPECT_EQ(memory.authority->claimedBytes(DeviceId::cpu(),
        PhysicalMemoryOwner::ExpertShadowSlots, PhysicalMemoryMaterializationKind::NewAllocation), 0u);
}


/** @test Real CPU maintenance preserves offset, replay lifecycle and backing lifetime across aliases. */
TEST(Test__MoEOverlayPhysicalResidencyFabric, CPUHostMaintenanceStageOffsetLifetimeAndReplay)
{
    for (int replay = 0; replay < 2; ++replay)
    {
        CPUHostMaintenanceFixture fixture;
        const auto demand_live = fixture.memory->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ExecutionWorkspace,
            PhysicalMemoryMaterializationKind::NewAllocation);
        auto owner = std::make_shared<MoEOverlayCPUHostMaintenance>(fixture.config);
        EXPECT_FALSE(owner->ready());
        EXPECT_THROW(owner->start(), std::logic_error);
        owner->prepare();
        ASSERT_TRUE(owner->ready());
        EXPECT_EQ(fixture.memory->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ExecutionWorkspace,
            PhysicalMemoryMaterializationKind::NewAllocation), demand_live)
            << "Prepared service scratch retires before the background owner publishes";
        EXPECT_GT(fixture.liveShadows(), 0u);
        EXPECT_NO_THROW(owner->requireScope(fixture.authority.get(), fixture.residency.get(), fixture.metadata));
        auto alias = owner;
        owner->start();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
        while (!fixture.authority->hasEconomyCertification() && owner->service()->healthy() &&
            std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
        ASSERT_TRUE(owner->service()->healthy()) << owner->service()->failureMessage();
        ASSERT_TRUE(owner->service()->measurementReadiness().ready());
        ASSERT_TRUE(fixture.authority->hasEconomyCertification());
        (void)fixture.authority->activateOptimizationDemandAtRequestBoundary();
        owner->notify({.phase = MoEOverlayInferenceProgressPhase::Decode, .completed_logical_tokens = 3});
        owner->stopAndDrain();
        EXPECT_FALSE(owner->ready());
        const auto seal = owner->restorePreparedPlacement();
        EXPECT_TRUE(seal.valid());
        EXPECT_EQ(seal.canonical_owner_map.layeredOwnership(1, 2, 32).firstModelLayer(), 32);
        EXPECT_THROW(owner->start(), std::logic_error);
        EXPECT_NO_THROW(owner->stopAndDrain());
        owner.reset();
        EXPECT_GT(fixture.liveShadows(), 0u);
        alias.reset();
        EXPECT_EQ(fixture.liveShadows(), 0u);
    }
}

/** @test A frozen permit without shadow capacity fails and retires every partial physical root. */
TEST(Test__MoEOverlayPhysicalResidencyFabric, CPUHostMaintenanceFailureRetiresExactRoots)
{
    CPUHostMaintenanceFixture fixture(false);
    const auto before = fixture.memory->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ExecutionWorkspace,
        PhysicalMemoryMaterializationKind::NewAllocation);
    auto owner = std::make_shared<MoEOverlayCPUHostMaintenance>(fixture.config);
    try
    {
        owner->prepare();
        FAIL() << "Missing frozen shadow admission unexpectedly materialized maintenance";
    }
    catch (const std::exception &error)
    {
        EXPECT_NE(std::string(error.what()).find("Physical memory live claim exceeds admitted expert_shadow_slots"), std::string::npos)
            << error.what();
    }
    EXPECT_FALSE(owner->ready());
    EXPECT_EQ(fixture.liveShadows(), 0u);
    EXPECT_EQ(fixture.memory->claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::ExecutionWorkspace,
        PhysicalMemoryMaterializationKind::NewAllocation), before);
    EXPECT_NO_THROW(owner->stopAndDrain());
}

/** @test Stage global origin, histogram ownership and original PMA permit cannot be substituted. */
TEST(Test__MoEOverlayPhysicalResidencyFabric, CPUHostMaintenanceRejectsForeignScopeAndAdmission)
{
    CPUHostMaintenanceFixture fixture;
    auto owner = std::make_shared<MoEOverlayCPUHostMaintenance>(fixture.config);
    auto changed = fixture.metadata; changed.first_model_layer = 0;
    EXPECT_THROW(owner->requireScope(fixture.authority.get(), fixture.residency.get(), changed), std::invalid_argument);
    EXPECT_THROW(owner->requireScope(nullptr, fixture.residency.get(), fixture.metadata), std::invalid_argument);
    auto config = fixture.config; config.admission.reset();
    EXPECT_THROW(MoEOverlayCPUHostMaintenance{config}, std::invalid_argument);
    config = fixture.config; config.topology = ExpertHistogramProductionTopology::forRetainedExecution(1, 1,
        ExpertHistogramServingRegime::Serial);
    EXPECT_THROW(MoEOverlayCPUHostMaintenance{config}, std::invalid_argument);
    EXPECT_EQ(fixture.liveShadows(), 0u);
}

/** @brief Unpriced GPU endpoints stay empty; priced missing sources fail before native admission. */
TEST(Test__MoEOverlayPhysicalResidencyFabric, PreparedGPUServiceMissingResidentClassIsNotFabricated)
{
    for (bool rocm : {false, true})
    {
        auto plan = twoCpuTierPlan({1, 1}, RoutedExpertResidencyPolicy::RoutedTierRebalanced);
        plan.domains.front().participants = {rocm ? GlobalDeviceAddress::rocm(0) : GlobalDeviceAddress::cuda(0)};
        plan.domains.front().backend = rocm ? CollectiveBackendType::RCCL : CollectiveBackendType::NCCL;
        MoEOverlayParticipantResidencyRegistry registry({
            .owner_map = MoEExpertOwnerMap::build(plan), .local_participant_ids = {0},
            .num_layers = 1, .num_experts = 2, .initial_epoch = 1,
            .collect_economy_service_measurements = true});
        const auto manifest = buildMoEOverlayLayerWeightManifestFromGGUF(
            oneLayerExpertModel(GGUFTensorType::Q4_0, 2), 1, 2);
        const MoEOverlayEconomyCalibrationLayerCatalog catalog(manifest);
        const auto resource = admitCpuShadowPools(sourceProjectionSpecs().front().format, 2, 1)
            .authority->admission()->plan().resources().front().resource();
        PhysicalMemoryPlanBuilder builder;
        builder.add(resource, PhysicalMemoryOwner::ExecutionWorkspace, 1);
        auto memory = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(builder.build()), 0);
        const ExpertHistogramProductionTopology priced({{true, true, true}}, {{false, true, false}});
        const std::vector<MoEOverlayParticipantLayerServiceTotals> zero{{.participant_id = 0, .layer = 0}};
        const auto gaps = catalog.serviceEvidenceGaps(zero, {0}, priced);
        ASSERT_EQ(gaps.size(), 1u); // Reachable unpriced phases author no obligation.
        EXPECT_EQ(gaps.front().source, ExpertHistogramSource::PrefillChunk);
        MoEOverlayParticipantResidencyRegistry idle({
            .owner_map = MoEExpertOwnerMap::build(plan), .local_participant_ids = {},
            .num_layers = 1, .num_experts = 2, .initial_epoch = 1,
            .collect_economy_service_measurements = true});
        EXPECT_TRUE(MoEOverlayCPUServiceMeasurement::measure(idle, 1, catalog,
            priced, {.d_model = 64, .intermediate = 32}, memory).empty());
        try
        {
            (void)MoEOverlayCPUServiceMeasurement::measure(registry, 1, catalog,
                priced, {.d_model = 64, .intermediate = 32}, memory);
            FAIL() << "Priced absent resident source was accepted";
        }
        catch (const std::logic_error &error)
        {
            EXPECT_NE(std::string(error.what()).find("priced class has no matching movable resident source"), std::string::npos);
            EXPECT_NE(std::string(error.what()).find("participant=0"), std::string::npos);
        }
    }
}

/** @test A partial MXFP4 slot must seal after a live-only transfer, without repairing invalid live exponents. */
TEST(Test__MoEOverlayPhysicalResidencyFabric, MXFP4PublicationNormalizesOnlyPaddingExponents)
{
    using namespace cpu::native_quantised;
    const auto &source = native_quantised_formats::MXFP4;
    const auto expert = makeSourceExpert(0, 0, 19, ExpertWeightFormat::nativeQuantised({
        .codebook_id = source.codebook_id, .is_superblock = source.is_superblock, .present = true}));
    const auto engine = expert.gate();
    const auto *packed = engine->exportCPUNativeQuantisedPackedWeights();
    ASSERT_NE(packed, nullptr);
    ASSERT_EQ(packed->scaleEncoding(), CPUNativeQuantisedScaleEncoding::E8M0);
    ASSERT_EQ(packed->N, 32);
    ASSERT_GT(packed->blocks_per_row, 1);
    const auto expected = livePreparedBytes(expert);
    auto retired = engine->beginRetiredCPUNativeQuantisedRewrite();
    ASSERT_FALSE(retired.empty());
    EXPECT_FALSE(packed->publicationSealed());
    for (int b = 0; b < packed->blocks_per_row; ++b)
    {
        const auto offset = packed->geometry().blockOffset(0, b);
        // A compact transfer never writes this slot's padding. Leave a
        // payload canary there too, proving that the repair touches only the
        // actual field scanned at admission, not the whole padded column.
        retired[offset + packed->N * 4] = 0x5a;
        auto *plane = retired.data() + offset + packed->data_stride;
        std::fill(plane + packed->N, plane + 64, std::uint8_t{0xff});
    }
    auto &live = retired[packed->data_stride];
    const auto saved = live;
    live = 0xff;
    EXPECT_THROW(engine->admitCPUNativeQuantisedPublication(), std::invalid_argument);
    EXPECT_FALSE(packed->publicationSealed());
    EXPECT_EQ(live, 0xff);
    live = saved;
    ASSERT_NO_THROW(engine->admitCPUNativeQuantisedPublication());
    EXPECT_EQ(livePreparedBytes(expert), expected);
    const auto view = packed->readView();
    for (int b = 0; b < packed->blocks_per_row; ++b)
    {
        const auto *plane = view.admittedE8M0Scales(0, b);
        EXPECT_TRUE(std::all_of(plane + packed->N, plane + 64, [](auto e) { return e == 0; }));
        EXPECT_EQ(view.bytes()[view.geometry().blockOffset(0, b) + packed->N * 4], 0x5a);
    }
}

/** @test The independent equality oracle ignores only inactive padding and detects every live field class. */
TEST(Test__MoEOverlayPhysicalResidencyFabric, LiveNativeOracleDistinguishesDirtyPaddingAndEveryEncodedField)
{
    for(const auto& format:native_quantised_formats::kAllSourceFormats) {
        SCOPED_TRACE(format.quant_type);
        const auto source_format=ExpertWeightFormat::nativeQuantised({.codebook_id=format.metadata->codebook_id,
            .is_superblock=format.metadata->is_superblock,.present=true});
        auto original=makeSourceExpert(0,0,19,source_format);
        auto changed=makeSourceExpert(1,0,19,source_format);
        const auto expected=livePreparedBytes(original);
        ASSERT_EQ(livePreparedBytes(changed),expected);
        auto engine=changed.gate();
        const auto* packed=engine->exportCPUNativeQuantisedPackedWeights();ASSERT_TRUE(packed);
        ASSERT_EQ(packed->N,32);ASSERT_GE(packed->N_padded,64);
        // This source fixture has no readers. Its slot owner opens an unsealed
        // rewrite generation; no const-cast or mutation of a published view.
        auto bytes=engine->beginRetiredCPUNativeQuantisedRewrite();ASSERT_FALSE(bytes.empty());
        const size_t inactive_data_byte=size_t(packed->N)*4;
        const auto before=bytes[inactive_data_byte];bytes[inactive_data_byte]^=0x80;
        EXPECT_NE(bytes[inactive_data_byte],before);
        EXPECT_EQ(livePreparedBytes(changed),expected);
        std::vector<size_t> fields;
        const bool q6=packed->encoding==cpu::native_quantised::CPUNativeQuantisedEncoding::Q6KNativeDualScale;
        for(size_t byte=0;byte<(q6?16:size_t(packed->data_stride)/64);++byte)
            fields.push_back((byte/4)*256+byte%4);
        if(q6)for(size_t group=0;group<8;++group) {
            fields.push_back(1024+group*64);fields.push_back(1024+group*64+8);
        }
        if (cpu::native_quantised::preparedSuperblockCoded(packed->encoding))
        {
            const auto book = canonicalDeviceVnniCodebookId(*format.metadata);
            const auto planes = expertTierCodedPlanes(book);
            if (planes.low_bits)
                fields.push_back(packed->data_stride);
            if (planes.high_bits)
                fields.push_back(packed->data_stride + planes.bytes(64, planes.low_bits));
            const auto header = packed->geometry().headerOffset(0, 0);
            for (unsigned byte = 0; byte < native_quantised_superblock::superblockFieldBytes(book); ++byte)
                fields.push_back(header + byte);
        }
        else if (packed->scaleEncoding() == cpu::native_quantised::CPUNativeQuantisedScaleEncoding::E8M0)
            fields.push_back(packed->data_stride);
        else
            for(size_t plane=0;plane<(size_t(packed->interleaved_block_stride)-packed->data_stride)/128;++plane)
                for(size_t byte=0;byte<2;++byte)fields.push_back(packed->data_stride+plane*128+byte);
        for(const size_t byte:fields) {
            SCOPED_TRACE(byte);const auto saved=bytes[byte];bytes[byte]^=1;
            EXPECT_NE(livePreparedBytes(changed),expected); // All data/comp/scale/min/grid classes must contribute.
            bytes[byte]=saved;
        }
        EXPECT_EQ(livePreparedBytes(changed),expected);
        for(size_t role=0;role<3;++role) {
            const auto& engine=role==0?original.gate():role==1?original.up():original.down();
            const auto* layout=engine->exportCPUNativeQuantisedPackedWeights();ASSERT_TRUE(layout);
            if (cpu::native_quantised::preparedSuperblockCoded(layout->encoding))
            {
                const auto book = canonicalDeviceVnniCodebookId(*format.metadata);
                const auto per_block = layout->payload_bytes + (native_quantised_superblock::superblockCodePlaneBits(book) + 7) / 8;
                const auto field = native_quantised_superblock::superblockFieldBytes(book);
                EXPECT_EQ(expected[role].size(), size_t(layout->N) *
                    (layout->blocks_per_row * per_block + layout->geometry().superblocksPerRow() * field));
            }
            else
                EXPECT_EQ(expected[role].size(),size_t(layout->N)*(layout->K/32)*(layout->interleaved_block_stride/64));
        }
    }
}
