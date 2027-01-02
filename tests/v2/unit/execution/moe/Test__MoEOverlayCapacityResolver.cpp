/**
 * @file Test__MoEOverlayCapacityResolver.cpp
 * @brief Device-free proof of exact ExpertOverlay capacity and quota planning.
 *
 * These tests independently reproduce the CPU and GPU allocation arithmetic,
 * sweep every catalogued source codebook, and exercise multi-tier admission
 * against exact physical budgets.  No backend is initialized: the suite is a
 * fast protocol/BOM gate suitable for ordinary unit-test execution. IQ4_XS
 * expectations independently count its1408-byte CPU unit and20-byte GPU block.
 */

#include "loaders/GPUPreparedWeightPoolLayout.h"
#include "models/GraphConfigBuilderRegistry.h"
#include "../../models/deepseek41/DeepSeekV41MetadataFixture.h"
#include "utils/SyntheticPlanningFixtureRegistration.h"
#include "execution/moe/MoEOverlayActivationBatchResources.h"
#include "execution/moe/MoEOverlayPhysicalLaneDemand.h"
#include "../../../fixtures/planning/RecordedHostServicePlanning.h"
#include "memory/CPUSerialExpertStorageLayout.h"
#include "execution/moe/MoEOverlayCapacityAdmission.h"
#include "execution/moe/MoEOverlayCapacityResolver.h"
#include "execution/moe/MoEExpertShardCohort.h"
#include "execution/moe/MoEOverlayLocalCapacityPlanner.h"
#include "execution/moe/MoEOverlayCPUServiceMeasurement.h"
#include "backends/RetainedParticipantGraphExecutable.h"
#include "execution/moe/MoERoutedExpertPlacementPlanner.h"
#include "planning/CapturedGraphMemoryEstimator.h"
#include "kernels/cpu/CPUInvocationWorkspace.h"
#include "planning/WorkspaceMemoryEstimator.h"
#include "planning/PlanningGPUExpertMeasurement.h"
#include "kernels/cpu/gemm/CPUProjectionWorkspaceContract.h"
#include "../../../utils/CPUExecutionTestGeometry.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/NativeQuantisedScalePlane.h"
#include "utils/HostPageSize.h"

#include <gtest/gtest.h>
#include "utils/HostPageSize.h"
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2
{
    TEST(Test__MoEOverlayCapacityResolver,
         RuntimeGPUObservationUpdatesCUDAAndROCmThroughOneAuthority)
    {
        RankInventory inventory;
        inventory.rank = 7;
        inventory.gpus = {
            DeviceInfo{
                .type = DeviceType::CUDA,
                .local_device_id = 2,
                .memory_bytes = 24'000,
                .free_memory_bytes = 23'000,
            },
            DeviceInfo{
                .type = DeviceType::ROCm,
                .local_device_id = 5,
                .memory_bytes = 32'000,
                .free_memory_bytes = 31'000,
            },
        };

        installMoEOverlayRuntimeGPUCapacityObservation(
            inventory, DeviceId::cuda(2), 24'000, 21'500);
        installMoEOverlayRuntimeGPUCapacityObservation(
            inventory, DeviceId::rocm(5), 32'000, 27'250);

        ASSERT_EQ(inventory.gpus.size(), 2u);
        EXPECT_EQ(inventory.gpus[0].memory_bytes, 24'000u);
        EXPECT_EQ(inventory.gpus[0].free_memory_bytes, 21'500u);
        EXPECT_EQ(inventory.gpus[1].memory_bytes, 32'000u);
        EXPECT_EQ(inventory.gpus[1].free_memory_bytes, 27'250u);
    }

    TEST(Test__MoEOverlayCapacityResolver,
         RuntimeGPUObservationRejectsInvalidOrUnownedDevices)
    {
        RankInventory inventory;
        inventory.rank = 3;
        inventory.gpus = {DeviceInfo{
            .type = DeviceType::CUDA,
            .local_device_id = 0,
            .memory_bytes = 24'000,
            .free_memory_bytes = 23'000,
        }};

        EXPECT_THROW(
            installMoEOverlayRuntimeGPUCapacityObservation(
                inventory, DeviceId::cpu(), 64'000, 32'000),
            std::invalid_argument);
        EXPECT_THROW(
            installMoEOverlayRuntimeGPUCapacityObservation(
                inventory, DeviceId::cuda(0), 24'000, 24'001),
            std::invalid_argument);
        EXPECT_THROW(
            installMoEOverlayRuntimeGPUCapacityObservation(
                inventory, DeviceId::rocm(0), 32'000, 31'000),
            std::invalid_argument);
    }

    namespace
    {
        constexpr std::size_t kGpuAlignment = 256;
        constexpr std::size_t kCpuPage = 4096;

        /** @return `value` rounded to one power-of-two test alignment. */
        [[nodiscard]] constexpr std::size_t testAlignUp(
            std::size_t value,
            std::size_t alignment)
        {
            return (value + alignment - 1) & ~(alignment - 1);
        }

        /** @return One complete projection manifest with exact source identity. */
        [[nodiscard]] MoEOverlayProjectionWeightManifest projection(
            ExpertTierWeightProjection role,
            int N,
            int K,
            const NativeQuantisedFormatInfo &format)
        {
            return {
                .projection = role,
                .N = N,
                .K = K,
                .format = ExpertWeightFormat::nativeQuantised({
                    .codebook_id = format.codebook_id,
                    .is_superblock = format.is_superblock,
                    .present = true,
                }),
            };
        }

        /** @return One valid gate/up/down layer with non-trivial alignment edges. */
        [[nodiscard]] MoEOverlayLayerWeightManifest layer(
            int layer_idx,
            const NativeQuantisedFormatInfo &format,
            int geometry_delta = 0)
        {
            MoEOverlayLayerWeightManifest result;
            result.layer_idx = layer_idx;
            result.projections = {{
                projection(
                    ExpertTierWeightProjection::Gate,
                    96 + geometry_delta,
                    64,
                    format),
                projection(
                    ExpertTierWeightProjection::Up,
                    80 + geometry_delta,
                    96,
                    format),
                projection(
                    ExpertTierWeightProjection::Down,
                    64 + geometry_delta,
                    128,
                    format),
            }};
            return result;
        }

        /** @return A contiguous model manifest using one source codebook. */
        [[nodiscard]] std::vector<MoEOverlayLayerWeightManifest> manifest(
            int layer_count,
            const NativeQuantisedFormatInfo &format,
            bool vary_geometry = false)
        {
            std::vector<MoEOverlayLayerWeightManifest> result;
            result.reserve(static_cast<std::size_t>(layer_count));
            for (int layer_idx = 0; layer_idx < layer_count; ++layer_idx)
            {
                result.push_back(layer(
                    layer_idx,
                    format,
                    vary_geometry ? layer_idx * 16 : 0));
            }
            return result;
        }

        /** @return Independently expected allocation for one CPU projection. */
        [[nodiscard]] std::size_t expectedCpuProjectionBytes(
            const MoEOverlayProjectionWeightManifest &spec,
            const NativeQuantisedFormatInfo &format)
        {
            const std::size_t padded_n = testAlignUp(
                static_cast<std::size_t>(spec.N), 64);
            using namespace cpu::native_quantised;
            const auto geometry = preparedBlockGeometry(preparedEncodingForSource(format),
                format.is_asymmetric, format.codebook_id, spec.K / 32);
            const auto logical = geometry.matrixBytes(padded_n / 64);
            return testAlignUp(logical, hostPageBytes());
        }

        /**
         * @return Independently expected separated GPU projection allocation.
         * @param primary_scale_bytes Bytes per block of the primary scale plane:
         *        1 for native MXFP4 (E8M0), 2 (FP16) for every other format and
         *        for the format-union shadow slot.
         */
        [[nodiscard]] std::size_t expectedGpuProjectionBytes(
            const MoEOverlayProjectionWeightManifest &spec,
            int payload_bytes_per_block,
            bool asymmetric,
            bool has_emins,
            std::size_t primary_scale_bytes = sizeof(std::uint16_t))
        {
            const std::size_t blocks =
                static_cast<std::size_t>(spec.N) *
                static_cast<std::size_t>(spec.K / 32);
            std::size_t cursor = 0;
            const auto append = [&](std::size_t bytes)
            {
                cursor = testAlignUp(cursor, kGpuAlignment);
                cursor += bytes;
            };
            append(blocks * static_cast<std::size_t>(payload_bytes_per_block));
            append(blocks * primary_scale_bytes);
            if (asymmetric)
                append(blocks * sizeof(std::uint16_t));
            if (has_emins)
                append(blocks * sizeof(std::uint32_t));
            return testAlignUp(cursor, kGpuAlignment);
        }

        /** @return Aligned coded payload, separately stored code bits and original headers. */
        [[nodiscard]] std::size_t expectedGpuCodedProjectionBytes(
            const MoEOverlayProjectionWeightManifest &spec, const NativeQuantisedFormatInfo &source)
        {
            namespace sb = native_quantised_superblock;
            const auto book = canonicalDeviceVnniCodebookId(source);
            const auto blocks_per_row = spec.K / 32;
            const auto blocks = std::size_t(spec.N) * blocks_per_row;
            const auto code_bits = blocks * sb::superblockCodePlaneBits(book);
            const auto headers = std::size_t(spec.N) * ((blocks_per_row + spec.gpuSuperblockPhase() + 7) / 8) *
                sb::superblockFieldBytes(book);
            return testAlignUp(blocks * source.payload_bytes, kGpuAlignment) +
                testAlignUp(code_bits ? (code_bits + 7) / 8 + sb::kSuperblockCodePlanePadBytes : 0u, kGpuAlignment) +
                testAlignUp(headers, kGpuAlignment);
        }

        /** @return Migration-stable GPU payload width for a CPU round trip. */
        [[nodiscard]] constexpr int expectedMigrationPayload(
            const NativeQuantisedFormatInfo &format)
        {
            // These sources never normalize to a single-scale INT8 GPU blob.
            // Migration preserves their native payload and all metadata planes.
            if (format.codebook_id == 9 || format.codebook_id == 10 ||
                format.codebook_id == 12 || format.codebook_id == 13 ||
                format.codebook_id == 14 || format.codebook_id == 15 ||
                format.codebook_id == 16 || format.codebook_id == 17)
                return format.payload_bytes;
            if (!format.is_superblock && (format.codebook_id == 6 || format.codebook_id == 7))
                return 20;
            if (format.codebook_id == 8)
                return 24;
            if (format.codebook_id == 11)
                return 13; // Exact inverse preserves original signed-grid payload.
            if (format.codebook_id == kNativeQuantisedQ2_0Codebook)
                return 8;
            if (format.codebook_id == 0 ||
                format.codebook_id == 4 ||
                format.codebook_id == 5 ||
                format.codebook_id == kNativeQuantisedMXFP4Codebook)
            {
                return 16;
            }
            return 32;
        }

        /** @return Expected complete gate/up/down footprint from independent math. */
        [[nodiscard]] MoEOverlayPreparedExpertFootprint expectedFootprint(
            const MoEOverlayLayerWeightManifest &model_layer,
            const NativeQuantisedFormatInfo &format)
        {
            MoEOverlayPreparedExpertFootprint expected;
            expected.layer_idx = model_layer.layer_idx;
            for (const auto &spec : model_layer.projections)
            {
                const std::size_t cpu =
                    expectedCpuProjectionBytes(spec, format);
                expected.cpu_live_bytes += cpu;
                expected.cpu_shadow_bytes += cpu;
                if (cpu::native_quantised::migrationUsesSuperblockCodes(format))
                {
                    const auto coded = expectedGpuCodedProjectionBytes(spec, format);
                    expected.gpu_live_bytes += coded;
                    expected.gpu_shadow_bytes += coded;
                    continue;
                }
                expected.gpu_live_bytes += expectedGpuProjectionBytes(
                    spec,
                    std::max(
                        format.payload_bytes,
                        expectedMigrationPayload(format)),
                    // Dual-scale/minimum sources, IQ3_S and IQ4_XS keep a secondary
                    // plane; single-scale IQ3_XXS/IQ2_XXS migrations carry none.
                    format.is_asymmetric || format.codebook_id == 11 || (format.codebook_id == 4 && format.is_superblock),
                    format.has_emins,
                    nativeQuantisedScalePlaneBytes(format.codebook_id));
                expected.gpu_shadow_bytes += expectedGpuProjectionBytes(
                    spec,
                    /*payload_bytes_per_block=*/32,
                    /*asymmetric=*/true,
                    /*has_emins=*/true);
            }
            return expected;
        }

        /** @return Certified base budget before routed-expert copies are added. */
        [[nodiscard]] MoEOverlayPhysicalMemoryBudget physicalBudget(
            std::string resource_id,
            DeviceId device,
            std::size_t usable_budget_bytes,
            std::size_t fixed_bytes,
            std::size_t staging_bytes)
        {
            PhysicalMemoryBOMBuilder builder({
                .world_rank = -1,
                .device = device,
                .total_bytes = usable_budget_bytes,
                .admission_available_bytes = usable_budget_bytes,
            });
            builder
                .add(PhysicalMemoryOwner::ActivationArena, fixed_bytes)
                .add(
                    PhysicalMemoryOwner::ExpertMigrationStaging,
                    staging_bytes);
            return MoEOverlayPhysicalMemoryBudget(
                std::move(resource_id),
                PhysicalMemoryAdmissionCertificate(builder.build()));
        }

        /** @return Exact physical budget for specified live and shadow copies. */
        [[nodiscard]] MoEOverlayPhysicalMemoryBudget exactBudget(
            std::string resource_id,
            DeviceId device,
            const std::vector<MoEOverlayPreparedExpertFootprint> &footprints,
            const std::vector<int> &live_copies_per_layer,
            int shadow_copies_per_layer,
            std::size_t fixed_bytes = 113,
            std::size_t staging_bytes = 257)
        {
            if (footprints.size() != live_copies_per_layer.size() ||
                shadow_copies_per_layer < 0)
            {
                throw std::invalid_argument("invalid test budget geometry");
            }
            std::size_t usable_budget_bytes =
                fixed_bytes + staging_bytes;
            for (std::size_t layer_idx = 0;
                 layer_idx < footprints.size();
                 ++layer_idx)
            {
                usable_budget_bytes +=
                    static_cast<std::size_t>(live_copies_per_layer[layer_idx]) *
                    footprints[layer_idx].liveBytes(device);
                usable_budget_bytes +=
                    static_cast<std::size_t>(shadow_copies_per_layer) *
                    footprints[layer_idx].shadowBytes(device);
            }
            return physicalBudget(
                std::move(resource_id),
                device,
                usable_budget_bytes,
                fixed_bytes,
                staging_bytes);
        }

        /** @return Rank/device-qualified production-admission form of a test budget. */
        [[nodiscard]] MoEOverlayBoundPhysicalMemoryBudget boundBudget(
            int world_rank,
            const MoEOverlayPhysicalMemoryBudget &budget)
        {
            const auto &source = budget.certificate().bom();
            PhysicalMemoryBOMBuilder builder(
                PhysicalMemoryResource{
                    .world_rank = world_rank,
                    .device = budget.device(),
                    .total_bytes = source.resource().total_bytes,
                    .admission_available_bytes =
                        source.resource().admission_available_bytes,
                },
                source);
            return MoEOverlayBoundPhysicalMemoryBudget(
                budget.resourceId(),
                PhysicalMemoryAdmissionCertificate(builder.build()));
        }

        /** @return One hardware-bound domain with an explicit whole-expert policy. */
        [[nodiscard]] RoutedExpertDomain boundDomain(
            std::string name,
            int world_rank,
            GlobalDeviceAddress participant,
            RoutedExpertComputePolicy policy =
                RoutedExpertComputePolicy::Apportioned)
        {
            RoutedExpertDomain result;
            result.name = std::move(name);
            result.scope = ExecutionDomainScope::SINGLE;
            result.participants = {std::move(participant)};
            result.world_ranks = {world_rank};
            result.owner_rank = world_rank;
            result.routed_compute_policy = policy;
            return result;
        }

        /** @return Small complete MoE model profile for fixed-memory planner tests. */
        [[nodiscard]] ModelMemoryProfile smallModelProfile()
        {
            ModelMemoryProfile profile;
            profile.architecture = llaminar2::test::syntheticMoEArch();
            profile.n_layers = 2;
            profile.d_model = 64;
            profile.d_ff = 128;
            profile.n_heads = 4;
            profile.n_kv_heads = 2;
            profile.head_dim = 16;
            profile.vocab_size = 256;
            profile.max_seq_len = 32;
            profile.expert_count = 4;
            profile.expert_used_count = 2;
            profile.expert_feed_forward_length = 96;
            return profile;
        }

        /** @return Explicit whole-model graph scope for fixed-memory unit fixtures. */
        MoEOverlayInferenceGraphFamilyIdentity testGraphFamily(const ModelMemoryProfile &profile)
        {
            return {.graph_family_generation = 1, .main_layer_count = profile.n_layers,
                .max_graph_rows = 4096, .max_decode_rows = 1, .max_request_count = 1};
        }

        /**
         * @brief Add exact expert matrices for metadata-only workspace admission.
         * @param profile Original fixture geometry receiving the source declarations.
         * @param format Source format; floating fixtures may use small unquantized widths.
         */
        void addRoutedExpertMetadata(ModelMemoryProfile &profile, std::string_view format = "Q8_0")
        {
            for (int layer = 0; layer < profile.n_layers; ++layer)
            for (const auto suffix : {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"})
            {
                const int k = std::string_view(suffix) == "ffn_down_exps.weight"
                    ? profile.expert_feed_forward_length : profile.d_model;
                profile.tensors.push_back({.name = "blk." + std::to_string(layer) + "." + suffix,
                    .quant_type = std::string(format), .elements = size_t(profile.expert_count) * profile.d_model *
                        profile.expert_feed_forward_length, .K = size_t(k), .layer_index = layer});
            }
        }

        /**
         * @brief Project the authored source directory into the physical lane contract.
         * @param profile Same original metadata consumed by fixed-memory planning.
         * @return Exact retained gate/up/down geometry and source provenance.
         * @throws std::invalid_argument For absent, duplicate or unsupported sources.
         *
         * No hardware facts or payloads are synthesized here. In particular the
         * quantization and dimensions come from each existing tensor descriptor,
         * rather than the unrelated alignment-edge manifests used by quota tests.
         */
        std::vector<MoEOverlayLayerWeightManifest> sourceManifest(const ModelMemoryProfile &profile)
        {
            std::vector<MoEOverlayLayerWeightManifest> result;
            for(int layer=0;layer<profile.n_layers;++layer) {
                MoEOverlayLayerWeightManifest entry{.layer_idx=layer};
                constexpr std::array suffixes{"ffn_gate_exps.weight","ffn_up_exps.weight","ffn_down_exps.weight"};
                constexpr std::array roles{ExpertTierWeightProjection::Gate,ExpertTierWeightProjection::Up,ExpertTierWeightProjection::Down};
                for(size_t role=0;role<roles.size();++role) {
                    const auto name="blk."+std::to_string(layer)+"."+suffixes[role];
                    const TensorSizeInfo* source=nullptr;
                    for(const auto& tensor:profile.tensors)if(tensor.name==name) {
                        if(source)throw std::invalid_argument("Duplicate original fixture expert source");
                        source=&tensor;
                    }
                    if(!source || !source->K || profile.expert_count<=0 ||
                       source->elements%(source->K*size_t(profile.expert_count)))
                        throw std::invalid_argument("Missing or incompatible original fixture expert source");
                    ExpertWeightFormat format;
                    if(const auto* native=native_quantised_formats::forQuantType(source->quant_type))
                        format=ExpertWeightFormat::nativeQuantised({.codebook_id=native->codebook_id,
                            .is_superblock=native->is_superblock,.present=true});
                    else if(source->quant_type=="F32")format=ExpertWeightFormat::floating(TensorType::FP32);
                    else if(source->quant_type=="F16")format=ExpertWeightFormat::floating(TensorType::FP16);
                    else if(source->quant_type=="BF16")format=ExpertWeightFormat::floating(TensorType::BF16);
                    entry.projections[role]={.projection=roles[role],
                        .N=int(source->elements/(source->K*size_t(profile.expert_count))),
                        .K=int(source->K),.format=format};
                }
                if(!entry.valid())throw std::invalid_argument("Invalid original fixture expert manifest");
                result.push_back(entry);
            }
            return result;
        }

        /** @return Explicit model/load contract required by GPU capacity tests. */
        [[nodiscard]] MoEOverlayGPUWeightLoadCapacityInput
        testGPUWeightLoadCapacityInput(
            std::size_t maximum_source_bytes = 32u * 1024u * 1024u)
        {
            return {
                .policy = GPUWeightLoadMemoryPolicy{
                    .staging_stream_count = 3,
                    .staging_budget_bytes = 24u * 1024u * 1024u,
                },
                .maximum_source_bytes = maximum_source_bytes,
            };
        }

        /** @return One participant binding used by a test tier. */
        [[nodiscard]] MoEOverlayTierCapacityParticipant participant(
            int participant_id,
            std::string resource_id,
            std::size_t shadow_slots = 1)
        {
            return {
                .participant_id = participant_id,
                .resource_id = std::move(resource_id),
                .shadow_slots_per_layer = shadow_slots,
                .maximum_concurrent_shadow_slots = shadow_slots,
            };
        }

        /** @return One fully typed tier capacity request. */
        [[nodiscard]] MoEOverlayTierCapacityRequest tier(
            int tier_index,
            std::string name,
            int priority,
            bool fallback,
            MoEOverlayLiveQuotaMode quota_mode,
            std::vector<MoEOverlayTierCapacityParticipant> participants,
            std::vector<int> fixed_quotas = {},
            MoEOverlayTierCopyPolicy copy_policy =
                MoEOverlayTierCopyPolicy::Apportioned,
            std::vector<int> maximum_quotas = {})
        {
            return {
                .tier_index = tier_index,
                .tier_name = std::move(name),
                .priority = priority,
                .fallback = fallback,
                .quota_mode = quota_mode,
                .copy_policy = copy_policy,
                .fixed_live_experts_per_layer = std::move(fixed_quotas),
                .max_live_experts_per_layer = std::move(maximum_quotas),
                .participants = std::move(participants),
            };
        }
    } // namespace

    /** @brief Setup admission accepts every floating family without a quantized stand-in. */
    TEST(MoEOverlayCapacityResolver, FloatingManifestDefinesExactDeviceTransferCapacity)
    {
        using Directory = DeviceMoETransferSlotDirectory;
        const auto capacity = Directory::planBufferedCapacity(1, 1, 2);
        for (const auto type : {TensorType::FP16, TensorType::BF16, TensorType::FP32})
        {
            auto model_manifest = manifest(2, native_quantised_formats::Q8_0);
            size_t wire_bytes = 0;
            WeightVRAMPool planner;
            for (auto &layer : model_manifest)
                for (auto &projection : layer.projections)
                    projection.format = ExpertWeightFormat::floating(type);
            for (const auto &projection : model_manifest.front().projections)
                wire_bytes += static_cast<size_t>(projection.N) * projection.K *
                              projection.format.floatingElementBytes();
            const auto profile = Directory::profileForLayerWeightManifest(model_manifest);
            EXPECT_EQ(profile.max_wire_payload_bytes, wire_bytes);
            for (uint32_t slot = 0; slot < capacity.total_slots; ++slot)
                for (const auto &spec : profile.families.front().projections)
                    planner.planRawWeight(std::to_string(slot) + spec.label, spec.N, spec.K,
                        static_cast<size_t>(spec.N) * spec.K * spec.format.floatingElementBytes());
            EXPECT_EQ(Directory::allocationBOM(capacity, profile).payload_bytes,
                      planner.totalPlannedBytes());
            model_manifest[1].projections[1].format = ExpertWeightFormat::floating(
                type == TensorType::FP32 ? TensorType::FP16 : TensorType::FP32);
            EXPECT_THROW(Directory::profileForLayerWeightManifest(model_manifest), std::invalid_argument);
        }
    }

    /**
     * @brief Unsupported mixed triplets name the exact layer and checkpoint tensors.
     *
     * Sweep every quantized codebook against every floating precision in every
     * projection position. This is an admission diagnostic, not permission to
     * reinterpret raw bytes or convert a checkpoint. Homogeneous floating
     * layers beside quantized layers remain valid.
     */
    TEST(MoEOverlayCapacityResolver, MixedProjectionAdmissionNamesExactSourceTensors)
    {
        using Directory = DeviceMoETransferSlotDirectory;
        for (const auto &source : native_quantised_formats::kAllSourceFormats)
        {
            for (const auto type : {TensorType::FP16, TensorType::BF16, TensorType::FP32})
            {
                SCOPED_TRACE(::testing::Message() << source.quant_type << " floating_type=" << static_cast<int>(type));
                for (std::size_t role = 0; role < 3; ++role)
                {
                    SCOPED_TRACE(role);
                    auto model_manifest = manifest(3, *source.metadata);
                    model_manifest[1].projections[role].format = ExpertWeightFormat::floating(type);
                    try
                    {
                        (void)Directory::profileForLayerWeightManifest(model_manifest);
                        FAIL() << "Mixed movable projections were admitted";
                    }
                    catch (const std::invalid_argument &error)
                    {
                        const std::string message = error.what();
                        EXPECT_NE(message.find("layer 1"), std::string::npos);
                        for (const auto *projection_name : {"gate", "up", "down"})
                            EXPECT_NE(message.find("blk.1.ffn_" + std::string(projection_name) +
                                                   "_exps.weight="), std::string::npos);
                        EXPECT_NE(message.find("NativeQuantised/" + std::string(source.quant_type)),
                                  std::string::npos);
                        const std::string precision = type == TensorType::FP16 ? "FP16" :
                            type == TensorType::BF16 ? "BF16" : "FP32";
                        EXPECT_NE(message.find("floating/" + precision), std::string::npos);
                        EXPECT_NE(message.find("not implemented"), std::string::npos);
                        EXPECT_NE(message.find("No weights were converted"), std::string::npos);
                    }
                }

                // A quantized/floating transition BETWEEN layers is not
                // the unsupported within-payload mixture reported here.
                auto separate_layers = manifest(3, *source.metadata);
                for (auto &projection : separate_layers[1].projections)
                    projection.format = ExpertWeightFormat::floating(type);
                const auto profile = Directory::profileForLayerWeightManifest(separate_layers);
                ASSERT_EQ(profile.families.size(), 2u);
                EXPECT_EQ(profile.layer_families, (std::vector<uint32_t>{0, 1, 0}));
                EXPECT_EQ(profile.families[0].layer_count, 2u);
                EXPECT_EQ(profile.families[1].layer_count, 1u);
                std::size_t floating_bytes = 0;
                for (const auto &projection : separate_layers[1].projections)
                    floating_bytes += testAlignUp(static_cast<size_t>(projection.N) * projection.K *
                        projection.format.floatingElementBytes(), kGpuAlignment);
                const auto quantized_bytes = expectedFootprint(separate_layers[0], *source.metadata).gpu_live_bytes;
                DeviceMoERebalanceConfig config;
                config.num_layers = 3u;
                config.max_hot_replicas_per_participant = 1u;
                const auto bom = Directory::allocationBOM(
                    Directory::planRuntimeCapacity(config, 0u, 1u, 2u), profile);
                EXPECT_EQ(bom.payload_bytes, 4u * quantized_bytes + 3u * floating_bytes);
            }
        }

        // Matching byte width is insufficient: BF16 and FP16 are different
        // arithmetic formats even though both occupy two bytes per element.
        for (const auto first : {TensorType::FP16, TensorType::BF16, TensorType::FP32})
            for (const auto second : {TensorType::FP16, TensorType::BF16, TensorType::FP32})
            {
                if (first == second) continue;
                auto mixed_precision = manifest(1, native_quantised_formats::Q8_0);
                for (auto &projection : mixed_precision.front().projections)
                    projection.format = ExpertWeightFormat::floating(first);
                mixed_precision.front().projections[2].format = ExpertWeightFormat::floating(second);
                EXPECT_THROW((void)Directory::profileForLayerWeightManifest(mixed_precision),
                             std::invalid_argument);
            }
    }

    TEST(MoEOverlayCapacityResolver, EveryCataloguedCodebookHasExactCpuAndGpuFootprint)
    {
        ASSERT_EQ(native_quantised_formats::kAllSourceFormats.size(), 23u);
        for (const auto &source : native_quantised_formats::kAllSourceFormats)
        {
            SCOPED_TRACE(::testing::Message() << source.quant_type);
            ASSERT_NE(source.metadata, nullptr);
            const auto model_manifest = manifest(1, *source.metadata);
            const auto actual =
                MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
            ASSERT_EQ(actual.size(), 1u);
            const auto expected =
                expectedFootprint(model_manifest.front(), *source.metadata);

            if (source.quant_type == "IQ4_XS" && hostPageBytes() == kCpuPage)
            {
                // N/K are gate96x64, up80x96, down64x128. Independent64-row
                // CPU padding/page rounding gives8192+8192+8192 bytes.
                // Coded GPU payloads, nibble planes and headers align independently.
                EXPECT_EQ(expected.cpu_live_bytes, 24576u);
                EXPECT_EQ(expected.cpu_shadow_bytes, 24576u);
                EXPECT_EQ(expected.gpu_live_bytes, 12544u);
            }
            EXPECT_EQ(actual[0].layer_idx, 0);
            EXPECT_EQ(actual[0].cpu_live_bytes, expected.cpu_live_bytes);
            EXPECT_EQ(actual[0].cpu_shadow_bytes, expected.cpu_shadow_bytes);
            EXPECT_EQ(actual[0].gpu_live_bytes, expected.gpu_live_bytes);
            EXPECT_EQ(actual[0].gpu_shadow_bytes, expected.gpu_shadow_bytes);
            EXPECT_EQ(actual[0].liveBytes(DeviceId::cpu()), expected.cpu_live_bytes);
            EXPECT_EQ(actual[0].liveBytes(DeviceId::cuda(0)), expected.gpu_live_bytes);
            EXPECT_EQ(actual[0].liveBytes(DeviceId::rocm(7)), expected.gpu_live_bytes);
            EXPECT_EQ(actual[0].shadowBytes(DeviceId::cpu()), expected.cpu_shadow_bytes);
            EXPECT_EQ(actual[0].shadowBytes(DeviceId::cuda(0)), expected.gpu_shadow_bytes);
            EXPECT_GE(actual[0].gpu_shadow_bytes, actual[0].gpu_live_bytes);

            const auto directory_profile =
                DeviceMoETransferSlotDirectory::
                    profileForLayerWeightManifest(model_manifest);
            ASSERT_EQ(directory_profile.families.front().projections.size(), 3u);
            const auto reusable = gpuPreparedWeightPoolAllocation(
                *source.metadata, GPUPreparedWeightPoolLayout::MigrationReusable);
            std::size_t expected_slot_bytes = 0u;
            for (std::size_t projection_index = 0;
                 projection_index < directory_profile.families.front().projections.size();
                 ++projection_index)
            {
                const auto &allocation =
                    directory_profile
                        .families.front().projections[projection_index];
                EXPECT_EQ(
                    allocation.payload_bytes_per_block,
                    reusable.payload_bytes_per_block);
                EXPECT_EQ(
                    allocation.is_asymmetric,
                    reusable.has_mins);
                EXPECT_EQ(
                    allocation.has_emins,
                    reusable.has_emins);
                EXPECT_EQ(
                    allocation.codebook_id,
                    source.quant_type == "IQ4_XS" ? 24 :
                        (source.metadata->codebook_id == 20 || source.metadata->codebook_id == 21
                            ? 19 : source.metadata->codebook_id));
                const auto &projections = model_manifest.front().projections;
                const auto &projection = *std::find_if(projections.begin(), projections.end(), [&](const auto &p) {
                    return allocation.label == (p.projection == ExpertTierWeightProjection::Gate ? "gate" :
                        p.projection == ExpertTierWeightProjection::Up ? "up" : "down");
                });
                if (allocation.codedDeclaration())
                    expected_slot_bytes += expectedGpuCodedProjectionBytes(projection, *source.metadata);
                else
                    expected_slot_bytes += expectedGpuProjectionBytes(projection, reusable.payload_bytes_per_block,
                        reusable.has_mins, reusable.has_emins, nativeQuantisedScalePlaneBytes(allocation.codebook_id));
            }

            const auto capacity =
                DeviceMoETransferSlotDirectory::planBufferedCapacity(
                    /*requested_active_slots=*/1u,
                    /*transfer_wave_slots=*/1u,
                    /*transfer_buffer_count=*/2u);
            const auto directory_bom =
                DeviceMoETransferSlotDirectory::allocationBOM(
                    capacity,
                    directory_profile);
            EXPECT_EQ(
                directory_bom.payload_bytes,
                expected_slot_bytes * capacity.total_slots);
            EXPECT_EQ(
                directory_bom.descriptor_bytes,
                sizeof(DeviceMoEExpertDirectoryEntry) *
                    capacity.total_slots * 2u);
            EXPECT_EQ(
                directory_bom.total_bytes,
                directory_bom.payload_bytes +
                    directory_bom.descriptor_bytes + directory_bom.layer_range_bytes);

            const DeviceMoERebalanceWorkspaceCapacity workspace_capacity{
                .num_layers = 1u,
                .num_experts = 4u,
                .participant_count = 2u,
                .layer_window_count = 1u,
                .layer_wave_count = 1u,
                .max_hot_replicas_per_participant = 1u,
                .flags = static_cast<std::uint32_t>(
                    DeviceMoERebalanceFlags::DeferRuntimeApply),
                .local_transfer_slot_count = capacity.total_slots,
                .collective_payload_slot_capacity = 1u,
                .phase = DeviceMoERebalanceStagePhase::PlanCopyApply,
                .transfer_mode =
                    DeviceMoERebalanceTransferMode::CompactTransferSlots,
            };
            const auto payload_slot_bytes =
                DeviceMoERebalanceWorkspaceContract::
                    collectivePayloadSlotBytes(
                        directory_profile.max_wire_payload_bytes);
            const DeviceMoERebalanceWorkspaceBinding workspace_binding{
                .capacity = workspace_capacity,
                .collective_payload_slot_bytes = payload_slot_bytes,
                .workspace_suffix = "all_codebooks",
            };
            const auto workspace_requirements =
                DeviceMoERebalanceWorkspaceContract::requirements(
                    workspace_binding);
            ASSERT_EQ(workspace_requirements.buffers.size(), 21u);
            // Durable movement evidence is part of the same canonical arena
            // BOM on every codebook, never an unaccounted diagnostic allocation.
            const auto *movement_waves = workspace_requirements.find(
                "moe_rebalance_movement_waves_all_codebooks");
            const auto *movement_edges = workspace_requirements.find(
                "moe_rebalance_movement_edges_all_codebooks");
            ASSERT_NE(movement_waves, nullptr);
            ASSERT_NE(movement_edges, nullptr);
            EXPECT_EQ(movement_waves->size_bytes,
                workspace_capacity.movementJournalWaveCapacity() * sizeof(DeviceMoERebalanceMovementWave));
            EXPECT_EQ(movement_edges->size_bytes,
                workspace_capacity.movementJournalEdgeCapacity() * sizeof(DeviceMoERebalanceMovementEdge));
            const auto *local_payload = workspace_requirements.find(
                "moe_rebalance_local_transfer_payload_all_codebooks");
            const auto *gathered_payload = workspace_requirements.find(
                "moe_rebalance_gathered_transfer_payload_all_codebooks");
            ASSERT_NE(local_payload, nullptr);
            ASSERT_NE(gathered_payload, nullptr);
            EXPECT_EQ(local_payload->size_bytes, payload_slot_bytes);
            EXPECT_EQ(
                gathered_payload->size_bytes,
                payload_slot_bytes * workspace_capacity.participant_count);
            EXPECT_EQ(payload_slot_bytes % kGpuAlignment, 0u);
            EXPECT_GE(
                DeviceMoERebalanceWorkspaceContract::allocationBytes(
                    workspace_binding),
                DeviceMoERebalanceWorkspaceContract::logicalBytes(
                    workspace_binding));
        }
    }

    TEST(MoEOverlayCapacityAdmission, ReplicaGrantRejectsDisabledOrStalePolicy)
    {
        EXPECT_THROW((MoEOverlayReplicaCacheCapacity{8, 0}), std::invalid_argument);
        EXPECT_THROW((MoEOverlayReplicaCacheCapacity{8, 9}), std::invalid_argument);
        EXPECT_THROW((MoEOverlayReplicaCacheCapacity{-1, 0}), std::invalid_argument);
        const MoEOverlayReplicaCacheCapacity grant{8, 3};
        EXPECT_EQ(grant.resolve(8), 3);
        EXPECT_THROW((void)grant.resolve(7), std::logic_error);
        EXPECT_EQ((MoEOverlayReplicaCacheCapacity{0, 0}.resolve(0)), 0);
    }

    TEST(MoEOverlayCapacityAdmission, BoundedReplicaCachePreservesCoverageOnBothGpuBackendsAndEveryCodebook)
    {
        constexpr int layers = 2;
        constexpr int experts = 8;
        // Small geometry exercises the same byte contracts without creating a
        // backend or mapping a model. One GPU is deliberately the limiting peer.
        for (const auto &source : native_quantised_formats::kAllSourceFormats)
        for (const auto backend : {DeviceType::CUDA, DeviceType::ROCm})
        {
            SCOPED_TRACE(::testing::Message() << source.quant_type << '/' << static_cast<int>(backend));
            const auto model_manifest = manifest(layers, *source.metadata);
            const auto footprints = MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
            MoERoutedExpertPlacementPlan plan;
            plan.enabled = true;
            plan.authority_execution = MoEOverlayAuthorityExecutionKind::DeviceResident;
            plan.continuation_domain = plan.base_model_domain = plan.shared_expert_domain = "gpu";
            RoutedExpertDomain domain;
            domain.name = "gpu";
            domain.scope = ExecutionDomainScope::RANK_LOCAL;
            domain.backend = backend == DeviceType::CUDA ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL;
            domain.participants = backend == DeviceType::CUDA
                ? std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1)}
                : std::vector<GlobalDeviceAddress>{GlobalDeviceAddress::rocm(0), GlobalDeviceAddress::rocm(1)};
            domain.owner_rank = 0;
            domain.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;
            plan.domains = {domain};
            plan.routed_tiers = {RoutedExpertTier{.name = "tier", .domain = "gpu", .priority = 0, .fallback = true}};
            const auto policy_for = [](std::uint32_t replicas)
            {
                const auto directory = DeviceMoETransferSlotDirectory::planBufferedCapacity(
                    layers * std::max(1u, replicas), 2u, 2u);
                return MoEOverlayCapacityAdmissionPolicy{
                    .migration_storage = MoEOverlayMigrationStorageKind::DeviceTransferDirectory,
                    .device_transfer_directory_capacity = directory,
                    .device_rebalance_workspace_capacity = DeviceMoERebalanceWorkspaceCapacity{
                        .num_layers = layers, .num_experts = experts, .participant_count = 2,
                        .layer_window_count = 1, .max_hot_replicas_per_participant = replicas,
                        .flags = replicas > 0 ? static_cast<std::uint32_t>(DeviceMoERebalanceFlags::HotReplicaCache) : 0u,
                        .local_transfer_slot_count = directory.total_slots,
                        .collective_payload_slot_capacity = 1,
                        .phase = DeviceMoERebalanceStagePhase::PlanCopyApply,
                        .transfer_mode = DeviceMoERebalanceTransferMode::CompactTransferSlots},
                    .overlay_world_size = 1};
            };
            const auto budgets_for = [&](std::size_t left, std::size_t right)
            {
                const auto device = [&](int index)
                { return backend == DeviceType::CUDA ? DeviceId::cuda(index) : DeviceId::rocm(index); };
                return std::vector<MoEOverlayBoundPhysicalMemoryBudget>{
                    boundBudget(0, physicalBudget("left", device(0), left, 4096, 0)),
                    boundBudget(0, physicalBudget("right", device(1), right, 4096, 0))};
            };
            const auto ample = budgets_for(1u << 28, 1u << 28);
            const auto full = MoEOverlayCapacityAdmission::resolveCapacity(
                plan, experts, model_manifest, ample, policy_for(8));
            ASSERT_TRUE(full.replica_cache_capacity);
            EXPECT_EQ(full.replica_cache_capacity->admitted(), 8);
            const auto off = MoEOverlayCapacityAdmission::resolveCapacity(
                plan, experts, model_manifest, ample, policy_for(0));
            ASSERT_TRUE(off.replica_cache_capacity);
            EXPECT_EQ(off.replica_cache_capacity->admitted(), 0);
            const auto exact = MoEOverlayCapacityResolver::resolve(
                MoEOverlayCapacityAdmission::buildResolverInput(plan, experts, model_manifest, ample, policy_for(3)));
            const auto exact_bytes = exact.resource("right")->usedBytes();
            const auto bounded = budgets_for(1u << 28, exact_bytes);
            const auto result = MoEOverlayCapacityAdmission::resolveCapacity(
                plan, experts, model_manifest, bounded, policy_for(8));
            ASSERT_TRUE(result.replica_cache_capacity);
            EXPECT_EQ(result.replica_cache_capacity->requested(), 8);
            EXPECT_EQ(result.replica_cache_capacity->admitted(), 3);
            EXPECT_EQ(result.resource("right")->remainingBytes(), 0u);
            EXPECT_EQ(result.resource("left")->live_copies_per_layer, (std::vector<int>{4, 4}));
            EXPECT_EQ(result.resource("right")->live_copies_per_layer, (std::vector<int>{4, 4}));
            EXPECT_EQ(result.resource("right")->bom().bytes(PhysicalMemoryOwner::ExpertMigrationStaging),
                      exact.resource("right")->bom().bytes(PhysicalMemoryOwner::ExpertMigrationStaging));
            const auto installed = MoEOverlayCapacityResolver::installResolvedQuotas(plan, result);
            ASSERT_TRUE(installed.replica_cache_capacity);
            EXPECT_EQ(installed.replica_cache_capacity->resolve(8), 3);
            const auto retained = MoEOverlayCapacityAdmission::resolveCapacity(
                installed, experts, model_manifest, bounded, policy_for(3));
            EXPECT_EQ(retained.replica_cache_capacity, result.replica_cache_capacity);
            EXPECT_THROW((void)MoEOverlayCapacityAdmission::resolveCapacity(
                installed, experts, model_manifest, bounded, policy_for(8)), std::logic_error);

            // One byte less crosses a real physical boundary; the largest
            // remaining cache is selected without removing any model expert.
            const auto one_less = MoEOverlayCapacityAdmission::resolveCapacity(
                plan, experts, model_manifest, budgets_for(1u << 28, exact_bytes - 1), policy_for(8));
            EXPECT_EQ(one_less.replica_cache_capacity->admitted(), 2);
            const auto minimum = MoEOverlayCapacityResolver::resolve(
                MoEOverlayCapacityAdmission::buildResolverInput(plan, experts, model_manifest, ample, policy_for(1)));
            EXPECT_THROW((void)MoEOverlayCapacityAdmission::resolveCapacity(
                plan, experts, model_manifest, budgets_for(1u << 28, minimum.resource("right")->usedBytes() - 1), policy_for(8)),
                MoEOverlayCapacityExhausted);
            auto invalid = policy_for(8);
            invalid.device_rebalance_workspace_capacity->num_experts = 0;
            EXPECT_THROW((void)MoEOverlayCapacityAdmission::resolveCapacity(
                plan, experts, model_manifest, bounded, invalid), std::invalid_argument);
            invalid = policy_for(8);
            --invalid.device_transfer_directory_capacity.active_slots;
            EXPECT_THROW((void)MoEOverlayCapacityAdmission::resolveCapacity(
                plan, experts, model_manifest, bounded, invalid), std::invalid_argument);
        }
    }

    TEST(MoEOverlayCapacityAdmission,
         HomogeneousGpuDirectoryIsAdmittedExactlyOnEveryParticipant)
    {
        constexpr int kLayers = 40;
        constexpr int kExperts = 256;
        constexpr std::uint32_t kHotReplicasPerParticipant = 25u;
        const auto model_manifest =
            manifest(kLayers, native_quantised_formats::Q4_K);
        const auto profile =
            DeviceMoETransferSlotDirectory::
                profileForLayerWeightManifest(model_manifest);
        DeviceMoERebalanceConfig rebalance;
        rebalance.num_layers = kLayers;
        rebalance.max_hot_replicas_per_participant =
            kHotReplicasPerParticipant;
        const auto capacity =
            DeviceMoETransferSlotDirectory::planRuntimeCapacity(
                rebalance,
                /*minimum_active_slots=*/0u,
                /*transfer_wave_slots=*/2u,
                /*transfer_buffer_count=*/2u);
        ASSERT_EQ(capacity.active_slots, 1000u);
        ASSERT_EQ(capacity.staging_slots, 4u);
        ASSERT_EQ(capacity.total_slots, 1004u);
        const auto expected_directory =
            DeviceMoETransferSlotDirectory::allocationBOM(
                capacity,
                profile);
        const DeviceMoERebalanceWorkspaceCapacity workspace_capacity{
            .num_layers = kLayers,
            .num_experts = kExperts,
            .participant_count = 2u,
            .layer_window_count = kLayers - 1u,
            .layer_wave_count = 4u,
            .max_hot_replicas_per_participant =
                kHotReplicasPerParticipant,
            .flags = static_cast<std::uint32_t>(
                         DeviceMoERebalanceFlags::DeferRuntimeApply) |
                     static_cast<std::uint32_t>(
                         DeviceMoERebalanceFlags::PlanMissingArrivals),
            .local_transfer_slot_count = capacity.total_slots,
            .collective_payload_slot_capacity = 1u,
            .phase = DeviceMoERebalanceStagePhase::PlanCopyApply,
            .transfer_mode =
                DeviceMoERebalanceTransferMode::CompactTransferSlots,
        };
        const DeviceMoERebalanceWorkspaceBinding workspace_binding{
            .capacity = workspace_capacity,
            .collective_payload_slot_bytes =
                DeviceMoERebalanceWorkspaceContract::
                    collectivePayloadSlotBytes(
                        profile.max_wire_payload_bytes),
            .workspace_suffix = "expected_admission",
        };
        const std::size_t expected_workspace =
            DeviceMoERebalanceWorkspaceContract::allocationBytes(
                workspace_binding);

        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.topology = RoutedExpertPlacementTopology::SingleDomain;
        plan.authority_execution =
            MoEOverlayAuthorityExecutionKind::DeviceResident;
        plan.continuation_domain = "rank-local-gpus";
        plan.base_model_domain = "rank-local-gpus";
        plan.shared_expert_domain = "rank-local-gpus";
        RoutedExpertDomain domain;
        domain.name = "rank-local-gpus";
        domain.scope = ExecutionDomainScope::RANK_LOCAL;
        domain.backend = CollectiveBackendType::RCCL;
        domain.participants = {
            GlobalDeviceAddress::rocm(0),
            GlobalDeviceAddress::rocm(1),
        };
        domain.world_ranks = {0, 0};
        domain.owner_rank = 0;
        domain.routed_compute_policy =
            RoutedExpertComputePolicy::Apportioned;
        plan.domains = {std::move(domain)};
        plan.routed_tiers = {RoutedExpertTier{
            .name = "priority-zero",
            .domain = "rank-local-gpus",
            .priority = 0,
            .fallback = true,
        }};

        EXPECT_EQ(
            MoEOverlayCapacityAdmission::selectMigrationStorage(
                plan, MoERebalanceRuntimeMode::Dynamic),
            MoEOverlayMigrationStorageKind::DeviceTransferDirectory);
        EXPECT_EQ(
            MoEOverlayCapacityAdmission::selectMigrationStorage(
                plan, MoERebalanceRuntimeMode::Off),
            MoEOverlayMigrationStorageKind::Disabled);
        auto cross_rank = plan;
        cross_rank.domains.front().world_ranks = {0, 1};
        EXPECT_EQ(
            MoEOverlayCapacityAdmission::selectMigrationStorage(
                cross_rank, MoERebalanceRuntimeMode::Dynamic),
            MoEOverlayMigrationStorageKind::PhysicalResidencyFabric);
        auto heterogeneous = plan;
        heterogeneous.domains.front().participants.back() =
            GlobalDeviceAddress::cuda(0);
        EXPECT_EQ(
            MoEOverlayCapacityAdmission::selectMigrationStorage(
                heterogeneous, MoERebalanceRuntimeMode::Dynamic),
            MoEOverlayMigrationStorageKind::PhysicalResidencyFabric);

        constexpr std::size_t kAvailable =
            std::size_t{8} * 1024u * 1024u * 1024u;
        const auto first = physicalBudget(
            "rank0-rocm0",
            DeviceId::rocm(0),
            kAvailable,
            /*fixed_bytes=*/4096u,
            /*staging_bytes=*/0u);
        const auto second = physicalBudget(
            "rank0-rocm1",
            DeviceId::rocm(1),
            kAvailable,
            /*fixed_bytes=*/4096u,
            /*staging_bytes=*/0u);
        const MoEOverlayCapacityAdmissionPolicy policy{
            .migration_storage =
                MoEOverlayMigrationStorageKind::DeviceTransferDirectory,
            .device_transfer_directory_capacity = capacity,
            .device_rebalance_workspace_capacity = workspace_capacity,
            .overlay_world_size = 1,
        };

        const auto input =
            MoEOverlayCapacityAdmission::buildResolverInput(
                plan,
                kExperts,
                model_manifest,
                {boundBudget(0, first), boundBudget(0, second)},
                policy);
        ASSERT_EQ(input.physical_budgets.size(), 2u);
        for (const auto &budget : input.physical_budgets)
        {
            EXPECT_EQ(
                budget.certificate().bom().bytes(
                    PhysicalMemoryOwner::ExpertMigrationStaging),
                expected_directory.total_bytes);
            EXPECT_EQ(
                budget.certificate().bom().bytes(
                    PhysicalMemoryOwner::ExecutionWorkspace),
                expected_workspace);
        }
        ASSERT_EQ(input.tiers.size(), 1u);
        ASSERT_EQ(input.tiers.front().participants.size(), 2u);
        for (const auto &participant : input.tiers.front().participants)
        {
            EXPECT_EQ(participant.shadow_slots_per_layer, 0u);
            EXPECT_EQ(participant.maximum_concurrent_shadow_slots, 0u);
        }
        EXPECT_TRUE(
            MoEOverlayCapacityAdmission::transferStagingBOM(
                plan, 1, policy,{},0)
                .empty());

        auto incomplete_policy = policy;
        incomplete_policy.device_rebalance_workspace_capacity.reset();
        EXPECT_THROW(
            (void)MoEOverlayCapacityAdmission::buildResolverInput(
                plan,
                kExperts,
                model_manifest,
                {boundBudget(0, first), boundBudget(0, second)},
                incomplete_policy),
            std::invalid_argument)
            << "A graph-owned transfer directory without its maintenance workspace must fail admission.";
    }

    /** @test A layer with twice the share gets twice the experts of a tier of automatic size; a cap per layer restores the even split. */
    TEST(MoEOverlayCapacityResolver, AutomaticFillFollowsTheSharesOfTheLayers)
    {
        constexpr int kLayers = 4, kExperts = 8;
        auto model_manifest = manifest(kLayers, native_quantised_formats::Q4_K, /*vary_geometry=*/false);
        const auto footprints = MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        const auto fill = [&](int cap) {
            MoEOverlayCapacityResolverInput input;
            input.num_experts = kExperts;
            input.initial_residency_policy = MoEOverlayInitialResidencyPolicy::PriorityFillOnly;
            input.layer_weight_manifest = model_manifest;
            input.physical_budgets = {exactBudget("card", DeviceId::cuda(0), footprints, {3, 3, 3, 3}, 0),
                                      exactBudget("host", DeviceId::cpu(), footprints, {8, 8, 8, 8}, 0)};
            input.tiers = {tier(0, "cards", 0, false, MoEOverlayLiveQuotaMode::Automatic, {participant(0, "card", 0)}),
                           tier(1, "memory", 1, true, MoEOverlayLiveQuotaMode::Automatic, {participant(1, "host", 0)})};
            if (cap) input.tiers[0].max_live_experts_per_layer.assign(kLayers, cap);
            return MoEOverlayCapacityResolver::resolve(input).tier(0)->live_experts_per_layer;
        };
        EXPECT_EQ(fill(0), (std::vector<int>{3, 3, 3, 3}));
        model_manifest[0].automatic_fill_share = model_manifest[1].automatic_fill_share = 2;
        EXPECT_EQ(fill(0), (std::vector<int>{4, 4, 2, 2}));
        EXPECT_EQ(fill(3), (std::vector<int>{3, 3, 3, 3}));
        model_manifest[0].automatic_fill_share = 0;
        EXPECT_FALSE(model_manifest[0].valid());
    }

    /** @test The registered shares of the 40 released DeepSeek-V4.1 layers give their experts as measured: two parts to layers 0-19, one to the others. */
    TEST(MoEOverlayCapacityResolver, DeepSeekV41LayersGetTheirReleasedQuotas)
    {
        constexpr int kLayers = 40, kExperts = 384;
        std::vector<int> layers(kLayers);
        std::iota(layers.begin(), layers.end(), 0);
        const auto shares = GraphConfigBuilderRegistry::create("deepseek41")->automaticExpertFillShares(test::deepSeekV41MetadataFixture(test::DeepSeekV41LayerPattern::release()), layers);
        ASSERT_EQ(shares.size(), layers.size());
        auto model_manifest = manifest(kLayers, native_quantised_formats::Q4_K, /*vary_geometry=*/false);
        for (std::size_t layer = 0; layer < shares.size(); ++layer)
        {
            EXPECT_EQ(shares[layer], layer < 20 ? 2 : 1) << "layer " << layer;
            model_manifest[layer].automatic_fill_share = shares[layer];
        }
        const auto footprints = MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        // What two cards of 94 GB hold with chunks of 2,048 rows: 224 experts per layer on average.
        MoEOverlayCapacityResolverInput input;
        input.num_experts = kExperts;
        input.initial_residency_policy = MoEOverlayInitialResidencyPolicy::PriorityFillOnly;
        input.layer_weight_manifest = model_manifest;
        input.physical_budgets = {exactBudget("card", DeviceId::cuda(0), footprints, std::vector<int>(kLayers, 224), 0),
                                  exactBudget("host", DeviceId::cpu(), footprints, std::vector<int>(kLayers, kExperts), 0)};
        input.tiers = {tier(0, "cards", 0, false, MoEOverlayLiveQuotaMode::Automatic, {participant(0, "card", 0)}),
                       tier(1, "memory", 1, true, MoEOverlayLiveQuotaMode::Automatic, {participant(1, "host", 0)})};
        const auto quotas = MoEOverlayCapacityResolver::resolve(input).tier(0)->live_experts_per_layer;
        EXPECT_EQ(std::accumulate(quotas.begin(), quotas.end(), 0), 40 * 224);
        for (int layer = 0; layer < kLayers; ++layer)
        {
            const int most = layer < 20 ? 299 : 150;
            EXPECT_GE(quotas[static_cast<std::size_t>(layer)], most - 1) << "layer " << layer;
            EXPECT_LE(quotas[static_cast<std::size_t>(layer)], most) << "layer " << layer;
        }
    }

    /**
     * @test Higher execution-frequency layers (e.g., learned speculative
     *       predictor MoE layers) reach 100% preferred-tier residency before
     *       main layers distribute remaining budget, in both static and dynamic
     *       modes, while tight VRAM never exceeds BOM or breaks migration seed.
     */
    TEST(MoEOverlayCapacityResolver,
         ExecutionFrequencyPriorityFillsPredictorBeforeMainLayersStaticAndDynamic)
    {
        constexpr int kLayers = 4;
        constexpr int kExperts = 8;
        auto model_manifest = manifest(
            kLayers, native_quantised_formats::Q4_K, /*vary_geometry=*/false);
        model_manifest[3].execution_frequency_weight = 2; // Predictor layer.
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);

        // Tier-0 budget fits 14 experts total across 4 layers:
        //   8/8 (100%) on predictor layer 3 + 2/L evenly across main layers 0..2.
        const auto make_input =
            [&](const std::vector<int> &tier0_counts,
                MoEOverlayInitialResidencyPolicy policy)
        {
            MoEOverlayCapacityResolverInput input;
            input.num_experts = kExperts;
            input.initial_residency_policy = policy;
            input.layer_weight_manifest = model_manifest;
            input.physical_budgets = {
                exactBudget("fast-gpu", DeviceId::cuda(0), footprints, tier0_counts, 0),
                exactBudget("slow-gpu0", DeviceId::rocm(0), footprints, {8, 8, 8, 8}, 0),
                exactBudget("slow-gpu1", DeviceId::rocm(1), footprints, {8, 8, 8, 8}, 0),
            };
            input.tiers = {
                tier(0, "tier0", 0, false, MoEOverlayLiveQuotaMode::Automatic,
                     {participant(0, "fast-gpu", 0)}),
                tier(1, "tier1", 1, true, MoEOverlayLiveQuotaMode::Automatic,
                     {participant(1, "slow-gpu0", 0), participant(2, "slow-gpu1", 0)}),
            };
            return input;
        };

        for (const auto policy : {
                 MoEOverlayInitialResidencyPolicy::PriorityFillOnly,
                 MoEOverlayInitialResidencyPolicy::MigrationSourcePerParticipant})
        {
            const auto result = MoEOverlayCapacityResolver::resolve(
                make_input({2, 2, 2, 8}, policy));
            ASSERT_NE(result.tier(0), nullptr);
            ASSERT_NE(result.tier(1), nullptr);
            EXPECT_EQ(result.tier(0)->live_experts_per_layer,
                      (std::vector<int>{2, 2, 2, 8}));
            EXPECT_EQ(result.tier(1)->live_experts_per_layer,
                      (std::vector<int>{6, 6, 6, 0}));

            MoERoutedExpertPlacementPlan plan;
            plan.enabled = true;
            plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
            plan.continuation_domain = "d0";
            plan.shared_expert_domain = "d0";
            RoutedExpertDomain d0;
            d0.name = "d0";
            d0.scope = ExecutionDomainScope::SINGLE;
            d0.participants = {GlobalDeviceAddress::cuda(0)};
            d0.owner_rank = 0;
            RoutedExpertDomain d1;
            d1.name = "d1";
            d1.scope = ExecutionDomainScope::RANK_LOCAL;
            d1.participants = {GlobalDeviceAddress::rocm(0), GlobalDeviceAddress::rocm(1)};
            d1.owner_rank = 1;
            plan.domains = {d0, d1};
            plan.routed_tiers = {
                RoutedExpertTier{.name = "tier0", .domain = "d0", .priority = 0},
                RoutedExpertTier{.name = "tier1", .domain = "d1", .priority = 1, .fallback = true},
            };
            const auto bound =
                MoEOverlayCapacityResolver::installResolvedQuotas(plan, result);
            EXPECT_TRUE(bound.tierHasFrozenResidencyForLayer(0, 3));
            EXPECT_FALSE(bound.tierHasFrozenResidencyForLayer(1, 3));
            EXPECT_FALSE(bound.layerHasExternalTierResidency(3));
            EXPECT_TRUE(bound.layerHasExternalTierResidency(0));
            EXPECT_TRUE(bound.layerHasExternalTierResidency(1));
            EXPECT_TRUE(bound.layerHasExternalTierResidency(2));
        }

        // Tight-VRAM safety: tier-0 holds only 6 experts total (< 8 needed to
        // pin layer 3 to 100%). Static fills layer 3 to 6/8 within BOM; Dynamic
        // preserves tier-0 & tier-1 migration source seeds on all 4 layers.
        {
            const auto static_tight = MoEOverlayCapacityResolver::resolve(
                make_input({0, 0, 0, 6},
                           MoEOverlayInitialResidencyPolicy::PriorityFillOnly));
            EXPECT_EQ(static_tight.tier(0)->live_experts_per_layer,
                      (std::vector<int>{0, 0, 0, 6}));
            EXPECT_EQ(static_tight.tier(1)->live_experts_per_layer,
                      (std::vector<int>{8, 8, 8, 2}));

            // 6 experts on tier-0 in Dynamic: 1 seed on each of 4 layers (4 total)
            // + 2 extra experts prioritized to layer 3 (total 3 on layer 3),
            // leaving 5 on tier-1 (strictly >= 2 migration-source participants).
            const auto dynamic_tight = MoEOverlayCapacityResolver::resolve(
                make_input({1, 1, 1, 3},
                           MoEOverlayInitialResidencyPolicy::
                               MigrationSourcePerParticipant));
            EXPECT_EQ(dynamic_tight.tier(0)->live_experts_per_layer,
                      (std::vector<int>{1, 1, 1, 3}));
            EXPECT_EQ(dynamic_tight.tier(1)->live_experts_per_layer,
                      (std::vector<int>{7, 7, 7, 5}));
        }
    }

    TEST(MoEOverlayCapacityResolver, AutomaticTiersUseOnlyPriorityAcrossScrambledNamesAndOrder)
    {
        constexpr int kExperts = 6;
        const auto model_manifest = manifest(
            2, native_quantised_formats::Q4_K, /*vary_geometry=*/true);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);

        MoEOverlayCapacityResolverInput input;
        input.num_experts = kExperts;
        input.layer_weight_manifest = model_manifest;
        input.physical_budgets = {
            exactBudget("resource-z", DeviceId::cuda(0), footprints, {2, 2}, 1),
            exactBudget("resource-a", DeviceId::rocm(0), footprints, {1, 1}, 1),
            exactBudget("resource-m", DeviceId::cpu(), footprints, {3, 3}, 1),
        };
        input.tiers = {
            tier(2, "opaque-archive", 40, true,
                 MoEOverlayLiveQuotaMode::Automatic,
                 {participant(300, "resource-m")}),
            tier(0, "opaque-zebra", -7, false,
                 MoEOverlayLiveQuotaMode::Automatic,
                 {participant(100, "resource-z")}),
            tier(1, "opaque-alpha", 12, false,
                 MoEOverlayLiveQuotaMode::Automatic,
                 {participant(200, "resource-a")}),
        };

        const auto result = MoEOverlayCapacityResolver::resolve(input);
        ASSERT_NE(result.tier(0), nullptr);
        ASSERT_NE(result.tier(1), nullptr);
        ASSERT_NE(result.tier(2), nullptr);
        EXPECT_EQ(result.tier(0)->live_experts_per_layer,
                  (std::vector<int>{2, 2}));
        EXPECT_EQ(result.tier(1)->live_experts_per_layer,
                  (std::vector<int>{1, 1}));
        EXPECT_EQ(result.tier(2)->live_experts_per_layer,
                  (std::vector<int>{3, 3}));
        EXPECT_TRUE(result.tier(0)->has_live_residency);
        EXPECT_TRUE(result.tier(1)->has_live_residency);
        EXPECT_TRUE(result.tier(2)->has_live_residency);
        ASSERT_NE(result.physical_memory_admission, nullptr);
        EXPECT_EQ(
            result.physical_memory_admission->plan().resources().size(),
            input.physical_budgets.size());

        for (const auto &budget : input.physical_budgets)
        {
            const auto *resource = result.resource(budget.resourceId());
            ASSERT_NE(resource, nullptr) << budget.resourceId();
            EXPECT_EQ(
                resource->authority().get(),
                result.physical_memory_admission.get());
            EXPECT_EQ(
                &resource->bom(),
                result.physical_memory_admission->plan().find({
                    .world_rank = -1,
                    .device = budget.device(),
                }));
            EXPECT_EQ(resource->usedBytes(), budget.usableBudgetBytes());
            EXPECT_EQ(resource->remainingBytes(), 0u);
            EXPECT_EQ(resource->shadow_arrival_capacity_per_layer,
                      (std::vector<int>{1, 1}));
        }
        for (std::size_t layer_idx = 0; layer_idx < 2; ++layer_idx)
        {
            EXPECT_EQ(
                result.tier(0)->live_experts_per_layer[layer_idx] +
                    result.tier(1)->live_experts_per_layer[layer_idx] +
                    result.tier(2)->live_experts_per_layer[layer_idx],
                kExperts);
        }

        MoERoutedExpertPlacementPlan placement_plan;
        placement_plan.enabled = true;
        placement_plan.topology =
            RoutedExpertPlacementTopology::TieredOverlay;
        placement_plan.continuation_domain = "opaque-domain";
        placement_plan.shared_expert_domain = "opaque-domain";
        placement_plan.residency_policy =
            RoutedExpertResidencyPolicy::StaticById;
        RoutedExpertDomain domain;
        domain.name = "opaque-domain";
        domain.scope = ExecutionDomainScope::SINGLE;
        domain.participants = {GlobalDeviceAddress::cpu(0)};
        domain.owner_rank = 0;
        placement_plan.domains = {domain};
        placement_plan.routed_tiers = {
            RoutedExpertTier{
                .name = "opaque-zebra",
                .domain = domain.name,
                .priority = -7,
            },
            RoutedExpertTier{
                .name = "opaque-alpha",
                .domain = domain.name,
                .priority = 12,
            },
            RoutedExpertTier{
                .name = "opaque-archive",
                .domain = domain.name,
                .priority = 40,
                .fallback = true,
            },
        };

        const auto capacity_bound =
            MoEOverlayCapacityResolver::installResolvedQuotas(
                placement_plan,
                result);
        EXPECT_EQ(
            capacity_bound.routed_tiers[0]
                .resolved_live_experts_per_layer,
            (std::vector<int>{2, 2}));
        EXPECT_EQ(
            capacity_bound.routed_tiers[1]
                .resolved_live_experts_per_layer,
            (std::vector<int>{1, 1}));
        EXPECT_EQ(
            capacity_bound.routed_tiers[2]
                .resolved_live_experts_per_layer,
            (std::vector<int>{3, 3}));

        MoERoutedExpertModelMetadata metadata;
        metadata.num_layers = 2;
        metadata.num_experts = kExperts;
        metadata.d_model = 64;
        metadata.routed_intermediate_size = 96;
        metadata.routed_quant_type = "Q4_K";
        const auto placed = MoERoutedExpertPlacementPlanner::plan(
            capacity_bound,
            metadata);
        ASSERT_EQ(placed.planned_plan.placements.size(), 2u);
        EXPECT_EQ(
            placed.planned_plan.placements[0].routed_expert_tier,
            (std::vector<int>{0, 0, 1, 2, 2, 2}));
        EXPECT_EQ(
            placed.planned_plan.placements[1].routed_expert_tier,
            (std::vector<int>{0, 0, 1, 2, 2, 2}));
    }

    TEST(MoEOverlayCapacityResolver,
         MigrationSourcesSeedEveryParticipantBeforeStrictPriorityFill)
    {
        constexpr int kExperts = 8;
        const auto model_manifest = manifest(
            1, native_quantised_formats::Q4_K);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);

        MoEOverlayCapacityResolverInput input;
        input.num_experts = kExperts;
        input.layer_weight_manifest = model_manifest;
        input.physical_budgets = {
            exactBudget("priority-0-a", DeviceId::cuda(0), footprints, {3}, 1),
            exactBudget("priority-0-b", DeviceId::cuda(1), footprints, {3}, 1),
            exactBudget("priority-8-a", DeviceId::rocm(0), footprints, {2}, 1),
            exactBudget("priority-8-b", DeviceId::rocm(1), footprints, {2}, 1),
            exactBudget("priority-19", DeviceId::cpu(), footprints, {1}, 1),
        };
        input.tiers = {
            tier(
                0,
                "opaque-zero",
                0,
                false,
                MoEOverlayLiveQuotaMode::Automatic,
                {
                    participant(0, "priority-0-a"),
                    participant(1, "priority-0-b"),
                }),
            tier(
                1,
                "opaque-eight",
                8,
                false,
                MoEOverlayLiveQuotaMode::Automatic,
                {
                    participant(2, "priority-8-a"),
                    participant(3, "priority-8-b"),
                },
                {},
                MoEOverlayTierCopyPolicy::Replicated),
            tier(
                2,
                "opaque-nineteen",
                19,
                true,
                MoEOverlayLiveQuotaMode::Automatic,
                {participant(4, "priority-19")}),
        };

        const auto priority_only =
            MoEOverlayCapacityResolver::resolve(input);
        EXPECT_EQ(
            priority_only.tier(0)->live_experts_per_layer,
            (std::vector<int>{6}));
        EXPECT_EQ(
            priority_only.tier(1)->live_experts_per_layer,
            (std::vector<int>{2}));
        EXPECT_EQ(
            priority_only.tier(2)->live_experts_per_layer,
            (std::vector<int>{0}));

        input.initial_residency_policy =
            MoEOverlayInitialResidencyPolicy::
                MigrationSourcePerParticipant;
        const auto seeded = MoEOverlayCapacityResolver::resolve(input);
        ASSERT_NE(seeded.tier(0), nullptr);
        ASSERT_NE(seeded.tier(1), nullptr);
        ASSERT_NE(seeded.tier(2), nullptr);
        EXPECT_EQ(
            seeded.tier(0)->live_experts_per_layer,
            (std::vector<int>{6}));
        EXPECT_EQ(
            seeded.tier(0)->participant_live_copies,
            (std::vector<std::vector<int>>{{3}, {3}}));
        EXPECT_EQ(
            seeded.tier(1)->live_experts_per_layer,
            (std::vector<int>{1}));
        EXPECT_EQ(
            seeded.tier(1)->participant_live_copies,
            (std::vector<std::vector<int>>{{1}, {1}}));
        EXPECT_EQ(
            seeded.tier(2)->live_experts_per_layer,
            (std::vector<int>{1}));
        EXPECT_EQ(
            seeded.tier(2)->participant_live_copies,
            (std::vector<std::vector<int>>{{1}}));

        input.tiers.front().quota_mode =
            MoEOverlayLiveQuotaMode::FixedPerLayer;
        input.tiers.front().fixed_live_experts_per_layer = {1};
        try
        {
            (void)MoEOverlayCapacityResolver::resolve(input);
            FAIL() << "under-seeded fixed migration tier unexpectedly admitted";
        }
        catch (const std::invalid_argument &error)
        {
            const std::string message = error.what();
            EXPECT_NE(message.find("fixed tier 'opaque-zero'"),
                      std::string::npos);
            EXPECT_NE(message.find("requires 2 to seed every participant"),
                      std::string::npos);
        }
    }

    TEST(MoEOverlayCapacityAdmission,
         MigrationFabricSelectsInitialSourceResidencyPolicy)
    {
        const auto model_manifest = manifest(
            1, native_quantised_formats::Q4_0);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        const auto cuda_budget = exactBudget(
            "rank0-cuda0", DeviceId::cuda(0), footprints, {1}, 1);
        const auto cpu_budget = exactBudget(
            "rank0-cpu", DeviceId::cpu(), footprints, {1}, 1);

        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan.continuation_domain = "domain-0";
        plan.base_model_domain = "domain-0";
        plan.shared_expert_domain = "domain-0";
        plan.domains = {
            boundDomain("domain-0", 0, GlobalDeviceAddress::cuda(0)),
            boundDomain("domain-1", 0, GlobalDeviceAddress::cpu(0)),
        };
        plan.routed_tiers = {
            RoutedExpertTier{
                .name = "tier-0",
                .domain = "domain-0",
                .priority = -4,
            },
            RoutedExpertTier{
                .name = "tier-1",
                .domain = "domain-1",
                .priority = 22,
                .fallback = true,
            },
        };
        const std::vector<MoEOverlayBoundPhysicalMemoryBudget> budgets = {
            boundBudget(0, cuda_budget),
            boundBudget(0, cpu_budget),
        };

        const auto immutable =
            MoEOverlayCapacityAdmission::buildResolverInput(
                plan, 2, model_manifest, budgets);
        EXPECT_EQ(
            immutable.initial_residency_policy,
            MoEOverlayInitialResidencyPolicy::PriorityFillOnly);

        const MoEOverlayCapacityAdmissionPolicy migration{
            .migration_storage =
                MoEOverlayMigrationStorageKind::PhysicalResidencyFabric,
            .shadow_slots_per_endpoint_layer = 1,
            .staging_capacity_bytes = 4096,
            .maximum_concurrent_cycles = 1,
            .maximum_cycles_per_layer = 1,
            .distributed_transport = false,
            .overlay_world_size = 1,
        };
        const auto movable =
            MoEOverlayCapacityAdmission::buildResolverInput(
                plan, 2, model_manifest, budgets, migration);
        EXPECT_EQ(
            movable.initial_residency_policy,
            MoEOverlayInitialResidencyPolicy::
                MigrationSourcePerParticipant);
    }

    TEST(MoEOverlayCapacityAdmission,
         BoundRankDeviceResourcesDriveScrambledThreeTierPriorityQuotas)
    {
        constexpr int kExperts = 6;
        const auto model_manifest = manifest(
            2, native_quantised_formats::Q4_K, /*vary_geometry=*/true);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);

        const auto cuda_budget = exactBudget(
            "physical-rank7-cuda0",
            DeviceId::cuda(0),
            footprints,
            {2, 2},
            /*shadow_copies_per_layer=*/0);
        const auto rocm_budget = exactBudget(
            "physical-rank2-rocm3",
            DeviceId::rocm(3),
            footprints,
            {1, 1},
            /*shadow_copies_per_layer=*/0);
        const auto cpu_budget = exactBudget(
            "physical-rank11-cpu",
            DeviceId::cpu(),
            footprints,
            {3, 3},
            /*shadow_copies_per_layer=*/0);

        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan.continuation_domain = "domain-cuda";
        plan.base_model_domain = "domain-cuda";
        plan.shared_expert_domain = "domain-cuda";
        plan.residency_policy = RoutedExpertResidencyPolicy::StaticById;
        plan.domains = {
            boundDomain(
                "domain-cpu", 11, GlobalDeviceAddress::cpu(1, "node-z")),
            boundDomain(
                "domain-cuda", 7, GlobalDeviceAddress::cuda(0, 0, "node-a")),
            boundDomain(
                "domain-rocm", 2, GlobalDeviceAddress::rocm(3, 1, "node-b")),
        };
        /* Declaration/index order deliberately opposes integer preference. */
        plan.routed_tiers = {
            RoutedExpertTier{
                .name = "violet",
                .domain = "domain-cpu",
                .priority = 91,
                .fallback = true,
            },
            RoutedExpertTier{
                .name = "square",
                .domain = "domain-cuda",
                .priority = -13,
            },
            RoutedExpertTier{
                .name = "lemur",
                .domain = "domain-rocm",
                .priority = 6,
            },
        };

        const std::vector<MoEOverlayBoundPhysicalMemoryBudget> budgets = {
            boundBudget(2, rocm_budget),
            boundBudget(11, cpu_budget),
            boundBudget(7, cuda_budget),
        };
        const auto input = MoEOverlayCapacityAdmission::buildResolverInput(
            plan, kExperts, model_manifest, budgets);
        ASSERT_EQ(input.tiers.size(), 3u);
        EXPECT_EQ(input.tiers[0].tier_name, "violet");
        EXPECT_EQ(input.tiers[0].priority, 91);
        EXPECT_EQ(input.tiers[0].participants[0].resource_id,
                  cpu_budget.resourceId());
        EXPECT_EQ(input.tiers[1].participants[0].resource_id,
                  cuda_budget.resourceId());
        EXPECT_EQ(input.tiers[2].participants[0].resource_id,
                  rocm_budget.resourceId());

        const auto capacity = MoEOverlayCapacityResolver::resolve(input);
        ASSERT_NE(capacity.tier(0), nullptr);
        ASSERT_NE(capacity.tier(1), nullptr);
        ASSERT_NE(capacity.tier(2), nullptr);
        EXPECT_EQ(capacity.tier(0)->live_experts_per_layer,
                  (std::vector<int>{3, 3}));
        EXPECT_EQ(capacity.tier(1)->live_experts_per_layer,
                  (std::vector<int>{2, 2}));
        EXPECT_EQ(capacity.tier(2)->live_experts_per_layer,
                  (std::vector<int>{1, 1}));

        const auto capacity_bound =
            MoEOverlayCapacityAdmission::resolveAndInstall(
                plan, kExperts, model_manifest, budgets);
        MoERoutedExpertModelMetadata metadata;
        metadata.num_layers = 2;
        metadata.num_experts = kExperts;
        metadata.d_model = 64;
        metadata.routed_intermediate_size = 96;
        metadata.routed_quant_type = "Q4_K";
        const auto placed = MoERoutedExpertPlacementPlanner::plan(
            capacity_bound, metadata);
        ASSERT_EQ(placed.planned_plan.placements.size(), 2u);
        for (const auto &layer_placement : placed.planned_plan.placements)
        {
            EXPECT_EQ(
                layer_placement.routed_expert_tier,
                (std::vector<int>{1, 1, 2, 0, 0, 0}));
        }
    }

    TEST(MoEOverlayCapacityAdmission,
         SharedPhysicalResourceIsChargedOnceAcrossOpaqueLogicalTiers)
    {
        constexpr int kExperts = 2;
        const auto model_manifest = manifest(1, native_quantised_formats::Q5_K);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        const auto shared_budget = exactBudget(
            "rank4-cuda1-shared-authority",
            DeviceId::cuda(1),
            footprints,
            {2},
            /*shadow_copies_per_layer=*/0);

        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan.continuation_domain = "left-domain";
        plan.base_model_domain = "left-domain";
        plan.shared_expert_domain = "left-domain";
        plan.residency_policy = RoutedExpertResidencyPolicy::StaticById;
        plan.domains = {
            boundDomain(
                "left-domain", 4, GlobalDeviceAddress::cuda(1, 0, "node")),
            boundDomain(
                "right-domain", 4, GlobalDeviceAddress::cuda(1, 0, "node")),
        };
        plan.routed_tiers = {
            RoutedExpertTier{
                .name = "first-opaque-label",
                .domain = "left-domain",
                .priority = -2,
                .max_experts_per_layer = 1,
            },
            RoutedExpertTier{
                .name = "second-opaque-label",
                .domain = "right-domain",
                .priority = 44,
                .fallback = true,
            },
        };

        const auto input = MoEOverlayCapacityAdmission::buildResolverInput(
            plan,
            kExperts,
            model_manifest,
            {boundBudget(4, shared_budget)});
        ASSERT_EQ(input.physical_budgets.size(), 1u);
        ASSERT_EQ(input.tiers.size(), 2u);
        EXPECT_EQ(input.tiers[0].participants[0].resource_id,
                  shared_budget.resourceId());
        EXPECT_EQ(input.tiers[1].participants[0].resource_id,
                  shared_budget.resourceId());
        EXPECT_NE(input.tiers[0].participants[0].participant_id,
                  input.tiers[1].participants[0].participant_id);

        const auto capacity = MoEOverlayCapacityResolver::resolve(input);
        EXPECT_EQ(capacity.tier(0)->live_experts_per_layer,
                  (std::vector<int>{1}));
        EXPECT_EQ(capacity.tier(1)->live_experts_per_layer,
                  (std::vector<int>{1}));
        const auto *physical = capacity.resource(shared_budget.resourceId());
        ASSERT_NE(physical, nullptr);
        EXPECT_EQ(physical->shadow_arrival_capacity_per_layer,
                  (std::vector<int>{0}));
        EXPECT_EQ(physical->live_copies_per_layer,
                  (std::vector<int>{2}));
        EXPECT_EQ(physical->usedBytes(), shared_budget.usableBudgetBytes());
    }

    TEST(MoEOverlayCapacityAdmission,
         MissingBoundResourceAndTensorShardedTierFailClosed)
    {
        const auto model_manifest = manifest(1, native_quantised_formats::Q4_0);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        const auto budget = exactBudget(
            "rank3-cuda0",
            DeviceId::cuda(0),
            footprints,
            {1},
            /*shadow_copies_per_layer=*/1);

        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan.continuation_domain = "opaque-domain";
        plan.base_model_domain = "opaque-domain";
        plan.shared_expert_domain = "opaque-domain";
        plan.domains = {boundDomain(
            "opaque-domain", 3, GlobalDeviceAddress::cuda(0))};
        plan.routed_tiers = {RoutedExpertTier{
            .name = "opaque-tier",
            .domain = "opaque-domain",
            .priority = 8,
            .fallback = true,
        }};

        EXPECT_THROW(
            (void)MoEOverlayCapacityAdmission::buildResolverInput(
                plan,
                /*num_experts=*/1,
                model_manifest,
                {boundBudget(9, budget)}),
            std::invalid_argument);

        plan.domains[0].routed_compute_policy =
            RoutedExpertComputePolicy::TensorSharded;
        EXPECT_THROW(
            (void)MoEOverlayCapacityAdmission::buildResolverInput(
                plan,
                /*num_experts=*/1,
                model_manifest,
                {boundBudget(3, budget)}),
            std::invalid_argument);
    }

    TEST(MoEOverlayCapacityAdmission,
         TransferStagingBomPricesLocalHeterogeneousAndRelayResourcesExactly)
    {
        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan.continuation_domain = "domain-a";
        plan.base_model_domain = "domain-a";
        plan.shared_expert_domain = "domain-a";
        plan.domains = {
            boundDomain("domain-a", 0, GlobalDeviceAddress::cuda(0)),
            boundDomain("domain-b", 0, GlobalDeviceAddress::rocm(2)),
            boundDomain("domain-c", 0, GlobalDeviceAddress::cpu(0)),
        };
        plan.routed_tiers = {
            RoutedExpertTier{
                .name = "alpha",
                .domain = "domain-a",
                .priority = -9,
            },
            RoutedExpertTier{
                .name = "beta",
                .domain = "domain-b",
                .priority = 7,
            },
            RoutedExpertTier{
                .name = "gamma",
                .domain = "domain-c",
                .priority = 101,
                .fallback = true,
            },
        };

        constexpr std::size_t kChunk = 4096;
        const MoEOverlayCapacityAdmissionPolicy policy{
            .migration_storage =
                MoEOverlayMigrationStorageKind::PhysicalResidencyFabric,
            .shadow_slots_per_endpoint_layer = 1,
            .staging_capacity_bytes = kChunk,
            .distributed_transport = true,
            .overlay_world_size = 2,
        };
        const auto charges = MoEOverlayCapacityAdmission::transferStagingBOM(
            plan, /*world_size=*/2, policy,manifest(1,native_quantised_formats::Q4_0),4);
        const auto bytesFor = [&](int rank, DeviceId device)
        {
            const auto found = std::find_if(
                charges.begin(), charges.end(), [&](const auto &charge)
                {
                    return charge.world_rank == rank &&
                           charge.device == device;
                });
            return found == charges.end() ? std::size_t{0} : found->bytes;
        };

        /*
         * Each GPU owns six local CPU-edge chunks plus six remote chunks.
         * Rank-zero host memory owns 12 CPU-edge, 24 heterogeneous-blob,
         * 12 remote-GPU, and nine global MPI-lane chunks. Relay rank one owns
         * only the same nine global MPI payload lanes.
         */
        EXPECT_EQ(bytesFor(0, DeviceId::cuda(0)), 12u * kChunk);
        EXPECT_EQ(bytesFor(0, DeviceId::rocm(2)), 12u * kChunk);
        EXPECT_EQ(bytesFor(0, DeviceId::cpu()), 57u * kChunk);
        EXPECT_EQ(bytesFor(1, DeviceId::cpu()), 9u * kChunk);
        EXPECT_EQ(charges.size(), 4u);

        auto underprovisioned_two_cycle_policy = policy;
        underprovisioned_two_cycle_policy.maximum_concurrent_cycles = 2;
        underprovisioned_two_cycle_policy.maximum_cycles_per_layer = 2;
        EXPECT_THROW(
            (void)MoEOverlayCapacityAdmission::transferStagingBOM(
                plan, /*world_size=*/2,
                underprovisioned_two_cycle_policy,manifest(1,native_quantised_formats::Q4_0),4),
            std::invalid_argument);

        auto two_cycle_policy = underprovisioned_two_cycle_policy;
        two_cycle_policy.shadow_slots_per_endpoint_layer =
            MoEOverlayCapacityAdmissionPolicy::
                requiredShadowSlotsPerEndpointLayer(
                    two_cycle_policy.maximum_concurrent_cycles,
                    two_cycle_policy.maximum_cycles_per_layer);
        const auto two_cycle_charges =
            MoEOverlayCapacityAdmission::transferStagingBOM(
                plan, /*world_size=*/2, two_cycle_policy,manifest(1,native_quantised_formats::Q4_0),4);
        ASSERT_EQ(two_cycle_charges.size(), charges.size());
        for (std::size_t index = 0; index < charges.size(); ++index)
        {
            EXPECT_EQ(
                two_cycle_charges[index].world_rank,
                charges[index].world_rank);
            EXPECT_EQ(
                two_cycle_charges[index].device,
                charges[index].device);
            EXPECT_EQ(two_cycle_charges[index].bytes, 2u * charges[index].bytes);
        }

        auto broad_one_cycle_per_layer_policy = two_cycle_policy;
        broad_one_cycle_per_layer_policy.maximum_concurrent_cycles = 8;
        broad_one_cycle_per_layer_policy.maximum_cycles_per_layer = 1;
        broad_one_cycle_per_layer_policy.shadow_slots_per_endpoint_layer =
            MoEOverlayCapacityAdmissionPolicy::
                requiredShadowSlotsPerEndpointLayer(
                    broad_one_cycle_per_layer_policy
                        .maximum_concurrent_cycles,
                    broad_one_cycle_per_layer_policy
                        .maximum_cycles_per_layer);
        EXPECT_EQ(
            broad_one_cycle_per_layer_policy
                .shadow_slots_per_endpoint_layer,
            1u);
        const auto broad_charges =
            MoEOverlayCapacityAdmission::transferStagingBOM(
                plan, /*world_size=*/2,
                broad_one_cycle_per_layer_policy,manifest(8,native_quantised_formats::Q4_0),4);
        ASSERT_EQ(broad_charges.size(), charges.size());
        for (std::size_t index = 0; index < charges.size(); ++index)
        {
            EXPECT_EQ(
                broad_charges[index].bytes,
                8u * charges[index].bytes);
        }
    }

    TEST(MoEOverlayLocalCapacityPlanner,
         RankLocalGPUActivationBOMKeepsOnePhysicalOwnerAndExactEndpointGrants)
    {
        MoERoutedExpertPlacementPlan overlay;
        overlay.enabled = true;
        overlay.topology = RoutedExpertPlacementTopology::TieredOverlay;
        overlay.continuation_domain = "opaque-primary";
        overlay.base_model_domain = "opaque-primary";
        overlay.shared_expert_domain = "opaque-primary";
        overlay.continuation_domain_spec.domain = "opaque-primary";
        overlay.continuation_domain_spec.logical_root_participant = 0;

        RoutedExpertDomain primary;
        primary.name = "opaque-primary";
        primary.scope = ExecutionDomainScope::RANK_LOCAL;
        primary.participants = {
            GlobalDeviceAddress::cuda(0),
            GlobalDeviceAddress::cuda(1),
        };
        primary.world_ranks = {0, 0};
        primary.owner_rank = 0;
        primary.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;

        RoutedExpertDomain secondary;
        secondary.name = "opaque-secondary";
        secondary.scope = ExecutionDomainScope::RANK_LOCAL;
        secondary.participants = {
            GlobalDeviceAddress::rocm(0),
            GlobalDeviceAddress::rocm(1),
            GlobalDeviceAddress::rocm(2),
            GlobalDeviceAddress::rocm(3),
        };
        secondary.world_ranks = {0, 0, 0, 0};
        secondary.owner_rank = 0;
        secondary.routed_compute_policy =
            RoutedExpertComputePolicy::Apportioned;

        RoutedExpertDomain inter_node;
        inter_node.name = "opaque-inter-node";
        inter_node.scope = ExecutionDomainScope::SINGLE;
        inter_node.participants = {GlobalDeviceAddress::cuda(2)};
        inter_node.world_ranks = {2};
        inter_node.owner_rank = 2;
        inter_node.routed_compute_policy =
            RoutedExpertComputePolicy::Apportioned;
        RoutedExpertDomain cpu;
        cpu.name = "original-cpu";
        cpu.scope = ExecutionDomainScope::SINGLE;
        cpu.participants = {GlobalDeviceAddress::cpu(0)};
        cpu.world_ranks = {0};
        cpu.owner_rank = 0;
        overlay.domains = {primary, secondary, inter_node, cpu};
        overlay.routed_tiers = {
            RoutedExpertTier{
                .name = "priority-minus-seven",
                .domain = primary.name,
                .priority = -7,
            },
            RoutedExpertTier{
                .name = "priority-eleven",
                .domain = secondary.name,
                .priority = 11,
            },
            RoutedExpertTier{
                .name = "priority-ninety",
                .domain = inter_node.name,
                .priority = 90,
                .fallback = true,
            },
        };

        overlay.routed_tiers.push_back(RoutedExpertTier{
            .name = "cpu-backing", .domain = cpu.name, .priority = 100,
        });

        ClusterInventory cluster;
        cluster.world_size = 3;
        cluster.ranks.resize(3);
        for (int rank = 0; rank < 3; ++rank)
        {
            cluster.ranks[static_cast<std::size_t>(rank)].rank = rank;
            cluster.ranks[static_cast<std::size_t>(rank)].node_id =
                rank == 2 ? 9 : 4;
            cluster.ranks[static_cast<std::size_t>(rank)].hostname =
                rank == 2 ? "other-node" : "shared-node";
        }

        constexpr std::size_t kRows = 8;
        constexpr int kDModel = 16;
        constexpr int kTopK = 2;
        constexpr std::size_t kFamilies = 3;
        constexpr std::size_t kMatrixBytes =
            kRows * static_cast<std::size_t>(kDModel) * sizeof(float);
        constexpr std::size_t kLaneBytes = kFamilies * kMatrixBytes;
        constexpr std::size_t kCanonicalRouteBytes =
            kRows * static_cast<std::size_t>(kTopK) *
            static_cast<std::size_t>(kDModel) * sizeof(float);
        const auto channel_plan =
            MoEOverlayActivationChannelPlanner::plan({
                .placement_plan = &overlay,
                .cluster_inventory = &cluster,
                .row_capacity = kRows,
                .d_model = kDModel,
                .top_k = kTopK,
                .graph_family_count = kFamilies,
            });

        EXPECT_EQ(channel_plan.payload_matrix_bytes, kMatrixBytes);
        const std::size_t kGrantBytes =
            channel_plan.device_grant_bytes_per_lane;
        EXPECT_EQ(
            channel_plan.canonical_route_matrix_bytes,
            kCanonicalRouteBytes);
        ASSERT_EQ(channel_plan.channels.size(), 1u)
            << "the different-node tier must remain on the MPI path";
        const auto &channel = channel_plan.channels.front();
        EXPECT_EQ(channel.tier_index, 1);
        EXPECT_EQ(channel.domain_ordinal, 1);
        EXPECT_EQ(channel.source_world_rank, 0);
        EXPECT_EQ(channel.target_world_rank, 0);
        EXPECT_EQ(channel.source_device, DeviceId::cuda(0));
        EXPECT_EQ(
            channel.targetParticipantIds(),
            (std::vector<int>{2, 3, 4, 5}));
        ASSERT_EQ(channel.source_lanes.size(), 4u);
        ASSERT_EQ(channel.target_lanes.size(), 4u);
        for (std::size_t lane = 0; lane < 4u; ++lane)
        {
            EXPECT_EQ(channel.source_lanes[lane].device, DeviceId::cuda(0));
            EXPECT_EQ(
                channel.target_lanes[lane].device,
                DeviceId::rocm(static_cast<int>(lane)));
        }
        EXPECT_EQ(
            channel_plan.stagingBytesFor(0, DeviceId::cuda(0)),
            4u * (kLaneBytes + kGrantBytes));
        EXPECT_EQ(
            channel_plan.stagingBytesFor(0, DeviceId::cuda(1)), 0u);
        for (int device = 0; device < 4; ++device)
        {
            EXPECT_EQ(
                channel_plan.stagingBytesFor(0, DeviceId::rocm(device)),
                kLaneBytes + kGrantBytes + kCanonicalRouteBytes);
        }
        EXPECT_EQ(
            channel_plan.stagingBytesFor(0, DeviceId::cpu()),
            channel.mapping_layout.sourceOwnedBytes() + channel.mapping_layout.targetOwnedBytes() +
                channel.rank_local_lanes.size() * channel_plan.host_grant_bytes_per_lane);
        EXPECT_EQ(channel_plan.stagingBytesFor(1, DeviceId::cpu()), 0u);
        const auto &local = channel.localLanes(0);
        ASSERT_EQ(local.size(), 8u);
        for (std::size_t i = 0; i < local.size(); ++i)
        {
            EXPECT_TRUE(local[i].valid());
            for (std::size_t j = 0; j < i; ++j)
                EXPECT_FALSE(local[i].participant_id == local[j].participant_id &&
                             local[i].device == local[j].device);
        }
        EXPECT_THROW((void)channel.localLanes(1), std::invalid_argument);
        EXPECT_TRUE(MoEOverlayActivationChannelPlanner::requiresActivationChannels(overlay));
        EXPECT_EQ(
            channel_plan.stagingBytesFor(2, DeviceId::cuda(2)), 0u);

    }

// Requires a compiled CUDA/ROCm backend family: its subject prices or
// constructs GPU-native objects that do not exist in a CPU-only build.
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
    TEST(MoEOverlayLocalCapacityPlanner,
         NodeLocalActivationBOMPricesExactRootTargetAndMTPFamilyLanes)
    {
        MoERoutedExpertPlacementPlan overlay;
        overlay.enabled = true;
        overlay.topology = RoutedExpertPlacementTopology::TieredOverlay;
        overlay.continuation_domain = "opaque-primary";
        overlay.base_model_domain = "opaque-primary";
        overlay.shared_expert_domain = "opaque-primary";
        overlay.continuation_domain_spec.domain = "opaque-primary";
        overlay.continuation_domain_spec.logical_root_participant = 0;

        RoutedExpertDomain primary;
        primary.name = "opaque-primary";
        primary.scope = ExecutionDomainScope::RANK_LOCAL;
        primary.participants = {
            GlobalDeviceAddress::cuda(0),
            GlobalDeviceAddress::cuda(1),
        };
        primary.world_ranks = {0, 0};
        primary.owner_rank = 0;
        primary.routed_compute_policy = RoutedExpertComputePolicy::Apportioned;

        RoutedExpertDomain secondary;
        secondary.name = "opaque-secondary";
        secondary.scope = ExecutionDomainScope::RANK_LOCAL;
        secondary.participants = {
            GlobalDeviceAddress::rocm(0),
            GlobalDeviceAddress::rocm(1),
            GlobalDeviceAddress::rocm(2),
            GlobalDeviceAddress::rocm(3),
        };
        secondary.world_ranks = {1, 1, 1, 1};
        secondary.owner_rank = 1;
        secondary.routed_compute_policy =
            RoutedExpertComputePolicy::Apportioned;

        RoutedExpertDomain inter_node;
        inter_node.name = "opaque-inter-node";
        inter_node.scope = ExecutionDomainScope::SINGLE;
        inter_node.participants = {GlobalDeviceAddress::cuda(2)};
        inter_node.world_ranks = {2};
        inter_node.owner_rank = 2;
        inter_node.routed_compute_policy =
            RoutedExpertComputePolicy::Apportioned;
        overlay.domains = {primary, secondary, inter_node};
        overlay.routed_tiers = {
            RoutedExpertTier{
                .name = "priority-minus-seven",
                .domain = primary.name,
                .priority = -7,
            },
            RoutedExpertTier{
                .name = "priority-eleven",
                .domain = secondary.name,
                .priority = 11,
            },
            RoutedExpertTier{
                .name = "priority-ninety",
                .domain = inter_node.name,
                .priority = 90,
                .fallback = true,
            },
        };

        ClusterInventory cluster;
        cluster.world_size = 3;
        cluster.ranks.resize(3);
        for (int rank = 0; rank < 3; ++rank)
        {
            cluster.ranks[static_cast<std::size_t>(rank)].rank = rank;
            cluster.ranks[static_cast<std::size_t>(rank)].node_id =
                rank == 2 ? 9 : 4;
            cluster.ranks[static_cast<std::size_t>(rank)].hostname =
                rank == 2 ? "other-node" : "shared-node";
        }

        constexpr std::size_t kRows = 8;
        constexpr int kDModel = 16;
        constexpr int kTopK = 2;
        constexpr std::size_t kFamilies = 3;
        constexpr std::size_t kMatrixBytes =
            kRows * static_cast<std::size_t>(kDModel) * sizeof(float);
        constexpr std::size_t kLaneBytes = kFamilies * kMatrixBytes;
        constexpr std::size_t kCanonicalRouteBytes =
            kRows * static_cast<std::size_t>(kTopK) *
            static_cast<std::size_t>(kDModel) * sizeof(float);
        const auto channel_plan =
            MoEOverlayActivationChannelPlanner::plan({
                .placement_plan = &overlay,
                .cluster_inventory = &cluster,
                .row_capacity = kRows,
                .d_model = kDModel,
                .top_k = kTopK,
                .graph_family_count = kFamilies,
            });

        EXPECT_EQ(channel_plan.payload_matrix_bytes, kMatrixBytes);
        const std::size_t kGrantBytes =
            channel_plan.device_grant_bytes_per_lane;
        EXPECT_EQ(
            channel_plan.canonical_route_matrix_bytes,
            kCanonicalRouteBytes);
        ASSERT_EQ(channel_plan.channels.size(), 1u)
            << "the different-node tier must remain on the MPI path";
        const auto &channel = channel_plan.channels.front();
        EXPECT_EQ(channel.tier_index, 1);
        EXPECT_EQ(channel.domain_ordinal, 1);
        EXPECT_EQ(channel.source_world_rank, 0);
        EXPECT_EQ(channel.target_world_rank, 1);
        EXPECT_EQ(channel.source_device, DeviceId::cuda(0));
        EXPECT_EQ(
            channel.targetParticipantIds(),
            (std::vector<int>{2, 3, 4, 5}));
        ASSERT_EQ(channel.source_lanes.size(), 4u);
        ASSERT_EQ(channel.target_lanes.size(), 4u);
        for (std::size_t lane = 0; lane < 4u; ++lane)
        {
            EXPECT_EQ(channel.source_lanes[lane].device, DeviceId::cuda(0));
            EXPECT_EQ(
                channel.target_lanes[lane].device,
                DeviceId::rocm(static_cast<int>(lane)));
        }
        EXPECT_EQ(
            channel_plan.stagingBytesFor(0, DeviceId::cuda(0)),
            4u * (kLaneBytes + kGrantBytes));
        EXPECT_EQ(
            channel_plan.stagingBytesFor(0, DeviceId::cuda(1)), 0u);
        for (int device = 0; device < 4; ++device)
        {
            EXPECT_EQ(
                channel_plan.stagingBytesFor(1, DeviceId::rocm(device)),
                kLaneBytes + kGrantBytes + kCanonicalRouteBytes);
        }
        EXPECT_EQ(
            channel_plan.stagingBytesFor(0, DeviceId::cpu()),
            channel.mapping_layout.sourceOwnedBytes() +
                channel.source_lanes.size() * channel_plan.host_grant_bytes_per_lane);
        EXPECT_EQ(
            channel_plan.stagingBytesFor(1, DeviceId::cpu()),
            channel.mapping_layout.targetOwnedBytes() +
                channel.target_lanes.size() * channel_plan.host_grant_bytes_per_lane);
        EXPECT_EQ(
            channel_plan.stagingBytesFor(2, DeviceId::cuda(2)), 0u);

        /* The rank-local capacity adapter must add the exact same charge to
         * the continuation root only; the other TP shard retains only its
         * independent model-upload ring. */
        auto profile = smallModelProfile();
        profile.d_model = kDModel;
        // Dynamic expert service admission consumes the same original source
        // geometry as execution. This 16-column channel fixture uses floating
        // sources because its width does not form a complete Q8 block.
        addRoutedExpertMetadata(profile, "F32");
        RankExecutionPlan rank_plan;
        rank_plan.rank = 0;
        rank_plan.first_layer = 0;
        rank_plan.last_layer = profile.n_layers - 1;
        rank_plan.primary_device = GlobalDeviceAddress::cuda(0);
        rank_plan.local_tp_devices = {
            GlobalDeviceAddress::cuda(0),
            GlobalDeviceAddress::cuda(1),
        };
        rank_plan.runtime.batch_size = 1;
        rank_plan.runtime.max_seq_len = 32;
        rank_plan.runtime.kv_cache_precision = KVCachePrecision::FP16;
        rank_plan.runtime.prefix_cache.enabled = false;

        constexpr std::size_t kLargeBudget =
            64ULL * 1024ULL * 1024ULL * 1024ULL;
        auto &rank_zero = cluster.ranks[0];
        rank_zero.cpu_memory_bytes = kLargeBudget;
        rank_zero.cpu.memory_bytes = kLargeBudget;
        rank_zero.cpu.free_memory_bytes = kLargeBudget;
        rank_zero.gpus = {
            DeviceInfo{
                .type = DeviceType::CUDA,
                .local_device_id = 0,
                .memory_bytes = kLargeBudget,
                .free_memory_bytes = kLargeBudget,
                .compute_units = 82,
            },
            DeviceInfo{
                .type = DeviceType::CUDA,
                .local_device_id = 1,
                .memory_bytes = kLargeBudget,
                .free_memory_bytes = kLargeBudget,
                .compute_units = 82,
            },
        };
        // Authored metadata fixture: these local endpoints have no directed
        // peer path. This is not a runtime hardware-capability observation.
        rank_zero.p2p_cuda_count=2;
        rank_zero.p2p_cuda={true,false,false,true};
        overlay.authority_execution=resolveMoEOverlayAuthorityExecutionKind(overlay);
        const auto original_manifest=sourceManifest(profile);
        const auto gpu_load = testGPUWeightLoadCapacityInput();
        const std::array<int, 1> batch_prefill_rows{static_cast<int>(kRows)};
        const auto batch_inventory = MoEOverlayActivationBatchInventory::declare(
            testGraphFamily(profile), batch_prefill_rows, static_cast<int>(kRows), 1,
            MTPRuntimeConfig{}, MTPVerifierGraphFamily::BoundedBuckets, profile.sparseQueryProgramCount());
        const auto capacity = test::planWithRecordedHostServices({
            .model_profile = &profile,
            .rank_plan = &rank_plan,
            .overlay_plan = &overlay,
            .rank_inventory = &rank_zero,
            .cluster_inventory = &cluster,
            .rank_execution_kind =
                OverlayRankExecutionKind::ContinuationAuthority,
            .resident_graph_rows = static_cast<int>(kRows),
            .activation_channel_row_capacity = static_cast<int>(kRows),
            .activation_graph_family_count = kFamilies,
            .activation_prefill_graph_rows = {static_cast<int>(kRows)},
            .activation_batch_inventory = batch_inventory,
            .generation_domain = DeviceGenerationExecutionDomain::HostedBoundary,
            .captured_graph_plan = resolveMoEOverlayCapturedGraphPlan(
                profile.n_layers,
                MoEOverlayAuthorityExecutionKind::HostResident,
                /*model_graph_identity_count=*/11u,
                /*model_graph_topology_variant_count=*/1u,
                /*auxiliary_executable_count=*/0u),
            .gpu_weight_load = gpu_load,
            .graph_family = testGraphFamily(profile),
            .original_expert_manifest = original_manifest,
        });
        const auto budgetFor = [&](DeviceId device)
            -> const MoEOverlayBoundPhysicalMemoryBudget &
        {
            const auto found = std::find_if(
                capacity.physical_budgets.begin(),
                capacity.physical_budgets.end(),
                [&](const auto &budget)
                { return budget.device() == device; });
            if (found == capacity.physical_budgets.end())
                throw std::logic_error("test capacity device is absent");
            return *found;
        };
        const auto upload = resolveGPUWeightLoadMemoryGeometry(
            gpu_load.maximum_source_bytes,
            gpu_load.policy);
        EXPECT_EQ(capacity.activation_batch_inventory, batch_inventory);
        std::vector<MoEOverlayNodeLocalActivationChannelPlan> batch_channels;
        for (const auto& channel : capacity.activation_channel_plan.channels)
            if (channel.source_world_rank == 0 && channel.source_device == DeviceId::cuda(0))
                batch_channels.push_back(channel);
        std::size_t batch_gpu_bytes = 0;
        for (const auto& source : batch_inventory->sources())
            for (std::size_t ordinal = 0; ordinal < source.model_layers.size(); ++ordinal)
            {
                const auto quoted = source.physical_rows == 0
                    ? MoEOverlayActivationBatchResources::variableSourceBOM(batch_channels, source.maximum_rows,
                        static_cast<std::uint32_t>(ordinal), budgetFor(DeviceId::cpu()).bom().resource(),
                        budgetFor(DeviceId::cuda(0)).bom().resource())
                    : MoEOverlayActivationBatchResources::bom(batch_channels, source.physical_rows,
                        static_cast<std::uint32_t>(ordinal), budgetFor(DeviceId::cpu()).bom().resource(),
                        budgetFor(DeviceId::cuda(0)).bom().resource());
                for (const auto& resource : quoted.resources())
                    if (resource.resource().world_rank == 0 && resource.resource().device == DeviceId::cuda(0))
                        batch_gpu_bytes += resource.bytes(PhysicalMemoryOwner::ActivationTransportStaging);
            }
        EXPECT_EQ(
            budgetFor(DeviceId::cuda(0))
                .stagingBytes(),
            upload.staging_bytes +
                4u * (kLaneBytes + kGrantBytes) + batch_gpu_bytes);
        EXPECT_EQ(
            budgetFor(DeviceId::cuda(1))
                .stagingBytes(),
            upload.staging_bytes);
        const std::size_t captured_graph_bytes =
            estimateCapturedGraphExecutableBytes(
                DeviceId::cuda(0), /*executable_count=*/11u);
        EXPECT_GE(
            budgetFor(DeviceId::cuda(0)).fixedBytes(),
            captured_graph_bytes);
        EXPECT_GE(
            budgetFor(DeviceId::cuda(1)).fixedBytes(),
            captured_graph_bytes);
    }
#endif // defined(HAVE_CUDA) || defined(HAVE_ROCM)

    TEST(MoEOverlayLocalCapacityPlanner,
         HostAuthoritySeparatesCompilationUnitsFromResidentExecutables)
    {
        constexpr int kModelLayers = 48;
        constexpr std::size_t kModelGraphIdentities = 5u;
        constexpr std::size_t kAuxiliaryExecutables = 7u;

        const auto plan =
            resolveMoEOverlayCapturedGraphPlan(
                kModelLayers,
                MoEOverlayAuthorityExecutionKind::HostResident,
                kModelGraphIdentities,
                /*model_graph_topology_variant_count=*/1u,
                kAuxiliaryExecutables);
        ASSERT_TRUE(plan.valid());
        EXPECT_EQ(
            plan.compilation.compilation_units_per_model_graph,
            49u);
        EXPECT_EQ(
            plan.resident_executables.residentExecutableCount(),
            kModelGraphIdentities + kAuxiliaryExecutables);

        const std::size_t physical_bytes =
            estimateCapturedGraphExecutableBytes(
                DeviceId::cuda(0), plan.resident_executables);
        EXPECT_EQ(
            physical_bytes,
            (kModelGraphIdentities + kAuxiliaryExecutables) *
                GPUGraphMemoryContract::kCUDAExecutableReservationBytes)
            << "Compilation children are imported into each retained parent; "
               "they are not independent executable owners.";
    }

    TEST(MoEOverlayLocalCapacityPlanner,
         DeviceAuthorityKeepsCompleteModelGraphsMonolithic)
    {
        const auto plan =
            resolveMoEOverlayCapturedGraphPlan(
                /*model_layer_count=*/48,
                MoEOverlayAuthorityExecutionKind::DeviceResident,
                /*model_graph_identity_count=*/5u,
                /*model_graph_topology_variant_count=*/1u,
                /*auxiliary_executable_count=*/7u);
        ASSERT_TRUE(plan.valid());
        EXPECT_EQ(
            plan.resident_executables.model_graph_identity_count,
            5u);
        EXPECT_EQ(
            plan.resident_executables.model_graph_topology_variant_count,
            1u);
        EXPECT_EQ(
            plan.compilation.compilation_units_per_model_graph,
            1u);
        EXPECT_EQ(
            plan.resident_executables.auxiliary_executable_count,
            7u);
        EXPECT_THROW(
            {
                const auto unresolved =
                    resolveMoEOverlayCapturedGraphPlan(
                        48,
                        MoEOverlayAuthorityExecutionKind::Unresolved,
                        5u,
                        1u,
                        7u);
                (void)unresolved;
            },
            std::invalid_argument);
    }

    TEST(MoEOverlayLocalCapacityPlanner,
         DeviceAuthorityPricesDiagnosticAndLeanTopologyVariants)
    {
        constexpr int kModelLayers = 48;
        constexpr std::size_t kIdentitiesPerVariant = 8u;
        constexpr std::size_t kTopologyVariants = 2u;
        constexpr std::size_t kAuxiliaryExecutables = 13u;
        const auto plan =
            resolveMoEOverlayCapturedGraphPlan(
                kModelLayers,
                MoEOverlayAuthorityExecutionKind::DeviceResident,
                kIdentitiesPerVariant,
            kTopologyVariants,
            kAuxiliaryExecutables);

        EXPECT_EQ(
            plan.resident_executables.model_graph_identity_count,
            kIdentitiesPerVariant);
        EXPECT_EQ(
            plan.resident_executables.model_graph_topology_variant_count,
            kTopologyVariants);
        EXPECT_EQ(
            plan.compilation.compilation_units_per_model_graph,
            1u);
        EXPECT_EQ(
            plan.resident_executables.auxiliary_executable_count,
            kAuxiliaryExecutables);
        EXPECT_EQ(
            estimateCapturedGraphExecutableBytes(
                DeviceId::cuda(0),
                plan.resident_executables),
            (kIdentitiesPerVariant * kTopologyVariants +
             kAuxiliaryExecutables) *
                GPUGraphMemoryContract::kCUDAExecutableReservationBytes);
    }

    /**
     * @brief Prove tier identity never substitutes for rank locality.
     *
     * A one-tier NodeTP overlay still transports activations between its two
     * MPI ranks. This is the production topology that previously reached graph
     * construction with no preflight channel.
     */
    TEST(MoEOverlayLocalCapacityPlanner,
         SingleTierRemoteRankCreatesNodeLocalActivationChannel)
    {
        MoERoutedExpertPlacementPlan overlay;
        overlay.enabled = true;
        overlay.topology = RoutedExpertPlacementTopology::TieredOverlay;
        overlay.continuation_domain = "single-priority-domain";
        overlay.base_model_domain = "single-priority-domain";
        overlay.shared_expert_domain = "single-priority-domain";
        overlay.continuation_domain_spec.domain = "single-priority-domain";
        overlay.continuation_domain_spec.logical_root_participant = 0;

        RoutedExpertDomain domain;
        domain.name = "single-priority-domain";
        domain.scope = ExecutionDomainScope::RANK_LOCAL;
        domain.participants = {
            GlobalDeviceAddress::cpu(0),
            GlobalDeviceAddress::cpu(0),
        };
        domain.world_ranks = {0, 1};
        domain.owner_rank = 0;
        domain.routed_compute_policy =
            RoutedExpertComputePolicy::Apportioned;
        overlay.domains = {domain};
        overlay.routed_tiers = {RoutedExpertTier{
            .name = "only-priority",
            .domain = domain.name,
            .priority = 17,
        }};

        ClusterInventory cluster;
        cluster.world_size = 2;
        cluster.ranks.resize(2);
        for (int rank = 0; rank < 2; ++rank)
        {
            cluster.ranks[static_cast<std::size_t>(rank)].rank = rank;
            cluster.ranks[static_cast<std::size_t>(rank)].node_id = 5;
            cluster.ranks[static_cast<std::size_t>(rank)].hostname =
                "shared-node";
        }

        EXPECT_TRUE(
            MoEOverlayActivationChannelPlanner::requiresActivationChannels(
                overlay));
        const auto plan = MoEOverlayActivationChannelPlanner::plan({
            .placement_plan = &overlay,
            .cluster_inventory = &cluster,
            .row_capacity = 8u,
            .d_model = 16,
            .top_k = 2,
            .graph_family_count = 3u,
        });

        ASSERT_EQ(plan.channels.size(), 1u);
        const auto &channel = plan.channels.front();
        EXPECT_EQ(channel.tier_index, 0);
        EXPECT_EQ(channel.domain_ordinal, 0);
        EXPECT_EQ(channel.source_world_rank, 0);
        EXPECT_EQ(channel.target_world_rank, 1);
        EXPECT_EQ(channel.source_device, DeviceId::cpu());
        EXPECT_EQ(channel.targetParticipantIds(), (std::vector<int>{1}));
        ASSERT_EQ(channel.source_lanes.size(), 1u);
        ASSERT_EQ(channel.target_lanes.size(), 1u);
        EXPECT_EQ(channel.source_lanes.front().device, DeviceId::cpu());
        EXPECT_EQ(channel.target_lanes.front().device, DeviceId::cpu());
        const std::size_t kGrantBytes =
            plan.host_grant_bytes_per_lane;
        EXPECT_EQ(
            plan.stagingBytesFor(0, DeviceId::cpu()),
            channel.mapping_layout.sourceOwnedBytes() + kGrantBytes);
        EXPECT_EQ(
            plan.stagingBytesFor(1, DeviceId::cpu()),
            channel.mapping_layout.targetOwnedBytes() + kGrantBytes);
    }

    /**
     * @brief Keep a colocated lower-priority participant on the local graph.
     *
     * A NodeTP CPU tier naturally has one socket participant on the same MPI
     * rank as whichever GPU inventory binding selects as continuation. The
     * activation-channel planner must create only the remote-rank lane: a
     * same-rank self-channel is invalid and its compact arena is already part
     * of the rank-local graph memory plan.
     */
    TEST(MoEOverlayLocalCapacityPlanner,
         NodeLocalActivationPlanSkipsColocatedCrossTierParticipant)
    {
        MoERoutedExpertPlacementPlan overlay;
        overlay.enabled = true;
        overlay.topology = RoutedExpertPlacementTopology::TieredOverlay;
        overlay.continuation_domain = "priority-zero-domain";
        overlay.base_model_domain = "priority-zero-domain";
        overlay.shared_expert_domain = "priority-zero-domain";
        overlay.continuation_domain_spec.domain = "priority-zero-domain";
        overlay.continuation_domain_spec.logical_root_participant = 0;

        RoutedExpertDomain continuation;
        continuation.name = "priority-zero-domain";
        continuation.scope = ExecutionDomainScope::SINGLE;
        continuation.participants = {GlobalDeviceAddress::cuda(0)};
        continuation.world_ranks = {0};
        continuation.owner_rank = 0;

        RoutedExpertDomain colocated;
        colocated.name = "priority-seven-domain";
        colocated.scope = ExecutionDomainScope::SINGLE;
        colocated.participants = {GlobalDeviceAddress::cpu(0)};
        colocated.world_ranks = {0};
        colocated.owner_rank = 0;

        RoutedExpertDomain remote;
        remote.name = "priority-forty-one-domain";
        remote.scope = ExecutionDomainScope::SINGLE;
        remote.participants = {GlobalDeviceAddress::rocm(0)};
        remote.world_ranks = {1};
        remote.owner_rank = 1;

        overlay.domains = {continuation, colocated, remote};
        overlay.routed_tiers = {
            RoutedExpertTier{
                .name = "priority-zero",
                .domain = continuation.name,
                .priority = 0,
            },
            RoutedExpertTier{
                .name = "priority-seven",
                .domain = colocated.name,
                .priority = 7,
            },
            RoutedExpertTier{
                .name = "priority-forty-one",
                .domain = remote.name,
                .priority = 41,
                .fallback = true,
            },
        };

        ClusterInventory cluster;
        cluster.world_size = 2;
        cluster.ranks.resize(2);
        for (int rank = 0; rank < 2; ++rank)
        {
            cluster.ranks[static_cast<std::size_t>(rank)].rank = rank;
            cluster.ranks[static_cast<std::size_t>(rank)].node_id = 3;
            cluster.ranks[static_cast<std::size_t>(rank)].hostname =
                "shared-node";
        }

        constexpr std::size_t kRows = 4;
        constexpr int kDModel = 8;
        constexpr int kTopK = 2;
        constexpr std::size_t kFamilies = 2;
        constexpr std::size_t kLaneBytes =
            kRows * static_cast<std::size_t>(kDModel) * sizeof(float) *
            kFamilies;
        constexpr std::size_t kCanonicalRouteBytes =
            kRows * static_cast<std::size_t>(kTopK) *
            static_cast<std::size_t>(kDModel) * sizeof(float);
        const auto plan = MoEOverlayActivationChannelPlanner::plan({
            .placement_plan = &overlay,
            .cluster_inventory = &cluster,
            .row_capacity = kRows,
            .d_model = kDModel,
            .top_k = kTopK,
            .graph_family_count = kFamilies,
        });
        const std::size_t kGrantBytes =
            plan.device_grant_bytes_per_lane;

        ASSERT_EQ(plan.channels.size(), 1u);
        EXPECT_EQ(plan.channels.front().source_world_rank, 0);
        EXPECT_EQ(plan.channels.front().target_world_rank, 1);
        EXPECT_EQ(
            plan.channels.front().targetParticipantIds(),
            (std::vector<int>{2}));
        EXPECT_EQ(
            plan.stagingBytesFor(0, DeviceId::cuda(0)),
            kLaneBytes + kGrantBytes);
        EXPECT_EQ(
            plan.stagingBytesFor(0, DeviceId::cpu()),
            plan.channels.front().mapping_layout.sourceOwnedBytes() +
                plan.channels.front().source_lanes.size() * plan.host_grant_bytes_per_lane);
        EXPECT_EQ(
            plan.stagingBytesFor(1, DeviceId::rocm(0)),
            kLaneBytes + kGrantBytes + kCanonicalRouteBytes);
        EXPECT_EQ(
            plan.stagingBytesFor(1, DeviceId::cpu()),
            plan.channels.front().mapping_layout.targetOwnedBytes() +
                plan.channels.front().target_lanes.size() * plan.host_grant_bytes_per_lane);
    }

    TEST(MoEOverlayLocalCapacityPlanner,
         ContinuationShardsPreserveLocalTensorParallelIdentity)
    {
        RankExecutionPlan rank_plan;
        rank_plan.first_layer = 3;
        rank_plan.last_layer = 11;
        rank_plan.primary_device = GlobalDeviceAddress::cuda(0);
        rank_plan.local_tp_devices = {
            GlobalDeviceAddress::cuda(0),
            GlobalDeviceAddress::cuda(1),
        };

        const auto shards =
            MoEOverlayLocalCapacityPlanner::continuationShards(
                rank_plan,
                OverlayRankExecutionKind::ContinuationAuthority);
        ASSERT_EQ(shards.size(), 2u);
        EXPECT_EQ(shards[0].device, DeviceId::cuda(0));
        EXPECT_EQ(shards[0].shard_index, 0);
        EXPECT_EQ(shards[0].total_shards, 2);
        EXPECT_EQ(shards[0].first_layer, 3);
        EXPECT_EQ(shards[0].last_layer, 11);
        EXPECT_EQ(shards[1].device, DeviceId::cuda(1));
        EXPECT_EQ(shards[1].shard_index, 1);
        EXPECT_EQ(shards[1].total_shards, 2);
        EXPECT_TRUE(
            MoEOverlayLocalCapacityPlanner::continuationShards(
                rank_plan,
                OverlayRankExecutionKind::ExpertOnlyFollower)
                .empty());
    }

// Requires a compiled CUDA/ROCm backend family: its subject prices or
// constructs GPU-native objects that do not exist in a CPU-only build.
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
    /**
     * @brief Reproduce the replicated-dense preflight/runtime byte mismatch.
     *
     * ExpertOverlay keeps a rank-local collective context even when the dense
     * graph is replicated, because apportioned routed experts still exchange
     * route payloads. That collective membership must not make the physical
     * memory BOM price each complete dense weight set as a TP shard. Exercise
     * CUDA and ROCm metadata identically; no accelerator is initialized.
     */
    TEST(MoEOverlayLocalCapacityPlanner,
         ReplicatedDenseContinuationPricesFullPrimaryWeightsOnEveryLocalParticipant)
    {
        auto profile = smallModelProfile();
        const auto addF32 = [&](std::string name,
                                std::size_t elements,
                                std::size_t K,
                                int layer)
        {
            TensorSizeInfo tensor;
            tensor.name = std::move(name);
            tensor.elements = elements;
            tensor.K = K;
            tensor.quant_type = "F32";
            tensor.native_bytes = elements * sizeof(float);
            tensor.layer_index = layer;
            profile.total_native_bytes += tensor.native_bytes;
            profile.tensors.push_back(std::move(tensor));
        };
        addF32(
            "token_embd.weight",
            static_cast<std::size_t>(profile.vocab_size) * profile.d_model,
            profile.d_model,
            -1);
        addF32(
            "output.weight",
            static_cast<std::size_t>(profile.vocab_size) * profile.d_model,
            profile.d_model,
            -1);
        for (int layer = 0; layer < profile.n_layers; ++layer)
        {
            const std::string prefix = "blk." + std::to_string(layer);
            addF32(
                prefix + ".attn_q.weight",
                static_cast<std::size_t>(profile.d_model) * profile.d_model,
                profile.d_model,
                layer);
            addF32(
                prefix + ".ffn_gate_shexp.weight",
                static_cast<std::size_t>(profile.d_ff) * profile.d_model,
                profile.d_model,
                layer);
        }
        addRoutedExpertMetadata(profile);

        constexpr std::size_t kBudget =
            8ULL * 1024ULL * 1024ULL * 1024ULL;
        for (const DeviceType backend :
             {DeviceType::CUDA, DeviceType::ROCm})
        {
            SCOPED_TRACE(
                backend == DeviceType::CUDA ? "CUDA" : "ROCm");
            const auto address = [backend](int ordinal)
            {
                return backend == DeviceType::CUDA
                           ? GlobalDeviceAddress::cuda(ordinal)
                           : GlobalDeviceAddress::rocm(ordinal);
            };
            const auto device = [backend](int ordinal)
            {
                return backend == DeviceType::CUDA
                           ? DeviceId::cuda(ordinal)
                           : DeviceId::rocm(ordinal);
            };

            RankExecutionPlan rank_plan;
            rank_plan.rank = 0;
            rank_plan.first_layer = 0;
            rank_plan.last_layer = profile.n_layers - 1;
            rank_plan.primary_device = address(0);
            rank_plan.local_tp_devices = {address(0), address(1)};
            rank_plan.local_tp_backend =
                backend == DeviceType::CUDA
                    ? CollectiveBackendType::NCCL
                    : CollectiveBackendType::RCCL;
            rank_plan.runtime.batch_size = 1;
            rank_plan.runtime.max_seq_len = profile.max_seq_len;
            rank_plan.runtime.kv_cache_precision = KVCachePrecision::FP16;
            rank_plan.runtime.prefix_cache.enabled = false;

            RankInventory inventory;
            inventory.rank = 0;
            inventory.cpu_memory_bytes = kBudget;
            inventory.cpu.memory_bytes = kBudget;
            inventory.cpu.free_memory_bytes = kBudget;
            for (int ordinal = 0; ordinal < 2; ++ordinal)
            {
                inventory.gpus.push_back(DeviceInfo{
                    .type = backend,
                    .local_device_id = ordinal,
                    .memory_bytes = kBudget,
                    .free_memory_bytes = kBudget,
                    .compute_units = 60,
                });
            }

            MoERoutedExpertPlacementPlan overlay;
            overlay.enabled = true;
            overlay.topology =
                RoutedExpertPlacementTopology::TieredOverlay;
            overlay.continuation_domain = "continuation";
            overlay.base_model_domain = "continuation";
            overlay.shared_expert_domain = "continuation";
            overlay.continuation_domain_spec.domain = "continuation";
            overlay.continuation_domain_spec.setDensePolicy(
                DenseParallelPolicy::Replicated);
            RoutedExpertDomain domain;
            domain.name = "continuation";
            domain.scope = ExecutionDomainScope::RANK_LOCAL;
            domain.participants = {address(0), address(1)};
            domain.world_ranks = {0, 0};
            domain.owner_rank = 0;
            domain.backend = rank_plan.local_tp_backend;
            domain.routed_compute_policy =
                RoutedExpertComputePolicy::Apportioned;
            overlay.domains = {domain};
            overlay.routed_tiers = {RoutedExpertTier{
                .name = "priority-zero",
                .domain = domain.name,
                .priority = 0,
                .fallback = true,
            }};

            overlay.authority_execution=resolveMoEOverlayAuthorityExecutionKind(overlay);
            const auto result = test::planWithRecordedHostServices({
                .model_profile = &profile,
                .rank_plan = &rank_plan,
                .overlay_plan = &overlay,
                .rank_inventory = &inventory,
                .rank_execution_kind =
                    OverlayRankExecutionKind::ContinuationAuthority,
                .resident_graph_rows = 8,
                .gpu_weight_load = testGPUWeightLoadCapacityInput(),
                .graph_family = testGraphFamily(profile),
            });

            ASSERT_EQ(result.device_inputs.size(), 2u);
            ASSERT_EQ(result.fixed_memory_plan.devices.size(), 3u)
                << "the shared host upload authority is an independent BOM";
            const std::vector<int> no_routed_experts(
                static_cast<std::size_t>(profile.n_layers), 0);
            for (std::size_t participant = 0;
                 participant < result.device_inputs.size();
                 ++participant)
            {
                const auto &input = result.device_inputs[participant];
                EXPECT_EQ(input.mtp_routed_expert_weight_authority,
                    MTPRoutedExpertWeightAuthority::ExpertOverlay)
                    << "The capacity input must preserve the frozen overlay's sole expert authority";
                EXPECT_EQ(input.device, device(static_cast<int>(participant)));
                EXPECT_EQ(input.shard_index, 0);
                EXPECT_EQ(input.total_shards, 1);
                EXPECT_FALSE(input.tensor_parallel_assignment.has_value());
                ASSERT_TRUE(input.local_tp_backend.has_value());
                EXPECT_EQ(*input.local_tp_backend, rank_plan.local_tp_backend);
                EXPECT_EQ(input.local_kv_heads, 0);

                const auto expected_full = WeightMemoryEstimator::estimate(
                    profile,
                    input.device,
                    /*shard_index=*/0,
                    /*total_shards=*/1,
                    input.first_layer,
                    input.last_layer,
                    DeviceWeightResidency::
                        continuationWithSelectedRoutedExperts(
                            profile.expert_count,
                            no_routed_experts));
                const auto stale_shard = WeightMemoryEstimator::estimate(
                    profile,
                    input.device,
                    static_cast<int>(participant),
                    /*total_shards=*/2,
                    input.first_layer,
                    input.last_layer,
                    DeviceWeightResidency::
                        continuationWithSelectedRoutedExperts(
                            profile.expert_count,
                            no_routed_experts));
                EXPECT_GT(expected_full.device_bytes, stale_shard.device_bytes);
                const auto planned = std::find_if(
                    result.fixed_memory_plan.devices.begin(),
                    result.fixed_memory_plan.devices.end(),
                    [&](const DeviceMemoryPlan &entry)
                    {
                        return entry.device() == input.device;
                    });
                ASSERT_NE(planned, result.fixed_memory_plan.devices.end());
                EXPECT_EQ(
                    planned->weight_bytes(),
                    expected_full.device_bytes);
            }
        }
    }
#endif // defined(HAVE_CUDA) || defined(HAVE_ROCM)

    /**
     * @test Setup probes must not interpret source matrices owned by another stage.
     *
     * A singleton CPU stage has no movable expert destination even under Dynamic
     * maintenance. Its exact BOM therefore excludes the host routing-evidence
     * mirror; supplying one must fail before any admission transaction.
     */
    TEST(MoEOverlayLocalCapacityPlanner, PipelineCPUSetupUsesOwnedSourceIntervalAllFormats)
    {
        std::vector<std::string> formats{"F16", "BF16", "F32"};
        for (const auto &format : native_quantised_formats::kAllSourceFormats)
            formats.emplace_back(format.quant_type);
        for (const auto &format : formats)
        {
            SCOPED_TRACE(format);
            auto profile = smallModelProfile();
            profile.n_layers = 3;
            profile.d_model = profile.expert_feed_forward_length = 256;
            profile.head_dim = 64;
            addRoutedExpertMetadata(profile);
            for (auto &tensor : profile.tensors) tensor.quant_type = format;

            RankExecutionPlan rank;
            rank.rank = 0;
            rank.first_layer = rank.last_layer = 1;
            rank.has_embedding = rank.has_lm_head = false;
            rank.primary_device = GlobalDeviceAddress::cpu();
            rank.runtime.max_seq_len = 32;
            rank.runtime.moe_rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
            rank.runtime.prefix_cache.enabled = false;
            RankInventory inventory;
            inventory.rank = 0;
            inventory.cpu_cores = inventory.cpu_worker_threads = 8;
            inventory.cpu_execution = test::kSyntheticCPUExecutionGeometry;
            inventory.cpu.memory_bytes = inventory.cpu.free_memory_bytes = inventory.cpu_memory_bytes = 4ULL << 30;
            MoERoutedExpertPlacementPlan overlay;
            overlay.enabled = true;
            overlay.topology = RoutedExpertPlacementTopology::SingleDomain;
            overlay.authority_execution = MoEOverlayAuthorityExecutionKind::HostResident;
            overlay.first_model_layer = 1;
            overlay.continuation_domain = overlay.base_model_domain = overlay.shared_expert_domain = "child";
            overlay.domains = {boundDomain("child", 0, GlobalDeviceAddress::cpu())};
            overlay.routed_tiers = {{.name = "owned", .domain = "child", .priority = 0, .fallback = true}};
            auto family = testGraphFamily(profile);
            family.first_model_layer = 1;
            family.main_layer_count = 1;
            MoEOverlayLocalCapacityPlannerInput input{
                .model_profile = &profile, .rank_plan = &rank, .overlay_plan = &overlay,
                .rank_inventory = &inventory, .rank_execution_kind = OverlayRankExecutionKind::ContinuationAuthority,
                .resident_graph_rows = 8,
                .graph_family = family};
            const auto complete = test::planWithRecordedHostServices(input);
            EXPECT_FALSE(complete.host_demand_memory.has_value());
            // Deliberately unreadable neighboring source descriptors prove the
            // child never interprets them. Keep their global directory entries
            // and geometry; truncating the parent profile would hide the bug.
            for (auto &tensor : profile.tensors)
                if (tensor.layer_index != 1) tensor.quant_type = "FOREIGN_STAGE_DESCRIPTOR";
            std::optional<MoEOverlayLocalCapacityPlannerResult> isolated;
            ASSERT_NO_THROW(isolated.emplace(test::planWithRecordedHostServices(input)));
            EXPECT_FALSE(isolated->host_demand_memory.has_value());
            ASSERT_EQ(complete.physical_budgets.size(), isolated->physical_budgets.size());
            for (size_t index = 0; index < complete.physical_budgets.size(); ++index)
                EXPECT_EQ(complete.physical_budgets[index].fixedBytes(), isolated->physical_budgets[index].fixedBytes());

            input.graph_family = {};
            EXPECT_THROW((void)test::planWithRecordedHostServices(input), std::invalid_argument);
            input.graph_family = family;
            input.graph_family.first_model_layer = 0;
            EXPECT_THROW((void)test::planWithRecordedHostServices(input), std::invalid_argument);
            input.graph_family = family;
            input.graph_family.mtp_source_layers = {3};
            EXPECT_THROW((void)test::planWithRecordedHostServices(input), std::invalid_argument);
            input.graph_family = family;
            rank.last_layer = 2;
            EXPECT_THROW((void)test::planWithRecordedHostServices(input), std::invalid_argument);
            rank.last_layer = 1;
            // Even an exact one-layer mirror is forbidden for a singleton;
            // geometry correctness does not authorize unnecessary storage.
            input.host_demand_memory.emplace(MoEOverlayHostDemandGeometry{
                .num_layers = 1, .num_experts = profile.expert_count, .top_k = profile.expert_used_count,
                .initial_window_rows = rank.runtime.moe_rebalance.window_size,
                .maximum_window_rows = rank.runtime.moe_rebalance.max_window_size,
                .maximum_invocation_rows = 8});
            EXPECT_THROW((void)test::planWithRecordedHostServices(input), std::invalid_argument);
            input.host_demand_memory.emplace(MoEOverlayHostDemandGeometry{
                .num_layers = 3, .num_experts = profile.expert_count, .top_k = profile.expert_used_count,
                .initial_window_rows = rank.runtime.moe_rebalance.window_size,
                .maximum_window_rows = rank.runtime.moe_rebalance.max_window_size,
                .maximum_invocation_rows = 8});
            EXPECT_THROW((void)test::planWithRecordedHostServices(input), std::invalid_argument);
        }
    }

    /** @test Probe geometry preserves original stacked shapes in one serial scratch envelope. */
    TEST(MoEOverlayLocalCapacityPlanner, PreparedGPUServiceOriginalGeometryAndSerialEnvelope)
    {
        for (const auto format : {"Q8_0", "Q4_K", "F16", "BF16", "F32"})
        for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
        {
            SCOPED_TRACE(format);
            SCOPED_TRACE(device.toString());
            auto profile = smallModelProfile();
            profile.d_model = profile.expert_feed_forward_length = 256;
            addRoutedExpertMetadata(profile);
            for (auto& tensor : profile.tensors) tensor.quant_type = format;
            const WorkspaceMemoryGeometry geometry{
                .device = device, .device_compute_units = device.is_cuda() ? 82 : 60,
                .resident_graph_rows = 8, .first_layer = 0, .last_layer = 1,
                .apportioned_routed_experts = true};
            const auto original = WorkspaceMemoryEstimator::estimatePreparedExpertService(profile, geometry);
            EXPECT_GT(original, 0u);
            auto doubled_bank = profile;
            doubled_bank.expert_count *= 2;
            for (auto& tensor : doubled_bank.tensors) tensor.elements *= 2;
            EXPECT_EQ(WorkspaceMemoryEstimator::estimatePreparedExpertService(doubled_bank, geometry), original);
            auto incomplete = profile;
            incomplete.tensors.front().elements += 1;
            EXPECT_THROW((void)WorkspaceMemoryEstimator::estimatePreparedExpertService(incomplete, geometry),
                std::invalid_argument);
            const auto allocation = MoEOverlayCPUServiceMeasurement::gpuAllocationBytes(
                {.d_model = profile.d_model, .intermediate = profile.expert_feed_forward_length}, original);
            EXPECT_GT(allocation.host_bytes, 0u);
            EXPECT_GT(allocation.device_bytes, original);
        }

    }

// Requires a compiled CUDA/ROCm backend family: its subject prices or
// constructs GPU-native objects that do not exist in a CPU-only build.
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
    TEST(MoEOverlayLocalCapacityPlanner,
         GroupsContinuationAndEndpointFixedBytesByBoundPhysicalResource)
    {
        auto profile = smallModelProfile();
        addRoutedExpertMetadata(profile);

        RankExecutionPlan rank_plan;
        rank_plan.rank = 5;
        rank_plan.first_layer = 0;
        rank_plan.last_layer = 1;
        rank_plan.primary_device = GlobalDeviceAddress::cuda(0);
        rank_plan.runtime.batch_size = 1;
        rank_plan.runtime.max_seq_len = 32;
        rank_plan.runtime.kv_cache_precision = KVCachePrecision::FP16;
        rank_plan.runtime.prefix_cache.enabled = false;

        RankInventory inventory;
        inventory.rank = 5;
        inventory.cpu_cores = 8;
        inventory.cpu_worker_threads = 8;
        // Generic hardware units must not replace the rank's actual workshare.
        inventory.cpu.compute_units = 64;
        inventory.cpu_execution = test::kSyntheticCPUExecutionGeometry;
        inventory.cpu_memory_bytes = 1024u * 1024u * 1024u;
        inventory.cpu.memory_bytes = 1024u * 1024u * 1024u;
        inventory.cpu.free_memory_bytes = 640u * 1024u * 1024u;
        inventory.gpus = {
            DeviceInfo{
                .type = DeviceType::CUDA,
                .local_device_id = 0,
                .memory_bytes = 2u * 1024u * 1024u * 1024u,
                .free_memory_bytes = 1536u * 1024u * 1024u,
                .compute_units = 82,
            },
        };

        inventory.gpus.front().uuid = "recorded-capacity-host-5-cuda-0";

        MoERoutedExpertPlacementPlan overlay;
        overlay.enabled = true;
        overlay.topology = RoutedExpertPlacementTopology::TieredOverlay;
        overlay.continuation_domain = "domain-one";
        overlay.base_model_domain = "domain-one";
        overlay.shared_expert_domain = "domain-one";
        overlay.domains = {
            boundDomain(
                "domain-one", 5, GlobalDeviceAddress::cuda(0)),
            boundDomain(
                "domain-two", 5, GlobalDeviceAddress::cpu(0)),
        };
        overlay.routed_tiers = {
            RoutedExpertTier{
                .name = "shape",
                .domain = "domain-one",
                .priority = -1,
            },
            RoutedExpertTier{
                .name = "colour",
                .domain = "domain-two",
                .priority = 15,
                .fallback = true,
            },
        };

        // Keep discovery rank five explicit: unused ranks are independent
        // metadata hosts, while both tested consumers live on the original rank.
        ClusterInventory cluster;
        cluster.world_size = 6;
        cluster.ranks.resize(6);
        for (int rank = 0; rank < cluster.world_size; ++rank) {
            auto& observed = cluster.ranks[rank];
            observed.rank = rank;
            observed.node_id = rank;
            observed.hostname = "capacity-host-" + std::to_string(rank);
        }
        cluster.ranks[5] = inventory;
        cluster.ranks[5].node_id = 5;
        cluster.ranks[5].hostname = "capacity-host-5";
        cluster.buildNodeAggregations();

        const auto original_manifest=sourceManifest(profile);
        const auto gpu_weight_load = testGPUWeightLoadCapacityInput();
        rank_plan.runtime.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
        MoEOverlayLocalCapacityPlannerInput capacity_input{
            .model_profile = &profile,
            .rank_plan = &rank_plan,
            .overlay_plan = &overlay,
            .rank_inventory = &inventory,
            .cluster_inventory = &cluster,
            .rank_execution_kind =
                OverlayRankExecutionKind::ContinuationAuthority,
            .require_host_memory_authority = true,
            .max_gpu_memory_bytes = 1024u * 1024u * 1024u,
            .max_cpu_memory_bytes = 512u * 1024u * 1024u,
            .resident_graph_rows = 8,
            .generation_domain = DeviceGenerationExecutionDomain::HostedBoundary,
            .gpu_weight_load = gpu_weight_load,
            .graph_family = testGraphFamily(profile),
            .original_expert_manifest = original_manifest,
            .native_source_placement = CPUStoragePlacement::local(),
        };
        const auto result = test::planWithRecordedHostServices(capacity_input);
        rank_plan.runtime.moe_rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
        overlay.authority_execution = MoEOverlayAuthorityExecutionKind::HostResident;
        capacity_input.host_demand_memory.emplace(MoEOverlayHostDemandGeometry{
            .num_layers = profile.n_layers, .num_experts = profile.expert_count,
            .top_k = profile.expert_used_count,
            .initial_window_rows = rank_plan.runtime.moe_rebalance.window_size,
            .maximum_window_rows = rank_plan.runtime.moe_rebalance.max_window_size,
            .maximum_invocation_rows = 8});
        // Conservative General host commitments are real setup resources;
        // enlarge this metadata observation explicitly rather than inventing a
        // tiny graph allowance for the original planner.
        inventory.cpu_memory_bytes = inventory.cpu.memory_bytes = 64ULL * 1024 * 1024 * 1024;
        inventory.cpu.free_memory_bytes = 32ULL * 1024 * 1024 * 1024;
        cluster.ranks[5] = inventory;
        capacity_input.max_cpu_memory_bytes = 32ULL * 1024 * 1024 * 1024;
        const auto dynamic = test::planWithRecordedHostServices(capacity_input);
        ASSERT_TRUE(dynamic.host_demand_memory);
        EXPECT_FALSE(result.host_demand_memory);

        // Regression: the CUDA continuation and dynamic transfer streams
        // consume the same GB10 host-backed allocator. A Dedicated stream
        // quote must fail the physical merge, even if its local cap matches.
        auto &observed_gpu = inventory.gpus.front();
        observed_gpu.memory_backing = PhysicalMemoryBacking::RankHostPool;
        cluster.ranks[5].gpus.front().memory_backing = observed_gpu.memory_backing;
        const auto unified = test::planWithRecordedHostServices(capacity_input);
        const auto &unified_plan = unified.physical_memory_admission->plan();
        const auto *unified_gpu = unified_plan.find({5, DeviceId::cuda(0)});
        ASSERT_NE(unified_gpu, nullptr);
        ASSERT_TRUE(unified.physical_gpu_lane_demand);
        EXPECT_TRUE(unified_gpu->resource().sharesRankHostPool());
        EXPECT_EQ(unified_gpu->resource().admission_available_bytes,
                  *capacity_input.max_gpu_memory_bytes);
        EXPECT_EQ(unified_gpu->resource().pool_available_bytes,
                  observed_gpu.free_memory_bytes);
        EXPECT_GT(unified_gpu->bytes(PhysicalMemoryOwner::NativeAuxiliaryStream), 0u);
        observed_gpu.memory_backing = PhysicalMemoryBacking::Dedicated;
        cluster.ranks[5].gpus.front().memory_backing = observed_gpu.memory_backing;
        EXPECT_EQ(dynamic.host_demand_memory->capacity().max_transaction_rows, 8u);
        EXPECT_EQ(dynamic.host_demand_memory->allocationBytes(),
            capacity_input.host_demand_memory->allocationBytes());
        rank_plan.runtime.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
        const auto cpu_identity = PhysicalMemoryAllocatorIdentity{5, DeviceId::cpu()};
        const auto *static_bom = result.physical_memory_admission->plan().find(cpu_identity);
        const auto *dynamic_bom = dynamic.physical_memory_admission->plan().find(cpu_identity);
        ASSERT_NE(static_bom, nullptr);
        ASSERT_NE(dynamic_bom, nullptr);
        auto probe_profile = profile;
        probe_profile.expert_used_count = 1;
        WorkspaceMemoryGeometry probe_geometry;
        probe_geometry.device = DeviceId::cpu();
        probe_geometry.device_compute_units = inventory.cpu_cores;
        probe_geometry.cpu_execution = inventory.cpu_execution;
        probe_geometry.resident_graph_rows = MoEOverlayCPUServiceMeasurement::kMaximumRows;
        probe_geometry.first_layer = 0;
        probe_geometry.last_layer = profile.n_layers - 1;
        EXPECT_EQ(dynamic_bom->bytes(PhysicalMemoryOwner::ExecutionWorkspace) -
                      static_bom->bytes(PhysicalMemoryOwner::ExecutionWorkspace),
                  MoEOverlayCPUServiceMeasurement::allocationBytes({
                      .d_model = profile.d_model,
                      .intermediate = profile.expert_feed_forward_length},
                      WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(probe_profile, probe_geometry)) +
                      capacity_input.host_demand_memory->allocationBytes());
        const auto graph_bom = RetainedParticipantGraphExecutable::calibrationBOM(
            dynamic_bom->resource(),
            dynamic.physical_memory_admission->plan().find({5, DeviceId::cuda(0)})->resource(),
            test::NativeGraphObjectGeometryRecordedAccess::uniform()); // Same recorded owner evidence as the planner.
        EXPECT_EQ(dynamic_bom->bytes(PhysicalMemoryOwner::NativePreparationGraphExecutable) -
                      static_bom->bytes(PhysicalMemoryOwner::NativePreparationGraphExecutable),
                  graph_bom.find(cpu_identity)->bytes(PhysicalMemoryOwner::NativePreparationGraphExecutable));
        // Missing evidence is an admission defect; an all-GPU authority or
        // Static policy must not silently acquire a host routing mirror either.
        EXPECT_THROW((void)test::planWithRecordedHostServices(capacity_input), std::invalid_argument);
        rank_plan.runtime.moe_rebalance.mode = MoERebalanceRuntimeMode::Dynamic;
        overlay.authority_execution = MoEOverlayAuthorityExecutionKind::DeviceResident;
        EXPECT_THROW((void)test::planWithRecordedHostServices(capacity_input), std::invalid_argument);
        overlay.authority_execution = MoEOverlayAuthorityExecutionKind::HostResident;
        capacity_input.host_demand_memory.reset();
        EXPECT_THROW((void)test::planWithRecordedHostServices(capacity_input), std::invalid_argument);
        ASSERT_EQ(result.fixed_memory_plan.devices.size(), 2u);
        ASSERT_EQ(result.physical_budgets.size(), 2u);

        const auto budgetFor = [&](DeviceId device)
            -> const MoEOverlayBoundPhysicalMemoryBudget *
        {
            const auto found = std::find_if(
                result.physical_budgets.begin(),
                result.physical_budgets.end(),
                [&](const auto &budget)
                { return budget.device() == device; });
            return found == result.physical_budgets.end()
                       ? nullptr
                       : &*found;
        };
        const auto *cpu = budgetFor(DeviceId::cpu());
        const auto *cuda = budgetFor(DeviceId::cuda(0));
        ASSERT_NE(cpu, nullptr);
        ASSERT_NE(cuda, nullptr);
        EXPECT_EQ(cpu->worldRank(), 5);
        EXPECT_EQ(cuda->worldRank(), 5);
        EXPECT_EQ(cpu->usableBudgetBytes(), 512u * 1024u * 1024u);
        EXPECT_EQ(cuda->usableBudgetBytes(), 1024u * 1024u * 1024u);
        const auto expected_load_geometry =
            resolveGPUWeightLoadMemoryGeometry(
            gpu_weight_load.maximum_source_bytes,
            gpu_weight_load.policy);
        EXPECT_EQ(
            cuda->stagingBytes(),
            expected_load_geometry.staging_bytes);
        // The immutable admission owns both separately rounded packet roots
        // and the exact grouped workspace. Invocation scratch stays separate.
        const auto cpu_config = std::find_if(result.device_inputs.begin(),result.device_inputs.end(),
            [](const DevicePlanConfig &config) { return config.device.is_cpu(); });
        ASSERT_NE(cpu_config,result.device_inputs.end());
        ASSERT_TRUE(cpu_config->cpu_serial_expert_storage);
        const auto &serial=*cpu_config->cpu_serial_expert_storage;
        size_t grouped_bytes=0;
        for(const auto controller:serial.controller_devices)
            grouped_bytes+=serial.envelope->forController(controller)->workspaceBytes();
        grouped_bytes*=serial.participant_ids.size();
        auto invocation_workspace = cpuSwiGLUWorkspaceRequirements(
            capacity_input.resident_graph_rows * profile.expert_used_count,
            profile.expert_feed_forward_length);
        invocation_workspace.merge(cpuProjectionQ8WorkspaceRequirements(
            capacity_input.resident_graph_rows * profile.expert_used_count,
            std::max(profile.d_model, profile.expert_feed_forward_length)));
        for (const auto [n, k] : {std::pair{profile.d_model, profile.expert_feed_forward_length},
                                 std::pair{profile.expert_feed_forward_length, profile.d_model}})
            invocation_workspace.merge(CPUProjectionWorkspaceContract::sourceNative("Q8_0", {
                .rows = capacity_input.resident_graph_rows * profile.expert_used_count,
                .n = n, .k = k, .workers = inventory.cpu_cores, .execution = inventory.cpu_execution,
                .numerical_policy = CPUProjectionNumericalPolicy::GPUAlignedExpert}));
        // The hosted GPU parent also owns one persistent executor worker on the
        // same CPU0 resource. Its original typed declaration supplies both
        // exact storage and retained runtime costs, independently of FFN scratch.
        const RetainedHostServiceInstance ticket_owner{
            5, DeviceId::cuda(0), RetainedHostServiceRole::ExecutorParentTicket};
        ASSERT_TRUE(cpu_config->retained_host_services);
        EXPECT_EQ(cpu_config->retained_host_services->instances(),
                  std::vector<RetainedHostServiceInstance>{ticket_owner});
        const auto ticket_plan = cpu_config->retained_host_services->bom(
            ticket_owner, static_bom->resource());
        const auto *ticket_bom = ticket_plan.find(cpu_identity);
        ASSERT_NE(ticket_bom, nullptr);
        EXPECT_EQ(cpu->fixedBytes(), serial.physicalBytes() + grouped_bytes +
            invocation_workspace.total_bytes_with_alignment()*cpu_config->concurrent_workspace_owners +
            ticket_bom->bytes(PhysicalMemoryOwner::RetainedHostServiceStorage) +
            ticket_bom->bytes(PhysicalMemoryOwner::RetainedHostServiceRuntime));
        EXPECT_GT(cuda->fixedBytes(), 0u);
        EXPECT_EQ(
            cuda->resourceId(),
            MoEOverlayLocalCapacityPlanner::physicalResourceId(
                5, DeviceId::cuda(0)));
        for (const auto &device_plan : result.fixed_memory_plan.devices)
            EXPECT_EQ(device_plan.activation_seq_len(), 8);

        // Exhausted hardware is a rejected capacity candidate, not missing
        // hardware. Explicit caps cannot conceal impossible raw observations.
        rank_plan.runtime.moe_rebalance.mode = MoERebalanceRuntimeMode::Off;
        for (const bool cpu_resource : {true, false})
        {
            auto &observed = cpu_resource ? inventory.cpu : inventory.gpus.front();
            const auto original = observed.free_memory_bytes;
            observed.free_memory_bytes = 0;
            EXPECT_THROW((void)test::planWithRecordedHostServices(capacity_input), PhysicalMemoryCapacityExhausted);
            observed.free_memory_bytes = observed.memory_bytes + 1;
            try
            {
                (void)test::planWithRecordedHostServices(capacity_input);
                FAIL() << "An impossible observation was admitted";
            }
            catch (const PhysicalMemoryCapacityExhausted &)
            {
                FAIL() << "Malformed inventory cannot advance candidate search";
            }
            catch (const std::invalid_argument &) {}
            observed.free_memory_bytes = original;
        }


    }
#endif // defined(HAVE_CUDA) || defined(HAVE_ROCM)

    TEST(MoEOverlayLocalCapacityPlanner,
         ColocatedCpuWorkspaceCountsEveryConcurrentGpuGraphOwner)
    {
        auto profile = smallModelProfile();
        addRoutedExpertMetadata(profile);
        constexpr std::size_t kBudget = 8ULL * 1024ULL * 1024ULL * 1024ULL;

        for (const DeviceType backend :
             {DeviceType::CUDA, DeviceType::ROCm})
        {
            SCOPED_TRACE(backend == DeviceType::CUDA ? "CUDA" : "ROCm");
            const auto address = [backend](int ordinal)
            {
                return backend == DeviceType::CUDA
                    ? GlobalDeviceAddress::cuda(ordinal)
                    : GlobalDeviceAddress::rocm(ordinal);
            };
            RankExecutionPlan rank_plan;
            rank_plan.rank = 0;
            rank_plan.first_layer = 0;
            rank_plan.last_layer = profile.n_layers - 1;
            rank_plan.primary_device = address(0);
            rank_plan.local_tp_devices = {address(0), address(1)};
            rank_plan.local_tp_backend = backend == DeviceType::CUDA
                ? CollectiveBackendType::NCCL
                : CollectiveBackendType::RCCL;
            rank_plan.runtime.batch_size = 1;
            rank_plan.runtime.max_seq_len = profile.max_seq_len;
            rank_plan.runtime.kv_cache_precision = KVCachePrecision::FP16;
            rank_plan.runtime.prefix_cache.enabled = false;
            rank_plan.runtime.moe_rebalance.mode =
                MoERebalanceRuntimeMode::Off;

            RankInventory inventory;
            inventory.rank = 0;
            inventory.cpu_cores = 8;
            inventory.cpu_worker_threads = 8;
            inventory.cpu_execution = test::kSyntheticCPUExecutionGeometry;
            inventory.cpu_memory_bytes = kBudget;
            inventory.cpu.memory_bytes = kBudget;
            inventory.cpu.free_memory_bytes = kBudget;
            for (int ordinal = 0; ordinal < 2; ++ordinal)
                inventory.gpus.push_back(DeviceInfo{
                    .type = backend,
                    .local_device_id = ordinal,
                    .memory_bytes = kBudget,
                    .free_memory_bytes = kBudget,
                    .compute_units = 60,
                });

            MoERoutedExpertPlacementPlan overlay;
            overlay.enabled = true;
            overlay.topology = RoutedExpertPlacementTopology::TieredOverlay;
            overlay.continuation_domain = "accelerators";
            overlay.base_model_domain = "accelerators";
            overlay.shared_expert_domain = "accelerators";
            overlay.continuation_domain_spec.domain = "accelerators";
            overlay.continuation_domain_spec.setDensePolicy(
                DenseParallelPolicy::Replicated);
            auto gpu_domain = boundDomain("accelerators", 0, address(0));
            gpu_domain.scope = ExecutionDomainScope::RANK_LOCAL;
            gpu_domain.participants.push_back(address(1));
            gpu_domain.world_ranks.push_back(0);
            gpu_domain.backend = rank_plan.local_tp_backend;
            overlay.domains = {
                std::move(gpu_domain),
                boundDomain("cpu-experts", 0, GlobalDeviceAddress::cpu(0)),
            };
            overlay.routed_tiers = {
                RoutedExpertTier{.name = "first", .domain = "accelerators", .priority = 0},
                RoutedExpertTier{.name = "second", .domain = "cpu-experts", .priority = 1,
                                 .fallback = true},
            };

            const auto result = test::planWithRecordedHostServices({
                .model_profile = &profile,
                .rank_plan = &rank_plan,
                .overlay_plan = &overlay,
                .rank_inventory = &inventory,
                .rank_execution_kind =
                    OverlayRankExecutionKind::ContinuationAuthority,
                .resident_graph_rows = 8,
                .generation_domain = DeviceGenerationExecutionDomain::HostedBoundary,
                .gpu_weight_load = testGPUWeightLoadCapacityInput(),
                .graph_family = testGraphFamily(profile),
                .native_source_placement = CPUStoragePlacement::local(),
            });
            const auto cpu_input = std::find_if(
                result.device_inputs.begin(), result.device_inputs.end(),
                [](const DevicePlanConfig &config)
                {
                    return config.device.is_cpu() &&
                        config.execution_role ==
                            DeviceExecutionMemoryRole::RoutedExpertParticipant;
                });
            ASSERT_NE(cpu_input, result.device_inputs.end());
            ASSERT_EQ(cpu_input->concurrent_workspace_owners, 2u);
            auto one_owner = *cpu_input;
            one_owner.concurrent_workspace_owners = 1u;
            EXPECT_THROW((void)MemoryPlanner::plan(profile,{one_owner}),std::invalid_argument);
            ASSERT_TRUE(one_owner.cpu_serial_expert_storage);
            auto one_admission=std::make_shared<CPUSerialExpertStorageAdmission>(*one_owner.cpu_serial_expert_storage);
            one_admission->controller_devices.resize(1);
            one_owner.cpu_serial_expert_storage=std::move(one_admission);
            const auto one_plan = MemoryPlanner::plan(profile, {one_owner});
            ASSERT_EQ(one_plan.devices.size(), 1u);
            const auto cpu_plan = std::find_if(
                result.fixed_memory_plan.devices.begin(),
                result.fixed_memory_plan.devices.end(),
                [](const DeviceMemoryPlan &device)
                { return device.device().is_cpu(); });
            ASSERT_NE(cpu_plan, result.fixed_memory_plan.devices.end());
            EXPECT_EQ(cpu_plan->workspace_bytes(),
                      2u * one_plan.devices.front().workspace_bytes());
        }
    }

    TEST(MoEOverlayLocalCapacityPlanner,
         RelayHostAuthorityDoesNotInventAnExpertGraphWorkspace)
    {
        const auto profile = smallModelProfile();
        RankExecutionPlan rank_plan;
        rank_plan.rank = 1;
        rank_plan.runtime.batch_size = 1;
        rank_plan.runtime.max_seq_len = 32;
        rank_plan.runtime.kv_cache_precision = KVCachePrecision::FP16;
        rank_plan.runtime.prefix_cache.enabled = false;

        RankInventory inventory;
        inventory.rank = 1;
        inventory.cpu_memory_bytes = 768u * 1024u * 1024u;
        inventory.cpu.memory_bytes = 768u * 1024u * 1024u;
        inventory.cpu.free_memory_bytes = 384u * 1024u * 1024u;

        MoERoutedExpertPlacementPlan overlay;
        overlay.enabled = true;
        overlay.topology = RoutedExpertPlacementTopology::TieredOverlay;
        overlay.continuation_domain = "elsewhere";
        overlay.base_model_domain = "elsewhere";
        overlay.shared_expert_domain = "elsewhere";
        overlay.domains = {boundDomain(
            "elsewhere", 0, GlobalDeviceAddress::cuda(0))};
        overlay.routed_tiers = {RoutedExpertTier{
            .name = "opaque",
            .domain = "elsewhere",
            .priority = 0,
            .fallback = true,
        }};

        // The relay is rank one; the continuation remains on its declared
        // remote rank zero instead of being relabeled as a local participant.
        ClusterInventory cluster;
        cluster.world_size = 2;
        cluster.ranks.resize(2);
        cluster.ranks[0].rank = 0;
        cluster.ranks[0].node_id = 0;
        cluster.ranks[0].hostname = "continuation-host";
        cluster.ranks[1] = inventory;
        cluster.ranks[1].node_id = 1;
        cluster.ranks[1].hostname = "relay-host";
        cluster.buildNodeAggregations();

        overlay.authority_execution=resolveMoEOverlayAuthorityExecutionKind(overlay);
        const auto result = test::planWithRecordedHostServices({
            .model_profile = &profile,
            .rank_plan = &rank_plan,
            .overlay_plan = &overlay,
            .rank_inventory = &inventory,
            .cluster_inventory = &cluster,
            .rank_execution_kind =
                OverlayRankExecutionKind::ExpertOnlyFollower,
            .require_host_memory_authority = true,
            .graph_family = testGraphFamily(profile),
        });
        EXPECT_TRUE(result.fixed_memory_plan.devices.empty());
        ASSERT_EQ(result.physical_budgets.size(), 1u);
        EXPECT_EQ(result.physical_budgets[0].device(), DeviceId::cpu());
        EXPECT_EQ(result.physical_budgets[0].fixedBytes(), 0u);
        EXPECT_EQ(
            result.physical_budgets[0].usableBudgetBytes(),
            384u * 1024u * 1024u);
    }

    TEST(MoEOverlayLocalCapacityPlanner,
         AutomaticAdmissionAndLateLoaderUseTheSameByteEquation)
    {
        constexpr std::size_t kMiB = 1024u * 1024u;
        constexpr std::size_t kPersistentWeights = 73u * kMiB;
        constexpr std::size_t kNonWeightFixed = 19u * kMiB;
        constexpr std::size_t kTotalVram = 2ULL * 1024ULL * kMiB;
        const auto gpu_load = testGPUWeightLoadCapacityInput();
        const auto upload_geometry = resolveGPUWeightLoadMemoryGeometry(
            gpu_load.maximum_source_bytes,
            gpu_load.policy);
        const auto model_manifest = manifest(
            /*layers=*/1, native_quantised_formats::Q4_0);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        ASSERT_EQ(footprints.size(), 1u);
        const std::size_t live_expert_bytes =
            footprints.front().gpu_live_bytes;
        const std::size_t fixed_bytes =
            kPersistentWeights + kNonWeightFixed;
        const std::size_t initial_free =
            fixed_bytes + upload_geometry.staging_bytes + live_expert_bytes;

        MoEOverlayCapacityResolverInput admission;
        admission.num_experts = 1;
        admission.layer_weight_manifest = model_manifest;
        admission.physical_budgets = {physicalBudget(
            "same-equation-gpu",
            DeviceId::cuda(0),
            initial_free,
            fixed_bytes,
            upload_geometry.staging_bytes)};
        admission.tiers = {
            tier(
                0,
                "opaque",
                0,
                true,
                MoEOverlayLiveQuotaMode::FixedPerLayer,
                {participant(
                    0, "same-equation-gpu", /*shadow_slots=*/0)},
                {1}),
        };
        const auto admitted =
            MoEOverlayCapacityResolver::resolve(admission);
        ASSERT_NE(admitted.resource("same-equation-gpu"), nullptr);
        EXPECT_EQ(
            admitted.resource("same-equation-gpu")->remainingBytes(),
            0u);

        /*
         * By load time the non-weight fixed state has already reduced the
         * backend's free-memory reading. The pool contains persistent dense
         * weights plus the admitted expert. Algebraically this is exactly the
         * same physical bill, not a similar heuristic.
         */
        const std::size_t late_free = initial_free - kNonWeightFixed;
        const auto late_load = gpuWeightLoadMemoryBOM(
            PhysicalMemoryResource{
                .world_rank = -1,
                .device = DeviceId::cuda(0),
                .total_bytes = kTotalVram,
                .admission_available_bytes = late_free,
            },
            kPersistentWeights + live_expert_bytes,
            upload_geometry);
        EXPECT_EQ(
            late_load.bytes(PhysicalMemoryOwner::WeightLoadStaging),
            upload_geometry.staging_bytes);
        EXPECT_EQ(late_load.incrementalBytes(), late_free);
        EXPECT_TRUE(late_load.fits());

        const auto one_byte_short = gpuWeightLoadMemoryBOM(
            PhysicalMemoryResource{
                .world_rank = -1,
                .device = DeviceId::cuda(0),
                .total_bytes = kTotalVram,
                .admission_available_bytes = late_free - 1u,
            },
            kPersistentWeights + live_expert_bytes,
            upload_geometry);
        EXPECT_FALSE(one_byte_short.fits());
    }

// Requires a compiled CUDA/ROCm backend family: its subject prices or
// constructs GPU-native objects that do not exist in a CPU-only build.
#if defined(HAVE_CUDA) || defined(HAVE_ROCM)
    TEST(MoEOverlayLocalCapacityPlanner,
         SmallerCapturedGraphCandidateCanRestoreCompleteExpertCoverage)
    {
        auto profile = smallModelProfile();
        profile.d_model = 4096;
        profile.d_ff = 4096;
        profile.n_heads = 32;
        profile.n_kv_heads = 8;
        profile.head_dim = 128;
        profile.max_seq_len = 4096;
        addRoutedExpertMetadata(profile);

        RankExecutionPlan rank_plan;
        rank_plan.rank = 0;
        rank_plan.first_layer = 0;
        rank_plan.last_layer = 1;
        rank_plan.primary_device = GlobalDeviceAddress::cuda(0);
        rank_plan.runtime.batch_size = 1;
        rank_plan.runtime.max_seq_len = 4096;
        rank_plan.runtime.kv_cache_precision = KVCachePrecision::FP16;
        rank_plan.runtime.prefix_cache.enabled = false;

        constexpr std::size_t kLargeBudget =
            64ULL * 1024ULL * 1024ULL * 1024ULL;
        RankInventory inventory;
        inventory.rank = 0;
        inventory.cpu_memory_bytes = kLargeBudget;
        inventory.cpu_cores = 8;
        inventory.cpu_worker_threads = 8;
        inventory.cpu_execution = test::kSyntheticCPUExecutionGeometry;
        inventory.cpu.memory_bytes = kLargeBudget;
        inventory.cpu.free_memory_bytes = kLargeBudget;
        inventory.gpus = {
            DeviceInfo{
                .type = DeviceType::CUDA,
                .local_device_id = 0,
                .memory_bytes = kLargeBudget,
                .free_memory_bytes = kLargeBudget,
                .compute_units = 82,
            },
        };

        MoERoutedExpertPlacementPlan overlay;
        overlay.enabled = true;
        overlay.topology = RoutedExpertPlacementTopology::TieredOverlay;
        overlay.continuation_domain = "opaque-a";
        overlay.base_model_domain = "opaque-a";
        overlay.shared_expert_domain = "opaque-a";
        overlay.domains = {
            boundDomain(
                "opaque-a", 0, GlobalDeviceAddress::cuda(0)),
            boundDomain(
                "opaque-b", 0, GlobalDeviceAddress::cpu(0)),
        };
        overlay.routed_tiers = {
            RoutedExpertTier{
                .name = "not-a-temperature",
                .domain = "opaque-a",
                .priority = -9,
            },
            RoutedExpertTier{
                .name = "also-opaque",
                .domain = "opaque-b",
                .priority = 23,
                .fallback = true,
            },
        };

        overlay.authority_execution=resolveMoEOverlayAuthorityExecutionKind(overlay);
        const auto original_manifest=sourceManifest(profile);
        inventory.gpus.front().uuid="recorded-captured-candidate-cuda-0";
        const auto planForRows = [&](int rows)
        {
            const MoEOverlayHostDemandMemoryPlan demand(MoEOverlayHostDemandGeometry{
                .num_layers=profile.n_layers,.num_experts=profile.expert_count,
                .top_k=profile.expert_used_count,
                .initial_window_rows=rank_plan.runtime.moe_rebalance.window_size,
                .maximum_window_rows=rank_plan.runtime.moe_rebalance.max_window_size,
                .maximum_invocation_rows=rows});
            return test::planWithRecordedHostServices({
                .model_profile = &profile,
                .rank_plan = &rank_plan,
                .overlay_plan = &overlay,
                .rank_inventory = &inventory,
                .rank_execution_kind =
                    OverlayRankExecutionKind::ContinuationAuthority,
                .require_host_memory_authority = true,
                .resident_graph_rows = rows,
                .host_demand_memory = demand,
                .generation_domain = DeviceGenerationExecutionDomain::HostedBoundary,
                .gpu_weight_load = testGPUWeightLoadCapacityInput(),
                .graph_family = testGraphFamily(profile),
                .original_expert_manifest = original_manifest,
                .native_source_placement = CPUStoragePlacement::local(),
            });
        };
        auto small = planForRows(8);
        auto large = planForRows(4096);

        const auto model_manifest = manifest(
            profile.n_layers, native_quantised_formats::Q4_1);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        ASSERT_EQ(footprints.size(), 2u);

        const auto budgetFor = [](
            std::vector<MoEOverlayBoundPhysicalMemoryBudget> &budgets,
            DeviceId device)
            -> MoEOverlayBoundPhysicalMemoryBudget &
        {
            const auto found = std::find_if(
                budgets.begin(), budgets.end(), [&](const auto &budget)
                { return budget.device() == device; });
            if (found == budgets.end())
                throw std::logic_error("test physical budget is missing");
            return *found;
        };

        const auto &small_gpu = budgetFor(
            small.physical_budgets, DeviceId::cuda(0));
        const auto &small_cpu = budgetFor(
            small.physical_budgets, DeviceId::cpu());
        const std::size_t gpu_limit =
            small_gpu.fixedBytes() +
            small_gpu.stagingBytes() +
            footprints[0].gpu_live_bytes + footprints[1].gpu_live_bytes;
        const std::size_t cpu_limit =
            small_cpu.fixedBytes() +
            small_cpu.stagingBytes() +
            3 * footprints[0].cpu_live_bytes +
            3 * footprints[1].cpu_live_bytes;
        EXPECT_GT(
            budgetFor(large.physical_budgets, DeviceId::cuda(0)).fixedBytes(),
            gpu_limit)
            << "the adversarial budget must distinguish the two graph shapes";

        auto &small_gpu_budget = budgetFor(
            small.physical_budgets, DeviceId::cuda(0));
        small_gpu_budget = small_gpu_budget.withAvailableBytes(gpu_limit);
        auto &small_cpu_budget = budgetFor(
            small.physical_budgets, DeviceId::cpu());
        small_cpu_budget = small_cpu_budget.withAvailableBytes(cpu_limit);

        /*
         * A bound budget is now an admission certificate, so the larger graph
         * is rejected at the instant its allocator observation is narrowed.
         * It must never travel downstream as an apparently valid budget and
         * rely on the expert resolver to rediscover the fixed-memory deficit.
         */
        EXPECT_THROW(
            (void)budgetFor(
                large.physical_budgets,
                DeviceId::cuda(0))
                .withAvailableBytes(gpu_limit),
            std::invalid_argument);

        const MoEOverlayCapacityAdmissionPolicy no_migration{
            .migration_storage =
                MoEOverlayMigrationStorageKind::Disabled,
            .shadow_slots_per_endpoint_layer = 0,
            .staging_capacity_bytes = 0,
            .distributed_transport = false,
            .overlay_world_size = 1,
        };
        const auto small_input =
            MoEOverlayCapacityAdmission::buildResolverInput(
                overlay,
                profile.expert_count,
                model_manifest,
                small.physical_budgets,
                no_migration);
        const auto admitted =
            MoEOverlayCapacityResolver::resolve(small_input);
        ASSERT_NE(admitted.tier(0), nullptr);
        ASSERT_NE(admitted.tier(1), nullptr);
        EXPECT_EQ(
            admitted.tier(0)->live_experts_per_layer,
            (std::vector<int>{1, 1}));
        EXPECT_EQ(
            admitted.tier(1)->live_experts_per_layer,
            (std::vector<int>{3, 3}));

    }
#endif // defined(HAVE_CUDA) || defined(HAVE_ROCM)

    /** @brief Bulk mandatory quotas match an independent per-copy cyclic billing oracle. */
    TEST(MoEOverlayCapacityResolver, BulkMandatoryPrefixMatchesSerialBillingOracle)
    {
        for (const int count : {1, 3, 5})
        for (const auto policy : {MoEOverlayTierCopyPolicy::Apportioned,
                                  MoEOverlayTierCopyPolicy::Replicated})
        for (const auto mode : {MoEOverlayLiveQuotaMode::FixedPerLayer,
                                MoEOverlayLiveQuotaMode::Automatic})
        {
            SCOPED_TRACE(count);
            const auto source = manifest(2, native_quantised_formats::Q6_K, true);
            const auto footprints = MoEOverlayCapacityResolver::preparedFootprints(
                source, moeOverlayMovableProjections(policy));
            constexpr int experts = 17;
            std::vector<std::vector<int>> serial(count, std::vector<int>(2));
            std::vector<int> physical(2);
            // This oracle deliberately executes each original logical addition.
            for (int layer = 0; layer < 2; ++layer)
                for (int expert = 0; expert < experts; ++expert)
                    for (int owner = 0; owner < count; ++owner)
                        if (policy == MoEOverlayTierCopyPolicy::Replicated ||
                            owner == expert % count)
                        {
                            ++serial[owner][layer];
                            ++physical[layer];
                        }
            std::vector<MoEOverlayTierCapacityParticipant> participants;
            for (int owner = 0; owner < count; ++owner)
                participants.push_back(participant(owner, "shared"));
            MoEOverlayCapacityResolverInput input;
            input.num_experts = experts;
            input.layer_weight_manifest = source;
            input.physical_budgets = {exactBudget("shared", DeviceId::cuda(0),
                footprints, physical, count)};
            input.tiers = {tier(0, "mandatory", 0, true, mode, participants,
                mode == MoEOverlayLiveQuotaMode::FixedPerLayer
                    ? std::vector<int>{experts, experts} : std::vector<int>{}, policy)};
            const auto resolved = MoEOverlayCapacityResolver::resolve(input);
            ASSERT_NE(resolved.tier(0), nullptr);
            EXPECT_EQ(resolved.tier(0)->participant_live_copies, serial);
            ASSERT_NE(resolved.resource("shared"), nullptr);
            EXPECT_EQ(resolved.resource("shared")->live_copies_per_layer, physical);
            EXPECT_EQ(resolved.resource("shared")->remainingBytes(), 0u);
            // The last original addition now fails, rather than rounding down
            // a quota, omitting a replica, or billing an entire cycle.
            input.physical_budgets.front() = input.physical_budgets.front().withAvailableBytes(
                input.physical_budgets.front().usableBudgetBytes() - 1);
            EXPECT_THROW((void)MoEOverlayCapacityResolver::resolve(input), std::invalid_argument);
        }
    }

    /** @brief Unequal original CPU fragments retain exact billing across shared tier resources. */
    TEST(MoEOverlayCapacityResolver, BulkTensorShardedPrefixMatchesSerialFragmentBilling)
    {
        const auto &format = native_quantised_formats::Q4_0;
        MoEOverlayLayerWeightManifest source;
        source.layer_idx = 0;
        source.projections = {{projection(ExpertTierWeightProjection::Gate,160,1024,format),
            projection(ExpertTierWeightProjection::Up,160,1024,format),
            projection(ExpertTierWeightProjection::Down,1024,160,format)}};
        const auto cohort = std::make_shared<const MoEExpertShardCohort>(
            MoEExpertShardCohort::checked(source,17,
                {{7,0,GlobalDeviceAddress::cpu(0)}, {19,1,GlobalDeviceAddress::cpu(1)},
                 {31,2,GlobalDeviceAddress::cpu(2)}}, {{0,32},{32,64},{96,64}}));
        for (const bool seeded : {false,true})
        {
            MoEOverlayCapacityResolverInput input;
            input.num_experts = 17;
            input.layer_weight_manifest = {source};
            if (seeded) input.initial_residency_policy =
                MoEOverlayInitialResidencyPolicy::MigrationSourcePerParticipant;
            std::vector<MoEOverlayTierCapacityParticipant> members;
            for (size_t p = 0; p < 3; ++p)
            {
                const std::string name = "rank-" + std::to_string(p);
                members.push_back(participant(cohort->participants()[p].participant_id,name,0));
                // Independently reproduce each prepared projection's native
                // block layout and unconditional page-sized allocation. The
                // old generic fixture helper uses cache-line alignment for
                // small projections and is not this storage contract.
                size_t fragment_bytes=0;
                for(const auto &projection:cohort->localManifest(p).projections) {
                    using namespace cpu::native_quantised;
                    const auto geometry = preparedBlockGeometry(preparedEncodingForSource(format),
                        format.is_asymmetric, format.codebook_id, projection.K / 32);
                    fragment_bytes += testAlignUp(geometry.matrixBytes(testAlignUp(projection.N, 64) / 64), kCpuPage);
                }
                size_t serial_bytes = 0;
                for (int expert = 0; expert < 17; ++expert)
                    serial_bytes += fragment_bytes;
                PhysicalMemoryBOMBuilder bom(PhysicalMemoryResource{
                    static_cast<int>(p),DeviceId::cpu(),serial_bytes,serial_bytes});
                input.physical_budgets.emplace_back(name,PhysicalMemoryAdmissionCertificate(bom.build()));
            }
            ASSERT_LT(input.physical_budgets[0].usableBudgetBytes(),
                input.physical_budgets[1].usableBudgetBytes());
            auto hot = tier(0,"fixed",0,false,MoEOverlayLiveQuotaMode::FixedPerLayer,
                members,{3},MoEOverlayTierCopyPolicy::TensorSharded);
            auto cold_members=members;
            auto cold_originals=std::vector<MoEExpertShardCohort::Participant>(
                cohort->participants().begin(),cohort->participants().end());
            for(size_t p=0;p<cold_members.size();++p) {
                cold_members[p].participant_id+=100;
                cold_originals[p].participant_id+=100;
            }
            const auto cold_cohort=std::make_shared<const MoEExpertShardCohort>(
                MoEExpertShardCohort::checked(source,17,cold_originals,{{0,32},{32,64},{96,64}}));
            auto cold = tier(1,"fallback",1,true,MoEOverlayLiveQuotaMode::Automatic,
                cold_members,{},MoEOverlayTierCopyPolicy::TensorSharded);
            hot.shard_cohorts = {cohort}; cold.shard_cohorts = {cold_cohort};
            input.tiers = {hot,cold};
            const auto result = MoEOverlayCapacityResolver::resolve(input);
            for (size_t p = 0; p < 3; ++p)
            {
                EXPECT_EQ(result.tier(0)->participant_live_copies[p],(std::vector<int>{3}));
                EXPECT_EQ(result.tier(1)->participant_live_copies[p],(std::vector<int>{14}));
                EXPECT_EQ(result.resource("rank-"+std::to_string(p))->remainingBytes(),0u);
                auto rejected = input;
                rejected.physical_budgets[p] = rejected.physical_budgets[p].withAvailableBytes(
                    rejected.physical_budgets[p].usableBudgetBytes()-1);
                EXPECT_THROW((void)MoEOverlayCapacityResolver::resolve(rejected),std::invalid_argument);
            }
            input.tiers[1].max_live_experts_per_layer = {13};
            EXPECT_THROW((void)MoEOverlayCapacityResolver::resolve(input),std::invalid_argument);
        }
    }

    /** @brief Seeded cyclic and replicated prefixes preserve the original quota cursor. */
    TEST(MoEOverlayCapacityResolver, BulkSeededFallbackMatchesSerialCopies)
    {
        for (const auto policy : {MoEOverlayTierCopyPolicy::Apportioned,
            MoEOverlayTierCopyPolicy::Replicated})
        {
            const auto source = manifest(1,native_quantised_formats::Q4_0);
            const auto footprints = MoEOverlayCapacityResolver::preparedFootprints(
                source,moeOverlayMovableProjections(policy));
            std::vector<std::vector<int>> serial(3,std::vector<int>(1));
            int copies = 0;
            for (int expert=0; expert<17; ++expert)
                for (int p=0;p<3;++p)
                    if (policy==MoEOverlayTierCopyPolicy::Replicated || p==expert%3)
                    { ++serial[p][0]; ++copies; }
            MoEOverlayCapacityResolverInput input;
            input.num_experts=17; input.layer_weight_manifest=source;
            input.initial_residency_policy=MoEOverlayInitialResidencyPolicy::MigrationSourcePerParticipant;
            input.physical_budgets={exactBudget("shared",DeviceId::cuda(0),footprints,{copies},3)};
            input.tiers={tier(0,"seeded",0,true,MoEOverlayLiveQuotaMode::Automatic,
                {participant(0,"shared"),participant(1,"shared"),participant(2,"shared")},{},policy)};
            const auto result=MoEOverlayCapacityResolver::resolve(input);
            EXPECT_EQ(result.tier(0)->participant_live_copies,serial);
            EXPECT_EQ(result.resource("shared")->remainingBytes(),0u);
            input.tiers[0].max_live_experts_per_layer={16};
            EXPECT_THROW((void)MoEOverlayCapacityResolver::resolve(input),std::invalid_argument);
        }
    }

    /** @brief Gate/up prefixes bill native distinct GPU owners plus immutable down banks. */
    TEST(MoEOverlayCapacityResolver, BulkGateUpPrefixMatchesSerialOwnerBilling)
    {
        const auto &format=native_quantised_formats::Q4_0;
        MoEOverlayLayerWeightManifest source;
        source.layer_idx=0;
        source.projections={{projection(ExpertTierWeightProjection::Gate,64,96,format),
            projection(ExpertTierWeightProjection::Up,64,96,format),
            projection(ExpertTierWeightProjection::Down,96,64,format)}};
        const auto movable=MoEOverlayCapacityResolver::preparedFootprints(
            {source},DeviceMoEProjectionSet::GateUp).front();
        const auto down=projection(ExpertTierWeightProjection::Down,32,64,format);
        const auto down_bytes=expectedGpuProjectionBytes(down,
            std::max(format.payload_bytes,expectedMigrationPayload(format)),
            format.is_asymmetric || format.codebook_id==11 ||
                (format.codebook_id==4 && format.is_superblock),format.has_emins);
        for(const bool seeded:{false,true})
        for(const auto mode:{MoEOverlayLiveQuotaMode::FixedPerLayer,MoEOverlayLiveQuotaMode::Automatic})
        {
            MoEOverlayCapacityResolverInput input;
            input.num_experts=17; input.layer_weight_manifest={source};
            if(seeded)input.initial_residency_policy=MoEOverlayInitialResidencyPolicy::MigrationSourcePerParticipant;
            std::vector<MoEOverlayTierCapacityParticipant> members;
            std::vector<std::vector<int>> serial(3,std::vector<int>(1));
            for(int expert=0;expert<17;++expert)++serial[expert%3][0];
            for(int p=0;p<3;++p) {
                const auto name="gpu-"+std::to_string(p);
                members.push_back(participant(p,name,0));
                size_t bytes=0;
                for(int expert=0;expert<17;++expert) {
                    bytes+=down_bytes;
                    if(expert%3==p)bytes+=movable.gpu_live_bytes;
                }
                input.physical_budgets.push_back(physicalBudget(name,DeviceId::cuda(p),bytes,0,0));
            }
            input.tiers={tier(0,"gateup",0,true,mode,members,
                mode==MoEOverlayLiveQuotaMode::FixedPerLayer?std::vector<int>{17}:std::vector<int>{},
                MoEOverlayTierCopyPolicy::GateUpOwnedDownColumns)};
            const auto result=MoEOverlayCapacityResolver::resolve(input);
            EXPECT_EQ(result.tier(0)->participant_live_copies,serial);
            for(int p=0;p<3;++p) {
                EXPECT_EQ(result.resource("gpu-"+std::to_string(p))->remainingBytes(),0u);
                auto rejected=input;
                rejected.physical_budgets[p]=rejected.physical_budgets[p].withAvailableBytes(
                    rejected.physical_budgets[p].usableBudgetBytes()-1);
                EXPECT_THROW((void)MoEOverlayCapacityResolver::resolve(rejected),std::invalid_argument);
            }
            input.tiers.front().max_live_experts_per_layer={16};
            EXPECT_THROW((void)MoEOverlayCapacityResolver::resolve(input),std::invalid_argument);
        }
    }

    /** @brief Unrepresentable multi-copy prefixes fail capacity; one-copy overflow remains arithmetic. */
    TEST(MoEOverlayCapacityResolver, BulkPrefixOverflowPreservesFailureCategory)
    {
        auto source=manifest(1,native_quantised_formats::Q4_0);
        for (auto &projection:source.front().projections)
        {
            projection.N=1<<29; projection.K=1<<29;
            projection.format=ExpertWeightFormat::floating(TensorType::FP32);
        }
        const auto footprint=MoEOverlayCapacityResolver::preparedFootprints(source).front();
        const size_t capacity=std::numeric_limits<size_t>::max();
        ASSERT_GT(footprint.cpu_live_bytes,capacity/17);
        MoEOverlayCapacityResolverInput input;
        input.num_experts=17; input.layer_weight_manifest=source;
        input.physical_budgets={physicalBudget("shared",DeviceId::cpu(),capacity,0,0)};
        input.tiers={tier(0,"overflow",0,true,MoEOverlayLiveQuotaMode::FixedPerLayer,
            {participant(0,"shared",0)},{17})};
        size_t used=0;
        while (footprint.cpu_live_bytes<=capacity-used) used+=footprint.cpu_live_bytes;
        try { (void)MoEOverlayCapacityResolver::resolve(input); FAIL()<<"Prefix exceeded size_t capacity"; }
        catch (const std::invalid_argument &error) {
            EXPECT_NE(std::string(error.what()).find("remaining_bytes="+std::to_string(capacity-used)),std::string::npos);
        }
        input.tiers[0].copy_policy=MoEOverlayTierCopyPolicy::Replicated;
        input.tiers[0].participants.clear();
        // Seven replicas overflow one original logical addition, independently
        // of the prefix search; no expert-count-sized loop is required.
        for(int p=0;p<7;++p)input.tiers[0].participants.push_back(participant(p,"shared",0));
        EXPECT_THROW((void)MoEOverlayCapacityResolver::resolve(input),std::overflow_error);
    }

    /** @brief A partial prefix preserves the serial first-failure physical balance. */
    TEST(MoEOverlayCapacityResolver, BulkMandatoryPrefixReportsExactSerialFailureState)
    {
        const auto source = manifest(1, native_quantised_formats::Q5_1);
        const auto footprints = MoEOverlayCapacityResolver::preparedFootprints(source);
        MoEOverlayCapacityResolverInput input;
        input.num_experts = 23;
        input.layer_weight_manifest = source;
        input.physical_budgets = {exactBudget("shared", DeviceId::cuda(0), footprints, {11}, 3)};
        input.tiers = {tier(0, "mandatory", 0, true, MoEOverlayLiveQuotaMode::FixedPerLayer,
            {participant(0, "shared"), participant(1, "shared"), participant(2, "shared")}, {23})};
        // Serially consume eleven copies: the twelfth must see exactly zero
        // bytes, and must still name a single expert's actual prepared charge.
        try {
            (void)MoEOverlayCapacityResolver::resolve(input);
            FAIL() << "An incomplete mandatory quota was accepted";
        } catch (const std::invalid_argument &error) {
            const std::string message = error.what();
            EXPECT_NE(message.find("remaining_bytes=0"), std::string::npos);
            EXPECT_NE(message.find("requires_additional_bytes=" +
                std::to_string(footprints.front().gpu_live_bytes)), std::string::npos);
        }
    }

    TEST(MoEOverlayCapacityResolver, SharedPhysicalResourceAggregatesEveryTierCopy)
    {
        const auto model_manifest = manifest(1, native_quantised_formats::Q6_K);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        MoEOverlayCapacityResolverInput input;
        input.num_experts = 2;
        input.layer_weight_manifest = model_manifest;
        input.physical_budgets = {
            exactBudget(
                "shared-gpu",
                DeviceId::cuda(0),
                footprints,
                {2},
                /*shadow_copies_per_layer=*/2),
        };
        input.tiers = {
            tier(0, "hot", 0, false, MoEOverlayLiveQuotaMode::FixedPerLayer,
                 {participant(0, "shared-gpu")}, {1}),
            tier(1, "cold", 1, true, MoEOverlayLiveQuotaMode::FixedPerLayer,
                 {participant(1, "shared-gpu")}, {1}),
        };

        const auto result = MoEOverlayCapacityResolver::resolve(input);
        const auto *resource = result.resource("shared-gpu");
        ASSERT_NE(resource, nullptr);
        EXPECT_EQ(resource->live_copies_per_layer, (std::vector<int>{2}));
        EXPECT_EQ(
            resource->shadow_arrival_capacity_per_layer,
            (std::vector<int>{2}));
        EXPECT_EQ(resource->remainingBytes(), 0u);

        input.physical_budgets.front() =
            input.physical_budgets.front().withAvailableBytes(
                input.physical_budgets.front().usableBudgetBytes() - 1u);
        EXPECT_THROW(
            (void)MoEOverlayCapacityResolver::resolve(input),
            std::invalid_argument);
    }

    TEST(MoEOverlayCapacityResolver,
         IdenticalLayerGeometriesShareTheGlobalShadowSlotBudget)
    {
        constexpr int kLayerCount = 4;
        const auto model_manifest = manifest(
            kLayerCount,
            native_quantised_formats::Q4_0,
            /*vary_geometry=*/false);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        ASSERT_EQ(footprints.size(), static_cast<std::size_t>(kLayerCount));

        constexpr std::size_t kFixedBytes = 113u;
        constexpr std::size_t kStagingBytes = 257u;
        std::size_t admitted_bytes = kFixedBytes + kStagingBytes;
        for (const auto &footprint : footprints)
            admitted_bytes += footprint.gpu_live_bytes;
        admitted_bytes += 2u * footprints.front().gpu_shadow_bytes;

        MoEOverlayCapacityResolverInput input;
        input.num_experts = 1;
        input.layer_weight_manifest = model_manifest;
        input.physical_budgets = {physicalBudget(
            "shared-geometry-gpu",
            DeviceId::cuda(0),
            admitted_bytes,
            kFixedBytes,
            kStagingBytes)};
        input.tiers = {tier(
            0,
            "only-tier",
            0,
            true,
            MoEOverlayLiveQuotaMode::FixedPerLayer,
            {MoEOverlayTierCapacityParticipant{
                .participant_id = 0,
                .resource_id = "shared-geometry-gpu",
                .shadow_slots_per_layer = 1,
                .maximum_concurrent_shadow_slots = 2,
            }},
            {1, 1, 1, 1})};

        const auto resolved = MoEOverlayCapacityResolver::resolve(input);
        const auto *resource = resolved.resource("shared-geometry-gpu");
        ASSERT_NE(resource, nullptr);
        EXPECT_EQ(
            resource->shadowBytes(),
            2u * footprints.front().gpu_shadow_bytes)
            << "Four compatible layers need only the globally concurrent two slots";
        EXPECT_EQ(
            resource->shadow_arrival_capacity_per_layer,
            (std::vector<int>{1, 1, 1, 1}))
            << "Logical per-layer admission remains independently bounded";
        EXPECT_EQ(resource->remainingBytes(), 0u);

        input.physical_budgets.front() =
            input.physical_budgets.front().withAvailableBytes(
                admitted_bytes - 1u);
        EXPECT_THROW(
            (void)MoEOverlayCapacityResolver::resolve(input),
            std::invalid_argument);
    }

    TEST(MoEOverlayCapacityResolver,
         CapacityFailureReportsExactLimitingPhysicalBom)
    {
        const auto model_manifest = manifest(1, native_quantised_formats::Q4_0);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        ASSERT_EQ(footprints.size(), 1u);

        MoEOverlayCapacityResolverInput input;
        input.num_experts = 2;
        input.layer_weight_manifest = model_manifest;
        input.physical_budgets = {
            exactBudget(
                "diagnostic-gpu",
                DeviceId::rocm(3),
                footprints,
                {1},
                /*shadow_copies_per_layer=*/0),
        };
        input.tiers = {
            tier(
                0,
                "opaque-fallback",
                17,
                true,
                MoEOverlayLiveQuotaMode::Automatic,
                {participant(0, "diagnostic-gpu", /*shadow_slots=*/0)}),
        };

        try
        {
            (void)MoEOverlayCapacityResolver::resolve(input);
            FAIL() << "under-provisioned fallback unexpectedly admitted";
        }
        catch (const std::invalid_argument &error)
        {
            const std::string message = error.what();
            EXPECT_NE(message.find("tier 'opaque-fallback'"), std::string::npos);
            EXPECT_NE(message.find("layer 0"), std::string::npos);
            EXPECT_NE(
                message.find("resource='diagnostic-gpu' device=ROCm:3"),
                std::string::npos);
            EXPECT_NE(
                message.find(
                    "requires_additional_bytes=" +
                    std::to_string(footprints[0].gpu_live_bytes)),
                std::string::npos);
            EXPECT_NE(message.find("remaining_bytes=0"), std::string::npos);
            EXPECT_NE(message.find("fixed_bytes=113"), std::string::npos);
            EXPECT_NE(message.find("staging_bytes=257"), std::string::npos);
            EXPECT_NE(message.find("weight_load_staging_bytes=0"), std::string::npos);
            EXPECT_NE(message.find("activation_transport_staging_bytes=0"), std::string::npos);
            EXPECT_NE(message.find("expert_migration_staging_bytes=257"), std::string::npos);
            EXPECT_NE(message.find("shadow_bytes=0"), std::string::npos);
            EXPECT_NE(
                message.find(
                    "live_expert_bytes=" +
                    std::to_string(footprints[0].gpu_live_bytes)),
                std::string::npos);
        }
    }

    TEST(MoEOverlayCapacityResolver, ReplicatedTierChargesEveryParticipantCopy)
    {
        const auto model_manifest = manifest(1, native_quantised_formats::Q5_1);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        MoEOverlayCapacityResolverInput input;
        input.num_experts = 3;
        input.layer_weight_manifest = model_manifest;
        input.physical_budgets = {
            exactBudget("cuda-a", DeviceId::cuda(0), footprints, {2}, 1),
            exactBudget("cuda-b", DeviceId::cuda(1), footprints, {2}, 1),
            exactBudget("cpu-cold", DeviceId::cpu(), footprints, {1}, 1),
        };
        input.tiers = {
            tier(
                0,
                "replicated-hot",
                0,
                false,
                MoEOverlayLiveQuotaMode::FixedPerLayer,
                {participant(0, "cuda-a"), participant(1, "cuda-b")},
                {2},
                MoEOverlayTierCopyPolicy::Replicated),
            tier(1, "cold", 1, true, MoEOverlayLiveQuotaMode::FixedPerLayer,
                 {participant(2, "cpu-cold")}, {1}),
        };

        const auto replicated = MoEOverlayCapacityResolver::resolve(input);
        ASSERT_NE(replicated.tier(0), nullptr);
        EXPECT_EQ(replicated.tier(0)->participant_live_copies,
                  (std::vector<std::vector<int>>{{2}, {2}}));
        EXPECT_EQ(replicated.resource("cuda-a")->live_copies_per_layer,
                  (std::vector<int>{2}));
        EXPECT_EQ(replicated.resource("cuda-b")->live_copies_per_layer,
                  (std::vector<int>{2}));

        input.tiers.front().copy_policy =
            MoEOverlayTierCopyPolicy::Apportioned;
        const auto apportioned = MoEOverlayCapacityResolver::resolve(input);
        EXPECT_EQ(apportioned.tier(0)->participant_live_copies,
                  (std::vector<std::vector<int>>{{1}, {1}}));
        EXPECT_EQ(
            apportioned.resource("cuda-a")->remainingBytes(),
            footprints.front().gpu_live_bytes);
        EXPECT_EQ(
            apportioned.resource("cuda-b")->remainingBytes(),
            footprints.front().gpu_live_bytes);
    }

    TEST(MoEOverlayCapacityResolver, EmptyTierStillPaysForMaterializedShadowBanks)
    {
        const auto model_manifest = manifest(1, native_quantised_formats::IQ2_S);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        MoEOverlayCapacityResolverInput input;
        input.num_experts = 1;
        input.layer_weight_manifest = model_manifest;
        input.physical_budgets = {
            exactBudget("hot", DeviceId::cuda(0), footprints, {1}, 1),
            exactBudget("empty-cold", DeviceId::cpu(), footprints, {0}, 1),
        };
        input.tiers = {
            tier(0, "hot", 0, false, MoEOverlayLiveQuotaMode::FixedPerLayer,
                 {participant(0, "hot")}, {1}),
            tier(1, "empty-cold", 1, true,
                 MoEOverlayLiveQuotaMode::FixedPerLayer,
                 {participant(1, "empty-cold")}, {0}),
        };

        const auto result = MoEOverlayCapacityResolver::resolve(input);
        ASSERT_NE(result.tier(1), nullptr);
        EXPECT_FALSE(result.tier(1)->has_live_residency);
        const auto *cold = result.resource("empty-cold");
        ASSERT_NE(cold, nullptr);
        EXPECT_EQ(cold->liveExpertBytes(), 0u);
        EXPECT_EQ(cold->shadowBytes(), footprints.front().cpu_shadow_bytes);
        EXPECT_EQ(
            cold->shadow_arrival_capacity_per_layer,
            (std::vector<int>{1}));
        EXPECT_EQ(cold->remainingBytes(), 0u);

        input.physical_budgets.back() =
            input.physical_budgets.back().withAvailableBytes(
                input.physical_budgets.back().usableBudgetBytes() - 1u);
        EXPECT_THROW(
            (void)MoEOverlayCapacityResolver::resolve(input),
            MoEOverlayCapacityExhausted);
    }

    TEST(MoEOverlayCapacityResolver, FallbackCoverageFailsClosedWhenOneExpertDoesNotFit)
    {
        const auto model_manifest = manifest(1, native_quantised_formats::Q8_K);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        MoEOverlayCapacityResolverInput input;
        input.num_experts = 3;
        input.layer_weight_manifest = model_manifest;
        input.physical_budgets = {
            exactBudget("cold", DeviceId::cpu(), footprints, {2}, 1),
        };
        input.tiers = {
            tier(0, "cold", 0, true, MoEOverlayLiveQuotaMode::Automatic,
                 {participant(0, "cold")}),
        };

        EXPECT_THROW(
            (void)MoEOverlayCapacityResolver::resolve(input),
            std::invalid_argument);
    }

    TEST(MoEOverlayCapacityResolver, AutomaticUpperBoundsLimitHotTierAndFallbackCoverage)
    {
        const auto model_manifest = manifest(2, native_quantised_formats::Q4_1);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        MoEOverlayCapacityResolverInput input;
        input.num_experts = 4;
        input.layer_weight_manifest = model_manifest;
        input.physical_budgets = {
            exactBudget("hot", DeviceId::cuda(0), footprints, {4, 4}, 1),
            exactBudget("cold", DeviceId::cpu(), footprints, {3, 2}, 1),
        };
        input.tiers = {
            tier(
                0,
                "hot",
                0,
                false,
                MoEOverlayLiveQuotaMode::Automatic,
                {participant(0, "hot")},
                {},
                MoEOverlayTierCopyPolicy::Apportioned,
                {1, 2}),
            tier(
                1,
                "cold",
                1,
                true,
                MoEOverlayLiveQuotaMode::Automatic,
                {participant(1, "cold")},
                {},
                MoEOverlayTierCopyPolicy::Apportioned,
                {3, 2}),
        };

        const auto result = MoEOverlayCapacityResolver::resolve(input);
        EXPECT_EQ(result.tier(0)->live_experts_per_layer,
                  (std::vector<int>{1, 2}));
        EXPECT_EQ(result.tier(1)->live_experts_per_layer,
                  (std::vector<int>{3, 2}));

        input.tiers.back().max_live_experts_per_layer = {2, 2};
        EXPECT_THROW(
            (void)MoEOverlayCapacityResolver::resolve(input),
            std::invalid_argument);

        input.tiers.front().quota_mode =
            MoEOverlayLiveQuotaMode::FixedPerLayer;
        input.tiers.front().fixed_live_experts_per_layer = {2, 2};
        EXPECT_THROW(
            (void)MoEOverlayCapacityResolver::resolve(input),
            std::invalid_argument);
    }

    /** @brief Cost sampling must use live expert arithmetic admission before payload I/O. */
    TEST(MoEOverlayCapacityResolver, GPUExpertMixedProjectionAdmissionNamesExactSourceTensors)
    {
        const PlanningExpertSampleRequest request{
            {"blk.34.ffn_gate_exps.weight", PlanningExpertMatrix{0}},
            {"blk.34.ffn_up_exps.weight", PlanningExpertMatrix{0}},
            {"blk.34.ffn_down_exps.weight", PlanningExpertMatrix{0}}};
        PlanningExpertSampleDescription description{
            .matrices = {{{512, 2048, 0}, {512, 2048, 0}, {2048, 512, 0}}},
            .formats = {"Q8_0", "Q8_0", "Q8_0"}, .layer = 34,
            .source_bytes = 0, .largest_source_bytes = 0};
        for (const auto &source : native_quantised_formats::kAllSourceFormats)
        {
            description.formats = {std::string(source.quant_type), "Q8_0", "Q4_K"};
            EXPECT_NO_THROW(PlanningGPUExpertMeasurement::validateSourceArithmetic(request, description));
            for (const auto floating : {"F16", "BF16", "F32"})
                for (std::size_t position = 0; position < 3; ++position)
                {
                    description.formats = {std::string(source.quant_type), std::string(source.quant_type),
                        std::string(source.quant_type)};
                    description.formats[position] = floating;
                    try
                    {
                        PlanningGPUExpertMeasurement::validateSourceArithmetic(request, description);
                        FAIL() << "Mixed GPU expert sample accepted: " << source.quant_type << '/' << floating;
                    }
                    catch (const std::invalid_argument &error)
                    {
                        const std::string message = error.what();
                        EXPECT_NE(message.find("layer 34"), std::string::npos);
                        for (const auto *projection : request.projections())
                            EXPECT_NE(message.find(projection->tensor_name), std::string::npos);
                        EXPECT_NE(message.find(std::string(source.quant_type)), std::string::npos);
                        EXPECT_NE(message.find("not implemented"), std::string::npos);
                        EXPECT_NE(message.find("No weights were converted"), std::string::npos);
                    }
                }
        }
        for (const auto format : {"F16", "BF16", "F32"})
        {
            description.formats = {format, format, format};
            EXPECT_NO_THROW(PlanningGPUExpertMeasurement::validateSourceArithmetic(request, description));
            for (const auto other : {"F16", "BF16", "F32"})
                if (std::string_view(format) != other)
                {
                    description.formats = {format, format, other};
                    EXPECT_THROW(PlanningGPUExpertMeasurement::validateSourceArithmetic(request, description),
                        std::invalid_argument);
                }
        }
        description.formats = {"Q8_0", "Q8_0", "uncatalogued"};
        EXPECT_THROW(PlanningGPUExpertMeasurement::validateSourceArithmetic(request, description), std::invalid_argument);
        description.formats = {"Q8_0", "Q8_0", "Q8_0"};
        description.matrices[0].n = static_cast<std::size_t>(std::numeric_limits<int>::max()) + 1;
        EXPECT_THROW(PlanningGPUExpertMeasurement::validateSourceArithmetic(request, description), std::invalid_argument);
    }

    TEST(MoEOverlayCapacityResolver, MalformedTopologyAndOverflowAreRejected)
    {
        const auto model_manifest = manifest(1, native_quantised_formats::Q4_0);
        const auto footprints =
            MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
        MoEOverlayCapacityResolverInput input;
        input.num_experts = 1;
        input.layer_weight_manifest = model_manifest;
        input.physical_budgets = {
            exactBudget("hot", DeviceId::cuda(0), footprints, {0}, 1),
            exactBudget("cold", DeviceId::cpu(), footprints, {1}, 1),
        };
        input.tiers = {
            tier(0, "hot", 0, false, MoEOverlayLiveQuotaMode::FixedPerLayer,
                 {participant(0, "hot")}, {0}),
            tier(1, "cold", 0, true, MoEOverlayLiveQuotaMode::FixedPerLayer,
                 {participant(1, "cold")}, {1}),
        };
        EXPECT_THROW(
            (void)MoEOverlayCapacityResolver::resolve(input),
            std::invalid_argument);

        input.tiers[1].priority = 1;
        input.tiers[0].participants[0].resource_id = "absent";
        EXPECT_THROW(
            (void)MoEOverlayCapacityResolver::resolve(input),
            std::invalid_argument);

        input.tiers[0].participants[0].resource_id = "hot";
        input.tiers[0].participants[0].shadow_slots_per_layer =
            std::numeric_limits<std::size_t>::max();
        input.tiers[0].participants[0].maximum_concurrent_shadow_slots =
            std::numeric_limits<std::size_t>::max();
        EXPECT_THROW(
            (void)MoEOverlayCapacityResolver::resolve(input),
            std::overflow_error);
        EXPECT_THROW(
            (void)footprints.front().liveBytes(DeviceId::invalid()),
            std::invalid_argument);
    }
    /** @brief Stage origins change identity, never physical bytes or row counts. */
    TEST(MoEOverlayCapacityResolver, PipelineStageCapacityUsesOnlyOwnedRowsAcrossFormatsAndBackends)
    {
        for (const auto &format : native_quantised_formats::kAllSourceFormats)
        for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
        {
            const auto base_manifest = manifest(2, *format.metadata, true);
            const auto base_footprints = MoEOverlayCapacityResolver::preparedFootprints(base_manifest);
            const auto budget = exactBudget("stage", device, base_footprints, {2, 2}, 1);
            for (const int first : {0, 32, 40, std::numeric_limits<int>::max() - 2})
            {
                SCOPED_TRACE(::testing::Message() << format.quant_type << '/' << device.toString() << '/' << first);
                auto stage_manifest = base_manifest;
                for (auto &entry : stage_manifest) entry.layer_idx += first;
                for (const auto projections : {DeviceMoEProjectionSet::CompleteExpert, DeviceMoEProjectionSet::GateUp})
                {
                    using Directory = DeviceMoETransferSlotDirectory;
                    // A reusable directory requires fixed matrix shapes across
                    // layers. Capacity admission below independently covers
                    // heterogeneous shapes without inventing directory support.
                    const auto directory_manifest = manifest(2, *format.metadata);
                    auto directory_stage_manifest = directory_manifest;
                    for (auto &entry : directory_stage_manifest) entry.layer_idx += first;
                    const auto base = Directory::profileForLayerWeightManifest(directory_manifest, projections);
                    const auto owned = Directory::profileForLayerWeightManifest(directory_stage_manifest, projections);
                    const auto slots = Directory::planBufferedCapacity(4, 2, 2);
                    EXPECT_EQ(owned.max_wire_payload_bytes, base.max_wire_payload_bytes);
                    EXPECT_EQ(Directory::allocationBOM(slots, owned).total_bytes,
                              Directory::allocationBOM(slots, base).total_bytes);
                }
                MoEOverlayCapacityResolverInput input;
                input.num_experts = 2;
                input.layer_weight_manifest = stage_manifest;
                input.physical_budgets = {budget};
                input.tiers = {tier(0, "owned", 0, true, MoEOverlayLiveQuotaMode::Automatic,
                                    {participant(0, "stage")})};
                const auto resolved = MoEOverlayCapacityResolver::resolve(input);
                ASSERT_EQ(resolved.layer_footprints.size(), 2u);
                ASSERT_NE(resolved.resource("stage"), nullptr);
                EXPECT_EQ(resolved.resource("stage")->usedBytes(), budget.usableBudgetBytes());
                EXPECT_EQ(resolved.resource("stage")->remainingBytes(), 0u);
                EXPECT_EQ(resolved.resource("stage")->live_copies_per_layer, (std::vector<int>{2, 2}));
                EXPECT_EQ(resolved.tier(0)->live_experts_per_layer, (std::vector<int>{2, 2}));
                for (std::size_t row = 0; row < 2; ++row)
                {
                    EXPECT_EQ(resolved.layer_footprints[row].layer_idx, first + static_cast<int>(row));
                    EXPECT_EQ(resolved.layer_footprints[row].liveBytes(device), base_footprints[row].liveBytes(device));
                }

                MoERoutedExpertPlacementPlan plan;
                plan.enabled = true;
                plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
                plan.first_model_layer = first;
                plan.continuation_domain = plan.shared_expert_domain = "stage";
                plan.domains = {boundDomain("stage", 0, GlobalDeviceAddress::cpu(0))};
                plan.routed_tiers = {{.name = "owned", .domain = "stage", .priority = 0, .fallback = true}};
                const auto installed = MoEOverlayCapacityResolver::installResolvedQuotas(plan, resolved);
                EXPECT_EQ(installed.first_model_layer, first);
                EXPECT_EQ(installed.routed_tiers.front().resolved_live_experts_per_layer, (std::vector<int>{2, 2}));
                plan.first_model_layer = first == 0 ? 32 : 0;
                EXPECT_THROW((void)MoEOverlayCapacityResolver::installResolvedQuotas(plan, resolved), std::invalid_argument);
            }
        }
    }

    /** @brief Gaps, duplicates and overflow cannot become compact quota indices. */
    TEST(MoEOverlayCapacityResolver, PipelineStageRejectsMalformedIntervals)
    {
        for (const auto ids : {std::array{-1, 0}, std::array{32, 34}, std::array{32, 32},
                               std::array{33, 32}, std::array{std::numeric_limits<int>::max() - 1,
                                                          std::numeric_limits<int>::max()}})
        {
            const std::vector malformed{layer(ids[0], native_quantised_formats::Q4_K), layer(ids[1], native_quantised_formats::Q4_K)};
            EXPECT_THROW((void)MoEOverlayCapacityResolver::preparedFootprints(malformed), std::invalid_argument);
            EXPECT_THROW((void)DeviceMoETransferSlotDirectory::profileForLayerWeightManifest(malformed), std::invalid_argument);
        }
    }

    /** @brief Physical admission rejects foreign manifests before installing quotas. */
    TEST(MoEOverlayCapacityResolver, PipelineStageAdmissionAuthenticatesManifestOrigin)
    {
        MoERoutedExpertPlacementPlan plan;
        plan.enabled = true;
        plan.topology = RoutedExpertPlacementTopology::TieredOverlay;
        plan.first_model_layer = 32;
        plan.continuation_domain = plan.shared_expert_domain = "stage";
        plan.domains = {boundDomain("stage", 0, GlobalDeviceAddress::cpu(0))};
        plan.routed_tiers = {{.name = "owned", .domain = "stage", .priority = 0, .fallback = true}};
        const std::vector owned{layer(32, native_quantised_formats::Q4_K), layer(33, native_quantised_formats::Q4_K)};
        const auto footprints = MoEOverlayCapacityResolver::preparedFootprints(owned);
        const std::vector budgets{boundBudget(0, exactBudget("stage", DeviceId::cpu(), footprints, {2, 2}, 0))};
        const auto input = MoEOverlayCapacityAdmission::buildResolverInput(plan, 2, owned, budgets, {});
        const auto admitted = MoEOverlayCapacityResolver::resolve(input);
        EXPECT_EQ(admitted.layer_footprints.size(), 2u);
        EXPECT_EQ(admitted.resource("stage")->remainingBytes(), 0u);
        auto foreign = owned;
        for (auto &entry : foreign) entry.layer_idx -= 32;
        EXPECT_THROW((void)MoEOverlayCapacityAdmission::buildResolverInput(plan, 2, foreign, budgets, {}), std::invalid_argument);
    }
    /** @test A frozen quota draft owns metadata and cannot retry fewer experts after a table rejection. */
    TEST(MoEOverlayCapacityResolver, FinalNgramAdmissionCannotReopenFrozenQuotaSearch)
    {
        const auto make_draft=[] {
            MoEOverlayCapacityResolverInput input;
            input.num_experts=4;
            input.layer_weight_manifest=manifest(1,native_quantised_formats::Q4_K);
            const auto footprints=MoEOverlayCapacityResolver::preparedFootprints(input.layer_weight_manifest);
            const auto bound=boundBudget(0,exactBudget("gpu",DeviceId::cuda(0),footprints,{4},1));
            input.physical_budgets.emplace_back("gpu",bound.certificate());
            input.tiers={tier(0,"gpu-only",0,true,MoEOverlayLiveQuotaMode::Automatic,{participant(0,"gpu")})};
            return MoEOverlayCapacityResolver::resolvePipelineDraft(std::span(&input,1u));
        };
        // All borrowed resolver inputs have retired before final admission.
        const auto draft=make_draft();
        ASSERT_EQ(draft.stageCount(),1u);
        const auto before=draft.physicalPlan().summary();
        const auto frozen=draft.admit();
        ASSERT_EQ(frozen.size(),1u);ASSERT_NE(frozen.front().tier(0),nullptr);
        const auto frozen_quotas=frozen.front().tier(0)->live_experts_per_layer;
        const auto frozen_copies=frozen.front().tier(0)->participant_live_copies;
        EXPECT_EQ(frozen_quotas,(std::vector<int>{4}));
        const auto *gpu=draft.physicalPlan().find({0,DeviceId::cuda(0)});
        ASSERT_NE(gpu,nullptr);
        const PhysicalMemoryResource host{0,DeviceId::cpu(),1u<<30,1u<<30};
        const std::array consumers{gpu->resource()};
        const auto extent=ImmutableRowTableExtent::fromNative(static_cast<GGUFTensorType>(0),1024,4096);
        const auto input=ImmutableRowTablePlacementInput::forConsumers(extent,host,consumers);
        const ImmutableRowTableModeContributions eligible{.vram=PhysicalMemoryPlan{}};
        const std::array explicit_request{ImmutableRowTableAdmissionRequest{
            {ImmutableRowStoragePreference::VRAM},input,eligible}};
        // Final placement reports canonical capacity exhaustion. Its caller
        // finalizes outside the row/quota catch; this immutable draft cannot
        // mutate or reopen its already selected expert ownership.
        EXPECT_THROW((void)draft.admit(explicit_request),PhysicalMemoryCapacityExhausted);
        EXPECT_EQ(draft.physicalPlan().summary(),before);
        const auto after_rejection=draft.admit();
        ASSERT_EQ(after_rejection.size(),1u);ASSERT_NE(after_rejection.front().tier(0),nullptr);
        EXPECT_EQ(after_rejection.front().tier(0)->live_experts_per_layer,frozen_quotas);
        EXPECT_EQ(after_rejection.front().tier(0)->participant_live_copies,frozen_copies);
        EXPECT_EQ(after_rejection.front().physical_memory_admission->plan().summary(),before);
        const std::array automatic{ImmutableRowTableAdmissionRequest{
            {ImmutableRowStoragePreference::Automatic},input,eligible}};
        const auto admitted=draft.admit(automatic);
        ASSERT_EQ(admitted.size(),1u);
        EXPECT_EQ(admitted.front().tier(0)->live_experts_per_layer,frozen_quotas);
        EXPECT_EQ(admitted.front().tier(0)->participant_live_copies,frozen_copies);
        EXPECT_EQ(draft.physicalPlan().summary(),before);
        ASSERT_EQ(admitted.front().ngram_table_placements.size(),1u);
        EXPECT_EQ(admitted.front().ngram_table_placements.front()->storage(),ImmutableRowStorage::RAM);
        EXPECT_EQ(admitted.front().physical_memory_admission->plan().find({0,DeviceId::cuda(0)})->
            bytes(PhysicalMemoryOwner::RoutedExpertWeights),gpu->bytes(PhysicalMemoryOwner::RoutedExpertWeights));
    }

    /** @test Disjoint stages share one deferred physical plan and one final table/certificate. */
    TEST(MoEOverlayCapacityResolver, PipelineDraftFinalizesOneRankTableWithoutRecomputingStageQuotas)
    {
        auto manifests=manifest(2,native_quantised_formats::Q4_K);
        const auto footprint=MoEOverlayCapacityResolver::preparedFootprints({manifests.front()});
        const auto raw=exactBudget("gpu",DeviceId::cuda(0),footprint,{4},1);
        const auto capacity=raw.usableBudgetBytes()*2u;
        const auto bound=boundBudget(0,physicalBudget("gpu",DeviceId::cuda(0),capacity,113,257));
        std::vector<MoEOverlayCapacityResolverInput> inputs(2);
        for(std::size_t i=0;i<inputs.size();++i)
        {
            auto &input=inputs[i];input.num_experts=4;input.layer_weight_manifest={manifests[i]};
            input.physical_budgets.emplace_back("gpu",bound.certificate());
            input.tiers={tier(0,"owned",0,true,MoEOverlayLiveQuotaMode::Automatic,{participant(0,"gpu")})};
        }
        const auto draft=MoEOverlayCapacityResolver::resolvePipelineDraft(inputs);
        inputs.clear(); // immutable publication must not retain input/tier pointers.
        const auto *gpu=draft.physicalPlan().find({0,DeviceId::cuda(0)});
        ASSERT_NE(gpu,nullptr);
        const PhysicalMemoryResource host{0,DeviceId::cpu(),1u<<30,1u<<30};
        const std::array consumers{gpu->resource()};
        const auto source=ImmutableRowTableExtent::fromNative(static_cast<GGUFTensorType>(0),1024,4096);
        const std::array requests{ImmutableRowTableAdmissionRequest{
            {ImmutableRowStoragePreference::RAM},
            ImmutableRowTablePlacementInput::forConsumers(source,host,consumers),{}}};
        const auto result=draft.admit(requests);
        ASSERT_EQ(result.size(),2u);
        EXPECT_EQ(result[0].physical_memory_admission,result[1].physical_memory_admission);
        for(const auto &stage:result)
            EXPECT_EQ(stage.tier(0)->live_experts_per_layer,(std::vector<int>{4}));
        EXPECT_EQ(result[0].physical_memory_admission->plan().find({0,DeviceId::cpu()})->
            bytes(PhysicalMemoryOwner::ImmutableTableStorage),source.nativeBytes());
    }
    /** @brief Actual follower row factories, not depth/family approximations, own event multiplicity. */
    TEST(MoEOverlayCapacityResolver, OriginalNativeSlotBOMUsesActualFollowerCacheRoster)
    {
        auto family = testGraphFamily(smallModelProfile());
        family.max_graph_rows = 600;
        family.max_decode_rows = 4;
        family.max_mtp_draft_depth = 3;
        family.mtp_source_layers = {family.main_layer_count};
        const std::vector<int> prefill{16, 600};
        ASSERT_TRUE(family.valid());
        // Main M1..4 + source-owned M16/M600, plus ONE actual learned R1.
        EXPECT_EQ(MoEOverlayActivationChannelPlanner::followerCaptureCacheCount(600, family, prefill), 7u);
        family.max_mtp_draft_depth = 8;
        EXPECT_EQ(MoEOverlayActivationChannelPlanner::followerCaptureCacheCount(600, family, prefill), 7u);
        family.max_request_count = 2;
        EXPECT_EQ(MoEOverlayActivationChannelPlanner::followerCaptureCacheCount(600, family, prefill), 8u);
        EXPECT_THROW((void)MoEOverlayActivationChannelPlanner::followerCaptureCacheCount(
            600, family, std::vector<int>{600,16}), std::invalid_argument);
    }

    /** @brief Native geometry is original world-one GPU authority; host and remote channels remain explicit. */
    TEST(MoEOverlayCapacityResolver, OriginalNativeSlotBOMRejectsHostAndRemoteAuthority)
    {
        MoERoutedExpertPlacementPlan placement;
        placement.enabled = true;
        placement.topology = RoutedExpertPlacementTopology::TieredOverlay;
        placement.authority_execution = MoEOverlayAuthorityExecutionKind::DeviceResident;
        placement.continuation_domain = "original-source";
        placement.base_model_domain = placement.continuation_domain;
        placement.shared_expert_domain = placement.continuation_domain;
        placement.continuation_domain_spec.domain = placement.continuation_domain;
        placement.continuation_domain_spec.logical_root_participant = 0;
        RoutedExpertDomain source;
        source.name = placement.continuation_domain;
        source.scope = ExecutionDomainScope::SINGLE;
        source.participants = {GlobalDeviceAddress::cuda(0)};
        source.world_ranks = {0}; source.owner_rank = 0;
        RoutedExpertDomain follower = source;
        follower.name = "original-follower";
        follower.participants = {GlobalDeviceAddress::rocm(0)};
        placement.domains = {source, follower};
        placement.routed_tiers = {
            RoutedExpertTier{.name="source", .domain=source.name, .priority=0},
            RoutedExpertTier{.name="follower", .domain=follower.name, .priority=1}};
        ClusterInventory inventory;
        inventory.world_size = 1; inventory.ranks.resize(1);
        inventory.ranks[0].rank = 0; inventory.ranks[0].node_id = 0;
        auto family = testGraphFamily(smallModelProfile());
        for (const int depth : {0,1,3,8})
        {
            family.max_mtp_draft_depth = depth;
            const auto geometry = MoEOverlayActivationChannelPlanner::originalNativeSlotGeometry(
                placement, inventory, family);
            ASSERT_TRUE(geometry);
            EXPECT_EQ(geometry->retainedDraftCapacity(), depth);
            const auto channels = MoEOverlayActivationChannelPlanner::plan({
                .placement_plan=&placement, .cluster_inventory=&inventory,
                .row_capacity=8, .d_model=16, .top_k=2, .graph_family_count=1,
                .original_native_slots=geometry});
            ASSERT_EQ(channels.channels.size(), 1u);
            EXPECT_EQ(channels.channels.front().mapping_layout.geometry.original_native_slots, geometry);
        }
        placement.authority_execution = MoEOverlayAuthorityExecutionKind::HostResident;
        EXPECT_FALSE(MoEOverlayActivationChannelPlanner::originalNativeSlotGeometry(placement,inventory,family));
        placement.authority_execution = MoEOverlayAuthorityExecutionKind::DeviceResident;
        placement.domains[1].participants = {GlobalDeviceAddress::cpu(0)};
        EXPECT_FALSE(MoEOverlayActivationChannelPlanner::originalNativeSlotGeometry(placement,inventory,family));
        inventory.world_size = 2; inventory.ranks.resize(2);
        inventory.ranks[1].rank = 1; inventory.ranks[1].node_id = 0;
        placement.domains[1].world_ranks = {1}; placement.domains[1].owner_rank = 1;
        EXPECT_FALSE(MoEOverlayActivationChannelPlanner::originalNativeSlotGeometry(placement,inventory,family));
    }
} // namespace llaminar2

#include "CPUExpertShardAccountingReplay.inc"

#include "CPUJointSerialGeometryContract.inc"

#include "PhysicalProjectionLaneDemandContract.inc"
#include "fixtures/backends/NativeGraphObjectGeometryRecordedAccess.h"

namespace llaminar2 {
/** @test Fixed BOM and materializer share original rank/tier multiplicity independent of layer count. */
TEST(Test__MoEOverlayCapacityResolver, OriginalMovementExecutionStreamPopulationContract)
{
    MoERoutedExpertPlacementPlan plan;
    plan.enabled=true;
    plan.domains={boundDomain("first",2,GlobalDeviceAddress::cuda(7)),
        boundDomain("colocated",2,GlobalDeviceAddress::cuda(7)),
        boundDomain("other",2,GlobalDeviceAddress::rocm(11)),
        boundDomain("remote",5,GlobalDeviceAddress::cuda(7)),
        boundDomain("host",2,GlobalDeviceAddress::cpu(4))};
    for(size_t i=0;i<plan.domains.size();++i)plan.routed_tiers.push_back({
        .name="tier"+std::to_string(i),.domain=plan.domains[i].name,.priority=int(i)});
    for(const size_t count:{1u,3u,7u,32u,65u}) {
        const auto local=MoEOverlayCapacityAdmission::executionStreamCounts(plan,2,count);
        ASSERT_EQ(local.size(),2u);
        EXPECT_EQ(local.at(DeviceId::cuda(7)),2*count);
        EXPECT_EQ(local.at(DeviceId::rocm(11)),count);
        EXPECT_EQ(MoEOverlayCapacityAdmission::executionStreamCounts(plan,5,count),
            (std::map<DeviceId,size_t>{{DeviceId::cuda(7),count}}));
        EXPECT_TRUE(MoEOverlayCapacityAdmission::executionStreamCounts(plan,9,count).empty());
    }
    EXPECT_THROW(MoEOverlayCapacityAdmission::executionStreamCounts(plan,-1,1),std::invalid_argument);
    EXPECT_THROW(MoEOverlayCapacityAdmission::executionStreamCounts(plan,2,0),std::invalid_argument);
    EXPECT_THROW(MoEOverlayCapacityAdmission::executionStreamCounts(plan,2,std::numeric_limits<size_t>::max()),std::overflow_error);
}
}

namespace llaminar2 {
/** @test Original directed choices and exact operation incidence are immutable before native creation. */
TEST(Test__MoEOverlayCapacityResolver, OriginalPhysicalPeerChoiceAdmissionContract)
{
    const auto a=DeviceId::cuda(7),b=DeviceId::cuda(31),other=DeviceId::rocm(9);
    RankInventory inventory;inventory.rank=2;
    inventory.gpus={{.type=DeviceType::CUDA,.local_device_id=31},
        {.type=DeviceType::ROCm,.local_device_id=9},{.type=DeviceType::CUDA,.local_device_id=7}};
    inventory.p2p_cuda_count=2;inventory.p2p_cuda={true,true,false,true};
    MoEOverlayPhysicalLaneDemandPlan actual;actual.maximum_concurrent_cycles=3;
    actual.original_execution_streams={{a,1},{b,1},{other,1}};
    const auto add=[&](DeviceId source,DeviceId destination,size_t count,int rank=2){
        actual.migration_pieces[{.kind=MoEOverlayPhysicalLaneKind::LocalDevice,.world_rank=rank,
            .source=source,.destination=destination,.projection=ExpertTierWeightProjection::Gate}]=count;};
    add(a,b,3);add(b,a,5);add(a,a,2);add(a,other,11);add(a,b,17,5);
    actual.setup_ports[{.kind=MoEOverlayPhysicalLaneKind::RemoteSource,.world_rank=2,.source=a}]=13;
    const auto query=[&](DeviceId accessor,DeviceId allocation){return originalMoEOverlayDirectedPeerAccess(inventory,accessor,allocation);};
    auto admitted=actual;bindOriginalMoEOverlayGpuChoices(admitted,2,query);
    EXPECT_TRUE(admittedMoEOverlayDirectGpuPeer(admitted,a,b));
    EXPECT_FALSE(admittedMoEOverlayDirectGpuPeer(admitted,b,a));
    EXPECT_FALSE(admittedMoEOverlayDirectGpuPeer(admitted,a,other));
    EXPECT_EQ(originalMoEOverlayPeerEventCounts(admitted),(std::map<DeviceId,size_t>{{a,2},{b,3}}));
    for(int replay=0;replay<20;++replay)EXPECT_NO_THROW(requireOriginalMoEOverlayGpuDemand(&admitted,actual,2,query));
    EXPECT_THROW(requireOriginalMoEOverlayGpuDemand(nullptr,actual,2,query),std::invalid_argument);
    EXPECT_THROW(requireOriginalMoEOverlayGpuDemand(&admitted,actual,5,query),std::invalid_argument);
    auto changed=actual;changed.maximum_concurrent_cycles=4;
    EXPECT_THROW(requireOriginalMoEOverlayGpuDemand(&admitted,changed,2,query),std::invalid_argument);
    changed=actual;++changed.migration_pieces.begin()->second;
    EXPECT_THROW(requireOriginalMoEOverlayGpuDemand(&admitted,changed,2,query),std::invalid_argument);
    changed=actual;changed.original_execution_streams[a]=2;
    EXPECT_THROW(requireOriginalMoEOverlayGpuDemand(&admitted,changed,2,query),std::invalid_argument);
    auto wrong_choice=admitted;wrong_choice.direct_gpu_edges[{a,b}]=false;
    EXPECT_THROW(requireOriginalMoEOverlayGpuDemand(&wrong_choice,actual,2,query),std::invalid_argument);
    auto missing_choice=admitted;missing_choice.direct_gpu_edges.erase({a,b});
    EXPECT_THROW(requireOriginalMoEOverlayGpuDemand(&missing_choice,actual,2,query),std::invalid_argument);
    EXPECT_THROW(bindOriginalMoEOverlayGpuChoices(admitted,2,query),std::invalid_argument);
    inventory.p2p_cuda[1]=false;
    EXPECT_THROW(requireOriginalMoEOverlayGpuDemand(&admitted,actual,2,query),std::invalid_argument);
    inventory.p2p_cuda={true};
    EXPECT_THROW(requireOriginalMoEOverlayGpuDemand(&admitted,actual,2,query),std::runtime_error);
    EXPECT_FALSE(originalMoEOverlayDirectedPeerAccess(inventory,b,a).has_value());
}

/** @test Greedy preferred-tier CPU auto-fill reserves OS headroom (>= 512 MiB / 10%) so swapless hosts do not OOM during rebalancing. */
TEST(Test__MoEOverlayCapacityResolver, CPUPreferredTierAutoFillReservesOSHeadroom)
{
    // Use realistic projection sizes so each expert costs ~100 MiB and a 10 GiB Tier-0 host
    // must spill into Tier-1 with >= 1 GiB (10%) OS headroom left free on Tier-0.
    MoEOverlayLayerWeightManifest big_layer;
    big_layer.layer_idx = 0;
    big_layer.projections = {{
        projection(ExpertTierWeightProjection::Gate, 4096, 8192, native_quantised_formats::Q8_0),
        projection(ExpertTierWeightProjection::Up,   4096, 8192, native_quantised_formats::Q8_0),
        projection(ExpertTierWeightProjection::Down, 8192, 4096, native_quantised_formats::Q8_0),
    }};
    const std::vector<MoEOverlayLayerWeightManifest> model_manifest{big_layer};
    const auto footprints = MoEOverlayCapacityResolver::preparedFootprints(model_manifest);
    ASSERT_EQ(footprints.size(), 1u);
    const std::size_t expert_bytes = footprints.front().cpu_live_bytes;
    ASSERT_GT(expert_bytes, 64ULL << 20);

    constexpr std::size_t kTier0Budget = 10ULL << 30; // 10 GiB -> 10% = 1 GiB OS headroom
    constexpr std::size_t kTier1Budget = 64ULL << 30; // 64 GiB fallback
    constexpr std::size_t kExpectedHeadroom = 1ULL << 30;
    const int total_experts = static_cast<int>(kTier0Budget / expert_bytes) + 16;

    MoEOverlayCapacityResolverInput input;
    input.num_experts = total_experts;
    input.layer_weight_manifest = model_manifest;
    input.physical_budgets = {
        physicalBudget("cpu-tier0", DeviceId(DeviceType::CPU, 0), kTier0Budget, 0u, 0u),
        physicalBudget("cpu-tier1", DeviceId(DeviceType::CPU, 1), kTier1Budget, 0u, 0u),
    };
    input.tiers = {
        tier(0, "tier0", 0, /*fallback=*/false, MoEOverlayLiveQuotaMode::Automatic,
             {participant(0, "cpu-tier0")}),
        tier(1, "tier1", 1, /*fallback=*/true, MoEOverlayLiveQuotaMode::Automatic,
             {participant(1, "cpu-tier1")}),
    };

    const auto resolved = MoEOverlayCapacityResolver::resolve(input);
    const auto *res0 = resolved.resource("cpu-tier0");
    ASSERT_NE(res0, nullptr);
    EXPECT_GE(res0->remainingBytes(), kExpectedHeadroom)
        << "Tier-0 CPU preferred-tier auto-fill must preserve >= 10% OS headroom";
    EXPECT_GT(resolved.tier(0)->live_experts_per_layer[0], 0);
    EXPECT_EQ(resolved.tier(0)->live_experts_per_layer[0] +
                  resolved.tier(1)->live_experts_per_layer[0],
              total_experts);
}
}

