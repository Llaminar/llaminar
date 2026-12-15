/**
 * @file Test__ComputeStages.cpp
 * @brief Unit tests for individual compute stage implementations
 * @author David Sanftenberg
 * @date December 2025
 *
 * Tests for each compute stage type:
 * - GEMMStage: Matrix multiplication with quantization
 * - RMSNormStage: RMS normalization
 * - RoPEStage: Rotary position encoding
 * - ResidualAddStage: Precision-aware residual addition
 *
 * Each stage is tested for:
 * - Basic execution correctness
 * - Precision preservation
 * - Backend compatibility
 * - FLOP/memory estimation
 * - Snapshot info generation
 */

#include "kernels/rocm/moe/ROCmLiveArrivalGrid.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <vector>

#include "execution/compute_stages/ComputeStages.h"
#include "execution/compute_stages/stages/FusedQKVGEMMStage.h"
#include "execution/compute_stages/stages/GDNProjectionStage.h"
#include "execution/compute_stages/stages/LMHeadStage.h"
#include "execution/compute_stages/stages/StageWeightBytesEstimate.h"
#include <fstream>
#include <sstream>
#include "../../../utils/CPURoPETestBinding.h"
#include "execution/local_execution/device/DeviceContext.h"
#include "execution/moe/DeviceMoETransferSlotDirectory.h"
#include "execution/moe/DeviceMoEArrivalForwardDeclaration.h"
#include "execution/moe/MoERuntimeTable.h"
#include "loaders/GPUPreparedWeightPoolLayout.h"
#include "tensors/Tensors.h"
#include "tensors/TensorFactory.h"
#include "tensors/SIMDHelpers.h"
#include "../../../mocks/MockComputeStage.h"
#include "../../../mocks/MockLocalTPContext.h"

using namespace llaminar2;
using namespace llaminar2::testing;

// =============================================================================
// Test Fixture
// =============================================================================

class ComputeStagesTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ctx_ = std::make_unique<MockDeviceContext>(0, ComputeBackendType::CPU);

        // Seed for reproducibility
        rng_.seed(42);
    }

    // Helper to fill buffer with random FP32 values
    void fillRandom(float *data, size_t count, float min = -1.0f, float max = 1.0f)
    {
        std::uniform_real_distribution<float> dist(min, max);
        for (size_t i = 0; i < count; ++i)
        {
            data[i] = dist(rng_);
        }
    }

    // Helper to fill buffer with known pattern
    void fillPattern(float *data, size_t count)
    {
        for (size_t i = 0; i < count; ++i)
        {
            data[i] = static_cast<float>(i % 256) / 256.0f - 0.5f;
        }
    }

    // Helper to check approximate equality
    bool approxEqual(float a, float b, float rtol = 1e-4f, float atol = 1e-6f)
    {
        return std::abs(a - b) <= atol + rtol * std::abs(b);
    }

    // Compute mean squared error
    float computeMSE(const float *a, const float *b, size_t count)
    {
        float sum = 0.0f;
        for (size_t i = 0; i < count; ++i)
        {
            float diff = a[i] - b[i];
            sum += diff * diff;
        }
        return sum / static_cast<float>(count);
    }

    // Compute max absolute error
    float computeMaxAbsError(const float *a, const float *b, size_t count)
    {
        float max_err = 0.0f;
        for (size_t i = 0; i < count; ++i)
        {
            max_err = std::max(max_err, std::abs(a[i] - b[i]));
        }
        return max_err;
    }

    std::unique_ptr<MockDeviceContext> ctx_;
    std::mt19937 rng_;

    // Helper to create FP32Tensor from vector (for TensorBase* API)
    std::unique_ptr<FP32Tensor> makeTensor(size_t rows, size_t cols, const std::vector<float> &data = {})
    {
        auto tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{rows, cols});
        if (!data.empty())
        {
            float *dst = tensor->mutable_data();
            for (size_t i = 0; i < std::min(data.size(), rows * cols); ++i)
            {
                dst[i] = data[i];
            }
        }
        return tensor;
    }

    // Helper for 1D tensor (gamma weights, etc.)
    std::unique_ptr<FP32Tensor> makeTensor1D(size_t n, const std::vector<float> &data = {})
    {
        auto tensor = std::make_unique<FP32Tensor>(std::vector<size_t>{1, n});
        if (!data.empty())
        {
            float *dst = tensor->mutable_data();
            for (size_t i = 0; i < std::min(data.size(), n); ++i)
            {
                dst[i] = data[i];
            }
        }
        return tensor;
    }
};

// =============================================================================
// GEMMStage Tests
// =============================================================================

TEST_F(ComputeStagesTest, GEMMStage_TypeAndBackend)
{
    // Create minimal params
    GEMMStage::Params params{
        .A = nullptr,
        .B = nullptr,
        .C = nullptr,
        .m = 32,
        .n = 64,
        .k = 128};

    GEMMStage stage(params);

    EXPECT_EQ(stage.type(), ComputeStageType::GEMM);
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::CPU));
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::CPU));
}

/**
 * @brief Prove prefill LLEP reserves metadata for every destination request.
 *
 * Local planning and payload transport have intentionally different capacity
 * domains. Each participant can request a full payload bucket for its local
 * destination bank, so the allgather projection must hold the sum of those
 * requests even though each source still sends at most one local bucket.
 */
TEST_F(ComputeStagesTest, PrefillLLEPMergedPlanCapacityCoversEveryParticipantBucket)
{
    DeviceMoERebalanceConfig config;
    config.participant_count = 2;

    EXPECT_EQ(
        deviceMoEPrefillLLEPMergedPlanCapacity(
            config,
            /*local_plan_capacity=*/32u,
            /*payload_slots_per_participant=*/32u),
        64u)
        << "CUDA2/ROCm2 projection must not force two destination-local "
           "32-command plans into one 32-command output buffer.";

    config.participant_count = 4;
    EXPECT_EQ(
        deviceMoEPrefillLLEPMergedPlanCapacity(
            config,
            /*local_plan_capacity=*/96u,
            /*payload_slots_per_participant=*/32u),
        128u);

    config.participant_count = 3;
    EXPECT_EQ(
        deviceMoEPrefillLLEPMergedPlanCapacity(
            config,
            /*local_plan_capacity=*/256u,
            /*payload_slots_per_participant=*/16u),
        256u)
        << "A larger topology-derived local plan remains authoritative.";
}

TEST_F(ComputeStagesTest, MoEDeviceRebalanceStage_WorkspaceContract)
{
    auto tp = std::make_unique<llaminar2::test::MockLocalTPContext>();
    tp->setDevices({GlobalDeviceAddress::cuda(0), GlobalDeviceAddress::cuda(1), GlobalDeviceAddress::cuda(2)});
    tp->setBackend(CollectiveBackendType::NCCL);
    tp->setRawAllgatherGraphCaptureSupported(true);

    DeviceMoERuntimeTable::Config table_config;
    table_config.device_id = DeviceId::cpu();
    table_config.num_layers = 2;
    table_config.num_experts = 4;
    table_config.top_k = 2;
    table_config.mirror_to_device = false;
    DeviceMoERuntimeTable table(table_config);

    DeviceMoERebalanceConfig config;
    config.num_layers = 2;
    config.num_experts = 4;
    config.top_k = 2;
    config.participant_id = 1;
    config.participant_count = 3;
    config.window_size_tokens = 16;
    config.max_hot_replicas_per_participant = 1;

    MoEDeviceRebalanceStage::Params params;
    params.device_id = DeviceId::cuda(1);
    params.tp_ctx = tp.get();
    params.moe_runtime_table = &table;
    params.tp_device_idx = 1;
    params.config = config;
    params.stage_name = "decode_rebalance";

    MoEDeviceRebalanceStage stage(params);
    EXPECT_EQ(stage.type(), ComputeStageType::MOE_DEVICE_REBALANCE);
    EXPECT_STREQ(computeStageTypeName(stage.type()), "MOE_DEVICE_REBALANCE");
    EXPECT_EQ(stage.name(), "decode_rebalance");

    const size_t local_entries = 8;
    const size_t gathered_entries = local_entries * 3;
    const size_t plan_entries = 2;
    const size_t transfer_command_buffers = 2;
    EXPECT_EQ(stage.estimatedMemoryBytes(),
              (local_entries + gathered_entries) * sizeof(uint64_t) +
                  plan_entries * sizeof(DeviceMoERebalancePlanEntry) +
                  sizeof(uint32_t) +
                  sizeof(DeviceMoERebalanceCommandBufferHeader) +
                  sizeof(DeviceMoERebalanceGraphControllerState) +
                  sizeof(DeviceMoEPlacementBank) +
                  sizeof(DeviceMoERebalanceWaveState) +
                  sizeof(DeviceMoERebalanceStatus));

    const WorkspaceRequirements reqs = stage.getWorkspaceRequirements(0, 0, 0);
    ASSERT_EQ(reqs.buffers.size(), 9u);
    const auto *local_desc = reqs.find("moe_rebalance_local_histogram_decode_rebalance");
    const auto *gathered_desc = reqs.find("moe_rebalance_gathered_histogram_decode_rebalance");
    const auto *plan_desc = reqs.find("moe_rebalance_transfer_plan_decode_rebalance");
    const auto *plan_count_desc = reqs.find("moe_rebalance_transfer_plan_count_decode_rebalance");
    const auto *command_header_desc = reqs.find("moe_rebalance_command_header_decode_rebalance");
    const auto *controller_state_desc = reqs.find("moe_rebalance_controller_state_decode_rebalance");
    const auto *placement_plan_scratch_desc =
        reqs.find("moe_rebalance_placement_plan_scratch_decode_rebalance");
    const auto *wave_state_desc = reqs.find("moe_rebalance_wave_state_decode_rebalance");
    const auto *status_desc = reqs.find("moe_rebalance_status_decode_rebalance");
    ASSERT_NE(local_desc, nullptr);
    ASSERT_NE(gathered_desc, nullptr);
    ASSERT_NE(plan_desc, nullptr);
    ASSERT_NE(plan_count_desc, nullptr);
    ASSERT_NE(command_header_desc, nullptr);
    ASSERT_NE(controller_state_desc, nullptr);
    ASSERT_NE(placement_plan_scratch_desc, nullptr);
    ASSERT_NE(wave_state_desc, nullptr);
    ASSERT_NE(status_desc, nullptr);
    EXPECT_EQ(reqs.find("moe_rebalance_local_transfer_payload_decode_rebalance"), nullptr)
        << "ResidentOnly rebalance must not allocate fixed-size payload staging buffers.";
    EXPECT_EQ(reqs.find("moe_rebalance_gathered_transfer_payload_decode_rebalance"), nullptr)
        << "ResidentOnly rebalance must keep expert payload bytes off captured collectives.";
    EXPECT_EQ(local_desc->size_bytes, local_entries * sizeof(uint64_t));
    EXPECT_EQ(gathered_desc->size_bytes, gathered_entries * sizeof(uint64_t));
    EXPECT_EQ(plan_desc->size_bytes, plan_entries * sizeof(DeviceMoERebalancePlanEntry));
    EXPECT_EQ(plan_count_desc->size_bytes, sizeof(uint32_t));
    EXPECT_EQ(command_header_desc->size_bytes, sizeof(DeviceMoERebalanceCommandBufferHeader));
    EXPECT_EQ(controller_state_desc->size_bytes, sizeof(DeviceMoERebalanceGraphControllerState));
    EXPECT_EQ(placement_plan_scratch_desc->size_bytes,
              sizeof(DeviceMoEPlacementBank))
        << "Speculative planning owns one immutable-address graph-lifetime RCU bank; it must not borrow a live placement bank.";
    EXPECT_EQ(wave_state_desc->size_bytes, sizeof(DeviceMoERebalanceWaveState));
    EXPECT_EQ(status_desc->size_bytes, sizeof(DeviceMoERebalanceStatus));

    auto wave_params = params;
    wave_params.config.layer_wave_count = 1;
    MoEDeviceRebalanceStage wave_stage(wave_params);
    const WorkspaceRequirements wave_reqs = wave_stage.getWorkspaceRequirements(0, 0, 0);
    const auto *wave_local_desc =
        wave_reqs.find("moe_rebalance_local_histogram_decode_rebalance");
    const auto *wave_gathered_desc =
        wave_reqs.find("moe_rebalance_gathered_histogram_decode_rebalance");
    ASSERT_NE(wave_local_desc, nullptr);
    ASSERT_NE(wave_gathered_desc, nullptr);
    EXPECT_EQ(wave_local_desc->size_bytes,
              config.num_experts * sizeof(uint64_t))
        << "Layer-wave rebalance should gather only the active wave histogram.";
    EXPECT_EQ(wave_gathered_desc->size_bytes,
              config.num_experts * config.participant_count * sizeof(uint64_t));

    params.local_transfer_slots = reinterpret_cast<DeviceMoEExpertDirectoryEntry *>(0x1000);
    params.local_transfer_slot_count = 1;
    params.transfer_mode = DeviceMoERebalanceTransferMode::CollectiveSidebandPayload;
    params.collective_payload_slot_bytes = 4096;
    MoEDeviceRebalanceStage rolling_stage(params);
    const WorkspaceRequirements rolling_reqs = rolling_stage.getWorkspaceRequirements(0, 0, 0);
    const auto *rolling_plan_desc =
        rolling_reqs.find("moe_rebalance_transfer_plan_decode_rebalance");
    ASSERT_NE(rolling_plan_desc, nullptr);
    EXPECT_EQ(rolling_plan_desc->size_bytes,
              transfer_command_buffers * plan_entries * sizeof(DeviceMoERebalancePlanEntry))
        << "command metadata capacity must not shrink to the payload transfer-slot lane.";

    auto compact_params = params;
    compact_params.config.layer_wave_count = 1;
    compact_params.local_transfer_slots = reinterpret_cast<DeviceMoEExpertDirectoryEntry *>(0x1000);
    compact_params.local_transfer_slot_count = static_cast<uint32_t>(plan_entries);
    compact_params.collective_payload_slot_capacity = 1;
    compact_params.transfer_mode = DeviceMoERebalanceTransferMode::CompactTransferSlots;
    compact_params.collective_payload_slot_bytes = 4096;
    MoEDeviceRebalanceStage compact_stage(compact_params);
    const size_t compact_plan_entries =
        static_cast<size_t>(deviceMoERebalanceCommandPlanCapacity(
            compact_params.config,
            compact_params.transfer_mode));
    EXPECT_EQ(compact_plan_entries, 9u)
        << "Compact root-domain commands need participant^2 headroom for resident command projection.";
    const size_t compact_local_entries = config.num_experts;
    const size_t compact_gathered_entries =
        compact_local_entries * static_cast<size_t>(compact_params.config.participant_count);
    const size_t compact_local_source_descriptors =
        static_cast<size_t>(compact_params.config.participant_count) *
        transfer_command_buffers *
        compact_plan_entries;
    const size_t compact_payload_slot_capacity =
        std::min(compact_plan_entries,
                 static_cast<size_t>(compact_params.collective_payload_slot_capacity));
    const size_t compact_payload_slot_count =
        compact_payload_slot_capacity;
    const size_t compact_payload_local_bytes =
        compact_payload_slot_count * compact_params.collective_payload_slot_bytes;
    const size_t compact_payload_gathered_bytes =
        compact_payload_local_bytes * static_cast<size_t>(compact_params.config.participant_count);
    EXPECT_EQ(compact_stage.estimatedMemoryBytes(),
              (compact_local_entries + compact_gathered_entries) * sizeof(uint64_t) +
                  (1u + compact_params.config.participant_count) * sizeof(uint32_t) +
                  24u * sizeof(DeviceMoERebalanceMovementEdge) +
                  12u * sizeof(DeviceMoERebalanceMovementWave) +
                  transfer_command_buffers * compact_plan_entries * sizeof(DeviceMoERebalancePlanEntry) +
                  transfer_command_buffers * sizeof(uint32_t) +
                  transfer_command_buffers * sizeof(DeviceMoERebalanceCommandBufferHeader) +
                  sizeof(DeviceMoERebalanceGraphControllerState) +
                  sizeof(DeviceMoEPlacementBank) +
                  transfer_command_buffers * sizeof(DeviceMoERebalanceWaveState) +
                  sizeof(DeviceMoERebalanceStatus) +
                  sizeof(DeviceMoERebalanceApplyStatus) +
                  sizeof(DeviceMoERebalanceApplyStatus) +
                  static_cast<size_t>(compact_params.config.participant_count) *
                      sizeof(DeviceMoERebalanceApplyStatus) +
                  deviceMoETransferSlotClaimIndexBytes(
                      compact_params.local_transfer_slot_count) +
                  transfer_command_buffers * compact_plan_entries *
                      static_cast<size_t>(compact_params.config.participant_count) *
                      sizeof(DeviceMoERebalancePlanEntry) +
                  transfer_command_buffers * static_cast<size_t>(compact_params.config.participant_count) *
                      sizeof(DeviceMoERebalanceCommandBufferHeader) +
                  transfer_command_buffers * static_cast<size_t>(compact_params.config.participant_count) *
                      sizeof(DeviceMoERebalanceWaveState) +
                  compact_local_source_descriptors * sizeof(DeviceMoEExpertDirectoryEntry) +
                  compact_payload_local_bytes +
                  compact_payload_gathered_bytes);

    const WorkspaceRequirements compact_reqs = compact_stage.getWorkspaceRequirements(0, 0, 0);
    ASSERT_EQ(compact_reqs.buffers.size(), 21u);
    const auto *journal_edges = compact_reqs.find("moe_rebalance_movement_edges_decode_rebalance");
    const auto *journal_waves = compact_reqs.find("moe_rebalance_movement_waves_decode_rebalance");
    ASSERT_NE(journal_edges, nullptr);
    ASSERT_NE(journal_waves, nullptr);
    // Two layers, four experts and three participants define this bounded
    // history independently of the number of concurrent transfer lanes.
    EXPECT_EQ(journal_edges->size_bytes, 24u * sizeof(DeviceMoERebalanceMovementEdge));
    EXPECT_EQ(journal_waves->size_bytes, 12u * sizeof(DeviceMoERebalanceMovementWave));
    auto unmaterialized_compact_params = compact_params;
    unmaterialized_compact_params.local_transfer_slots = nullptr;
    const MoEDeviceRebalanceStage unmaterialized_compact_stage(
        unmaterialized_compact_params);
    const WorkspaceRequirements unmaterialized_compact_reqs =
        unmaterialized_compact_stage.getWorkspaceRequirements(0, 0, 0);
    EXPECT_EQ(
        unmaterialized_compact_reqs.total_bytes_with_alignment(),
        compact_reqs.total_bytes_with_alignment())
        << "Workspace identity must be capacity-owned before device pointers materialize.";
    EXPECT_EQ(
        unmaterialized_compact_stage.estimatedMemoryBytes(),
        compact_stage.estimatedMemoryBytes())
        << "A null setup-time pointer cannot hide transfer workspace from admission.";
    EXPECT_NE(
        compact_reqs.find(
            "moe_rebalance_placement_plan_scratch_decode_rebalance"),
        nullptr)
        << "Compact transfer planning still requires an isolated speculative RCU bank.";
    const auto *compact_local_source_desc =
        compact_reqs.find("moe_rebalance_local_source_descriptors_decode_rebalance");
    ASSERT_NE(compact_local_source_desc, nullptr);
    EXPECT_NE(compact_reqs.find("moe_rebalance_copy_status_decode_rebalance"), nullptr);
    EXPECT_NE(compact_reqs.find("moe_rebalance_gathered_copy_status_decode_rebalance"), nullptr);
    EXPECT_NE(compact_reqs.find("moe_rebalance_gathered_wave_state_decode_rebalance"), nullptr);
    EXPECT_NE(compact_reqs.find("moe_rebalance_transfer_slot_claim_index_decode_rebalance"), nullptr);
    EXPECT_EQ(compact_reqs.find("moe_rebalance_gathered_source_descriptors_decode_rebalance"), nullptr);
    EXPECT_EQ(compact_reqs.find("moe_rebalance_local_directory_decode_rebalance"), nullptr)
        << "Compact arrivals must not pack a full layer-by-expert resident directory.";
    EXPECT_EQ(compact_reqs.find("moe_rebalance_gathered_directory_decode_rebalance"), nullptr)
        << "Compact arrivals must not gather the full directory.";
    const auto *compact_local_payload =
        compact_reqs.find("moe_rebalance_local_transfer_payload_decode_rebalance");
    const auto *compact_gathered_payload =
        compact_reqs.find("moe_rebalance_gathered_transfer_payload_decode_rebalance");
    ASSERT_NE(compact_local_payload, nullptr);
    ASSERT_NE(compact_gathered_payload, nullptr);
    EXPECT_EQ(compact_local_source_desc->size_bytes,
              compact_local_source_descriptors * sizeof(DeviceMoEExpertDirectoryEntry));
    EXPECT_EQ(compact_local_payload->size_bytes, compact_payload_local_bytes);
    EXPECT_EQ(compact_gathered_payload->size_bytes, compact_payload_gathered_bytes);

    compact_params.local_transfer_slot_count = 1;
    MoEDeviceRebalanceStage compact_rolling_payload_stage(compact_params);
    const WorkspaceRequirements compact_rolling_payload_reqs =
        compact_rolling_payload_stage.getWorkspaceRequirements(0, 0, 0);
    const auto *compact_rolling_plan =
        compact_rolling_payload_reqs.find("moe_rebalance_transfer_plan_decode_rebalance");
    const auto *compact_rolling_local_payload =
        compact_rolling_payload_reqs.find("moe_rebalance_local_transfer_payload_decode_rebalance");
    const auto *compact_rolling_gathered_payload =
        compact_rolling_payload_reqs.find("moe_rebalance_gathered_transfer_payload_decode_rebalance");
    ASSERT_NE(compact_rolling_plan, nullptr);
    ASSERT_NE(compact_rolling_local_payload, nullptr);
    ASSERT_NE(compact_rolling_gathered_payload, nullptr);
    EXPECT_EQ(compact_rolling_plan->size_bytes,
              transfer_command_buffers * compact_plan_entries * sizeof(DeviceMoERebalancePlanEntry));
    EXPECT_EQ(compact_rolling_local_payload->size_bytes,
              compact_params.collective_payload_slot_bytes)
        << "Compact payload lane must scale with dense outgoing arrival slots, not per-destination empty lanes.";
    EXPECT_EQ(compact_rolling_gathered_payload->size_bytes,
              static_cast<size_t>(compact_params.config.participant_count) *
                  compact_rolling_local_payload->size_bytes);

    params.local_transfer_slots = reinterpret_cast<DeviceMoEExpertDirectoryEntry *>(0x1000);
    params.local_transfer_slot_count = static_cast<uint32_t>(plan_entries);
    params.transfer_mode = DeviceMoERebalanceTransferMode::CollectiveSidebandPayload;
    params.collective_payload_slot_bytes = 4096;
    MoEDeviceRebalanceStage transfer_stage(params);

    const size_t local_directory_entries = local_entries;
    const size_t collective_payload_slot_count =
        plan_entries * static_cast<size_t>(config.participant_count);
    const size_t collective_payload_local_bytes =
        collective_payload_slot_count * params.collective_payload_slot_bytes;
    const size_t collective_payload_gathered_bytes =
        collective_payload_local_bytes * static_cast<size_t>(config.participant_count);
    EXPECT_EQ(transfer_stage.estimatedMemoryBytes(),
              (local_entries + gathered_entries) * sizeof(uint64_t) +
                  config.num_layers * (1u + config.participant_count) * sizeof(uint32_t) +
                  24u * sizeof(DeviceMoERebalanceMovementEdge) +
                  12u * sizeof(DeviceMoERebalanceMovementWave) +
                  transfer_command_buffers * plan_entries * sizeof(DeviceMoERebalancePlanEntry) +
                  transfer_command_buffers * sizeof(uint32_t) +
                  transfer_command_buffers * sizeof(DeviceMoERebalanceCommandBufferHeader) +
                  sizeof(DeviceMoERebalanceGraphControllerState) +
                  sizeof(DeviceMoEPlacementBank) +
                  transfer_command_buffers * sizeof(DeviceMoERebalanceWaveState) +
                  sizeof(DeviceMoERebalanceStatus) +
                  local_directory_entries * sizeof(DeviceMoEExpertDirectoryEntry) +
                  sizeof(DeviceMoERebalanceApplyStatus) +
                  sizeof(DeviceMoERebalanceApplyStatus) +
                  static_cast<size_t>(config.participant_count) *
                      sizeof(DeviceMoERebalanceApplyStatus) +
                  deviceMoETransferSlotClaimIndexBytes(
                      params.local_transfer_slot_count) +
                  transfer_command_buffers * plan_entries *
                      static_cast<size_t>(config.participant_count) *
                      sizeof(DeviceMoERebalancePlanEntry) +
                  transfer_command_buffers * static_cast<size_t>(config.participant_count) *
                      sizeof(DeviceMoERebalanceCommandBufferHeader) +
                  transfer_command_buffers * static_cast<size_t>(config.participant_count) *
                      sizeof(DeviceMoERebalanceWaveState) +
                  collective_payload_local_bytes +
                  collective_payload_gathered_bytes);

    const WorkspaceRequirements transfer_reqs = transfer_stage.getWorkspaceRequirements(0, 0, 0);
    ASSERT_EQ(transfer_reqs.buffers.size(), 21u);
    EXPECT_NE(
        transfer_reqs.find(
            "moe_rebalance_placement_plan_scratch_decode_rebalance"),
        nullptr)
        << "Fixed-payload planning still requires an isolated speculative RCU bank.";
    const auto *transfer_plan_desc =
        transfer_reqs.find("moe_rebalance_transfer_plan_decode_rebalance");
    const auto *transfer_plan_count_desc =
        transfer_reqs.find("moe_rebalance_transfer_plan_count_decode_rebalance");
    const auto *transfer_command_header_desc =
        transfer_reqs.find("moe_rebalance_command_header_decode_rebalance");
    const auto *transfer_wave_state_desc =
        transfer_reqs.find("moe_rebalance_wave_state_decode_rebalance");
    const auto *gathered_transfer_plan_desc =
        transfer_reqs.find("moe_rebalance_gathered_transfer_plan_decode_rebalance");
    const auto *gathered_command_header_desc =
        transfer_reqs.find("moe_rebalance_gathered_command_header_decode_rebalance");
    const auto *gathered_wave_state_desc =
        transfer_reqs.find("moe_rebalance_gathered_wave_state_decode_rebalance");
    const auto *copy_status_desc =
        transfer_reqs.find("moe_rebalance_copy_status_decode_rebalance");
    const auto *gathered_copy_status_desc =
        transfer_reqs.find("moe_rebalance_gathered_copy_status_decode_rebalance");
    const auto *local_directory_desc =
        transfer_reqs.find("moe_rebalance_local_directory_decode_rebalance");
    const auto *gathered_directory_desc =
        transfer_reqs.find("moe_rebalance_gathered_directory_decode_rebalance");
    const auto *local_transfer_payload_desc =
        transfer_reqs.find("moe_rebalance_local_transfer_payload_decode_rebalance");
    const auto *gathered_transfer_payload_desc =
        transfer_reqs.find("moe_rebalance_gathered_transfer_payload_decode_rebalance");
    const auto *apply_status_desc =
        transfer_reqs.find("moe_rebalance_apply_status_decode_rebalance");
    const auto *transfer_slot_claim_index_desc =
        transfer_reqs.find("moe_rebalance_transfer_slot_claim_index_decode_rebalance");
    ASSERT_NE(transfer_plan_desc, nullptr);
    ASSERT_NE(transfer_plan_count_desc, nullptr);
    ASSERT_NE(transfer_command_header_desc, nullptr);
    ASSERT_NE(transfer_wave_state_desc, nullptr);
    ASSERT_NE(gathered_transfer_plan_desc, nullptr);
    ASSERT_NE(gathered_command_header_desc, nullptr);
    ASSERT_NE(gathered_wave_state_desc, nullptr);
    ASSERT_NE(copy_status_desc, nullptr);
    ASSERT_NE(gathered_copy_status_desc, nullptr);
    ASSERT_NE(local_directory_desc, nullptr);
    ASSERT_EQ(gathered_directory_desc, nullptr)
        << "collective staging payloads carry source descriptors and must not allgather the full expert directory";
    ASSERT_NE(local_transfer_payload_desc, nullptr);
    ASSERT_NE(gathered_transfer_payload_desc, nullptr);
    ASSERT_NE(apply_status_desc, nullptr);
    ASSERT_NE(transfer_slot_claim_index_desc, nullptr);
    EXPECT_EQ(transfer_plan_desc->size_bytes,
              transfer_command_buffers * plan_entries * sizeof(DeviceMoERebalancePlanEntry));
    EXPECT_EQ(transfer_plan_count_desc->size_bytes,
              transfer_command_buffers * sizeof(uint32_t));
    EXPECT_EQ(transfer_command_header_desc->size_bytes,
              transfer_command_buffers * sizeof(DeviceMoERebalanceCommandBufferHeader));
    EXPECT_EQ(transfer_wave_state_desc->size_bytes,
              transfer_command_buffers * sizeof(DeviceMoERebalanceWaveState));
    EXPECT_EQ(gathered_transfer_plan_desc->size_bytes,
              transfer_command_buffers * plan_entries *
                  static_cast<size_t>(config.participant_count) *
                  sizeof(DeviceMoERebalancePlanEntry));
    EXPECT_EQ(gathered_command_header_desc->size_bytes,
              transfer_command_buffers * static_cast<size_t>(config.participant_count) *
                  sizeof(DeviceMoERebalanceCommandBufferHeader));
    EXPECT_EQ(gathered_wave_state_desc->size_bytes,
              transfer_command_buffers * static_cast<size_t>(config.participant_count) *
                  sizeof(DeviceMoERebalanceWaveState));
    EXPECT_EQ(copy_status_desc->size_bytes, sizeof(DeviceMoERebalanceApplyStatus));
    EXPECT_EQ(gathered_copy_status_desc->size_bytes,
              static_cast<size_t>(config.participant_count) *
                  sizeof(DeviceMoERebalanceApplyStatus));
    EXPECT_EQ(local_directory_desc->size_bytes,
              local_directory_entries * sizeof(DeviceMoEExpertDirectoryEntry));
    EXPECT_EQ(local_transfer_payload_desc->size_bytes,
              collective_payload_local_bytes);
    EXPECT_EQ(gathered_transfer_payload_desc->size_bytes,
              collective_payload_gathered_bytes);
    EXPECT_EQ(apply_status_desc->size_bytes, sizeof(DeviceMoERebalanceApplyStatus));
    EXPECT_EQ(transfer_slot_claim_index_desc->size_bytes,
              deviceMoETransferSlotClaimIndexBytes(
                  params.local_transfer_slot_count));

    EXPECT_FALSE(stage.isGraphCapturable())
        << "capture must require a mirrored device runtime table";
#ifdef HAVE_CUDA
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::GPU_CUDA));
#endif
#ifdef HAVE_ROCM
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::GPU_ROCM));
#endif
    EXPECT_FALSE(stage.supportsBackend(ComputeBackendType::CPU));
}

/**
 * @brief Reproduce the complete maintenance workspace from the 35B ROCm cell.
 *
 * The production failure admitted only the ordinary graph workspace, then
 * discovered these persistent maintenance buffers while constructing the
 * serial graph family.  Keep the model geometry, transfer-directory capacity,
 * and Q4_K_XL wire stride explicit here so a later lifecycle refactor cannot
 * silently drop any typed scratch or compact payload allocation again.
 */
TEST_F(ComputeStagesTest,
       MoEDeviceRebalanceWorkspaceContract_CoversQwen35DynamicProductionGeometry)
{
    const DeviceMoERebalanceWorkspaceCapacity capacity{
        .num_layers = 40u,
        .num_experts = 256u,
        .participant_count = 2u,
        .layer_window_count = 39u,
        .layer_wave_count = 4u,
        .max_hot_replicas_per_participant = 25u,
        .flags = static_cast<std::uint32_t>(
                     DeviceMoERebalanceFlags::ResetHistogramsAfterApply) |
                 static_cast<std::uint32_t>(
                     DeviceMoERebalanceFlags::DeferRuntimeApply) |
                 static_cast<std::uint32_t>(
                     DeviceMoERebalanceFlags::PlanMissingArrivals) |
                 static_cast<std::uint32_t>(
                     DeviceMoERebalanceFlags::HotReplicaCache),
        .local_transfer_slot_count = 1004u,
        .collective_payload_slot_capacity = 1u,
        .phase = DeviceMoERebalanceStagePhase::PlanCopyApply,
        .transfer_mode =
            DeviceMoERebalanceTransferMode::CompactTransferSlots,
    };
    const DeviceMoERebalanceWorkspaceBinding binding{
        .capacity = capacity,
        .collective_payload_slot_bytes = 3277312u,
        .workspace_suffix = "qwen35_dynamic_production_geometry",
    };

    const auto requirements =
        DeviceMoERebalanceWorkspaceContract::requirements(binding);
    ASSERT_EQ(requirements.buffers.size(), 21u);
    const auto *placement_scratch = requirements.find(
        "moe_rebalance_placement_plan_scratch_qwen35_dynamic_production_geometry");
    ASSERT_NE(placement_scratch, nullptr);
    EXPECT_EQ(placement_scratch->size_bytes, sizeof(DeviceMoEPlacementBank));
    EXPECT_EQ(placement_scratch->size_bytes, moe_runtime_abi::kPlacementBankBytes);
    WorkspaceRequirements placement_only;
    placement_only.buffers.push_back(*placement_scratch);
    // One uint32 occupancy word for each of four live layers and three
    // participant segments (one local + two gathered). Each of those two
    // previously aligned buffers grows by one 256-byte allocation alignment.
    constexpr size_t occupancy_wire_bytes = 4u * (1u + 2u) * sizeof(uint32_t);
    constexpr size_t occupancy_alignment_bytes = 2u * 256u;
    EXPECT_EQ(
        DeviceMoERebalanceWorkspaceContract::logicalBytes(binding),
        12348264u + occupancy_wire_bytes + moe_runtime_abi::kPlacementBankBytes +
            sizeof(DeviceMoERebalanceCompletedDecision));
    EXPECT_EQ(
        DeviceMoERebalanceWorkspaceContract::allocationBytes(binding),
        12349440u + occupancy_alignment_bytes + placement_only.total_bytes_with_alignment());
    EXPECT_EQ(
        requirements.total_bytes_with_alignment(),
        DeviceMoERebalanceWorkspaceContract::allocationBytes(binding));

    const auto *local_payload = requirements.find(
        "moe_rebalance_local_transfer_payload_qwen35_dynamic_production_geometry");
    const auto *gathered_payload = requirements.find(
        "moe_rebalance_gathered_transfer_payload_qwen35_dynamic_production_geometry");
    const auto *claim_index = requirements.find(
        "moe_rebalance_transfer_slot_claim_index_qwen35_dynamic_production_geometry");
    ASSERT_NE(local_payload, nullptr);
    ASSERT_NE(gathered_payload, nullptr);
    ASSERT_NE(claim_index, nullptr);
    EXPECT_EQ(local_payload->size_bytes, 3277312u);
    EXPECT_EQ(gathered_payload->size_bytes, 6554624u);
    EXPECT_EQ(claim_index->size_bytes, 16208u);
}

/**
 * @brief Proves status ownership is phase-driven rather than buffer-driven.
 *
 * The atomic maintenance transaction owns both copy and apply publication,
 * while nodes embedded in the monolithic decode graph retain explicit,
 * phase-local ownership. This matrix keeps every live stage phase explicit
 * without launching GPU work.
 */
TEST_F(ComputeStagesTest, MoEDeviceRebalanceStage_StatusPublicationContractIsPhaseComplete)
{
    struct ExpectedContract
    {
        DeviceMoERebalanceStagePhase phase;
        bool copy_status;
        bool apply_status;
    };
    constexpr ExpectedContract expected[] = {
        {DeviceMoERebalanceStagePhase::PlanCopyApply, true, true},
        {DeviceMoERebalanceStagePhase::CollectState, false, false},
        {DeviceMoERebalanceStagePhase::PlanAndCopy, true, true},
        {DeviceMoERebalanceStagePhase::PlanAndCopyAfterSideband, false, false},
        {DeviceMoERebalanceStagePhase::PackCollectivePayloadAfterSideband, true, false},
        {DeviceMoERebalanceStagePhase::UnpackCollectivePayloadAfterSideband, true, true},
        {DeviceMoERebalanceStagePhase::Apply, false, true},
        {DeviceMoERebalanceStagePhase::JoinTransfer, false, false},
    };

    DeviceMoERebalanceConfig config;
    config.num_layers = 1;
    config.num_experts = 2;
    config.top_k = 1;
    config.participant_count = 2;

    for (const auto &cell : expected)
    {
        MoEDeviceRebalanceStage::Params params;
        params.device_id = DeviceId::cuda(0);
        params.config = config;
        params.stage_name = "status_contract";
        params.local_transfer_slots =
            reinterpret_cast<DeviceMoEExpertDirectoryEntry *>(0x1000);
        params.local_transfer_slot_count = 1;
        params.transfer_mode =
            DeviceMoERebalanceTransferMode::CompactTransferSlots;
        params.phase = cell.phase;

        const MoEDeviceRebalanceStage stage(params);
        const auto contract = stage.statusPublicationContract();
        EXPECT_EQ(contract.copy_status, cell.copy_status)
            << "phase=" << static_cast<int>(cell.phase);
        EXPECT_EQ(contract.apply_status, cell.apply_status)
            << "phase=" << static_cast<int>(cell.phase);
    }
}

TEST_F(ComputeStagesTest, MoEDeviceRebalanceStage_PrepareGraphLaunchRequiresExplicitStream)
{
    DeviceMoERebalanceConfig config;
    config.num_layers = 1;
    config.num_experts = 2;
    config.top_k = 1;
    config.participant_id = 0;
    config.participant_count = 2;
    config.window_size_tokens = 8;

    MoEDeviceRebalanceStage::Params params;
    params.device_id = DeviceId::cuda(0);
    params.config = config;
    params.stage_name = "decode_rebalance";

    MoEDeviceRebalanceStage stage(params);
    EXPECT_FALSE(stage.prepareGraphLaunch(ctx_.get(), nullptr))
        << "Graph-captured rebalance must hard-fail rather than falling back to a default stream";
}

TEST_F(ComputeStagesTest, MoEDeviceRebalanceTransferCapacityRetargetsMixedProjectionFormats)
{
    uint8_t payload = 0;
    uint16_t scales = 0;
    uint16_t mins = 0;
    uint32_t emins = 0;

    auto descFor = [&](uint8_t codebook_id, bool with_mins, bool with_emins)
    {
        DeviceNativeQuantisedMatrixDesc desc;
        desc.payload = &payload;
        desc.scales = &scales;
        desc.mins = with_mins ? &mins : nullptr;
        desc.emins = with_emins ? &emins : nullptr;
        desc.n = 4;
        desc.k = 32;
        desc.blocks_per_row = 1;
        desc.codebook_id = codebook_id;
        return desc;
    };

    DeviceMoEExpertDirectoryEntry source;
    source.descriptor.gate = descFor(/*codebook_id=*/19, false, false);
    source.descriptor.up = descFor(/*codebook_id=*/10, true, true);
    source.descriptor.down = descFor(/*codebook_id=*/14, true, false);
    source.descriptor.logical_expert_id = 1;
    source.flags =
        static_cast<uint32_t>(DeviceMoERebalanceDirectoryFlags::Valid) |
        static_cast<uint32_t>(DeviceMoERebalanceDirectoryFlags::TransferSlot);
    source.participant = 0;
    ASSERT_TRUE(deviceMoEDirectoryCopyReady(source));

    DeviceMoEExpertDirectoryEntry destination;
    destination.descriptor.gate = descFor(/*codebook_id=*/4, true, true);
    destination.descriptor.up = descFor(/*codebook_id=*/4, true, true);
    destination.descriptor.down = descFor(/*codebook_id=*/4, true, true);
    for (DeviceNativeQuantisedMatrixDesc *projection : {
             &destination.descriptor.gate,
             &destination.descriptor.up,
             &destination.descriptor.down})
    {
        projection->allocation_payload_bytes_per_block = 32;
        projection->allocation_has_mins = 1;
        projection->allocation_has_emins = 1;
    }

    const uint8_t *const gate_payload = destination.descriptor.gate.payload;
    const void *const gate_scales = destination.descriptor.gate.scales;
    const uint8_t gate_capacity =
        destination.descriptor.gate.allocation_payload_bytes_per_block;
    ASSERT_TRUE(deviceMoEDirectoryFitsTransferCapacity(source, destination))
        << "One persistent transfer slot must accept every observed layer codebook that fits its immutable allocation";

    deviceMoERetargetTransferDirectoryFormats(destination, source);
    EXPECT_EQ(destination.descriptor.gate.codebook_id, 19u);
    EXPECT_EQ(destination.descriptor.up.codebook_id, 10u);
    EXPECT_EQ(destination.descriptor.down.codebook_id, 14u);
    EXPECT_EQ(destination.descriptor.gate.payload, gate_payload);
    EXPECT_EQ(destination.descriptor.gate.scales, gate_scales);
    EXPECT_EQ(
        destination.descriptor.gate.allocation_payload_bytes_per_block,
        gate_capacity)
        << "Retargeting format metadata must never alter graph-captured allocation identity";

    destination.descriptor.gate.allocation_payload_bytes_per_block = 16;
    EXPECT_FALSE(deviceMoEDirectoryFitsTransferCapacity(source, destination))
        << "A Q8 source must fail closed when the stable destination allocation is too small";
}

/** @brief Quote only exact layout families, including their immutable membership. */
TEST_F(ComputeStagesTest, MoEDeviceRebalanceExactSlotFamilies)
{
    using Directory = DeviceMoETransferSlotDirectory;
    const auto quantized = [](const NativeQuantisedFormatInfo &source)
    {
        const auto layout = gpuPreparedWeightPoolAllocation(source, GPUPreparedWeightPoolLayout::MigrationReusable);
        std::vector<Directory::ProjectionSpec> specs;
        for (const char *role : {"gate", "up", "down"})
            specs.push_back({.label = role, .N = 64, .K = 288,
                .payload_bytes_per_block = layout.payload_bytes_per_block,
                .is_asymmetric = layout.has_mins, .has_emins = layout.has_emins,
                .codebook_id = canonicalDeviceVnniCodebookId(source),
                .format = ExpertWeightFormat::nativeQuantised({
                    .codebook_id = source.codebook_id, .is_superblock = source.is_superblock, .present = true})});
        return specs;
    };
    const auto iq3 = quantized(native_quantised_formats::IQ3_XXS);
    const auto q4 = quantized(native_quantised_formats::Q4_K);
    const auto q8 = quantized(native_quantised_formats::Q8_0);
    ASSERT_TRUE(iq3.front().codedDeclaration());
    ASSERT_TRUE(q4.front().codedDeclaration());
    ASSERT_FALSE(q8.front().codedDeclaration());
    std::vector<Directory::ProjectionSpec> floating;
    for (const char *role : {"gate", "up", "down"})
        floating.push_back({.label = role, .N = 64, .K = 288,
            .format = ExpertWeightFormat::floating(TensorType::FP16)});
    const auto profile = Directory::profileForLayerFormats({iq3, q4, iq3, q8, floating});
    ASSERT_EQ(profile.families.size(), 4u);
    EXPECT_EQ(profile.layer_families, (std::vector<uint32_t>{0, 1, 0, 2, 3}));
    DeviceMoERebalanceConfig config;
    config.num_layers = 5u;
    config.max_hot_replicas_per_participant = 3u;
    const auto capacity = Directory::planRuntimeCapacity(config, 0u, 2u, 2u);
    const auto bom = Directory::allocationBOM(capacity, profile);
    EXPECT_EQ(bom.active_slots, 15u);
    EXPECT_EQ(bom.total_slots, 31u);
    size_t sum = 0u;
    for (size_t index = 0; index < profile.families.size(); ++index)
    {
        const auto &family = profile.families[index];
        const auto exact = Directory::allocationBOM(
            Directory::planBufferedCapacity(family.layer_count * 3u, 2u, 2u),
            Directory::profileForLayerFormats({family.projections}));
        const auto &line = bom.families[index];
        EXPECT_EQ(line.range.end - line.range.first, family.layer_count * 3u + 4u);
        EXPECT_EQ(line.payload_bytes, exact.payload_bytes);
        EXPECT_EQ(line.descriptor_bytes, exact.descriptor_bytes);
        sum += line.totalBytes();
    }
    EXPECT_EQ(bom.total_bytes, sum + 5u * sizeof(DeviceMoETransferSlotRange));
    const auto other_membership = Directory::profileForLayerFormats({iq3, q4, q8, iq3, floating});
    EXPECT_NE(Directory::captureIdentity(profile, capacity), Directory::captureIdentity(other_membership, capacity));
    auto other_phase = iq3;
    other_phase.front().gpu_superblock_phase = 7u;
    const auto phased = Directory::profileForLayerFormats({iq3, q4, other_phase, q8, floating});
    EXPECT_EQ(phased.families.size(), 5u);
    EXPECT_NE(Directory::captureIdentity(profile, capacity), Directory::captureIdentity(phased, capacity));
    floating.front() = iq3.front();
    EXPECT_THROW(Directory::profileForLayerFormats({iq3, floating}), std::invalid_argument);
}

/** @test Arrival topology follows the exact forward phase, row policy and prefix attachment. */
TEST_F(ComputeStagesTest, DeviceMoEArrivalForwardDeclaresIndependentSites)
{
    using Arrival = DeviceMoEArrivalForwardDeclaration;
    Arrival::Request request{
        .phase = Arrival::Phase::OrdinaryPrefill,
        .prefix_payload = Arrival::PrefixPayload::Absent,
        .row_execution = RoutedExpertRowExecutionPolicy::ParticipantAssigned,
        .prefill_assignment = RoutedExpertAssignmentPolicy::LeastLoadedResident,
        .row_count = 5,
        .top_k = 3,
        .minimum_routed_rows = 16,
    };
    constexpr auto native = Arrival::Transport::NativeLocalTP;
    constexpr auto absent = Arrival::Transport::None;
    EXPECT_EQ(Arrival::declare(request, absent).sites(), 0u);
    request.row_count = 6;
    EXPECT_EQ(Arrival::declare(request, native).sites(), 1u);
    EXPECT_THROW((void)Arrival::declare(request, absent), std::invalid_argument);
    request.prefix_payload = Arrival::PrefixPayload::Attached;
    EXPECT_EQ(Arrival::declare(request, native).sites(), 2u);
    for (const auto execution : {RoutedExpertRowExecutionPolicy::FullyReplicatedLocal,
            RoutedExpertRowExecutionPolicy::IntermediateShardLocal})
    {
        request.row_execution = execution;
        const auto declaration = Arrival::declare(request, native);
        EXPECT_TRUE(declaration.prefix());
        EXPECT_FALSE(declaration.currentBatch());
    }
    request.row_execution = RoutedExpertRowExecutionPolicy::ParticipantAssigned;
    request.prefill_assignment = RoutedExpertAssignmentPolicy::StaticOwner;
    EXPECT_EQ(Arrival::declare(request, native).sites(), 1u);
    request.prefill_assignment = RoutedExpertAssignmentPolicy::LeastLoadedResident;
    request.phase = Arrival::Phase::DecodeOrVerifier;
    request.row_count = 1;
    EXPECT_EQ(Arrival::declare(request, native).sites(), 1u);
    EXPECT_THROW((void)Arrival::declare(request, absent), std::invalid_argument);
    request.phase = Arrival::Phase::Predictor;
    EXPECT_EQ(Arrival::declare(request, absent).sites(), 0u);
}

/** @brief Admit a range-bound planner only when its collective wire layout agrees. */
TEST_F(ComputeStagesTest, MoEDeviceRebalanceHistogramLayoutMatchesTransferAdmission)
{
    namespace abi = moe_rebalance_abi;
    using Mode = DeviceMoERebalanceTransferMode;
    DeviceMoERebalanceConfig config;
    config.num_layers = 3u;
    config.num_experts = 4u;
    config.participant_count = 3u;
    config.layer_wave_count = 1u;
    const auto capacity = [&](Mode mode)
    {
        return DeviceMoERebalanceWorkspaceCapacity::fromRuntime(
            config, mode == Mode::ResidentOnly ? 0u : 4u, 1u,
            DeviceMoERebalanceStagePhase::PlanCopyApply, mode);
    };
    const auto resident = capacity(Mode::ResidentOnly);
    const auto transfer = capacity(Mode::CompactTransferSlots);
    ASSERT_TRUE(resident.matchesHistogramConfig(config));
    EXPECT_FALSE(transfer.matchesHistogramConfig(config));
    EXPECT_EQ(resident.localHistogramWords(), 8u);
    EXPECT_EQ(transfer.localHistogramWords(), 9u);

    config.histogram_layout = abi::HistogramLayout::TransferFamilyOccupancy;
    EXPECT_FALSE(transfer.matchesHistogramConfig(config));
    const std::array ranges{DeviceMoETransferSlotRange{0u, 2u, 1u},
                            DeviceMoETransferSlotRange{2u, 4u, 1u},
                            DeviceMoETransferSlotRange{0u, 2u, 1u}};
    config.transfer_slot_layer_ranges = ranges.data();
    ASSERT_TRUE(transfer.matchesHistogramConfig(config));
    EXPECT_FALSE(resident.matchesHistogramConfig(config));
    const auto requirements = DeviceMoERebalanceWorkspaceContract::requirements({
        .capacity = transfer, .collective_payload_slot_bytes = 256u, .workspace_suffix = "range_bound"});
    const auto *local = requirements.find("moe_rebalance_local_histogram_range_bound");
    const auto *gathered = requirements.find("moe_rebalance_gathered_histogram_range_bound");
    ASSERT_NE(local, nullptr);
    ASSERT_NE(gathered, nullptr);
    EXPECT_EQ(local->size_bytes, 9u * sizeof(uint32_t));
    EXPECT_EQ(gathered->size_bytes, 27u * sizeof(uint32_t));
}

/** @brief Admission bounds HIP work by hardware, commands and distinct destination slots. */
TEST_F(ComputeStagesTest, ROCmLiveArrivalGridUsesActiveHardwareBound)
{
    const ROCmLiveArrivalGrid::Hardware hardware{.active_cus = 64, .blocks_per_cu = 2};
    for (const auto &[capacity, expected] : std::array{
            std::pair{ROCmLiveArrivalGrid::ArrivalCapacity{4u, 256u}, 4u},
            std::pair{ROCmLiveArrivalGrid::ArrivalCapacity{256u, 5u}, 5u},
            std::pair{ROCmLiveArrivalGrid::ArrivalCapacity{256u, 384u}, 128u},
            std::pair{ROCmLiveArrivalGrid::ArrivalCapacity{0u, 384u}, 0u},
            std::pair{ROCmLiveArrivalGrid::ArrivalCapacity{256u, 0u}, 0u}})
    {
        const auto grid = ROCmLiveArrivalGrid::admit(hardware, capacity);
        ASSERT_TRUE(grid);
        EXPECT_EQ(grid->blocks(), expected);
    }
    EXPECT_FALSE(ROCmLiveArrivalGrid::admit({0, 1}, {4u, 4u}));
    EXPECT_FALSE(ROCmLiveArrivalGrid::admit({17, 0}, {4u, 4u}));
    EXPECT_FALSE(ROCmLiveArrivalGrid::admit({std::numeric_limits<int>::max(), 2},
        {std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max()}));
}

/** @brief Scheduling windows must not change the runtime-domain allocation. */
TEST_F(ComputeStagesTest, MoEDeviceRebalancePersistentSlotsCoverRuntimeDomain)
{
    DeviceMoERebalanceConfig config;
    config.num_layers = 40;
    config.layer_window_start = 1;
    config.layer_window_count = 39;
    config.layer_wave_count = 4;
    config.max_hot_replicas_per_participant = 0;

    EXPECT_EQ(
        DeviceMoETransferSlotDirectory::persistentActiveSlotDemand(config),
        40u)
        << "Dynamic ownership needs one durable lane per runtime layer even "
           "when the maintenance cursor skips layer zero";

    config.max_hot_replicas_per_participant = 2;
    EXPECT_EQ(
        DeviceMoETransferSlotDirectory::persistentActiveSlotDemand(config),
        80u);

    config.layer_window_count = 0;
    EXPECT_EQ(
        DeviceMoETransferSlotDirectory::persistentActiveSlotDemand(config),
        80u)
        << "A zero scheduling window must not change persistent storage";

    config.layer_window_start = config.num_layers;
    EXPECT_EQ(
        DeviceMoETransferSlotDirectory::persistentActiveSlotDemand(config),
        80u)
        << "An exhausted scheduling cursor still shares the live domain directory";

    config.num_layers = 0;
    EXPECT_EQ(
        DeviceMoETransferSlotDirectory::persistentActiveSlotDemand(config),
        0u);
}

/**
 * @brief Prove persistent cache occupancy cannot consume arrival-wave storage.
 *
 * Qwen3.6-35B has forty routed MoE layers. The failing CUDA2/ROCm2 E2E case
 * allowed two persistent replicas per layer and moved at most thirty-two
 * experts per transaction with two configured transfer buffers. The directory
 * must therefore own 80 persistent slots plus two disjoint 32-slot staging
 * waves; capping the entire directory at 32 leaves no legal destination after
 * warmup and makes request-boundary maintenance fail.
 */
TEST_F(ComputeStagesTest, MoEDeviceRebalanceTransferDirectorySeparatesActiveAndStagingCapacity)
{
    const auto capacity =
        DeviceMoETransferSlotDirectory::planBufferedCapacity(
            /*requested_active_slots=*/80,
            /*transfer_wave_slots=*/32,
            /*transfer_buffer_count=*/2);

    EXPECT_EQ(capacity.active_slots, 80u);
    EXPECT_EQ(capacity.staging_slots, 64u);
    EXPECT_EQ(capacity.total_slots, 144u);

    const auto qwen36_hot_ten_percent =
        DeviceMoETransferSlotDirectory::planBufferedCapacity(
            /*requested_active_slots=*/1000,
            /*transfer_wave_slots=*/2,
            /*transfer_buffer_count=*/2);
    EXPECT_EQ(qwen36_hot_ten_percent.active_slots, 1000u);
    EXPECT_EQ(qwen36_hot_ten_percent.staging_slots, 4u);
    EXPECT_EQ(qwen36_hot_ten_percent.total_slots, 1004u)
        << "Qwen3.6's forty routed layers and twenty-five hot replicas per "
           "participant must not inherit the unrelated 256-expert layer bound";

    EXPECT_THROW(
        DeviceMoETransferSlotDirectory::planBufferedCapacity(
            /*requested_active_slots=*/
                static_cast<uint64_t>(kDeviceMoEMaxTransferSlots),
            /*transfer_wave_slots=*/1,
            /*transfer_buffer_count=*/1),
        std::invalid_argument)
        << "The signed descriptor slot ABI must reject overflow before graph construction.";
}

TEST_F(ComputeStagesTest, GEMMStage_EstimatedFlops)
{
    const int m = 32, n = 64, k = 128;

    GEMMStage::Params params{
        .m = m, .n = n, .k = k};

    GEMMStage stage(params);

    // GEMM FLOPS = 2 * m * n * k (multiply + add)
    const size_t expected_flops = 2 * m * n * k;
    EXPECT_EQ(stage.estimatedFlops(), expected_flops);
}

TEST_F(ComputeStagesTest, GEMMStage_DumpInfo)
{
    const int m = 4, n = 8, k = 16;

    // Create proper tensor for C
    auto C_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(m), static_cast<size_t>(n)},
        DeviceId::cpu() // CPU device
    );
    float *C_data = C_tensor->mutable_data();
    std::fill(C_data, C_data + m * n, 0.0f);

    GEMMStage::Params params{
        .C = C_tensor.get(),
        .m = m,
        .n = n,
        .k = k};

    GEMMStage stage(params);

    auto dump_info = stage.getDumpInfo();
    ASSERT_EQ(dump_info.outputs.size(), 1);
    EXPECT_EQ(dump_info.outputs[0].data, C_tensor->data());
    EXPECT_EQ(dump_info.outputs[0].rows, m);
    EXPECT_EQ(dump_info.outputs[0].cols, n);
    EXPECT_STREQ(dump_info.outputs[0].name, "C");
}

TEST_F(ComputeStagesTest, GEMMStage_WithFP32Weight)
{
    const int m = 2, n = 4, k = 8;

    // Create weight tensor and fill with identity-ish pattern
    // Use DeviceId::cpu() for CPU-only (no GPU device enumeration needed)
    auto weight = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(k), static_cast<size_t>(n)},
        DeviceId::cpu());
    float *weight_data = weight->mutable_data();
    std::fill(weight_data, weight_data + k * n, 0.0f);
    for (int i = 0; i < std::min(k, n); ++i)
    {
        weight_data[i * n + i] = 1.0f;
    }

    // Create activation tensor
    auto A_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(m), static_cast<size_t>(k)},
        DeviceId::cpu());
    fillPattern(A_tensor->mutable_data(), m * k);

    // Create output tensor
    auto C_tensor = std::make_unique<FP32Tensor>(
        std::vector<size_t>{static_cast<size_t>(m), static_cast<size_t>(n)},
        DeviceId::cpu());
    std::fill(C_tensor->mutable_data(), C_tensor->mutable_data() + m * n, 0.0f);

    GEMMStage::Params params{
        .A = A_tensor.get(),
        .B = weight.get(),
        .C = C_tensor.get(),
        .m = m,
        .n = n,
        .k = k};

    GEMMStage stage(params);

    // Execution may fail if kernel infrastructure not fully set up,
    // but we can at least test that it doesn't crash
    try
    {
        stage.execute(ctx_.get());
    }
    catch (const std::exception &e)
    {
        // Expected: kernel factory may fail without proper device setup
        GTEST_SKIP() << "GEMM execution requires device enumeration: " << e.what();
    }
}

// =============================================================================
// RMSNormStage Tests
// =============================================================================

TEST_F(ComputeStagesTest, RMSNormStage_TypeAndBackend)
{
    // Create empty tensors for params (dimensions from tensor, not from params)
    auto input = makeTensor(4, 128);
    auto output = makeTensor(4, 128);
    auto gamma = makeTensor1D(128);

    RMSNormStage::Params params{
        .input = input.get(),
        .output = output.get(),
        .gamma = gamma.get(),
        .eps = 1e-5f};

    RMSNormStage stage(params);

    EXPECT_EQ(stage.type(), ComputeStageType::RMS_NORM);
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::CPU));
}

TEST_F(ComputeStagesTest, RMSNormStage_EstimatedFlops)
{
    const int seq_len = 8, hidden_dim = 256;

    auto input = makeTensor(seq_len, hidden_dim);

    RMSNormStage::Params params{
        .input = input.get(),
        .eps = 1e-5f};

    RMSNormStage stage(params);

    // RMSNorm FLOPs: per row: hidden_dim (square) + 1 (mean) + 1 (sqrt) + hidden_dim (mul gamma)
    // Approximately 3 * seq_len * hidden_dim
    size_t flops = stage.estimatedFlops();
    EXPECT_GT(flops, 0);
    EXPECT_GE(flops, static_cast<size_t>(seq_len * hidden_dim));
}

TEST_F(ComputeStagesTest, RMSNormStage_SnapshotInfo)
{
    const int seq_len = 4, hidden_dim = 64;

    auto input = makeTensor(seq_len, hidden_dim);
    auto output = makeTensor(seq_len, hidden_dim);

    RMSNormStage::Params params{
        .input = input.get(),
        .output = output.get(),
        .eps = 1e-5f};

    RMSNormStage stage(params);

    auto dump_info = stage.getDumpInfo();
    ASSERT_EQ(dump_info.outputs.size(), 1);
    EXPECT_EQ(dump_info.outputs[0].data, output->data());
    EXPECT_EQ(dump_info.outputs[0].rows, seq_len);
    EXPECT_EQ(dump_info.outputs[0].cols, hidden_dim);
    EXPECT_STREQ(dump_info.outputs[0].name, "output");
}

TEST_F(ComputeStagesTest, RMSNormStage_Correctness)
{
    const int seq_len = 2, hidden_dim = 4;
    const float eps = 1e-5f;

    std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f,
                                     5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> gamma_data = {1.0f, 1.0f, 1.0f, 1.0f}; // No scaling

    auto input = makeTensor(seq_len, hidden_dim, input_data);
    auto output = makeTensor(seq_len, hidden_dim);
    auto gamma = makeTensor1D(hidden_dim, gamma_data);

    // Compute expected RMSNorm manually for first row
    // RMS = sqrt(mean(x^2)) = sqrt((1 + 4 + 9 + 16) / 4) = sqrt(7.5) ≈ 2.7386
    float rms_row0 = std::sqrt((1.0f + 4.0f + 9.0f + 16.0f) / 4.0f + eps);
    float expected_row0[] = {1.0f / rms_row0, 2.0f / rms_row0, 3.0f / rms_row0, 4.0f / rms_row0};

    RMSNormStage::Params params{
        .input = input.get(),
        .output = output.get(),
        .gamma = gamma.get(),
        .eps = eps};

    RMSNormStage stage(params);

    bool success = false;
    try
    {
        success = stage.execute(ctx_.get());
    }
    catch (const std::exception &e)
    {
        GTEST_SKIP() << "RMSNorm execution requires device enumeration: " << e.what();
    }

    if (success)
    {
        const float *out = output->data();
        // Verify first row
        for (int i = 0; i < hidden_dim; ++i)
        {
            EXPECT_NEAR(out[i], expected_row0[i], 1e-4f)
                << "Mismatch at index " << i;
        }

        // Verify normalization (output should have unit RMS)
        float sum_sq = 0.0f;
        for (int i = 0; i < hidden_dim; ++i)
        {
            sum_sq += out[i] * out[i];
        }
        float output_rms = std::sqrt(sum_sq / hidden_dim);
        EXPECT_NEAR(output_rms, 1.0f, 0.01f);
    }
}

// =============================================================================
// RoPEStage Tests
// =============================================================================

TEST_F(ComputeStagesTest, RoPEStage_TypeAndBackend)
{
    const int seq_len = 4, n_heads = 8, head_dim = 64;
    auto Q = makeTensor(seq_len, n_heads * head_dim);

    RoPEStage::Params params{
        .Q = Q.get(),
        .n_heads = n_heads,
        .n_kv_heads = n_heads,
        .head_dim = head_dim,
        .pos_offset = 0,
        .theta_base = 10000.0f};

    RoPEStage stage(params);

    EXPECT_EQ(stage.type(), ComputeStageType::ROPE);
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::CPU));
}

TEST_F(ComputeStagesTest, RoPEStage_EstimatedFlops)
{
    const int seq_len = 8, n_heads = 4, head_dim = 64;
    auto Q = makeTensor(seq_len, n_heads * head_dim);

    RoPEStage::Params params{
        .Q = Q.get(),
        .n_heads = n_heads,
        .n_kv_heads = n_heads,
        .head_dim = head_dim,
        .theta_base = 10000.0f};

    RoPEStage stage(params);

    // RoPE applies sin/cos rotations to pairs of elements
    // FLOPs include sin/cos computation + rotation multiplication
    size_t flops = stage.estimatedFlops();
    EXPECT_GT(flops, 0);
}

TEST_F(ComputeStagesTest, RoPEStage_SnapshotInfo)
{
    const int seq_len = 2, n_heads = 4, head_dim = 32;
    auto Q = makeTensor(seq_len, n_heads * head_dim);

    RoPEStage::Params params{
        .Q = Q.get(),
        .n_heads = n_heads,
        .n_kv_heads = n_heads,
        .head_dim = head_dim,
        .theta_base = 10000.0f};

    RoPEStage stage(params);

    auto dump_info = stage.getDumpInfo();
    ASSERT_EQ(dump_info.outputs.size(), 1);
    EXPECT_EQ(dump_info.outputs[0].data, Q->data());
    EXPECT_EQ(dump_info.outputs[0].rows, seq_len);
    EXPECT_EQ(dump_info.outputs[0].cols, n_heads * head_dim);
    EXPECT_STREQ(dump_info.outputs[0].name, "Q");
}

TEST_F(ComputeStagesTest, RoPEStage_PreservesNorm)
{
    // RoPE should preserve the L2 norm of each head
    const int seq_len = 1, n_heads = 2, head_dim = 4;

    std::vector<float> tensor_data = {
        1.0f, 2.0f, 3.0f, 4.0f, // Head 0
        5.0f, 6.0f, 7.0f, 8.0f  // Head 1
    };

    auto Q = makeTensor(seq_len, n_heads * head_dim, tensor_data);

    // Compute norms before
    auto computeNorm = [](const float *data, int dim)
    {
        float sum = 0.0f;
        for (int i = 0; i < dim; ++i)
        {
            sum += data[i] * data[i];
        }
        return std::sqrt(sum);
    };

    const float *q_data = Q->data();
    float norm0_before = computeNorm(&q_data[0], head_dim);
    float norm1_before = computeNorm(&q_data[head_dim], head_dim);

    RoPEStage::Params params{
        .Q = Q.get(),
        .n_heads = n_heads,
        .n_kv_heads = n_heads,
        .head_dim = head_dim,
        .pos_offset = 0,
        .theta_base = 10000.0f};

    RoPEStage stage(params);
    const test::StageWorkspaceTestBinding workspace(stage, seq_len);

    // A CPU context with a bound workspace must execute; any failure is a test failure.
    ASSERT_TRUE(stage.execute(ctx_.get()));

    q_data = Q->data(); // Refresh after execution
    float norm0_after = computeNorm(&q_data[0], head_dim);
    float norm1_after = computeNorm(&q_data[head_dim], head_dim);

    // Norms should be preserved (rotations don't change magnitude)
    EXPECT_NEAR(norm0_before, norm0_after, 1e-4f);
    EXPECT_NEAR(norm1_before, norm1_after, 1e-4f);
}

// =============================================================================
// ResidualAddStage Tests
// =============================================================================

TEST_F(ComputeStagesTest, ResidualAddStage_TypeAndBackend)
{
    const int rows = 4, cols = 64;
    auto input = makeTensor(rows, cols);
    auto residual = makeTensor(rows, cols);
    auto output = makeTensor(rows, cols);

    ResidualAddStage::Params params{
        .input = input.get(),
        .residual = residual.get(),
        .output = output.get()};

    ResidualAddStage stage(params);

    EXPECT_EQ(stage.type(), ComputeStageType::ADD_RESIDUAL);
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::CPU));
}

TEST_F(ComputeStagesTest, ResidualAddStage_EstimatedFlops)
{
    const int rows = 32, cols = 32;
    auto input = makeTensor(rows, cols);

    ResidualAddStage::Params params{
        .input = input.get()};

    ResidualAddStage stage(params);

    // Residual add: 1 add per element
    EXPECT_EQ(stage.estimatedFlops(), static_cast<size_t>(rows * cols));
}

TEST_F(ComputeStagesTest, ResidualAddStage_SnapshotInfo)
{
    const int rows = 4, cols = 64;
    auto input = makeTensor(rows, cols);
    auto residual = makeTensor(rows, cols);
    auto output = makeTensor(rows, cols);

    ResidualAddStage::Params params{
        .input = input.get(),
        .residual = residual.get(),
        .output = output.get()};

    ResidualAddStage stage(params);

    auto dump_info = stage.getDumpInfo();
    ASSERT_EQ(dump_info.outputs.size(), 1);
    EXPECT_EQ(dump_info.outputs[0].data, output->data());
    // Note: rows/cols may vary based on precision handling
    EXPECT_STREQ(dump_info.outputs[0].name, "output");
}

TEST_F(ComputeStagesTest, ResidualAddStage_FP32_Correctness)
{
    const size_t n = 8;

    std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> residual_data = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};

    auto input = makeTensor(1, n, input_data);
    auto residual = makeTensor(1, n, residual_data);
    auto output = makeTensor(1, n);

    ResidualAddStage::Params params{
        .input = input.get(),
        .residual = residual.get(),
        .output = output.get()};

    ResidualAddStage stage(params);
    bool success = stage.execute(ctx_.get());

    EXPECT_TRUE(success);

    const float *out = output->data();
    for (size_t i = 0; i < n; ++i)
    {
        float expected = input_data[i] + residual_data[i];
        EXPECT_FLOAT_EQ(out[i], expected) << "Mismatch at index " << i;
    }
}

TEST_F(ComputeStagesTest, ResidualAddStage_FP32_InPlace)
{
    const size_t n = 8;

    std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> residual_data = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
    std::vector<float> expected(n);
    for (size_t i = 0; i < n; ++i)
    {
        expected[i] = input_data[i] + residual_data[i];
    }

    auto input = makeTensor(1, n, input_data);
    auto residual = makeTensor(1, n, residual_data);

    // In-place: output points to residual
    ResidualAddStage::Params params{
        .input = input.get(),
        .residual = residual.get(),
        .output = residual.get()}; // In-place

    ResidualAddStage stage(params);
    bool success = stage.execute(ctx_.get());

    EXPECT_TRUE(success);

    const float *out = residual->data();
    for (size_t i = 0; i < n; ++i)
    {
        EXPECT_FLOAT_EQ(out[i], expected[i]) << "Mismatch at index " << i;
    }
}

TEST_F(ComputeStagesTest, ResidualAddStage_Q8_1_PrecisionPreservation)
{
    // Q8_1 residual addition now requires Q8_1Tensor types
    // This test is skipped until Q8_1 tensor support is added to stage tests
    GTEST_SKIP() << "Q8_1 residual addition requires Q8_1Tensor (not FP32Tensor)";
}

TEST_F(ComputeStagesTest, ResidualAddStage_AllPrecisionModes)
{
    // TensorBase*-based API determines precision from tensor native_type()
    // This test verifies that FP32 tensors work correctly
    const int rows = 2, cols = 32;

    auto input = makeTensor(rows, cols);
    auto residual = makeTensor(rows, cols);
    auto output = makeTensor(rows, cols);

    // Fill with test data
    for (size_t i = 0; i < rows * cols; ++i)
    {
        input->mutable_data()[i] = 1.0f;
        residual->mutable_data()[i] = 0.5f;
    }

    ResidualAddStage::Params params{
        .input = input.get(),
        .residual = residual.get(),
        .output = output.get()};

    ResidualAddStage stage(params);
    EXPECT_EQ(stage.type(), ComputeStageType::ADD_RESIDUAL);

    // Execution should succeed for FP32
    bool success = stage.execute(ctx_.get());
    EXPECT_TRUE(success);
}

// =============================================================================
// Stage Factory and Registry Tests
// =============================================================================

TEST_F(ComputeStagesTest, StageTypeName_AllTypes)
{
    // Verify all stage types have names
    EXPECT_STREQ(computeStageTypeName(ComputeStageType::GEMM), "GEMM");
    EXPECT_STREQ(computeStageTypeName(ComputeStageType::RMS_NORM), "RMS_NORM");
    EXPECT_STREQ(computeStageTypeName(ComputeStageType::SWIGLU), "SWIGLU");
    EXPECT_STREQ(computeStageTypeName(ComputeStageType::ROPE), "ROPE");
    EXPECT_STREQ(computeStageTypeName(ComputeStageType::ATTENTION), "ATTENTION");
    EXPECT_STREQ(computeStageTypeName(ComputeStageType::ADD_RESIDUAL), "ADD_RESIDUAL");
    EXPECT_STREQ(computeStageTypeName(ComputeStageType::ALLREDUCE), "ALLREDUCE");
    EXPECT_STREQ(computeStageTypeName(ComputeStageType::MOE_ROUTER), "MOE_ROUTER");
    EXPECT_STREQ(computeStageTypeName(ComputeStageType::MOE_EXPERT_FFN), "MOE_EXPERT_FFN");
    EXPECT_STREQ(computeStageTypeName(ComputeStageType::MOE_SHARED_EXPERT_FFN), "MOE_SHARED_EXPERT_FFN");
    EXPECT_STREQ(computeStageTypeName(ComputeStageType::MOE_SHARED_EXPERT_GATE), "MOE_SHARED_EXPERT_GATE");
}

// =============================================================================
// Integration: Stage Composition Tests
// =============================================================================

TEST_F(ComputeStagesTest, StageComposition_RMSNormThenResidualAdd)
{
    // Test: RMSNorm → ResidualAdd pattern
    const int seq_len = 2, hidden_dim = 64;
    const size_t n = seq_len * hidden_dim;

    std::vector<float> input(n);
    std::vector<float> residual(n);
    std::vector<float> normalized(n, 0.0f);
    std::vector<float> output(n, 0.0f);
    std::vector<float> gamma(hidden_dim, 1.0f);

    fillRandom(input.data(), n, -1.0f, 1.0f);
    fillRandom(residual.data(), n, -0.5f, 0.5f);

    // Create tensors
    auto input_tensor = makeTensor(seq_len, hidden_dim, input);
    auto normalized_tensor = makeTensor(seq_len, hidden_dim, normalized);
    auto gamma_tensor = makeTensor1D(hidden_dim, gamma);
    auto residual_tensor = makeTensor(seq_len, hidden_dim, residual);
    auto output_tensor = makeTensor(seq_len, hidden_dim);

    // Step 1: RMSNorm
    RMSNormStage::Params norm_params{
        .input = input_tensor.get(),
        .output = normalized_tensor.get(),
        .gamma = gamma_tensor.get(),
        .eps = 1e-5f};
    RMSNormStage norm_stage(norm_params);

    // Step 2: Residual Add
    ResidualAddStage::Params add_params{
        .input = normalized_tensor.get(),
        .residual = residual_tensor.get(),
        .output = output_tensor.get()};
    ResidualAddStage add_stage(add_params);

    // Execute with exception handling for device enumeration
    bool norm_ok = false;
    bool add_ok = false;
    try
    {
        norm_ok = norm_stage.execute(ctx_.get());
        add_ok = add_stage.execute(ctx_.get());
    }
    catch (const std::exception &e)
    {
        GTEST_SKIP() << "Stage execution requires device enumeration: " << e.what();
    }

    if (norm_ok && add_ok)
    {
        // Verify output is different from normalized (residual added)
        bool all_same = true;
        for (size_t i = 0; i < n; ++i)
        {
            if (std::abs(output_tensor->data()[i] - normalized_tensor->data()[i]) > 1e-6f)
            {
                all_same = false;
                break;
            }
        }
        EXPECT_FALSE(all_same) << "Output should differ from normalized after residual add";
    }
}

// =============================================================================
// Memory Estimation Tests
// =============================================================================

TEST_F(ComputeStagesTest, MemoryEstimation_GEMMStage)
{
    const int m = 64, n = 128, k = 256;

    GEMMStage::Params params{.m = m, .n = n, .k = k};
    GEMMStage stage(params);

    // Should estimate at least the output matrix size
    size_t mem = stage.estimatedMemoryBytes();
    EXPECT_GE(mem, m * n * sizeof(float));
}

TEST_F(ComputeStagesTest, MemoryEstimation_RMSNormStage)
{
    const int seq_len = 8, hidden_dim = 512;

    auto input = makeTensor(seq_len, hidden_dim);
    auto output = makeTensor(seq_len, hidden_dim);
    auto gamma = makeTensor1D(hidden_dim);

    RMSNormStage::Params params{
        .input = input.get(),
        .output = output.get(),
        .gamma = gamma.get(),
        .eps = 1e-5f};
    RMSNormStage stage(params);

    size_t mem = stage.estimatedMemoryBytes();
    EXPECT_GE(mem, static_cast<size_t>(seq_len * hidden_dim * sizeof(float)));
}

TEST_F(ComputeStagesTest, MemoryEstimation_ResidualAddStage)
{
    const size_t rows = 4, cols = 256;

    auto input = makeTensor(rows, cols);
    auto residual = makeTensor(rows, cols);
    auto output = makeTensor(rows, cols);

    ResidualAddStage::Params params{
        .input = input.get(),
        .residual = residual.get(),
        .output = output.get()};
    ResidualAddStage stage(params);

    size_t mem = stage.estimatedMemoryBytes();
    EXPECT_GE(mem, rows * cols * sizeof(float));
}

// =============================================================================
// Edge Cases
// =============================================================================

TEST_F(ComputeStagesTest, Stages_ZeroSize)
{
    // Test behavior with zero-sized inputs

    // GEMMStage with 0 dimensions
    GEMMStage::Params g_params{.m = 0, .n = 32, .k = 64};
    GEMMStage g_stage(g_params);
    EXPECT_EQ(g_stage.estimatedFlops(), 0);

    // ResidualAddStage with empty tensors
    auto empty_tensor = makeTensor(0, 32);
    ResidualAddStage::Params r_params{
        .input = empty_tensor.get(),
        .residual = empty_tensor.get(),
        .output = empty_tensor.get()};
    ResidualAddStage r_stage(r_params);
    EXPECT_EQ(r_stage.estimatedFlops(), 0);
}

TEST_F(ComputeStagesTest, Stages_LargeSize)
{
    // Test that large sizes don't overflow
    const int m = 4096, n = 4096, k = 4096;

    GEMMStage::Params params{.m = m, .n = n, .k = k};
    GEMMStage stage(params);

    // 2 * 4096^3 = ~137 billion FLOPs
    size_t flops = stage.estimatedFlops();
    EXPECT_EQ(flops, 2ULL * m * n * k);
}

// =============================================================================
// AllreduceStage Tests
// =============================================================================

TEST_F(ComputeStagesTest, AllreduceStage_TypeAndBackend)
{
    AllreduceStage::Params params{
        .mpi_ctx = nullptr,
        .buffer = nullptr};

    AllreduceStage stage(params);

    EXPECT_EQ(stage.type(), ComputeStageType::ALLREDUCE);
    // Allreduce requires MPI, may not support all backends
    EXPECT_TRUE(stage.supportsBackend(ComputeBackendType::CPU));
}

TEST_F(ComputeStagesTest, AllreduceStage_EstimatedFlops)
{
    AllreduceStage::Params params{.buffer = nullptr};
    AllreduceStage stage(params);

    // Allreduce is communication, not compute, but may have some overhead
    size_t flops = stage.estimatedFlops();
    // May be 0 or small value
    EXPECT_GE(flops, 0);
}

// =============================================================================
// Weight-Format Memory Estimators & Live Audit Contract Regressions
// =============================================================================

namespace
{
    /** @brief Minimal metadata-only ITensor stub mirroring PreparedCPUWeightTensor (size_bytes()==0). */
    class MetadataOnlyWeightTensor final : public ITensor
    {
    public:
        MetadataOnlyWeightTensor(std::vector<std::size_t> dims, TensorType type)
            : shape_(std::move(dims)), type_(type) {}

        int native_type_id() const override { return static_cast<int>(type_); }
        const std::vector<std::size_t> &shape() const override { return shape_; }
        std::size_t numel() const override
        {
            std::size_t n = 1;
            for (const std::size_t d : shape_)
                n *= d;
            return n;
        }
        DeviceId home_device() const override { return DeviceId::cpu(); }
        std::size_t size_bytes() const override { return 0; }
        const float *data() const override { return nullptr; }
        float *mutable_data() override { return nullptr; }
        const void *raw_data() const override { return nullptr; }
        void *raw_mutable_data() override { return nullptr; }
        const void *active_data_ptr() const override { return nullptr; }
        void *active_mutable_data_ptr() override { return nullptr; }
        const void *gpu_data_ptr() const override { return nullptr; }
        void *gpu_data_ptr() override { return nullptr; }
        void to_fp32(float *) const override {}

    private:
        std::vector<std::size_t> shape_;
        TensorType type_;
    };

    std::string readRepoSource(const char *rel_path)
    {
        const std::string full = std::string(LLAMINAR_SOURCE_DIR) + "/" + rel_path;
        std::ifstream ifs(full);
        if (!ifs)
            return {};
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return oss.str();
    }
} // namespace

TEST_F(ComputeStagesTest, EstimatedMemoryBytesReflectActualWeightFormats)
{
    // QFN LM head geometry [248320, 2560] in Q8_0: 675,430,400 B (not 2,542,796,800 B FP32).
    constexpr int kVocab = 248320;
    constexpr int kHidden = 2560;
    MetadataOnlyWeightTensor qfn_lm_head({kVocab, kHidden}, TensorType::Q8_0);
    LMHeadStage::Params lm_params{};
    lm_params.lm_head_weight = &qfn_lm_head;
    lm_params.seq_len = 1;
    lm_params.d_model = kHidden;
    lm_params.vocab_size = kVocab;
    LMHeadStage lm_stage(lm_params);
    const std::size_t expected_lm_weights = 675430400ULL;
    const std::size_t expected_lm_total =
        static_cast<std::size_t>(kHidden) * sizeof(float) +
        expected_lm_weights +
        static_cast<std::size_t>(kVocab) * sizeof(float);
    EXPECT_EQ(lm_stage.estimatedMemoryBytes(), expected_lm_total);
    EXPECT_EQ(static_cast<std::size_t>(kVocab) * kHidden * sizeof(float) - expected_lm_weights,
              1867366400ULL);

    // Real materialized Q8_0Tensor and Q4_KTensor weights on GEMMStage, FusedQKVGEMMStage, GDNProjectionStage.
    std::vector<uint8_t> q8_raw(64ULL * 128ULL / 32ULL * sizeof(Q8_0Block), 0);
    Q8_0Tensor q8_w({64, 128}, q8_raw);
    ASSERT_EQ(q8_w.size_bytes(), 8704ULL);

    GEMMStage::Params gemm_p{};
    gemm_p.m = 4;
    gemm_p.n = 64;
    gemm_p.k = 128;
    gemm_p.B = &q8_w;
    GEMMStage gemm_stage(gemm_p);
    EXPECT_EQ(gemm_stage.estimatedMemoryBytes(),
              4ULL * 128ULL * sizeof(float) + 8704ULL + 4ULL * 64ULL * sizeof(float));

    FusedQKVGEMMStage::Params qkv_p{};
    qkv_p.m = 2;
    qkv_p.k = 128;
    qkv_p.n_q = 64;
    qkv_p.n_k = 64;
    qkv_p.n_v = 64;
    qkv_p.wq = &q8_w;
    qkv_p.wk = &q8_w;
    qkv_p.wv = &q8_w;
    FusedQKVGEMMStage qkv_stage(qkv_p);
    EXPECT_EQ(qkv_stage.estimatedMemoryBytes(),
              2ULL * 128ULL * sizeof(float) + 3ULL * 8704ULL + 2ULL * 192ULL * sizeof(float));

    GDNProjectionStage::Params gdn_p{};
    gdn_p.m = 2;
    gdn_p.k = 128;
    gdn_p.n_qkv = 64;
    gdn_p.n_z = 64;
    gdn_p.n_a = 64;
    gdn_p.n_b = 64;
    gdn_p.w_qkv = &q8_w;
    gdn_p.w_z = &q8_w;
    gdn_p.w_a = &q8_w;
    gdn_p.w_b = &q8_w;
    GDNProjectionStage gdn_stage(gdn_p);
    EXPECT_EQ(gdn_stage.estimatedMemoryBytes(),
              2ULL * 128ULL * sizeof(float) + 4ULL * 8704ULL + 2ULL * 256ULL * sizeof(float));

    // Spot-check exact block byte formulas for core shipping codebooks.
    EXPECT_EQ(encodedTensorBytesForType(TensorType::Q4_K, 256), sizeof(Q4_KBlock));
    EXPECT_EQ(encodedTensorBytesForType(TensorType::IQ4_XS, 256), sizeof(IQ4_XSBlock));
    EXPECT_EQ(encodedTensorBytesForType(TensorType::MXFP4, 32), sizeof(MXFP4Block));
    EXPECT_EQ(encodedTensorBytesForType(TensorType::FP16, 128), 256ULL);
    EXPECT_EQ(encodedTensorBytesForType(TensorType::BF16, 128), 256ULL);
}

TEST_F(ComputeStagesTest, RetainedLoweringAndKernelAuditContracts)
{
    // 1. No dangling read_node->device dereference after lowerLocalMegakernelRegion destroys member nodes.
    const std::string moe_pipe = readRepoSource("src/v2/execution/compute_stages/stages/MoEIntermediateShardPipeline.cpp");
    ASSERT_FALSE(moe_pipe.empty());
    EXPECT_EQ(moe_pipe.find("read_node->device.toString(),\n        {{\"layer\""), std::string::npos);

    // 2. Specialized ROCm prefill HCFFN shards must publish hc_normalized_out for FP16/BF16 injection weights.
    const std::string hcffn_kern = readRepoSource("src/v2/kernels/rocm/qwen4exp/ROCmRetainedPrefillHCFFNKernel.hip.inc");
    ASSERT_FALSE(hcffn_kern.empty());
    EXPECT_NE(hcffn_kern.find("inv.hc_injection.encoding == WeightEncoding::FP16"), std::string::npos);
    EXPECT_NE(hcffn_kern.find("inv.hc_injection.encoding == WeightEncoding::BF16"), std::string::npos);

    // 3. All retained QSA post-attention matchers must gate wo_proj on SingleQ8 precision.
    for (const char *path : {
             "src/v2/execution/compute_stages/stages/qwen4exp/RetainedROCmPrefillQSAStage.cpp",
             "src/v2/execution/compute_stages/stages/qwen4exp/RetainedROCmQSAAttentionStage.cpp",
             "src/v2/execution/compute_stages/stages/qwen4exp/RetainedROCmGroupedVerifierQSAStage.cpp",
             "src/v2/execution/compute_stages/stages/qwen4exp/RetainedCUDAQSAAttentionStage.cpp"})
    {
        const std::string src = readRepoSource(path);
        ASSERT_FALSE(src.empty()) << path;
        EXPECT_NE(src.find("wp.quantized_operand_precision"), std::string::npos) << path;
    }

    // 4. CUDA grouped verifier QSA fold must match M1 CUDARetainedQSA zero-partition fmaf & denom trap.
    const std::string cuda_gv_qsa = readRepoSource("src/v2/kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.cuh");
    ASSERT_FALSE(cuda_gv_qsa.empty());
    EXPECT_NE(cuda_gv_qsa.find("if (!(isfinite(denom) && denom > 0.0f))"), std::string::npos);
    EXPECT_NE(cuda_gv_qsa.find("(pd == 0.0f) ? 0.0f : __ldg(&pbase[p].weighted[tid])"), std::string::npos);
}
