/**
 * @file Test__WorkspaceMemoryEstimator.cpp
 * @brief Verifies dense, hybrid recurrent, and exact MoE workspace preflight sizing.
 *
 * These tests protect the boundary between metadata-only memory planning and
 * the exact graph-family allocator. In particular, a 4K Qwen35MoE graph must
 * reserve enough memory before weight loading for the production CUDA/ROCm
 * requirement factories to publish all stable workspace names. Replicated MTP
 * attention keeps its complete head geometry even beside a sharded main graph;
 * long-context admission must cover each of its four conversion buffers.
 * Native FP16 admission is compared with exhaustive captured-member geometry,
 * independently of the estimator's bounded family-envelope search. Historical
 * runtime anchors exclude the retired ROCm half-router workspace copy: prepared
 * half gates now belong to model weights, outside the graph workspace arena.
 * QFN main attention uses selected-index arena ownership even when its source
 * tensors are named attn_q; independently dense predictors retain their complete
 * context conversion contract in predictor-only PP scopes.
 * GPU verifier work banks use the original generation request capacity rather
 * than generic prefill batching; explicit retained geometry remains a cold
 * prerequisite contract and does not select a serving implementation.
 */

#include "execution/compute_stages/stages/CPULMHeadShadowScreen.h"
#include "utils/SyntheticPlanningFixtureRegistration.h"
#include "kernels/common/LMHeadShadowScreenContract.h"
#include "../../utils/ScopedGDNProjectionArithmetic.h"
#include "../../utils/PlanningGGUFFixture.h"
#include <gtest/gtest.h>
#include "planning/WorkspaceMemoryEstimator.h"
#include "models/qwen/LayerGraphIdentity.h"
#include "models/qwen4exp/Qwen4ExpMemoryGeometry.h"
#include "models/deepseek4/DeepSeekV4PlanningGeometry.h"
#include "models/qwen4exp/Qwen4ExpCPUMegakernelWorkspace.h"
#include "planning/MemoryPlanner.h"
#include "backends/DeviceId.h"
#include "config/GDNHeadAssignment.h"
#include "execution/compute_stages/stages/GDNSpeculativeWorkspaceContract.h"
#include "execution/compute_stages/stages/GDNRecurrenceStage.h"
#include "kernels/gdn/GDNPlanarRecurrence.h"
#include "execution/compute_stages/stages/ShortConv1dStage.h"
#include "execution/moe/MoEWorkspaceRequirements.h"
#include "kernels/attention/AttentionWorkspaceContract.h"
#include "kernels/cuda/attention/CUDAFlashAttentionLaunchPolicy.h"
#include "utils/DebugEnv.h"
#include "kernels/common/EmbeddingWorkspaceContract.h"
#include "kernels/cpu/CPUInvocationWorkspace.h"
#include "kernels/cpu/gemm/CPUProjectionWorkspaceContract.h"
#include "kernels/cpu/gemm/CPUNativeX86PanelWorkspace.h"
#include "../../utils/CPUExecutionTestGeometry.h"
#include "kernels/common/FloatingPointGemmWorkspaceABI.h"
#include "kernels/cuda/gemm/CUDAFloatingPointGemmWorkspaceContract.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmWorkspaceContract.h"
#include "kernels/deepseek4/DeepSeekV4PrefillScratchRegions.h"
#include "execution/compute_stages/stages/LMHeadStage.h"
#include "tensors/TensorClasses.h"
#include "kernels/deepseek4/DeepSeekV4DecodeFlow.h"
#include "kernels/deepseek4/DeepSeekV4PrefillDecodedKV.h"
#include "kernels/kvcache/KVCacheWorkspaceContract.h"
#include "kernels/rocm/attention/ROCmFlashAttentionLaunchPolicy.h"
#include "kernels/rocm/gemm/ROCmQuantisedGemmWorkspaceContract.h"
#include "kernels/rocm/gemm/ROCmFloatingPointGemmWorkspaceContract.h"
#include "kernels/rope/RoPEWorkspaceContract.h"
#include "tensors/TensorType.h"
#include <algorithm>
#include <array>
#include <climits>
#include <stdexcept>
#include <string_view>
#include <utility>

using namespace llaminar2;

/** @test One original CUDA MoE workspace reserves exactly its extent word and the positive tile envelope. */
TEST(Test__WorkspaceMemoryEstimator, CUDAGroupedImmaDirectoryOwnsLiveCountAndTilePlane)
{
    using cuda::moe::GroupedImmaDirectoryStorage;
    using cuda::moe::kGroupedImmaTileRows;
    for (const int rows : {1, 7, 16, 17, 256, 511})
        for (const int experts : {1, 5, 23, 256, 512})
            for (const int topK : {1, std::min(experts, 6)})
            {
                const auto slots = rows * topK;
                const auto layout = GroupedImmaDirectoryStorage::forGeometry(slots, experts);
                const auto contract = MoEWorkspaceBuffers::cudaMoE(rows, 4096, 2048, experts, topK);
                const auto found = std::find_if(contract.buffers.begin(), contract.buffers.end(), [](const auto &buffer) {
                    return buffer.name == MoEWorkspaceBuffers::CUDA_PREFILL_WORK_DIRECTORY;
                });
                ASSERT_NE(found, contract.buffers.end());
                EXPECT_EQ(found->size_bytes, sizeof(std::uint32_t) * (layout.tileCapacity + 1u));
                EXPECT_EQ(GroupedImmaDirectoryStorage::kTileOffset, 1u);
                EXPECT_LE(layout.tileCapacity, slots);
                // Distribute in original expert order and vary the fraction of
                // occupied experts. A tile tail is storage, not visible work.
                for (const int occupied : {1, std::min(experts, slots)})
                {
                    std::size_t liveTiles = 0u;
                    for (int e = 0; e < occupied; ++e)
                    {
                        const int count = slots / occupied + (e < slots % occupied);
                        liveTiles += (count + kGroupedImmaTileRows - 1) / kGroupedImmaTileRows;
                    }
                    EXPECT_LE(liveTiles, layout.tileCapacity);
                }
            }
}

/** @test Missing participant facts cannot be replaced by planner-local CPU detection. */
TEST(Test__WorkspaceMemoryEstimator, CPUProjectionRequiresPublishedQuantizedGeometryOnly)
{
    CPUProjectionWorkspaceGeometry geometry{.rows = 15, .n = 512, .k = 256, .workers = 8,
        .execution = test::kSyntheticCPUExecutionGeometry};
    EXPECT_FALSE(CPUProjectionWorkspaceContract::sourceNative("Q8_0", geometry).buffers.empty());
    for (const auto format : {"F32", "F16", "BF16"})
        EXPECT_TRUE(CPUProjectionWorkspaceContract::sourceNative(format, geometry).buffers.empty());
    auto incomplete = geometry;
    incomplete.execution = {};
    EXPECT_THROW(CPUProjectionWorkspaceContract::sourceNative("Q8_0", incomplete), std::invalid_argument);
    incomplete = geometry;
    incomplete.workers = 0;
    EXPECT_THROW(CPUProjectionWorkspaceContract::sourceNative("Q6_K", incomplete), std::invalid_argument);
    incomplete = geometry;
    incomplete.execution.maximum_native_row_tile = 8;
    EXPECT_THROW(CPUProjectionWorkspaceContract::sourceNative("IQ2_S", incomplete), std::invalid_argument);
    EXPECT_THROW(CPUProjectionWorkspaceContract::sourceNative("unknown", geometry), std::invalid_argument);
    geometry.k = INT_MAX;
    EXPECT_THROW(CPUProjectionWorkspaceContract::sourceNative("Q8_0", geometry), std::invalid_argument);
}

/** @test Ordered partials account for all physical rows, partitions and masked tail columns. */
TEST(Test__WorkspaceMemoryEstimator, CPUOrderedPartialBankUsesCheckedPhysicalExtent)
{
    EXPECT_EQ(cpuProjectionPartialFloats(3, 65, 2), 3u * 2 * 2 * 64);
    EXPECT_EQ(cpuProjectionPartialFloats(3, 65, 0), 0u);
    EXPECT_EQ(cpuProjectionPartialFloats(3, 65, 1), 0u);
    EXPECT_TRUE(cpuProjectionPartialWorkspaceRequirements(0).buffers.empty());
    const auto requirements = cpuProjectionPartialWorkspaceRequirements(cpuProjectionPartialFloats(3, 65, 2));
    ASSERT_EQ(requirements.buffers.size(), 1u);
    EXPECT_EQ(requirements.buffers[0].name, kCPUProjectionPartials);
    EXPECT_EQ(requirements.buffers[0].size_bytes, 3u * 2 * 2 * 64 * sizeof(float));
    EXPECT_THROW(cpuProjectionPartialFloats(0, 64, 2), std::invalid_argument);
    EXPECT_THROW(cpuProjectionPartialFloats(1, 0, 2), std::invalid_argument);
    EXPECT_THROW(cpuProjectionPartialFloats(1, 64, -1), std::invalid_argument);
    EXPECT_THROW(cpuProjectionPartialFloats(std::numeric_limits<int>::max(),
        std::numeric_limits<int>::max(), std::numeric_limits<int>::max()), std::overflow_error);
}

/** @test Fused capacity is a checked worker envelope, not a sum over all model experts. */
TEST(Test__WorkspaceMemoryEstimator, CPUFusedPartialEnvelopeBoundsEveryOwnershipRoute)
{
    for (int rows : {1, 2, 3, 4, 15, 31, 128})
    for (int columns : {1, 64, 65, 513})
    for (int partitions : {0, 1, 2, 8, 16, 17, 32, 127})
    for (int workers = 1; workers <= 64; ++workers)
    for (int row_tile : {1, 2, 4})
    {
        const auto serial = cpuProjectionPartialFloats(rows, columns, partitions);
        const auto tile = cpuProjectionPartialFloats(std::min(rows, row_tile), 64, partitions);
        const auto slots = partitions > MoEProjectionNumericalContract::ordered_k_partitions
            ? workers : workers - 1;
        EXPECT_EQ(cpuProjectionPartialEnvelopeFloats(rows, columns, partitions, workers, row_tile),
            std::max(serial, size_t(slots) * tile));
    }
    EXPECT_THROW(cpuProjectionPartialEnvelopeFloats(1, 64, 2, 0, 2), std::invalid_argument);
    EXPECT_THROW(cpuProjectionPartialEnvelopeFloats(1, 64, 2, 1, 0), std::invalid_argument);
    EXPECT_THROW(cpuProjectionPartialEnvelopeFloats(1, 64, 2, 1, 5), std::invalid_argument);
    EXPECT_THROW(cpuProjectionPartialEnvelopeFloats(1, 64, INT_MAX, INT_MAX, 4), std::overflow_error);
}

/** @test The planner reserves the panel only for an eligible participant and physical shape. */
TEST(Test__WorkspaceMemoryEstimator, CPUProjectionPanelUsesParticipantAndPhysicalStrips)
{
    namespace panel = cpu::native_quantised::x86_panel;
    constexpr int rows = 31, k = 4096;
    CPUProjectionWorkspaceGeometry geometry{.rows = rows, .n = 128, .k = k, .workers = 1,
        .execution = test::kSyntheticCPUExecutionGeometry};
    const auto expectPartials = [&](std::string_view format, std::size_t partial_floats) {
        SCOPED_TRACE(format);
        const auto requirements = CPUProjectionWorkspaceContract::sourceNative(format, geometry);
        const auto expected_q8 = cpuProjectionQ8WorkspaceRequirements(geometry.rows, geometry.k);
        ASSERT_EQ(requirements.buffers.size(), partial_floats ? 2u : 1u);
        EXPECT_EQ(requirements.buffers.front().name, kCPUProjectionQ8);
        EXPECT_EQ(requirements.buffers.front().size_bytes, expected_q8.buffers.front().size_bytes);
        if (partial_floats)
        {
            EXPECT_EQ(requirements.buffers.back().name, kCPUProjectionPartials);
            EXPECT_EQ(requirements.buffers.back().size_bytes, partial_floats * sizeof(float));
        }
    };
    // Eight K blocks, eight dot vectors and two affine factor vectors each.
    // N=128 gives each of the one-worker team's AVX-512 strips a whole
    // 64-column chunk.
    expectPartials("Q4_K", 8 * (8 + 2) * 64);
    expectPartials("IQ2_S", 0);
    // Below the dense panel's sixteen rows the stage may still carry pooled
    // ordinary-prefill members of the batched expert route (from two rows):
    // one whole-chunk AVX-512 slot per worker, here one worker.
    geometry.rows = 15;
    expectPartials("Q4_K", 8 * (8 + 2) * 64);
    geometry.rows = 1; // One row has no pooled panel and no dense panel.
    expectPartials("Q4_K", 0);
    geometry.rows = rows;
    geometry.workers = 2;
    geometry.serial_n = 128; // Strip eligibility is based on physical N, not the serial policy's width.
    geometry.n = 16;
    // One sixteen-column AVX-512 strip: the admitted two-worker team cannot
    // select the dense panel (a one-worker team can, with one 64-column slot),
    // but pooled members need no strip per worker: two whole-chunk slots.
    expectPartials("Q4_K", 2 * 8 * (8 + 2) * 64);
    geometry.n = 17; // A masked tail is the second worker's sixteen-column strip.
    // Dense: two sixteen-column slots or one wide slot; pooled: two wide slots.
    expectPartials("Q4_K", std::max({2 * 8 * (8 + 2) * 16, 8 * (8 + 2) * 64, 2 * 8 * (8 + 2) * 64}));
    geometry.n = 129; // Three chunks: both widths of the team own whole-chunk strips.
    expectPartials("Q4_K", 2 * 8 * (8 + 2) * 64);
    geometry.n = 16;
    geometry.execution.active_isa = ISALevel::AVX2; // Same AVX-512 build, narrower runtime strips.
    geometry.execution.maximum_native_row_tile = 2;
    expectPartials("Q4_K", 2 * 8 * (8 + 2) * 8);
    geometry.k = 4608;
    geometry.numerical_policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;
    // Ordered replay and packed-panel carry share a bank, not the sum of both routes.
    expectPartials("Q4_K", rows * 16 * 64);
    geometry.k = k;
    geometry.numerical_policy = CPUProjectionNumericalPolicy::BackendNative;
    geometry.execution = {.maximum_native_row_tile = 4, .projection_abi = CPUProjectionScheduleABI::ARMRegisterK,
        .compiled_isa = ISALevel::NEON, .active_isa = ISALevel::NEON};
    expectPartials("Q4_K", 0); // Native ARM has no Q4_K panel on this route.
    expectPartials("Q5_K", 2 * 16 * (128 + 8 * sizeof(float)) / sizeof(float)); // Existing ARM-only layout.

    // 144 blocks over 16 partitions gives nine per partition and requires
    // one carry vector per row, after the eight-block panel in each slot.
    const auto sixteen = [](int) { return 16; };
    EXPECT_EQ(panel::workspaceFloats(panel::Format::Q4K, 8, rows, 16, 144, 2, sixteen),
        2u * (8 * (8 + 2) * 8 + 32 * 8)); // 31 carry rows rounded to a cache line.
    // AVX-512 N=17: two workers own sixteen-column strips, one worker the
    // whole chunk; each slot carries one partial row per strip column.
    EXPECT_EQ(panel::workspaceFloats(panel::Format::Q4K, 16, rows, 17, 144, 2, sixteen),
        std::max(2u * (8 * (8 + 2) * 16 + rows * 16), 1u * (8 * (8 + 2) * 64 + rows * 64)));
    EXPECT_EQ(panel::workspaceFloats(panel::Format::Q4K, 16, rows, 128, 144, 2, sixteen),
        2u * (8 * (8 + 2) * 64 + rows * 64));
    // The strip rule itself: a chunk per worker when every worker can own one.
    EXPECT_EQ(panel::stripColumns(16, 128, 2), 64);
    EXPECT_EQ(panel::stripColumns(16, 129, 3), 64);
    EXPECT_EQ(panel::stripColumns(16, 128, 3), 16);
    EXPECT_EQ(panel::stripColumns(8, 4096, 1), 8);
}

/** @test Pooled expert-prefill panels are quoted from two rows, one whole-chunk (AVX-512) or eight-column (AVX2) slot per worker. */
TEST(Test__WorkspaceMemoryEstimator, CPUProjectionPooledPanelQuoteStartsAtTwoRows)
{
    namespace panel = cpu::native_quantised::x86_panel;
    static_assert(panel::min_pooled_rows == 2 && panel::min_pooled_rows <= panel::min_rows);
    EXPECT_EQ(panel::pooledStrip(16), panel::wide_strip);
    EXPECT_EQ(panel::pooledStrip(8), 8);
    const auto contiguous = [](int) { return 0; };
    const auto sixteen = [](int) { return 16; };
    for (int workers = 1; workers <= 64; ++workers)
    {
        SCOPED_TRACE(workers);
        // Sixteen K blocks: at most eight in the panel, no carry in either tree.
        EXPECT_EQ(panel::pooledWorkspaceFloats(panel::Format::IQ3S, 16, 2, 16, workers, contiguous),
            std::size_t(workers) * 8 * (8 + 1) * 64);
        EXPECT_EQ(panel::pooledWorkspaceFloats(panel::Format::Q5K, 8, 3, 16, workers, sixteen),
            std::size_t(workers) * 8 * (8 + 2) * 8);
        EXPECT_EQ(panel::pooledWorkspaceFloats(panel::Format::Q4K, 16, 1, 16, workers, contiguous), 0u);
        EXPECT_EQ(panel::pooledWorkspaceFloats(panel::Format::None, 16, 31, 16, workers, contiguous), 0u);
        // 144 blocks over 16 partitions of nine: one carry partial per row and
        // strip column after the eight-block panel, rounded to a cache line.
        EXPECT_EQ(panel::pooledWorkspaceFloats(panel::Format::Q4K, 8, 31, 144, workers, sixteen),
            std::size_t(workers) * (8 * (8 + 2) * 8 + 32 * 8));
    }
    // Only a narrower team folds long partitions here: the admitted quote
    // still covers its carry, and never shrinks with the admitted width.
    const auto carry_only_alone = [](int width) { return width == 1 ? 2 : 0; };
    EXPECT_EQ(panel::pooledWorkspaceFloats(panel::Format::Q4K, 16, 100, 144, 1, carry_only_alone),
        8u * (8 + 2) * 64 + 100u * 64);
    EXPECT_EQ(panel::pooledWorkspaceFloats(panel::Format::Q4K, 16, 100, 144, 2, carry_only_alone),
        std::max(2u * 8 * (8 + 2) * 64, 8u * (8 + 2) * 64 + 100u * 64));
    EXPECT_THROW(panel::pooledWorkspaceFloats(panel::Format::Q4K, 16, 31, 144, 0, contiguous), std::invalid_argument);
    EXPECT_THROW(panel::pooledWorkspaceFloats(panel::Format::Q4K, 12, 31, 144, 1, contiguous), std::invalid_argument);
}

/** @test The panel quote covers every team narrower than the admitted width and never shrinks with it. */
TEST(Test__WorkspaceMemoryEstimator, CPUProjectionPanelQuoteCoversNarrowerTeams)
{
    namespace panel = cpu::native_quantised::x86_panel;
    // Unpartitioned K: 8 K blocks x (8 dot + 2 factor) vectors x 8 AVX2 lanes per slot.
    constexpr std::size_t slot = 8 * (8 + 2) * 8;
    const auto contiguous = [](int) { return 0; };
    // N=40 has five AVX2 strips. Admitted teams wider than five cannot select
    // the panel, yet any narrower team can; the quote stays at five slots.
    for (int workers = 1; workers <= 64; ++workers)
    {
        SCOPED_TRACE(workers);
        EXPECT_EQ(panel::invocationFloats(panel::Format::Q4K, 8, 31, 40, 144, 0, workers),
            workers <= 5 ? workers * slot : 0u);
        EXPECT_EQ(panel::workspaceFloats(panel::Format::Q4K, 8, 31, 40, 144, workers, contiguous),
            std::min(workers, 5) * slot);
    }
    // The carry depends on the width through the serial tree: here one worker
    // folds two long partitions (one carry vector per each of 100 rows), two
    // workers keep one contiguous partition. The admitted two-worker quote
    // must cover the single-worker team, which a one-width quote missed.
    const auto carry_only_alone = [](int width) { return width == 1 ? 2 : 0; };
    EXPECT_EQ(panel::invocationFloats(panel::Format::Q4K, 8, 100, 16, 144, 0, 2), 2 * slot);
    EXPECT_EQ(panel::invocationFloats(panel::Format::Q4K, 8, 100, 16, 144, 2, 1), slot + 100 * 8);
    EXPECT_EQ(panel::workspaceFloats(panel::Format::Q4K, 8, 100, 16, 144, 2, carry_only_alone), slot + 100 * 8);
    // Ineligible rows or formats quote nothing at any width.
    EXPECT_EQ(panel::workspaceFloats(panel::Format::Q4K, 8, 15, 40, 144, 4, contiguous), 0u);
    EXPECT_EQ(panel::workspaceFloats(panel::Format::None, 8, 31, 40, 144, 4, contiguous), 0u);
    EXPECT_THROW(panel::workspaceFloats(panel::Format::Q4K, 8, 31, 40, 144, 0, contiguous), std::invalid_argument);
}

/** @test CPU admission prices one shared transform and the production projection envelope across layers. */
TEST(Test__WorkspaceMemoryEstimator, CPUDownTransformUsesCanonicalShapeAndSerialNameMerge)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticDenseArch();
    profile.n_layers = 2;
    profile.d_model = 128;
    profile.d_ff = 4096;
    profile.vocab_size = 4096;
    WorkspaceMemoryGeometry geometry{.device = DeviceId::cpu(), .resident_graph_rows = 31,
        .local_d_ff = 4096, .first_layer = 0, .last_layer = 1};
    geometry.device_compute_units = 1;
    geometry.cpu_execution = test::kSyntheticCPUExecutionGeometry;
    const auto empty = WorkspaceMemoryEstimator::estimate(profile, geometry);
    for (const auto format : {"F32", "F16", "BF16", "Q4_K", "IQ2_S"})
    {
        profile.tensors = {{.name = "blk.0.ffn_down.weight", .quant_type = format,
            .elements = 128u * 4096u, .K = 4096, .layer_index = 0}};
        for (int shards = 1; shards <= 8; ++shards)
        {
            geometry.total_shards = shards;
            geometry.local_d_ff = 4096 / shards;
            for (int shard = 0; shard < shards; ++shard)
            {
                geometry.shard_index = shard;
                const size_t width = size_t(4096 / shards) + (shard < 4096 % shards ? 1u : 0u);
                auto requirements = cpuSwiGLUWorkspaceRequirements(31, width);
                // Recompute the projection bank independently of the contract the
                // estimator consumes. Quantized sources borrow one Q8 row bank:
                // 31 rows x ceil(width / 32) blocks x 36 B.
                if (std::string_view(format) == "Q4_K" || std::string_view(format) == "IQ2_S")
                    requirements.buffers.push_back({kCPUProjectionQ8, 31 * ((width + 31) / 32) * sizeof(Q8_1Block), 64});
                // 2*N*K stays below the 16M-FLOP split threshold, so K is never
                // partitioned. Only Q4_K has an x86 panel: 31 rows >= 16 and the
                // one worker owns whole 64-column AVX-512 strips, every shard has
                // >= 8 K blocks, and no carry:
                // 8 K blocks x (8 dot + 2 factor) planes x 64 columns x 4 B.
                if (std::string_view(format) == "Q4_K")
                    requirements.buffers.push_back({kCPUProjectionPartials, 8 * (8 + 2) * 64 * sizeof(float), 64});
                EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, geometry) - empty,
                    requirements.total_bytes_with_alignment()) << format << " shard=" << shard << '/' << shards;
            }
        }
        geometry.total_shards = 1;
        geometry.shard_index = 0;
        const auto one = WorkspaceMemoryEstimator::estimate(profile, geometry);
        auto second = profile.tensors.front();
        second.name = "blk.1.ffn_down.weight";
        second.layer_index = 1;
        profile.tensors.push_back(second);
        EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, geometry), one);
    }
    EXPECT_THROW(cpuSwiGLUWorkspaceRequirements(0, 256), std::invalid_argument);
    EXPECT_THROW(cpuSwiGLUWorkspaceRequirements(1, -1), std::invalid_argument);
}

/** @test A sparse CPU follower admits the same compact-route transform shape as its graph. */
TEST(Test__WorkspaceMemoryEstimator, CPUSparseFollowerAdmitsInvocationScratch)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticMoEArch();
    profile.n_layers = 1;
    profile.expert_count = 8;
    profile.expert_used_count = 3;
    profile.expert_feed_forward_length = 512;
    profile.d_model = 128;
    WorkspaceMemoryGeometry geometry{.device = DeviceId::cpu(), .batch_size = 2,
        .resident_graph_rows = 15};
    geometry.device_compute_units = 8;
    geometry.cpu_execution = test::kSyntheticCPUExecutionGeometry;
    geometry.first_layer = geometry.last_layer = 0;
    for (const auto format : {"F32", "F16", "BF16", "Q8_0", "Q6_K", "IQ2_S"})
    {
        profile.tensors = {
            {.name = "blk.0.ffn_gate_exps.weight", .quant_type = format,
             .elements = 8u * 512 * 128, .K = 128, .layer_index = 0},
            {.name = "blk.0.ffn_up_exps.weight", .quant_type = format,
             .elements = 8u * 512 * 128, .K = 128, .layer_index = 0},
            {.name = "blk.0.ffn_down_exps.weight", .quant_type = format,
             .elements = 8u * 128 * 512, .K = 512, .layer_index = 0}};
        auto requirements = cpuSwiGLUWorkspaceRequirements(2 * 15 * 3, 512);
        // Recompute the expert projection banks independently of the contract
        // the estimator consumes. None of these formats has an x86 panel.
        if (std::string_view(format) != "F32" && std::string_view(format) != "F16" && std::string_view(format) != "BF16")
        {
            constexpr std::size_t rows = 2 * 15 * 3;
            // The wider K=512 down projection sizes the shared Q8 bank: 16 blocks x 36 B per row.
            requirements.buffers.push_back({kCPUProjectionQ8, rows * 16 * sizeof(Q8_1Block), 64});
            // GPU-aligned ordered K partitions keep one 64-column FP32 partial
            // per (row, N chunk, partition): gate/up have 8 chunks x 4
            // partitions (K=128) and down has 2 chunks x 16 partitions (K=512),
            // 32 vectors per row either way. Both exceed seven idle workers x
            // four-row tiles x 64 columns x partitions, so the serial bank sizes the slab.
            requirements.buffers.push_back({kCPUProjectionPartials, rows * 32 * 64 * sizeof(float), 64});
        }
        EXPECT_EQ(WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(profile, geometry),
            requirements.total_bytes_with_alignment()) << format;
    }
    profile.expert_feed_forward_length = 0;
    EXPECT_THROW(WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(profile, geometry), std::runtime_error);
}

namespace
{

/** @test Q8 capacity follows block tails and terminal MTP rows, not vocabulary or context size. */
TEST(Test__WorkspaceMemoryEstimator, CPUQ8InputBankCoversTailsAndTiedOutput)
{
    for (const int rows : {1, 2, 15, 31})
    for (const int columns : {1, 31, 32, 33, 255, 256, 257})
    {
        const auto requirement = cpuProjectionQ8WorkspaceRequirements(rows, columns);
        ASSERT_EQ(requirement.buffers.size(), 1u);
        EXPECT_EQ(requirement.buffers.front().size_bytes,
            size_t(rows) * ((size_t(columns) + 31) / 32) * sizeof(Q8_1Block));
    }
    EXPECT_THROW(cpuProjectionQ8WorkspaceRequirements(0, 256), std::invalid_argument);
    EXPECT_THROW(cpuProjectionQ8WorkspaceRequirements(1, -1), std::invalid_argument);

    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticDenseArch();
    profile.d_model = 256;
    profile.vocab_size = 4096;
    WorkspaceMemoryGeometry geometry{.device = DeviceId::cpu(), .resident_graph_rows = 8192,
        .mtp_target_query_rows = 31};
    geometry.device_compute_units = 1;
    geometry.cpu_execution = test::kSyntheticCPUExecutionGeometry;
    const auto empty = WorkspaceMemoryEstimator::estimate(profile, geometry);
    profile.tensors = {{.name = "token_embd.weight", .quant_type = "Q8_0",
        .elements = 4096u * 256u, .K = 256, .layer_index = -1}};
    // This metadata-only profile has no recurrent rollback owner. The existing
    // graph-family contract therefore admits both main and compact namespaces:
    // verifier-width terminal input plus the compact serial sampling input.
    const auto terminal_banks =
        cpuProjectionQ8WorkspaceRequirements(31, 256).total_bytes_with_alignment() +
        cpuProjectionQ8WorkspaceRequirements(1, 256).total_bytes_with_alignment();
    EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, geometry) - empty,
        terminal_banks);
    auto terminal = profile.tensors.front();
    terminal.name = "output.weight";
    profile.tensors.push_back(terminal);
    EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, geometry) - empty,
        terminal_banks);
}

/** @test The plan has what the output stage of a CPU participant keeps, for a head of its own and for a tied one, from the first shard size that declares it. */
TEST(Test__WorkspaceMemoryEstimator, CPUOutputStageStateIsPriced)
{
    const auto priced = [](int vocab, const char *name, const char *type) {
        ModelMemoryProfile profile;
        profile.architecture = llaminar2::test::syntheticDenseArch();
        profile.d_model = 256;
        profile.vocab_size = vocab;
        profile.tensors = {{.name = name, .quant_type = type, .elements = size_t(vocab) * 256u, .K = 256, .layer_index = -1}};
        WorkspaceMemoryGeometry geometry{.device = DeviceId::cpu(), .resident_graph_rows = 64};
        geometry.device_compute_units = 1;
        geometry.cpu_execution = test::kSyntheticCPUExecutionGeometry;
        return WorkspaceMemoryEstimator::estimate(profile, geometry);
    };
    const auto state = cpu::lm_head_shadow::terminalWorkspaceRequirements(kLMHeadShadowMinVocabShard, false, false).total_bytes_with_alignment();
    ASSERT_GE(state, sizeof(cpu::lm_head_shadow::CPULMHeadShadowCompactResult));
    for (const char *type : {"Q8_0", "F16"})
        for (const char *name : {"output.weight", "token_embd.weight"})
        {
            SCOPED_TRACE(std::string(type) + " " + name);
            // The other scratch of the projection depends on its rows and its input width, not on the vocabulary.
            EXPECT_EQ(priced(kLMHeadShadowMinVocabShard, name, type) - priced(kLMHeadShadowMinVocabShard - 32, name, type), state);
        }
}

/**
 * @test The plan admits the compact result that every wide CPU output head publishes, in any weight format and with a tied embedding.
 * @details The head declared this buffer without a plan for it, so DeepSeek-V4, whose CPU workspace is exact, exceeded its budget at the first token.
 */
TEST(Test__WorkspaceMemoryEstimator, CPUWideOutputHeadAdmitsItsCompactResult)
{
    const auto quote = [](const char *name, const char *format, std::size_t vocabulary) {
        ModelMemoryProfile profile;
        profile.architecture = llaminar2::test::syntheticDenseArch();
        profile.d_model = 256;
        profile.vocab_size = static_cast<int>(vocabulary);
        profile.tensors = {{.name = name, .quant_type = format, .elements = vocabulary * 256u, .K = 256, .layer_index = -1}};
        WorkspaceMemoryGeometry geometry{.device = DeviceId::cpu(), .resident_graph_rows = 64};
        geometry.device_compute_units = 1;
        geometry.cpu_execution = test::kSyntheticCPUExecutionGeometry;
        return WorkspaceMemoryEstimator::estimate(profile, geometry);
    };
    constexpr std::size_t wide = kLMHeadShadowMinVocabShard;
    const auto required = cpu::lm_head_shadow::terminalWorkspaceRequirements(wide, false, false).total_bytes_with_alignment();
    EXPECT_GT(required, 0u);
    EXPECT_TRUE(cpu::lm_head_shadow::terminalWorkspaceRequirements(wide - 1, false, false).buffers.empty());
    // One column less stays below the threshold and needs the same tiles, so the difference is this buffer alone.
    for (const char *name : {"output.weight", "token_embd.weight"})
        for (const char *format : {"Q8_0", "BF16"})
            EXPECT_GE(quote(name, format, wide), quote(name, format, wide - 1) + required) << name << ' ' << format;
}

/**
 * @brief Price only the attention ABI when updating historical family goldens.
 * @param geometry Unchanged captured participant geometry.
 * @param heads Concrete local query heads.
 * @param kv_heads Concrete local KV heads.
 * @param head_dim Width of each local head.
 * @param family_rows Query range covered by the prefill envelope.
 * @return Canonical descriptor bytes, including compact and conversion storage.
 *
 * Historical runtime snapshots included summaries for unadmitted query widths.
 * Subtract only that named-buffer delta from those goldens: every other byte,
 * alignment check, and upper bound remains protected. This is test evidence,
 * not a second production allocation calculation.
 */
size_t rocmAttentionDescriptorBytes(
    const WorkspaceMemoryGeometry &geometry,
    int heads, int kv_heads, int head_dim, int family_rows)
{
    const auto family = rocm::fa2_policy::selectROCmFA2GeometrySelectedWorkspaceEnvelope({
        .batch_size = geometry.batch_size,
        .query_rows = family_rows,
        .local_query_heads = heads,
        .head_dim = head_dim,
        .kv_capacity = geometry.max_context_rows,
        .compute_unit_count = geometry.device_compute_units,
        .lds_capacity_bytes = rocm::fa2_policy::kROCmFA2LDSCapacityBytes,
        .requested_axis = attention::AttentionPrefillParallelAxis::GeometrySelected,
    });
    const auto cardinality = attention::planAttentionWorkspaceCardinality(
        geometry.resident_graph_rows, geometry.batch_size);
    return attention_workspace::requirements({
        .compact_query_rows = cardinality.compact_query_rows,
        .request_count = cardinality.request_count,
        .local_query_heads = heads,
        .local_kv_heads = kv_heads,
        .head_dim = head_dim,
        .context_rows = geometry.max_context_rows,
        .partial_output_floor_bytes = family.partial_output_bytes,
        .partial_m_floor_bytes = family.partial_m_bytes,
        .partial_l_floor_bytes = family.partial_l_bytes,
        .include_split_done_counters = true,
    }).total_bytes_with_alignment();
}

/**
 * @brief Construct the routing geometry of the production Qwen3.6 35B MoE model.
 * @param hybrid Whether to include one GDN layer's projection geometry.
 * @return Metadata-only profile suitable for workspace estimation.
 */
ModelMemoryProfile qwen35MoEProfile(bool hybrid)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticMoEArch();
    profile.n_layers = 41;
    profile.d_model = 2048;
    profile.d_ff = 512;
    profile.n_heads = 16;
    profile.n_kv_heads = 2;
    profile.head_dim = 128;
    profile.vocab_size = 248320;
    profile.max_seq_len = 4096;
    profile.expert_count = 256;
    profile.expert_used_count = 8;
    profile.expert_feed_forward_length = 512;
    profile.expert_shared_feed_forward_length = 512;

    if (hybrid)
    {
        profile.gdn_conv_kernel_size = 4;
        profile.gdn_state_size = 128;
        profile.gdn_inner_size = 4096;
        profile.gdn_group_count = 16;
        profile.gdn_time_step_rank = 32;

        TensorSizeInfo recurrent_marker;
        recurrent_marker.name = "blk.0.ssm_out.weight";
        recurrent_marker.layer_index = 0;
        profile.tensors.push_back(std::move(recurrent_marker));

        TensorSizeInfo qkv;
        qkv.name = "blk.0.attn_qkv.weight";
        qkv.elements = size_t{8192} * size_t{2048};
        qkv.K = 2048;
        qkv.layer_index = 0;
        profile.tensors.push_back(std::move(qkv));

        TensorSizeInfo gate;
        gate.name = "blk.0.attn_gate.weight";
        gate.elements = size_t{4096} * size_t{2048};
        gate.K = 2048;
        gate.layer_index = 0;
        profile.tensors.push_back(std::move(gate));
    }
    return profile;
}

/**
 * @brief Expand a small hybrid profile to the 122B model's 36 main GDN layers.
 *
 * Qwen3.5 122B has 48 main blocks with every fourth block using full
 * attention, plus one trailing MTP block in the model inventory. The grouped
 * verifier retains rollback slots for the 36 recurrent main blocks only.
 */
void installQwen122HybridLayerInventory(ModelMemoryProfile& profile)
{
    profile.n_layers = 49;
    profile.full_attention_interval = 4;
    profile.gdn_conv_kernel_size = 4;
    profile.gdn_state_size = 128;
    profile.gdn_inner_size = 8192;
    profile.gdn_group_count = 16;
    profile.gdn_time_step_rank = 64;
    profile.tensors.erase(
        std::remove_if(
            profile.tensors.begin(),
            profile.tensors.end(),
            [](const TensorSizeInfo& tensor)
            {
                return tensor.name.ends_with(".ssm_out.weight");
            }),
        profile.tensors.end());
    for (int layer = 0; layer < 48; ++layer)
    {
        if ((layer + 1) % profile.full_attention_interval == 0)
            continue;
        TensorSizeInfo marker;
        marker.name = "blk." + std::to_string(layer) + ".ssm_out.weight";
        marker.layer_index = layer;
        profile.tensors.push_back(std::move(marker));
    }
}

/** @brief Build complete physical geometry for one device-free planner test. */
WorkspaceMemoryGeometry graphGeometry(
    DeviceId device,
    int local_d_ff = 512,
    int total_shards = 1)
{
    return WorkspaceMemoryGeometry{
        .device = device,
        .device_compute_units = device.is_cuda() ? 82 : 60,
        .batch_size = 1,
        .resident_graph_rows = 4096,
        .max_context_rows = 4096,
        .local_d_ff = local_d_ff,
        .first_layer = 0,
        .last_layer = 40,
        .total_shards = total_shards,
        .apportioned_routed_experts = false,
    };
}

} // namespace

TEST(Test__WorkspaceMemoryEstimator, GPU_ReturnsNonZero)
{
    size_t bytes = WorkspaceMemoryEstimator::estimate(
        1, 4096, 896, 4864, 151936, DeviceId::cuda(0));

    EXPECT_GT(bytes, 0u);
    EXPECT_GE(bytes, 800ULL * 1024 * 1024);
}

TEST(Test__WorkspaceMemoryEstimator, CPU_ReturnsZero)
{
    // The legacy dimension-only overload cannot express local attention heads
    // or the configured physical-core worker team. Production CPU planning
    // uses the model-aware overload exercised below.
    size_t bytes = WorkspaceMemoryEstimator::estimate(
        1, 4096, 896, 4864, 151936, DeviceId::cpu());

    EXPECT_EQ(bytes, 0u);
}

/**
 * @brief Reproduce the exact mixed LocalPP CPU workspace admission failure.
 *
 * The CPU stage retains sixteen verifier rows. With fourteen query heads and
 * the production 28-physical-core OpenMP team, each admitted row owns two
 * producer slots plus one deterministic merge slot. A geometry-selected
 * context wave (fewer than 28 rows) instead holds one producer slot per
 * worker, because a traversal item shares each span across all rows of its
 * KV heads. Runtime and metadata preflight must publish the same family,
 * sized by the larger wave for each buffer.
 */
TEST(Test__WorkspaceMemoryEstimator,
     Qwen2CPUStageUsesCanonicalParallelAttentionContract)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticQwen2Arch();
    profile.n_layers = 24;
    profile.d_model = 896;
    profile.d_ff = 4864;
    profile.n_heads = 14;
    profile.n_kv_heads = 2;
    profile.head_dim = 64;
    profile.vocab_size = 151936;
    profile.max_seq_len = 4096;

    const WorkspaceMemoryGeometry geometry{
        .device = DeviceId::cpu(),
        .device_compute_units = 28,
        .batch_size = 1,
        .resident_graph_rows = 9,
        .max_context_rows = 4096,
        .local_d_ff = 4864,
        .local_query_heads = 14,
        .local_kv_heads = 2,
        .first_layer = 12,
        .last_layer = 23,
        .total_shards = 1,
    };
    const auto cardinality = attention::planAttentionWorkspaceCardinality(
        geometry.resident_graph_rows,
        geometry.batch_size);
    const auto runtime_contract =
        attention_workspace::cpuParallelRequirements({
            .compact_query_rows = cardinality.compact_query_rows,
            .local_query_heads = geometry.local_query_heads,
            .head_dim = profile.head_dim,
            .worker_count = geometry.device_compute_units,
        });

    ASSERT_NE(runtime_contract.find(attention_workspace::kPartialOutput), nullptr);
    ASSERT_NE(runtime_contract.find(attention_workspace::kPartialM), nullptr);
    ASSERT_NE(runtime_contract.find(attention_workspace::kPartialL), nullptr);
    // Summaries: max(224 rows x 3 slots, 27 context rows x 29 slots) = 783.
    const auto *numerators = runtime_contract.find(attention_workspace::kPartialOutput);
    EXPECT_EQ(numerators->size_bytes, 783u * 64u * sizeof(float));
    EXPECT_EQ(runtime_contract.find(attention_workspace::kPartialM)->size_bytes, 783u * sizeof(float));
    // Scores: max(224 x 2 producers, 27 x 28 producers) = 756 rows x 256.
    const auto *scores = runtime_contract.find(attention_workspace::kCPUCanonicalScores);
    ASSERT_NE(scores, nullptr);
    EXPECT_EQ(scores->size_bytes, 774144u);
    // 200,448 + 2 x 3,136 (64-byte aligned 3,132) + 774,144.
    EXPECT_EQ(runtime_contract.total_bytes_with_alignment(), 980864u);
    // The full-attention layers' RoPE borrows one set of CPU angle planes for
    // the graph's rows at the full head width; it coexists with attention.
    const auto rope_angles = cpu_rope_workspace::requirements({
        .graph_rows = geometry.batch_size * geometry.resident_graph_rows,
        .rotary_dim = profile.head_dim,
    });
    EXPECT_EQ(
        WorkspaceMemoryEstimator::estimate(profile, geometry),
        runtime_contract.total_bytes_with_alignment() + rope_angles.total_bytes_with_alignment());
}

TEST(Test__WorkspaceMemoryEstimator, GPU_HasMinimumFloor)
{
    // Even a tiny model publishes the complete non-MoE graph-family envelope.
    size_t bytes = WorkspaceMemoryEstimator::estimate(
        1, 128, 64, 256, 100, DeviceId::cuda(0));

    EXPECT_GE(bytes, 800ULL * 1024 * 1024);
}

/** @brief Exact local head geometry admits a non-divisible rank-local TP plan. */
TEST(Test__WorkspaceMemoryEstimator, ExactLocalQueryHeadsPermitUnevenTP4)
{
    auto profile = qwen35MoEProfile(false);
    profile.n_heads = 14;
    profile.n_kv_heads = 2;
    profile.head_dim = 64;

    auto exact = graphGeometry(
        DeviceId::rocm(0), /*local_d_ff=*/128, /*total_shards=*/4);
    exact.local_query_heads = 4;
    EXPECT_GT(WorkspaceMemoryEstimator::estimate(profile, exact), 0u);

    auto lossy = exact;
    lossy.local_query_heads = 0;
    EXPECT_THROW(
        WorkspaceMemoryEstimator::estimate(profile, lossy),
        std::runtime_error);
}

TEST(Test__WorkspaceMemoryEstimator, CUDA_AddsExactMoERequirementFactoryBytes)
{
    auto moe = qwen35MoEProfile(false);
    auto dense = moe;
    dense.expert_count = 0;
    dense.expert_used_count = 0;
    dense.expert_feed_forward_length = 0;
    dense.expert_shared_feed_forward_length = 0;

    const size_t dense_bytes = WorkspaceMemoryEstimator::estimate(
        dense, graphGeometry(DeviceId::cuda(0)));
    const size_t moe_bytes = WorkspaceMemoryEstimator::estimate(
        moe, graphGeometry(DeviceId::cuda(0)));
    const size_t exact_moe_bytes =
        MoEWorkspaceBuffers::cudaMoE(4096, 2048, 512, 256, 8)
            .total_bytes_with_alignment();

    EXPECT_EQ(moe_bytes - dense_bytes, exact_moe_bytes);
}

TEST(Test__WorkspaceMemoryEstimator, ROCm_AddsExactMoERequirementFactoryBytes)
{
    auto moe = qwen35MoEProfile(false);
    auto dense = moe;
    dense.expert_count = 0;
    dense.expert_used_count = 0;
    dense.expert_feed_forward_length = 0;
    dense.expert_shared_feed_forward_length = 0;

    const size_t dense_bytes = WorkspaceMemoryEstimator::estimate(
        dense, graphGeometry(DeviceId::rocm(0)));
    const size_t moe_bytes = WorkspaceMemoryEstimator::estimate(
        moe, graphGeometry(DeviceId::rocm(0)));
    const size_t exact_moe_bytes =
        MoEWorkspaceBuffers::rocmMoE(4096, 2048, 512, 256, 8)
            .total_bytes_with_alignment();

    EXPECT_EQ(moe_bytes - dense_bytes, exact_moe_bytes);
}

/**
 * @brief Stable fused-scatter names are one physical buffer, not one per layer.
 *
 * Every quantized GDN block declares the same captured workspace ABI. Adding a
 * second block with identical geometry must therefore leave admission bytes
 * unchanged. This reproduces the metadata-only overcharge that previously
 * summed one `rocm_scatter_partial_batched` descriptor per model layer while
 * runtime correctly canonicalized the name.
 */
TEST(Test__WorkspaceMemoryEstimator,
     ROCmFusedProjectionWorkspaceCanonicalizesAcrossLayers)
{
    const test::ScopedGDNProjectionArithmetic arithmetic(GDNProjectionArithmetic::Native);
    auto profile = qwen35MoEProfile(false);
    profile.expert_count = 0;
    profile.expert_used_count = 0;
    profile.expert_feed_forward_length = 0;
    profile.expert_shared_feed_forward_length = 0;

    const auto add_fused_gdn_bundle = [&](int layer)
    {
        const auto add_matrix = [&](std::string suffix,
                                    std::size_t output_columns)
        {
            TensorSizeInfo tensor;
            tensor.name = "blk." + std::to_string(layer) + suffix;
            tensor.quant_type = "Q8_K";
            tensor.elements = output_columns * size_t{2048};
            tensor.K = 2048;
            tensor.layer_index = layer;
            profile.tensors.push_back(std::move(tensor));
        };
        add_matrix(".attn_qkv.weight", 8192);
        add_matrix(".attn_gate.weight", 4096);
        add_matrix(".ssm_alpha.weight", 32);
        add_matrix(".ssm_beta.weight", 32);
    };

    add_fused_gdn_bundle(0);
    const size_t one_layer = WorkspaceMemoryEstimator::estimate(
        profile, graphGeometry(DeviceId::rocm(0)));

    add_fused_gdn_bundle(1);
    const size_t two_layers = WorkspaceMemoryEstimator::estimate(
        profile, graphGeometry(DeviceId::rocm(0)));

    EXPECT_EQ(two_layers, one_layer)
        << "A shared captured workspace name retains its maximum extent across "
           "serial layers; layer count cannot multiply physical bytes.";
}

/** @brief K/V conversion admission and runtime share one typed size policy. */
TEST(Test__WorkspaceMemoryEstimator,
     KVConversionContractRetainsConfiguredHorizonAndStablePair)
{
    const auto requirements =
        kv_cache_workspace::conversionRequirements({
            .configured_batch_size = 2,
            .configured_context_rows = 4096,
            .requested_graph_rows = 256,
            .requested_batch_size = 1,
            .conversion_row_bytes = 512,
            .native_row_bytes = 1024,
        });

    constexpr size_t kPerBufferBytes =
        size_t{2} * size_t{4096} * size_t{1024};
    ASSERT_EQ(requirements.buffers.size(), 2u);
    EXPECT_EQ(requirements.buffers[0].name,
              KVCacheWorkspaceBuffers::CONV_SCRATCH_K);
    EXPECT_EQ(requirements.buffers[1].name,
              KVCacheWorkspaceBuffers::CONV_SCRATCH_V);
    EXPECT_EQ(requirements.buffers[0].size_bytes, kPerBufferBytes);
    EXPECT_EQ(requirements.buffers[1].size_bytes, kPerBufferBytes);
    EXPECT_EQ(requirements.total_bytes_with_alignment(),
              2u * kPerBufferBytes);
}

/**
 * @brief Embedding ownership prices the exact retained token-ID descriptor.
 *
 * A nine-row LocalTP graph declares 36 bytes, aligned as one 256-byte serial
 * family member. Omitting that member previously left the production ROCm
 * interval plan four bytes beyond its admitted total after neighboring
 * descriptors reused the other 252 bytes of alignment padding.
 */
TEST(Test__WorkspaceMemoryEstimator,
     EmbeddingOwnerAddsCanonicalGraphStableTokenIdsABI)
{
    auto profile = qwen35MoEProfile(false);
    auto without_embedding = graphGeometry(DeviceId::rocm(0));
    without_embedding.resident_graph_rows = 9;
    without_embedding.owns_embedding = false;
    auto with_embedding = without_embedding;
    with_embedding.owns_embedding = true;

    const auto requirements = embedding_workspace::requirements({
        .graph_rows = 9,
    });
    ASSERT_EQ(requirements.buffers.size(), 1u);
    EXPECT_EQ(requirements.buffers.front().name,
              EmbeddingWorkspaceBuffers::TOKEN_IDS);
    EXPECT_EQ(requirements.buffers.front().size_bytes, 36u);
    EXPECT_EQ(requirements.total_bytes_with_alignment(), 256u);
    EXPECT_EQ(
        WorkspaceMemoryEstimator::estimate(profile, with_embedding) -
            WorkspaceMemoryEstimator::estimate(profile, without_embedding),
        requirements.total_bytes_with_alignment());
}

/**
 * @brief Reproduce the exact Qwen2 PP terminal-stage workspace admission miss.
 *
 * The historical serial family required 199,837,188 bytes. Its canonical
 * descriptor sum rounded to 199,837,440 bytes: quantized GEMM, full attention,
 * both independent K/V conversion pairs, and RoPE publications. Admission
 * formerly omitted the attention-owned pair and all RoPE state and reserved
 * only 195,633,920 bytes. Preserve that regression while deducting the exact
 * attention summaries retired by bounding query M to the admitted bucket.
 */
TEST(Test__WorkspaceMemoryEstimator,
     Qwen2ROCmPipelineStageCoversCanonicalAttentionAndRoPEABI)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticQwen2Arch();
    profile.n_layers = 24;
    profile.d_model = 896;
    profile.d_ff = 4864;
    profile.n_heads = 14;
    profile.n_kv_heads = 2;
    profile.head_dim = 64;
    profile.vocab_size = 151936;
    profile.max_seq_len = 4096;

    const auto add_matrix = [&](std::string name,
                                int layer,
                                std::size_t output_columns,
                                std::size_t input_columns)
    {
        TensorSizeInfo tensor;
        tensor.name = std::move(name);
        tensor.quant_type = "Q4_0";
        tensor.elements = output_columns * input_columns;
        tensor.K = input_columns;
        tensor.layer_index = layer;
        profile.tensors.push_back(std::move(tensor));
    };
    add_matrix("output.weight", -1, 151936, 896);
    for (int layer = 12; layer < 24; ++layer)
    {
        const std::string prefix = "blk." + std::to_string(layer);
        add_matrix(prefix + ".attn_q.weight", layer, 896, 896);
        add_matrix(prefix + ".attn_k.weight", layer, 128, 896);
        add_matrix(prefix + ".attn_v.weight", layer, 128, 896);
        add_matrix(prefix + ".attn_output.weight", layer, 896, 896);
        add_matrix(prefix + ".ffn_gate.weight", layer, 4864, 896);
        add_matrix(prefix + ".ffn_up.weight", layer, 4864, 896);
        add_matrix(prefix + ".ffn_down.weight", layer, 896, 4864);
    }

    const WorkspaceMemoryGeometry geometry{
        .device = DeviceId::rocm(1),
        .device_compute_units = 60,
        .batch_size = 1,
        .resident_graph_rows = 9,
        .max_context_rows = 4096,
        .local_d_ff = 4864,
        .local_query_heads = 14,
        .local_kv_heads = 2,
        .first_layer = 12,
        .last_layer = 23,
        .total_shards = 1,
    };

    const size_t removed_unadmitted_summaries =
        rocmAttentionDescriptorBytes(geometry, 14, 2, 64, geometry.max_context_rows) -
        rocmAttentionDescriptorBytes(geometry, 14, 2, 64, geometry.resident_graph_rows);
    // Account for ROCm's SerialGraphFamily buffers declared by Attention
    // (SPLIT_DONE_COUNTERS = 16 * 14 * 4 = 896B) and LMHeadStage
    // (ROCM_LM_HEAD_ARGMAX_COMPLETION = 256B aligned).
    constexpr std::size_t rocm_split_done_counters_bytes = 896ULL;
    constexpr std::size_t lm_head_argmax_completion_bytes = 256ULL;
    const std::size_t serial_family_control_bytes =
        rocm_split_done_counters_bytes + lm_head_argmax_completion_bytes;
    // Bounding wide-N (>= 16384) split-K scatter capacity to 16 partitions in
    // ROCmQuantisedGemmWorkspaceContract lowers LMHead (N=151936, rows=1) scatter
    // from 38,895,616 B to 9,723,904 B, leaving ffn_gate (N=4864, rows=9, kb=64)
    // at 11,206,656 B as the binding scatter envelope (-27,688,960 B exact).
    constexpr std::size_t retired_wide_n_scatter_bytes =
        (64ULL * 1ULL * 151936ULL - 64ULL * 9ULL * 4864ULL) * sizeof(float);
    const std::size_t runtime_serial_family_bytes =
        199837188ULL + serial_family_control_bytes - removed_unadmitted_summaries -
        retired_wide_n_scatter_bytes;
    const std::size_t aligned_canonical_admission_bytes =
        199837440ULL + serial_family_control_bytes - removed_unadmitted_summaries -
        retired_wide_n_scatter_bytes;
    const std::size_t admitted =
        WorkspaceMemoryEstimator::estimate(profile, geometry);
    EXPECT_EQ(admitted, aligned_canonical_admission_bytes);
    ASSERT_GE(admitted, runtime_serial_family_bytes);
    EXPECT_LT(admitted - runtime_serial_family_bytes, 256u)
        << "Only terminal descriptor alignment may exceed the runtime interval plan.";
}

/**
 * @brief A retained MTP sidecar is sized by verifier depth, not prefill rows.
 *
 * The sidecar projection runs only in the compact transaction. Varying the
 * unrelated main prefill bucket must therefore leave its physical workspace
 * unchanged. This catches the former 600-row charge for a three-row sidecar.
 */
TEST(Test__WorkspaceMemoryEstimator,
     ROCmRetainedMTPSidecarIgnoresMainPrefillBucket)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticMoEArch();
    profile.n_layers = 49;
    profile.mtp_layer_count = 1;
    profile.d_model = 3072;
    profile.d_ff = 1024;
    profile.n_heads = 32;
    profile.n_kv_heads = 2;
    profile.head_dim = 256;
    profile.vocab_size = 248320;
    profile.max_seq_len = 4096;

    TensorSizeInfo hybrid_marker;
    hybrid_marker.name = "blk.0.ssm_out.weight";
    hybrid_marker.layer_index = 0;
    profile.tensors.push_back(std::move(hybrid_marker));

    TensorSizeInfo sidecar;
    sidecar.name = "blk.48.nextn.eh_proj.weight";
    sidecar.quant_type = "Q8_K";
    sidecar.elements = size_t{3072} * size_t{6144};
    sidecar.K = 6144;
    sidecar.layer_index = 48;
    profile.tensors.push_back(std::move(sidecar));

    auto compact = graphGeometry(
        DeviceId::rocm(0), /*local_d_ff=*/256, /*total_shards=*/4);
    compact.first_layer = 48;
    compact.last_layer = 48;
    compact.local_query_heads = 8;
    compact.local_kv_heads = 2;
    compact.mtp_target_query_rows = 16;
    compact.resident_graph_rows = 32;

    auto large_prefill = compact;
    large_prefill.resident_graph_rows = 4096;

    EXPECT_EQ(
        WorkspaceMemoryEstimator::estimate(profile, compact),
        WorkspaceMemoryEstimator::estimate(profile, large_prefill));
}

/**
 * @brief The plan holds the scratch that a recurrent layer declares for its prefill.
 *
 * On ROCm a prompt of one request also needs the planes of the chunkwise parallel
 * recurrence. The plan left them out, and a Qwen3.5-4B server without MTP needed
 * 21 MB more workspace than it had admitted.
 */
TEST(Test__WorkspaceMemoryEstimator, RecurrentPrefillScratchMatchesItsStage)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticDenseArch();
    profile.n_layers = 1;
    profile.d_model = 2560;
    profile.d_ff = 9216;
    profile.n_heads = 16;
    profile.n_kv_heads = 4;
    profile.head_dim = 256;
    profile.vocab_size = 248320;
    profile.max_seq_len = 4096;
    profile.gdn_conv_kernel_size = 4;
    profile.gdn_state_size = 128;
    profile.gdn_inner_size = 4096;
    profile.gdn_group_count = 16;
    profile.gdn_time_step_rank = 32;
    for (const auto &[name, rows] : {std::pair{"blk.0.attn_qkv.weight", 8192}, std::pair{"blk.0.attn_gate.weight", 4096}})
    {
        TensorSizeInfo projection;
        projection.name = name;
        projection.quant_type = "Q8_0";
        projection.elements = static_cast<size_t>(rows) * 2560u;
        projection.K = 2560;
        projection.layer_index = 0;
        profile.tensors.push_back(std::move(projection));
    }
    TensorSizeInfo marker;
    marker.name = "blk.0.ssm_out.weight";
    marker.layer_index = 0;
    profile.tensors.push_back(std::move(marker));
    auto without_state = profile; // The planes of the parallel recurrence need the size of its state.
    without_state.gdn_state_size = 0;

    const auto declared = [](DeviceId device, int rows, int requests) {
        GDNRecurrenceStage::Params params;
        params.device_id = device;
        params.seq_len = rows * requests;
        params.request_count = requests;
        params.request_seq_len = rows;
        params.n_heads = 32;
        params.n_k_heads = 16;
        params.d_k = params.d_v = 128;
        const auto requirements = GDNRecurrenceStage(params).getWorkspaceRequirements(rows * requests);
        return requirements.find(GDNRecurrenceStage::WS_DEINTERLEAVE_SCRATCH)->size_bytes;
    };
    EXPECT_EQ(declared(DeviceId::rocm(0), 512, 1), 63049728u) << "as a server asked for it";
    for (const auto device : {DeviceId::rocm(0), DeviceId::cuda(0)})
        for (const int rows : {128, 512, 4096})
            for (const int requests : {1, 2, 4})
            {
                SCOPED_TRACE(device.to_string() + " rows " + std::to_string(rows) + " requests " + std::to_string(requests));
                auto geometry = graphGeometry(device, 9216, 1);
                geometry.batch_size = requests;
                geometry.resident_graph_rows = rows;
                geometry.local_query_heads = 16;
                geometry.local_kv_heads = 4;
                const auto parallel_recurrence = WorkspaceMemoryEstimator::estimate(profile, geometry) -
                                                 WorkspaceMemoryEstimator::estimate(without_state, geometry);
                const auto planes = static_cast<size_t>(rows) * requests * 3u * 4096u * sizeof(float);
                // Prompts run together or one at a time, over the same buffer.
                EXPECT_EQ(planes + parallel_recurrence, std::max(declared(device, rows, requests), declared(device, rows, 1)));
            }
}

/**
 * @brief Every production quantized codebook prices the same prepared ABI.
 *
 * Source codebooks change persistent packed-weight bytes, but ROCm prepares
 * every supported matrix into the same NativeQuantised execution contract. The
 * graph workspace therefore depends on N/K/rows and cannot vary by codebook.
 */
TEST(Test__WorkspaceMemoryEstimator,
     ROCmQuantizedWorkspaceIsCodebookIndependent)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticMoEArch();
    profile.n_layers = 1;
    profile.d_model = 3072;
    profile.d_ff = 1024;
    profile.n_heads = 32;
    profile.n_kv_heads = 2;
    profile.head_dim = 256;
    profile.vocab_size = 248320;
    profile.max_seq_len = 4096;

    TensorSizeInfo hybrid_marker;
    hybrid_marker.name = "blk.0.ssm_out.weight";
    hybrid_marker.layer_index = 0;
    profile.tensors.push_back(std::move(hybrid_marker));

    TensorSizeInfo projection;
    projection.name = "output.weight";
    projection.elements = size_t{248320} * size_t{3072};
    projection.K = 3072;
    projection.layer_index = -1;
    profile.tensors.push_back(std::move(projection));

    auto geometry = graphGeometry(
        DeviceId::rocm(0), /*local_d_ff=*/256, /*total_shards=*/4);
    geometry.resident_graph_rows = 16;
    geometry.local_query_heads = 8;
    geometry.local_kv_heads = 2;
    geometry.mtp_terminal_logits_layout =
        MTPTerminalLogitsLayout::FullVocabularyPerParticipant;

    size_t expected = 0u;
    size_t exercised_codebooks = 0u;
    for (int raw = 0; raw <= static_cast<int>(TensorType::MXFP4); ++raw)
    {
        const auto type = static_cast<TensorType>(raw);
        if (!isNativeQuantisedFormat(type) && !isInt8VnniFormat(type))
            continue;
        profile.tensors.back().quant_type = tensorTypeName(type);
        const size_t actual =
            WorkspaceMemoryEstimator::estimate(profile, geometry);
        if (exercised_codebooks == 0u)
            expected = actual;
        EXPECT_EQ(actual, expected) << "codebook=" << tensorTypeName(type);
        ++exercised_codebooks;
    }
    EXPECT_EQ(exercised_codebooks, 22u)
        << "The canonical NativeQuantised predicates must enumerate every supported quantized codebook.";
}

TEST(Test__WorkspaceMemoryEstimator, DeclaredMoERejectsIncompleteGeometry)
{
    auto profile = qwen35MoEProfile(false);
    profile.expert_used_count = 0;

    EXPECT_THROW(
        WorkspaceMemoryEstimator::estimate(
            profile, graphGeometry(DeviceId::cuda(0))),
        std::runtime_error);
}

/**
 * @brief The 122B follower must price the direct mapped graph, not a compact surrogate.
 *
 * At 768 rows the two ROCm formulas differ by roughly 100 MiB. The old
 * compact-only estimate admitted a graph after expert weights had consumed
 * the memory needed by its real `(rows, top_k)` workspace, causing a late
 * allocation failure during participant graph construction.
 */
TEST(Test__WorkspaceMemoryEstimator,
     ROCmRoutedParticipantMergesMappedAndCompactEndpointShapes)
{
    auto profile = qwen35MoEProfile(false);
    profile.d_model = 3072;
    profile.expert_feed_forward_length = 1024;

    auto geometry = graphGeometry(DeviceId::rocm(0));
    geometry.resident_graph_rows = 768;
    geometry.max_context_rows = 4096;
    geometry.apportioned_routed_experts = true;

    const auto add_expert_parent = [&](std::string suffix,
                                       std::size_t output_columns,
                                       std::size_t input_columns)
    {
        TensorSizeInfo tensor;
        tensor.name = "blk.0." + std::move(suffix);
        tensor.quant_type = "Q4_K_XL";
        tensor.elements = output_columns * input_columns *
                          static_cast<std::size_t>(profile.expert_count);
        tensor.K = input_columns;
        tensor.layer_index = 0;
        profile.tensors.push_back(std::move(tensor));
    };
    add_expert_parent("ffn_gate_exps.weight", 1024, 3072);
    add_expert_parent("ffn_up_exps.weight", 1024, 3072);
    add_expert_parent("ffn_down_exps.weight", 3072, 1024);

    WorkspaceRequirements direct = MoEWorkspaceBuffers::rocmMoE(
        /*max_seq_len=*/768,
        /*d_model=*/3072,
        /*intermediate=*/1024,
        /*num_experts=*/256,
        /*top_k=*/8);
    direct.merge(
        rocm::quantized_gemm_workspace::projectionRequirements(
            /*rows=*/768, /*N=*/1024, /*K=*/3072));
    const std::vector<int> fused_columns(/*count=*/16, /*value=*/1024);
    rocm::quantized_gemm_workspace::appendFusedProjectionRequirements(
        direct, /*rows=*/768, fused_columns);

    WorkspaceRequirements compact = MoEWorkspaceBuffers::rocmMoE(
        /*max_seq_len=*/768 * 8,
        /*d_model=*/3072,
        /*intermediate=*/1024,
        /*num_experts=*/256,
        /*top_k=*/1);
    compact.merge(
        rocm::quantized_gemm_workspace::projectionRequirements(
            /*rows=*/768 * 8, /*N=*/1024, /*K=*/3072));
    compact.merge(
        rocm::quantized_gemm_workspace::projectionRequirements(
            /*rows=*/768 * 8, /*N=*/3072, /*K=*/1024));

    direct.merge(compact);

    const size_t compact_only =
        MoEWorkspaceBuffers::rocmMoE(768 * 8, 3072, 1024, 256, 1)
            .total_bytes_with_alignment();
    const size_t actual =
        WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(
            profile, geometry);
    EXPECT_EQ(actual, direct.total_bytes_with_alignment());
    EXPECT_GT(actual, compact_only + 90ULL * 1024ULL * 1024ULL);
}

/**
 * @brief Every prepared quantized expert codebook shares one ROCm GEMM ABI.
 *
 * Source compression changes persistent expert bytes, not the NativeQuantised
 * activation/reduction workspace. This sweep prevents a fix for the model's
 * current Q4_K_XL source format from becoming a format-specific admission
 * branch when future checkpoints select any other supported codebook.
 */
TEST(Test__WorkspaceMemoryEstimator,
     ROCmRoutedParticipantQuantizedWorkspaceIsCodebookIndependent)
{
    auto profile = qwen35MoEProfile(false);
    auto geometry = graphGeometry(DeviceId::rocm(0));
    geometry.resident_graph_rows = 9;
    geometry.apportioned_routed_experts = true;

    const auto add_expert_parent = [&](std::string suffix,
                                       std::size_t output_columns,
                                       std::size_t input_columns)
    {
        TensorSizeInfo tensor;
        tensor.name = "blk.0." + std::move(suffix);
        tensor.elements = output_columns * input_columns *
                          static_cast<std::size_t>(profile.expert_count);
        tensor.K = input_columns;
        tensor.layer_index = 0;
        profile.tensors.push_back(std::move(tensor));
    };
    add_expert_parent("ffn_gate_exps.weight", 512, 2048);
    add_expert_parent("ffn_up_exps.weight", 512, 2048);
    add_expert_parent("ffn_down_exps.weight", 2048, 512);

    std::size_t expected = 0u;
    std::size_t exercised_codebooks = 0u;
    for (int raw = 0; raw <= static_cast<int>(TensorType::Q2_0); ++raw)
    {
        const TensorType type = static_cast<TensorType>(raw);
        if (!isNativeQuantisedFormat(type) && !isInt8VnniFormat(type))
            continue;
        for (TensorSizeInfo& tensor : profile.tensors)
            tensor.quant_type = tensorTypeName(type);

        const std::size_t actual =
            WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(
                profile, geometry);
        if (exercised_codebooks == 0u)
            expected = actual;
        EXPECT_EQ(actual, expected) << "codebook=" << tensorTypeName(type);
        ++exercised_codebooks;
    }
    EXPECT_EQ(exercised_codebooks, 23u);
    // The old observation included 128 half-gate slots in graph workspace.
    // Model-owned prepared gates retire that complete bank, independently of
    // the original quantized expert codebook or the selected router precision.
    constexpr size_t retired_half_router_bank_bytes =
        128ULL * 256ULL * 2048ULL * sizeof(uint16_t);
    // The grouped classifier adds one four-byte device publication, and the
    // ROCm FP16 split-K router workspace reserves ROCM_ROUTER_FP16_HIDDEN
    // (72 * 2048 * 2B = 294,912B) plus the expanded split-K partials delta
    // ((72 * 256 * 8 - 256 * 16) * 4B = 573,440B) for the 72-row compact bank.
    constexpr size_t rocm_fp16_router_workspace_delta =
        (72ULL * 2048ULL * sizeof(uint16_t)) +
        ((72ULL * 256ULL * 8ULL - 256ULL * 16ULL) * sizeof(float));
    EXPECT_EQ(expected, 240642048ULL + 256ULL + rocm_fp16_router_workspace_delta)
        << "The nine-row Qwen3.6-35B mapped/compact follower family must "
           "retain the exact typed ROCm MoE and NativeQuantised workspace ABI.";
    EXPECT_GE(expected, 365474564ULL - retired_half_router_bank_bytes)
        << "Admission must cover the mapped 40-layer serial plan observed by "
           "the production graph allocator.";
}

/** @brief FP16, BF16, and FP32 routed experts publish the same ROCm pointer ABI. */
TEST(Test__WorkspaceMemoryEstimator,
     ROCmRoutedParticipantFloatingFormatsSharePointerWorkspaceABI)
{
    auto profile = qwen35MoEProfile(false);
    auto geometry = graphGeometry(DeviceId::rocm(0));
    geometry.resident_graph_rows = 9;
    geometry.apportioned_routed_experts = true;

    const auto add_expert_parent = [&](std::string suffix,
                                       std::size_t output_columns,
                                       std::size_t input_columns)
    {
        TensorSizeInfo tensor;
        tensor.name = "blk.0." + std::move(suffix);
        tensor.elements = output_columns * input_columns *
                          static_cast<std::size_t>(profile.expert_count);
        tensor.K = input_columns;
        tensor.layer_index = 0;
        profile.tensors.push_back(std::move(tensor));
    };
    add_expert_parent("ffn_gate_exps.weight", 512, 2048);
    add_expert_parent("ffn_up_exps.weight", 512, 2048);
    add_expert_parent("ffn_down_exps.weight", 2048, 512);

    std::size_t expected = 0u;
    for (const std::string_view format : {"F16", "BF16", "F32"})
    {
        for (TensorSizeInfo& tensor : profile.tensors)
            tensor.quant_type = format;
        const std::size_t actual =
            WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(
                profile, geometry);
        if (expected == 0u)
            expected = actual;
        EXPECT_EQ(actual, expected) << "format=" << format;
    }

    WorkspaceRequirements base = MoEWorkspaceBuffers::rocmMoE(
        /*max_seq_len=*/9,
        /*d_model=*/2048,
        /*intermediate=*/512,
        /*num_experts=*/256,
        /*top_k=*/8);
    base.merge(MoEWorkspaceBuffers::rocmMoE(
        /*max_seq_len=*/72,
        /*d_model=*/2048,
        /*intermediate=*/512,
        /*num_experts=*/256,
        /*top_k=*/1));
    constexpr std::size_t kPointerArrayCount = 3u;
    constexpr std::size_t kAlignedPointerArrayBytes = 256u;
    EXPECT_EQ(
        expected,
        base.total_bytes_with_alignment() +
            kPointerArrayCount * kAlignedPointerArrayBytes +
            floating_gemm_abi::kBlasMatmulWorkspaceBytes);
}

/** @test All floating sources admit both wrapper and BLAS pointer triplets, without a GPU. */
TEST(Test__WorkspaceMemoryEstimator, CUDAFloatingExpertsIncludeNestedBLASPointerArrays)
{
    auto profile = qwen35MoEProfile(false);
    auto geometry = graphGeometry(DeviceId::cuda(0));
    geometry.apportioned_routed_experts = true;
    profile.tensors.clear();
    for (const std::string_view format : {"F16", "BF16", "F32"})
    {
        profile.tensors = {{"blk.0.ffn_gate_exps.weight", 0, std::string(format),
            size_t(512 * 2048) * profile.expert_count, 2048, 0}};
        for (int rows : {1, 8, 15, 129})
        {
            geometry.resident_graph_rows = rows;
            auto base = MoEWorkspaceBuffers::cudaMoE(rows, profile.d_model,
                profile.expert_feed_forward_length, profile.expert_count, profile.expert_used_count);
            base.merge(MoEWorkspaceBuffers::cudaMoE(rows * profile.expert_used_count, profile.d_model,
                profile.expert_feed_forward_length, profile.expert_count, 1));
            const size_t expected = base.total_bytes_with_alignment() +
                floating_gemm_abi::kBlasMatmulWorkspaceBytes + 3 * 256;
            EXPECT_EQ(WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(profile, geometry), expected)
                << format << " rows=" << rows;
            const auto contract = cuda::floating_gemm_workspace::projectionRequirements(rows, 512);
            EXPECT_EQ(contract.buffers.size(), 4u); // Three library pointer arrays plus library scratch; no blanket redirect.
            EXPECT_EQ(contract.find(GemmWorkspaceBuffers::CUDA_FP32_MAPPED_REDIRECT), nullptr);
            EXPECT_NE(contract.find(cuda::floating_gemm_workspace::kBatchedSameAAArray), nullptr);
        }
    }

}

/** @test The actual CUDA LM head refuses an unpriced mapped output at declaration. */
TEST(Test__WorkspaceMemoryEstimator, CUDAUnpricedMappedOutputIsRejectedDuringDeclaration)
{
    // Host-only metadata witness; the production stage reads isMapped(), not
    // a driver address or a runtime stream, when declaring its workspace.
    class MappedLogitsWitness final : public FP32Tensor
    {
    public:
        MappedLogitsWitness() : FP32Tensor({1, 16}) {}
        void publishMappedKind(bool mapped) { is_mapped_ = mapped; }
    } logits;
    LMHeadStage stage(LMHeadStage::Params{
        .device_id = DeviceId::cuda(0), .logits = &logits,
        .seq_len = 1, .d_model = 32, .vocab_size = 16});
    EXPECT_NO_THROW((void)stage.getWorkspaceRequirements(1, 16, 32));
    logits.publishMappedKind(true);
    EXPECT_THROW((void)stage.getWorkspaceRequirements(1, 16, 32), std::invalid_argument);
    logits.publishMappedKind(false);
}

/** @test Ordinary ROCm metadata and library/wrapper kernels compose one named scratch ABI. */
TEST(Test__WorkspaceMemoryEstimator, ROCmFloatingProjectionHasCanonicalLibraryAndPointerScratch)
{
    const auto library = rocm::floating_gemm_workspace::blasRequirements();
    const auto projection = rocm::floating_gemm_workspace::projectionRequirements();
    ASSERT_EQ(library.buffers.size(), 1u);
    EXPECT_EQ(library.buffers.front().name, floating_gemm_abi::kROCmBlasMatmulWorkspace);
    EXPECT_EQ(library.buffers.front().size_bytes, floating_gemm_abi::kBlasMatmulWorkspaceBytes);
    ASSERT_EQ(projection.buffers.size(), 4u);
    for (auto name : {GemmWorkspaceBuffers::ROCM_FP32_BATCH_A_PTRS,
                     GemmWorkspaceBuffers::ROCM_FP32_BATCH_B_PTRS,
                     GemmWorkspaceBuffers::ROCM_FP32_BATCH_C_PTRS})
    {
        const auto *buffer = projection.find(name);
        ASSERT_NE(buffer, nullptr);
        EXPECT_EQ(buffer->size_bytes, floating_gemm_abi::kMaxBatchedProjections * sizeof(void *));
        EXPECT_EQ(buffer->alignment, 256u);
    }
    EXPECT_EQ(projection.total_bytes_with_alignment(),
        library.total_bytes_with_alignment() + 3u * 256u);
}

TEST(Test__WorkspaceMemoryEstimator, Qwen35MoE4K_CoversObservedCUDAFamilyPlan)
{
    const auto profile = qwen35MoEProfile(true);
    const size_t bytes = WorkspaceMemoryEstimator::estimate(
        profile,
        graphGeometry(DeviceId::cuda(0)));

    constexpr size_t kObservedExactFamilyBytes = 1801622276ULL;
    EXPECT_GE(bytes, kObservedExactFamilyBytes)
        << "Preflight must reserve at least the exact production graph-family "
           "plan measured for Qwen3.6-35B-A3B at 4K rows.";
}

/** @test Continuations retain the same direct and compact route workspace as expert-only participants. */
TEST(Test__WorkspaceMemoryEstimator, ContinuationIncludesCompactExpertRouteWorkspace)
{
    const auto profile = qwen35MoEProfile(false);
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
        for (const int rows : {1, 16, 128, 768, 4096})
        {
            auto geometry = graphGeometry(device);
            geometry.resident_graph_rows = rows;
            const auto direct = WorkspaceMemoryEstimator::estimate(profile, geometry);
            geometry.compact_routed_expert_token_rows = rows;
            const auto combined = WorkspaceMemoryEstimator::estimate(profile, geometry);
            auto expected = device.is_cuda()
                ? MoEWorkspaceBuffers::cudaMoE(rows, 2048, 512, 256, 8)
                : MoEWorkspaceBuffers::rocmMoE(rows, 2048, 512, 256, 8);
            const auto direct_routes = expected.total_bytes_with_alignment();
            expected.merge(device.is_cuda()
                ? MoEWorkspaceBuffers::cudaMoE(rows * 8, 2048, 512, 256, 1)
                : MoEWorkspaceBuffers::rocmMoE(rows * 8, 2048, 512, 256, 1));
            EXPECT_EQ(combined - direct, expected.total_bytes_with_alignment() - direct_routes)
                << device.toString() << " rows=" << rows;
        }
}

/** @test Every quantized continuation retains the compact expert projection ABI by stable name. */
TEST(Test__WorkspaceMemoryEstimator, ContinuationIncludesCompactQuantizedProjectionWorkspace)
{
    auto profile = qwen35MoEProfile(false);
    profile.tensors = {
        {"blk.0.ffn_gate_exps.weight", 0, "", size_t(512 * 2048) * 256, 2048, 0},
        {"blk.0.ffn_up_exps.weight", 0, "", size_t(512 * 2048) * 256, 2048, 0},
        {"blk.0.ffn_down_exps.weight", 0, "", size_t(2048 * 512) * 256, 512, 0},
    };
    for (int raw = 0; raw <= static_cast<int>(TensorType::MXFP4); ++raw)
    {
        const auto type = static_cast<TensorType>(raw);
        if (!isNativeQuantisedFormat(type) && !isInt8VnniFormat(type))
            continue;
        for (auto &tensor : profile.tensors)
            tensor.quant_type = tensorTypeName(type);
        for (const int rows : {1, 16, 128, 768, 4096})
        {
            auto geometry = graphGeometry(DeviceId::rocm(0));
            geometry.resident_graph_rows = rows;
            geometry.apportioned_routed_experts = true;
            const auto direct_bytes = WorkspaceMemoryEstimator::estimate(profile, geometry);
            geometry.compact_routed_expert_token_rows = rows;
            const auto combined_bytes = WorkspaceMemoryEstimator::estimate(profile, geometry);

            auto direct = MoEWorkspaceBuffers::rocmMoE(rows, 2048, 512, 256, 8);
            direct.merge(rocm::quantized_gemm_workspace::projectionRequirements(rows, 512, 2048));
            direct.merge(rocm::quantized_gemm_workspace::projectionRequirements(rows, 2048, 512));
            rocm::quantized_gemm_workspace::appendFusedProjectionRequirements(
                direct, rows, std::vector<int>(16, 512));
            auto combined = direct;
            combined.merge(MoEWorkspaceBuffers::rocmMoE(rows * 8, 2048, 512, 256, 1));
            combined.merge(rocm::quantized_gemm_workspace::projectionRequirements(rows * 8, 512, 2048));
            combined.merge(rocm::quantized_gemm_workspace::projectionRequirements(rows * 8, 2048, 512));
            EXPECT_EQ(combined_bytes - direct_bytes,
                combined.total_bytes_with_alignment() - direct.total_bytes_with_alignment())
                << tensorTypeName(type) << " rows=" << rows;
        }
    }
}

/** @test Floating compact endpoints merge their output bank with the direct graph on both GPUs. */
TEST(Test__WorkspaceMemoryEstimator, ContinuationIncludesCompactFloatingProjectionWorkspace)
{
    auto profile = qwen35MoEProfile(false);
    profile.tensors = {
        {"blk.0.ffn_gate_exps.weight", 0, "", size_t(512 * 2048) * 256, 2048, 0},
        {"blk.0.ffn_down_exps.weight", 0, "", size_t(2048 * 512) * 256, 512, 0},
    };
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
        for (const auto format : {"F16", "BF16", "F32"})
            for (const int rows : {1, 16, 128, 768, 4096})
            {
                for (auto &tensor : profile.tensors)
                    tensor.quant_type = format;
                auto geometry = graphGeometry(device);
                geometry.apportioned_routed_experts = true;
                geometry.resident_graph_rows = rows;
                const auto direct_bytes = WorkspaceMemoryEstimator::estimate(profile, geometry);
                geometry.compact_routed_expert_token_rows = rows;
                const auto combined_bytes = WorkspaceMemoryEstimator::estimate(profile, geometry);
                auto direct = device.is_cuda()
                    ? MoEWorkspaceBuffers::cudaMoE(rows, 2048, 512, 256, 8)
                    : MoEWorkspaceBuffers::rocmMoE(rows, 2048, 512, 256, 8);
                if (device.is_cuda())
                    direct.merge(cuda::floating_gemm_workspace::projectionRequirements(rows, 2048));
                auto combined = direct;
                combined.merge(device.is_cuda()
                    ? MoEWorkspaceBuffers::cudaMoE(rows * 8, 2048, 512, 256, 1)
                    : MoEWorkspaceBuffers::rocmMoE(rows * 8, 2048, 512, 256, 1));
                if (device.is_cuda())
                    combined.merge(cuda::floating_gemm_workspace::projectionRequirements(rows * 8, 2048));
                EXPECT_EQ(combined_bytes - direct_bytes,
                    combined.total_bytes_with_alignment() - direct.total_bytes_with_alignment())
                    << device.toString() << " " << format << " rows=" << rows;
            }
}

/**
 * @brief Largest-bucket admission must dominate intermediate attention peaks.
 *
 * CUDA's 4096-row direct plan needs no context summaries while its 3072-row
 * plan does. Use an otherwise small dense metadata profile so unrelated GEMM
 * storage cannot hide that missing contribution. Both vendors and TP through
 * eight participants owe the same graph-family capacity invariant.
 */
TEST(Test__WorkspaceMemoryEstimator, PrefillFamilyCoversIntermediateAttentionBuckets)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticQwen2Arch();
    profile.n_layers = 1;
    profile.d_model = 24 * 256;
    profile.d_ff = 1;
    profile.n_heads = 24;
    profile.n_kv_heads = 4;
    profile.head_dim = 256;
    profile.vocab_size = 1;
    profile.max_seq_len = 4096;
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        for (const int tp : {1, 2, 4, 8})
        {
            for (const int context : {4096, 16384})
            {
                auto geometry = graphGeometry(device, 1, tp);
                geometry.last_layer = 0;
                geometry.max_context_rows = context;
                const auto family = WorkspaceMemoryEstimator::estimate(profile, geometry);
                for (const int rows : {32, 128, 512, 1024, 2048, 3072})
                {
                    geometry.resident_graph_rows = rows;
                    EXPECT_GE(family, WorkspaceMemoryEstimator::estimate(profile, geometry))
                        << device.toString() << " TP=" << tp
                        << " context=" << context << " M=" << rows;
                }
            }
        }
    }
}

/**
 * @brief Replicated MTP attention cannot inherit the main model's TP head slice.
 *
 * Changing only the retained-head declaration must admit the additional live
 * conversion widths. The old estimator reserved identical bytes for both
 * profiles and failed Qwen3.8 TP2 materialization at 262,144 tokens. The paired
 * disabled control proves that mere presence of learned weights costs nothing
 * when the request topology does not retain MTP execution.
 */
TEST(Test__WorkspaceMemoryEstimator, RetainedMTPAttentionUsesReplicatedHeadGeometry)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticDenseArch();
    profile.d_model = 5120;
    profile.d_ff = 17408;
    profile.n_heads = 24;
    profile.n_kv_heads = 4;
    profile.head_dim = 256;
    profile.vocab_size = 248320;
    profile.max_seq_len = 262144;
    installQwen122HybridLayerInventory(profile);
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    for (const int tp : {1, 2, 4, 8})
    for (const int context : {4096, 32768, 262144})
    for (const int rows : {1, 17, 384, 512})
    {
        SCOPED_TRACE(::testing::Message() << device.toString() << " TP=" << tp
            << " context=" << context << " rows=" << rows);
        auto geometry = graphGeometry(device, profile.d_ff / tp, tp);
        geometry.last_layer = 47;
        geometry.resident_graph_rows = rows;
        geometry.max_context_rows = context;
        geometry.local_query_heads = profile.n_heads / tp;
        geometry.local_kv_heads = std::max(1, profile.n_kv_heads / tp);
        geometry.mtp_target_query_rows = 16;
        profile.mtp_layer_count = 0;
        const auto sharded_only = WorkspaceMemoryEstimator::estimate(profile, geometry);
        profile.mtp_layer_count = 1;
        const auto with_replicated_head = WorkspaceMemoryEstimator::estimate(profile, geometry);
        size_t additional_live_bytes = 0;
        if (device.is_gpu())
        {
            // K/V conversion belongs to two distinct consumers: attention and
            // the cache. Each owns one K and one V buffer over the full horizon.
            additional_live_bytes = size_t{4} * sizeof(float) * context * profile.head_dim *
                (profile.n_kv_heads - geometry.local_kv_heads);
        }
        else
        {
            const auto bytes = [&](int heads)
            {
                return attention_workspace::cpuParallelRequirements({
                    .compact_query_rows = attention::kMaxGroupedVerifierAttentionRows,
                    .local_query_heads = heads, .head_dim = profile.head_dim,
                    .worker_count = geometry.device_compute_units}).total_bytes_with_alignment();
            };
            additional_live_bytes = bytes(profile.n_heads) - bytes(geometry.local_query_heads);
        }
        ASSERT_GE(with_replicated_head, sharded_only);
        EXPECT_GE(with_replicated_head - sharded_only, additional_live_bytes);

        geometry.mtp_target_query_rows = 0;
        const auto disabled_with_heads = WorkspaceMemoryEstimator::estimate(profile, geometry);
        profile.mtp_layer_count = 0;
        EXPECT_EQ(disabled_with_heads, WorkspaceMemoryEstimator::estimate(profile, geometry));
    }
}

TEST(Test__WorkspaceMemoryEstimator,
     Qwen122TP2_CoversExactAttentionAndFloatingProjectionArenas)
{
    auto profile = qwen35MoEProfile(true);
    profile.architecture = llaminar2::test::syntheticMoEArch();
    profile.d_model = 3072;
    profile.d_ff = 1024;
    profile.n_heads = 32;
    profile.n_kv_heads = 2;
    profile.head_dim = 256;
    profile.expert_feed_forward_length = 1024;
    installQwen122HybridLayerInventory(profile);

    TensorSizeInfo full_attention_q_gate;
    full_attention_q_gate.name = "blk.3.attn_q.weight";
    full_attention_q_gate.quant_type = "BF16";
    full_attention_q_gate.elements = size_t{16384} * size_t{3072};
    full_attention_q_gate.K = 3072;
    full_attention_q_gate.layer_index = 3;
    profile.tensors.push_back(std::move(full_attention_q_gate));

    TensorSizeInfo gdn_qkv;
    gdn_qkv.name = "blk.0.attn_qkv.weight";
    gdn_qkv.quant_type = "BF16";
    gdn_qkv.elements = size_t{12288} * size_t{3072};
    gdn_qkv.K = 3072;
    gdn_qkv.layer_index = 0;
    profile.tensors.push_back(std::move(gdn_qkv));

    TensorSizeInfo gdn_gate;
    gdn_gate.name = "blk.0.attn_gate.weight";
    gdn_gate.quant_type = "BF16";
    gdn_gate.elements = size_t{8192} * size_t{3072};
    gdn_gate.K = 3072;
    gdn_gate.layer_index = 0;
    profile.tensors.push_back(std::move(gdn_gate));

    const size_t bytes = WorkspaceMemoryEstimator::estimate(
        profile,
        graphGeometry(DeviceId::cuda(0), /*local_d_ff=*/512,
                      /*total_shards=*/2));

    // The historical family receipt included a redirect for eight 4096 x 8192
    // FP32 projections. This device-owned output family does not use it.
    constexpr size_t kObservedExactFamilyBytes = 4232756740ULL;
    constexpr size_t kRetiredRedirectBytes = 8ULL * 4096 * 8192 * sizeof(float);
    EXPECT_GE(bytes, kObservedExactFamilyBytes - kRetiredRedirectBytes)
        << "The 122B TP2 preflight must cover CUDA FA2 context summaries, "
           "floating projection pointer/BLAS scratch, and the existing MoE/GDN family.";
}

TEST(Test__WorkspaceMemoryEstimator,
     Qwen122TP2Depth15CoversRetainedMTPSerialFamily)
{
    auto profile = qwen35MoEProfile(true);
    profile.architecture = llaminar2::test::syntheticMoEArch();
    profile.d_model = 3072;
    profile.d_ff = 1024;
    profile.n_heads = 32;
    profile.n_kv_heads = 2;
    profile.head_dim = 256;
    profile.expert_feed_forward_length = 1024;
    installQwen122HybridLayerInventory(profile);

    TensorSizeInfo full_attention_q_gate;
    full_attention_q_gate.name = "blk.3.attn_q.weight";
    full_attention_q_gate.quant_type = "BF16";
    full_attention_q_gate.elements = size_t{16384} * size_t{3072};
    full_attention_q_gate.K = 3072;
    full_attention_q_gate.layer_index = 3;
    profile.tensors.push_back(std::move(full_attention_q_gate));

    auto geometry = graphGeometry(
        DeviceId::cuda(0), /*local_d_ff=*/512, /*total_shards=*/2);
    geometry.resident_graph_rows = 16;
    geometry.mtp_target_query_rows = 16;
    geometry.local_query_head_start = 0;
    geometry.local_query_heads = 16;
    geometry.first_layer = 0;
    geometry.last_layer = 47;

    const size_t bytes = WorkspaceMemoryEstimator::estimate(
        profile, geometry);
    constexpr size_t kObservedExactDepth15SerialFamilyBytes =
        2288657668ULL;
    EXPECT_GE(bytes, kObservedExactDepth15SerialFamilyBytes)
        << "Depth-fifteen admission must price the retained main, grouped-verifier, and MTP namespaces before loading experts.";
}

/**
 * @brief Reproduce the retained ROCm TP4 matrix family that defeated preflight.
 *
 * The production Q8_K_XL model prepares every quantized codebook into the same
 * NativeQuantised ABI.  In particular, the mirrored vocabulary head needs a
 * 16-row split-K arena while the replicated MTP projector owns the widest K.
 * This inventory is metadata-only and therefore remains a fast device-free
 * regression for the exact late graph-materialization failure.
 */
TEST(Test__WorkspaceMemoryEstimator,
     Qwen122ROCmTP4Depth15CoversExactQuantizedGemmFamily)
{
    const test::ScopedGDNProjectionArithmetic arithmetic(GDNProjectionArithmetic::Native);
    auto profile = qwen35MoEProfile(false);
    profile.architecture = llaminar2::test::syntheticMoEArch();
    profile.d_model = 3072;
    profile.d_ff = 1024;
    profile.n_heads = 32;
    profile.n_kv_heads = 2;
    profile.head_dim = 256;
    profile.vocab_size = 248320;
    profile.expert_feed_forward_length = 1024;
    profile.mtp_layer_count = 1;
    installQwen122HybridLayerInventory(profile);

    const auto add_matrix = [&](std::string name,
                                int layer,
                                std::size_t n,
                                std::size_t k)
    {
        TensorSizeInfo tensor;
        tensor.name = std::move(name);
        tensor.quant_type = "Q8_K";
        tensor.elements = n * k;
        tensor.K = k;
        tensor.layer_index = layer;
        profile.tensors.push_back(std::move(tensor));
    };
    add_matrix("output.weight", -1, 248320, 3072);
    add_matrix("blk.48.nextn.eh_proj.weight", 48, 3072, 6144);
    add_matrix("blk.0.attn_qkv.weight", 0, 12288, 3072);
    add_matrix("blk.0.attn_gate.weight", 0, 8192, 3072);
    add_matrix("blk.0.ssm_alpha.weight", 0, 64, 3072);
    add_matrix("blk.0.ssm_beta.weight", 0, 64, 3072);
    add_matrix("blk.3.attn_q.weight", 3, 16384, 3072);
    add_matrix("blk.3.attn_k.weight", 3, 512, 3072);
    add_matrix("blk.3.attn_v.weight", 3, 512, 3072);

    /*
     * Routed parents retain all 256 experts in one 3-D inventory entry. Their
     * logical K is one expert matrix's K, while `elements` includes the outer
     * expert axis. This is the real GGUF geometry that exposed a 10+ GiB
     * phantom split-K charge when the expert count was mistaken for K.
     */
    const auto add_expert_parent = [&](std::string name,
                                       std::size_t n,
                                       std::size_t k)
    {
        TensorSizeInfo tensor;
        tensor.name = std::move(name);
        tensor.quant_type = "Q8_K";
        tensor.elements = n * k *
                          static_cast<std::size_t>(profile.expert_count);
        tensor.K = k;
        tensor.layer_index = 0;
        profile.tensors.push_back(std::move(tensor));
    };
    add_expert_parent("blk.0.ffn_gate_exps.weight", 1024, 3072);
    add_expert_parent("blk.0.ffn_up_exps.weight", 1024, 3072);
    add_expert_parent("blk.0.ffn_down_exps.weight", 3072, 1024);

    auto geometry = graphGeometry(
        DeviceId::rocm(0), /*local_d_ff=*/256, /*total_shards=*/4);
    geometry.resident_graph_rows = 600;
    geometry.max_context_rows = 4096;
    geometry.shard_index = 0;
    geometry.has_exact_tensor_parallel_assignment = true;
    geometry.local_d_ff_start = 0;
    geometry.local_query_head_start = 0;
    geometry.local_query_heads = 8;
    geometry.local_kv_head_start = 0;
    geometry.local_kv_heads = 2;
    geometry.local_vocab_start = 0;
    geometry.local_vocab = 62080;
    geometry.first_layer = 0;
    geometry.last_layer = 47;
    geometry.mtp_target_query_rows = 16;
    geometry.mtp_terminal_logits_layout =
        MTPTerminalLogitsLayout::FullVocabularyPerParticipant;

    WorkspaceRequirements gemm_contract =
        rocm::quantized_gemm_workspace::projectionRequirements(
            /*rows=*/16, /*N=*/248320, /*K=*/3072);
    gemm_contract.merge(
        rocm::quantized_gemm_workspace::projectionRequirements(
            /*rows=*/600, /*N=*/3072, /*K=*/6144));
    const std::array<int, 4> gdn_fused_columns = {
        3072, 2048, 16, 16};
    rocm::quantized_gemm_workspace::appendFusedProjectionRequirements(
        gemm_contract, /*rows=*/600, gdn_fused_columns);

    // Bounding wide-N (>= 16384) split-K scatter capacity to 16 partitions in
    // ROCmQuantisedGemmWorkspaceContract retires 48 * 16 * 248320 * 4 B (727.5 MiB)
    // of unused LMHead split-K partial storage from both planner and runtime.
    constexpr std::size_t retired_wide_n_scatter_bytes =
        48ULL * 16ULL * 248320ULL * sizeof(float);
    EXPECT_EQ(
        gemm_contract.total_bytes_with_alignment(),
        1089370368ULL - retired_wide_n_scatter_bytes)
        << "The metadata contract must remain byte-identical to the runtime "
           "ROCm kernel ABI.";

    const std::size_t bytes =
        WorkspaceMemoryEstimator::estimate(profile, geometry);
    const size_t removed_unadmitted_summaries =
        rocmAttentionDescriptorBytes(geometry, 8, 2, 256, geometry.max_context_rows) -
        rocmAttentionDescriptorBytes(geometry, 8, 2, 256, geometry.resident_graph_rows);
    // This recorded runtime anchor predates model-owned half router gates.
    // Retire precisely its 128-slot gate bank; every remaining live interval
    // retains the original lower/upper admission bounds below.
    constexpr size_t retired_half_router_bank_bytes =
        128ULL * 256ULL * 3072ULL * sizeof(uint16_t);
    // It also predates the chunkwise parallel recurrence, for which the main
    // prefill declares its planes (16 local value heads).
    const std::size_t parallel_recurrence_bytes =
        gdn::gdnWYPrefillWorkspaceFloats(geometry.resident_graph_rows, 16, 128, 128) * sizeof(float);
    const std::size_t exact_runtime_serial_family_bytes =
        2546278148ULL - removed_unadmitted_summaries - retired_half_router_bank_bytes -
        retired_wide_n_scatter_bytes + parallel_recurrence_bytes;
    EXPECT_GE(bytes, exact_runtime_serial_family_bytes)
        << "Preflight must cover the runtime interval plan before expert "
           "weights consume the remaining VRAM.";
    EXPECT_LE(
        bytes,
        exact_runtime_serial_family_bytes + 33ULL * 1024ULL * 1024ULL)
        << "The typed contract should not strand meaningful expert capacity "
           "behind a coarse safety reserve. The final MiB covers the routed "
           "fused-scatter ABI added by the explicit expert-parent inventory.";
}

/**
 * @brief Prove admission and graph stages share exact rollback bytes on both GPUs.
 *
 * Every rank of TP1/2/4/8 is included because GDN Q/K and value heads use a
 * linked modular assignment. A rank- or backend-specific approximation would
 * recreate the late allocation failure on a different topology.
 */
TEST(Test__WorkspaceMemoryEstimator,
     Qwen122Depth15GDNStateContractIsExactForCUDAAndROCmTP1ThroughTP8)
{
    auto profile = qwen35MoEProfile(true);
    profile.d_model = 3072;
    profile.d_ff = 1024;
    profile.n_heads = 32;
    profile.n_kv_heads = 2;
    profile.head_dim = 256;
    profile.expert_feed_forward_length = 1024;
    installQwen122HybridLayerInventory(profile);

    constexpr std::size_t kGDNLayerCount = 36;
    for (const DeviceId device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        for (const int tp : {1, 2, 4, 8})
        {
            for (int rank = 0; rank < tp; ++rank)
            {
                auto geometry = graphGeometry(
                    device,
                    /*local_d_ff=*/std::max(1, 1024 / tp),
                    tp);
                geometry.resident_graph_rows = 16;
                geometry.first_layer = 0;
                geometry.last_layer = 47;
                geometry.local_query_head_start = rank * (32 / tp);
                geometry.local_query_heads = 32 / tp;

                const std::size_t ordinary =
                    WorkspaceMemoryEstimator::estimate(profile, geometry);
                geometry.mtp_target_query_rows = 16;
                const std::size_t retained =
                    WorkspaceMemoryEstimator::estimate(profile, geometry);

                const auto assignment = GDNHeadAssignment::fromPartition(
                    /*global_key_heads=*/16,
                    /*global_value_heads=*/64,
                    geometry.local_query_head_start,
                    geometry.local_query_heads,
                    /*partition_total=*/32);
                const auto recurrence =
                    gdn_workspace::recurrenceStateFootprint(
                        /*slot_rows=*/16,
                        /*request_count=*/1,
                        assignment.localValueHeads(),
                        /*key_width=*/128,
                        /*value_width=*/128,
                        geometry.device.is_cpu() ? GDNStateStorage::CPUFixedEpoch : GDNStateStorage::DeviceDense);
                const auto short_conv =
                    gdn_workspace::shortConvStateFootprint(
                        /*slot_rows=*/16,
                        /*request_count=*/1,
                        static_cast<int>(assignment.localFusedRows(128)),
                        /*kernel_size=*/4);
                const auto align256 = [](std::size_t bytes)
                {
                    return (bytes + 255u) & ~std::size_t{255u};
                };
                const std::size_t expected =
                    kGDNLayerCount *
                        (align256(recurrence.slot_bytes) +
                         align256(short_conv.slot_bytes)) +
                    align256(recurrence.work_bytes) +
                    align256(short_conv.work_bytes);

                EXPECT_EQ(retained - ordinary, expected)
                    << "device=" << device.toString()
                    << " tp=" << tp << " rank=" << rank;
            }
        }
    }
}

/**
 * @brief Compare CPU MTP admission with the actual production stage name family.
 *
 * Each recurrence layer builds retained immutable checkpoints and one shared
 * raw log directly, so no separate mutable work bank is admitted. Merge actual
 * production requirements by stable names instead of reproducing the planner's
 * footprint arithmetic or its layer multiplier. Canonical serialization still
 * includes complete phase/history bytes without allocating an extra live bank.
 * Request widths cover shallow verification, fixed-epoch boundaries, and a
 * crossing epoch; layer ranges distinguish six-layer and full 36-layer banks.
 */
TEST(Test__WorkspaceMemoryEstimator,
     CPUSharedGDNSnapshotPerLayerWorkspaceMatchesProductionStageFamily)
{
    auto profile = qwen35MoEProfile(true);
    profile.d_model = 3072;
    profile.d_ff = 1024;
    profile.n_heads = 32;
    profile.n_kv_heads = 2;
    profile.head_dim = 256;
    profile.expert_feed_forward_length = 1024;
    installQwen122HybridLayerInventory(profile);

    for (const int last_layer : {7, 47})
        for (const int requests : {1, 2, 3})
            for (const int width : {1, 2, 8, 9, 16})
            {
                SCOPED_TRACE(::testing::Message() << "last_layer=" << last_layer
                    << " requests=" << requests << " width=" << width);
                const int flattened_rows = requests * width;
                auto geometry = graphGeometry(DeviceId::cpu(), /*local_d_ff=*/1024);
                geometry.cpu_execution = test::kSyntheticCPUExecutionGeometry;
                geometry.device_compute_units = 28;
                geometry.batch_size = requests;
                geometry.resident_graph_rows = flattened_rows;
                geometry.local_query_head_start = 0;
                geometry.local_query_heads = profile.n_heads;
                geometry.local_kv_heads = profile.n_kv_heads;
                geometry.first_layer = 0;
                geometry.last_layer = last_layer;
                const size_t ordinary = WorkspaceMemoryEstimator::estimate(profile, geometry);
                geometry.mtp_target_query_rows = flattened_rows;
                const size_t retained = WorkspaceMemoryEstimator::estimate(profile, geometry);

                const auto assignment = GDNHeadAssignment::fromPartition(
                    profile.gdn_group_count, profile.gdn_time_step_rank,
                    /*query_head_start=*/0, profile.n_heads, profile.n_heads);
                WorkspaceRequirements stage_family;
                size_t recurrent_layers = 0;
                for (int layer = 0; layer <= last_layer; ++layer)
                {
                    if ((layer + 1) % profile.full_attention_interval == 0)
                        continue;
                    ++recurrent_layers;
                    GDNRecurrenceStage::Params recurrence;
                    recurrence.device_id = DeviceId::cpu();
                    recurrence.seq_len = flattened_rows;
                    recurrence.request_count = requests;
                    recurrence.request_seq_len = width;
                    recurrence.n_heads = assignment.localValueHeads();
                    recurrence.n_k_heads = profile.gdn_group_count;
                    recurrence.d_k = profile.gdn_state_size;
                    recurrence.d_v = profile.gdn_state_size;
                    recurrence.layer_idx = layer;
                    recurrence.workspace_namespace = "grouped_mtp_verifier";
                    recurrence.speculative_state_slot_rows = flattened_rows;
                    GDNRecurrenceStage recurrence_stage(recurrence);
                    const auto recurrence_requirements =
                        recurrence_stage.getWorkspaceRequirements(width);
                    ASSERT_EQ(recurrence_requirements.buffers.size(),1u);
                    EXPECT_TRUE(recurrence_requirements.buffers.front().name.starts_with(
                        GDNRecurrenceStage::WS_SPECULATIVE_STATE_SLOTS));
                    stage_family.merge(recurrence_requirements);

                    ShortConv1dStage::Params convolution;
                    convolution.device_id = DeviceId::cpu();
                    convolution.seq_len = flattened_rows;
                    convolution.request_count = requests;
                    convolution.request_seq_len = width;
                    convolution.channels = static_cast<int>(
                        assignment.localFusedRows(profile.gdn_state_size));
                    convolution.kernel_size = profile.gdn_conv_kernel_size;
                    convolution.layer_idx = layer;
                    convolution.workspace_namespace = "grouped_mtp_verifier";
                    convolution.speculative_state_slot_rows = flattened_rows;
                    ShortConv1dStage convolution_stage(convolution);
                    const auto convolution_requirements =
                        convolution_stage.getWorkspaceRequirements(width);
                    ASSERT_EQ(convolution_requirements.buffers.size(), 1u);
                    stage_family.merge(convolution_requirements);
                }
                ASSERT_GT(recurrent_layers, 1u);
                EXPECT_EQ(stage_family.buffers.size(),2u*recurrent_layers);
                ASSERT_GE(retained, ordinary);
                const size_t production_family_bytes = stage_family.total_bytes_with_alignment();
                EXPECT_EQ(retained - ordinary, production_family_bytes);
            }
}

/**
 * @brief CPU recurrence admits only retained slots with independent role ownership.
 *
 * Different head geometries keep their own immutable payloads; serial layers and
 * independently replayable roles all retain distinct slot names. No namespace
 * can introduce a second complete mutable recurrence bank.
 */
TEST(Test__WorkspaceMemoryEstimator,
     CPUSharedGDNSnapshotPerLayerWorkspaceRetainsOnlyIndependentSlotPayloads)
{
    const auto requirements_for=[](int layer,int heads,const std::string &role)
    {
        GDNRecurrenceStage::Params params;
        params.device_id = DeviceId::cpu();
        params.seq_len = 6;
        params.request_count = 2;
        params.request_seq_len = 3;
        params.n_heads = heads;
        params.n_k_heads = 2;
        params.d_k = 7;
        params.d_v = 17;
        params.layer_idx = layer;
        params.workspace_namespace = role;
        params.speculative_state_slot_rows = 6;
        GDNRecurrenceStage stage(params);
        return stage.getWorkspaceRequirements(3);
    };
    const auto small=requirements_for(0,2,"grouped_mtp_verifier");
    const auto large=requirements_for(1,4,"grouped_mtp_verifier");
    const auto independent=requirements_for(0,2,"live_mtp_request_batch");
    ASSERT_EQ(small.buffers.size(),1u);
    ASSERT_EQ(large.buffers.size(),1u);
    ASSERT_EQ(independent.buffers.size(),1u);
    EXPECT_TRUE(small.buffers.front().name.starts_with(GDNRecurrenceStage::WS_SPECULATIVE_STATE_SLOTS));
    EXPECT_NE(small.buffers.front().name,large.buffers.front().name);
    EXPECT_NE(independent.buffers.front().name,small.buffers.front().name);
    EXPECT_GT(large.buffers.front().size_bytes,small.buffers.front().size_bytes);
    WorkspaceRequirements family;
    family.merge(small); family.merge(large); family.merge(independent);
    ASSERT_EQ(family.buffers.size(),3u);
    for(const auto &buffer : family.buffers)
        EXPECT_FALSE(buffer.name.starts_with(GDNRecurrenceStage::WS_SPECULATIVE_STATE_WORK));
    EXPECT_EQ(family.total_bytes(),small.total_bytes()+large.total_bytes()+independent.total_bytes());
}

TEST(Test__WorkspaceMemoryEstimator,
     CUDADeviceOwnedFloatingProjectionAddsNoMappedRedirect)
{
    auto floating = qwen35MoEProfile(false);
    floating.n_heads = 32;
    floating.head_dim = 256;

    TensorSizeInfo q_gate;
    q_gate.name = "blk.0.attn_q.weight";
    q_gate.quant_type = "BF16";
    q_gate.elements = size_t{16384} * size_t{3072};
    q_gate.K = 3072;
    q_gate.layer_index = 0;
    floating.tensors.push_back(q_gate);

    auto quantized = floating;
    quantized.tensors.back().quant_type = "Q8_0";
    const auto geometry = graphGeometry(
        DeviceId::cuda(0), /*local_d_ff=*/512, /*total_shards=*/2);
    const size_t floating_bytes =
        WorkspaceMemoryEstimator::estimate(floating, geometry);
    const size_t quantized_bytes =
        WorkspaceMemoryEstimator::estimate(quantized, geometry);

    // Only the cuBLAS adapter retains a captured pointer triplet; the wrapper passes its operands on.
    // Device-owned projection outputs need no host-mapped redirect.
    constexpr size_t kAlignedPointerArrays = 3ULL * 256ULL;
    EXPECT_EQ(
        floating_bytes - quantized_bytes,
        kAlignedPointerArrays + floating_gemm_abi::kBlasMatmulWorkspaceBytes);
}

TEST(Test__WorkspaceMemoryEstimator, PreparedEmbeddingPathDoesNotReserveEmbeddingTableTemp)
{
    // Qwen3.6-scale vocab and hidden dimensions should not force a
    // vocab×d_model embedding-table workspace reservation in production.
    // The embedding kernel declares that fallback buffer only when prepared
    // embedding weights are unavailable.
    size_t bytes = WorkspaceMemoryEstimator::estimate(
        1, 4096, 5120, 27648, 151936, DeviceId::cuda(0));

    const size_t embedding_table_temp =
        size_t{151936} * size_t{5120} * sizeof(float);
    EXPECT_GT(bytes, 768ULL * 1024 * 1024)
        << "grouped-prefill accumulators must scale with resident rows";
    EXPECT_LT(bytes, embedding_table_temp)
        << "prepared embedding must not reserve a vocab-by-hidden fallback table";
}

TEST(Test__WorkspaceMemoryEstimator, VeryLongContextCanExceedFloorFromGemmOverhead)
{
    size_t bytes = WorkspaceMemoryEstimator::estimate(
        1, 32768, 5120, 27648, 151936, DeviceId::cuda(0));

    EXPECT_GT(bytes, 768ULL * 1024 * 1024);
}

TEST(Test__WorkspaceMemoryEstimator, ROCm_SameAsGPU)
{
    size_t cuda_bytes = WorkspaceMemoryEstimator::estimate(
        1, 4096, 896, 4864, 151936, DeviceId::cuda(0));
    size_t rocm_bytes = WorkspaceMemoryEstimator::estimate(
        1, 4096, 896, 4864, 151936, DeviceId::rocm(0));

    EXPECT_EQ(cuda_bytes, rocm_bytes);
}

namespace
{
/** Restore capture overrides so geometry admission uses ordinary production policy. */
class ScopedAutomaticAttentionAdmission final
{
public:
    /** Save the authored process policy and select automatic capture geometry. */
    ScopedAutomaticAttentionAdmission()
        : query_(mutableDebugEnv().attention.cuda_fa2_q_warp_groups),
          values_(mutableDebugEnv().attention.cuda_fa2_hd256_pv_warps),
          tile_(mutableDebugEnv().attention.cuda_fa2_tile_kv)
    {
        auto &policy = mutableDebugEnv().attention;
        policy.cuda_fa2_q_warp_groups = policy.cuda_fa2_hd256_pv_warps = policy.cuda_fa2_tile_kv = 0;
    }
    /** Restore overrides before another test constructs a retained graph. */
    ~ScopedAutomaticAttentionAdmission()
    {
        auto &policy = mutableDebugEnv().attention;
        policy.cuda_fa2_q_warp_groups = query_;
        policy.cuda_fa2_hd256_pv_warps = values_;
        policy.cuda_fa2_tile_kv = tile_;
    }
private:
    int query_, values_, tile_; ///< Setup-owned policy only; no device state.
};

/**
 * @brief Enumerate actual capturable members independently of the envelope search.
 * @param geometry Complete native format, visibility, head ownership and device facts.
 * @param heads Local query heads selected by the fixture.
 * @param kv_heads Actual visible native K/V heads.
 * @param repetition Global GQA repetition, or zero for a local K/V shard.
 * @return Exact stable-name union needed by every admitted member and decode.
 *
 * This oracle deliberately visits every positive M. It never calls the bounded
 * family-envelope algorithm used by the estimator, so an omitted M511 boundary,
 * compact stride, replicated offset or large bucket changes the expected bytes.
 */
size_t enumeratedAttentionAdmission(const WorkspaceMemoryGeometry &geometry,
    int heads, int kv_heads, int repetition)
{
    size_t output = 0, maxima = 0, denominator = 0;
    for (int rows = 1; rows <= geometry.resident_graph_rows; ++rows)
    {
        const auto consume = [&](const auto &plan)
        {
            EXPECT_TRUE(plan.valid);
            output = std::max(output, plan.partial_output_bytes);
            maxima = std::max(maxima, plan.partial_m_bytes);
            denominator = std::max(denominator, plan.partial_l_bytes);
        };
        if (geometry.device.is_cuda())
        {
            const auto plan = cuda::fa2_policy::selectFA2PrefillParallelPlan({
                .batch_size = 1, .query_rows = rows, .local_query_heads = heads, .head_dim = 256,
                .kv_capacity = geometry.max_context_rows, .sm_count = geometry.device_compute_units,
                .requested_axis = attention::AttentionPrefillParallelAxis::GeometrySelected,
                .visible_kv_heads = kv_heads, .head_start = geometry.local_query_head_start,
                .replicated_gqa_n_rep = repetition, .native_kv_format = geometry.attention_kv_format,
                .visibility = geometry.attention_visibility});
            if (rows == geometry.resident_graph_rows && rows >= 512 &&
                geometry.attention_visibility == attention::AttentionVisibilityPolicy::CausalFullContext)
            {
                // The physical short-prefix bank stays 32 slots on both sides
                // of KV8192/8193, although logical canonical partitions grow.
                EXPECT_EQ(plan.summary_capacity, 32);
                EXPECT_EQ(plan.summary_layout, cuda::fa2_policy::FA2PrefillSummaryLayout::TensorCompactFour);
            }
            consume(plan);
        }
        else
            consume(rocm::fa2_policy::selectROCmFA2PrefillParallelPlan({
                .batch_size = 1, .query_rows = rows, .local_query_heads = heads, .head_dim = 256,
                .kv_capacity = geometry.max_context_rows, .compute_unit_count = geometry.device_compute_units,
                .lds_capacity_bytes = rocm::fa2_policy::kROCmFA2LDSCapacityBytes,
                .requested_axis = attention::AttentionPrefillParallelAxis::GeometrySelected,
                .kv_format = geometry.attention_kv_format, .visibility = geometry.attention_visibility}));
    }
    return attention_workspace::requirements({
        .compact_query_rows = attention::kMaxGroupedVerifierAttentionRows, .request_count = 1,
        .local_query_heads = heads, .local_kv_heads = kv_heads, .head_dim = 256,
        .context_rows = geometry.max_context_rows, .partial_output_floor_bytes = output,
        .partial_m_floor_bytes = maxima, .partial_l_floor_bytes = denominator}).total_bytes_with_alignment();
}
} // namespace

/**
 * @test FP16 operand/visibility admission equals every actual captured family member.
 *
 * The difference against General visibility removes unrelated graph consumers.
 * CUDA M4096 distinguishes native compact storage above 8K, while its native
 * and generic banks both contain 32 slots at 8K. ROCm's score-owner policy changes
 * the family envelope on both sides. M511/512 and KV8192/8193 cover both
 * the native admission boundary and the canonical/compact summary transition.
 */
TEST(Test__WorkspaceMemoryEstimator, FP16PrefillAdmissionCoversEnumeratedCaptureGeometry)
{
    ScopedAutomaticAttentionAdmission automatic;
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    for (const bool moe : {false, true})
    for (const bool replicated : {false, true})
    for (const int rows : {511, 512, 4096})
    for (const int capacity : {8192, 8193})
    {
        SCOPED_TRACE(::testing::Message() << device.toString() << " MoE=" << moe
            << " replicated=" << replicated << " M=" << rows << " KV=" << capacity);
        auto profile = qwen35MoEProfile(false);
        profile.architecture = moe ? llaminar2::test::syntheticMoEArch() : llaminar2::test::syntheticDenseArch();
        profile.n_heads = moe ? 16 : 24;
        profile.n_kv_heads = moe ? 2 : 4;
        profile.head_dim = 256;
        if (!moe) profile.expert_count = profile.expert_used_count = 0;
        auto native = graphGeometry(device, profile.d_ff / 2, 2);
        native.resident_graph_rows = rows;
        native.max_context_rows = capacity;
        native.local_query_heads = profile.n_heads / 2;
        native.local_query_head_start = native.local_query_heads;
        native.local_kv_heads = replicated ? profile.n_kv_heads : profile.n_kv_heads / 2;
        native.attention_kv_format = TensorType::FP16;
        native.attention_visibility = attention::AttentionVisibilityPolicy::CausalFullContext;
        auto general = native;
        general.attention_visibility = attention::AttentionVisibilityPolicy::General;
        const int repetition = replicated ? profile.n_heads / profile.n_kv_heads : 0;
        const size_t expected_native = enumeratedAttentionAdmission(native, native.local_query_heads,
            native.local_kv_heads, repetition);
        const size_t expected_general = enumeratedAttentionAdmission(general, native.local_query_heads,
            native.local_kv_heads, repetition);
        EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, native) + expected_general,
            WorkspaceMemoryEstimator::estimate(profile, general) + expected_native);
        if (rows == 4096)
        {
            // At 8K, CUDA's canonical 32-slot bank is already the exact compact
            // extent. At 8193 the generic bank grows to 33 and native stays 32.
            if (device.is_cuda() && capacity == 8192)
                EXPECT_EQ(expected_native, expected_general);
            else
                EXPECT_NE(expected_native, expected_general);
        }
    }
}

/** @brief Selective alpha/beta admission covers the exact persistent half operand bank. */
TEST(Test__WorkspaceMemoryEstimator, HalfAlphaBetaAdmitsOnlyScopedOperandWorkspace)
{
    auto profile = qwen35MoEProfile(false);
    profile.architecture = "qwen4exp";
    profile.tensors = {
        {"blk.0.ssm_alpha.weight", 0, "F32", size_t(32 * 2048), 2048, 0},
        {"blk.0.ssm_beta.weight", 0, "F32", size_t(32 * 2048), 2048, 0},
    };
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
        for (const int rows : {1, 16, 512, 2048})
        {
            auto geometry = graphGeometry(device);
            geometry.resident_graph_rows = rows;
            geometry.planning_policy.gdn_projection_arithmetic = GDNProjectionArithmetic::Native;
            const auto native = WorkspaceMemoryEstimator::estimate(profile, geometry);
            geometry.planning_policy.gdn_projection_arithmetic = GDNProjectionArithmetic::FP16MoEAlphaBeta;
            const auto selective = WorkspaceMemoryEstimator::estimate(profile, geometry);
            auto before = device.is_cuda() ?
                cuda::floating_gemm_workspace::projectionRequirements(rows, 32) :
                rocm::floating_gemm_workspace::projectionRequirements();
            auto after = before;
            after.merge(device.is_cuda() ?
                cuda::floating_gemm_workspace::projectionRequirements(rows, 32, 2048, FloatingActivationOperandPrecision::FP16RNE) :
                rocm::floating_gemm_workspace::projectionRequirements(rows, 2048, FloatingActivationOperandPrecision::FP16RNE));
            EXPECT_EQ(selective - native, after.total_bytes_with_alignment() - before.total_bytes_with_alignment())
                << device.toString() << " rows=" << rows;
            EXPECT_GT(selective, native);
        }
}


/** @test Original GPU retention coordinates price the same native payload and explicit terminal owner. */
TEST(Test__WorkspaceMemoryEstimator, GPURetainedGDNWorkspaceUsesCheckedNativeGeometry)
{
    using namespace gdn;
    using gdn_workspace::GPURetainedRecurrenceWorkspace;
    for (int requests : {1, 3})
    for (int rows : {1, 3, 8, 16, 31})
    for (int dk : {64, 128})
    for (int dv : {1, 65, 128, 512})
    for (const auto program : {
        GDNDenseRetentionProgram{},
        GDNDenseRetentionProgram{.mode = GDNDenseRetentionMode::FullSnapshots},
        GDNDenseRetentionProgram{.mode = GDNDenseRetentionMode::LiveRowThreshold,
            .compact_min_live_rows = static_cast<unsigned>(std::min(4, rows))}})
    for (auto terminal : {GDNDenseCompactTerminalKind::DenseDestination,
                          GDNDenseCompactTerminalKind::RetainedPrefixesOnly})
    {
        const GDNDenseCompactGeometry native(12, dk, dv, requests, rows, program);
        const auto contract = GPURetainedRecurrenceWorkspace::fromFlattenedRows(
            requests * rows, requests, 12, dk, dv, program, terminal);
        EXPECT_EQ(contract.physicalRows(), requests * rows);
        EXPECT_EQ(contract.geometry().requests(), requests);
        EXPECT_EQ(contract.geometry().rowsPerRequest(), rows);
        EXPECT_EQ(contract.geometry().encoding(), native.encoding());
        EXPECT_EQ(contract.geometry().retentionProgram().mode, program.mode);
        EXPECT_EQ(contract.geometry().retentionProgram().compact_min_live_rows,
            program.compact_min_live_rows);
        const auto footprint = gdn_workspace::recurrenceStateFootprint(contract);
        EXPECT_EQ(footprint.slot_bytes, native.bankBytes());
        EXPECT_EQ(footprint.work_bytes,
            terminal == GDNDenseCompactTerminalKind::DenseDestination ? native.denseBankBytes() : 0u);
    }
    for (const auto [flat, requests] : {std::pair{0, 1}, {16, 0}, {16, -1}, {47, 3}, {2, 3}})
        EXPECT_THROW((void)GPURetainedRecurrenceWorkspace::fromFlattenedRows(flat,
            requests, 12, 128, 128, {}, GDNDenseCompactTerminalKind::DenseDestination), std::invalid_argument);
    EXPECT_THROW((void)GPURetainedRecurrenceWorkspace::fromFlattenedRows(16, 1,
        12, 32, 128, {}, GDNDenseCompactTerminalKind::DenseDestination), std::invalid_argument);
    EXPECT_THROW((void)GPURetainedRecurrenceWorkspace::fromFlattenedRows(16, 1,
        12, 128, 128, {}, static_cast<GDNDenseCompactTerminalKind>(255)), std::invalid_argument);
    EXPECT_THROW((void)GPURetainedRecurrenceWorkspace::fromFlattenedRows(INT_MAX, INT_MAX,
        INT_MAX, 128, 512, {}, GDNDenseCompactTerminalKind::DenseDestination), std::overflow_error);
}

/**
 * @test The real planner BOM uses admitted GPU generation capacity for legacy work banks.
 * @details Generic prefill batch seven stays fixed while request capacity changes
 * from one to three at the same flattened verifier envelope. Per-row slots and
 * transient scratch therefore stay fixed; only existing role-shared work banks
 * grow. The public planner now installs the same shared retained candidate as
 * grouped graph construction; its exact selected payload participates in this
 * delta. CPU and ordinary non-speculative contributions keep their original scope.
 */
TEST(Test__WorkspaceMemoryEstimator, GPULegacyVerifierWorkUsesGenerationRequestCapacity)
{
    auto profile = qwen35MoEProfile(true);
    // The public planner validates the full declarative arena union, including
    // FA projections outside this participant's GDN-only layer interval. The
    // estimator-only helper's zero-sized marker is not a valid source directory.
    // Author the same F32 matrix metadata pattern as the graph-arena tests:
    // GDN layer0 and FA layer1, with actual input/output widths and native bytes.
    profile.architecture = llaminar2::test::syntheticDenseArch();
    profile.n_layers = 2;
    profile.full_attention_interval = 2;
    profile.expert_count = profile.expert_used_count = 0;
    profile.expert_feed_forward_length = profile.expert_shared_feed_forward_length = 0;
    profile.tensors.clear();
    profile.total_native_bytes = 0;
    const auto add_f32 = [&](const std::string &name, std::size_t rows,
                            std::size_t columns, int layer) {
        TensorSizeInfo tensor;
        tensor.name = name;
        tensor.elements = rows * columns;
        tensor.K = columns;
        tensor.quant_type = "F32";
        tensor.native_bytes = tensor.elements * sizeof(float);
        tensor.layer_index = layer;
        profile.total_native_bytes += tensor.native_bytes;
        profile.tensors.push_back(std::move(tensor));
    };
    const std::size_t key_columns = std::size_t(profile.gdn_group_count) * profile.gdn_state_size;
    const std::size_t value_columns = profile.gdn_inner_size;
    const std::size_t merged_columns = 2 * key_columns + value_columns;
    add_f32("blk.0.attn_qkv.weight", merged_columns, profile.d_model, 0);
    add_f32("blk.0.attn_gate.weight", value_columns, profile.d_model, 0);
    add_f32("blk.0.ssm_out.weight", profile.d_model, value_columns, 0);
    add_f32("blk.0.ssm_alpha.weight", profile.gdn_time_step_rank, profile.d_model, 0);
    add_f32("blk.0.ssm_beta.weight", profile.gdn_time_step_rank, profile.d_model, 0);
    add_f32("blk.0.ssm_conv1d.weight", merged_columns, profile.gdn_conv_kernel_size, 0);
    // Qwen3.5 FA packs query and output gate in the two halves of attn_q.
    add_f32("blk.1.attn_q.weight", 2 * profile.n_heads * profile.head_dim, profile.d_model, 1);
    add_f32("blk.1.attn_k.weight", profile.n_kv_heads * profile.head_dim, profile.d_model, 1);
    add_f32("blk.1.attn_v.weight", profile.n_kv_heads * profile.head_dim, profile.d_model, 1);
    add_f32("blk.1.attn_output.weight", profile.d_model, profile.n_heads * profile.head_dim, 1);
    for (int layer = 0; layer < profile.n_layers; ++layer)
    {
        const auto prefix = "blk." + std::to_string(layer);
        add_f32(prefix + ".ffn_gate.weight", profile.d_ff, profile.d_model, layer);
        add_f32(prefix + ".ffn_up.weight", profile.d_ff, profile.d_model, layer);
        add_f32(prefix + ".ffn_down.weight", profile.d_model, profile.d_ff, layer);
        add_f32(prefix + ".attn_norm.weight", 1, profile.d_model, layer);
        add_f32(prefix + ".ffn_norm.weight", 1, profile.d_model, layer);
    }
    MTPRuntimeConfig retained_policy;
    retained_policy.enabled = true;
    retained_policy.draft_tokens = 15;
    retained_policy.max_request_batch = 3;
    const int flattened_rows = resolveMTPRetainedTargetQueryRows(retained_policy);
    ASSERT_EQ(flattened_rows, 48); // Same source resolver used by RankMemoryPlanInputs.
    const auto assignment = GDNHeadAssignment::fromPartition(
        profile.gdn_group_count, profile.gdn_time_step_rank, 0, profile.n_heads, profile.n_heads);
    const auto align256 = [](std::size_t bytes) { return (bytes + 255u) & ~std::size_t{255u}; };
    const auto work = [&](int requests) {
        const auto recurrence = gdn_workspace::recurrenceStateFootprint(flattened_rows,
            requests, assignment.localValueHeads(), 128, 128, GDNStateStorage::DeviceDense);
        const auto conv = gdn_workspace::shortConvStateFootprint(flattened_rows, requests,
            static_cast<int>(assignment.localFusedRows(128)), 4);
        const auto selected = gdn_workspace::selectGPUVerifierWorkspace(flattened_rows, requests,
            assignment.localValueHeads(), 128, 128);
        const auto actual = selected ? selected->footprint() : recurrence;
        return align256(actual.slot_bytes) + align256(actual.work_bytes) + align256(conv.work_bytes);
    };
    for (const auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        DevicePlanConfig cfg;
        cfg.device = device;
        cfg.device_compute_units = device.is_cuda() ? 82 : 60;
        cfg.device_total_bytes = cfg.device_free_bytes = 8ULL << 30;
        cfg.first_layer = cfg.last_layer = 0;
        cfg.batch_size = 7;
        cfg.max_seq_len = 64;
        cfg.activation_seq_len = 16;
        cfg.mtp_enabled = true;
        cfg.mtp_target_query_rows = flattened_rows;
        cfg.generation_request_capacity = 1;
        const auto one = MemoryPlanner::plan(profile, {cfg});
        cfg.generation_request_capacity = 3;
        const auto three = MemoryPlanner::plan(profile, {cfg});
        ASSERT_EQ(one.devices.size(), 1u);
        ASSERT_EQ(three.devices.size(), 1u);
        ASSERT_GT(three.devices.front().workspace_bytes(), one.devices.front().workspace_bytes());
        EXPECT_EQ(three.devices.front().workspace_bytes() - one.devices.front().workspace_bytes(),
            work(3) - work(1)) << device.toString();
        auto attention_only = cfg;
        attention_only.first_layer = attention_only.last_layer = 1;
        EXPECT_NO_THROW((void)MemoryPlanner::plan(profile, {attention_only}))
            << "A hybrid profile's FA-only PP slice must not install retained GDN policy";
        cfg.mtp_target_query_rows = 47;
        EXPECT_THROW((void)MemoryPlanner::plan(profile, {cfg}), std::invalid_argument);
        auto nonsquare = profile;
        nonsquare.gdn_inner_size += nonsquare.gdn_time_step_rank;
        auto nonsquare_cfg = cfg;
        nonsquare_cfg.mtp_target_query_rows = flattened_rows;
        EXPECT_THROW((void)MemoryPlanner::plan(nonsquare, {nonsquare_cfg}), std::runtime_error)
            << "Current canonical model admission must not reinterpret inner_size as a new recurrence DV";
        cfg.mtp_enabled = false;
        const auto ordinary_three = MemoryPlanner::plan(profile, {cfg});
        cfg.generation_request_capacity = 1;
        const auto ordinary_one = MemoryPlanner::plan(profile, {cfg});
        EXPECT_EQ(ordinary_three.devices.front().workspace_bytes(), ordinary_one.devices.front().workspace_bytes());
    }
    auto cpu = graphGeometry(DeviceId::cpu());
    cpu.device_compute_units = 7;
    cpu.cpu_execution = test::kSyntheticCPUExecutionGeometry;
    cpu.batch_size = 3;
    cpu.resident_graph_rows = 16;
    cpu.max_context_rows = 64;
    cpu.first_layer = cpu.last_layer = 0;
    cpu.mtp_target_query_rows = 48;
    cpu.generation_request_capacity = 1;
    const auto original_cpu = WorkspaceMemoryEstimator::estimate(profile, cpu);
    cpu.generation_request_capacity = 7;
    EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, cpu), original_cpu);
}

/** @test Explicit retained payload replaces only recurrence slots/work and rejects mismatched ownership. */
TEST(Test__WorkspaceMemoryEstimator, GPURetainedGDNWorkspaceAdmissionMatchesOriginalOwnership)
{
    using namespace gdn;
    using gdn_workspace::GPURetainedRecurrenceWorkspace;
    const auto profile = qwen35MoEProfile(true);
    const auto align256 = [](std::size_t bytes) { return (bytes + 255u) & ~std::size_t{255u}; };
    for (auto device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        auto geometry = graphGeometry(device);
        geometry.batch_size = 7;
        geometry.resident_graph_rows = 16;
        geometry.mtp_target_query_rows = 48;
        geometry.generation_request_capacity = 3;
        const auto legacy_bytes = WorkspaceMemoryEstimator::estimate(profile, geometry);
        const auto legacy = gdn_workspace::recurrenceStateFootprint(48, 3, 32,
            128, 128, GDNStateStorage::DeviceDense);
        for (const auto program : {GDNDenseRetentionProgram{},
            GDNDenseRetentionProgram{.mode = GDNDenseRetentionMode::FullSnapshots},
            GDNDenseRetentionProgram{.mode = GDNDenseRetentionMode::LiveRowThreshold,
                .compact_min_live_rows = 4}})
        for (auto terminal : {GDNDenseCompactTerminalKind::DenseDestination,
                              GDNDenseCompactTerminalKind::RetainedPrefixesOnly})
        {
            geometry.gpu_gdn_retention.emplace(GPURetainedRecurrenceWorkspace::fromFlattenedRows(
                48, 3, 32, 128, 128, program, terminal));
            const auto retained = geometry.gpu_gdn_retention->footprint();
            // One marker owns one recurrent layer. Short-conv slots/work and
            // every scratch max-by-name contribution remain part of both sides.
            EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, geometry) +
                align256(legacy.slot_bytes) + align256(legacy.work_bytes),
                legacy_bytes + align256(retained.slot_bytes) + align256(retained.work_bytes));
        }
        auto malformed = geometry;
        malformed.generation_request_capacity = 2;
        EXPECT_THROW((void)WorkspaceMemoryEstimator::estimate(profile, malformed), std::invalid_argument);
        malformed = geometry;
        malformed.mtp_target_query_rows = 47;
        EXPECT_THROW((void)WorkspaceMemoryEstimator::estimate(profile, malformed), std::invalid_argument);
        for (const auto [heads, dk, dv] : {std::array{31, 128, 128}, {32, 64, 128}, {32, 128, 65}})
        {
            malformed = geometry;
            malformed.gpu_gdn_retention.emplace(GPURetainedRecurrenceWorkspace::fromFlattenedRows(
                48, 3, heads, dk, dv, {}, GDNDenseCompactTerminalKind::DenseDestination));
            EXPECT_THROW((void)WorkspaceMemoryEstimator::estimate(profile, malformed), std::invalid_argument);
        }
        malformed = geometry;
        malformed.mtp_target_query_rows = 0;
        EXPECT_THROW((void)WorkspaceMemoryEstimator::estimate(profile, malformed), std::invalid_argument);
        malformed = geometry;
        malformed.device = DeviceId::cpu();
        EXPECT_THROW((void)WorkspaceMemoryEstimator::estimate(profile, malformed), std::invalid_argument);
        malformed = geometry;
        malformed.first_layer = 1;
        EXPECT_THROW((void)WorkspaceMemoryEstimator::estimate(profile, malformed), std::invalid_argument);
        EXPECT_THROW((void)WorkspaceMemoryEstimator::estimateRoutedExpertParticipant(profile, geometry), std::invalid_argument);
    }
}

/** @test Replay exact source roles through the production selector on every backend. */
TEST(Test__WorkspaceMemoryEstimator, PipelineWorkspaceSourceOwnershipReplaysAllComponentScopes)
{
    ModelMemoryProfile profile;
    profile.architecture = "qwen4exp";
    profile.n_layers = 4;
    profile.mtp_layer_count = 1;
    profile.tensors.push_back({.name = "output.weight", .layer_index = -1});
    struct RecordedSource { const char *name; int layer; };
    const std::array<RecordedSource, 14> sources{{
        RecordedSource{"token_embd.weight", -1}, {"output.weight", -1}, {"output_norm.weight", -1},
        {"output_hc_norm.weight", -1}, {"output_hc_down.weight", -1}, {"output_hc_up.weight", -1},
        {"blk.0.attn_q.weight", 0}, {"blk.1.ffn_gate_inp.weight", 1}, {"blk.1.ffn_gate_shexp.weight", 1},
        {"blk.1.ffn_gate_exps.weight", 1}, {"blk.2.attn_output.weight", 2},
        {"blk.3.nextn.eh_proj.weight", 3}, {"blk.3.ffn_gate_shexp.weight", 3},
        {"blk.3.ffn_gate_exps.weight", 3}}};
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
        for (const int retained_rows : {16, 4, 2, 0, 16})
            for (const auto scope : {WeightComponentScope::Embedding, WeightComponentScope::Intermediate,
                WeightComponentScope::Terminal, WeightComponentScope::EmbeddingAndTerminal, WeightComponentScope::LayersOnly})
            {
                WorkspaceMemoryGeometry geometry;
                geometry.device = device;
                geometry.mtp_target_query_rows = retained_rows;
                geometry.weight_components = scope;
                geometry.first_layer = scope == WeightComponentScope::Embedding ? 0 :
                    scope == WeightComponentScope::Intermediate ? 1 :
                    scope == WeightComponentScope::Terminal ? 2 :
                    scope == WeightComponentScope::LayersOnly ? 3 : 0;
                geometry.last_layer = scope == WeightComponentScope::EmbeddingAndTerminal ? 2 : geometry.first_layer;
                for (const auto &source : sources)
                {
                    TensorSizeInfo tensor{.name = source.name, .quant_type = "Q8_0", .elements = 128u * 128u,
                        .K = 128, .layer_index = source.layer};
                    // Norms/immutable scalar roles never construct GEMM workspace.
                    const auto role = inferWeightRole(tensor.name);
                    const bool immutable = isImmutableFP32WeightRole(role);
                    const bool terminal = scope == WeightComponentScope::Terminal ||
                        scope == WeightComponentScope::EmbeddingAndTerminal;
                    const bool embedding = scope == WeightComponentScope::Embedding ||
                        scope == WeightComponentScope::EmbeddingAndTerminal;
                    bool expected = source.layer >= geometry.first_layer && source.layer <= geometry.last_layer;
                    if (source.layer < 0)
                        expected = tensor.name == "token_embd.weight" ? embedding : terminal;
                    else if (source.layer == 3 && retained_rows > 0 && terminal)
                        expected = true;
                    if (immutable) expected = false;
                    EXPECT_EQ(WorkspaceMemoryEstimator::ownsProjectionSource(tensor, profile, geometry), expected)
                        << device.toString() << " source=" << source.name << " scope=" << static_cast<int>(scope)
                        << " retained_rows=" << retained_rows;
                }
            }
    // Removing the explicit head changes the semantic use of the embedding
    // source: terminal-only PP owns the tied projection, intermediate PP does not.
    profile.tensors.clear();
    for (const auto scope : {WeightComponentScope::Embedding, WeightComponentScope::Intermediate,
        WeightComponentScope::Terminal, WeightComponentScope::EmbeddingAndTerminal, WeightComponentScope::LayersOnly})
    {
        WorkspaceMemoryGeometry tied;
        tied.weight_components = scope;
        TensorSizeInfo embedding{.name = "token_embd.weight", .layer_index = -1};
        const bool expected = scope == WeightComponentScope::Embedding ||
            scope == WeightComponentScope::Terminal || scope == WeightComponentScope::EmbeddingAndTerminal;
        EXPECT_EQ(WorkspaceMemoryEstimator::ownsProjectionSource(embedding, profile, tied), expected);
    }
    WorkspaceMemoryGeometry bad;
    bad.weight_components = static_cast<WeightComponentScope>(99);
    TensorSizeInfo local{.name = "blk.0.attn_q.weight", .layer_index = 0};
    EXPECT_THROW((void)WorkspaceMemoryEstimator::ownsProjectionSource(local, profile, bad), std::invalid_argument);
}

/** @test The seats of a serving session hold the recurrent state, so its verifier has no rollback bank for each row. With 128 rows they once took the memory of all pages. */
TEST(Test__WorkspaceMemoryEstimator, SeatsNeedNoRollbackBanks)
{
    auto profile = qwen35MoEProfile(true);
    installQwen122HybridLayerInventory(profile);
    profile.d_model = 3072;
    profile.n_heads = 32;
    for (const DeviceId device : {DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        auto geometry = graphGeometry(device);
        geometry.resident_graph_rows = 512;
        geometry.last_layer = 47;
        const auto priced = [&](int rows, bool seats) {
            geometry.mtp_target_query_rows = rows;
            geometry.seat_recurrent_state = seats;
            return WorkspaceMemoryEstimator::estimate(profile, geometry);
        };
        const std::size_t ordinary = priced(0, true);
        EXPECT_EQ(priced(0, false), ordinary);
        // 64 value heads of 128 x 128 floats for each of 36 layers.
        constexpr std::size_t row = 36u * 64u * 128u * 128u * sizeof(float);
        for (const int rows : {4, 16, 128})
        {
            SCOPED_TRACE(device.toString() + " rows " + std::to_string(rows));
            EXPECT_GE(priced(rows, false) - priced(rows, true), rows * row);
            EXPECT_LT(priced(rows, true) - ordinary, row) << "no state of a row is left";
        }
    }
}

/** @test Unowned terminal/predictor operands cannot inflate real retained verifier workspace. */
TEST(Test__WorkspaceMemoryEstimator, PipelineVerifierWorkspaceIgnoresForeignPredictorAndHead)
{
    auto profile = qwen35MoEProfile(true);
    profile.mtp_layer_count = 1;
    auto foreign = profile;
    foreign.tensors.push_back({.name = "blk.40.nextn.eh_proj.weight", .quant_type = "Q8_0",
        .elements = size_t{32768} * 4096, .K = 4096, .layer_index = 40});
    foreign.tensors.push_back({.name = "output.weight", .quant_type = "Q8_0",
        .elements = size_t{248320} * 2048, .K = 2048, .layer_index = -1});
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        auto geometry = graphGeometry(device);
        geometry.device_compute_units = device.is_cpu() ? 8 : 82;
        geometry.cpu_execution = device.is_cpu() ? test::kSyntheticCPUExecutionGeometry : CPUExecutionGeometry{};
        geometry.resident_graph_rows = 64;
        geometry.first_layer = geometry.last_layer = 0;
        geometry.local_query_heads = profile.n_heads;
        geometry.local_kv_heads = profile.n_kv_heads;
        geometry.weight_components = WeightComponentScope::Embedding;
        for (const int rows : {16, 4, 16})
        {
            geometry.mtp_target_query_rows = rows;
            const auto expected = WorkspaceMemoryEstimator::estimate(profile, geometry);
            EXPECT_EQ(WorkspaceMemoryEstimator::estimate(foreign, geometry), expected)
                << device.toString() << " retained_rows=" << rows;
            // Retained main-model GDN rollback still consumes its real slots.
            geometry.mtp_target_query_rows = 0;
            EXPECT_GT(expected, WorkspaceMemoryEstimator::estimate(profile, geometry));
        }
    }
}

/** @test MemoryPlanner forwards its existing physical component scope to workspace selection. */
TEST(Test__WorkspaceMemoryEstimator, PipelineMemoryPlannerPreservesGlobalOwnerAtWorkspaceBoundary)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticQwen2Arch();
    profile.n_layers = 3; profile.mtp_layer_count = 1;
    profile.d_model = 128; profile.d_ff = 256; profile.n_heads = 2;
    profile.n_kv_heads = 1; profile.head_dim = 64; profile.vocab_size = 8192; profile.max_seq_len = 128;
    const auto tensor = [](std::string name, std::size_t n, std::size_t k, int layer) {
        return TensorSizeInfo{.name = std::move(name), .native_bytes = n*k*sizeof(float),
            .quant_type = "F32", .elements = n*k, .K = k, .layer_index = layer};
    };
    profile.tensors = {tensor("token_embd.weight", 8192, 128, -1), tensor("output.weight", 8192, 128, -1),
        tensor("blk.0.attn_q.weight", 128, 128, 0), tensor("blk.1.attn_q.weight", 128, 128, 1),
        tensor("blk.2.nextn.eh_proj.weight", 128, 256, 2)};
    auto changed_tail = profile;
    for (auto &entry : changed_tail.tensors)
        if (entry.name == "output.weight" || entry.layer_index == 2)
        {
            entry.quant_type = "Q8_0";
            entry.native_bytes = entry.elements / 32 * 34;
        }
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        DevicePlanConfig config;
        config.device = device; config.device_compute_units = 8;
        config.cpu_execution = device.is_cpu() ? test::kSyntheticCPUExecutionGeometry : CPUExecutionGeometry{};
        config.device_total_bytes = config.device_free_bytes = std::size_t{64} << 30;
        config.first_layer = config.last_layer = 0;
        config.owns_embedding = true;
        config.max_seq_len = 128; config.activation_seq_len = 64;
        config.mtp_enabled = true; config.mtp_target_query_rows = 16;
        const auto original = MemoryPlanner::plan(profile, {config}).devices.front();
        const auto changed = MemoryPlanner::plan(changed_tail, {config}).devices.front();
        EXPECT_EQ(changed.weight_bytes(), original.weight_bytes());
        EXPECT_EQ(changed.workspace_bytes(), original.workspace_bytes()) << device.toString();
        EXPECT_EQ(changed.checkpoint_state_bytes(), original.checkpoint_state_bytes());
    }
}

namespace
{
/** @brief Source-marker fixture isolating reader ownership from matrix/arena payloads. */
ModelMemoryProfile qfnSelectedMainWorkspaceProfile()
{
    ModelMemoryProfile profile;
    profile.architecture = "qwen4exp";
    profile.n_layers = 48;
    profile.d_model = 2560;
    profile.d_ff = 640;
    profile.n_heads = 24;
    profile.n_kv_heads = 2;
    profile.head_dim = 256;
    profile.vocab_size = 248320;
    profile.max_seq_len = 262144;
    profile.full_attention_interval = 0; // The original source marker triggers the old bug.
    profile.gdn_conv_kernel_size = 4;
    profile.gdn_state_size = 128;
    profile.gdn_inner_size = 6144;
    profile.gdn_group_count = 16;
    profile.gdn_time_step_rank = 48;
    qwen4exp::updatePlanningGeometry(profile, [](auto &pg) {
        pg.geometry.residual_branches = 4;
        pg.geometry.sparse_decoder_layers = {3};
        pg.predictor = Qwen4ExpPredictorMetadata{48,
            Qwen4ExpPredictorAttention::Dense, Qwen4ExpPredictorHiddenNorm::PerBranch,
            Qwen4ExpPredictorSource::SharedGGUF};
    });
    // These are metadata inventory markers, as in the existing recurrent tests.
    // Zero K declares no GEMM payload or extra quantized/floating workspace.
    TensorSizeInfo recurrent;
    recurrent.name = "blk.0.ssm_out.weight";
    recurrent.layer_index = 0;
    profile.tensors.push_back(recurrent);
    TensorSizeInfo query;
    query.name = "blk.3.attn_q.weight";
    query.layer_index = 3;
    profile.tensors.push_back(query);
    return profile;
}

/** @brief Remove only the source-name predicate; every other pricing input is unchanged. */
ModelMemoryProfile withoutQFNMainQueryMarker(ModelMemoryProfile profile)
{
    profile.tensors.erase(std::remove_if(profile.tensors.begin(), profile.tensors.end(),
        [](const auto &tensor) { return tensor.name == "blk.3.attn_q.weight"; }), profile.tensors.end());
    return profile;
}
}

/** @test A server prices no draft shortlist, because its predictor computes all logits. */
TEST(Test__WorkspaceMemoryEstimator, ServerPricesNoDraftShortlist)
{
    auto profile = qfnSelectedMainWorkspaceProfile();
    profile.mtp_layer_count = 1;
    profile.tensors.push_back({.name = "output.weight", .quant_type = "Q8_0",
        .elements = size_t(profile.vocab_size) * size_t(profile.d_model), .K = profile.d_model, .layer_index = -1});
    auto geometry = graphGeometry(DeviceId::cpu(), profile.d_ff, 1);
    geometry.resident_graph_rows = 64;
    geometry.max_context_rows = 4096;
    geometry.last_layer = 47;
    geometry.local_query_heads = profile.n_heads;
    geometry.local_kv_heads = profile.n_kv_heads;
    geometry.mtp_target_query_rows = 4;
    geometry.mtp_dense_layout = MTPShiftedKVHeadLayout::FullModelPerParticipant;
    geometry.mtp_terminal_logits_layout = MTPTerminalLogitsLayout::FullVocabularyPerParticipant;
    geometry.cpu_execution = test::kSyntheticCPUExecutionGeometry;
    const auto priced = [&](bool server) {
        geometry.paged_serving_state = server;
        return WorkspaceMemoryEstimator::estimate(profile, geometry);
    };
    const auto kept = [&](bool shortlist) {
        return cpu::lm_head_shadow::terminalWorkspaceRequirements(profile.vocab_size, shortlist, shortlist).total_bytes_with_alignment();
    };
    ASSERT_GT(kept(true), kept(false));
    EXPECT_EQ(priced(false) - priced(true), kept(true) - kept(false));
}

/** @test The actual selected main reader cannot acquire a nonexistent dense FA2 family. */
TEST(Test__WorkspaceMemoryEstimator, QFNSelectedMainAttentionAdmission)
{
    const test::ScopedGDNProjectionArithmetic arithmetic(GDNProjectionArithmetic::Native);
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    for (const int tp : {1, 2, 4, 8})
    for (const int context : {4096, 262144})
    for (const int retained_rows : {0, 2, 4, 16})
    {
        const bool retained = retained_rows > 0;
        SCOPED_TRACE(::testing::Message() << device.toString() << " TP=" << tp
            << " context=" << context << " retained_query_rows=" << retained_rows);
        auto profile = qfnSelectedMainWorkspaceProfile();
        profile.mtp_layer_count = retained ? 1 : 0;
        const auto source = LayerGraphSourceIdentity::main(3, 48, 0, GraphCacheLayerIndex::ModelGlobal);
        ASSERT_EQ(FullAttentionLayerIdentity::main(source,
            GraphAttentionConsumer::Selected).consumer(), GraphAttentionConsumer::Selected);
        auto geometry = graphGeometry(device, profile.d_ff / tp, tp);
        geometry.resident_graph_rows = 512;
        geometry.max_context_rows = context;
        geometry.first_layer = 0;
        geometry.last_layer = 47;
        geometry.local_query_heads = profile.n_heads / tp;
        geometry.local_kv_heads = std::max(1, profile.n_kv_heads / tp);
        geometry.mtp_target_query_rows = retained_rows;
        geometry.mtp_dense_layout = MTPShiftedKVHeadLayout::FullModelPerParticipant;
        geometry.mtp_terminal_logits_layout = MTPTerminalLogitsLayout::FullVocabularyPerParticipant;
        const auto without = WorkspaceMemoryEstimator::estimate(withoutQFNMainQueryMarker(profile), geometry);
        const auto with = WorkspaceMemoryEstimator::estimate(profile, geometry);
        // The marker also names the unchanged RoPE owner. Account its exact
        // canonical ABI; the regression removes only nonexistent dense attention.
        // GPU RoPE publishes positions per graph row; CPU RoPE borrows angle
        // planes for the largest invocation (prefill rows or retained verifier
        // rows) at the effective, possibly partial, rotated width.
        const auto rope_bytes = [&](const WorkspaceMemoryGeometry &g) -> size_t
        {
            if (g.device.is_gpu())
                return rope_workspace::requirements({.graph_rows = g.resident_graph_rows})
                    .total_bytes_with_alignment();
            const int rows = std::max(std::max(1, g.batch_size) * std::max(1, g.resident_graph_rows),
                                      g.mtp_target_query_rows);
            return cpu_rope_workspace::requirements({.graph_rows = rows,
                                                     .rotary_dim = profile.effectiveRotaryDimension()})
                .total_bytes_with_alignment();
        };
        const auto rope = rope_bytes(geometry);
        EXPECT_EQ(with, without + rope)
            << "QSA remains arena-owned while its existing RoPE publication stays admitted";
        if (device.is_gpu())
        {
            // Preserve the actual cache conversion pair over the full horizon.
            const int heads = retained ? profile.n_kv_heads : geometry.local_kv_heads;
            const auto cache = kv_cache_workspace::conversionRequirements({
                .configured_batch_size = 1, .configured_context_rows = context,
                .requested_graph_rows = 512, .requested_batch_size = 1,
                .conversion_row_bytes = size_t(heads) * profile.head_dim * sizeof(float)});
            EXPECT_GE(with, cache.total_bytes_with_alignment());
        }
        // Large-to-small request geometry reuses the same immutable metadata;
        // adding a main bucket cannot change the separately dense predictor charge.
        geometry.resident_graph_rows = 16;
        const auto compact_rope = rope_bytes(geometry);
        EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, geometry),
            WorkspaceMemoryEstimator::estimate(withoutQFNMainQueryMarker(profile), geometry) + compact_rope);
    }
}

/** @test QFN predictor-only PP keeps dense attention despite the selected main policy. */
TEST(Test__WorkspaceMemoryEstimator, QFNDensePredictorAttentionAdmission)
{
    const test::ScopedGDNProjectionArithmetic arithmetic(GDNProjectionArithmetic::Native);
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    for (const int context : {4096, 262144})
    {
        auto profile = qfnSelectedMainWorkspaceProfile();
        profile.mtp_layer_count = 1;
        auto geometry = graphGeometry(device, 320, 2);
        geometry.first_layer = 48;
        geometry.last_layer = 48;
        geometry.weight_components = WeightComponentScope::LayersOnly;
        geometry.local_query_heads = 12;
        geometry.local_kv_heads = 1;
        geometry.resident_graph_rows = 512;
        geometry.max_context_rows = context;
        geometry.mtp_dense_layout = MTPShiftedKVHeadLayout::FullModelPerParticipant;
        geometry.mtp_terminal_logits_layout = MTPTerminalLogitsLayout::FullVocabularyPerParticipant;
        geometry.mtp_target_query_rows = 0;
        const auto without = WorkspaceMemoryEstimator::estimate(profile, geometry);
        geometry.mtp_target_query_rows = 16;
        const auto with = WorkspaceMemoryEstimator::estimate(profile, geometry);
        EXPECT_GT(with, without);
        // A conventional dense predictor has the same complete physical ABI.
        // Ordinary GGUF block_count includes its predictor; QFN keeps it separate.
        auto conventional = profile;
        conventional.architecture = llaminar2::test::syntheticDenseArch();
        conventional.n_layers = 49;
        conventional.model_geometry.reset();
        EXPECT_EQ(with, WorkspaceMemoryEstimator::estimate(conventional, geometry));
        for (int query = 0; query < 3; ++query)
        {
            geometry.resident_graph_rows = query % 2 ? 16 : 512;
            EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, geometry),
                WorkspaceMemoryEstimator::estimate(conventional, geometry));
            EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, geometry),
                WorkspaceMemoryEstimator::estimate(withoutQFNMainQueryMarker(profile), geometry));
            geometry.mtp_target_query_rows = 0;
            const auto disabled = WorkspaceMemoryEstimator::estimate(profile, geometry);
            geometry.mtp_target_query_rows = 16;
            EXPECT_GT(WorkspaceMemoryEstimator::estimate(profile, geometry), disabled);
        }
        // Independent canonical factory delta rejects a mutant that drops
        // the dense sidecar in both QFN and conventional estimator branches.
        auto sharded = geometry;
        sharded.mtp_dense_layout = MTPShiftedKVHeadLayout::PrimaryTensorParallelShard;
        const auto sharded_bytes = WorkspaceMemoryEstimator::estimate(profile, sharded);
        if (device.is_cpu())
        {
            const auto attention_bytes = [&](int heads) {
                return attention_workspace::cpuParallelRequirements({
                    .compact_query_rows = attention::kMaxGroupedVerifierAttentionRows,
                    .local_query_heads = heads, .head_dim = 256,
                    .worker_count = geometry.device_compute_units}).total_bytes_with_alignment();
            };
            ASSERT_GE(with, sharded_bytes);
            EXPECT_EQ(with - sharded_bytes, attention_bytes(24) - attention_bytes(12));
        }
        if (device.is_rocm())
        {
            const auto cache_bytes = [&](int heads) {
                return kv_cache_workspace::conversionRequirements({
                    .configured_batch_size = 1, .configured_context_rows = context,
                    .requested_graph_rows = 16, .requested_batch_size = 1,
                    .conversion_row_bytes = size_t(heads) * 256 * sizeof(float)})
                    .total_bytes_with_alignment();
            };
            const auto attention_delta = rocmAttentionDescriptorBytes(geometry, 24, 2, 256, 16) -
                rocmAttentionDescriptorBytes(geometry, 12, 1, 256, 16);
            ASSERT_GE(with, sharded_bytes);
            EXPECT_EQ(with - sharded_bytes, attention_delta + cache_bytes(2) - cache_bytes(1));
        }
        if (device.is_gpu())
        {
            const auto dense = attention_workspace::requirements({
                .compact_query_rows = attention::kMaxGroupedVerifierAttentionRows,
                .request_count = 1, .local_query_heads = 24, .local_kv_heads = 2,
                .head_dim = 256, .context_rows = context});
            EXPECT_GE(with - without, dense.total_bytes_with_alignment());
        }
    }
}

/** @test Conventional dense source ownership remains independent of the QFN correction. */
TEST(Test__WorkspaceMemoryEstimator, QFNWorkspaceAdmissionPreservesConventionalDenseAttention)
{
    const test::ScopedGDNProjectionArithmetic arithmetic(GDNProjectionArithmetic::Native);
    auto profile = qfnSelectedMainWorkspaceProfile();
    profile.architecture = llaminar2::test::syntheticDenseArch();
    profile.model_geometry.reset();
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    {
        auto geometry = graphGeometry(device, 320, 2);
        geometry.first_layer = 0;
        geometry.last_layer = 47;
        geometry.resident_graph_rows = 512;
        geometry.max_context_rows = 262144;
        geometry.local_query_heads = 12;
        geometry.local_kv_heads = 1;
        EXPECT_GT(WorkspaceMemoryEstimator::estimate(profile, geometry),
            WorkspaceMemoryEstimator::estimate(withoutQFNMainQueryMarker(profile), geometry));
    }
}

/** @test A source quote freezes all selectors; only fresh or explicitly refreshed geometry adopts a later policy. */
TEST(Test__WorkspaceMemoryEstimator, FrozenPlanningPolicyDoesNotFollowLaterGlobalMutation)
{
    struct Restore {
        GDNProjectionArithmetic previous=debugEnv().gemm.gdn_projection_arithmetic;
        ~Restore(){mutableDebugEnv().gemm.gdn_projection_arithmetic=previous;}
    } restore;
    auto profile=qwen35MoEProfile(false);
    profile.architecture="qwen4exp";
    profile.tensors={
        {"blk.0.ssm_alpha.weight",0,"F32",size_t(32*2048),2048,0},
        {"blk.0.ssm_beta.weight",0,"F32",size_t(32*2048),2048,0}};
    for(const auto device:{DeviceId::cuda(0),DeviceId::rocm(0)}) {
        mutableDebugEnv().gemm.gdn_projection_arithmetic=GDNProjectionArithmetic::Native;
        auto frozen=graphGeometry(device);frozen.resident_graph_rows=16;
        const auto native=WorkspaceMemoryEstimator::estimate(profile,frozen);
        mutableDebugEnv().gemm.gdn_projection_arithmetic=GDNProjectionArithmetic::FP16MoEAlphaBeta;
        EXPECT_EQ(frozen.planning_policy.gdn_projection_arithmetic,GDNProjectionArithmetic::Native);
        EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile,frozen),native);
        auto fresh=graphGeometry(device);fresh.resident_graph_rows=16;
        EXPECT_EQ(fresh.planning_policy.gdn_projection_arithmetic,GDNProjectionArithmetic::FP16MoEAlphaBeta);
        const auto selected=WorkspaceMemoryEstimator::estimate(profile,fresh);
        EXPECT_GT(selected,native);
        frozen.planning_policy=WorkspacePlanningPolicy::current();
        EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile,frozen),selected);
    }
}

/** @test Loader and PMA agree on the declared shared width, and workspaces use each source axis. */
TEST(Test__WorkspaceMemoryEstimator, NativeSharedExpertWorkspaceUsesOriginalFFNAxis)
{
    using Fixture = llaminar2::test::PlanningGGUFFixture;
    using Format = GGUFTensorType;
    const Fixture file(true, true, Format::Q8_0, 512, std::nullopt, 8,
        Fixture::Geometry::FullAttentionGraph, 2, 8, Format::Q8_0, std::nullopt,
        Fixture::MoEDimensions{.hidden_columns = 2048, .shared_columns = 512,
            .top_k = 2, .shared_ffn_metadata_only = true}, std::nullopt, Format::Q6_K);
    ModelLoader loader;
    loader.setUseMmap(false);
    ASSERT_TRUE(loader.loadModel(file.path()));
    EXPECT_FALSE(loader.getModel().metadata.contains("qwen35moe.feed_forward_length"));
    const auto original = ModelMemoryProfile::fromLoader(loader);
    EXPECT_EQ(original.d_ff, 512);
    EXPECT_EQ(original.d_ff, loader.feedForwardLength());
    ASSERT_EQ(original.mtp_layer_count, 1);

    auto foreign_generic_width = original;
    foreign_generic_width.d_ff = 1;
    // ROCm's descriptor workspace is a device-free contract. The exact CUDA
    // dispatch workspace is unavailable unless that implementation was built.
    for (const auto backend : {DeviceType::ROCm
#ifdef HAVE_CUDA
        , DeviceType::CUDA
#endif
    })
    {
        SCOPED_TRACE(deviceTypeToString(backend));
        auto geometry = graphGeometry(DeviceId(backend, 1), 256, 2);
        geometry.shard_index = 1;
        geometry.runtime_device_policy_available = true;
        geometry.device_compute_units = 80; // Recorded workspace policy; no hardware query.
        geometry.last_layer = original.mainLayerCount() - 1;
        geometry.has_exact_tensor_parallel_assignment = true;
        geometry.local_query_head_start = 4;
        geometry.local_query_heads = 4;
        geometry.local_kv_head_start = 1;
        geometry.local_kv_heads = 1;
        geometry.local_d_ff_start = 256;
        geometry.native_shared_ffn_width = loader.feedForwardLength();
        geometry.local_vocab_start = 160;
        geometry.local_vocab = 160;
        const auto admitted = WorkspaceMemoryEstimator::estimate(original, geometry);
        EXPECT_GT(admitted, 0u);
        EXPECT_EQ(WorkspaceMemoryEstimator::estimate(foreign_generic_width, geometry), admitted);
        geometry.local_d_ff_start = 257;
        EXPECT_THROW((void)WorkspaceMemoryEstimator::estimate(original, geometry), std::runtime_error);
    }
}

/**
 * @test CPU participants price one shared set of RoPE angle planes; GPU keeps its publication ABI.
 *
 * The CPU extent is the largest graph invocation (batch x bucket rows, or the
 * grouped verifier rows) at the effective rotated width, priced through the same
 * contract the CPU RoPE kernel declares; estimate() adds this contribution.
 */
TEST(Test__WorkspaceMemoryEstimator, RoPEWorkspacePricesCPUAngleRowsAndGPUPublication)
{
    ModelMemoryProfile profile;
    profile.n_layers = 1;
    profile.head_dim = 128;
    TensorSizeInfo query;
    query.name = "blk.0.attn_q.weight";
    query.layer_index = 0;
    profile.tensors.push_back(query);

    WorkspaceMemoryGeometry cpu;
    cpu.device = DeviceId::cpu();
    cpu.batch_size = 2;
    cpu.resident_graph_rows = 64;
    cpu.mtp_target_query_rows = 8;
    cpu.first_layer = 0;
    cpu.last_layer = 0;
    EXPECT_EQ(WorkspaceMemoryEstimator::ropeWorkspaceBytes(profile, cpu),
              cpu_rope_workspace::requirements({.graph_rows = 128, .rotary_dim = 128}).total_bytes_with_alignment());
    cpu.mtp_target_query_rows = 200;
    EXPECT_EQ(WorkspaceMemoryEstimator::ropeWorkspaceBytes(profile, cpu),
              cpu_rope_workspace::requirements({.graph_rows = 200, .rotary_dim = 128}).total_bytes_with_alignment());
    // Partial RoPE prices only the rotated prefix's pairs.
    profile.rope_dimension_count = 32;
    EXPECT_EQ(WorkspaceMemoryEstimator::ropeWorkspaceBytes(profile, cpu),
              primitives::rope_angle_layout(200, 16).bytes);
    profile.rope_dimension_count = 128;
    EXPECT_EQ(WorkspaceMemoryEstimator::ropeWorkspaceBytes(profile, cpu),
              primitives::rope_angle_layout(200, 64).bytes);

    WorkspaceMemoryGeometry gpu = cpu;
    gpu.device = DeviceId::cuda(0);
    EXPECT_EQ(WorkspaceMemoryEstimator::ropeWorkspaceBytes(profile, gpu),
              rope_workspace::requirements({.graph_rows = 64}).total_bytes_with_alignment());

    profile.tensors.front().name = "blk.0.ssm_out.weight";
    EXPECT_EQ(WorkspaceMemoryEstimator::ropeWorkspaceBytes(profile, cpu), 0u);
}

/**
 * @test ROCm FA2<FP32> omits FP32 K/V temp buffers from the BOM when reading
 * native FP16 KV (head_dim >= 64), matching AttentionComputeStage byte-for-byte.
 */
TEST(Test__WorkspaceMemoryEstimator, ROCmNativeFP16KVOmissionMatchesSingleSourcePredicate)
{
    ModelMemoryProfile profile;
    profile.architecture = llaminar2::test::syntheticQwen2Arch();
    profile.n_layers = 4;
    profile.d_model = 2048;
    profile.d_ff = 4096;
    profile.n_heads = 16;
    profile.n_kv_heads = 4;
    profile.head_dim = 128;
    profile.vocab_size = 32000;
    TensorSizeInfo q;
    q.name = "blk.0.attn_q.weight";
    q.layer_index = 0;
    profile.tensors.push_back(q);

    WorkspaceMemoryGeometry rocm_fp32{
        .device = DeviceId::rocm(0),
        .device_compute_units = 60,
        .batch_size = 1,
        .resident_graph_rows = 64,
        .max_context_rows = 32768,
        .local_d_ff = 4096,
        .local_query_heads = 16,
        .local_kv_heads = 4,
        .first_layer = 0,
        .last_layer = 3,
        .total_shards = 1,
        .attention_kv_format = TensorType::FP32,
    };
    WorkspaceMemoryGeometry rocm_fp16 = rocm_fp32;
    rocm_fp16.attention_kv_format = TensorType::FP16;

    const std::size_t bytes_fp32 = WorkspaceMemoryEstimator::estimate(profile, rocm_fp32);
    const std::size_t bytes_fp16 = WorkspaceMemoryEstimator::estimate(profile, rocm_fp16);
    const std::size_t kv_tmp_expected =
        2ULL * static_cast<std::size_t>(rocm_fp32.max_context_rows) *
        static_cast<std::size_t>(rocm_fp32.local_kv_heads) *
        static_cast<std::size_t>(profile.head_dim) * sizeof(float);
    ASSERT_GT(bytes_fp32, bytes_fp16);
    EXPECT_EQ(bytes_fp32 - bytes_fp16, kv_tmp_expected);

    // Narrow heads (< 64) still require FP32 K/V conversion on ROCm.
    profile.head_dim = 32;
    EXPECT_EQ(
        WorkspaceMemoryEstimator::estimate(profile, rocm_fp32),
        WorkspaceMemoryEstimator::estimate(profile, rocm_fp16));
}

/** @test The production estimate retains the entire MoE contribution on each DSV4 TP2 card. */
TEST(Test__WorkspaceMemoryEstimator, DeepSeekV4TP2LaunchScratchRetainsMoEInProductionEstimate)
{
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    ModelMemoryProfile profile;
    profile.architecture = "deepseek4";
    profile.n_layers = 43;
    profile.d_model = 4096;
    profile.d_ff = 2048;
    profile.n_heads = 64;
    profile.n_kv_heads = 1;
    profile.head_dim = 512;
    profile.vocab_size = 129280;
    profile.max_seq_len = 1048576;
    profile.expert_count = 256;
    profile.expert_used_count = 6;
    profile.expert_feed_forward_length = 2048;
    profile.expert_shared_feed_forward_length = 2048;
    deepseek4::setMemoryGeometry(profile, DeepSeekV4MemoryGeometry{
        43, 4096, 4, 64, 512, 1024, 8, 1024, 128, 64, 128, 512, 256, 6, 21, 20, 64});

    // The release estimator authenticates ingress and Wo codebooks before
    // quoting its split banks. Type-only sources avoid adding generic GEMM
    // geometry to this isolated envelope witness.
    for (int layer = 0; layer < profile.n_layers; ++layer)
        for (const auto *name : {"hc_attn_fn.weight", "attn_q_a.weight", "attn_kv.weight",
                "attn_q_b.weight", "attn_output_a.weight", "attn_output_b.weight", "attn_compressor_kv.weight",
                "attn_compressor_gate.weight", "indexer_compressor_kv.weight", "indexer_compressor_gate.weight",
                "indexer.proj.weight", "indexer.attn_q_b.weight"})
            profile.tensors.push_back({.name = "blk." + std::to_string(layer) + "." + name,
                .quant_type = std::string_view(name) == "hc_attn_fn.weight" ? "F32" : "BF16", .layer_index = layer});
    // Only the full layer interval selects counted scratch. The empty interval
    // still quotes the same MoE envelope.
    for (const int context : {33024, 1048576})
        for (const int card : {0, 1})
        {
            SCOPED_TRACE(::testing::Message() << "context=" << context << " card=" << card);
            auto geometry = graphGeometry(DeviceId::cuda(card), 1024, 2);
            geometry.max_context_rows = context;
            geometry.resident_graph_rows = 4096;
            geometry.first_layer = 0;
            geometry.last_layer = 42;
            geometry.shard_index = card;
            geometry.runtime_device_policy_available = false;
            auto withoutCountedScratch = geometry;
            withoutCountedScratch.first_layer = 43;
            constexpr size_t kMetadataOnlyWorkspaceBytes = 2079252992;
            // Both decode dataflow kernels keep a bank of their own beside every overlay.
            const auto aligned = [](size_t bytes) { return (bytes + 255u) / 256u * 256u; };
            const size_t flowBanks = aligned(sizeof(deepseek4::decode_flow::PreAttentionBank)) + aligned(sizeof(deepseek4::decode_flow::PostAttentionBank));
            EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, withoutCountedScratch),
                      kMetadataOnlyWorkspaceBytes);
            EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, geometry),
                      kMetadataOnlyWorkspaceBytes + flowBanks);
            auto grouped = geometry;
            grouped.deepseek_v4_resolved_routed_prefill_arithmetic = deepseek4::CountedRoutedArithmetic::GroupedBF16;
            EXPECT_THROW((void)WorkspaceMemoryEstimator::estimate(profile, grouped), std::invalid_argument);
            grouped.deepseek_v4_grouped_routed_intermediate = 1024;
            EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, grouped), kMetadataOnlyWorkspaceBytes + flowBanks);

            // Force a smaller gate in a geometry-only witness. The production
            // estimator must now price the largest live plane, not zero and
            // not the sum of the four plane sizes. PUB's width is unchanged.
            auto smallerGate = profile;
            smallerGate.expert_used_count = 1;
            deepseek4::updatePlanningGeometry(smallerGate, [](auto &pg) { pg.geometry.experts_used = 1; });
            constexpr size_t kSmallGateBytes = 4096u * 4096u * sizeof(float);
            const size_t largestPlane = context == 33024 ? 135266304u : 272760832u;
            EXPECT_EQ(WorkspaceMemoryEstimator::estimate(smallerGate, geometry),
                WorkspaceMemoryEstimator::estimate(smallerGate, withoutCountedScratch) + largestPlane - kSmallGateBytes + flowBanks);
        }
#endif
}

/** @test Native routed ownership leaves exact-empty generic scratch and retains a quantized head. */
TEST(Test__WorkspaceMemoryEstimator, NativeDeepSeekV4ExactEmptyGenericProjectionRetainsOtherOwners)
{
#ifdef HAVE_CUDA
    ModelMemoryProfile profile;
    profile.architecture = "deepseek4";
    profile.n_layers = 43;
    profile.d_model = 4096;
    profile.d_ff = 2048;
    profile.n_heads = 64;
    profile.n_kv_heads = 1;
    profile.head_dim = 512;
    profile.vocab_size = 129280;
    profile.max_seq_len = 33024;
    profile.expert_count = 256;
    profile.expert_used_count = 6;
    profile.expert_feed_forward_length = profile.expert_shared_feed_forward_length = 2048;
    deepseek4::setMemoryGeometry(profile, DeepSeekV4MemoryGeometry{
        43, 4096, 4, 64, 512, 1024, 8, 1024, 128, 64, 128, 512, 256, 6, 21, 20, 64});
    profile.tensors = {{.name = "blk.0.ffn_gate_shexp.weight", .quant_type = "F32",
        .elements = 4096u * 2048u, .K = 4096, .layer_index = 0}};
    auto geometry = graphGeometry(DeviceId::cuda(0), 1024, 2);
    geometry.last_layer = 42;
    // Decode-only estimator input: the single row is implicit, and no
    // counted-prefill hardware query is needed. The GEMM contract has
    // its recorded compute-unit observation from graphGeometry().
    geometry.resident_graph_rows = 0;
    geometry.runtime_device_policy_available = true;
    geometry.routed_projection_workspace = RoutedProjectionWorkspaceOwnership::NativeDeepSeekV4CUDAIntermediateShard;
    using Cache = MoEWorkspaceBuffers::CUDARouterGateCache;
    const auto cache = debugEnv().gemm.cuda_moe_router_q8 ? Cache::Q8 : Cache::None;
    const size_t moe = MoEWorkspaceBuffers::cudaMoE(1, 4096, 2048, 256, 6, cache).total_bytes_with_alignment();
    const size_t floating = cuda::floating_gemm_workspace::projectionRequirements(1, 1024).total_bytes_with_alignment();
    // A native routed Gate source must not admit either its individual
    // generic projection or the fused Gate/Up side-stream owner.
    geometry.apportioned_routed_experts = true;
    profile.tensors.push_back({.name = "blk.0.ffn_gate_exps.weight", .quant_type = "Q8_0",
        .elements = 256u * 2048u * 4096u, .K = 4096, .layer_index = 0});
    const size_t exact_empty = WorkspaceMemoryEstimator::estimate(profile, geometry);
    EXPECT_EQ(exact_empty, moe + floating);

    const std::vector<int> fused_columns(2 * profile.expert_used_count, profile.expert_feed_forward_length);
    // Quote the real retained width without initializing a CUDA context.
    auto prefill = geometry;
    prefill.resident_graph_rows = 4096;
    EXPECT_EQ(WorkspaceMemoryEstimator::genericCUDAQuantizedProjectionBytes(profile, prefill), 0u);
    prefill.routed_projection_workspace = RoutedProjectionWorkspaceOwnership::IncludesGenericProjections;
    const size_t generic_prefill = WorkspaceMemoryEstimator::genericCUDAQuantizedProjectionBytes(profile, prefill);
    auto generic_decode = geometry;
    generic_decode.routed_projection_workspace = prefill.routed_projection_workspace;
    const size_t generic_with_anchor = WorkspaceMemoryEstimator::estimate(profile, generic_decode);
    profile.tensors.back().name = "blk.0.ffn_up_exps.weight";
    // The Gate anchor's fused Gate/Up scatter is a compact-decode owner
    // (it overlays the larger prefill regime, matching WorkspaceAllocator),
    // so the 4096-row prefill quote is the same with or without the anchor;
    // the anchor's cost is proven on the decode quote below.
    EXPECT_EQ(generic_prefill, WorkspaceMemoryEstimator::genericCUDAQuantizedProjectionBytes(profile, prefill));
    WorkspaceRequirements fused_decode;
    cuda::quantized_gemm_workspace::appendFusedProjectionRequirements(fused_decode, 1, fused_columns, 4096);
    EXPECT_GT(fused_decode.total_bytes_with_alignment(), 0u);
    EXPECT_EQ(generic_with_anchor, WorkspaceMemoryEstimator::estimate(profile, generic_decode) +
        fused_decode.total_bytes_with_alignment());
    profile.tensors.pop_back();

    profile.tensors.push_back({.name = "output.weight", .quant_type = "Q8_0",
        .elements = 4096u * 129280u, .K = 4096, .layer_index = -1});
    const size_t with_head = WorkspaceMemoryEstimator::estimate(profile, geometry);
    // Only the generic quantized head was added. It must still be priced,
    // with an identical quote under the ordinary generic routed policy.
    EXPECT_GT(with_head, exact_empty);
    geometry.routed_projection_workspace = RoutedProjectionWorkspaceOwnership::IncludesGenericProjections;
    EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, geometry), with_head);
#endif
}

/** @test The DSV4 counted-prefill launch-scratch region overlays the MoE gate at C=1M. */
TEST(Test__WorkspaceMemoryEstimator, DeepSeekV4LaunchScratchOverlaysPlanesOnMoEGate)
{
    using namespace llaminar2::deepseek4;
    // M=4096, TP2, one ordinary sequence. Same stable MoE names as production.
    const auto moe = MoEWorkspaceBuffers::cudaMoE(4096, 4096, 2048, 256, 6);
    const auto *gate = moe.find(MoEWorkspaceBuffers::PREFILL_GATE);
    ASSERT_NE(gate, nullptr);
    EXPECT_EQ(gate->size_bytes, 402653184u)
        << "FP32 gate anchor must be rows x topK x hidden x 4 = 4096 x 6 x 4096 x 4";

    const auto plane = [](const char *name, size_t bytes,
                          WorkspaceExecutionRegime regime = WorkspaceExecutionRegime::PrefillOnly) {
        WorkspaceDescriptor descriptor{name, bytes, 256, true, regime};
        descriptor.alias_with = prefillLaunchScratchAliases();
        return descriptor;
    };
    const size_t ingress = prefillIngressSplitLayout(4096, 4 * 4096u, 4096, 512, (2u + 4u) * 4u).bytes();
    const size_t wo = prefillOutputSplitBytes(4096, 4, 8 * 512u, 4 * 1024u);
    const size_t rounded = countedPrefillPostRoundedBytes(4096, 4096);
    const size_t decoded = PrefillDecodedKVLayout(512, (1048576u + 3u) / 4u, 128, 4096).bytes();

    WorkspaceRequirements combined = moe;
    for (auto &buffer : combined.buffers)
        if (buffer.name == std::string(kPrefillGateAnchor))
            buffer.alias_with = prefillLaunchScratchAliases();
    combined.merge(WorkspaceRequirements{
        .buffers = {plane(kPrefillIngressSplitBank, ingress), plane(kPrefillDecodedKVBank, decoded),
                    plane(kPrefillOutputSplitBank, wo), plane(kPrefillPostRoundedBank, rounded)}});

    // The current pre-overlay bill charges the MoE envelope plus the sum of the
    // four planes; the region-aware bill prices the gate interval once.
    const size_t four_planes = ingress + wo + rounded + decoded;
    ASSERT_EQ(four_planes, 575799296u)
        << "135,266,304 + 134,217,728 + 33,554,432 + 272,760,832";
    const size_t before = moe.total_bytes_with_alignment() + four_planes;
    const size_t after = combined.total_bytes_with_alignment();
    EXPECT_EQ(after, moe.total_bytes_with_alignment())
        << "All four chunk-local planes must fit inside the already-paid gate anchor";
    EXPECT_EQ(before - after, 575799296u)
        << "ds-10/d55 serial phase overlay saving at C=1,048,576, M=4096";

    auto grouped = combined;
    auto activation = plane(kPrefillRoutedActivationBank, countedPrefillRoutedBytes(4096, 6, 4096));
    auto middle = plane(kPrefillRoutedMiddleBank, countedPrefillRoutedBytes(4096, 6, 1024));
    describeGroupedPostScratchLifetime(activation);
    describeGroupedPostScratchLifetime(middle);
    grouped.merge(WorkspaceRequirements{.buffers = {activation, middle}});
    EXPECT_EQ(middle.alias_with, std::vector<std::string>{MoEWorkspaceBuffers::PREFILL_UP});
    EXPECT_EQ(grouped.total_bytes_with_alignment(), after)
        << "Activation reuses Gate; middle overlaps with Gate's lifetime and reuses only Up";

    // Smaller context: decoded shrinks but the overlay still costs zero marginal bytes.
    const size_t decoded_small = PrefillDecodedKVLayout(512, (33024u + 3u) / 4u, 128, 4096).bytes();
    WorkspaceRequirements small = moe;
    for (auto &buffer : small.buffers)
        if (buffer.name == std::string(kPrefillGateAnchor))
            buffer.alias_with = prefillLaunchScratchAliases();
    small.merge(WorkspaceRequirements{.buffers = {plane(kPrefillIngressSplitBank, ingress),
        plane(kPrefillDecodedKVBank, decoded_small), plane(kPrefillOutputSplitBank, wo),
        plane(kPrefillPostRoundedBank, rounded)}});
    EXPECT_EQ(small.total_bytes_with_alignment(), moe.total_bytes_with_alignment())
        << "At C=33,024 the decoded bank (12,779,520 B) also overlays the gate anchor";
}

TEST(Test__WorkspaceMemoryEstimator, Qwen4ExpCPUNoMTPAdmitsRetainedMegakernelScratch)
{
    ModelMemoryProfile profile;
    profile.architecture = "qwen4exp";
    profile.n_layers = 4;
    profile.n_heads = 16;
    profile.n_kv_heads = 2;
    profile.head_dim = 256;
    profile.d_model = 2048;
    profile.d_ff = 512;
    profile.vocab_size = 32768;
    profile.expert_count = 16;
    profile.expert_used_count = 8;
    profile.expert_feed_forward_length = 512;
    profile.gdn_group_count = 16;
    profile.gdn_time_step_rank = 32;
    profile.gdn_state_size = 128;
    profile.gdn_inner_size = 4096;
    profile.gdn_conv_kernel_size = 4;
    Qwen4ExpMemoryGeometry g;
    g.residual_gate_rank = 256;
    g.ple_heads = 16;
    g.ple_row_elements = 160;
    g.ple_decoder_layer = 1;
    g.ple_table_rows = 160;
    g.ple_table_row_bytes = 90;
    g.ple_table_native_bytes = 160 * 90;
    qwen4exp::setMemoryGeometry(profile, g);
    profile.tensors = {
        {"blk.0.hc_attn_down_inject.weight", 260u * 8192u, "Q8_0", 260u * 8192u, 8192u, 0},
        {"blk.0.ffn_gate_exps.weight", 16u * 512u * 2048u / 2u, "IQ4_XS", 16u * 512u * 2048u, 2048u, 0},
        {"blk.0.ffn_up_exps.weight", 16u * 512u * 2048u / 2u, "IQ4_XS", 16u * 512u * 2048u, 2048u, 0},
        {"blk.0.ffn_down_exps.weight", 16u * 2048u * 512u / 2u, "Q4_K", 16u * 2048u * 512u, 512u, 0},
        {"output.weight", 32768u * 2048u, "Q6_K", 32768u * 2048u, 2048u, -1},
    };
    WorkspaceMemoryGeometry geometry;
    geometry.device = DeviceId::cpu();
    geometry.device_compute_units = 8;
    geometry.cpu_execution = llaminar2::test::kSyntheticCPUExecutionGeometry;
    geometry.batch_size = 1;
    geometry.resident_graph_rows = 64;
    geometry.max_context_rows = 256;
    geometry.first_layer = 0;
    geometry.last_layer = 3;
    geometry.total_shards = 1;
    geometry.mtp_target_query_rows = 0; // --no-mtp

    const size_t admitted = WorkspaceMemoryEstimator::estimate(profile, geometry);
    const auto megakernel_reqs = qwen4ExpCPUMegakernelWorkspaceRequirements(
        /*max_float_k=*/8192, /*top_k=*/8, /*expert_intermediate=*/512, /*d_model=*/2048, /*has_routed=*/true);
    // The admitted CPU budget must cover both ordinary projection scratch and the
    // retained M=1 megakernel scratch banks even when --no-mtp omits compact MTP headroom.
    WorkspaceRequirements runtime_family = megakernel_reqs;
    runtime_family.merge(CPUProjectionWorkspaceContract::sourceNative("Q8_0",
        {.rows = 64, .n = 260, .k = 8192, .serial_n = 0, .workers = 8, .execution = geometry.cpu_execution}));
    const auto plan = DeviceWorkspaceManager::planSerialFamily({runtime_family});
    ASSERT_TRUE(plan.valid());
    EXPECT_GE(admitted, plan.totalPhysicalBytes());
}
