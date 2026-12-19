/**
 * @file Test__HiddenStateRowSelectStage.cpp
 * @brief Unit tests for bucketed-prefill hidden-state row selection.
 *
 * Verifies both row-ownership policies: dynamic PrefillReplayParams select the
 * expected hidden-state row, while graph-fixed checkpoints reject replay
 * mutation and declare no GPU metadata workspace. LMHeadStage also consumes
 * the stable one-row scratch at GEMM activation offset zero.
 */

#include <gtest/gtest.h>

#include "execution/compute_stages/stages/HiddenStateRowSelectStage.h"
#include "execution/compute_stages/stages/HiddenStateRowsSelectStage.h"
#include "execution/compute_stages/stages/LMHeadStage.h"
#include "execution/local_execution/device/WorkspaceDescriptor.h"
#include "tensors/Tensors.h"
#include "utils/PreparedWeightTestHarness.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
    /// @brief Fill each row with a distinct, easy-to-check affine pattern.
    std::unique_ptr<FP32Tensor> makeHiddenStates(int seq_len, int d_model)
    {
        auto hidden = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(seq_len), static_cast<size_t>(d_model)},
            DeviceId::cpu());
        float *hidden_data = hidden->mutable_data();
        for (int row = 0; row < seq_len; ++row)
        {
            for (int column = 0; column < d_model; ++column)
            {
                hidden_data[static_cast<size_t>(row) * d_model + column] =
                    100.0f * static_cast<float>(row + 1) + static_cast<float>(column);
            }
        }
        return hidden;
    }

    /// @brief Build deterministic FP32 LM-head weights in [vocab_size, d_model] layout.
    std::unique_ptr<FP32Tensor> makeLmHeadWeights(int vocab_size, int d_model)
    {
        auto weights = std::make_unique<FP32Tensor>(
            std::vector<size_t>{static_cast<size_t>(vocab_size), static_cast<size_t>(d_model)},
            DeviceId::cpu());
        float *weight_data = weights->mutable_data();
        for (int vocab_idx = 0; vocab_idx < vocab_size; ++vocab_idx)
        {
            for (int column = 0; column < d_model; ++column)
            {
                weight_data[static_cast<size_t>(vocab_idx) * d_model + column] =
                    0.01f * static_cast<float>((vocab_idx % 7) - 3) +
                    0.001f * static_cast<float>((column % 5) - 2);
            }
        }
        return weights;
    }

    /// @brief Compute one-row LM-head reference from a selected hidden-state row.
    std::vector<float> computeReferenceLogits(
        const FP32Tensor &hidden,
        const FP32Tensor &weights,
        int selected_row,
        int vocab_size,
        int d_model)
    {
        const float *hidden_data = hidden.data();
        const float *weight_data = weights.data();
        std::vector<float> reference(static_cast<size_t>(vocab_size), 0.0f);
        for (int vocab_idx = 0; vocab_idx < vocab_size; ++vocab_idx)
        {
            float dot_product = 0.0f;
            for (int column = 0; column < d_model; ++column)
            {
                dot_product += hidden_data[static_cast<size_t>(selected_row) * d_model + column] *
                               weight_data[static_cast<size_t>(vocab_idx) * d_model + column];
            }
            reference[static_cast<size_t>(vocab_idx)] = dot_product;
        }
        return reference;
    }

    /// @brief Assert that row zero of logits matches a reference vector.
    void expectLogitsNear(const FP32Tensor &logits, const std::vector<float> &reference)
    {
        const float *logit_data = logits.data();
        for (size_t vocab_idx = 0; vocab_idx < reference.size(); ++vocab_idx)
        {
            EXPECT_NEAR(logit_data[vocab_idx], reference[vocab_idx], 1e-4f)
                << "vocab_idx=" << vocab_idx;
        }
    }

    /// @brief Assert that one row of a batched logits tensor matches a reference vector.
    void expectLogitsRowNear(const FP32Tensor &logits, int row, int vocab_size, const std::vector<float> &reference)
    {
        const float *logit_data = logits.data() + static_cast<size_t>(row) * static_cast<size_t>(vocab_size);
        for (size_t vocab_idx = 0; vocab_idx < reference.size(); ++vocab_idx)
        {
            EXPECT_NEAR(logit_data[vocab_idx], reference[vocab_idx], 1e-4f)
                << "row=" << row << " vocab_idx=" << vocab_idx;
        }
    }

    /// @brief Return max absolute difference between current logits and saved logits.
    float maxDifference(const FP32Tensor &logits, const std::vector<float> &saved_logits)
    {
        const float *logit_data = logits.data();
        float max_difference = 0.0f;
        for (size_t vocab_idx = 0; vocab_idx < saved_logits.size(); ++vocab_idx)
        {
            max_difference = std::max(max_difference, std::fabs(logit_data[vocab_idx] - saved_logits[vocab_idx]));
        }
        return max_difference;
    }

#ifndef LLAMINAR_HIDDEN_STATE_ROW_SELECT_STAGE_SOURCE
#define LLAMINAR_HIDDEN_STATE_ROW_SELECT_STAGE_SOURCE "src/v2/execution/compute_stages/stages/HiddenStateRowSelectStage.cpp"
#endif

#ifndef LLAMINAR_HIDDEN_STATE_ROWS_SELECT_STAGE_SOURCE
#define LLAMINAR_HIDDEN_STATE_ROWS_SELECT_STAGE_SOURCE "src/v2/execution/compute_stages/stages/HiddenStateRowsSelectStage.cpp"
#endif

    /// @brief Read a source file from the CMake-configured path, with repo-root fallbacks for ad hoc builds.
    std::string readSourceFile(const std::string &source_path)
    {
        std::vector<std::filesystem::path> candidates;
        candidates.push_back(std::filesystem::path(source_path));
        candidates.push_back(std::filesystem::current_path());
        candidates.push_back("/src");

        std::ifstream input;
        for (size_t candidate_idx = 0; candidate_idx < candidates.size(); ++candidate_idx)
        {
            auto root = candidates[candidate_idx];
            for (int depth = 0; depth < 8 && !root.empty(); ++depth)
            {
                const auto path = candidate_idx == 0
                    ? root
                    : root / source_path;
                input.open(path);
                if (input)
                    break;
                input.close();
                input.clear();
                root = root.parent_path();
            }
            if (input)
                break;
        }
        if (!input)
            return {};
        std::ostringstream buffer;
        buffer << input.rdbuf();
        return buffer.str();
    }

    /// @brief Extract a method body between two stable signature markers.
    std::string extractMethodBody(
        const std::string &source,
        const std::string &begin_marker,
        const std::string &end_marker)
    {
        const size_t begin = source.find(begin_marker);
        if (begin == std::string::npos)
            return {};
        const size_t end = source.find(end_marker, begin + begin_marker.size());
        if (end == std::string::npos)
            return source.substr(begin);
        return source.substr(begin, end - begin);
    }
}

TEST(Test__HiddenStateRowSelectStage, BorrowedWordPrefixCopiesOnlySelectedRow)
{
    auto hidden = makeHiddenStates(3, 8);
    FP32Tensor scratch({3, 4}, DeviceId::cpu());
    std::fill_n(scratch.mutable_data(), 12, -1.0f);
    HiddenStateRowSelectStage::Params params;
    params.device_id = DeviceId::cpu();
    params.input = hidden.get();
    params.output = &scratch;
    params.seq_len = 3;
    params.d_model = 8;
    params.selected_row_idx = 1;
    params.input_buffer_id = BufferId::HIDDEN_STATE;
    params.output_buffer_id = BufferId::Q_PROJ;
    params.output_layout = HiddenStateRowSelectStage::Params::OutputLayout::BorrowedWordPrefix;
    HiddenStateRowSelectStage stage(params);
    ASSERT_TRUE(stage.execute(nullptr));
    EXPECT_TRUE(std::equal(scratch.data(), scratch.data() + 8, hidden->data() + 8));
    EXPECT_TRUE(std::all_of(scratch.data() + 8, scratch.data() + 12, [](float x) { return x == -1; }));
}

TEST(Test__HiddenStateRowSelectStage, CPUReplayParamsChangeSelectedRow)
{
    const int bucket_seq_len = 6;
    const int d_model = 8;
    auto hidden = makeHiddenStates(bucket_seq_len, d_model);
    auto scratch = std::make_unique<FP32Tensor>(
        std::vector<size_t>{1, static_cast<size_t>(d_model)},
        DeviceId::cpu());

    HiddenStateRowSelectStage::Params params;
    params.device_id = DeviceId::cpu();
    params.input = hidden.get();
    params.output = scratch.get();
    params.seq_len = bucket_seq_len;
    params.d_model = d_model;
    params.selected_row_idx = 1;

    HiddenStateRowSelectStage stage(params);
    ASSERT_TRUE(stage.execute(nullptr));
    for (int column = 0; column < d_model; ++column)
    {
        EXPECT_FLOAT_EQ(scratch->data()[column], hidden->data()[static_cast<size_t>(1) * d_model + column]);
    }

    stage.updatePrefillReplayParams(IComputeStage::PrefillReplayParams{
        /*real_seq_len=*/4,
        /*bucket_seq_len=*/bucket_seq_len,
        /*token_offset=*/128});
    ASSERT_EQ(stage.selectedRowForTesting(), 3);
    ASSERT_TRUE(stage.execute(nullptr));
    for (int column = 0; column < d_model; ++column)
    {
        EXPECT_FLOAT_EQ(scratch->data()[column], hidden->data()[static_cast<size_t>(3) * d_model + column]);
    }
}

/**
 * @brief Prove fixed checkpoint rows cannot acquire mutable replay state.
 *
 * A diagnostic checkpoint's row is part of its graph geometry. Updating
 * PrefillReplayParams must therefore leave the row unchanged, and GPU versions
 * must not declare the device scalar used by dynamic bucket replay.
 */
TEST(Test__HiddenStateRowSelectStage, FixedDeviceRowHasNoReplayOrScalarWorkspace)
{
    const int seq_len = 6;
    const int d_model = 8;
    auto hidden = makeHiddenStates(seq_len, d_model);
    auto scratch = std::make_unique<FP32Tensor>(
        std::vector<size_t>{1, static_cast<size_t>(d_model)},
        DeviceId::cpu());

    HiddenStateRowSelectStage::Params cpu_params;
    cpu_params.device_id = DeviceId::cpu();
    cpu_params.input = hidden.get();
    cpu_params.output = scratch.get();
    cpu_params.seq_len = seq_len;
    cpu_params.d_model = d_model;
    cpu_params.selected_row_idx = 4;
    cpu_params.selection_policy =
        HiddenStateRowSelectStage::SelectionPolicy::FixedDeviceRow;

    HiddenStateRowSelectStage cpu_stage(cpu_params);
    EXPECT_FALSE(cpu_stage.hasPrefillReplayParams());
    cpu_stage.updatePrefillReplayParams(IComputeStage::PrefillReplayParams{
        /*real_seq_len=*/2,
        /*bucket_seq_len=*/seq_len,
        /*token_offset=*/0});
    EXPECT_EQ(cpu_stage.selectedRowForTesting(), 4);
    ASSERT_TRUE(cpu_stage.execute(nullptr));
    for (int column = 0; column < d_model; ++column)
    {
        EXPECT_FLOAT_EQ(
            scratch->data()[column],
            hidden->data()[static_cast<size_t>(4) * d_model + column]);
    }

    HiddenStateRowSelectStage::Params gpu_params;
    gpu_params.device_id = DeviceId::rocm(0);
    gpu_params.seq_len = seq_len;
    gpu_params.d_model = d_model;
    gpu_params.selected_row_idx = 4;
    gpu_params.selection_policy =
        HiddenStateRowSelectStage::SelectionPolicy::FixedDeviceRow;

    HiddenStateRowSelectStage gpu_stage(gpu_params);
    EXPECT_FALSE(gpu_stage.hasPrefillReplayParams());
    EXPECT_EQ(
        gpu_stage.graphLaunchPreparationPolicy(),
        GraphLaunchPreparationPolicy::None);
    EXPECT_TRUE(
        gpu_stage.getWorkspaceRequirements(seq_len, d_model, 0)
            .buffers.empty());
}

/**
 * @brief Prove resident request lengths bypass every host replay mechanism.
 *
 * The pointer is deliberately an opaque non-null sentinel because unit tests
 * must not perform GPU work. Construction-time policy is the behavior under
 * test: no mutable replay parameters, no graph-launch upload hook, and no
 * selected-row workspace may be declared.
 */
TEST(Test__HiddenStateRowSelectStage, DeviceResidentRequestLengthHasNoHostReplayState)
{
    constexpr uintptr_t kOpaqueDeviceAddress = 0x1000;
    const auto *request_length_device =
        reinterpret_cast<const int32_t *>(kOpaqueDeviceAddress);

    HiddenStateRowSelectStage::Params params;
    params.device_id = DeviceId::rocm(0);
    params.seq_len = 512;
    params.d_model = 2048;
    params.selected_row_idx = 511;
    params.selection_policy =
        HiddenStateRowSelectStage::SelectionPolicy::
            DeviceResidentRequestLength;
    params.request_sequence_length_device = request_length_device;

    HiddenStateRowSelectStage stage(params);
    EXPECT_EQ(
        stage.selectionPolicyForTesting(),
        HiddenStateRowSelectStage::SelectionPolicy::
            DeviceResidentRequestLength);
    EXPECT_EQ(
        stage.requestSequenceLengthDeviceForTesting(),
        request_length_device);
    EXPECT_FALSE(stage.hasPrefillReplayParams());
    EXPECT_EQ(
        stage.graphLaunchPreparationPolicy(),
        GraphLaunchPreparationPolicy::None);
    EXPECT_TRUE(
        stage.getWorkspaceRequirements(
                 params.seq_len,
                 params.d_model,
                 0)
            .buffers.empty());

    stage.updatePrefillReplayParams(IComputeStage::PrefillReplayParams{
        /*real_seq_len=*/443,
        /*bucket_seq_len=*/512,
        /*token_offset=*/0});
    EXPECT_EQ(stage.selectedRowForTesting(), 511)
        << "Resident metadata, not a host replay setter, owns the row";
}

TEST(Test__HiddenStateRowSelectStage, GPUWorkspaceRequirementsDeclareSelectedRowScalar)
{
    HiddenStateRowSelectStage::Params params;
    params.device_id = DeviceId::rocm(0);
    params.seq_len = 8;
    params.d_model = 32;
    HiddenStateRowSelectStage stage(params);

    const WorkspaceRequirements reqs = stage.getWorkspaceRequirements(8, 32, 0);
    ASSERT_EQ(reqs.buffers.size(), 1u);
    EXPECT_NE(reqs.buffers[0].name.find(HiddenStateRowSelectStage::WS_SELECTED_ROW_SCALAR), std::string::npos);
    EXPECT_GE(reqs.buffers[0].size_bytes, sizeof(int));
    EXPECT_TRUE(reqs.buffers[0].required);
}

TEST(Test__HiddenStateRowSelectStage, ReplayRowUpdateKeepsDeclaredWorkspaceNameStable)
{
    HiddenStateRowSelectStage::Params params;
    params.device_id = DeviceId::rocm(0);
    params.seq_len = 8;
    params.d_model = 32;
    params.selected_row_idx = 1;
    HiddenStateRowSelectStage stage(params);

    const WorkspaceRequirements before = stage.getWorkspaceRequirements(8, 32, 0);
    ASSERT_EQ(before.buffers.size(), 1u);
    stage.setSelectedRowForReplay(5);
    EXPECT_EQ(stage.selectedRowForTesting(), 5);
    const WorkspaceRequirements after = stage.getWorkspaceRequirements(8, 32, 0);
    ASSERT_EQ(after.buffers.size(), 1u);
    EXPECT_EQ(before.buffers[0].name, after.buffers[0].name);

    stage.setSelectedRowForReplay(99);
    EXPECT_EQ(stage.selectedRowForTesting(), 7);
    const WorkspaceRequirements clamped = stage.getWorkspaceRequirements(8, 32, 0);
    ASSERT_EQ(clamped.buffers.size(), 1u);
    EXPECT_EQ(before.buffers[0].name, clamped.buffers[0].name);
}

TEST(Test__HiddenStateRowSelectStage, UsesExplicitStableWorkspaceBufferName)
{
    HiddenStateRowSelectStage::Params params;
    params.device_id = DeviceId::rocm(0);
    params.seq_len = 8;
    params.d_model = 32;
    params.workspace_buffer_name = "mtp_terminal_hidden_selected_row";
    HiddenStateRowSelectStage stage(params);

    const WorkspaceRequirements reqs = stage.getWorkspaceRequirements(8, 32, 0);
    ASSERT_EQ(reqs.buffers.size(), 1u);
    EXPECT_EQ(reqs.buffers[0].name, "mtp_terminal_hidden_selected_row");

    stage.setSelectedRowForReplay(3);
    const WorkspaceRequirements after = stage.getWorkspaceRequirements(8, 32, 0);
    ASSERT_EQ(after.buffers.size(), 1u);
    EXPECT_EQ(after.buffers[0].name, "mtp_terminal_hidden_selected_row");
}

TEST(Test__HiddenStateRowSelectStage, GraphLaunchPreparationPolicyIsExplicit)
{
    HiddenStateRowSelectStage::Params single_gpu_params;
    single_gpu_params.device_id = DeviceId::cuda(0);
    single_gpu_params.seq_len = 8;
    single_gpu_params.d_model = 32;
    HiddenStateRowSelectStage single_gpu(single_gpu_params);
    EXPECT_EQ(
        single_gpu.graphLaunchPreparationPolicy(),
        GraphLaunchPreparationPolicy::CaptureAndReplay);

    HiddenStateRowsSelectStage::Params multi_gpu_params;
    multi_gpu_params.device_id = DeviceId::rocm(0);
    multi_gpu_params.seq_len = 8;
    multi_gpu_params.d_model = 32;
    multi_gpu_params.selected_row_count = 3;
    HiddenStateRowsSelectStage multi_gpu(multi_gpu_params);
    EXPECT_EQ(
        multi_gpu.graphLaunchPreparationPolicy(),
        GraphLaunchPreparationPolicy::CaptureAndReplay);

    HiddenStateRowSelectStage::Params cpu_params;
    cpu_params.device_id = DeviceId::cpu();
    cpu_params.seq_len = 8;
    cpu_params.d_model = 32;
    HiddenStateRowSelectStage cpu_stage(cpu_params);
    EXPECT_EQ(
        cpu_stage.graphLaunchPreparationPolicy(),
        GraphLaunchPreparationPolicy::None);
}

TEST(Test__HiddenStateRowSelectStage, LMHeadUsesScratchOffsetZeroWhenSelectedRowChanges)
{
    const int bucket_seq_len = 7;
    const int d_model = 16;
    const int vocab_size = 32;
    auto hidden = makeHiddenStates(bucket_seq_len, d_model);
    auto scratch = std::make_unique<FP32Tensor>(
        std::vector<size_t>{1, static_cast<size_t>(d_model)},
        DeviceId::cpu());
    auto weights = makeLmHeadWeights(vocab_size, d_model);
    auto logits = std::make_unique<FP32Tensor>(
        std::vector<size_t>{1, static_cast<size_t>(vocab_size)},
        DeviceId::cpu());
    auto prepared_lm_head = makePreparedGemmFixture(weights.get(), DeviceId::cpu(), "output.weight");

    HiddenStateRowSelectStage::Params row_params;
    row_params.device_id = DeviceId::cpu();
    row_params.input = hidden.get();
    row_params.output = scratch.get();
    row_params.seq_len = bucket_seq_len;
    row_params.d_model = d_model;
    HiddenStateRowSelectStage row_select(row_params);

    LMHeadStage::Params lm_params;
    lm_params.device_id = DeviceId::cpu();
    lm_params.hidden_states = scratch.get();
    lm_params.lm_head_weight = weights.get();
    lm_params.logits = logits.get();
    lm_params.seq_len = 1;
    lm_params.d_model = d_model;
    lm_params.vocab_size = vocab_size;
    lm_params.prepared_ref = prepared_lm_head.ref;
    lm_params.prepared_store = prepared_lm_head.store.get();
    lm_params.use_prefill_replay_row_offset = false;
    LMHeadStage lm_head(lm_params);

    row_select.updatePrefillReplayParams(IComputeStage::PrefillReplayParams{3, bucket_seq_len, 0});
    ASSERT_TRUE(row_select.execute(nullptr));
    ASSERT_EQ(lm_head.activationRowOffsetForLogits(), 0);
    ASSERT_FALSE(lm_head.hasPrefillReplayParams());
    ASSERT_TRUE(lm_head.execute(nullptr));

    const auto first_reference = computeReferenceLogits(*hidden, *weights, 2, vocab_size, d_model);
    expectLogitsNear(*logits, first_reference);
    const std::vector<float> first_logits(logits->data(), logits->data() + vocab_size);

    row_select.updatePrefillReplayParams(IComputeStage::PrefillReplayParams{6, bucket_seq_len, 0});
    ASSERT_TRUE(row_select.execute(nullptr));
    ASSERT_EQ(lm_head.activationRowOffsetForLogits(), 0);
    ASSERT_TRUE(lm_head.execute(nullptr));

    const auto second_reference = computeReferenceLogits(*hidden, *weights, 5, vocab_size, d_model);
    expectLogitsNear(*logits, second_reference);
    EXPECT_GT(maxDifference(*logits, first_logits), 1e-3f);
}

TEST(Test__HiddenStateRowSelectStage, CPUMultiRowSelectPacksRowsInRequestedOrder)
{
    const int seq_len = 7;
    const int d_model = 12;
    const std::vector<int> selected_rows{5, 1, 3};
    auto hidden = makeHiddenStates(seq_len, d_model);
    auto scratch = std::make_unique<FP32Tensor>(
        std::vector<size_t>{selected_rows.size(), static_cast<size_t>(d_model)},
        DeviceId::cpu());

    HiddenStateRowsSelectStage::Params params;
    params.device_id = DeviceId::cpu();
    params.input = hidden.get();
    params.output = scratch.get();
    params.seq_len = seq_len;
    params.d_model = d_model;
    params.selected_row_count = static_cast<int>(selected_rows.size());
    params.selected_row_indices = selected_rows;
    HiddenStateRowsSelectStage stage(params);

    ASSERT_TRUE(stage.execute(nullptr));
    for (size_t output_row = 0; output_row < selected_rows.size(); ++output_row)
    {
        const int source_row = selected_rows[output_row];
        for (int column = 0; column < d_model; ++column)
        {
            EXPECT_FLOAT_EQ(
                scratch->data()[output_row * static_cast<size_t>(d_model) + static_cast<size_t>(column)],
                hidden->data()[static_cast<size_t>(source_row) * static_cast<size_t>(d_model) + static_cast<size_t>(column)])
                << "output_row=" << output_row << " column=" << column;
        }
    }
}

TEST(Test__HiddenStateRowSelectStage, BatchedLMHeadFromMultiRowScratchMatchesSerialRows)
{
    const int seq_len = 8;
    const int d_model = 24;
    const int vocab_size = 40;
    const std::vector<int> selected_rows{6, 2, 7};
    auto hidden = makeHiddenStates(seq_len, d_model);
    auto scratch = std::make_unique<FP32Tensor>(
        std::vector<size_t>{selected_rows.size(), static_cast<size_t>(d_model)},
        DeviceId::cpu());
    auto weights = makeLmHeadWeights(vocab_size, d_model);
    auto logits = std::make_unique<FP32Tensor>(
        std::vector<size_t>{selected_rows.size(), static_cast<size_t>(vocab_size)},
        DeviceId::cpu());
    auto prepared_lm_head = makePreparedGemmFixture(weights.get(), DeviceId::cpu(), "output.weight");

    HiddenStateRowsSelectStage::Params row_params;
    row_params.device_id = DeviceId::cpu();
    row_params.input = hidden.get();
    row_params.output = scratch.get();
    row_params.seq_len = seq_len;
    row_params.d_model = d_model;
    row_params.selected_row_count = static_cast<int>(selected_rows.size());
    row_params.selected_row_indices = selected_rows;
    HiddenStateRowsSelectStage row_select(row_params);
    ASSERT_TRUE(row_select.execute(nullptr));

    LMHeadStage::Params lm_params;
    lm_params.device_id = DeviceId::cpu();
    lm_params.hidden_states = scratch.get();
    lm_params.lm_head_weight = weights.get();
    lm_params.logits = logits.get();
    lm_params.seq_len = static_cast<int>(selected_rows.size());
    lm_params.d_model = d_model;
    lm_params.vocab_size = vocab_size;
    lm_params.compute_all_positions = true;
    lm_params.use_prefill_replay_row_offset = false;
    lm_params.prepared_ref = prepared_lm_head.ref;
    lm_params.prepared_store = prepared_lm_head.store.get();
    LMHeadStage lm_head(lm_params);

    ASSERT_EQ(lm_head.activationRowOffsetForLogits(), static_cast<int>(selected_rows.size()) - 1);
    ASSERT_TRUE(lm_head.execute(nullptr));

    for (size_t output_row = 0; output_row < selected_rows.size(); ++output_row)
    {
        const auto reference =
            computeReferenceLogits(*hidden, *weights, selected_rows[output_row], vocab_size, d_model);
        expectLogitsRowNear(*logits, static_cast<int>(output_row), vocab_size, reference);
    }
}

TEST(Test__HiddenStateRowSelectStage, MultiRowReplayUpdateKeepsDeclaredWorkspaceNameStable)
{
    HiddenStateRowsSelectStage::Params params;
    params.device_id = DeviceId::rocm(0);
    params.seq_len = 8;
    params.d_model = 32;
    params.selected_row_count = 3;
    params.selected_row_indices = {1, 2, 3};
    HiddenStateRowsSelectStage stage(params);

    const WorkspaceRequirements before = stage.getWorkspaceRequirements(8, 32, 0);
    ASSERT_EQ(before.buffers.size(), 1u);
    EXPECT_NE(before.buffers[0].name.find(HiddenStateRowsSelectStage::WS_SELECTED_ROWS_ARRAY), std::string::npos);
    EXPECT_GE(before.buffers[0].size_bytes, 3u * sizeof(int));

    ASSERT_TRUE(stage.setSelectedRowsForReplay({5, 0, 7}));
    EXPECT_EQ(stage.selectedRowsForTesting(), std::vector<int>({5, 0, 7}));
    const WorkspaceRequirements after = stage.getWorkspaceRequirements(8, 32, 0);
    ASSERT_EQ(after.buffers.size(), 1u);
    EXPECT_EQ(before.buffers[0].name, after.buffers[0].name);

    EXPECT_FALSE(stage.setSelectedRowsForReplay({1, 2}));
    EXPECT_EQ(stage.selectedRowsForTesting(), std::vector<int>({5, 0, 7}));
}

TEST(Test__HiddenStateRowSelectStage, ReplayMutatorsDoNotTouchGpuWorkspace)
{
    const std::string single_source =
        readSourceFile(LLAMINAR_HIDDEN_STATE_ROW_SELECT_STAGE_SOURCE);
    const std::string multi_source =
        readSourceFile(LLAMINAR_HIDDEN_STATE_ROWS_SELECT_STAGE_SOURCE);
    ASSERT_FALSE(single_source.empty());
    ASSERT_FALSE(multi_source.empty());

    const std::string single_update = extractMethodBody(
        single_source,
        "void HiddenStateRowSelectStage::updatePrefillReplayParams",
        "void HiddenStateRowSelectStage::setSelectedRowForReplay");
    const std::string single_setter = extractMethodBody(
        single_source,
        "void HiddenStateRowSelectStage::setSelectedRowForReplay",
        "bool HiddenStateRowSelectStage::prepareGraphLaunch");
    const std::string multi_setter = extractMethodBody(
        multi_source,
        "bool HiddenStateRowsSelectStage::setSelectedRowsForReplay",
        "bool HiddenStateRowsSelectStage::prepareGraphLaunch");

    ASSERT_FALSE(single_update.empty());
    ASSERT_FALSE(single_setter.empty());
    ASSERT_FALSE(multi_setter.empty());

    for (const auto *body : {&single_update, &single_setter, &multi_setter})
    {
        EXPECT_EQ(body->find("bound_workspace_"), std::string::npos)
            << "Replay setters must not dereference stale workspace bindings";
        EXPECT_EQ(body->find("uploadGpu"), std::string::npos)
            << "Replay setters must not upload GPU metadata before executor-owned workspace/stream binding";
        EXPECT_EQ(body->find("ensureGpuParamStateInitialized"), std::string::npos)
            << "Replay setters must not initialize GPU params outside executor-owned execution";
    }
}

TEST(Test__HiddenStateRowSelectStage, WorkspaceBoundRowMetadataDoesNotDeclareOrMutateProducerBuffer)
{
    HiddenStateRowsSelectStage::Params params;
    params.device_id = DeviceId::cuda(0);
    params.seq_len = 8;
    params.d_model = 32;
    params.selected_row_count = 3;
    params.selected_row_indices = {1, 2, 3};
    params.device_row_index_source =
        HiddenStateRowsSelectStage::DeviceRowIndexSource::WorkspaceBoundDeviceIndices;
    params.workspace_buffer_name = "mtp_spec_decode_verifier_rows";
    HiddenStateRowsSelectStage stage(params);

    EXPECT_TRUE(stage.getWorkspaceRequirements(8, 32, 0).buffers.empty())
        << "Workspace-bound metadata mode must let the producer declare the row-index buffer";
    EXPECT_FALSE(stage.setSelectedRowsForReplay({5, 0, 7}))
        << "Workspace-bound metadata mode must not silently update a stale stage-local row list";
    EXPECT_EQ(stage.selectedRowsForTesting(), std::vector<int>({1, 2, 3}));
}

TEST(Test__HiddenStateRowSelectStage, ExternalRowMetadataUsesOnlyTheExactProducerPointer)
{
    const int32_t producer_owned_rows[] = {1, 2, 3};
    HiddenStateRowsSelectStage::Params params;
    params.device_id = DeviceId::cuda(0);
    params.seq_len = 8;
    params.d_model = 32;
    params.selected_row_count = 3;
    params.selected_row_indices = {1, 2, 3};
    params.device_row_index_source =
        HiddenStateRowsSelectStage::DeviceRowIndexSource::ExternalDeviceIndices;
    params.external_device_row_indices = producer_owned_rows;
    HiddenStateRowsSelectStage stage(params);

    EXPECT_TRUE(stage.getWorkspaceRequirements(8, 32, 0).buffers.empty())
        << "An exact external producer pointer must never declare or discover a graph workspace buffer";
    EXPECT_FALSE(stage.setSelectedRowsForReplay({5, 0, 7}))
        << "External metadata mode must not silently adopt stage-owned host rows";
    EXPECT_EQ(stage.selectedRowsForTesting(), std::vector<int>({1, 2, 3}));
}

TEST(Test__HiddenStateRowSelectStage,
     ExternalCheckpointOutputRetainsArenaInputAuthority)
{
    HiddenStateRowSelectStage::Params params;
    params.device_id = DeviceId::rocm(0);
    params.seq_len = 3;
    params.d_model = 32;
    params.input_buffer_id = BufferId::NORMALIZED;
    params.selection_policy =
        HiddenStateRowSelectStage::SelectionPolicy::FixedDeviceRow;
    HiddenStateRowSelectStage stage(params);

    const StageBufferContract contract = stage.bufferContract();
    ASSERT_EQ(contract.inputs.size(), 1u);
    EXPECT_EQ(contract.inputs.front().id, BufferId::NORMALIZED);
    EXPECT_TRUE(contract.outputs.empty())
        << "An external diagnostic tensor must not masquerade as an arena output";
    EXPECT_EQ(stage.coherencePolicy(), CoherencePolicy::FULL)
        << "The executor must bind and cohere the graph-produced arena input";
}

TEST(Test__HiddenStateRowSelectStage,
     ShiftedPrefillTransactionDeclaresCompletePersistentArenaContract)
{
    HiddenStateRowsSelectStage::Params params;
    params.device_id = DeviceId::cuda(0);
    params.seq_len = 16;
    params.d_model = 32;
    params.selected_row_count = 16;
    params.input_buffer_id = BufferId::HIDDEN_STATE;
    params.output_buffer_id = BufferId::NORMALIZED;
    params.device_row_index_source =
        HiddenStateRowsSelectStage::DeviceRowIndexSource::
            ShiftedPrefillTransaction;
    params.terminal_hidden_archive_buffer_id =
        BufferId::PREFIX_TERMINAL_HIDDEN;
    HiddenStateRowsSelectStage stage(params);

    EXPECT_TRUE(stage.getWorkspaceRequirements(16, 32, 0).buffers.empty())
        << "Integrated shifted prefill derives all metadata from persistent device owners.";
    const StageBufferContract contract = stage.bufferContract();
    const auto has_binding = [](const auto &bindings, BufferId id)
    {
        return std::any_of(
            bindings.begin(),
            bindings.end(),
            [id](const BufferBinding &binding)
            {
                return binding.id == id;
            });
    };

    const auto reads = contract.allArenaReads();
    const auto writes = contract.allWrites();
    EXPECT_TRUE(has_binding(reads, BufferId::HIDDEN_STATE));
    EXPECT_TRUE(has_binding(reads, BufferId::REQUEST_TOKEN_IDS));
    EXPECT_TRUE(has_binding(reads, BufferId::REQUEST_POSITION_IDS));
    EXPECT_TRUE(has_binding(reads, BufferId::REQUEST_BATCH_GEOMETRY));
    EXPECT_TRUE(has_binding(reads, BufferId::PREFIX_TERMINAL_HIDDEN));
    EXPECT_TRUE(has_binding(writes, BufferId::PREFIX_TERMINAL_HIDDEN));
    EXPECT_TRUE(has_binding(writes, BufferId::NORMALIZED));
    EXPECT_TRUE(has_binding(
        writes,
        BufferId::MTP_SHIFTED_PREFILL_TOKEN_IDS));
    EXPECT_TRUE(has_binding(
        writes,
        BufferId::MTP_SHIFTED_PREFILL_POSITION_IDS));
    EXPECT_TRUE(has_binding(
        writes,
        BufferId::MTP_SHIFTED_PREFILL_APPEND_LENGTHS));
}

TEST(Test__HiddenStateRowSelectStage, FixedContiguousGpuRowsHaveNoHostMetadataLifecycle)
{
    HiddenStateRowsSelectStage::Params params;
    params.device_id = DeviceId::cuda(0);
    params.seq_len = 16;
    params.d_model = 32;
    params.selected_row_count = 4;
    params.selected_row_indices = {3, 4, 5, 6};
    params.device_row_index_source =
        HiddenStateRowsSelectStage::DeviceRowIndexSource::
            FixedContiguousRange;
    params.fixed_contiguous_row_start = 3;
    HiddenStateRowsSelectStage stage(params);

    EXPECT_TRUE(stage.getWorkspaceRequirements(16, 32, 0).buffers.empty())
        << "An immutable contiguous D2D source needs no device row-index workspace.";
    EXPECT_FALSE(stage.setSelectedRowsForReplay({7, 8, 9, 10}))
        << "Captured fixed-range geometry must not adopt a host replay plan.";
    EXPECT_EQ(stage.selectedRowsForTesting(),
              std::vector<int>({3, 4, 5, 6}));
    EXPECT_TRUE(stage.prepareGraphLaunch(
        /*ctx=*/nullptr,
        reinterpret_cast<void *>(static_cast<uintptr_t>(1))))
        << "Launch preparation must accept an explicit stream without allocating or uploading metadata.";
}

/** @test Original CPU stage preserves absent rows and copies only live columns under explicit strides. */
TEST(Test__HiddenStateRowSelectStage, PublicationSentinelStridesAndLegacyClampAreExact)
{
    for (int width : {11, 6, 5})
    {
        const int source_stride = width + 4;
        const int destination_stride = width + 7;
        auto input = makeHiddenStates(4, source_stride);
        FP32Tensor output({3, static_cast<size_t>(destination_stride)}, DeviceId::cpu());
        std::fill_n(output.mutable_data(), output.numel(), -777.0f);
        HiddenStateRowsSelectStage::Params params;
        params.device_id = DeviceId::cpu();
        params.input = input.get();
        params.output = &output;
        params.seq_len = 4;
        params.d_model = width;
        params.selected_row_count = 3;
        params.selected_row_indices = {-1, 0, 3};
        params.row_copy_policy = {
            NegativeRowSelectionPolicy::PreserveDestination, source_stride, destination_stride};
        HiddenStateRowsSelectStage stage(params);
        ASSERT_TRUE(stage.execute(nullptr));
        for (int row = 0; row < 3; ++row)
        {
            for (int column = 0; column < destination_stride; ++column)
            {
                const float expected = row == 0 || column >= width
                    ? -777.0f : input->data()[(row == 1 ? 0 : 3) * source_stride + column];
                EXPECT_EQ(std::memcmp(output.data() + row * destination_stride + column, &expected, 4), 0);
            }
        }
        const std::vector<float> preserved(output.data(), output.data() + output.numel());
        ASSERT_TRUE(stage.setSelectedRowsForReplay({-1, -1, -1}));
        ASSERT_TRUE(stage.execute(nullptr));
        EXPECT_EQ(std::memcmp(output.data(), preserved.data(), output.numel() * 4), 0);
        params.row_copy_policy.negative_rows = NegativeRowSelectionPolicy::ClampToFirst;
        params.selected_row_indices = {-1, 2, 99};
        HiddenStateRowsSelectStage legacy(params);
        ASSERT_TRUE(legacy.execute(nullptr));
        for (int row = 0; row < 3; ++row)
            for (int column = 0; column < width; ++column)
                EXPECT_EQ(output.data()[row * destination_stride + column],
                    input->data()[(row == 0 ? 0 : row == 1 ? 2 : 3) * source_stride + column]);
    }
}

/** @test PreserveDestination retains the exact original producer as an external capture input. */
TEST(Test__HiddenStateRowSelectStage, PreservedDestinationRetainsOriginalProducerFrontier)
{
    HiddenStateRowsSelectStage::Params params;
    params.device_id = DeviceId::cuda(0);
    params.seq_len = 4;
    params.d_model = 11;
    params.selected_row_count = 1;
    params.selected_row_indices = {-1};
    params.input_buffer_id = BufferId::ALL_POSITION_LOGITS;
    params.output_buffer_id = BufferId::PREFIX_TERMINAL_LOGITS;
    params.row_copy_policy.negative_rows = NegativeRowSelectionPolicy::PreserveDestination;
    HiddenStateRowsSelectStage preserve(params);
    const auto contract = preserve.bufferContract();
    ASSERT_EQ(contract.inouts.size(), 1u);
    EXPECT_EQ(contract.inouts.front().id, BufferId::PREFIX_TERMINAL_LOGITS);
    EXPECT_FALSE(contract.inouts.front().prepare_write_storage);
    EXPECT_TRUE(contract.outputs.empty());
    GraphArenaDependencyTracker frontier;
    const auto reads = frontier.observeStage(contract);
    ASSERT_EQ(reads.size(), 2u);
    EXPECT_TRUE(std::any_of(reads.begin(), reads.end(), [](const auto &binding) {
        return binding.id == BufferId::PREFIX_TERMINAL_LOGITS;
    }));
    params.row_copy_policy.negative_rows = NegativeRowSelectionPolicy::ClampToFirst;
    HiddenStateRowsSelectStage legacy(params);
    EXPECT_TRUE(legacy.bufferContract().inouts.empty());
    EXPECT_EQ(legacy.bufferContract().outputs.size(), 1u);
    EXPECT_NE(preserve.graphCaptureVariantSignature(), legacy.graphCaptureVariantSignature());
}

/** @test One canonical destination owns request zero, independently of later request rows. */
TEST(Test__HiddenStateRowSelectStage, CanonicalSingleRowPublishesOnlyRequestZero)
{
    constexpr int width = 11;
    constexpr int source_stride = 15;
    constexpr int destination_stride = 18;
    auto input = makeHiddenStates(8, source_stride);
    FP32Tensor output({1, destination_stride}, DeviceId::cpu());
    std::fill_n(output.mutable_data(), output.numel(), -811.0f);
    const std::array<int, 3> request_rows{2, 3, 1};
    HiddenStateRowsSelectStage::Params params;
    params.device_id = DeviceId::cpu();
    params.input = input.get();
    params.output = &output;
    params.seq_len = 8;
    params.d_model = width;
    params.selected_row_count = 1;
    // CPU owns its row list; only request zero belongs to this scalar output.
    params.selected_row_indices = {request_rows.front()};
    params.row_copy_policy = {
        NegativeRowSelectionPolicy::PreserveDestination, source_stride, destination_stride};
    HiddenStateRowsSelectStage stage(params);
    ASSERT_TRUE(stage.execute(nullptr));
    EXPECT_EQ(std::memcmp(output.data(), input->data() + 2 * source_stride, width * 4), 0);
    for (int column = width; column < destination_stride; ++column)
        EXPECT_EQ(output.data()[column], -811.0f);
    const std::vector<float> prior(output.data(), output.data() + output.numel());
    ASSERT_TRUE(stage.setSelectedRowsForReplay({-1}));
    ASSERT_TRUE(stage.execute(nullptr));
    EXPECT_EQ(std::memcmp(output.data(), prior.data(), output.numel() * 4), 0);
}
