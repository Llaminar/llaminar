/**
 * @file Test__DeviceSampler.cpp
 * @brief Unit tests for DeviceSampler extracted from RankOrchestrator
 *
 * Tests the CPU-only fallback paths and edge cases. GPU-side sampling
 * (argmax, topK) is tested via integration tests.
 */

#include <gtest/gtest.h>

#include "execution/local_execution/orchestrators/DeviceSampler.h"
#include "execution/local_execution/orchestrators/IInferenceRunner.h"
#include "kernels/common/SamplingMath.h"
#include "tensors/Tensors.h"
#include "utils/Sampler.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

using namespace llaminar2;

// =============================================================================
// Minimal IInferenceRunner mock for DeviceSampler tests
// =============================================================================

class DeviceSamplerMockRunner : public IInferenceRunner
{
public:
    explicit DeviceSamplerMockRunner(int vocab = 32000, bool has_logits_local = false)
        : vocab_(vocab), has_logits_local_(has_logits_local)
    {
        logits_.resize(static_cast<size_t>(vocab), 0.0f);
    }

    bool forward(const int *, int seq_len) override
    {
        position_ += seq_len;
        return true;
    }
    const float *logits() const override { return logits_.data(); }
    int vocab_size() const override { return vocab_; }
    void clear_cache() override { position_ = 0; }
    int get_position() const override { return position_; }
    ExecutionPath executionPath() const override { return ExecutionPath::GRAPH; }
    const char *architecture() const override { return "mock"; }

    // Batch stubs
    bool forward_batch(const std::vector<std::vector<int>> &) override { return false; }
    const float *getLogits(int) const override { return logits_.data(); }
    int batch_size() const override { return 1; }
    int padded_seq_len() const override { return 0; }
    const std::vector<int> &sequence_lengths() const override { return seq_lens_; }

    // Timeline/snapshot stubs
    void setSuppressTimeline(bool) override {}
    void setAccumulatePrefill(bool) override {}
    void flushStageTimeline() override {}
    void enableSnapshotCapture(const std::string &) override {}
    void disableSnapshotCapture() override {}
    void clearSnapshots() override {}
    std::vector<std::string> getSnapshotKeys() const override { return {}; }
    const float *getSnapshot(const std::string &, size_t &out_size) const override
    {
        out_size = 0;
        return nullptr;
    }
    SnapshotInfo getSnapshotWithShape(const std::string &) const override { return {}; }
    DeviceId primaryDeviceId() const override { return DeviceId::cpu(); }
    const GraphExecutorStats *executorStats() const override { return nullptr; }
    void resetExecutorStats() override {}

    // Override hasLogitsLocal for test control
    bool hasLogitsLocal() const override { return has_logits_local_; }

private:
    int vocab_;
    int position_ = 0;
    bool has_logits_local_;
    std::vector<float> logits_;
    std::vector<int> seq_lens_;
};

// =============================================================================
// Tests
// =============================================================================

class Test__DeviceSampler : public ::testing::Test
{
protected:
    std::vector<std::unique_ptr<IInferenceRunner>> makeSingleRunner()
    {
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        runners.push_back(std::make_unique<DeviceSamplerMockRunner>());
        return runners;
    }

    std::vector<std::unique_ptr<IInferenceRunner>> makeMultiRunner(int n, bool with_logits_local = false)
    {
        std::vector<std::unique_ptr<IInferenceRunner>> runners;
        for (int i = 0; i < n; ++i)
            runners.push_back(std::make_unique<DeviceSamplerMockRunner>(32000, with_logits_local));
        return runners;
    }
};

// =============================================================================
// 1. sampleGreedy edge cases
// =============================================================================

TEST_F(Test__DeviceSampler, SampleGreedy_EmptyRunners_ReturnsNeg1)
{
    std::vector<std::unique_ptr<IInferenceRunner>> empty;
    EXPECT_EQ(DeviceSampler::sampleGreedy(empty), -1);
}

TEST_F(Test__DeviceSampler, SampleGreedy_SingleRunner_ReturnsNeg1)
{
    // Single runner is not supported (caller uses host-side sampling)
    auto runners = makeSingleRunner();
    EXPECT_EQ(DeviceSampler::sampleGreedy(runners), -1);
}

TEST_F(Test__DeviceSampler, SampleGreedy_MultiRunnerNoLogitsLocal_ReturnsNeg1)
{
    // Multi-runner but no logits_local → unsupported
    auto runners = makeMultiRunner(2, false);
    EXPECT_EQ(DeviceSampler::sampleGreedy(runners), -1);
}

TEST_F(Test__DeviceSampler, SampleGreedy_MultiRunnerWithLogitsLocal_ReturnsNeg1_NoCPUBackend)
{
    // Multi-runner with logits_local but CPU device (no GPU backend) → -1
    auto runners = makeMultiRunner(2, true);
    // The implementation requires GPU pointers; CPU runners return null gpu_ptr
    EXPECT_EQ(DeviceSampler::sampleGreedy(runners), -1);
}

TEST_F(Test__DeviceSampler, SampleGreedyRowsFromLocalInfos_PreservesCrossShardTieBreak)
{
    auto shard0 = std::make_shared<FP32Tensor>(
        std::vector<size_t>{3, 2},
        DeviceId::cpu());
    auto shard1 = std::make_shared<FP32Tensor>(
        std::vector<size_t>{3, 3},
        DeviceId::cpu());

    const std::vector<float> shard0_data = {
        0.0f, 1.0f,
        4.0f, 10.0f,
        7.0f, 1.0f};
    const std::vector<float> shard1_data = {
        2.0f, 3.0f, 4.0f,
        10.0f, 3.0f, 2.0f,
        0.0f, 7.0f, 8.0f};
    std::memcpy(
        shard0->mutable_data(),
        shard0_data.data(),
        shard0_data.size() * sizeof(float));
    std::memcpy(
        shard1->mutable_data(),
        shard1_data.data(),
        shard1_data.size() * sizeof(float));

    std::vector<LogitsLocalInfo> infos;
    infos.push_back(LogitsLocalInfo{
        nullptr,
        std::nullopt,
        2,
        0,
        shard0.get(),
        nullptr,
        nullptr,
        nullptr,
        0});
    infos.push_back(LogitsLocalInfo{
        nullptr,
        std::nullopt,
        3,
        0,
        shard1.get(),
        nullptr,
        nullptr,
        nullptr,
        0});

    std::array<int32_t, 2> tokens = {-1, -1};
    ASSERT_TRUE(DeviceSampler::sampleGreedyRowsFromLocalInfos(
        infos,
        /*start_row=*/1,
        static_cast<int>(tokens.size()),
        tokens.data()));

    EXPECT_EQ(tokens[0], 1)
        << "row 1 ties at value 10 across shards, so the lower global token wins";
    EXPECT_EQ(tokens[1], 4)
        << "row 2 should pick shard 1 local column 2 with shard offset";
}

TEST_F(Test__DeviceSampler, SampleGreedyRowsFromLocalInfos_UsesExplicitVocabOffsets)
{
    auto high_offset_shard = std::make_shared<FP32Tensor>(
        std::vector<size_t>{2, 2},
        DeviceId::cpu());
    auto zero_offset_shard = std::make_shared<FP32Tensor>(
        std::vector<size_t>{2, 3},
        DeviceId::cpu());

    /*
     * The high-offset shard is intentionally listed first.  Production
     * LocalTP runners are not allowed to rely on participant vector order for
     * token ids; the graph's TP config owns the vocabulary range.
     */
    const std::vector<float> high_offset_data = {
        1.0f, 9.0f,
        10.0f, 2.0f};
    const std::vector<float> zero_offset_data = {
        0.0f, 10.0f, 3.0f,
        1.0f, 2.0f, 8.0f};
    std::memcpy(
        high_offset_shard->mutable_data(),
        high_offset_data.data(),
        high_offset_data.size() * sizeof(float));
    std::memcpy(
        zero_offset_shard->mutable_data(),
        zero_offset_data.data(),
        zero_offset_data.size() * sizeof(float));

    std::vector<LogitsLocalInfo> infos;
    infos.push_back(LogitsLocalInfo{
        nullptr,
        std::nullopt,
        2,
        5,
        high_offset_shard.get(),
        nullptr,
        nullptr,
        nullptr,
        0});
    infos.push_back(LogitsLocalInfo{
        nullptr,
        std::nullopt,
        3,
        0,
        zero_offset_shard.get(),
        nullptr,
        nullptr,
        nullptr,
        0});

    std::array<int32_t, 2> tokens = {-1, -1};
    ASSERT_TRUE(DeviceSampler::sampleGreedyRowsFromLocalInfos(
        infos,
        /*start_row=*/0,
        static_cast<int>(tokens.size()),
        tokens.data()));

    EXPECT_EQ(tokens[0], 1)
        << "row 0 should pick the zero-offset shard despite it being second";
    EXPECT_EQ(tokens[1], 5)
        << "row 1 should preserve the first shard's explicit vocab offset";
}

// =============================================================================
// 2. sample() edge cases
// =============================================================================

TEST_F(Test__DeviceSampler, Sample_Greedy_DelegatesToSampleGreedy)
{
    auto runners = makeSingleRunner();
    SamplingParams params;
    params.temperature = 0.0f; // is_greedy() should be true
    // Single runner → sampleGreedy returns -1
    EXPECT_EQ(DeviceSampler::sample(runners, params, 0.5f), -1);
}

TEST_F(Test__DeviceSampler, Sample_EmptyRunners_ReturnsNeg1)
{
    std::vector<std::unique_ptr<IInferenceRunner>> empty;
    SamplingParams params;
    params.temperature = 0.8f;
    params.top_k = 40;
    EXPECT_EQ(DeviceSampler::sample(empty, params, 0.5f), -1);
}

TEST_F(Test__DeviceSampler, Sample_SingleRunner_ReturnsNeg1)
{
    auto runners = makeSingleRunner();
    SamplingParams params;
    params.temperature = 0.8f;
    params.top_k = 40;
    EXPECT_EQ(DeviceSampler::sample(runners, params, 0.5f), -1);
}

TEST_F(Test__DeviceSampler, Sample_MultiRunnerNoLogitsLocal_ReturnsNeg1)
{
    auto runners = makeMultiRunner(2, false);
    SamplingParams params;
    params.temperature = 0.8f;
    params.top_k = 40;
    EXPECT_EQ(DeviceSampler::sample(runners, params, 0.5f), -1);
}

TEST_F(Test__DeviceSampler, Sample_DisabledOrOversizedTopK_ReturnsNeg1)
{
    auto runners = makeMultiRunner(2, true);
    SamplingParams params;
    params.temperature = 1.0f;
    params.top_p = 0.9f;

    params.top_k = 0;
    EXPECT_EQ(DeviceSampler::sample(runners, params, 0.5f), -1);

    params.top_k = -1;
    EXPECT_EQ(DeviceSampler::sample(runners, params, 0.5f), -1);

    params.top_k = sampling_math::kMaxTopK + 1;
    EXPECT_EQ(DeviceSampler::sample(runners, params, 0.5f), -1);
}

// =============================================================================
// 3. sampleFromLocalInfos() stochastic shard contract regressions
// =============================================================================

TEST_F(Test__DeviceSampler, SampleFromLocalInfos_DisabledTopKRejectedInsteadOfClampingTo40)
{
    // Witness: flat QFN 248,320-token row sharded across 4 participants at
    // top_p = 0.9 with top_k = 0 (disabled). Exact full-vocabulary nucleus
    // retains 223,488 tokens; clamping top_k <= 0 to 40 would silently truncate
    // the distribution at 37 tokens.
    constexpr size_t kQFNVocab = 248320;
    constexpr size_t kShards = 4;
    constexpr size_t kShardVocab = kQFNVocab / kShards;

    std::vector<std::shared_ptr<FP32Tensor>> shard_tensors;
    std::vector<LogitsLocalInfo> infos;
    shard_tensors.reserve(kShards);
    infos.reserve(kShards);
    for (size_t s = 0; s < kShards; ++s)
    {
        auto tensor = std::make_shared<FP32Tensor>(
            std::vector<size_t>{1, kShardVocab},
            DeviceId::cpu());
        std::fill_n(static_cast<float *>(tensor->mutable_data()), kShardVocab, 0.0f);
        infos.push_back(LogitsLocalInfo{
            nullptr,
            std::nullopt,
            kShardVocab,
            s * kShardVocab,
            tensor.get(),
            nullptr,
            nullptr,
            nullptr,
            0});
        shard_tensors.push_back(std::move(tensor));
    }

    SamplingParams params;
    params.temperature = 1.0f;
    params.top_p = 0.9f;

    params.top_k = 0;
    EXPECT_EQ(DeviceSampler::sampleFromLocalInfos(infos, params, 0.5f), -1)
        << "top_k=0 disables top-k and must not silently clamp to 40";

    params.top_k = -5;
    EXPECT_EQ(DeviceSampler::sampleFromLocalInfos(infos, params, 0.5f), -1)
        << "negative top_k disables top-k and must not silently clamp to 40";

    params.top_k = sampling_math::kMaxTopK + 1;
    EXPECT_EQ(DeviceSampler::sampleFromLocalInfos(infos, params, 0.5f), -1)
        << "top_k > kMaxTopK must be rejected rather than silently truncated to 256";

    // Confirm the full-vocabulary host reference retains > 220K tokens on this
    // flat QFN row (exact rational prefix is 223,488; FP32 cumulative sum in
    // Sampler crosses 0.9f around 222,923), whereas clamping top_k <= 0 to 40
    // silently truncates the FP32 prefix at 37 tokens.
    Sampler cpu_sampler;
    std::vector<float> flat_row(kQFNVocab, 0.0f);
    params.top_k = 0;
    const auto full_dist = cpu_sampler.compute_distribution(flat_row.data(), flat_row.size(), params);
    EXPECT_GT(full_dist.size(), 220000u);

    SamplingParams clamped40 = params;
    clamped40.top_k = 40;
    const auto clamped_dist = cpu_sampler.compute_distribution(flat_row.data(), flat_row.size(), clamped40);
    EXPECT_EQ(clamped_dist.size(), 37u);
}

TEST_F(Test__DeviceSampler, SampleFromLocalInfos_UsesExplicitVocabOffsets)
{
    // Witness: shard starting at explicit global ID 2 is listed before shard
    // starting at global ID 0. Local winner at index 0 of shard 0 must map to
    // global ID 2 (not cumulative-width ID 0).
    auto high_offset_shard = std::make_shared<FP32Tensor>(
        std::vector<size_t>{2, 2},
        DeviceId::cpu());
    auto zero_offset_shard = std::make_shared<FP32Tensor>(
        std::vector<size_t>{2, 2},
        DeviceId::cpu());

    const std::vector<float> high_offset_data = {
        10.0f, 1.0f,
        10.0f, 1.0f};
    const std::vector<float> zero_offset_data = {
        0.0f, 0.5f,
        10.0f, 2.0f};
    std::memcpy(
        high_offset_shard->mutable_data(),
        high_offset_data.data(),
        high_offset_data.size() * sizeof(float));
    std::memcpy(
        zero_offset_shard->mutable_data(),
        zero_offset_data.data(),
        zero_offset_data.size() * sizeof(float));

    std::vector<LogitsLocalInfo> infos;
    infos.push_back(LogitsLocalInfo{
        nullptr,
        std::nullopt,
        2,
        2,
        high_offset_shard.get(),
        nullptr,
        nullptr,
        nullptr,
        0});
    infos.push_back(LogitsLocalInfo{
        nullptr,
        std::nullopt,
        2,
        0,
        zero_offset_shard.get(),
        nullptr,
        nullptr,
        nullptr,
        0});

    // Non-greedy (top_p < 1.0f prevents is_greedy() short-circuit even at k=1).
    SamplingParams params;
    params.temperature = 1.0f;
    params.top_k = 2;
    params.top_p = 0.5f;

    EXPECT_EQ(DeviceSampler::sampleFromLocalInfos(infos, params, 0.0f, /*row=*/0), 2)
        << "row 0 local winner at index 0 of offset-2 shard must be global ID 2";

    // Row 1 ties at logit 10.0 across explicit offsets 2 and 0; lower global ID
    // (0) must win regardless of shard visitation order.
    params.top_k = 1;
    params.top_p = 0.5f;
    EXPECT_EQ(DeviceSampler::sampleFromLocalInfos(infos, params, 0.0f, /*row=*/1), 0)
        << "row 1 tie at 10.0 must pick lower global ID 0 under explicit offsets";
}

TEST_F(Test__DeviceSampler, SampleFromLocalInfos_ShortShardDoesNotLeakStaleTopKSlots)
{
    // Witness: k = 3 across shard 0 = [20, 19, 18, 17] (offset 0) followed by
    // short shard 1 = [0] (offset 4). Valid global token IDs are 0..4; leaking
    // stale slot 1 from shard 0 into shard 1 would synthesize (19, ID 5) in the
    // global top-3.
    auto wide_shard = std::make_shared<FP32Tensor>(
        std::vector<size_t>{1, 4},
        DeviceId::cpu());
    auto short_shard = std::make_shared<FP32Tensor>(
        std::vector<size_t>{1, 1},
        DeviceId::cpu());

    const std::vector<float> wide_data = {20.0f, 19.0f, 18.0f, 17.0f};
    const std::vector<float> short_data = {0.0f};
    std::memcpy(wide_shard->mutable_data(), wide_data.data(), wide_data.size() * sizeof(float));
    std::memcpy(short_shard->mutable_data(), short_data.data(), short_data.size() * sizeof(float));

    std::vector<LogitsLocalInfo> infos;
    infos.push_back(LogitsLocalInfo{
        nullptr,
        std::nullopt,
        4,
        0,
        wide_shard.get(),
        nullptr,
        nullptr,
        nullptr,
        0});
    infos.push_back(LogitsLocalInfo{
        nullptr,
        std::nullopt,
        1,
        4,
        short_shard.get(),
        nullptr,
        nullptr,
        nullptr,
        0});

    SamplingParams params;
    params.temperature = 1.0f;
    params.top_k = 3;
    params.top_p = 1.0f;

    const std::array<float, 6> thresholds = {0.0f, 0.25f, 0.5f, 0.75f, 0.95f, 0.99999f};
    for (float threshold : thresholds)
    {
        const int token = DeviceSampler::sampleFromLocalInfos(infos, params, threshold);
        EXPECT_GE(token, 0);
        EXPECT_LE(token, 2)
            << "global top-3 of {[20,19,18,17], [0]} is {0, 1, 2}; never stale ID 5";
    }

    // Replay with a backend selector that intentionally leaves slots [clamped_k, k)
    // untouched (and verifies DeviceSampler requests min(k, vocab_local) per shard).
    std::vector<int> requested_ks;
    auto clamping_backend_selector =
        [&requested_ks](const LogitsLocalInfo &info,
                        int /*row*/,
                        int shard_k,
                        float *out_values,
                        int *out_indices) -> bool
    {
        requested_ks.push_back(shard_k);
        const int n = static_cast<int>(info.vocab_local);
        const int clamped = std::min(shard_k, n);
        const float *row_data = info.tensor->fp32_data();
        for (int i = 0; i < clamped; ++i)
        {
            out_values[i] = row_data[i];
            out_indices[i] = i;
        }
        // Deliberately write stale-looking garbage past clamped_k if caller ever
        // passed shard_k > n or read past shard_k.
        for (int i = clamped; i < 3; ++i)
        {
            out_values[i] = 19.0f;
            out_indices[i] = i;
        }
        return true;
    };

    const int tail_token = DeviceSampler::sampleFromLocalInfosWithTopKSelector(
        infos, params, 0.99999f, /*row=*/0, clamping_backend_selector);
    ASSERT_EQ(requested_ks.size(), 2u);
    EXPECT_EQ(requested_ks[0], 3);
    EXPECT_EQ(requested_ks[1], 1)
        << "short shard must request min(top_k, vocab_local) == 1";
    EXPECT_EQ(tail_token, 2)
        << "third-ranked global candidate must be (18, ID 2), not stale (19, ID 5)";

    // Verify local_index >= vocab_local emitted by a faulty selector is ignored
    // rather than colliding into the next shard's token range.
    auto out_of_range_selector =
        [](const LogitsLocalInfo &info,
           int /*row*/,
           int shard_k,
           float *out_values,
           int *out_indices) -> bool
    {
        if (info.vocab_local == 1)
        {
            // Out-of-range local index 1 on a 1-element shard would become ID 5.
            out_values[0] = 100.0f;
            out_indices[0] = 1;
            return true;
        }
        const float *row_data = info.tensor->fp32_data();
        for (int i = 0; i < shard_k; ++i)
        {
            out_values[i] = row_data[i];
            out_indices[i] = i;
        }
        return true;
    };

    const int guarded_token = DeviceSampler::sampleFromLocalInfosWithTopKSelector(
        infos, params, 0.0f, /*row=*/0, out_of_range_selector);
    EXPECT_EQ(guarded_token, 0)
        << "out-of-range local index on short shard must be dropped, not promoted to ID 5";
}
