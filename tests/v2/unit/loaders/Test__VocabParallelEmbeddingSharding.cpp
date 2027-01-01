/**
 * @file Test__VocabParallelEmbeddingSharding.cpp
 * @brief Unit tests for vocabulary-parallel embedding sharding infrastructure
 *
 * Tests the non-GPU logic for Megatron-style column-parallel embedding sharding:
 * 1. WeightShardingConfig recognizes token_embd.weight as ColumnParallel + Vocab
 * 2. TensorParallelConfig produces correct vocab_start/vocab_count for each rank
 * 3. WeightSlicer computes correct slice boundaries for token_embd.weight
 * 4. Prepared native embedding handles retain exact vocabulary slice ownership
 * 5. PreparedEmbeddingWeights carries vocab_offset and total_vocab metadata
 * 6. Schema embedding stage has TPMode::RowParallel annotation
 * 7. Edge cases: odd vocab sizes, 3-way splits, proportional splits
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>

#include "config/TensorParallelConfig.h"
#include "execution/compute_stages/stages/EmbeddingStage.h"
#include "execution/local_execution/graph/GraphSchema.h"
#include "kernels/KernelFactory.h"
#include "kernels/cpu/ops/CPUEmbeddingKernelT.h"
#include "kernels/common/NativeEmbeddingLayout.h"
#include "kernels/common/PreparedEmbeddingWeights.h"
#include "loaders/PreparedWeightStore.h"
#include "loaders/WeightSlicer.h"
#include "models/qwen/Qwen2Schema.h"
#include "models/qwen35/Qwen35Schema.h"
#include "models/qwen4exp/Qwen4ExpSchema.h"
#include "models/deepseek4/DeepSeekV4Schema.h"
#include "models/nemochonk/NemoChonkSchema.h"
#include "tensors/Tensors.h"
#include "backends/ComputeBackend.h"
#include "backends/BackendManager.h"
#include "../../utils/TestTensorFactory.h"

using namespace llaminar2;
using namespace llaminar2::test;
using namespace llaminar::v2::kernels;

// ============================================================================
// Test Fixture
// ============================================================================

class Test__VocabParallelEmbeddingSharding : public ::testing::Test
{
protected:
    // Qwen3.5-4B model parameters (real-world test case)
    static constexpr int QWEN35_HEADS = 16;
    static constexpr int QWEN35_KV_HEADS = 4;
    static constexpr int QWEN35_D_FF = 9216;
    static constexpr int QWEN35_VOCAB = 248320;
    static constexpr int QWEN35_D_MODEL = 2560;
    static constexpr int QWEN35_HEAD_DIM = 160; // d_model / n_heads

    // Smaller params for fast unit tests
    static constexpr int TEST_HEADS = 16;
    static constexpr int TEST_KV_HEADS = 4;
    static constexpr int TEST_D_FF = 1024;
    static constexpr int TEST_VOCAB = 32000;
    static constexpr int TEST_D_MODEL = 64;
    static constexpr int TEST_HEAD_DIM = 4; // 64 / 16

    void SetUp() override
    {
        auto &dm = DeviceManager::instance();
        if (dm.devices().empty())
            dm.initialize(-1);

        if (!getCPUBackend())
            initCPUBackend(0);

        KernelFactory::clearCache();
    }

    void TearDown() override
    {
        KernelFactory::clearCache();
    }

    WeightBinding makeEmbeddingBinding(uint64_t binding_id, TensorBase *tensor,
                                       DeviceId device = DeviceId::cpu()) const
    {
        WeightBinding binding;
        binding.binding_id = binding_id;
        binding.identity.model_id = kModelId;
        binding.identity.logical_id = binding_id;
        binding.identity.instance_id = binding_id;
        binding.identity.canonical_name = "token_embd.weight";
        binding.identity.role = WeightRole::Embedding;
        binding.identity.derivation = WeightDerivationKind::ColumnSlice;
        binding.residency.home_device = device;
        binding.residency.resident_device = device;
        binding.tensor = tensor;
        return binding;
    }

    const PreparedEmbeddingHandle *prepareEmbeddingForTest(
        PreparedWeightStore &store,
        uint64_t binding_id,
        TensorBase *tensor,
        int d_model,
        size_t vocab_offset = 0,
        size_t total_vocab = 0) const
    {
        auto binding = makeEmbeddingBinding(binding_id, tensor);
        auto ref = store.prepareEmbedding(binding, d_model, vocab_offset, total_vocab);
        return store.embeddingHandle(ref);
    }

    ModelDimensions makeDimensions(int n_heads = TEST_HEADS, int n_kv = TEST_KV_HEADS,
                                   int hd = TEST_HEAD_DIM) const
    {
        return ModelDimensions{
            .n_heads = n_heads,
            .n_kv_heads = n_kv,
            .head_dim = hd};
    }

    static constexpr ModelContextId kModelId{7001};
};

// ============================================================================
// WeightShardingConfig — token_embd.weight Classification
// ============================================================================

TEST_F(Test__VocabParallelEmbeddingSharding, Qwen2Schema_EmbeddingIsColumnParallel)
{
    Qwen2SchemaFactory factory;
    auto config = factory.getWeightShardingConfig();

    auto mode = config.getMode("token_embd.weight");
    EXPECT_EQ(mode, WeightShardingMode::ColumnParallel)
        << "token_embd.weight should be ColumnParallel for vocab-parallel sharding";
}

TEST_F(Test__VocabParallelEmbeddingSharding, Qwen2Schema_EmbeddingDimensionIsVocab)
{
    Qwen2SchemaFactory factory;
    auto config = factory.getWeightShardingConfig();

    auto dim = config.getDimensionType("token_embd.weight");
    EXPECT_EQ(dim, WeightDimensionType::Vocab)
        << "token_embd.weight should use Vocab dimension for slicing";
}

TEST_F(Test__VocabParallelEmbeddingSharding, Qwen2Schema_EmbeddingModeAndDimension)
{
    Qwen2SchemaFactory factory;
    auto config = factory.getWeightShardingConfig();

    auto [mode, dim] = config.getModeAndDimension("token_embd.weight");
    EXPECT_EQ(mode, WeightShardingMode::ColumnParallel);
    EXPECT_EQ(dim, WeightDimensionType::Vocab);
}

TEST_F(Test__VocabParallelEmbeddingSharding, Qwen4ExpSchema_EmbeddingIsColumnParallel)
{
    Qwen4ExpSchemaFactory factory;
    auto config = factory.getWeightShardingConfig();

    auto [mode, dim] = config.getModeAndDimension("token_embd.weight");
    EXPECT_EQ(mode, WeightShardingMode::ColumnParallel);
    EXPECT_EQ(dim, WeightDimensionType::Vocab);
}

TEST_F(Test__VocabParallelEmbeddingSharding, DeepSeekV4Schema_EmbeddingIsColumnParallel)
{
    DeepSeekV4SchemaFactory factory;
    auto config = factory.getWeightShardingConfig();

    auto [mode, dim] = config.getModeAndDimension("token_embd.weight");
    EXPECT_EQ(mode, WeightShardingMode::ColumnParallel);
    EXPECT_EQ(dim, WeightDimensionType::Vocab);
}

TEST_F(Test__VocabParallelEmbeddingSharding, NemoChonkSchema_EmbeddingIsColumnParallel)
{
    NemoChonkSchemaFactory factory;
    auto config = factory.getWeightShardingConfig();

    auto [mode, dim] = config.getModeAndDimension("token_embd.weight");
    EXPECT_EQ(mode, WeightShardingMode::ColumnParallel);
    EXPECT_EQ(dim, WeightDimensionType::Vocab);
}

TEST_F(Test__VocabParallelEmbeddingSharding, Qwen35Schema_EmbeddingIsColumnParallel)
{
    Qwen35SchemaFactory factory;
    auto config = factory.getWeightShardingConfig();

    auto [mode, dim] = config.getModeAndDimension("token_embd.weight");
    EXPECT_EQ(mode, WeightShardingMode::ColumnParallel);
    EXPECT_EQ(dim, WeightDimensionType::Vocab);
}

TEST_F(Test__VocabParallelEmbeddingSharding, AllSchemas_LMHeadMatchesEmbedding)
{
    // Both token_embd.weight and output.weight should use Vocab dimension across active megakernel schemas
    for (const auto &schema_name : {"qwen4exp", "deepseek4", "nemochonk", "qwen2", "qwen35"})
    {
        WeightShardingConfig config;
        if (std::string(schema_name) == "qwen4exp")
        {
            Qwen4ExpSchemaFactory f;
            config = f.getWeightShardingConfig();
        }
        else if (std::string(schema_name) == "deepseek4")
        {
            DeepSeekV4SchemaFactory f;
            config = f.getWeightShardingConfig();
        }
        else if (std::string(schema_name) == "nemochonk")
        {
            NemoChonkSchemaFactory f;
            config = f.getWeightShardingConfig();
        }
        else if (std::string(schema_name) == "qwen2")
        {
            Qwen2SchemaFactory f;
            config = f.getWeightShardingConfig();
        }
        else
        {
            Qwen35SchemaFactory f;
            config = f.getWeightShardingConfig();
        }

        auto [emb_mode, emb_dim] = config.getModeAndDimension("token_embd.weight");
        auto [lm_mode, lm_dim] = config.getModeAndDimension("output.weight");

        EXPECT_EQ(emb_dim, WeightDimensionType::Vocab)
            << schema_name << ": token_embd.weight should use Vocab dimension";
        EXPECT_EQ(lm_dim, WeightDimensionType::Vocab)
            << schema_name << ": output.weight should use Vocab dimension";
        EXPECT_EQ(emb_mode, WeightShardingMode::ColumnParallel)
            << schema_name << ": token_embd.weight should be ColumnParallel";
        EXPECT_EQ(lm_mode, WeightShardingMode::ColumnParallel)
            << schema_name << ": output.weight should be ColumnParallel";
    }
}

// ============================================================================
// Schema Embedding Stage — TPMode Annotation
// ============================================================================

TEST_F(Test__VocabParallelEmbeddingSharding, Qwen2Schema_EmbeddingStageHasRowParallel)
{
    Qwen2SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    EXPECT_EQ(schema.embedding.tp_mode, TPMode::RowParallel)
        << "Embedding stage needs RowParallel annotation for allreduce after lookup";
}

TEST_F(Test__VocabParallelEmbeddingSharding, Qwen35Schema_EmbeddingStageHasRowParallel)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    EXPECT_EQ(schema.embedding.tp_mode, TPMode::RowParallel)
        << "Embedding stage needs RowParallel annotation for allreduce after lookup";
}

TEST_F(Test__VocabParallelEmbeddingSharding, Qwen4ExpSchema_EmbeddingStageHasRowParallel)
{
    Qwen4ExpSchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    EXPECT_EQ(schema.embedding.tp_mode, TPMode::RowParallel)
        << "Embedding stage needs RowParallel annotation for allreduce after lookup";
}

TEST_F(Test__VocabParallelEmbeddingSharding, DeepSeekV4Schema_EmbeddingStageHasRowParallel)
{
    DeepSeekV4SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    EXPECT_EQ(schema.embedding.tp_mode, TPMode::RowParallel)
        << "Embedding stage needs RowParallel annotation for allreduce after lookup";
}

TEST_F(Test__VocabParallelEmbeddingSharding, NemoChonkSchema_EmbeddingStageHasRowParallel)
{
    NemoChonkSchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    EXPECT_EQ(schema.embedding.tp_mode, TPMode::RowParallel)
        << "Embedding stage needs RowParallel annotation for allreduce after lookup";
}

// ============================================================================
// TensorParallelConfig — Vocab Split Arithmetic
// ============================================================================

TEST_F(Test__VocabParallelEmbeddingSharding, EqualSplit_2Way_VocabRanges)
{
    auto config = TensorParallelConfig::equalSplit(
        2, TEST_HEADS, TEST_KV_HEADS, TEST_D_FF, TEST_VOCAB);

    const auto &r0 = config.forRank(0);
    const auto &r1 = config.forRank(1);

    // Each device gets half the vocab
    EXPECT_EQ(r0.vocab_start, 0);
    EXPECT_EQ(r0.vocab_count, TEST_VOCAB / 2);
    EXPECT_EQ(r1.vocab_start, TEST_VOCAB / 2);
    EXPECT_EQ(r1.vocab_count, TEST_VOCAB / 2);

    // Ranges are contiguous
    EXPECT_EQ(r0.vocabEnd(), r1.vocab_start);

    // Total covers full vocab
    EXPECT_EQ(r0.vocab_count + r1.vocab_count, TEST_VOCAB);
    EXPECT_EQ(config.totalVocab(), TEST_VOCAB);
}

TEST_F(Test__VocabParallelEmbeddingSharding, EqualSplit_3Way_VocabCoverage)
{
    // 32000 / 3 = 10666.67, so remainder must be distributed
    auto config = TensorParallelConfig::equalSplit(
        3, TEST_HEADS, TEST_KV_HEADS, TEST_D_FF, TEST_VOCAB);

    const auto &r0 = config.forRank(0);
    const auto &r1 = config.forRank(1);
    const auto &r2 = config.forRank(2);

    // Total coverage
    int total = r0.vocab_count + r1.vocab_count + r2.vocab_count;
    EXPECT_EQ(total, TEST_VOCAB);

    // Contiguous ranges
    EXPECT_EQ(r0.vocab_start, 0);
    EXPECT_EQ(r1.vocab_start, r0.vocabEnd());
    EXPECT_EQ(r2.vocab_start, r1.vocabEnd());

    // Each rank has at least floor(32000/3) = 10666
    EXPECT_GE(r0.vocab_count, TEST_VOCAB / 3);
    EXPECT_GE(r1.vocab_count, TEST_VOCAB / 3);
    EXPECT_GE(r2.vocab_count, TEST_VOCAB / 3);
}

TEST_F(Test__VocabParallelEmbeddingSharding, EqualSplit_RealVocab248320_2Way)
{
    // 248320 / 2 = 124160 each (exact division)
    auto config = TensorParallelConfig::equalSplit(
        2, QWEN35_HEADS, QWEN35_KV_HEADS, QWEN35_D_FF, QWEN35_VOCAB);

    const auto &r0 = config.forRank(0);
    const auto &r1 = config.forRank(1);

    EXPECT_EQ(r0.vocab_start, 0);
    EXPECT_EQ(r0.vocab_count, 124160);
    EXPECT_EQ(r1.vocab_start, 124160);
    EXPECT_EQ(r1.vocab_count, 124160);
    EXPECT_EQ(config.totalVocab(), QWEN35_VOCAB);
}

TEST_F(Test__VocabParallelEmbeddingSharding, ProportionalSplit_VocabFollsFraction)
{
    std::vector<DeviceId> devices = {DeviceId::cuda(0), DeviceId::rocm(0)};
    std::vector<float> fractions = {0.73f, 0.27f};

    auto config = TensorParallelConfig::proportionalSplit(
        devices, fractions, TEST_HEADS, TEST_KV_HEADS, TEST_D_FF, TEST_VOCAB);

    const auto &cuda = config.forDevice(DeviceId::cuda(0));
    const auto &rocm = config.forDevice(DeviceId::rocm(0));

    // Total coverage
    EXPECT_EQ(cuda.vocab_count + rocm.vocab_count, TEST_VOCAB);
    EXPECT_EQ(config.totalVocab(), TEST_VOCAB);

    // CUDA should have majority
    EXPECT_GT(cuda.vocab_count, rocm.vocab_count);

    // Contiguous ranges
    EXPECT_EQ(cuda.vocab_start, 0);
    EXPECT_EQ(rocm.vocab_start, cuda.vocabEnd());
}

TEST_F(Test__VocabParallelEmbeddingSharding, SingleDevice_FullVocab)
{
    auto config = TensorParallelConfig::singleDevice(
        DeviceId::cuda(0), TEST_HEADS, TEST_KV_HEADS, TEST_D_FF, TEST_VOCAB);

    const auto &r0 = config.forRank(0);
    EXPECT_EQ(r0.vocab_start, 0);
    EXPECT_EQ(r0.vocab_count, TEST_VOCAB);
    EXPECT_EQ(config.totalVocab(), TEST_VOCAB);
}

TEST_F(Test__VocabParallelEmbeddingSharding, EqualSplit_DuplicateCPUDevices_PreservesRankVocabOffsets)
{
    auto config = TensorParallelConfig::equalSplit(
        2, TEST_HEADS, TEST_KV_HEADS, TEST_D_FF, TEST_VOCAB,
        std::vector<DeviceId>{DeviceId::cpu(), DeviceId::cpu()});

    const auto &r0 = config.forRank(0);
    const auto &r1 = config.forRank(1);

    EXPECT_EQ(r0.device, DeviceId::cpu());
    EXPECT_EQ(r1.device, DeviceId::cpu());
    EXPECT_EQ(r0.vocab_start, 0);
    EXPECT_EQ(r1.vocab_start, r0.vocabEnd());
    EXPECT_EQ(r0.vocab_count + r1.vocab_count, TEST_VOCAB);
}

TEST_F(Test__VocabParallelEmbeddingSharding, CPUEmbeddingKernel_ZeroesTokensOutsideLocalShard)
{
    constexpr int kLocalVocab = 4;
    constexpr int kDModel = 3;
    constexpr int kVocabOffset = 4;
    const int token_ids[] = {5, 1, 7};

    FP32Tensor embed_table({kLocalVocab, kDModel});
    for (int row = 0; row < kLocalVocab; ++row)
    {
        for (int col = 0; col < kDModel; ++col)
        {
            embed_table.mutable_data()[row * kDModel + col] = 10.0f * row + static_cast<float>(col + 1);
        }
    }

    FP32Tensor output({3, kDModel});
    std::fill(output.mutable_data(), output.mutable_data() + output.numel(), -1.0f);

    CPUEmbeddingKernelT<FP32Tensor> kernel;
    kernel.setVocabRange(kVocabOffset, kLocalVocab);

    ASSERT_TRUE(kernel.apply_tensor(&embed_table, token_ids, 3, kDModel, &output));

    const float *out = output.data();
    EXPECT_FLOAT_EQ(out[0], 11.0f);
    EXPECT_FLOAT_EQ(out[1], 12.0f);
    EXPECT_FLOAT_EQ(out[2], 13.0f);

    EXPECT_FLOAT_EQ(out[3], 0.0f);
    EXPECT_FLOAT_EQ(out[4], 0.0f);
    EXPECT_FLOAT_EQ(out[5], 0.0f);

    EXPECT_FLOAT_EQ(out[6], 31.0f);
    EXPECT_FLOAT_EQ(out[7], 32.0f);
    EXPECT_FLOAT_EQ(out[8], 33.0f);
}

TEST_F(Test__VocabParallelEmbeddingSharding, EmbeddingStage_AllowsZeroOutputForLocalTPVocabShard)
{
    FP32Tensor local_embed_table({TEST_VOCAB / 2, TEST_D_MODEL});
    FP32Tensor output({1, TEST_D_MODEL});
    const int token_id = 7;

    EmbeddingStage::Params params{};
    params.embed_table = &local_embed_table;
    params.token_ids = &token_id;
    params.output = &output;
    params.num_tokens = 1;
    params.d_model = TEST_D_MODEL;
    params.vocab_size = TEST_VOCAB;
    params.vocab_offset = TEST_VOCAB / 2;
    params.local_vocab_size = TEST_VOCAB / 2;
    params.device_id = DeviceId::rocm(1);

    EmbeddingStage stage(params);

    EXPECT_TRUE(stage.allowsZeroOutput())
        << "LocalTP vocab shards must permit zero rows for tokens owned by another participant";
}

TEST_F(Test__VocabParallelEmbeddingSharding, EmbeddingStage_DoesNotAllowZeroOutputForFullVocabSingleDevice)
{
    FP32Tensor full_embed_table({TEST_VOCAB, TEST_D_MODEL});
    FP32Tensor output({1, TEST_D_MODEL});
    const int token_id = 7;

    EmbeddingStage::Params params{};
    params.embed_table = &full_embed_table;
    params.token_ids = &token_id;
    params.output = &output;
    params.num_tokens = 1;
    params.d_model = TEST_D_MODEL;
    params.vocab_size = TEST_VOCAB;
    params.vocab_offset = 0;
    params.local_vocab_size = TEST_VOCAB;
    params.device_id = DeviceId::cpu();

    EmbeddingStage stage(params);

    EXPECT_FALSE(stage.allowsZeroOutput())
        << "A full-vocab single-device embedding should still fail on accidental all-zero output";
}

// ============================================================================
// WeightSlicer — computeSliceForAssignment for token_embd.weight
// ============================================================================

TEST_F(Test__VocabParallelEmbeddingSharding, Slicer_TokenEmbdSlice_2Way)
{
    auto tp = std::make_shared<TensorParallelConfig>(
        TensorParallelConfig::equalSplit(2, TEST_HEADS, TEST_KV_HEADS, TEST_D_FF, TEST_VOCAB));

    Qwen2SchemaFactory factory;
    WeightSlicer slicer(makeDimensions(), factory.getWeightShardingConfig(), tp);

    // Rank 0: first half
    auto s0 = slicer.computeSliceForAssignment("token_embd.weight", TEST_VOCAB, tp->forRank(0));
    EXPECT_EQ(s0.start, 0u);
    EXPECT_EQ(s0.count, static_cast<size_t>(TEST_VOCAB / 2));

    // Rank 1: second half
    auto s1 = slicer.computeSliceForAssignment("token_embd.weight", TEST_VOCAB, tp->forRank(1));
    EXPECT_EQ(s1.start, static_cast<size_t>(TEST_VOCAB / 2));
    EXPECT_EQ(s1.count, static_cast<size_t>(TEST_VOCAB / 2));

    // Full coverage
    EXPECT_EQ(s0.count + s1.count, static_cast<size_t>(TEST_VOCAB));
}

TEST_F(Test__VocabParallelEmbeddingSharding, Slicer_TokenEmbdSlice_MatchesOutputWeight)
{
    auto tp = std::make_shared<TensorParallelConfig>(
        TensorParallelConfig::equalSplit(2, TEST_HEADS, TEST_KV_HEADS, TEST_D_FF, TEST_VOCAB));

    Qwen2SchemaFactory factory;
    WeightSlicer slicer(makeDimensions(), factory.getWeightShardingConfig(), tp);

    // Both token_embd.weight and output.weight use Vocab dimension
    auto emb = slicer.computeSliceForAssignment("token_embd.weight", TEST_VOCAB, tp->forRank(0));
    auto lm = slicer.computeSliceForAssignment("output.weight", TEST_VOCAB, tp->forRank(0));

    // Same vocab dimension → same slice
    EXPECT_EQ(emb.start, lm.start);
    EXPECT_EQ(emb.count, lm.count);
}

TEST_F(Test__VocabParallelEmbeddingSharding, Slicer_TokenEmbdSlice_Qwen35Schema)
{
    auto tp = std::make_shared<TensorParallelConfig>(
        TensorParallelConfig::equalSplit(2, QWEN35_HEADS, QWEN35_KV_HEADS, QWEN35_D_FF, QWEN35_VOCAB));

    Qwen35SchemaFactory factory;

    ModelDimensions dims{
        .n_heads = QWEN35_HEADS,
        .n_kv_heads = QWEN35_KV_HEADS,
        .head_dim = QWEN35_HEAD_DIM};

    WeightSlicer slicer(dims, factory.getWeightShardingConfig(), tp);

    auto s0 = slicer.computeSliceForAssignment("token_embd.weight", QWEN35_VOCAB, tp->forRank(0));
    auto s1 = slicer.computeSliceForAssignment("token_embd.weight", QWEN35_VOCAB, tp->forRank(1));

    EXPECT_EQ(s0.start, 0u);
    EXPECT_EQ(s0.count, 124160u);
    EXPECT_EQ(s1.start, 124160u);
    EXPECT_EQ(s1.count, 124160u);
}

// Source-native allocation/lookup coverage now lives in the focused native
// preservation regressions. The retired EmbedQ8 converter has no second API.

// ============================================================================
// PreparedEmbeddingWeights — Vocab Offset & Total Vocab Metadata
// ============================================================================

TEST_F(Test__VocabParallelEmbeddingSharding, PreparedWeights_UnshardedDefaults)
{
    constexpr size_t kVocab = 128;
    constexpr int kDModel = 64;

    PreparedWeightStore store(kModelId);
    auto tensor = TestTensorFactory::createQ8_0Random({kVocab, static_cast<size_t>(kDModel)});
    auto *handle = prepareEmbeddingForTest(store, 1, tensor.get(), kDModel);

    ASSERT_NE(handle, nullptr);
    ASSERT_NE(handle->weights, nullptr);

    // Default (unsharded): vocab_offset=0, total_vocab matches vocab_size
    EXPECT_EQ(handle->weights->vocab_offset, 0u);
    // total_vocab should equal vocab_size when unsharded
    EXPECT_EQ(handle->weights->total_vocab, handle->weights->vocab_size);
}

TEST_F(Test__VocabParallelEmbeddingSharding, PreparedWeights_ShardedMetadata)
{
    constexpr size_t kLocalVocab = 64; // Each shard holds 64 rows
    constexpr int kDModel = 64;
    constexpr size_t kVocabOffset = 64;
    constexpr size_t kTotalVocab = 128;

    PreparedWeightStore store(kModelId);
    auto tensor = TestTensorFactory::createQ8_0Random({kLocalVocab, static_cast<size_t>(kDModel)});
    auto *handle = prepareEmbeddingForTest(store, 1, tensor.get(), kDModel, kVocabOffset, kTotalVocab);

    ASSERT_NE(handle, nullptr);
    ASSERT_NE(handle->weights, nullptr);

    EXPECT_EQ(handle->weights->vocab_offset, kVocabOffset);
    EXPECT_EQ(handle->weights->total_vocab, kTotalVocab);
    EXPECT_EQ(handle->weights->vocab_size, kLocalVocab);
}

TEST_F(Test__VocabParallelEmbeddingSharding, PreparedWeights_TwoShards_ComplementaryRanges)
{
    constexpr size_t kTotalVocab = 128;
    constexpr size_t kLocalVocab = 64;
    constexpr int kDModel = 64;

    PreparedWeightStore store(kModelId);
    auto tensor0 = TestTensorFactory::createQ8_0Random({kLocalVocab, static_cast<size_t>(kDModel)}, 42);
    auto tensor1 = TestTensorFactory::createQ8_0Random({kLocalVocab, static_cast<size_t>(kDModel)}, 99);

    auto *handle0 = prepareEmbeddingForTest(store, 1, tensor0.get(), kDModel, 0, kTotalVocab);
    auto *handle1 = prepareEmbeddingForTest(store, 2, tensor1.get(), kDModel, kLocalVocab, kTotalVocab);

    ASSERT_NE(handle0, nullptr);
    ASSERT_NE(handle1, nullptr);

    // Shard 0: [0, 64)
    EXPECT_EQ(handle0->weights->vocab_offset, 0u);
    EXPECT_EQ(handle0->weights->vocab_size, kLocalVocab);
    EXPECT_EQ(handle0->weights->total_vocab, kTotalVocab);

    // Shard 1: [64, 128)
    EXPECT_EQ(handle1->weights->vocab_offset, kLocalVocab);
    EXPECT_EQ(handle1->weights->vocab_size, kLocalVocab);
    EXPECT_EQ(handle1->weights->total_vocab, kTotalVocab);

    // Ranges are complementary
    EXPECT_EQ(handle0->weights->vocab_offset + handle0->weights->vocab_size,
              handle1->weights->vocab_offset);
    EXPECT_EQ(handle0->weights->vocab_size + handle1->weights->vocab_size,
              kTotalVocab);
}

// ============================================================================
// PreparedEmbeddingWeights — Move Semantics
// ============================================================================

TEST_F(Test__VocabParallelEmbeddingSharding, PreparedWeights_MovePreservesShardingMetadata)
{
    PreparedEmbeddingWeights w;
    w.vocab_size = 64;
    w.vocab_offset = 128;
    w.total_vocab = 256;
    w.d_model = 2560;
    w.layout = NativeEmbeddingLayout::forSource(TensorType::Q8_0, w.vocab_size, w.d_model);

    PreparedEmbeddingWeights moved(std::move(w));

    EXPECT_EQ(moved.vocab_size, 64u);
    EXPECT_EQ(moved.vocab_offset, 128u);
    EXPECT_EQ(moved.total_vocab, 256u);
    EXPECT_EQ(moved.d_model, 2560);
    EXPECT_EQ(moved.layout.blocks_per_row, 80u);
}

// ============================================================================
// WeightShardingConfig — Unmatched Weights Default to Replicate
// ============================================================================

TEST_F(Test__VocabParallelEmbeddingSharding, ShardingConfig_NormsStillReplicate)
{
    Qwen2SchemaFactory factory;
    auto config = factory.getWeightShardingConfig();

    // Norms should still be Replicate (not affected by embedding change)
    EXPECT_EQ(config.getMode("blk.0.attn_norm.weight"), WeightShardingMode::Replicate);
    EXPECT_EQ(config.getMode("blk.0.ffn_norm.weight"), WeightShardingMode::Replicate);
    EXPECT_EQ(config.getMode("output_norm.weight"), WeightShardingMode::Replicate);
}

TEST_F(Test__VocabParallelEmbeddingSharding, ShardingConfig_AttentionUnchanged)
{
    Qwen2SchemaFactory factory;
    auto config = factory.getWeightShardingConfig();

    // Attention weights should be unaffected
    auto [q_mode, q_dim] = config.getModeAndDimension("blk.0.attn_q.weight");
    EXPECT_EQ(q_mode, WeightShardingMode::ColumnParallel);
    EXPECT_EQ(q_dim, WeightDimensionType::Heads);

    auto [wo_mode, wo_dim] = config.getModeAndDimension("blk.0.attn_output.weight");
    EXPECT_EQ(wo_mode, WeightShardingMode::InputParallel);
    EXPECT_EQ(wo_dim, WeightDimensionType::Heads);
}

// ============================================================================
// Edge Cases — Odd Vocab Sizes
// ============================================================================

TEST_F(Test__VocabParallelEmbeddingSharding, EqualSplit_OddVocab_NoCoverage)
{
    // 32001 / 2 = 16000 + 16001 (one rank gets the extra)
    constexpr int ODD_VOCAB = 32001;
    auto config = TensorParallelConfig::equalSplit(
        2, TEST_HEADS, TEST_KV_HEADS, TEST_D_FF, ODD_VOCAB);

    const auto &r0 = config.forRank(0);
    const auto &r1 = config.forRank(1);

    EXPECT_EQ(r0.vocab_count + r1.vocab_count, ODD_VOCAB);
    EXPECT_EQ(r0.vocabEnd(), r1.vocab_start) << "No gap between vocab ranges";
    EXPECT_LE(std::abs(r0.vocab_count - r1.vocab_count), 1)
        << "Imbalance should be at most 1";
}

TEST_F(Test__VocabParallelEmbeddingSharding, EqualSplit_PrimeVocab_3Way)
{
    constexpr int PRIME_VOCAB = 32003; // Prime number
    auto config = TensorParallelConfig::equalSplit(
        3, TEST_HEADS, TEST_KV_HEADS, TEST_D_FF, PRIME_VOCAB);

    int total = 0;
    for (int i = 0; i < 3; ++i)
    {
        const auto &r = config.forRank(i);
        total += r.vocab_count;
        if (i > 0)
        {
            EXPECT_EQ(config.forRank(i - 1).vocabEnd(), r.vocab_start)
                << "Gap between rank " << (i - 1) << " and " << i;
        }
    }
    EXPECT_EQ(total, PRIME_VOCAB);
}

// ============================================================================
// Slicer — Qwen4ExpSchema (inherits Qwen-family sharding behavior)
// ============================================================================

TEST_F(Test__VocabParallelEmbeddingSharding, Slicer_TokenEmbdSlice_Qwen4ExpSchema)
{
    auto tp = std::make_shared<TensorParallelConfig>(
        TensorParallelConfig::equalSplit(2, TEST_HEADS, TEST_KV_HEADS, TEST_D_FF, TEST_VOCAB));

    Qwen4ExpSchemaFactory factory;
    WeightSlicer slicer(makeDimensions(), factory.getWeightShardingConfig(), tp);

    auto s0 = slicer.computeSliceForAssignment("token_embd.weight", TEST_VOCAB, tp->forRank(0));
    auto s1 = slicer.computeSliceForAssignment("token_embd.weight", TEST_VOCAB, tp->forRank(1));

    EXPECT_EQ(s0.start, 0u);
    EXPECT_EQ(s0.count, static_cast<size_t>(TEST_VOCAB / 2));
    EXPECT_EQ(s1.start, static_cast<size_t>(TEST_VOCAB / 2));
    EXPECT_EQ(s1.count, static_cast<size_t>(TEST_VOCAB / 2));
}

// ============================================================================
// Multi-Degree Sharding — TP=2,4,8,16 Vocab Split & Slicer Verification
// ============================================================================

// Parameters for multi-degree tests: need enough heads/KV-heads for 16-way.
// 32 Q heads / 16 KV heads allows clean division up to TP=16.
static constexpr int MD_HEADS = 32;
static constexpr int MD_KV_HEADS = 16;
static constexpr int MD_D_FF = 2048;
static constexpr int MD_HEAD_DIM = 8;

// ---- TP=2 ----

TEST_F(Test__VocabParallelEmbeddingSharding, MultiDegree_TP2_VocabSplit)
{
    constexpr int N = 2;
    auto config = TensorParallelConfig::equalSplit(
        N, MD_HEADS, MD_KV_HEADS, MD_D_FF, TEST_VOCAB);

    EXPECT_EQ(config.totalVocab(), TEST_VOCAB);

    int running_start = 0;
    for (int r = 0; r < N; ++r)
    {
        const auto &a = config.forRank(r);
        EXPECT_EQ(a.vocab_start, running_start)
            << "Rank " << r << " vocab_start mismatch";
        EXPECT_EQ(a.vocab_count, TEST_VOCAB / N)
            << "Rank " << r << " vocab_count mismatch (expected " << TEST_VOCAB / N << ")";
        running_start += a.vocab_count;
    }
    EXPECT_EQ(running_start, TEST_VOCAB) << "Vocab ranges did not cover full vocab";
}

TEST_F(Test__VocabParallelEmbeddingSharding, MultiDegree_TP2_SlicerBoundaries)
{
    constexpr int N = 2;
    auto tp = std::make_shared<TensorParallelConfig>(
        TensorParallelConfig::equalSplit(N, MD_HEADS, MD_KV_HEADS, MD_D_FF, TEST_VOCAB));

    Qwen2SchemaFactory factory;
    ModelDimensions dims{.n_heads = MD_HEADS, .n_kv_heads = MD_KV_HEADS, .head_dim = MD_HEAD_DIM};
    WeightSlicer slicer(dims, factory.getWeightShardingConfig(), tp);

    size_t running = 0;
    for (int r = 0; r < N; ++r)
    {
        auto s = slicer.computeSliceForAssignment(
            "token_embd.weight", TEST_VOCAB, tp->forRank(r));
        EXPECT_EQ(s.start, running) << "Rank " << r;
        EXPECT_EQ(s.count, static_cast<size_t>(TEST_VOCAB / N)) << "Rank " << r;
        running += s.count;
    }
    EXPECT_EQ(running, static_cast<size_t>(TEST_VOCAB));
}

// ---- TP=4 ----

TEST_F(Test__VocabParallelEmbeddingSharding, MultiDegree_TP4_VocabSplit)
{
    constexpr int N = 4;
    auto config = TensorParallelConfig::equalSplit(
        N, MD_HEADS, MD_KV_HEADS, MD_D_FF, TEST_VOCAB);

    EXPECT_EQ(config.totalVocab(), TEST_VOCAB);
    EXPECT_EQ(config.worldSize(), N);

    int total_vocab = 0;
    for (int r = 0; r < N; ++r)
    {
        const auto &a = config.forRank(r);
        if (r > 0)
        {
            EXPECT_EQ(config.forRank(r - 1).vocabEnd(), a.vocab_start)
                << "Gap between rank " << (r - 1) << " and " << r;
        }
        EXPECT_EQ(a.vocab_count, TEST_VOCAB / N)
            << "Rank " << r << " vocab_count (expected " << TEST_VOCAB / N << ")";
        total_vocab += a.vocab_count;
    }
    EXPECT_EQ(total_vocab, TEST_VOCAB);
}

TEST_F(Test__VocabParallelEmbeddingSharding, MultiDegree_TP4_SlicerBoundaries)
{
    constexpr int N = 4;
    auto tp = std::make_shared<TensorParallelConfig>(
        TensorParallelConfig::equalSplit(N, MD_HEADS, MD_KV_HEADS, MD_D_FF, TEST_VOCAB));

    Qwen2SchemaFactory factory;
    ModelDimensions dims{.n_heads = MD_HEADS, .n_kv_heads = MD_KV_HEADS, .head_dim = MD_HEAD_DIM};
    WeightSlicer slicer(dims, factory.getWeightShardingConfig(), tp);

    size_t running = 0;
    for (int r = 0; r < N; ++r)
    {
        auto s = slicer.computeSliceForAssignment(
            "token_embd.weight", TEST_VOCAB, tp->forRank(r));
        EXPECT_EQ(s.start, running) << "Rank " << r;
        EXPECT_EQ(s.count, static_cast<size_t>(TEST_VOCAB / N)) << "Rank " << r;

        // Also verify output.weight gets same slice (tied weights, same Vocab dim)
        auto lm = slicer.computeSliceForAssignment(
            "output.weight", TEST_VOCAB, tp->forRank(r));
        EXPECT_EQ(lm.start, s.start) << "output.weight mismatch at rank " << r;
        EXPECT_EQ(lm.count, s.count) << "output.weight mismatch at rank " << r;

        running += s.count;
    }
    EXPECT_EQ(running, static_cast<size_t>(TEST_VOCAB));
}

// ---- TP=8 ----

TEST_F(Test__VocabParallelEmbeddingSharding, MultiDegree_TP8_VocabSplit)
{
    constexpr int N = 8;
    auto config = TensorParallelConfig::equalSplit(
        N, MD_HEADS, MD_KV_HEADS, MD_D_FF, TEST_VOCAB);

    EXPECT_EQ(config.totalVocab(), TEST_VOCAB);
    EXPECT_EQ(config.worldSize(), N);

    // 32000 / 8 = 4000 each — divides evenly
    int total_vocab = 0;
    for (int r = 0; r < N; ++r)
    {
        const auto &a = config.forRank(r);
        EXPECT_EQ(a.vocab_start, r * (TEST_VOCAB / N))
            << "Rank " << r << " vocab_start";
        EXPECT_EQ(a.vocab_count, TEST_VOCAB / N)
            << "Rank " << r << " vocab_count";
        total_vocab += a.vocab_count;
    }
    EXPECT_EQ(total_vocab, TEST_VOCAB);
}

TEST_F(Test__VocabParallelEmbeddingSharding, MultiDegree_TP8_SlicerBoundaries)
{
    constexpr int N = 8;
    auto tp = std::make_shared<TensorParallelConfig>(
        TensorParallelConfig::equalSplit(N, MD_HEADS, MD_KV_HEADS, MD_D_FF, TEST_VOCAB));

    Qwen2SchemaFactory factory;
    ModelDimensions dims{.n_heads = MD_HEADS, .n_kv_heads = MD_KV_HEADS, .head_dim = MD_HEAD_DIM};
    WeightSlicer slicer(dims, factory.getWeightShardingConfig(), tp);

    size_t running = 0;
    for (int r = 0; r < N; ++r)
    {
        auto s = slicer.computeSliceForAssignment(
            "token_embd.weight", TEST_VOCAB, tp->forRank(r));
        EXPECT_EQ(s.start, running) << "Rank " << r;
        EXPECT_EQ(s.count, static_cast<size_t>(TEST_VOCAB / N)) << "Rank " << r;
        running += s.count;
    }
    EXPECT_EQ(running, static_cast<size_t>(TEST_VOCAB));
}

// ---- TP=16 ----

TEST_F(Test__VocabParallelEmbeddingSharding, MultiDegree_TP16_VocabSplit)
{
    constexpr int N = 16;
    auto config = TensorParallelConfig::equalSplit(
        N, MD_HEADS, MD_KV_HEADS, MD_D_FF, TEST_VOCAB);

    EXPECT_EQ(config.totalVocab(), TEST_VOCAB);
    EXPECT_EQ(config.worldSize(), N);

    // 32000 / 16 = 2000 each — divides evenly
    int total_vocab = 0;
    for (int r = 0; r < N; ++r)
    {
        const auto &a = config.forRank(r);
        EXPECT_EQ(a.vocab_start, r * (TEST_VOCAB / N))
            << "Rank " << r << " vocab_start";
        EXPECT_EQ(a.vocab_count, TEST_VOCAB / N)
            << "Rank " << r << " vocab_count";
        total_vocab += a.vocab_count;
    }
    EXPECT_EQ(total_vocab, TEST_VOCAB);
}

TEST_F(Test__VocabParallelEmbeddingSharding, MultiDegree_TP16_SlicerBoundaries)
{
    constexpr int N = 16;
    auto tp = std::make_shared<TensorParallelConfig>(
        TensorParallelConfig::equalSplit(N, MD_HEADS, MD_KV_HEADS, MD_D_FF, TEST_VOCAB));

    Qwen2SchemaFactory factory;
    ModelDimensions dims{.n_heads = MD_HEADS, .n_kv_heads = MD_KV_HEADS, .head_dim = MD_HEAD_DIM};
    WeightSlicer slicer(dims, factory.getWeightShardingConfig(), tp);

    size_t running = 0;
    for (int r = 0; r < N; ++r)
    {
        auto s = slicer.computeSliceForAssignment(
            "token_embd.weight", TEST_VOCAB, tp->forRank(r));
        EXPECT_EQ(s.start, running) << "Rank " << r;
        EXPECT_EQ(s.count, static_cast<size_t>(TEST_VOCAB / N)) << "Rank " << r;
        running += s.count;
    }
    EXPECT_EQ(running, static_cast<size_t>(TEST_VOCAB));
}

// ---- Real Qwen3.5-4B vocab=248320 at various TP degrees ----

TEST_F(Test__VocabParallelEmbeddingSharding, MultiDegree_RealVocab_TP4)
{
    constexpr int N = 4;
    // 248320 / 4 = 62080 each
    auto config = TensorParallelConfig::equalSplit(
        N, MD_HEADS, MD_KV_HEADS, MD_D_FF, QWEN35_VOCAB);

    int total = 0;
    for (int r = 0; r < N; ++r)
    {
        const auto &a = config.forRank(r);
        EXPECT_EQ(a.vocab_start, r * 62080) << "Rank " << r;
        EXPECT_EQ(a.vocab_count, 62080) << "Rank " << r;
        total += a.vocab_count;
    }
    EXPECT_EQ(total, QWEN35_VOCAB);
}

TEST_F(Test__VocabParallelEmbeddingSharding, MultiDegree_RealVocab_TP8)
{
    constexpr int N = 8;
    // 248320 / 8 = 31040 each
    auto config = TensorParallelConfig::equalSplit(
        N, MD_HEADS, MD_KV_HEADS, MD_D_FF, QWEN35_VOCAB);

    int total = 0;
    for (int r = 0; r < N; ++r)
    {
        const auto &a = config.forRank(r);
        EXPECT_EQ(a.vocab_start, r * 31040) << "Rank " << r;
        EXPECT_EQ(a.vocab_count, 31040) << "Rank " << r;
        total += a.vocab_count;
    }
    EXPECT_EQ(total, QWEN35_VOCAB);
}

TEST_F(Test__VocabParallelEmbeddingSharding, MultiDegree_RealVocab_TP16)
{
    constexpr int N = 16;
    // 248320 / 16 = 15520 each
    auto config = TensorParallelConfig::equalSplit(
        N, MD_HEADS, MD_KV_HEADS, MD_D_FF, QWEN35_VOCAB);

    int total = 0;
    for (int r = 0; r < N; ++r)
    {
        const auto &a = config.forRank(r);
        EXPECT_EQ(a.vocab_start, r * 15520) << "Rank " << r;
        EXPECT_EQ(a.vocab_count, 15520) << "Rank " << r;
        total += a.vocab_count;
    }
    EXPECT_EQ(total, QWEN35_VOCAB);
}








// ---- PreparedEmbeddingWeights metadata at various TP degrees ----

TEST_F(Test__VocabParallelEmbeddingSharding, PreparedWeights_4Shards_Metadata)
{
    constexpr size_t kTotalVocab = 256;
    constexpr int kDModel = 64;
    constexpr int N = 4;
    constexpr size_t kLocalVocab = kTotalVocab / N;

    PreparedWeightStore store(kModelId);
    // Keep all tensors alive for store-owned tensor-key lookups.
    std::vector<std::unique_ptr<TensorBase>> tensors;
    for (int r = 0; r < N; ++r)
    {
        tensors.push_back(TestTensorFactory::createQ8_0Random(
            {kLocalVocab, static_cast<size_t>(kDModel)}, 42 + r));
        size_t offset = r * kLocalVocab;

        auto *handle = prepareEmbeddingForTest(
            store, static_cast<uint64_t>(r + 1), tensors.back().get(), kDModel, offset, kTotalVocab);

        ASSERT_NE(handle, nullptr) << "Shard " << r;
        ASSERT_NE(handle->weights, nullptr) << "Shard " << r;
        EXPECT_EQ(handle->weights->vocab_size, kLocalVocab) << "Shard " << r;
        EXPECT_EQ(handle->weights->vocab_offset, offset) << "Shard " << r;
        EXPECT_EQ(handle->weights->total_vocab, kTotalVocab) << "Shard " << r;
        EXPECT_EQ(handle->weights->d_model, kDModel) << "Shard " << r;
    }
}

TEST_F(Test__VocabParallelEmbeddingSharding, PreparedWeights_16Shards_ContiguousRanges)
{
    constexpr size_t kTotalVocab = 256;
    constexpr int kDModel = 64;
    constexpr int N = 16;
    constexpr size_t kLocalVocab = kTotalVocab / N; // 16 rows each

    struct ShardInfo
    {
        size_t offset;
        size_t size;
    };
    std::vector<ShardInfo> shards;

    PreparedWeightStore store(kModelId);
    // Keep all tensors alive for store-owned tensor-key lookups.
    std::vector<std::unique_ptr<TensorBase>> tensors;
    for (int r = 0; r < N; ++r)
    {
        tensors.push_back(TestTensorFactory::createQ8_0Random(
            {kLocalVocab, static_cast<size_t>(kDModel)}, 100 + r));
        size_t offset = r * kLocalVocab;

        auto *handle = prepareEmbeddingForTest(
            store, static_cast<uint64_t>(r + 1), tensors.back().get(), kDModel, offset, kTotalVocab);

        ASSERT_NE(handle, nullptr) << "Shard " << r;
        ShardInfo si;
        si.offset = handle->weights->vocab_offset;
        si.size = handle->weights->vocab_size;
        shards.push_back(si);
    }

    // Verify contiguous coverage
    for (int r = 1; r < N; ++r)
    {
        EXPECT_EQ(shards[r - 1].offset + shards[r - 1].size, shards[r].offset)
            << "Gap between shard " << (r - 1) << " and " << r;
    }

    // Verify total coverage
    size_t total = 0;
    for (const auto &s : shards)
        total += s.size;
    EXPECT_EQ(total, kTotalVocab);
}
