/**
 * @file Test__TPPPValidator.cpp
 * @brief Unit tests for TP/PP validation against model architecture
 *
 * Tests that the validator correctly identifies incompatible configurations.
 *
 * @author David Sanftenberg
 * @date January 2026
 *
 * Original QFN declarations and actual nonordinal endpoint fixtures cover every
 * supported head degree without loading model tensors or initializing GPUs.
 */

#include <gtest/gtest.h>
#include "config/TPPPValidator.h"
#include "../models/qwen4exp/Qwen4ExpMetadataFixture.h"
#include <unordered_set>
#include <algorithm>

namespace llaminar2::test
{

    /**
     * @brief Mock model context for testing validation
     */
    class MockModelContext : public IModelContext
    {
    public:
        int n_heads_ = 14;
        int n_kv_heads_ = 2;
        int n_layers_ = 24;
        int vocab_size_ = 151936;
        int ffn_hidden_ = 4864;
        int embedding_dim_ = 896;
        std::unordered_set<std::string> tensors_;

        // IModelContext interface
        const std::string &path() const override
        {
            static std::string p = "test.gguf";
            return p;
        }
        std::string architecture_ = "qwen2";
        const std::string &architecture() const override { return architecture_; }
        std::shared_ptr<IModelLoader> loader() override { return nullptr; }
        std::shared_ptr<TensorBase> getWeightForDevice(const std::string &, DeviceId) override { return nullptr; }
        bool hasTensor(const std::string &name) const override { return tensors_.find(name) != tensors_.end(); }
        std::shared_ptr<IWeightManager> weightManager() override { return nullptr; }

        int blockCount() const override { return n_layers_; }
        int embeddingLength() const override { return embedding_dim_; }
        int headCount() const override { return n_heads_; }
        int headCountKV() const override { return n_kv_heads_; }
        int vocabSize() const override { return vocab_size_; }
        int contextLength() const override { return 32768; }
        int feedForwardLength() const override { return ffn_hidden_; }
        int keyLength() const override { return 0; }
    };

    // =========================================================================
    // Fixture
    // =========================================================================

    class Test__TPPPValidator : public ::testing::Test
    {
    protected:
        MockModelContext model_;
        OrchestrationConfig config_;

        void SetUp() override
        {
            // Default Qwen2.5-0.5B parameters
            model_.n_heads_ = 14;
            model_.n_kv_heads_ = 2;
            model_.n_layers_ = 24;
            model_.vocab_size_ = 151936;
            model_.ffn_hidden_ = 4864;
            model_.embedding_dim_ = 896;

            // Default config (no parallelism)
            config_ = OrchestrationConfig::defaults();
        }
    };

    // =========================================================================
    // No Parallelism (should always pass)
    // =========================================================================

    TEST_F(Test__TPPPValidator, NoParallelism_AlwaysValid)
    {
        config_.tp_degree = 1;
        config_.pp_degree = 1;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_TRUE(result.valid) << result.toString();
        EXPECT_TRUE(result.errors.empty());
    }

    // =========================================================================
    // TP Head Divisibility
    // =========================================================================

    TEST_F(Test__TPPPValidator, TP2_WithQwen05B_Valid)
    {
        // Qwen2.5-0.5B has 2 KV heads - TP=2 is valid
        config_.tp_degree = 2;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_TRUE(result.valid) << result.toString();
    }

    TEST_F(Test__TPPPValidator, TP3_WithQwen05B_InvalidKVHeads)
    {
        // Qwen2.5-0.5B has 2 KV heads - TP=3 is invalid (2 % 3 != 0)
        config_.tp_degree = 3;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_FALSE(result.valid);
        EXPECT_GE(result.errors.size(), 1);

        // Should mention KV heads not divisible
        bool found_kv_error = false;
        for (const auto &e : result.errors)
        {
            if (e.find("n_kv_heads") != std::string::npos && e.find("not divisible") != std::string::npos)
            {
                found_kv_error = true;
                break;
            }
        }
        EXPECT_TRUE(found_kv_error) << "Expected error about KV heads divisibility";
    }

    TEST_F(Test__TPPPValidator, TP4_WithQwen05B_InvalidKVHeads)
    {
        // Qwen2.5-0.5B has 2 KV heads - TP=4 is invalid (2 % 4 != 0)
        config_.tp_degree = 4;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_FALSE(result.valid);
    }

    TEST_F(Test__TPPPValidator, RankLocalTP4UsesUnevenQueriesAndReplicatedGQAKV)
    {
        config_.tp_degree = 4;
        config_.tp_scope = TPScope::RANK_LOCAL;

        const auto result = TPPPValidator::validate(config_, model_);

        EXPECT_TRUE(result.valid) << result.toString();
    }

    TEST_F(Test__TPPPValidator, TP7_WithQwen05B_InvalidQueryHeads)
    {
        // Qwen2.5-0.5B has 14 Q heads - TP=7 is valid for Q but invalid for KV (2 % 7 != 0)
        config_.tp_degree = 7;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_FALSE(result.valid);
    }

    TEST_F(Test__TPPPValidator, TP2_With28HeadModel_Valid)
    {
        // Model with 28 heads and 4 KV heads - TP=2 is valid
        model_.n_heads_ = 28;
        model_.n_kv_heads_ = 4;
        config_.tp_degree = 2;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_TRUE(result.valid) << result.toString();
    }

    TEST_F(Test__TPPPValidator, TP4_With28HeadModel_Valid)
    {
        // Model with 28 heads and 4 KV heads - TP=4 is valid
        model_.n_heads_ = 28;
        model_.n_kv_heads_ = 4;
        config_.tp_degree = 4;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_TRUE(result.valid) << result.toString();
    }

    // =========================================================================
    // TP Dimension Divisibility
    // =========================================================================

    TEST_F(Test__TPPPValidator, TP_InvalidFFNDim)
    {
        // FFN hidden = 4864 is not divisible by 3
        model_.n_kv_heads_ = 6; // Make KV heads valid for TP=3
        model_.n_heads_ = 12;   // Make Q heads valid for TP=3
        config_.tp_degree = 3;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_FALSE(result.valid);

        bool found_ffn_error = false;
        for (const auto &e : result.errors)
        {
            if (e.find("ffn_hidden") != std::string::npos)
            {
                found_ffn_error = true;
                break;
            }
        }
        EXPECT_TRUE(found_ffn_error) << "Expected error about FFN dimension";
    }

    TEST_F(Test__TPPPValidator, TP_InvalidVocabSize)
    {
        // Vocab = 151936 = 2^11 * 74 = divisible by 2 but not by 3
        model_.n_kv_heads_ = 6;
        model_.n_heads_ = 12;
        model_.ffn_hidden_ = 4860; // Divisible by 3
        config_.tp_degree = 3;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_FALSE(result.valid);

        bool found_vocab_error = false;
        for (const auto &e : result.errors)
        {
            if (e.find("vocab_size") != std::string::npos)
            {
                found_vocab_error = true;
                break;
            }
        }
        EXPECT_TRUE(found_vocab_error) << "Expected error about vocab size";
    }

    // =========================================================================
    // PP Layer Divisibility
    // =========================================================================

    TEST_F(Test__TPPPValidator, PP2_With24Layers_Valid)
    {
        // 24 layers / 2 = 12 layers per stage
        config_.pp_degree = 2;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_TRUE(result.valid) << result.toString();
    }

    TEST_F(Test__TPPPValidator, PPManual_Qwen36NextNSidecarExcludedFromLayerCoverage)
    {
        model_.n_layers_ = 65;
        model_.tensors_.insert("blk.64.nextn.eh_proj.weight");

        config_.pp_degree = 2;
        config_.pp_split = PPSplitMode::MANUAL;
        config_.pp_stage_definitions = {
            PPStageDefinition::parse("0=stage0:0-31"),
            PPStageDefinition::parse("1=stage1:32-63"),
        };

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_TRUE(result.valid) << result.toString();
    }

    TEST_F(Test__TPPPValidator, PP4_With24Layers_Valid)
    {
        // 24 layers / 4 = 6 layers per stage
        config_.pp_degree = 4;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_TRUE(result.valid) << result.toString();
    }

    TEST_F(Test__TPPPValidator, PP5_With24Layers_Invalid)
    {
        // 24 layers / 5 = 4.8 layers per stage (invalid with EQUAL split)
        config_.pp_degree = 5;
        config_.pp_split = PPSplitMode::EQUAL;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_FALSE(result.valid);

        bool found_layer_error = false;
        for (const auto &e : result.errors)
        {
            if (e.find("n_layers") != std::string::npos && e.find("not divisible") != std::string::npos)
            {
                found_layer_error = true;
                break;
            }
        }
        EXPECT_TRUE(found_layer_error) << "Expected error about layer count divisibility";
    }

    TEST_F(Test__TPPPValidator, PP_TooManyStages)
    {
        // More PP stages than layers
        config_.pp_degree = 30;
        config_.pp_split = PPSplitMode::EQUAL;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_FALSE(result.valid);
    }

    TEST_F(Test__TPPPValidator, CPULayers_ExceedsTotal)
    {
        config_.cpu_layers = 100; // More than 24 layers

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_FALSE(result.valid);

        bool found_cpu_error = false;
        for (const auto &e : result.errors)
        {
            if (e.find("cpu-layers") != std::string::npos && e.find("exceeds") != std::string::npos)
            {
                found_cpu_error = true;
                break;
            }
        }
        EXPECT_TRUE(found_cpu_error) << "Expected error about CPU layers exceeding total";
    }

    // =========================================================================
    // Proportional Weights
    // =========================================================================

    TEST_F(Test__TPPPValidator, ProportionalTP_ValidWeights)
    {
        // 14 heads with weights [0.5, 0.5] = 7 heads each (valid)
        model_.n_kv_heads_ = 2;
        config_.tp_degree = 2;
        config_.tp_weights = {0.5f, 0.5f};

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_TRUE(result.valid) << result.toString();
    }

    TEST_F(Test__TPPPValidator, ProportionalTP_FractionalHeads)
    {
        // 14 heads with weights [0.73, 0.27] = 10.22 and 3.78 heads (invalid)
        config_.tp_degree = 2;
        config_.tp_weights = {0.73f, 0.27f};

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_FALSE(result.valid);

        bool found_fractional_error = false;
        for (const auto &e : result.errors)
        {
            if (e.find("fractional") != std::string::npos)
            {
                found_fractional_error = true;
                break;
            }
        }
        EXPECT_TRUE(found_fractional_error) << "Expected error about fractional head count";
    }

    // =========================================================================
    // Combined TP + PP
    // =========================================================================

    TEST_F(Test__TPPPValidator, Combined_TP2_PP2_Valid)
    {
        // TP=2 (valid for 2 KV heads), PP=2 (valid for 24 layers)
        config_.tp_degree = 2;
        config_.pp_degree = 2;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_TRUE(result.valid) << result.toString();
    }

    TEST_F(Test__TPPPValidator, Combined_TP2_PP5_InvalidPP)
    {
        // TP=2 valid, PP=5 invalid (24 % 5 != 0)
        config_.tp_degree = 2;
        config_.pp_degree = 5;
        config_.pp_split = PPSplitMode::EQUAL;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_FALSE(result.valid);
    }

    /** @test A named rank-local domain uses the same replicated-KV assignment as ordinary LocalTP. */
    TEST_F(Test__TPPPValidator, NamedRankLocalQwenTP2TP4TP8UsesActualReplicatedKVAssignment)
    {
        model_.n_heads_ = 24;
        model_.n_kv_heads_ = 2;
        model_.n_layers_ = 48;
        config_.tp_scope = TPScope::RANK_LOCAL;
        config_.pp_degree = 1;
        for (const auto backend : {DeviceType::CUDA, DeviceType::ROCm})
            for (const int degree : {2, 4, 8})
                for (const bool reversed : {false, true})
                {
                    config_.tp_degree = degree;
                    DomainDefinition domain;
                    domain.name = "original_continuation";
                    domain.scope = TPScope::RANK_LOCAL;
                    domain.owner_rank = 0;
                    domain.backend = backend == DeviceType::CUDA
                        ? CollectiveBackendType::NCCL : CollectiveBackendType::RCCL;
                    for (int ordinal = 0; ordinal < degree; ++ordinal)
                        domain.devices.push_back(backend == DeviceType::CUDA
                            ? GlobalDeviceAddress::cuda(ordinal) : GlobalDeviceAddress::rocm(ordinal));
                    if (reversed) std::reverse(domain.devices.begin(), domain.devices.end());
                    domain.weights.assign(degree, 1.0f / degree);
                    config_.domain_definitions = {domain};
                    const auto valid = TPPPValidator::validate(config_, model_);
                    EXPECT_TRUE(valid.valid) << valid.toString();
                    // A named-only nonlocal domain still has its original
                    // uniform-KV divisibility contract. This is not a blanket bypass.
                    if (degree > 2)
                    {
                        config_.domain_definitions.front().scope = TPScope::NODE_LOCAL;
                        EXPECT_FALSE(TPPPValidator::validate(config_, model_).valid);
                    }
                    // Actual rank-local assignment validation must still reject
                    // a participant assigned no query/FFN/vocabulary work.
                    config_.domain_definitions = {domain};
                    config_.domain_definitions.front().weights.assign(degree, 0.0f);
                    config_.domain_definitions.front().weights.front() = 1.0f;
                    EXPECT_FALSE(TPPPValidator::validate(config_, model_).valid);
                }
    }

    /** @test Cross-node GLOBAL CPU named TP=4 replicates GQA KV heads when n_kv_heads < tp_degree. */
    TEST_F(Test__TPPPValidator, NamedGlobalCPUGQATPRep4ValidatesReplicatedKV)
    {
        model_.n_heads_ = 16;
        model_.n_kv_heads_ = 2;
        model_.n_layers_ = 40;
        config_.tp_scope = TPScope::GLOBAL;
        config_.pp_degree = 1;
        config_.tp_degree = 1;

        DomainDefinition domain;
        domain.name = "domain_0";
        domain.scope = TPScope::GLOBAL;
        domain.backend = CollectiveBackendType::UPI;
        for (int rank = 0; rank < 4; ++rank)
        {
            GlobalDeviceAddress addr = GlobalDeviceAddress::cpu();
            addr.hostname = "node-" + std::to_string(rank);
            domain.devices.push_back(addr);
        }
        domain.weights.assign(4, 0.25f);
        config_.domain_definitions = {domain};

        const auto valid = TPPPValidator::validate(config_, model_);
        EXPECT_TRUE(valid.valid) << valid.toString();

        // Still reject uneven query-head counts (16 % 3 != 0).
        config_.domain_definitions.front().devices.pop_back();
        config_.domain_definitions.front().weights.assign(3, 1.0f / 3.0f);
        EXPECT_FALSE(TPPPValidator::validate(config_, model_).valid);
    }

    // =========================================================================
    // Error Message Quality
    // =========================================================================

    TEST_F(Test__TPPPValidator, ErrorMessage_SuggestsValidTPDegrees)
    {
        // TP=3 invalid - error should suggest valid degrees (1, 2)
        config_.tp_degree = 3;

        auto result = TPPPValidator::validate(config_, model_);

        EXPECT_FALSE(result.valid);

        // Check that error message suggests valid alternatives
        bool suggests_valid = false;
        for (const auto &e : result.errors)
        {
            if (e.find("Valid TP degrees") != std::string::npos &&
                (e.find("1, 2") != std::string::npos || e.find("1,2") != std::string::npos))
            {
                suggests_valid = true;
                break;
            }
        }
        EXPECT_TRUE(suggests_valid) << "Expected error to suggest valid TP degrees (1, 2)";
    }

} // namespace llaminar2::test

namespace llaminar2::test
{
/** @brief Passive original directory owner; materialization calls are observable and forbidden here. */
class OriginalQfnValidationContext final : public MockModelContext
{
public:
    GGUFModel original=qwen4MetadataFixture(false);
    bool present=true;
    mutable int materialization_calls=0;
    OriginalQfnValidationContext()
    {
        for(int layer=3;layer<48;layer+=4)for(const char *role:{"attn_k.weight","attn_v.weight"})
            original.tensors.push_back({.name="blk."+std::to_string(layer)+"."+role,.dimensions={512,2560},.type=GGUFTensorType::Q8_0});
        n_heads_=24;n_kv_heads_=2;n_layers_=48;vocab_size_=248320;ffn_hidden_=640;embedding_dim_=2560;
    }
    const std::string &architecture()const override {static const std::string value="qwen4exp";return value;}
    const GGUFModel *ggufDirectory()const noexcept override {return present?&original:nullptr;}
    std::shared_ptr<IModelLoader> loader()override {++materialization_calls;return nullptr;}
    std::shared_ptr<TensorBase> getWeightForDevice(const std::string &,DeviceId)override
        {++materialization_calls;return nullptr;}
};
/** @test Structural validation has original source authority but does not fabricate physical participants. */
TEST_F(Test__TPPPValidator, QueryConsumerSourceStructuralAndResolvedContractsAreDistinct)
{
    OriginalQfnValidationContext source;
    auto config=OrchestrationConfig::defaults();config.tp_scope=TPScope::RANK_LOCAL;
    config.mtp.enabled=false;config.mtp.graph_capacity_draft_tokens=0;
    for(const auto backend:{DeviceType::CUDA,DeviceType::ROCm})for(int degree=2;degree<=8;++degree)
    {
        config.tp_degree=degree;
        EXPECT_TRUE(TPPPValidator::validate(config,source).valid);
        std::vector<GlobalDeviceAddress> devices;
        for(int rank=0;rank<degree;++rank)devices.push_back(GlobalDeviceAddress::fromLocalDeviceId(
            DeviceId(backend,19-rank*2),"authored-node",0));
        auto result=TPPPValidator::validate(config,source,TPPPAssignmentMembership::resolved(devices));
        EXPECT_TRUE(result.valid)<<result.toString();
        devices.back()=devices.front();
        EXPECT_FALSE(TPPPValidator::validate(config,source,TPPPAssignmentMembership::resolved(devices)).valid);
        devices.pop_back();
        EXPECT_FALSE(TPPPValidator::validate(config,source,TPPPAssignmentMembership::resolved(devices)).valid);
    }
    config.tp_degree=9;EXPECT_FALSE(TPPPValidator::validate(config,source).valid);
    config.tp_degree=4;source.present=false;
    EXPECT_FALSE(TPPPValidator::validate(config,source).valid);
    EXPECT_EQ(source.materialization_calls,0);
    EXPECT_THROW(TPPPAssignmentMembership::resolved({}),std::invalid_argument);
}
/**
 * DeepSeek-V4 archives its model-owned attention banks through the prefix
 * cache, so the production prefix default is admitted. MTP, dense TP and PP
 * still have no DeepSeek-V4 graph and fail at admission with separate
 * diagnostics. Canonical (overlay) forms are covered by
 * DeepSeekV4TopologyAdmission in Test__DeepSeekV4TopologyAdmission.cpp.
 */
TEST_F(Test__TPPPValidator, DeepSeekV4RejectsUnimplementedRuntimeFeatures)
{
    model_.architecture_ = "deepseek4";
    config_.tp_degree = 1;
    config_.pp_degree = 1;
    config_.mtp.enabled = false;
    config_.prefix_cache.enabled = true; // production default
    EXPECT_TRUE(TPPPValidator::validate(config_, model_).valid);

    config_.prefix_cache.enabled = false;
    EXPECT_TRUE(TPPPValidator::validate(config_, model_).valid);

    config_.mtp.enabled = true;
    EXPECT_FALSE(TPPPValidator::validate(config_, model_).valid);
    config_.mtp.enabled = false;

    config_.tp_degree = 2;
    auto rejected = TPPPValidator::validate(config_, model_);
    EXPECT_FALSE(rejected.valid);
    EXPECT_EQ(rejected.errors.front(), deepseek4::kDenseTensorParallelDomainRequired);
    config_.tp_degree = 1;

    config_.pp_degree = 2;
    rejected = TPPPValidator::validate(config_, model_);
    EXPECT_FALSE(rejected.valid);
    EXPECT_EQ(rejected.errors.front(), deepseek4::kPipelineParallelUnimplemented);
    config_.pp_degree = 1;

    // Other architectures keep their prefix-cache default.
    model_.architecture_ = "qwen2";
    config_.prefix_cache.enabled = true;
    EXPECT_TRUE(TPPPValidator::validate(config_, model_).valid);
}
} // namespace llaminar2::test
