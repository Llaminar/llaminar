/**
 * @file Test__DeepSeekV4DSparkManifestContract.cpp
 * @brief Authenticate explicit DSpark directory pairing without payloads or devices.
 */
#include "DeepSeekV4MetadataFixture.h"
#include "models/deepseek4/DeepSeekV4DSparkManifest.h"
#include "models/deepseek4/DeepSeekV4DSparkPreparedSidecar.h"
#include "models/deepseek4/DeepSeekV4DSparkCommittedContextGraph.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUTargetCapture.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUCanonicalStorage.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUExactTarget.h"
#include "models/deepseek4/DeepSeekV4Config.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUProposalGraph.h"
#include "tensors/BlockStructures.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "kernels/deepseek4/DeepSeekV4Math.h"
#include "backends/BackendManager.h"
#include "execution/local_execution/device/WorkspaceAllocator.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "memory/BufferArena.h"
#include "memory/CPUTensorStorageDeclaration.h"
#include "tensors/TensorFactory.h"
#include "tensors/Tensors.h"
#include "utils/MPIContext.h"
#include "models/deepseek4/DeepSeekV4DSparkWeightPlan.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/ResolvedRankOrchestration.h"
#include "models/deepseek4/DeepSeekV4DSparkBlockPlan.h"
#include "config/OrchestrationConfigParser.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <span>
#include <set>
#include <stdexcept>

namespace llaminar2::test
{
namespace
{
/** @return One synthetic dflash directory sharing the original target token IDs. */
GGUFModel draftDirectory(GGUFModel &target)
{
    GGUFValue tokens{.type = GGUFValueType::ARRAY, .array_length = target.vocab_size,
                     .array_element_type = GGUFValueType::STRING};
    for (unsigned i = 0; i < target.vocab_size; ++i)
        tokens.string_array_value.push_back("token-" + std::to_string(i));
    target.metadata["tokenizer.ggml.tokens"] = tokens;
    target.metadata["tokenizer.ggml.bos_token_id"] = dsv4Scalar(GGUFValueType::UINT32, 1u);
    target.metadata["tokenizer.ggml.eos_token_id"] = dsv4Scalar(GGUFValueType::UINT32, 2u);
    GGUFModel draft;
    draft.architecture = "dflash";
    draft.metadata = {{"tokenizer.ggml.tokens", tokens},
                      {"tokenizer.ggml.bos_token_id", target.metadata.at("tokenizer.ggml.bos_token_id")},
                      {"tokenizer.ggml.eos_token_id", target.metadata.at("tokenizer.ggml.eos_token_id")},
                      {"tokenizer.ggml.mask_token_id", dsv4Scalar(GGUFValueType::UINT32, 31u)},
                      {"tokenizer.ggml.padding_token_id", dsv4Scalar(GGUFValueType::UINT32, 30u)}};
    const std::pair<const char *, unsigned> integers[]{
        {"block_count", 1}, {"block_size", 5}, {"hash_layer_count", 0}, {"expert_gating_func", 4},
        {"embedding_length", 64}, {"context_length", 512}, {"attention.sliding_window", 4},
        {"attention.key_length", 128}, {"attention.value_length", 128}, {"rope.dimension_count", 64},
        {"attention.head_count_kv", 1}, {"attention.head_count", 4}, {"attention.output_group_count", 2},
        {"attention.output_lora_rank", 16}, {"attention.q_lora_rank", 32}, {"expert_count", 4},
        {"expert_feed_forward_length", 32}, {"expert_shared_count", 1}, {"expert_used_count", 2},
        {"hyper_connection.count", 4}, {"hyper_connection.sinkhorn_iterations", 20}};
    for (const auto &[name, value] : integers)
        draft.metadata[std::string("dflash.") + name] = dsv4Scalar(GGUFValueType::UINT32, value);
    const auto set = [&](const char *name, float value) {
        draft.metadata[std::string("dflash.") + name] = dsv4Scalar(GGUFValueType::FLOAT32, value);
    };
    set("rope.freq_base", 10000.0f);
    set("attention.layer_norm_rms_epsilon", 1e-6f);
    set("hyper_connection.epsilon", 1e-6f);
    set("expert_weights_scale", 1.5f);
    draft.metadata["dflash.expert_weights_norm"] = dsv4Scalar(GGUFValueType::BOOL, uint8_t{1});
    draft.metadata["dflash.attention.compress_ratios"] = dsv4Array(GGUFValueType::UINT32, std::vector{0u});
    draft.metadata["dflash.target_layers"] = dsv4Array(GGUFValueType::UINT32, std::vector{1u, 3u});
    for (const auto *key : {"dflash.swiglu_clamp_exp", "dflash.swiglu_clamp_shexp"})
        draft.metadata[key] = dsv4Array(GGUFValueType::FLOAT32, std::vector{10.0f});
    const auto tensor = [&](std::string name, std::vector<uint64_t> shape, GGUFTensorType type = GGUFTensorType::F32) {
        const auto cells = std::accumulate(shape.begin(), shape.end(), uint64_t{1}, std::multiplies<>{});
        if (shape.size() == 2) std::ranges::reverse(shape);
        GGUFTensorInfo desc{.name = std::move(name), .dimensions = std::move(shape), .type = type,
                            .offset = 0, .size_bytes = 0, .split_idx = 0};
        desc.size_bytes = (cells / (desc.isQuantized() ? desc.getBlockSize() : 1u)) * desc.getTypeSize();
        draft.tensors.push_back(std::move(desc));
    };
    tensor("fc.weight", {128,64}); tensor("enc.output_norm.weight", {64}); tensor("output_norm.weight", {64});
    tensor("output_hc_fn.weight", {256,4}); tensor("output_hc_base.weight", {4}); tensor("output_hc_scale.weight", {1});
    tensor("markov_w1.weight", {16,32}); tensor("markov_w2.weight", {16,32}); tensor("conf_proj.weight", {80,1});
    const auto stage = [&](const char *name, std::vector<uint64_t> shape, GGUFTensorType type = GGUFTensorType::F32) {
        tensor(std::string("blk.0.") + name + ".weight", std::move(shape), type);
    };
    stage("attn_norm", {64}); stage("ffn_norm", {64});
    for (const std::string base : {"hc_attn_", "hc_ffn_"})
    {
        stage((base + "fn").c_str(), {256,24});
        stage((base + "base").c_str(), {24});
        stage((base + "scale").c_str(), {3});
    }
    stage("attn_sinks", {4}); stage("attn_q_a", {64,32}); stage("attn_q_a_norm", {32});
    stage("attn_q_b", {32,512}); stage("attn_kv", {64,128}); stage("attn_kv_a_norm", {128});
    stage("attn_output_a", {256,32}); stage("attn_output_b", {32,64});
    stage("ffn_gate_inp", {64,4}); tensor("blk.0.exp_probs_b.bias", {4});
    stage("ffn_gate_exps", {64,32,4}, GGUFTensorType::MXFP4);
    stage("ffn_up_exps", {64,32,4}, GGUFTensorType::MXFP4);
    stage("ffn_down_exps", {32,64,4}, GGUFTensorType::MXFP4);
    stage("ffn_gate_shexp", {64,32}); stage("ffn_up_shexp", {64,32}); stage("ffn_down_shexp", {32,64});
    return draft;
}

/** @brief Serialize only the tiny contract's metadata and sparse logical payload. */
class PairFiles final
{
public:
    /** @brief Select the exact fixture law while keeping metadata-only tests sparse. */
    enum class Content { Sparse, ContextProjection, DraftBlock };
    /** @param foreign Make the sidecar tokenizer disagree with the target.
     *  @param content Nonzero operand inventory, if the fixture executes math. */
    explicit PairFiles(bool foreign = false, Content content = Content::Sparse)
    {
        char scratch[] = "/tmp/llaminar-dspark-pair-XXXXXX";
        const auto *created = ::mkdtemp(scratch);
        if (!created) throw std::runtime_error("Failed to create DSpark pair fixture directory");
        root_ = created;
        try
        {
            auto main = deepSeekV4MetadataFixture();
            auto draft = draftDirectory(main);
            if (foreign) draft.metadata.at("tokenizer.ggml.tokens").string_array_value[0] = "foreign";
            write(target(), main, content == Content::DraftBlock ? content : Content::Sparse);
            write(sidecar(), draft, content);
        }
        catch (...) { retire(); throw; }
    }
    /** @brief Retire only the fixture's own files. */
    ~PairFiles() { retire(); }
    PairFiles(const PairFiles &) = delete;
    PairFiles &operator=(const PairFiles &) = delete;
    /** @return Original target path. */
    std::string target() const { return (root_ / "target.gguf").string(); }
    /** @return Explicit dflash sidecar path. */
    std::string sidecar() const { return (root_ / "draft.gguf").string(); }

private:
    /** @brief Remove the per-test artifact directory. */
    void retire() noexcept { std::error_code ignored; std::filesystem::remove_all(root_, ignored); }
    /** @brief Encode one naturally sized little-endian fixture scalar. */
    template<class T> static void scalar(std::ostream &out, T value)
    { out.write(reinterpret_cast<const char *>(&value), sizeof(value)); }
    /** @brief Encode a GGUF length-prefixed string. */
    static void string(std::ostream &out, std::string_view value)
    { scalar(out, uint64_t(value.size())); out.write(value.data(), value.size()); }
    /** @brief Write the data layout the actual loader parses, reversing normalized 2D shapes exactly once. */
    static void write(const std::string &path, const GGUFModel &model, Content content)
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write("GGUF", 4);
        scalar(out, uint32_t(3));
        scalar(out, uint64_t(model.tensors.size()));
        scalar(out, uint64_t(model.metadata.size() + 1));
        string(out, "general.architecture");
        scalar(out, uint32_t(GGUFValueType::STRING));
        string(out, model.architecture);
        for (const auto &[name, value] : model.metadata)
        {
            string(out, name);
            scalar(out, uint32_t(value.type));
            if (value.type == GGUFValueType::ARRAY)
            {
                scalar(out, uint32_t(value.array_element_type.value()));
                scalar(out, value.array_length);
                if (value.array_element_type == GGUFValueType::STRING)
                {
                    for (const auto &token : value.string_array_value) string(out, token);
                    continue;
                }
            }
            out.write(reinterpret_cast<const char *>(value.data.data()), value.data.size());
        }
        const auto align = [](uint64_t n) { return (n + 31) / 32 * 32; };
        uint64_t extent = 0;
        for (const auto &tensor : model.tensors)
        {
            string(out, tensor.name);
            scalar(out, uint32_t(tensor.dimensions.size()));
            auto dimensions = tensor.dimensions;
            if (dimensions.size() == 2) std::ranges::reverse(dimensions);
            for (const auto width : dimensions) scalar(out, width);
            scalar(out, uint32_t(tensor.type));
            extent = align(extent);
            scalar(out, extent);
            extent += tensor.size_bytes;
        }
        const auto start = align(uint64_t(out.tellp()));
        out.seekp(start + extent - 1);
        out.put(0);
        if (content != Content::Sparse)
        {
            uint64_t relative = 0;
            for (const auto &t : model.tensors)
            {
                relative = align(relative);
                const bool draft = content == Content::DraftBlock;
                const bool gain = t.name == "enc.output_norm.weight" || t.name == "blk.0.attn_kv_a_norm.weight" ||
                    (draft && (t.name == "blk.0.attn_norm.weight" || t.name == "blk.0.attn_q_a_norm.weight" ||
                               t.name == "blk.0.hc_attn_scale.weight" || t.name == "blk.0.hc_ffn_scale.weight" ||
                               t.name == "blk.0.ffn_norm.weight" || t.name == "output_norm.weight" ||
                               t.name == "output_hc_scale.weight" || t.name == "token_embd.weight"));
                const bool projection = t.name == "fc.weight" || t.name == "blk.0.attn_kv.weight" ||
                    (draft && (t.name == "blk.0.hc_attn_fn.weight" || t.name == "blk.0.attn_q_a.weight" ||
                               t.name == "blk.0.attn_q_b.weight" || t.name == "blk.0.attn_output_a.weight" ||
                               t.name == "blk.0.attn_output_b.weight" || t.name == "blk.0.hc_ffn_fn.weight" ||
                               t.name == "blk.0.ffn_gate_inp.weight" || t.name.ends_with("_shexp.weight") ||
                               t.name == "output_hc_fn.weight"));
                if (draft && t.name == "blk.0.exp_probs_b.bias")
                {
                    out.seekp(start + relative);
                    for (std::size_t expert = 0; expert < t.dimensions[0]; ++expert)
                        scalar(out, 16.f * static_cast<float>(expert));
                }
                else if (draft && (t.name == "output.weight" || t.name == "markov_w1.weight" ||
                                   t.name == "markov_w2.weight" || t.name == "conf_proj.weight"))
                {
                    out.seekp(start + relative);
                    const auto rows = t.dimensions[0], cols = t.dimensions[1];
                    for (std::size_t row = 0; row < rows; ++row)
                        for (std::size_t col = 0; col < cols; ++col)
                        {
                            float value = 0.f;
                            if (t.name == "output.weight") value = col == 0 ? 0.125f : 0.f;
                            else if (t.name == "markov_w1.weight") value = col == row % cols ? 1.f : 0.f;
                            else if (t.name == "markov_w2.weight")
                                value = row == (col + 1) % cols ? 1.25f : row == (col + 2) % cols ? 1.f : 0.f;
                            else value = col >= 64 ? 1.f : 0.f;
                            scalar(out, value);
                        }
                }
                else if (draft && model.architecture == "dflash" && t.type == GGUFTensorType::MXFP4)
                {
                    // Each expert owns a distinct native microscale code; do not
                    // silently turn the routed test into a zero-weight branch.
                    out.seekp(start + relative);
                    const auto blocks = t.size_bytes / sizeof(MXFP4Block) / t.dimensions[2];
                    for (std::size_t expert = 0; expert < t.dimensions[2]; ++expert)
                    {
                        MXFP4Block block{.e = static_cast<std::uint8_t>(121 + expert)};
                        std::ranges::fill(block.qs, 0x22);
                        for (std::size_t b = 0; b < blocks; ++b) scalar(out, block);
                    }
                }
                else if (gain || projection)
                {
                    std::vector<float> payload(t.size_bytes / sizeof(float), gain ? 1.f : 0.f);
                    if (!gain)
                    {
                        const auto inputs = t.dimensions[1];
                        for (std::size_t n = 0; n < t.dimensions[0]; ++n)
                            payload[n * inputs + (n % inputs)] = 1.f;
                    }
                    out.seekp(start + relative);
                    out.write(reinterpret_cast<const char *>(payload.data()), t.size_bytes);
                }
                relative += t.size_bytes;
            }
        }
        if (!out) throw std::runtime_error("Failed to write DSpark pair fixture");
    }
    std::filesystem::path root_;
};
}

TEST(DeepSeekV4DSparkManifestContract, SharesVocabularyButNotPaddingOrWeightOwnership)
{
    using namespace deepseek4;
    auto target = deepSeekV4MetadataFixture();
    auto draft = draftDirectory(target);
    const DeepSeekV4DSparkManifest manifest(target, draft);
    EXPECT_EQ(manifest.noiseToken(), 31);
    EXPECT_EQ(manifest.stages(), 1u);
    EXPECT_TRUE(std::ranges::equal(manifest.targetLayers(), std::array{0,2}));
    EXPECT_EQ(manifest.global(DSparkGlobalWeight::TargetEmbedding).file, DSparkFile::Target);
    EXPECT_EQ(manifest.global(DSparkGlobalWeight::TargetOutput).file, DSparkFile::Target);
    EXPECT_EQ(manifest.stage(0, DSparkStageWeight::KV).file, DSparkFile::Draft);
    draft.metadata.at("tokenizer.ggml.tokens").string_array_value[0] = "different";
    EXPECT_THROW(DeepSeekV4DSparkManifest(target, draft), std::invalid_argument);
}

TEST(DeepSeekV4DSparkManifestContract, RejectsInvalidCaptureBoundariesAndTensorExtent)
{
    using namespace deepseek4;
    auto target = deepSeekV4MetadataFixture();
    auto draft = draftDirectory(target);
    const auto valid = draft;
    draft.metadata.at("dflash.target_layers") = dsv4Array(GGUFValueType::UINT32, std::vector{1u, 4u});
    EXPECT_THROW(DeepSeekV4DSparkManifest(target, draft), std::invalid_argument);
    draft = valid;
    --draft.findTensor("blk.0.attn_kv.weight")->size_bytes;
    EXPECT_THROW(DeepSeekV4DSparkManifest(target, draft), std::invalid_argument);
    EXPECT_THROW(DeepSeekV4DSparkManifest(target, target), std::invalid_argument);
}

TEST(DeepSeekV4DSparkSourceBinding, KeepsDuplicateBlockNamesAndActivePayloadInSeparateSources)
{
    const PairFiles pair;
    ModelLoader main;
    main.setUseMmap(true);
    main.setPayloadAccessPattern(ModelPayloadAccessPattern::SparseSelection);
    ASSERT_TRUE(main.loadModel(pair.target()));
    const auto count = main.tensorCount();
    const auto *original = main.tensorInfo("blk.0.attn_kv.weight");
    ASSERT_NE(original, nullptr);
    const SharedPredictorGGUFSource requested(pair.sidecar());
    main.bindSharedPredictor(requested, SharedPredictorMaterialization::Active);
    ASSERT_NE(main.dsparkManifest(), nullptr);
    EXPECT_EQ(main.predictorManifest(), nullptr);
    EXPECT_EQ(main.tensorCount(), count);
    EXPECT_FALSE(main.hasTensor("fc.weight"));
    EXPECT_EQ(main.tensorInfo("blk.0.attn_kv.weight"), original);
    ASSERT_TRUE(main.getMmapRegion(original));
    EXPECT_EQ(main.getMmapRegion(original)->path(), pair.target());
    auto &draft = main.requireActiveDSparkSource();
    EXPECT_EQ(main.ggufPredictorDirectory(), nullptr);
    EXPECT_EQ(draft.getModel().architecture, "dflash");
    EXPECT_THROW(PlanningModelMetadata::fromLoader(main), std::invalid_argument);
    const auto *separate = draft.tensorInfo("blk.0.attn_kv.weight");
    ASSERT_NE(separate, nullptr);
    ASSERT_TRUE(draft.getMmapRegion(separate));
    EXPECT_EQ(draft.getMmapRegion(separate)->path(), pair.sidecar());
    EXPECT_EQ(main.artifactPaths(), (std::vector{pair.target(), pair.sidecar()}));
    ASSERT_TRUE(main.dsparkArtifactIdentity());
    EXPECT_EQ(main.dsparkArtifactIdentity()->size(), 64u);
    EXPECT_NO_THROW(main.requireSharedPredictorSource(requested, SharedPredictorMaterialization::Active));
    EXPECT_THROW(main.bindSharedPredictor(requested, SharedPredictorMaterialization::Active), std::logic_error);
    EXPECT_THROW(main.loadModel(pair.target()), std::logic_error);
}

TEST(DeepSeekV4DSparkSourceBinding, FailedPairDoesNotPublishAndInactiveHasNoPayload)
{
    const PairFiles good;
    const PairFiles bad(true);
    ModelLoader main;
    main.setUseMmap(true);
    main.setPayloadAccessPattern(ModelPayloadAccessPattern::SparseSelection);
    ASSERT_TRUE(main.loadModel(good.target()));
    const auto targetPlanning = PlanningModelMetadata::fromLoader(main).serialize();
    const SharedPredictorGGUFSource foreign(bad.sidecar());
    EXPECT_THROW(main.bindSharedPredictor(foreign, SharedPredictorMaterialization::Inactive), std::invalid_argument);
    EXPECT_EQ(main.dsparkManifest(), nullptr);
    EXPECT_FALSE(main.dsparkArtifactIdentity());
    EXPECT_EQ(main.artifactPaths(), std::vector{good.target()});
    const SharedPredictorGGUFSource requested(good.sidecar());
    main.bindSharedPredictor(requested, SharedPredictorMaterialization::Inactive);
    ASSERT_NE(main.dsparkManifest(), nullptr);
    EXPECT_EQ(main.ggufPredictorDirectory(), nullptr);
    EXPECT_EQ(main.predictorManifest(), nullptr);
    EXPECT_EQ(PlanningModelMetadata::fromLoader(main).serialize(), targetPlanning);
    ASSERT_TRUE(main.dsparkArtifactIdentity());
    EXPECT_NO_THROW(main.requireSharedPredictorSource(requested, SharedPredictorMaterialization::Inactive));
    EXPECT_THROW(main.requireSharedPredictorSource(requested, SharedPredictorMaterialization::Active), std::invalid_argument);
    EXPECT_THROW(main.requireActiveDSparkSource(), std::logic_error);
}

TEST(DeepSeekV4DSparkSourceBinding, PairedPlanningWireAuthenticatesSourceWithoutChangingTargetEstimate)
{
    const PairFiles original, other;
    ModelLoader main, foreign;
    ASSERT_TRUE(main.loadModel(original.target()));
    const auto unpaired = PlanningModelMetadata::fromLoader(main);
    EXPECT_THROW((void)PlanningModelMetadata::fromDSparkTarget(main), std::invalid_argument);
    ASSERT_TRUE(foreign.loadModel(other.target()));
    main.bindSharedPredictor(SharedPredictorGGUFSource(original.sidecar()), SharedPredictorMaterialization::Active);
    foreign.bindSharedPredictor(SharedPredictorGGUFSource(other.sidecar()), SharedPredictorMaterialization::Active);
    const auto paired = PlanningModelMetadata::fromDSparkTarget(main);
    ASSERT_TRUE(paired.dsparkPair());
    EXPECT_EQ(paired.memoryProfile().serialize(), unpaired.memoryProfile().serialize());
    EXPECT_EQ(paired.mainLayerCount(), unpaired.mainLayerCount());
    const auto wire = paired.serialize();
    const auto decoded = PlanningModelMetadata::deserialize(wire);
    ASSERT_TRUE(decoded.dsparkPair());
    EXPECT_EQ(decoded.serialize(), wire);
    EXPECT_EQ(decoded.dsparkPair(), paired.dsparkPair());
    EXPECT_NO_THROW(decoded.requireOriginalDSparkPair(main));
    EXPECT_THROW(decoded.requireOriginalDSparkPair(foreign), std::invalid_argument);
    EXPECT_THROW(unpaired.requireOriginalDSparkPair(main), std::invalid_argument);
    auto malformed = wire;
    malformed[24] = '_'; // First digest byte in the paired descriptor, independent from the target profile.
    EXPECT_THROW((void)PlanningModelMetadata::deserialize(malformed), std::runtime_error);
    malformed = wire;
    std::fill_n(malformed.begin() + 8, 4, 0); // Missing draft stages.
    EXPECT_THROW((void)PlanningModelMetadata::deserialize(malformed), std::runtime_error);
    EXPECT_THROW((void)PlanningModelMetadata::deserialize(std::span(wire).first(48)), std::runtime_error);
}

/** @return One host whose rank 0 observes @p cuda RTX 3090 cards beside its CPU NUMA node. */
ClusterInventory dsparkPlanningInventory(int cuda)
{
    ClusterInventory cluster;
    cluster.world_size = 1;
    RankInventory &rank = cluster.ranks.emplace_back();
    rank.rank = rank.local_rank = rank.node_id = 0;
    rank.hostname = "node";
    rank.numa_nodes = 1;
    rank.cpu.numa_node = 0;
    rank.cpu_cores = rank.cpu_worker_threads = 8;
    for (int ordinal = 0; ordinal < cuda; ++ordinal)
    {
        DeviceInfo &card = rank.gpus.emplace_back();
        card.type = DeviceType::CUDA;
        card.local_device_id = ordinal;
        card.numa_node = 0;
        card.uuid = "cuda" + std::to_string(ordinal);
        card.name = "NVIDIA GeForce RTX 3090";
        card.compute_units = 82;
    }
    return cluster;
}

/** @return Production CLI parse of @p pair as one explicit fixed-depth DSpark continuation on @p device. */
OrchestrationConfig dsparkPlanningConfig(const std::string &device, const PairFiles &pair,
    std::vector<std::string> extra = {})
{
    std::vector<std::string> arguments{"llaminar2", "--model", pair.target(), "--device", device,
        "--mtp-model", pair.sidecar(),
        "--mtp-depth-policy", "fixed", "--mtp-draft-tokens", "3", "--context-length", "256",
        "--moe-residency-maintenance", "off"};
    arguments.insert(arguments.end(), extra.begin(), extra.end());
    std::vector<char *> argv;
    for (auto &argument : arguments) argv.push_back(argument.data());
    return OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
}

/**
 * @test Public rank planning seals the DSpark block on the continuation whose
 * backend resolver compiled it: one explicit CPU and one explicit CUDA
 * continuation both compile from the CLI defaults, so `--mtp-model --device
 * cuda:N` reaches the runner instead of failing a CPU-only post-condition,
 * and the default `--mtp-sidecar-dense-policy auto` is accepted. Explicit
 * tensor-parallel sidecars, dynamic depth and TP still reject.
 */
TEST(DeepSeekV4DSparkPlanning, ExplicitCPUAndCUDAContinuationsSealTheirBlock)
{
    const PairFiles pair;
    ModelLoader main;
    main.setUseMmap(true);
    main.setPayloadAccessPattern(ModelPayloadAccessPattern::SparseSelection);
    ASSERT_TRUE(main.loadModel(pair.target()));
    main.bindSharedPredictor(SharedPredictorGGUFSource(pair.sidecar()), SharedPredictorMaterialization::Active);
    const auto model = PlanningModelMetadata::fromDSparkTarget(main);
    ASSERT_TRUE(model.dsparkPair());
    const auto cluster = dsparkPlanningInventory(2);
    ExecutionPlanBuilder builder;
    for (const auto &[device, backend] : {std::pair{std::string("cpu:0"), DeviceType::CPU},
                                          std::pair{std::string("cuda:1"), DeviceType::CUDA}})
        for (const auto &dense : {std::string(), std::string("replicated-per-participant")})
        {
            SCOPED_TRACE(device + " sidecar=" + (dense.empty() ? "default" : dense));
            std::vector<std::string> extra;
            if (!dense.empty()) extra = {"--mtp-sidecar-dense-policy", dense};
            const auto resolved = ResolvedRankOrchestration::resolve(
                dsparkPlanningConfig(device, pair, extra), model, cluster, builder, 0);
            const auto &rank = resolved.rankPlan();
            ASSERT_TRUE(rank.dspark_block);
            EXPECT_EQ(rank.primary_device.device_type, backend);
            EXPECT_FALSE(rank.usesLocalTP());
            EXPECT_EQ(rank.dspark_block->comparisons(), 3);
            EXPECT_EQ(rank.dspark_block->contextLimit(), 256);
        }
    for (const auto &device : {std::string("cpu:0"), std::string("cuda:0")})
    {
        SCOPED_TRACE(device);
        EXPECT_THROW((void)ResolvedRankOrchestration::resolve(dsparkPlanningConfig(device, pair,
            {"--mtp-sidecar-dense-policy", "tensor-parallel"}), model, cluster, builder, 0), std::invalid_argument);
        EXPECT_THROW((void)ResolvedRankOrchestration::resolve(dsparkPlanningConfig(device, pair,
            {"--mtp-depth-policy", "dynamic"}), model, cluster, builder, 0), std::invalid_argument);
    }
    auto tp = dsparkPlanningConfig("cuda:0", pair);
    tp.tp_degree = 2;
    EXPECT_THROW((void)ResolvedRankOrchestration::resolve(tp, model, cluster, builder, 0), std::invalid_argument);
}

TEST(DeepSeekV4DSparkWeightPlan, AssignsOnlyOriginalDraftRolesToOnePhysicalOwner)
{
    using namespace deepseek4;
    auto target = deepSeekV4MetadataFixture();
    auto draft = draftDirectory(target);
    const DeepSeekV4DSparkManifest manifest(target, draft);
    const ModelContextId id{387};
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0)})
    {
        const auto plan = makeDSparkWeightPlan(manifest, id, device);
        EXPECT_EQ(plan.physicalMemoryOwner(), PhysicalMemoryOwner::AdditionalModelWeights);
        EXPECT_EQ(plan.strategy().model_id, id);
        EXPECT_EQ(plan.strategy().devices, (std::vector<DeviceId>{device}));
        ASSERT_EQ(plan.size(), draft.tensors.size());
        std::set<std::string> seen;
        size_t experts = 0;
        for (const auto &req : plan.requirements())
        {
            EXPECT_TRUE(seen.insert(req.source_name).second);
            EXPECT_EQ(req.canonical_name, req.source_name);
            EXPECT_NE(draft.findTensor(req.source_name), nullptr);
            EXPECT_NE(req.source_name, manifest.global(DSparkGlobalWeight::TargetEmbedding).tensor.name);
            EXPECT_NE(req.source_name, manifest.global(DSparkGlobalWeight::TargetOutput).tensor.name);
            EXPECT_TRUE(req.bypass_tensor_parallel);
            EXPECT_EQ(req.target_device, device);
            if (isRoutedExpertRole(req.role))
            {
                ++experts;
                EXPECT_EQ(req.expected_prepared_kind, PreparedWeightKind::None);
                EXPECT_EQ(req.lookup_device, DeviceId::cpu());
            }
            if (req.source_name == "fc.weight")
            {
                EXPECT_EQ(req.lookup_device, DeviceId::cpu());
                EXPECT_EQ(req.expected_prepared_kind, device.is_cpu() ? PreparedWeightKind::CpuPackedGemm : PreparedWeightKind::CudaInt8PackedGemm);
                EXPECT_EQ(req.slice.row_count, 64u);
                EXPECT_EQ(req.slice.col_count, 128u);
            }
            if (req.source_name == "conf_proj.weight")
            {
                EXPECT_EQ(req.role, WeightRole::DeepSeekV4NativeProjection);
                EXPECT_EQ(req.lookup_device, device);
            }
        }
        EXPECT_EQ(experts, 3 * manifest.stages());
    }
    EXPECT_THROW((void)makeDSparkWeightPlan(manifest, ModelContextId{0}, DeviceId::cpu()), std::invalid_argument);
    EXPECT_THROW((void)makeDSparkWeightPlan(manifest, id, DeviceId::rocm(0)), std::invalid_argument);
}

TEST(DeepSeekV4DSparkWeightPlan, ColdPairedBOMCountsRetainedWeightsAndOnlyOneLocalStagingPhase)
{
    using namespace deepseek4;
    const PairFiles pair;
    ModelLoader main;
    main.setUseMmap(true);
    main.setPayloadAccessPattern(ModelPayloadAccessPattern::SparseSelection);
    ASSERT_TRUE(main.loadModel(pair.target()));
    ModelLoader inactive;
    ASSERT_TRUE(inactive.loadModel(pair.target()));
    const SharedPredictorGGUFSource source(pair.sidecar());
    inactive.bindSharedPredictor(source, SharedPredictorMaterialization::Inactive);
    EXPECT_THROW((void)DSparkPairedWeightRequirements::declare(inactive, DeviceId::cpu()), std::logic_error);
    main.bindSharedPredictor(source, SharedPredictorMaterialization::Active);

    constexpr size_t capacity = 1u << 28;
    constexpr auto primary = PhysicalMemoryOwner::PrimaryModelWeights;
    constexpr auto additional = PhysicalMemoryOwner::AdditionalModelWeights;
    constexpr auto staging = PhysicalMemoryOwner::WeightLoadStaging;
    const PhysicalMemoryResource host{.world_rank = 2, .device = DeviceId::cpu(),
        .total_bytes = capacity, .admission_available_bytes = capacity};
    const PhysicalMemoryResource other{.world_rank = 7, .device = DeviceId::cpu(),
        .total_bytes = capacity, .admission_available_bytes = capacity};
    const PhysicalMemoryResource gpu{.world_rank = 2, .device = DeviceId::cuda(0),
        .total_bytes = capacity, .admission_available_bytes = capacity};

    for (const auto &execution : {host, gpu})
    {
        const auto allocator = PhysicalMemoryAllocatorIdentity{execution.world_rank, execution.device};
        const auto hostId = PhysicalMemoryAllocatorIdentity{host.world_rank, host.device};
        const auto otherId = PhysicalMemoryAllocatorIdentity{other.world_rank, other.device};
        const auto paired = DSparkPairedWeightRequirements::declare(main, execution.device);
        EXPECT_EQ(paired.weightPlan().strategy().devices, (std::vector<DeviceId>{execution.device}));
        EXPECT_EQ(paired.weightPlan().size(), paired.draftLoader().tensorCount());
        EXPECT_GT(paired.retainedBytes(), 0u);
        EXPECT_EQ(paired.deviceStagingBytes() == 0, execution.device.is_cpu());

        PhysicalMemoryPlanBuilder baseline;
        baseline.add(execution, primary, 4096);
        baseline.add(host, staging, 1024);
        baseline.add(other, staging, 2048);
        if (execution.device.is_cuda()) baseline.add(execution, staging, 3072);
        const auto target = baseline.build();
        const auto joined = paired.extendColdPlan(target, allocator, hostId).build();
        ASSERT_NE(joined.find(allocator), nullptr);
        EXPECT_EQ(joined.find(allocator)->bytes(primary), 4096u);
        EXPECT_EQ(joined.find(allocator)->bytes(additional), paired.retainedBytes());
        EXPECT_EQ(target.find(allocator)->bytes(additional), 0u);
        ASSERT_NE(joined.find(hostId), nullptr);
        EXPECT_EQ(joined.find(hostId)->bytes(staging), std::max<size_t>(1024, paired.hostStagingBytes()));
        if (execution.device.is_cuda())
            EXPECT_EQ(joined.find(allocator)->bytes(staging), std::max<size_t>(3072, paired.deviceStagingBytes()));
        ASSERT_NE(joined.find(otherId), nullptr);
        EXPECT_EQ(joined.find(otherId)->bytes(staging), 2048u);
        EXPECT_THROW((void)paired.extendColdPlan(joined, allocator, hostId), std::invalid_argument);
        EXPECT_THROW((void)paired.extendColdPlan(target, allocator, otherId), std::invalid_argument);
    }
}

TEST(DeepSeekV4DSparkWeightPlan, CommittedCPUContextRetainsPreparedOwnerAndWritesOnlyLiveSlots)
{
    using namespace deepseek4;
    const PairFiles pair(false, PairFiles::Content::ContextProjection);
    ModelContextConfig config;
    config.shared_predictor.emplace(pair.sidecar());
    config.predictor_materialization = SharedPredictorMaterialization::Active;
    config.payload_access_pattern = ModelPayloadAccessPattern::SparseSelection;
    auto model = ModelContext::create(pair.target(), config);
    ASSERT_TRUE(model);
    const auto device = DeviceId::cpu();
    const auto quote = DSparkPairedWeightRequirements::declare(model->concreteLoader(), device);
    constexpr size_t capacity = 1u << 28;
    const PhysicalMemoryResource resource{.world_rank = 0, .device = device,
        .total_bytes = capacity, .admission_available_bytes = capacity};
    const PhysicalMemoryAllocatorIdentity allocator{resource.world_rank, device};
    constexpr auto primary = PhysicalMemoryOwner::PrimaryModelWeights;
    constexpr auto retained = PhysicalMemoryOwner::AdditionalModelWeights;
    constexpr auto staging = PhysicalMemoryOwner::WeightLoadStaging;
    constexpr auto arenaOwner = PhysicalMemoryOwner::ActivationArena;
    auto roots = makeDSparkCommittedContextWorkspace(quote.manifest(), device);
    const auto layout = quote.manifest().contextLayout();
    const GraphArenaStorageEntry ringRoot{BufferId::DSPARK_RING,
        {.name = bufferIdName(BufferId::DSPARK_RING), .role = BufferRole::INOUT,
         .shape = {1, layout.ringBytes() / sizeof(std::int32_t)}, .tensor_type = BufferTensorType::INT32, .device = device}};
    auto targetPlan = PhysicalMemoryPlanBuilder{}.add(resource, primary, 4096).add(resource, staging, 4096);
    for (const auto &root : roots)
        targetPlan.add(resource, arenaOwner, CPUTensorStorageDeclaration::fromDescriptor(root.descriptor, arenaOwner).physicalBytes());
    targetPlan.add(resource, arenaOwner, CPUTensorStorageDeclaration::fromDescriptor(ringRoot.descriptor, arenaOwner).physicalBytes());
    targetPlan.add(resource, PhysicalMemoryOwner::ExecutionWorkspace, 8u << 20);
    const auto joined = quote.extendColdPlan(targetPlan.build(), allocator, allocator).build();
    const auto memory = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(joined), 0);
    const auto ordinary = model->concreteWeightManager();
    ASSERT_NE(ordinary, nullptr);
    ordinary->installPhysicalMemoryAuthority(memory);
    EXPECT_THROW((void)DeepSeekV4DSparkPreparedSidecar::materializeCPU(model, quote, device, memory), std::logic_error);
    EXPECT_EQ(memory->remainingAdmittedNewAllocationBytes(device, retained), quote.retainedBytes());

    const ModelContextId targetId{356};
    WeightPlan target({.mode = WeightInferenceMode::SingleDevice, .model_id = targetId, .devices = {device}}, primary);
    target.add(WeightRequirement{.canonical_name = "output_norm.weight", .source_name = "output_norm.weight",
        .role = WeightRole::DeepSeekV4Operator, .target_device = device, .lookup_device = device,
        .host_policy = WeightHostPolicy::RequiredForCPUExecution, .expected_prepared_kind = PreparedWeightKind::CPUResidentTensor});
    ordinary->setPreparedWeightStore(std::make_shared<PreparedWeightStore>(targetId));
    const auto mainWeights = ordinary->materialize(target);
    ASSERT_TRUE(ordinary->prepareWeightsForDevice(mainWeights, device, false));
    const auto targetRemaining = memory->remainingAdmittedNewAllocationBytes(device, primary);
    EXPECT_LT(targetRemaining, 4096u);
    {
        auto sidecar = std::make_shared<const DeepSeekV4DSparkPreparedSidecar>(
            DeepSeekV4DSparkPreparedSidecar::materializeCPU(model, quote, device, memory));
        EXPECT_EQ(memory->remainingAdmittedNewAllocationBytes(device, primary), targetRemaining);
        EXPECT_EQ(memory->remainingAdmittedNewAllocationBytes(device, retained), 0u);
        EXPECT_EQ(memory->remainingAdmittedNewAllocationBytes(device, staging), joined.find(allocator)->bytes(staging));
        const auto &fc = sidecar->global(DSparkGlobalWeight::MainProjection);
        ASSERT_TRUE(fc.prepared);
        EXPECT_EQ(fc.identity.model_id, quote.weightPlan().strategy().model_id);
        EXPECT_NE(fc.identity.model_id, targetId);
        auto &gemm = sidecar->globalGemm(DSparkGlobalWeight::MainProjection);
        EXPECT_EQ(&sidecar->globalGemm(DSparkGlobalWeight::MainProjection), &gemm);
        EXPECT_EQ(sidecar->stage(0, DSparkStageWeight::KV).identity.canonical_name, "blk.0.attn_kv.weight");
        EXPECT_THROW(sidecar->stage(quote.manifest().stages(), DSparkStageWeight::KV), std::out_of_range);
        EXPECT_THROW(sidecar->global(DSparkGlobalWeight::TargetEmbedding), std::invalid_argument);
        EXPECT_THROW(sidecar->globalGemm(DSparkGlobalWeight::MainNorm), std::invalid_argument);

        initCPUBackend(-1);
        MPIContext mpi(0, 1);
        TensorFactory factory(mpi);
        BufferArena arena({.factory = &factory, .physical_memory_authority = memory});
        for (const auto &root : roots) ASSERT_TRUE(arena.registerBuffer(root.id, root.descriptor));
        ASSERT_TRUE(arena.registerBuffer(ringRoot.id, ringRoot.descriptor));
        ASSERT_TRUE(arena.allocate());
        const auto tensor = [&](BufferId id) -> TensorBase & { return dynamic_cast<TensorBase &>(*arena.getTensor(id)); };
        const auto initialize = [&](BufferId id, std::uint8_t fill) {
            auto &t = tensor(id);
            std::memset(t.raw_mutable_data(), fill, t.size_bytes());
            arena.markWritten(id, device, nullptr);
        };
        initialize(BufferId::DSPARK_CONTEXT_CAPTURE, 0);
        const auto captureWidth = quote.manifest().captureWidth();
        auto *capture = static_cast<float *>(tensor(BufferId::DSPARK_CONTEXT_CAPTURE).raw_mutable_data());
        std::fill_n(capture, captureWidth, 1.f);
        std::fill_n(capture + captureWidth, captureWidth, -1.f);
        arena.markWritten(BufferId::DSPARK_CONTEXT_CAPTURE, device, nullptr);
        initialize(BufferId::DSPARK_RING, 0xA5);
        const std::array<std::int32_t, 2> positions{layout.window() - 1, layout.window()};
        const DSparkContextAppendArena operands{
            {tensor(BufferId::DSPARK_CONTEXT_CAPTURE), BufferId::DSPARK_CONTEXT_CAPTURE},
            {tensor(BufferId::DSPARK_CONTEXT_PROJECTED), BufferId::DSPARK_CONTEXT_PROJECTED},
            {tensor(BufferId::DSPARK_CONTEXT_LATENT), BufferId::DSPARK_CONTEXT_LATENT},
            Qwen4ExpNativeIntInput{device, positions.data(), positions.size()},
            {tensor(BufferId::DSPARK_RING), BufferId::DSPARK_RING}};
        WorkspaceAllocator workspace(memory);
        ComputeGraph graph;
        EXPECT_THROW((void)DSparkCPUCommittedContextGraph::append(graph, std::nullopt, "invalid", sidecar, 0, operands),
            std::invalid_argument);
        graph.setTerminalNode(DSparkCPUCommittedContextGraph::append(graph, std::nullopt, "fixture", sidecar, 2, operands));
        const std::weak_ptr lifetime(sidecar);
        sidecar.reset();
        ASSERT_FALSE(lifetime.expired());
        ASSERT_TRUE(workspace.allocateForGraphFamily(graph, WorkspaceGraphParticipantRole::Prefill, {},
            {.max_seq_len = layout.window(), .serial_family_max_rows = layout.window(),
             .serial_family_max_compact_rows = layout.window(), .n_heads = 4, .head_dim = 128,
             .d_model = 64, .vocab_size = 32, .graph_family_policy = WorkspaceGraphFamilyPolicy::SerialDeviceFamilyLargestParticipant}));
        DeviceGraphExecutor executor;
        executor.setArena(&arena);
        const auto context = IDeviceContext::create(device, 1);
        ASSERT_NE(context, nullptr);
        ASSERT_TRUE(executor.execute(graph, context.get()));
        const auto format = quote.manifest().kvFormat();
        const auto eps = quote.manifest().normEps();
        const float fcNorm = 1.f / std::sqrt(1.f + eps);
        const float kvNorm = 1.f / std::sqrt(static_cast<float>(double(fcNorm) * fcNorm) + eps);
        std::vector<float> latent(format.headDim);
        std::vector<std::uint8_t> record(layout.entryBytes());
        std::vector<std::uint8_t> expected(layout.ringBytes(), 0xA5);
        for (std::size_t row = 0; row < positions.size(); ++row)
        {
            // Both serialized projections are identity/repetition, so every
            // coordinate has the row's sign after the two RMS norms.
            std::ranges::fill(latent, (row == 0 ? fcNorm : -fcNorm) * kvNorm);
            math::rotateTail(latent.data(), format.headDim, quote.manifest().rope(), positions[row], false);
            qat::packKVEntry(format, latent.data(), record.data());
            for (std::size_t stage = 0; stage < quote.manifest().stages(); ++stage)
                std::ranges::copy(record, expected.begin() + layout.offset(stage, positions[row]));
        }
        EXPECT_EQ(std::memcmp(tensor(BufferId::DSPARK_RING).raw_data(), expected.data(), expected.size()), 0);
    }
    EXPECT_EQ(memory->remainingAdmittedNewAllocationBytes(device, retained), quote.retainedBytes());
    EXPECT_EQ(memory->remainingAdmittedNewAllocationBytes(device, primary), targetRemaining);
}

TEST(DeepSeekV4DSparkWeightPlan, PreparedCPUProposalUsesOriginalTargetAndRealizedMarkovPredecessor)
{
    using namespace deepseek4;
    using B = BufferId;
    const PairFiles pair(false, PairFiles::Content::DraftBlock);
    ModelContextConfig config;
    config.shared_predictor.emplace(pair.sidecar());
    config.predictor_materialization = SharedPredictorMaterialization::Active;
    config.payload_access_pattern = ModelPayloadAccessPattern::SparseSelection;
    auto model = ModelContext::create(pair.target(), config);
    ASSERT_TRUE(model);
    const auto device = DeviceId::cpu();
    const auto quote = DSparkPairedWeightRequirements::declare(model->concreteLoader(), device);
    const auto &m = quote.manifest();
    const auto layout = m.contextLayout();
    const auto attention = makeDSparkCPUDraftAttentionWorkspace(m, device);
    const auto ffn = makeDSparkCPUDraftFFNWorkspace(m, device);
    const DSparkDraftHeadPolicy sampling{2, 1.f, 1.f};
    const auto head = makeDSparkCPUProposalWorkspace(m, device, sampling.topK);
    auto inventory = std::vector<GraphArenaStorageEntry>(attention.begin(), attention.end());
    inventory.insert(inventory.end(), ffn.begin(), ffn.end());
    inventory.insert(inventory.end(), head.begin(), head.end());
    const GraphArenaStorageEntry ringRoot{B::DSPARK_RING,
        {.name = bufferIdName(B::DSPARK_RING), .role = BufferRole::INOUT,
         .shape = {1, layout.ringBytes() / sizeof(std::int32_t)}, .tensor_type = BufferTensorType::INT32, .device = device}};
    const PhysicalMemoryResource resource{.world_rank = 0, .device = device,
        .total_bytes = 16u << 20, .admission_available_bytes = 16u << 20};
    const PhysicalMemoryAllocatorIdentity allocator{resource.world_rank, device};
    constexpr auto primary = PhysicalMemoryOwner::PrimaryModelWeights;
    constexpr auto arenaOwner = PhysicalMemoryOwner::ActivationArena;
    PhysicalMemoryPlanBuilder plan;
    plan.add(resource, primary, 64u << 10).add(resource, PhysicalMemoryOwner::WeightLoadStaging, 64u << 10)
        .add(resource, PhysicalMemoryOwner::ExecutionWorkspace, 8u << 20);
    for (const auto &entry : inventory)
        plan.add(resource, arenaOwner, CPUTensorStorageDeclaration::fromDescriptor(entry.descriptor, arenaOwner).physicalBytes());
    plan.add(resource, arenaOwner, CPUTensorStorageDeclaration::fromDescriptor(ringRoot.descriptor, arenaOwner).physicalBytes());
    const auto memory = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(
        quote.extendColdPlan(plan.build(), allocator, allocator).build()), 0);

    const auto ordinary = model->concreteWeightManager();
    ASSERT_NE(ordinary, nullptr);
    ordinary->installPhysicalMemoryAuthority(memory);
    const ModelContextId targetId{356};
    WeightPlan target({.mode = WeightInferenceMode::SingleDevice, .model_id = targetId, .devices = {device}}, primary);
    using G = DSparkGlobalWeight;
    for (const auto role : {G::TargetEmbedding, G::TargetOutput})
    {
        const auto &name = m.global(role).tensor.name;
        const bool lookup = role == G::TargetEmbedding;
        target.add(WeightRequirement{.canonical_name = name, .source_name = name,
            .role = lookup ? WeightRole::Embedding : WeightRole::LMHead, .target_device = device, .lookup_device = device,
            .bypass_tensor_parallel = true, .host_policy = WeightHostPolicy::RequiredForCPUExecution,
            .expected_prepared_kind = lookup ? PreparedWeightKind::CPUResidentTensor : PreparedWeightKind::CpuPackedGemm});
    }
    ordinary->setPreparedWeightStore(std::make_shared<PreparedWeightStore>(targetId));
    const auto targetWeights = ordinary->materialize(target);
    ASSERT_TRUE(ordinary->prepareWeightsForDevice(targetWeights, device, false));
    auto sidecar = std::make_shared<const DeepSeekV4DSparkPreparedSidecar>(
        DeepSeekV4DSparkPreparedSidecar::materializeCPU(model, quote, device, memory));

    initCPUBackend(-1);
    MPIContext mpi(0, 1);
    TensorFactory factory(mpi);
    BufferArena arena({.factory = &factory, .physical_memory_authority = memory});
    for (const auto &entry : inventory) ASSERT_TRUE(arena.registerBuffer(entry.id, entry.descriptor));
    ASSERT_TRUE(arena.registerBuffer(ringRoot.id, ringRoot.descriptor));
    ASSERT_TRUE(arena.allocate());
    const auto tensor = [&](B id) -> TensorBase & { return dynamic_cast<TensorBase &>(*arena.getTensor(id)); };
    const auto upload = [&](B id, std::span<const std::byte> bytes) {
        ASSERT_EQ(bytes.size(), tensor(id).size_bytes());
        std::memcpy(tensor(id).raw_mutable_data(), bytes.data(), bytes.size());
        arena.markWritten(id, device, nullptr);
    };
    WorkspaceAllocator workspace(memory);
    std::int32_t frontier = 0, anchor = 0;
    const std::uint64_t seed = 42;
    EXPECT_THROW((void)DSparkCPUProposalGraph::build(sidecar, targetWeights, {&frontier, &anchor, nullptr}, sampling, arena),
        std::invalid_argument);
    auto graph = DSparkCPUProposalGraph::build(sidecar, targetWeights, {&frontier, &anchor, &seed}, sampling, arena);
    auto greedy = DSparkCPUProposalGraph::build(sidecar, targetWeights, {&frontier, &anchor, nullptr},
        DSparkDraftHeadPolicy::greedy(), arena);
    EXPECT_THROW((void)DSparkCPUProposalGraph::build(sidecar, targetWeights, {&frontier, &anchor, &seed},
        {1, 1.f, 1.f, DSparkDraftSelection::Stochastic}, arena), std::invalid_argument);
    EXPECT_EQ(graph.terminalNode(), "dspark.head.row" + std::to_string(m.blockSize() - 1) + ".publish");
    const std::weak_ptr lifetime(sidecar);
    sidecar.reset();
    ASSERT_FALSE(lifetime.expired());
    const auto &g = m.block();
    const auto format = m.kvFormat();
    const int envelope = std::max(m.blockSize(), m.window());
    ASSERT_TRUE(workspace.allocateForGraphFamily(graph, WorkspaceGraphParticipantRole::Prefill,
        {{.graph = &greedy, .role = WorkspaceGraphParticipantRole::Prefill}},
        {.max_seq_len = envelope, .serial_family_max_rows = envelope,
         .serial_family_max_compact_rows = envelope, .n_heads = g.heads, .head_dim = format.headDim,
         .d_model = m.hidden(), .vocab_size = g.vocab,
         .graph_family_policy = WorkspaceGraphFamilyPolicy::SerialDeviceFamilyLargestParticipant}));
    DeviceGraphExecutor executor;
    executor.setArena(&arena);
    const auto context = IDeviceContext::create(device, 1);
    ASSERT_NE(context, nullptr);

    const auto rows = m.blockSize();
    std::vector<std::int32_t> positions(rows);
    std::vector<float> trunk(static_cast<std::size_t>(rows) * g.hcWidth, 1.f);
    const auto readF = [&](B id) { return static_cast<const float *>(tensor(id).raw_data()); };
    std::vector<float> expected(static_cast<std::size_t>(rows) * g.queryWidth);
    const std::vector<float> sinks(g.heads, 0.f);
    const std::vector<float> key(format.headDim, 0.125f);
    std::vector<float> decoded(static_cast<std::size_t>(m.window()) * format.headDim);
    std::vector<std::uint8_t> ring(layout.ringBytes());
    // Independent SplitMix64 tape: seed 42, Markov domain, purpose 0;
    // values are unsigned 24-bit thresholds before scaling to [0,1).
    constexpr std::array draw7{725457, 12530713, 15967169, 16202737, 12317104};
    constexpr std::array draw1{4452206, 1883831, 12635645, 2842424, 16490194};
    ASSERT_EQ(rows, static_cast<int>(draw7.size()));
    bool sawSecond = false;
    for (const auto &[position, first] : std::array<std::pair<int, int>, 3>{{{7, 3}, {1, 11}, {7, 3}}})
    {
        frontier = position;
        anchor = first;
        SCOPED_TRACE(frontier);
        std::iota(positions.begin(), positions.end(), frontier);
        std::ranges::fill(ring, 0xff);
        for (int slot = 0; slot < std::min(frontier, m.window()); ++slot)
            qat::packKVEntry(format, key.data(), ring.data() + slot * layout.entryBytes());
        upload(B::DSPARK_RING, std::as_bytes(std::span(ring)));
        ASSERT_TRUE(executor.execute(graph, context.get()));
        EXPECT_EQ(std::memcmp(tensor(B::DSPARK_RING).raw_data(), ring.data(), ring.size()), 0);
        EXPECT_NE(std::memcmp(tensor(B::DSPARK_TRUNK).raw_data(), trunk.data(), trunk.size() * sizeof(float)), 0);
        // The separate recorded kernel replay owns numerical correctness. Here
        // compare the graph's pointer/position handoff at the producer seam.
        runCPUDeepSeekV4DSparkBlockAttention({.blockRows = rows, .heads = g.heads, .format = format, .window = m.window(),
            .scale = 1.f / std::sqrt(static_cast<float>(format.headDim)), .rope = m.rope(), .positions = positions.data(),
            .query = readF(B::DSPARK_QUERY), .blockKV = readF(B::DSPARK_KV), .ring = ring.data(),
            .sinks = sinks.data(), .output = expected.data()}, decoded);
        EXPECT_EQ(std::memcmp(tensor(B::DSPARK_ATTN).raw_data(), expected.data(), expected.size() * sizeof(float)), 0);
        const auto *ids = readF(B::DSPARK_ROUTE_IDS), *weights = readF(B::DSPARK_ROUTE_WEIGHTS);
        const auto *routed = readF(B::DSPARK_ROUTED), *shared = readF(B::DSPARK_SHARED), *merged = readF(B::DSPARK_COMBINED);
        ASSERT_EQ(g.selectedExperts, 2);
        for (int row = 0; row < rows; ++row)
        {
            EXPECT_EQ(ids[row * 2], 3.f);
            EXPECT_EQ(ids[row * 2 + 1], 2.f);
            EXPECT_GT(weights[row * 2], 0.f);
            EXPECT_GT(weights[row * 2 + 1], 0.f);
            EXPECT_NEAR(weights[row * 2] + weights[row * 2 + 1], g.routeScale, 1.e-6f);
        }
        EXPECT_GT(routed[0], 0.f);
        EXPECT_GT(shared[0], 0.f);
        for (int i = 0; i < rows * m.hidden(); ++i) EXPECT_EQ(merged[i], routed[i] + shared[i]);
        const auto readI = [&](B id) { return static_cast<const std::int32_t *>(tensor(id).raw_data()); };
        const auto *input = readI(B::DSPARK_BLOCK_IDS), *support = readI(B::DSPARK_SUPPORT), *proposal = readI(B::DSPARK_PROPOSALS);
        const auto *probabilities = readF(B::DSPARK_PROBABILITY), *confidence = readF(B::DSPARK_CONFIDENCE);
        const double firstMass = 1.0 / (1.0 + std::exp(-0.25));
        int previous = first;
        for (int row = 0; row < rows; ++row)
        {
            EXPECT_EQ(input[row], row == 0 ? first : m.noiseToken());
            EXPECT_EQ(readI(B::DSPARK_POSITIONS)[row], positions[row]);
            const int a = (previous + 1) % m.markovRank(), b = (previous + 2) % m.markovRank();
            EXPECT_EQ(support[2 * row], a);
            EXPECT_EQ(support[2 * row + 1], b);
            EXPECT_NEAR(probabilities[2 * row], firstMass, 2.e-6);
            EXPECT_NEAR(probabilities[2 * row + 1], 1.0 - firstMass, 2.e-6);
            EXPECT_EQ(confidence[row], 1.f);
            const auto draw = (position == 7 ? draw7[row] : draw1[row]) / 16777216.0;
            previous = draw < firstMass ? a : b;
            sawSecond |= previous == b;
            EXPECT_EQ(proposal[row], previous);
        }
        // Both admitted modes reuse the same physical K=2 backing. Greedy
        // must not write the inactive second slot or read a stochastic seed.
        const std::vector<std::int32_t> guardIds(2 * rows, -431);
        const std::vector<float> guardMass(2 * rows, -431.f);
        upload(B::DSPARK_SUPPORT, std::as_bytes(std::span(guardIds)));
        upload(B::DSPARK_PROBABILITY, std::as_bytes(std::span(guardMass)));
        ASSERT_TRUE(executor.execute(greedy, context.get()));
        EXPECT_EQ(std::memcmp(tensor(B::DSPARK_RING).raw_data(), ring.data(), ring.size()), 0);
        previous = first;
        for (int row = 0; row < rows; ++row)
        {
            previous = (previous + 1) % m.markovRank();
            EXPECT_EQ(proposal[row], previous);
            EXPECT_EQ(support[2 * row], previous);
            EXPECT_EQ(probabilities[2 * row], 1.f);
            EXPECT_EQ(support[2 * row + 1], guardIds[2 * row + 1]);
            EXPECT_EQ(probabilities[2 * row + 1], guardMass[2 * row + 1]);
        }
    }
    EXPECT_TRUE(sawSecond);
}

namespace
{
/** @brief Name the fixture's already published native trunk. */
class FixtureFFNFrontier final : public IComputeStage
{
public:
    /** @param device Exact CPU participant owning the test trunk. */
    explicit FixtureFFNFrontier(DeviceId device) : IComputeStage(device) {}
    /** @brief Join the original fixture's input publication without fabricating a trunk. */
    bool execute(IDeviceContext *ctx) override { return ensureContext(ctx, "fixture FFN output"); }
    /** @return External fixture input category. */
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    /** @return Original graph predecessor label. */
    std::string name() const override { return "fixture_ffn_output"; }
    /** @return Only locally bound CPU execution. */
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::CPU; }
    /** @return Original externally published trunk. */
    StageBufferContract bufferContract() const override
    { return StageBufferContract::build().addInput(BufferId::HIDDEN_STATE, "FP32"); }
protected:
    /** @return No runtime observations. */
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
};
}

TEST(DeepSeekV4DSparkWeightPlan, CPUExactTargetStorageRejectsMissingWrongAndAliasedRoots)
{
    using namespace deepseek4;
    using B = BufferId;
    auto model = deepSeekV4MetadataFixture();
    const auto draft = draftDirectory(model);
    const DeepSeekV4DSparkManifest manifest(model, draft);
    const DeepSeekV4Config target(model);
    const auto device = DeviceId::cpu();
    constexpr int width = 3, contextLimit = 256;
    EXPECT_THROW((void)DSparkCPUExactTargetStorage(manifest, target, device, contextLimit, 0), std::invalid_argument);
    EXPECT_THROW((void)DSparkCPUExactTargetStorage(manifest, target, device, contextLimit, manifest.window() + 1), std::invalid_argument);
    EXPECT_THROW((void)DSparkCPUExactTargetStorage(manifest, target, DeviceId::cuda(0), contextLimit, width), std::invalid_argument);
    const DSparkCPUExactTargetStorage storage(manifest, target, device, contextLimit, width);
    ASSERT_EQ(storage.pending()->geometry().maxRows, width);
    ASSERT_EQ(storage.pending()->bankLayout().contextLimit(), contextLimit);
    std::vector<GraphArenaStorageEntry> roots(storage.pending()->entries().begin(), storage.pending()->entries().end());
    roots.insert(roots.end(), storage.operands().begin(), storage.operands().end());
    EXPECT_EQ(storage.operands().back().descriptor.shape, (std::vector<std::size_t>{width, static_cast<std::size_t>(target.vocab())}));
    initCPUBackend(-1);
    MPIContext mpi(0, 1);
    TensorFactory factory(mpi);
    constexpr auto owner = PhysicalMemoryOwner::ActivationArena;
    const PhysicalMemoryResource resource{.world_rank = 0, .device = device,
        .total_bytes = 16u << 20, .admission_available_bytes = 16u << 20};
    enum class Layout { Exact, MissingPosition, ShortLogits, AliasedPositions };
    for (const auto layout : {Layout::Exact, Layout::MissingPosition, Layout::ShortLogits, Layout::AliasedPositions})
    {
        SCOPED_TRACE(static_cast<int>(layout));
        PhysicalMemoryPlanBuilder plan;
        auto actual = roots;
        for (auto &entry : actual)
        {
            if (layout == Layout::ShortLogits && entry.id == B::ALL_POSITION_LOGITS) --entry.descriptor.shape[0];
            plan.add(resource, owner, CPUTensorStorageDeclaration::fromDescriptor(entry.descriptor, owner).physicalBytes());
        }
        auto memory = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
        BufferArena aliasOwner({.factory = &factory, .physical_memory_authority = memory});
        BufferArena arena({.factory = &factory, .physical_memory_authority = memory});
        if (layout == Layout::AliasedPositions)
        {
            // Alias-group metadata alone does not force the legacy CPU arena
            // to share backing. Import the same admitted physical root twice.
            ASSERT_TRUE(aliasOwner.registerBuffer(B::MTP_VERIFIER_INPUT_TOKENS, storage.operands().front().descriptor));
            ASSERT_TRUE(aliasOwner.allocate());
            auto shared = dynamic_cast<TensorBase &>(*aliasOwner.getTensor(B::MTP_VERIFIER_INPUT_TOKENS)).shared_from_this();
            ASSERT_TRUE(arena.registerExternalBuffer(B::MTP_VERIFIER_INPUT_TOKENS, shared));
            ASSERT_TRUE(arena.registerExternalBuffer(B::MTP_VERIFIER_POSITION_IDS, shared));
        }
        for (const auto &entry : actual)
        {
            if ((layout == Layout::MissingPosition && entry.id == B::MTP_VERIFIER_POSITION_IDS) ||
                arena.isRegistered(entry.id))
                continue;
            ASSERT_TRUE(arena.registerBuffer(entry.id, entry.descriptor));
        }
        EXPECT_THROW(storage.requireMaterialized(arena), std::invalid_argument);
        ASSERT_TRUE(arena.allocate());
        if (layout == Layout::AliasedPositions)
            ASSERT_EQ(arena.getTensor(B::MTP_VERIFIER_POSITION_IDS)->raw_data(), arena.getTensor(B::MTP_VERIFIER_INPUT_TOKENS)->raw_data());
        if (layout == Layout::Exact) EXPECT_NO_THROW(storage.requireMaterialized(arena));
        else EXPECT_THROW(storage.requireMaterialized(arena), std::invalid_argument);
    }
}

TEST(DeepSeekV4DSparkWeightPlan, CPUCanonicalStorageBindsItsExactPMAAndRetiresTypedControls)
{
    using namespace deepseek4;
    auto model = deepSeekV4MetadataFixture();
    const auto draft = draftDirectory(model);
    const DeepSeekV4DSparkManifest manifest(model, draft);
    const DeepSeekV4Config target(model);
    const auto device = DeviceId::cpu();
    constexpr int context = 256, qSupport = 2, pSupport = 4;
    constexpr auto owner = PhysicalMemoryOwner::ActivationArena;
    const PhysicalMemoryResource resource{.world_rank = 0, .device = device,
        .total_bytes = 16u << 20, .admission_available_bytes = 16u << 20};
    initCPUBackend(-1);
    MPIContext mpi(0, 1);
    TensorFactory factory(mpi);
    for (const int width : {1, 3})
    {
        SCOPED_TRACE(width);
        const DSparkCPUCanonicalStorage storage(manifest, target, device, context, width, qSupport, pSupport);
        const auto bytes = storage.activationBytes();
        std::size_t arenaBytes = 0;
        std::set<BufferId> unique;
        for (const auto &entry : storage.entries())
        {
            EXPECT_TRUE(unique.insert(entry.id).second) << bufferIdName(entry.id);
            arenaBytes += CPUTensorStorageDeclaration::fromDescriptor(entry.descriptor, owner).physicalBytes();
        }
        ASSERT_GT(bytes, arenaBytes);
        PhysicalMemoryPlanBuilder plan;
        plan.add(resource, owner, bytes);
        auto certificate = std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build());
        auto pma = std::make_shared<PhysicalMemoryAuthority>(certificate, 0);
        auto foreign = std::make_shared<PhysicalMemoryAuthority>(std::move(certificate), 0);
        {
            BufferArena arena({.factory = &factory, .physical_memory_authority = pma});
            storage.registerIn(arena);
            const auto count = arena.registeredCount();
            EXPECT_THROW(storage.registerIn(arena), std::invalid_argument);
            EXPECT_EQ(arena.registeredCount(), count);
            ASSERT_TRUE(arena.allocate());
            EXPECT_EQ(pma->remainingAdmittedNewAllocationBytes(device, owner), bytes - arenaBytes);
            EXPECT_THROW((void)storage.bind(arena, foreign), std::invalid_argument);
            EXPECT_EQ(foreign->remainingAdmittedNewAllocationBytes(device, owner), bytes);
            {
                const auto binding = storage.bind(arena, pma);
                const auto view = binding.operands();
                EXPECT_TRUE(pma->rankComplete());
                EXPECT_EQ(view.targetInput.capacityRows, width);
                EXPECT_EQ(view.response.responseCapacity, context);
                EXPECT_EQ(view.logits.size(), static_cast<std::size_t>(width * target.vocab()));
                EXPECT_EQ(view.targetIds.size(), static_cast<std::size_t>(width * pSupport));
                EXPECT_EQ(view.targetMass.size(), view.targetIds.size());
                EXPECT_EQ(view.draft.support, qSupport);
                EXPECT_EQ(view.comparisons.size(), static_cast<std::size_t>(width - 1));
                EXPECT_EQ(view.transaction.seed, 0u);
                view.transaction.seed = 42;
                *view.response.anchor = 8;
                EXPECT_EQ(binding.operands().transaction.seed, 42u);
                EXPECT_EQ(*binding.operands().response.anchor, 8);
            }
            EXPECT_EQ(pma->remainingAdmittedNewAllocationBytes(device, owner), bytes - arenaBytes);
        }
        EXPECT_EQ(pma->remainingAdmittedNewAllocationBytes(device, owner), bytes);
    }
}

TEST(DeepSeekV4DSparkWeightPlan, CPUHCTapePublishesOnlySelectedLayersAndLiveSuffix)
{
    using namespace deepseek4;
    using B = BufferId;
    auto target = deepSeekV4MetadataFixture();
    const auto draft = draftDirectory(target);
    const DeepSeekV4DSparkManifest m(target, draft);
    const auto device = DeviceId::cpu();
    const int rows = m.window() + 3, hc = 4, hidden = m.hidden();
    const auto root = [&](B id, int n, int width) -> GraphArenaStorageEntry {
        return {id, {.name = bufferIdName(id), .role = BufferRole::INOUT,
            .shape = {static_cast<std::size_t>(n), static_cast<std::size_t>(width)},
            .tensor_type = BufferTensorType::FP32, .device = device}};
    };
    const std::array entries{root(B::HIDDEN_STATE, rows, hc * hidden), root(B::DSPARK_CONTEXT_CAPTURE, m.window(), m.captureWidth())};
    const PhysicalMemoryResource resource{.world_rank = 0, .device = device,
        .total_bytes = 16u << 20, .admission_available_bytes = 16u << 20};
    PhysicalMemoryPlanBuilder plan;
    constexpr auto owner = PhysicalMemoryOwner::ActivationArena;
    for (const auto &entry : entries)
        plan.add(resource, owner, CPUTensorStorageDeclaration::fromDescriptor(entry.descriptor, owner).physicalBytes());
    auto memory = std::make_shared<PhysicalMemoryAuthority>(std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    initCPUBackend(-1);
    MPIContext mpi(0, 1);
    TensorFactory factory(mpi);
    BufferArena arena({.factory = &factory, .physical_memory_authority = memory});
    for (const auto &entry : entries) ASSERT_TRUE(arena.registerBuffer(entry.id, entry.descriptor));
    ASSERT_TRUE(arena.allocate());
    const auto view = [&](B id) { return Qwen4ExpFloatBinding(dynamic_cast<TensorBase &>(*arena.getTensor(id)), id); };
    const auto trunk = view(B::HIDDEN_STATE), tape = view(B::DSPARK_CONTEXT_CAPTURE);
    auto *trunkData = static_cast<float *>(trunk.tensor->raw_mutable_data());
    auto *tapeData = static_cast<float *>(tape.tensor->raw_mutable_data());
    const auto layers = m.targetLayers();
    ASSERT_TRUE(std::ranges::equal(layers, std::array{0, 2})); // GGUF boundaries are one past the selected layer.
    std::int32_t live = 0;
    const Qwen4ExpNativeIntInput count{device, &live, 1};
    ComputeGraph graph;
    graph.addNode("input", std::make_unique<FixtureFFNFrontier>(device), device);
    graph.setTerminalNode("input");
    ASSERT_EQ(appendDSparkCPUTargetHCCapture(graph, 1, m, device, rows, hc, DSparkCPUCaptureRows::CommittedSuffix,
        trunk, tape, count), "input");
    EXPECT_THROW((void)appendDSparkCPUTargetHCCapture(graph, layers[0], m, device, rows, hc,
        DSparkCPUCaptureRows::FixedRows, trunk, tape), std::invalid_argument);
    const auto node = appendDSparkCPUTargetHCCapture(graph, layers[1], m, device, rows, hc,
        DSparkCPUCaptureRows::CommittedSuffix, trunk, tape, count);
    const auto signature = graph.getNode(node)->stage->graphCaptureVariantSignature();
    // The branch order matters: (+2^24 + 1 - 2^24 + d) must round to d.
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < hidden; ++c)
        {
            auto *base = trunkData + r * hc * hidden + c;
            base[0] = 16777216.f; base[hidden] = 1.f;
            base[2 * hidden] = -16777216.f; base[3 * hidden] = static_cast<float>(4 * r + c + 1);
        }
    arena.markWritten(B::HIDDEN_STATE, device, nullptr);
    DeviceGraphExecutor executor;
    executor.setArena(&arena);
    const auto context = IDeviceContext::create(device, 1);
    ASSERT_NE(context, nullptr);
    for (const int total : {rows, 2, 0, rows})
    {
        SCOPED_TRACE(total);
        live = total;
        constexpr float untouched = -345.f;
        std::fill_n(tapeData, tape.tensor->numel(), untouched);
        arena.markWritten(B::DSPARK_CONTEXT_CAPTURE, device, nullptr);
        ASSERT_TRUE(executor.execute(graph, context.get()));
        EXPECT_EQ(signature, graph.getNode(node)->stage->graphCaptureVariantSignature());
        const int retained = std::min(total, m.window());
        for (int r = 0; r < m.window(); ++r)
            for (int c = 0; c < hidden; ++c)
            {
                EXPECT_EQ(tapeData[r * m.captureWidth() + c], untouched);
                const int sourceRow = total - retained + r;
                const float exact = r < retained ? static_cast<float>(4 * sourceRow + c + 1) * 0.25f : untouched;
                EXPECT_EQ(tapeData[r * m.captureWidth() + hidden + c], exact);
            }
    }
}
}
