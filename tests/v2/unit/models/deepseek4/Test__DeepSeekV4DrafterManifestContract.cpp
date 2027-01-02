/**
 * @file Test__DeepSeekV4DrafterManifestContract.cpp
 * @brief Authenticate explicit DSpark directory pairing without payloads or devices.
 */
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "models/deepseek4/DeepSeekV4SpeculativePrice.h"
#include "DeepSeekV4MetadataFixture.h"
#include "models/deepseek4/DeepSeekV4DrafterManifest.h"
#include "models/deepseek4/DeepSeekV4PreparedDrafter.h"
#include "models/deepseek4/DeepSeekV4DSparkCommittedContextGraph.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUTargetCapture.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUCanonicalStorage.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUExactTarget.h"
#include "models/deepseek4/DeepSeekV4Config.h"
#include "models/deepseek4/DeepSeekV4DSparkCPUProposalGraph.h"
#include "tensors/BlockStructures.h"
#include "utils/Sha256.h"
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
#include "models/deepseek4/DeepSeekV4DrafterWeightPlan.h"
#include "planning/PlanningModelMetadata.h"
#include "planning/ResolvedRankOrchestration.h"
#include "models/ModelCapabilities.h"
#include "models/deepseek4/DeepSeekV4SpeculativePlan.h"
#include "config/OrchestrationConfigParser.h"
#include "execution/mpi_orchestration/ExecutionPlanBuilder.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <span>
#include <set>
#include <stdexcept>
#include "models/deepseek4/DeepSeekV4BufferId.h"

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

/** @return The same synthetic layer as a learned NextN directory, numbered after the target's three layers. */
GGUFModel nextnDirectory(GGUFModel &target)
{
    const auto block = draftDirectory(target);
    GGUFModel draft;
    draft.architecture = "deepseek4";
    draft.metadata = block.metadata;
    std::erase_if(draft.metadata, [](const auto &kv) { return kv.first.starts_with("dflash.") || kv.first.ends_with("mask_token_id"); });
    for (const auto &[key, value] : block.metadata)
        if (key.starts_with("dflash.") && key != "dflash.block_size" && key != "dflash.target_layers")
            draft.metadata["deepseek4." + key.substr(7)] = value;
    draft.metadata["deepseek4.block_count"] = dsv4Scalar(GGUFValueType::UINT32, 4u);
    draft.metadata["deepseek4.nextn_predict_layers"] = dsv4Scalar(GGUFValueType::UINT32, 1u);
    draft.metadata["deepseek4.hash_layer_count"] = dsv4Scalar(GGUFValueType::UINT32, 1u);
    draft.metadata["deepseek4.attention.compress_ratios"] = dsv4Array(GGUFValueType::UINT32, std::vector{0u, 4u, 128u, 0u});
    for (const auto *key : {"deepseek4.swiglu_clamp_exp", "deepseek4.swiglu_clamp_shexp"})
        draft.metadata[key] = dsv4Array(GGUFValueType::FLOAT32, std::vector(4, 10.0f));
    const std::map<std::string, std::string> roots{{"fc.weight", "blk.3.nextn.eh_proj.weight"},
        {"enc.output_norm.weight", "blk.3.nextn.enorm.weight"}, {"output_norm.weight", "blk.3.nextn.shared_head_norm.weight"}};
    for (auto tensor : block.tensors)
    {
        if (tensor.name.starts_with("markov_") || tensor.name == "conf_proj.weight") continue;
        if (const auto root = roots.find(tensor.name); root != roots.end()) tensor.name = root->second;
        else if (tensor.name.starts_with("blk.0.")) tensor.name = "blk.3." + tensor.name.substr(6);
        draft.tensors.push_back(tensor);
        if (tensor.name.ends_with("nextn.enorm.weight"))
        {
            tensor.name = "blk.3.nextn.hnorm.weight";
            draft.tensors.push_back(tensor);
        }
    }
    return draft;
}

/** @brief One GGUF string scalar in its on-disk form, as PairFiles writes scalar payloads verbatim. */
GGUFValue stringScalar(std::string_view text)
{
    GGUFValue value{.type = GGUFValueType::STRING, .data = std::vector<std::uint8_t>(8 + text.size())};
    const std::uint64_t size = text.size();
    std::memcpy(value.data.data(), &size, 8);
    std::memcpy(value.data.data() + 8, text.data(), text.size());
    return value;
}

/** @return Exporter manifest of a drafter whose source tables are all zero, like the sparse fixture's. */
std::map<std::string, GGUFValue> drafterRecord(DrafterMethod method, std::size_t tensors)
{
    constexpr std::size_t hidden = 64;
    GGUFValue borrowed{.type = GGUFValueType::ARRAY, .array_length = 2, .array_element_type = GGUFValueType::STRING};
    borrowed.string_array_value = {"token_embd.weight", "output.weight"};
    std::map<std::string, GGUFValue> record{
        {"drafter.manifest.version", dsv4Scalar(GGUFValueType::UINT32, 1u)},
        {"drafter.manifest.method", stringScalar(drafterMethodName(method))},
        {"drafter.manifest.tensor_count", dsv4Scalar(GGUFValueType::UINT64, std::uint64_t(tensors))},
        {"drafter.manifest.borrowed_tensors", borrowed},
        {"drafter.manifest.target_rows_sha256", stringScalar(*sha256BytesHex(
            std::string(2 * DrafterArtifactManifest::kDigestRows * hidden * sizeof(std::uint16_t), '\0')))}};
    if (method == DrafterMethod::DSparkBlock)
        record["drafter.manifest.target_layers_base"] = dsv4Scalar(GGUFValueType::UINT32, 1u);
    return record;
}

/** @return The exporter's embedded form: one directory holding the target and the prefixed drafter. */
GGUFModel packedDirectory(const GGUFModel &target, const GGUFModel &draft, DrafterMethod method)
{
    auto packed = target;
    for (const auto &[key, value] : draft.metadata)
        if (!key.starts_with("tokenizer.") || key.ends_with("mask_token_id")) packed.metadata["drafter." + key] = value;
    packed.metadata["drafter.general.architecture"] = stringScalar(draft.architecture);
    packed.metadata.merge(drafterRecord(method, draft.tensors.size()));
    for (auto tensor : draft.tensors)
    {
        tensor.name = "drafter." + tensor.name;
        packed.tensors.push_back(std::move(tensor));
    }
    return packed;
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
    /**
     * @brief Pack one method's drafter inside the target, optionally damaged first.
     * @param edit Mutation of the packed directory before it is written.
     * @param widths Target attention and expert widths; the drafter keeps its own.
     * @return Path of the packed target.
     */
    std::string pack(DrafterMethod method, const std::function<void(GGUFModel &)> &edit = {},
        DeepSeekV4FixtureAttentionWidths widths = {}) const
    {
        auto main = deepSeekV4MetadataFixture(512, widths);
        const auto draft = method == DrafterMethod::DSparkBlock ? draftDirectory(main) : nextnDirectory(main);
        auto packed = packedDirectory(main, draft, method);
        if (edit) edit(packed);
        const auto path = (root_ / ("packed-" + std::to_string(packs_++) + ".gguf")).string();
        write(path, packed, Content::Sparse);
        return path;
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
    mutable int packs_ = 0;
};
}

TEST(DeepSeekV4DrafterManifestContract, SharesVocabularyButNotPaddingOrWeightOwnership)
{
    using namespace deepseek4;
    auto target = deepSeekV4MetadataFixture();
    auto draft = draftDirectory(target);
    const DeepSeekV4DrafterManifest manifest(target, draft);
    EXPECT_EQ(manifest.noiseToken(), 31);
    EXPECT_EQ(manifest.stages(), 1u);
    EXPECT_TRUE(std::ranges::equal(manifest.targetLayers(), std::array{0,2}));
    EXPECT_EQ(manifest.global(DrafterGlobalWeight::TargetEmbedding).file, DrafterFile::Target);
    EXPECT_EQ(manifest.global(DrafterGlobalWeight::TargetOutput).file, DrafterFile::Target);
    EXPECT_EQ(manifest.stage(0, DrafterStageWeight::KV).file, DrafterFile::Draft);
    draft.metadata.at("tokenizer.ggml.tokens").string_array_value[0] = "different";
    EXPECT_THROW(DeepSeekV4DrafterManifest(target, draft), std::invalid_argument);
}

TEST(DeepSeekV4DrafterManifestContract, RejectsInvalidCaptureBoundariesAndTensorExtent)
{
    using namespace deepseek4;
    auto target = deepSeekV4MetadataFixture();
    auto draft = draftDirectory(target);
    const auto valid = draft;
    draft.metadata.at("dflash.target_layers") = dsv4Array(GGUFValueType::UINT32, std::vector{1u, 4u});
    EXPECT_THROW(DeepSeekV4DrafterManifest(target, draft), std::invalid_argument);
    draft = valid;
    --draft.findTensor("blk.0.attn_kv.weight")->size_bytes;
    EXPECT_THROW(DeepSeekV4DrafterManifest(target, draft), std::invalid_argument);
    EXPECT_THROW(DeepSeekV4DrafterManifest(target, target), std::invalid_argument);
}

/** @test A NextN directory binds its own roles after the target's layers and is never read as DSpark. */
TEST(DeepSeekV4DrafterManifestContract, BindsLearnedNextNAsItsOwnMethod)
{
    using namespace deepseek4;
    using G = DrafterGlobalWeight;
    auto target = deepSeekV4MetadataFixture();
    const auto valid = nextnDirectory(target);
    const DeepSeekV4DrafterManifest manifest(target, valid);
    EXPECT_EQ(manifest.method(), DrafterMethod::LearnedNextN);
    EXPECT_EQ(manifest.stages(), 1u);
    EXPECT_EQ(manifest.sourceLayer(0), 3);
    EXPECT_THROW((void)manifest.sourceLayer(1), std::out_of_range);
    EXPECT_EQ(manifest.blockSize(), 1);
    EXPECT_EQ(manifest.proposalLimit(), kMaxNextNProposals);
    EXPECT_EQ(manifest.captureWidth(), 4 * 64);
    EXPECT_TRUE(std::ranges::equal(manifest.targetLayers(), std::array{2}));
    EXPECT_EQ(manifest.ownedTensors(), valid.tensors.size());
    EXPECT_EQ(manifest.global(G::JointProjection).tensor.name, "blk.3.nextn.eh_proj.weight");
    EXPECT_EQ(manifest.stage(0, DrafterStageWeight::KV).tensor.name, "blk.3.attn_kv.weight");
    for (const auto role : {G::MainProjection, G::MainNorm, G::MarkovInput, G::MarkovOutput, G::Confidence})
    {
        EXPECT_FALSE(manifest.has(role));
        EXPECT_THROW((void)manifest.global(role), std::invalid_argument);
    }
    const auto plan = makeDrafterWeightPlan(manifest, ModelContextId{12}, DeviceId::cpu());
    EXPECT_EQ(plan.size(), valid.tensors.size());

    // llama.cpp's MTP-only file repeats the target's tables; they are recognized, never owned.
    auto repeated = valid;
    for (const auto *name : {"token_embd.weight", "output.weight", "output_norm.weight"})
        repeated.tensors.push_back(*target.findTensor(name));
    EXPECT_EQ(DeepSeekV4DrafterManifest(target, repeated).ownedTensors(), valid.tensors.size());

    const auto rejects = [&](const char *why, const std::function<void(GGUFModel &)> &edit) {
        auto draft = valid;
        edit(draft);
        EXPECT_THROW(DeepSeekV4DrafterManifest(target, draft), std::invalid_argument) << why;
    };
    rejects("missing role", [](auto &d) { std::erase_if(d.tensors, [](const auto &t) { return t.name.ends_with("hnorm.weight"); }); });
    rejects("unknown tensor", [](auto &d) { auto t = d.tensors.front(); t.name = "blk.3.extra.weight"; d.tensors.push_back(t); });
    rejects("two learned layers", [](auto &d) { d.metadata["deepseek4.nextn_predict_layers"] = dsv4Scalar(GGUFValueType::UINT32, 2u); });
    rejects("another target depth", [](auto &d) { d.metadata["deepseek4.block_count"] = dsv4Scalar(GGUFValueType::UINT32, 5u); });
    rejects("compressed draft layer", [](auto &d) {
        d.metadata["deepseek4.attention.compress_ratios"] = dsv4Array(GGUFValueType::UINT32, std::vector{0u, 4u, 128u, 4u}); });
    rejects("DSpark weights under a NextN name", [&](auto &d) { d.tensors = draftDirectory(target).tensors; });
    rejects("an ordinary target", [&](auto &d) { d = target; });
}

/** @test The NextN endpoint trails the target by one row and always carries the pending residual. */
TEST(DeepSeekV4DrafterManifestContract, NextNEndpointCarriesTheUnpairedResidual)
{
    using namespace deepseek4;
    auto target = deepSeekV4MetadataFixture();
    const auto layout = DeepSeekV4DrafterManifest(target, nextnDirectory(target)).contextLayout();
    const auto entry = layout.entryBytes(), carry = layout.carryBytes();
    EXPECT_EQ(layout.lag(), 1);
    EXPECT_EQ(carry, 4u * 64 * sizeof(float));
    EXPECT_EQ(layout.ringBytes(), 4 * entry + carry);
    const std::array<std::pair<int, std::size_t>, 6> live{{{0, 0}, {1, 0}, {2, 1}, {5, 4}, {6, 4}, {11, 4}}};
    for (const auto &[frontier, rows] : live)
    {
        SCOPED_TRACE(frontier);
        std::vector<int> ring(layout.ringBytes(), -1);
        std::vector<char> archive;
        const auto bytes = layout.forEachEndpointRun(frontier, [&](const DrafterArchiveRun &run) {
            archive.resize(std::max(archive.size(), run.archiveOffset + run.bytes), 0);
            for (std::size_t i = 0; i < run.bytes; ++i)
            {
                EXPECT_EQ(ring[run.ringOffset + i], -1) << "a byte is copied twice";
                ring[run.ringOffset + i] = static_cast<int>(run.archiveOffset + i);
                ++archive[run.archiveOffset + i];
            }
        });
        EXPECT_EQ(bytes, rows * entry + (frontier > 0 ? carry : 0));
        EXPECT_EQ(archive.size(), bytes);
        EXPECT_TRUE(std::ranges::all_of(archive, [](char n) { return n == 1; }));
        // Records leave in position order, whatever their slot; the newest is frontier - 2.
        for (std::size_t i = 0; i < rows; ++i)
            EXPECT_EQ(ring[layout.offset(0, frontier - 1 - static_cast<int>(rows - i))], static_cast<int>(i * entry));
        if (frontier > 0) EXPECT_EQ(ring[layout.carryOffset()], static_cast<int>(rows * entry));
    }
}

/** @test A packed target loads exactly as before packing; its drafter is a separate directory of the same file. */
TEST(DeepSeekV4EmbeddedDrafter, SplitsOneFileIntoTargetAndDrafter)
{
    const PairFiles pair;
    ModelLoader plain;
    plain.setUseMmap(false);
    ASSERT_TRUE(plain.loadModel(pair.target()));
    EXPECT_FALSE(plain.embedsDrafter());
    EXPECT_NO_THROW(plain.bindRequestedDrafter(std::nullopt, SharedPredictorMaterialization::Active));
    EXPECT_FALSE(plain.drafterOrigin());
    const auto expected = PlanningModelMetadata::fromLoader(plain).serialize();
    for (const auto method : {DrafterMethod::DSparkBlock, DrafterMethod::LearnedNextN})
    {
        SCOPED_TRACE(std::string(drafterMethodName(method)));
        const auto path = pair.pack(method);
        ModelLoader main;
        main.setUseMmap(true);
        main.setPayloadAccessPattern(ModelPayloadAccessPattern::SparseSelection);
        ASSERT_TRUE(main.loadModel(path));
        EXPECT_TRUE(main.embedsDrafter());
        EXPECT_FALSE(main.drafterOrigin()) << "discovery must not bind before the request is resolved";
        EXPECT_EQ(PlanningModelMetadata::fromLoader(main).serialize(), expected);
        EXPECT_EQ(main.tensorCount(), plain.tensorCount());
        EXPECT_TRUE(std::ranges::none_of(main.getModel().metadata, [](const auto &kv) { return kv.first.starts_with("drafter."); }));
        main.bindRequestedDrafter(std::nullopt, SharedPredictorMaterialization::Active);
        ASSERT_EQ(main.drafterOrigin(), DrafterOrigin::Embedded);
        ASSERT_NE(main.drafterManifest(), nullptr);
        EXPECT_EQ(main.drafterManifest()->method(), method);
        EXPECT_EQ(main.artifactPaths(), std::vector{path});
        EXPECT_EQ(main.tensorCount(), plain.tensorCount());
        auto &draft = main.requireActiveDrafterSource();
        EXPECT_FALSE(draft.embedsDrafter());
        EXPECT_EQ(draft.tensorCount(), main.drafterManifest()->ownedTensors());
        const auto *weight = draft.tensorInfo(main.drafterManifest()->stage(0, deepseek4::DrafterStageWeight::KV).tensor.name);
        ASSERT_NE(weight, nullptr);
        EXPECT_EQ(draft.getMmapRegion(weight)->path(), path);
        EXPECT_NE(main.tensorInfo("blk.0.attn_kv.weight")->offset, weight->offset);
        const auto described = PlanningModelMetadata::fromPairedTarget(main);
        ASSERT_TRUE(described.drafterPair());
        EXPECT_EQ(described.drafterPair()->method, method);
        EXPECT_EQ(described.drafterPair()->origin, DrafterOrigin::Embedded);
        EXPECT_EQ(PlanningModelMetadata::deserialize(described.serialize()).drafterPair(), described.drafterPair());
        EXPECT_NO_THROW(main.requireSharedPredictorSource(std::nullopt, SharedPredictorMaterialization::Active));
        EXPECT_THROW(main.requireSharedPredictorSource(std::nullopt, SharedPredictorMaterialization::Inactive), std::invalid_argument);
    }
}

/** @test An external drafter replaces the whole embedded one, even of another method; nothing is mixed. */
TEST(DeepSeekV4EmbeddedDrafter, ExternalSourceReplacesTheWholeDirectory)
{
    const PairFiles pair;
    const auto path = pair.pack(DrafterMethod::LearnedNextN);
    const SharedPredictorGGUFSource external(pair.sidecar());
    ModelLoader main;
    main.setUseMmap(true);
    main.setPayloadAccessPattern(ModelPayloadAccessPattern::SparseSelection);
    ASSERT_TRUE(main.loadModel(path));
    main.bindRequestedDrafter(external, SharedPredictorMaterialization::Active);
    ASSERT_EQ(main.drafterOrigin(), DrafterOrigin::External);
    EXPECT_EQ(main.drafterManifest()->method(), DrafterMethod::DSparkBlock);
    EXPECT_EQ(main.artifactPaths(), (std::vector{path, pair.sidecar()}));
    auto &draft = main.requireActiveDrafterSource();
    EXPECT_FALSE(draft.hasTensor("blk.3.nextn.eh_proj.weight"));
    EXPECT_FALSE(main.hasTensor("drafter.blk.3.nextn.eh_proj.weight"));
    EXPECT_NO_THROW(main.requireSharedPredictorSource(external, SharedPredictorMaterialization::Active));
    EXPECT_THROW(main.requireSharedPredictorSource(std::nullopt, SharedPredictorMaterialization::Active), std::invalid_argument);

    ModelLoader embedded;
    embedded.setUseMmap(false);
    ASSERT_TRUE(embedded.loadModel(path));
    embedded.bindRequestedDrafter(std::nullopt, SharedPredictorMaterialization::Active);
    EXPECT_THROW(embedded.requireSharedPredictorSource(external, SharedPredictorMaterialization::Active), std::invalid_argument);
    EXPECT_NE(*embedded.drafterArtifactIdentity(), *main.drafterArtifactIdentity());
}

/** @test Damaged, foreign or contradictory containers fail before any tensor is read. */
TEST(DeepSeekV4EmbeddedDrafter, RejectsForeignAndDamagedContainers)
{
    const PairFiles pair;
    const auto fails = [&](const char *why, const char *text, const std::function<void(GGUFModel &)> &edit) {
        SCOPED_TRACE(why);
        const auto path = pair.pack(DrafterMethod::DSparkBlock, edit);
        ModelLoader main;
        main.setUseMmap(false);
        try
        {
            main.loadModel(path);
            main.bindRequestedDrafter(std::nullopt, SharedPredictorMaterialization::Active);
            ADD_FAILURE() << "accepted";
        }
        catch (const std::invalid_argument &error)
        {
            EXPECT_NE(std::string(error.what()).find(text), std::string::npos) << error.what();
        }
        EXPECT_FALSE(main.drafterOrigin());
    };
    fails("same shapes, other checkpoint", "another target checkpoint", [](auto &m) {
        m.metadata["drafter.manifest.target_rows_sha256"] = stringScalar(std::string(64, 'a')); });
    fails("newer layout", "unsupported layout version", [](auto &m) {
        m.metadata["drafter.manifest.version"] = dsv4Scalar(GGUFValueType::UINT32, 2u); });
    fails("unknown method", "unknown method", [](auto &m) { m.metadata["drafter.manifest.method"] = stringScalar("eagle"); });
    fails("method and weights disagree", "names method 'nextn'", [](auto &m) {
        m.metadata["drafter.manifest.method"] = stringScalar("nextn"); });
    fails("dropped tensor", "tensor_count", [](auto &m) { m.tensors.pop_back(); });
    fails("tensors without records", "no drafter metadata", [](auto &m) {
        std::erase_if(m.metadata, [](const auto &kv) { return kv.first.starts_with("drafter."); }); });
    fails("records without manifest", "no manifest", [](auto &m) {
        std::erase_if(m.metadata, [](const auto &kv) { return kv.first.starts_with("drafter.manifest."); }); });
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
    ASSERT_NE(main.drafterManifest(), nullptr);
    EXPECT_EQ(main.predictorManifest(), nullptr);
    EXPECT_EQ(main.tensorCount(), count);
    EXPECT_FALSE(main.hasTensor("fc.weight"));
    EXPECT_EQ(main.tensorInfo("blk.0.attn_kv.weight"), original);
    ASSERT_TRUE(main.getMmapRegion(original));
    EXPECT_EQ(main.getMmapRegion(original)->path(), pair.target());
    auto &draft = main.requireActiveDrafterSource();
    EXPECT_EQ(main.ggufPredictorDirectory(), nullptr);
    EXPECT_EQ(draft.getModel().architecture, "dflash");
    EXPECT_THROW(PlanningModelMetadata::fromLoader(main), std::invalid_argument);
    const auto *separate = draft.tensorInfo("blk.0.attn_kv.weight");
    ASSERT_NE(separate, nullptr);
    ASSERT_TRUE(draft.getMmapRegion(separate));
    EXPECT_EQ(draft.getMmapRegion(separate)->path(), pair.sidecar());
    EXPECT_EQ(main.artifactPaths(), (std::vector{pair.target(), pair.sidecar()}));
    ASSERT_TRUE(main.drafterArtifactIdentity());
    EXPECT_EQ(main.drafterArtifactIdentity()->size(), 64u);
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
    EXPECT_EQ(main.drafterManifest(), nullptr);
    EXPECT_FALSE(main.drafterArtifactIdentity());
    EXPECT_EQ(main.artifactPaths(), std::vector{good.target()});
    const SharedPredictorGGUFSource requested(good.sidecar());
    main.bindSharedPredictor(requested, SharedPredictorMaterialization::Inactive);
    ASSERT_NE(main.drafterManifest(), nullptr);
    EXPECT_EQ(main.ggufPredictorDirectory(), nullptr);
    EXPECT_EQ(main.predictorManifest(), nullptr);
    EXPECT_EQ(PlanningModelMetadata::fromLoader(main).serialize(), targetPlanning);
    ASSERT_TRUE(main.drafterArtifactIdentity());
    EXPECT_NO_THROW(main.requireSharedPredictorSource(requested, SharedPredictorMaterialization::Inactive));
    EXPECT_THROW(main.requireSharedPredictorSource(requested, SharedPredictorMaterialization::Active), std::invalid_argument);
    EXPECT_THROW(main.requireActiveDrafterSource(), std::logic_error);
}

TEST(DeepSeekV4DSparkSourceBinding, PairedPlanningWireAuthenticatesSourceWithoutChangingTargetEstimate)
{
    const PairFiles original, other;
    ModelLoader main, foreign;
    ASSERT_TRUE(main.loadModel(original.target()));
    const auto unpaired = PlanningModelMetadata::fromLoader(main);
    EXPECT_THROW((void)PlanningModelMetadata::fromPairedTarget(main), std::invalid_argument);
    ASSERT_TRUE(foreign.loadModel(other.target()));
    main.bindSharedPredictor(SharedPredictorGGUFSource(original.sidecar()), SharedPredictorMaterialization::Active);
    foreign.bindSharedPredictor(SharedPredictorGGUFSource(other.sidecar()), SharedPredictorMaterialization::Active);
    const auto paired = PlanningModelMetadata::fromPairedTarget(main);
    ASSERT_TRUE(paired.drafterPair());
    EXPECT_EQ(paired.memoryProfile().serialize(), unpaired.memoryProfile().serialize());
    EXPECT_EQ(paired.mainLayerCount(), unpaired.mainLayerCount());
    const auto wire = paired.serialize();
    const auto decoded = PlanningModelMetadata::deserialize(wire);
    ASSERT_TRUE(decoded.drafterPair());
    EXPECT_EQ(decoded.serialize(), wire);
    EXPECT_EQ(decoded.drafterPair(), paired.drafterPair());
    EXPECT_NO_THROW(decoded.requireOriginalDrafterPair(main));
    EXPECT_THROW(decoded.requireOriginalDrafterPair(foreign), std::invalid_argument);
    EXPECT_THROW(unpaired.requireOriginalDrafterPair(main), std::invalid_argument);
    auto malformed = wire;
    malformed[8 + 8 * 4] = '_'; // First digest byte in the paired descriptor, independent from the target profile.
    EXPECT_THROW((void)PlanningModelMetadata::deserialize(malformed), std::runtime_error);
    malformed = wire;
    std::fill_n(malformed.begin() + 16, 4, 0); // Missing draft stages.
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

/** @return Production CLI parse of one target without `--mtp-model`. */
OrchestrationConfig embeddedPlanningConfig(const std::string &model, const std::string &device, std::vector<std::string> extra = {})
{
    std::vector<std::string> arguments{"llaminar2", "--model", model, "--device", device, "--context-length", "256"};
    arguments.insert(arguments.end(), extra.begin(), extra.end());
    std::vector<char *> argv;
    for (auto &argument : arguments) argv.push_back(argument.data());
    return OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
}

/**
 * @test One resolution decides speculation from the descriptor and the authored intent.
 * An embedded drafter is used without a flag where its method is admitted, runs
 * nowhere else unless demanded, and a demanded or external one is a hard error there.
 */
TEST(DeepSeekV4SpeculationPlanning, ResolvesEmbeddedAndExternalDraftersOnce)
{
    using deepseek4::SpeculativeDepthPolicy;
    const PairFiles pair;
    const auto cluster = dsparkPlanningInventory(2);
    ExecutionPlanBuilder builder;
    const auto capabilities = modelCapabilitiesOf(kDeepSeekV4Architecture);
    for (const auto method : {DrafterMethod::DSparkBlock, DrafterMethod::LearnedNextN})
        for (const auto &device : {std::string("cpu:0"), std::string("cuda:1")})
        {
            SCOPED_TRACE(std::string(drafterMethodName(method)) + " on " + device);
            const auto path = pair.pack(method);
            const auto metadata = readPlanningModelMetadata(path, std::nullopt, PlanningPairPublication::IncludeDrafterCapability);
            const auto resolve = [&](std::vector<std::string> extra) {
                return ResolvedRankOrchestration::resolve(embeddedPlanningConfig(path, device, std::move(extra)), metadata, cluster, builder, 0);
            };
            const auto &backends = method == DrafterMethod::DSparkBlock ? capabilities.dspark : capabilities.nextn;
            const auto backend = device.starts_with("cpu") ? DeviceType::CPU : DeviceType::CUDA;
            // The CUDA context append reads Q8_0 and BF16 projections; any other drafter is reported, not started.
            const bool admitted = backends.admits(backend) &&
                (backend == DeviceType::CPU || (metadata.drafterPair()->cudaContext && capabilities.drafter_cuda_single_device));
            // The default depth is adaptive: CPU uses its static baseline, and any admitted CUDA card calibrates live at startup.
            const auto expectedCurve = backend == DeviceType::CPU
                ? deepseek4::SpeculativeCostCurve::CPU
                : deepseek4::SpeculativeCostCurve::RuntimeCalibrated;
            const bool adaptive = admitted && deepseek4::hasSpeculativeTransactionPrice(method, expectedCurve);
            const auto automatic = resolve({}).rankPlan().speculation;
            EXPECT_EQ(static_cast<bool>(automatic), adaptive);
            EXPECT_FALSE(resolve({"--no-mtp"}).rankPlan().speculation);
            EXPECT_THROW((void)resolve({"--no-mtp", "--mtp-graph-capacity-draft-tokens", "2"}), std::invalid_argument);
            // CUDA streams the drafter out of the mapped file; the CPU loads it either way.
            EXPECT_EQ(static_cast<bool>(resolve({"--no-mmap"}).rankPlan().speculation), adaptive && backend == DeviceType::CPU);
            if (!admitted)
            {
                EXPECT_THROW((void)resolve({"--mtp"}), std::invalid_argument);
                continue;
            }
            if (!adaptive) EXPECT_THROW((void)resolve({"--mtp"}), std::invalid_argument);
            else
            {
                EXPECT_EQ(automatic->method(), method);
                EXPECT_EQ(automatic->origin(), DrafterOrigin::Embedded);
                EXPECT_EQ(automatic->depthPolicy(), SpeculativeDepthPolicy::ConfidenceCost);
                EXPECT_EQ(automatic->costCurve(), expectedCurve);
                EXPECT_EQ(automatic->contextLimit(), 256);
            }
            const auto fixed = resolve({"--mtp", "--mtp-depth-policy", "fixed", "--mtp-draft-tokens", "2",
                "--mtp-graph-capacity-draft-tokens", "3"}).rankPlan().speculation;
            ASSERT_TRUE(fixed);
            EXPECT_EQ(fixed->depthPolicy(), SpeculativeDepthPolicy::Fixed);
            EXPECT_EQ(fixed->comparisons(), 2);
            EXPECT_EQ(fixed->retainedRows(), 4);
            // The window of this fixture holds four rows, so four proposals plus the anchor cannot be retained.
            EXPECT_THROW((void)resolve({"--mtp-depth-policy", "fixed", "--mtp-draft-tokens", "4"}), std::invalid_argument);
            EXPECT_THROW((void)resolve({"--mtp", "--batch-size", "2"}), std::invalid_argument);
        }
}

/**
 * @test Tensor-parallel placements resolve one drafter plan for the GPU rank and only a row count for a CPU rank.
 * Until ModelCapabilities.h admits them, the target runs without the drafter and a demand for it is an error.
 */
TEST(DeepSeekV4SpeculationPlanning, ResolvesTensorParallelPlacementsOnEveryRank)
{
    const PairFiles pair;
    const auto capabilities = modelCapabilitiesOf(kDeepSeekV4Architecture);
    ExecutionPlanBuilder builder;
    // One NUMA node per rank; both cards belong to rank 0.
    const auto cluster = [](int ranks) {
        auto out = dsparkPlanningInventory(2);
        for (int rank = 1; rank < ranks; ++rank)
        {
            auto peer = out.ranks.front();
            peer.rank = peer.local_rank = rank;
            peer.cpu.numa_node = rank;
            peer.gpus.clear();
            out.ranks.push_back(std::move(peer));
        }
        out.world_size = ranks;
        for (auto &rank : out.ranks)
        {
            rank.numa_nodes = ranks;
            rank.p2p_cuda_count = static_cast<int>(rank.gpus.size());
            rank.p2p_cuda.assign(rank.gpus.size() * rank.gpus.size(), false);
        }
        out.buildNodeAggregations();
        return out;
    };
    // Whole Q8_0 blocks on both sides of the expert cut, as the released checkpoint has, and in the drafter's context.
    const auto quantize = [](GGUFModel &packed) {
        for (auto &tensor : packed.tensors)
            if ((tensor.name.starts_with("blk.") && tensor.name.ends_with("_exps.weight")) ||
                (tensor.name.starts_with("drafter.") && (tensor.name.ends_with("attn_kv.weight") ||
                    tensor.name.ends_with("fc.weight") || tensor.name.ends_with("eh_proj.weight"))))
            {
                const auto cells = std::accumulate(tensor.dimensions.begin(), tensor.dimensions.end(), uint64_t{1}, std::multiplies<>{});
                tensor.type = GGUFTensorType::Q8_0;
                tensor.size_bytes = cells / tensor.getBlockSize() * tensor.getTypeSize();
            }
    };
    const std::string gpus = "main=cuda:0,cuda:1;priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded";
    for (const auto method : {DrafterMethod::DSparkBlock, DrafterMethod::LearnedNextN})
    {
        const auto path = pair.pack(method, quantize, {.heads = 8, .groups = 4, .o_rank = 32, .expert_intermediate = 384});
        const auto metadata = readPlanningModelMetadata(path, std::nullopt, PlanningPairPublication::IncludeDrafterCapability);
        ASSERT_TRUE(metadata.drafterPair());
        ASSERT_TRUE(metadata.drafterPair()->cudaContext);
        for (const int ranks : {1, 2})
        {
            SCOPED_TRACE(std::string(drafterMethodName(method)) + " on " + std::to_string(ranks) + " ranks");
            const auto resolveWith = [&](const PlanningModelMetadata &model, const ClusterInventory &inventory, int rank, std::vector<std::string> extra) {
                std::vector<std::string> arguments{"llaminar2", "--model", path, "--context-length", "256", "--no-prefix-cache",
                    "--moe-continuation-dense-policy", "tensor-parallel", "--expert-tier",
                    ranks == 1 ? gpus : gpus + ";max-experts-per-layer=2"};
                if (ranks == 2)
                    arguments.insert(arguments.end(), {"--expert-tier",
                        "capacity=cpu:0,cpu:1;priority=10;scope=node_local;expert_compute=tensor-sharded"});
                arguments.insert(arguments.end(), extra.begin(), extra.end());
                std::vector<char *> argv;
                for (auto &argument : arguments) argv.push_back(argument.data());
                return ResolvedRankOrchestration::resolve(
                    OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data()), model, inventory, builder, rank);
            };
            const auto resolve = [&](int rank, std::vector<std::string> extra) { return resolveWith(metadata, cluster(ranks), rank, std::move(extra)); };
            const std::vector<std::string> fixed{"--moe-residency-maintenance", "off", "--mtp-depth-policy", "fixed",
                "--mtp-draft-tokens", "3"};
            auto demanded = fixed;
            demanded.push_back("--mtp");
            const auto &backends = method == DrafterMethod::DSparkBlock ? capabilities.dspark : capabilities.nextn;
            const bool admitted = metadata.drafterPair()->cudaContext && backends.cuda && capabilities.drafter_cuda_tensor_parallel_members == 2 &&
                (ranks == 1 || capabilities.drafter_cuda_cpu_experts);
            for (int rank = 0; rank < ranks; ++rank)
            {
                const auto plan = resolve(rank, fixed);
                EXPECT_EQ(static_cast<bool>(plan.rankPlan().speculation), admitted && rank == 0) << rank;
                EXPECT_EQ(plan.rankPlan().speculative_target_rows, admitted ? 4 : 1) << rank;
                if (rank == 0) EXPECT_TRUE(plan.rankPlan().usesLocalTP());
                if (admitted) EXPECT_EQ(resolve(rank, demanded).rankPlan().speculative_target_rows, 4);
                else EXPECT_THROW((void)resolve(rank, demanded), std::invalid_argument);
            }
            auto moving = demanded;
            moving[1] = "dynamic";
            // Dynamic maintenance is the default. Where each card holds a shard of every expert none can move, and the plan turns it off.
            if (admitted && ranks == 1)
            {
                const auto stationary = resolve(0, moving);
                EXPECT_TRUE(stationary.rankPlan().speculation);
                EXPECT_EQ(stationary.config().moe_rebalance.mode, MoERebalanceRuntimeMode::Off);
            }
            else EXPECT_THROW((void)resolve(0, moving), std::invalid_argument) << "experts must stay in place";
            moving[1] = "observe";
            EXPECT_THROW((void)resolve(0, moving), std::invalid_argument) << "a request to observe the routes is not dropped";
            auto unmapped = demanded;
            unmapped.push_back("--no-mmap");
            EXPECT_THROW((void)resolve(0, unmapped), std::invalid_argument) << "the drafter needs the mapped file";

            // Automatic depth calibrates live at startup on any homogeneous local CUDA TP group (with or without
            // drafter halves), while heterogeneous cards or hybrid CPU-expert placements remain uncalibrated.
            const std::vector<std::string> still{"--moe-residency-maintenance", "off"};
            auto wanted = still;
            wanted.push_back("--mtp");
            auto bytes = metadata.serialize();
            constexpr std::size_t halvesWord = 8 + 4 * 8; // Behind the header: method, origin, five extents, context flag.
            ASSERT_EQ(bytes.at(halvesWord), 0) << "this small drafter has no halves";
            bytes[halvesWord] = 1;
            const auto shared = PlanningModelMetadata::deserialize(bytes);
            ASSERT_EQ(shared.drafterPair()->cudaHalves, 1u);
            auto hopper = cluster(ranks);
            for (auto &card : hopper.ranks.front().gpus)
            {
                card.name = "NVIDIA H100 NVL";
                card.compute_units = 132;
                card.compute_capability_major = 9;
                card.compute_capability_minor = 0;
            }
            if constexpr (!deepseek4::kDeepSeekV4HopperSplitCompiled)
            {
                // Without the Hopper prefill kernels the target itself is refused on these cards, with or without a drafter.
                EXPECT_THROW((void)resolveWith(shared, hopper, 0, still), std::invalid_argument);
                continue;
            }
            auto unequal = hopper;
            unequal.ranks.front().gpus.back().compute_capability_major = 8;
            for (const auto *model : {&shared, &metadata})
            {
                const auto automatic = resolveWith(*model, hopper, 0, still).rankPlan().speculation;
                EXPECT_EQ(static_cast<bool>(automatic), admitted && ranks == 1);
                if (automatic)
                {
                    EXPECT_EQ(automatic->depthPolicy(), deepseek4::SpeculativeDepthPolicy::ConfidenceCost);
                    EXPECT_EQ(automatic->costCurve(), deepseek4::SpeculativeCostCurve::RuntimeCalibrated);
                    const int limit = static_cast<int>(model->drafterPair()->proposalLimit);
                    EXPECT_EQ(automatic->comparisons(), std::min({method == DrafterMethod::DSparkBlock ? limit : std::min(limit, 2),
                        static_cast<int>(model->drafterPair()->window) - 1}));
                    EXPECT_TRUE(resolveWith(*model, hopper, 0, wanted).rankPlan().speculation);
                }
            }
            EXPECT_FALSE(resolveWith(shared, unequal, 0, still).rankPlan().speculation);
            EXPECT_THROW((void)resolveWith(shared, unequal, 0, wanted), std::invalid_argument);
        }
    }
}

/** @test CUDA placements without a qualified run are refused, and the reason names the placement and what is supported instead. */
TEST(DeepSeekV4SpeculationPlanning, NamesTheCUDAPlacementsThatAreNotQualified)
{
    const PairFiles pair;
    const auto capabilities = modelCapabilitiesOf(kDeepSeekV4Architecture);
    if (!capabilities.dspark.cuda || !capabilities.nextn.cuda) GTEST_FAIL() << "both methods run on CUDA";
    const auto leader = dsparkPlanningInventory(3).ranks.front();
    const auto quantize = [](GGUFModel &packed) {
        for (auto &tensor : packed.tensors)
            if (tensor.name.starts_with("drafter.") && (tensor.name.ends_with("attn_kv.weight") || tensor.name.ends_with("fc.weight") ||
                    tensor.name.ends_with("eh_proj.weight")))
            {
                const auto cells = std::accumulate(tensor.dimensions.begin(), tensor.dimensions.end(), uint64_t{1}, std::multiplies<>{});
                tensor.type = GGUFTensorType::Q8_0;
                tensor.size_bytes = cells / tensor.getBlockSize() * tensor.getTypeSize();
            }
    };
    for (const auto method : {DrafterMethod::DSparkBlock, DrafterMethod::LearnedNextN})
    {
        SCOPED_TRACE(drafterMethodName(method));
        const auto path = pair.pack(method, quantize, {.heads = 8, .groups = 4, .o_rank = 32, .expert_intermediate = 384});
        const auto metadata = readPlanningModelMetadata(path, std::nullopt, PlanningPairPublication::IncludeDrafterCapability);
        ASSERT_TRUE(metadata.drafterPair() && metadata.drafterPair()->cudaContext);
        const auto reason = [&](std::vector<std::string> placement) {
            std::vector<std::string> arguments{"llaminar2", "--model", path, "--context-length", "256", "--no-prefix-cache",
                "--mtp-depth-policy", "fixed", "--mtp-draft-tokens", "3"};
            arguments.insert(arguments.end(), placement.begin(), placement.end());
            std::vector<char *> argv;
            for (auto &argument : arguments) argv.push_back(argument.data());
            return ResolvedRankOrchestration::speculationUnsupported(
                OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data()), metadata, 1, leader).value_or("");
        };
        const auto domain = [](const std::string &cards) {
            return std::vector<std::string>{"--moe-continuation-dense-policy", "tensor-parallel", "--expert-tier",
                "main=" + cards + ";priority=0;scope=rank_local;backend=nccl;expert_compute=tensor-sharded"};
        };
        EXPECT_EQ(reason(domain("cuda:0,cuda:1")), "");
        const auto three = reason(domain("cuda:0,cuda:1,cuda:2"));
        EXPECT_NE(three.find("not been qualified on 3 cards"), std::string::npos) << three;
        EXPECT_NE(three.find("two CUDA cards"), std::string::npos) << three;
        const auto one = ResolvedRankOrchestration::speculationUnsupported(
            embeddedPlanningConfig(path, "cuda:1", {"--mtp-depth-policy", "fixed", "--mtp-draft-tokens", "3"}), metadata, 1, leader).value_or("");
        EXPECT_EQ(one.find("not been qualified on one card") == std::string::npos, capabilities.drafter_cuda_single_device) << one;
    }
}

/** @test An external drafter is always a requirement, and `--no-mtp` still wins over it. */
TEST(DeepSeekV4SpeculationPlanning, ExternalDrafterIsRequiredUnlessDisabled)
{
    const PairFiles pair;
    const auto metadata = readPlanningModelMetadata(pair.target(), SharedPredictorGGUFSource(pair.sidecar()),
        PlanningPairPublication::IncludeDrafterCapability);
    ASSERT_TRUE(metadata.drafterPair());
    EXPECT_EQ(metadata.drafterPair()->origin, DrafterOrigin::External);
    const auto cluster = dsparkPlanningInventory(2);
    ExecutionPlanBuilder builder;
    const auto capabilities = modelCapabilitiesOf(kDeepSeekV4Architecture);
    const auto support = capabilities.dspark;
    // CUDA appends its context from Q8_0 and BF16 projections only, so another drafter is an error even on an admitted placement.
    const bool cuda = support.cuda && capabilities.drafter_cuda_single_device && metadata.drafterPair()->cudaContext;
    for (const auto &[device, admitted] : {std::pair{std::string("cpu:0"), support.cpu}, {std::string("cuda:1"), cuda}})
    {
        SCOPED_TRACE(device);
        const auto resolve = [&](std::vector<std::string> extra) {
            return ResolvedRankOrchestration::resolve(dsparkPlanningConfig(device, pair, std::move(extra)), metadata, cluster, builder, 0);
        };
        EXPECT_FALSE(resolve({"--no-mtp"}).rankPlan().speculation);
        if (!admitted) EXPECT_THROW((void)resolve({}), std::invalid_argument);
        else
        {
            const auto plan = resolve({}).rankPlan().speculation;
            ASSERT_TRUE(plan);
            EXPECT_EQ(plan->origin(), DrafterOrigin::External);
            EXPECT_EQ(plan->comparisons(), 3);
        }
    }
    // A target without any drafter keeps running, and names the missing artifact when speculation is demanded.
    const auto plain = readPlanningModelMetadata(pair.target(), std::nullopt, PlanningPairPublication::IncludeDrafterCapability);
    EXPECT_FALSE(plain.drafterPair());
    const auto ordinary = ResolvedRankOrchestration::resolve(embeddedPlanningConfig(pair.target(), "cpu:0"), plain, cluster, builder, 0);
    EXPECT_FALSE(ordinary.rankPlan().speculation);
    EXPECT_THROW((void)ResolvedRankOrchestration::resolve(embeddedPlanningConfig(pair.target(), "cpu:0", {"--mtp"}),
        plain, cluster, builder, 0), std::invalid_argument);
}

TEST(DeepSeekV4DrafterWeightPlan, AssignsOnlyOriginalDraftRolesToOnePhysicalOwner)
{
    using namespace deepseek4;
    auto target = deepSeekV4MetadataFixture();
    auto draft = draftDirectory(target);
    const DeepSeekV4DrafterManifest manifest(target, draft);
    const ModelContextId id{387};
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0)})
    {
        const auto plan = makeDrafterWeightPlan(manifest, id, device);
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
            EXPECT_NE(req.source_name, manifest.global(DrafterGlobalWeight::TargetEmbedding).tensor.name);
            EXPECT_NE(req.source_name, manifest.global(DrafterGlobalWeight::TargetOutput).tensor.name);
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
    EXPECT_THROW((void)makeDrafterWeightPlan(manifest, ModelContextId{0}, DeviceId::cpu()), std::invalid_argument);
    EXPECT_THROW((void)makeDrafterWeightPlan(manifest, id, DeviceId::rocm(0)), std::invalid_argument);
}

TEST(DeepSeekV4DrafterWeightPlan, ColdPairedBOMCountsRetainedWeightsAndOnlyOneLocalStagingPhase)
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
    EXPECT_THROW((void)DrafterPairedWeightRequirements::declare(inactive, DeviceId::cpu()), std::logic_error);
    main.bindSharedPredictor(source, SharedPredictorMaterialization::Active);
    // Planning reads the same directories without mapping a file.
    ModelLoader planning;
    planning.setUseMmap(false);
    ASSERT_TRUE(planning.loadModel(pair.target()));
    planning.bindSharedPredictor(source, SharedPredictorMaterialization::Active);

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
        const auto paired = DrafterPairedWeightRequirements::declare(main, execution.device);
        EXPECT_EQ(paired.weightPlan().strategy().devices, (std::vector<DeviceId>{execution.device}));
        EXPECT_EQ(paired.weightPlan().size(), paired.draftLoader().tensorCount());
        EXPECT_GT(paired.retainedBytes(), 0u);
        EXPECT_EQ(paired.deviceStagingBytes() == 0, execution.device.is_cpu());
        const auto planned = DrafterPairedWeightRequirements::declare(planning, execution.device);
        EXPECT_EQ(planned.retainedBytes(), paired.retainedBytes());
        EXPECT_EQ(planned.hostStagingBytes(), paired.hostStagingBytes());
        EXPECT_EQ(planned.deviceStagingBytes(), paired.deviceStagingBytes());
        // This tiny pair has other shapes than the published drafters, so nobody may price halves for it.
        EXPECT_FALSE(paired.half().has_value());
        EXPECT_THROW((void)DrafterPairedWeightRequirements::declare(main, execution.device, 0u), std::invalid_argument);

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
        // A tensor-parallel member already keeps whole vocabulary tables under the same owner.
        using Tables = DrafterVocabularyTables;
        EXPECT_THROW((void)paired.extendColdPlan(target, allocator, hostId, Tables::MirroredBesideShard), std::invalid_argument);
        PhysicalMemoryPlanBuilder member;
        for (const auto &row : target.resources()) member.add(row);
        member.add(execution, additional, 512);
        const auto sharded = paired.extendColdPlan(member.build(), allocator, hostId, Tables::MirroredBesideShard).build();
        EXPECT_EQ(sharded.find(allocator)->bytes(additional), paired.retainedBytes() + 512u);
        EXPECT_EQ(sharded.find(allocator)->bytes(primary), 4096u);
        EXPECT_THROW((void)paired.extendColdPlan(target, allocator, otherId), std::invalid_argument);
    }
}

TEST(DeepSeekV4DrafterWeightPlan, CommittedCPUContextRetainsPreparedOwnerAndWritesOnlyLiveSlots)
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
    const auto quote = DrafterPairedWeightRequirements::declare(model->concreteLoader(), device);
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
    const GraphArenaStorageEntry ringRoot{deepseek4::DSPARK_RING,
        {.name = deepseek4::bufferIdName(deepseek4::DSPARK_RING), .role = BufferRole::INOUT,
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
    EXPECT_THROW((void)DeepSeekV4PreparedDrafter::materializeCPU(model, quote, device, memory), std::logic_error);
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
        auto sidecar = std::make_shared<const DeepSeekV4PreparedDrafter>(
            DeepSeekV4PreparedDrafter::materializeCPU(model, quote, device, memory));
        EXPECT_EQ(memory->remainingAdmittedNewAllocationBytes(device, primary), targetRemaining);
        EXPECT_EQ(memory->remainingAdmittedNewAllocationBytes(device, retained), 0u);
        EXPECT_EQ(memory->remainingAdmittedNewAllocationBytes(device, staging), joined.find(allocator)->bytes(staging));
        const auto &fc = sidecar->global(DrafterGlobalWeight::MainProjection);
        ASSERT_TRUE(fc.prepared);
        EXPECT_EQ(fc.identity.model_id, quote.weightPlan().strategy().model_id);
        EXPECT_NE(fc.identity.model_id, targetId);
        auto &gemm = sidecar->globalGemm(DrafterGlobalWeight::MainProjection);
        EXPECT_EQ(&sidecar->globalGemm(DrafterGlobalWeight::MainProjection), &gemm);
        EXPECT_EQ(sidecar->stage(0, DrafterStageWeight::KV).identity.canonical_name, "blk.0.attn_kv.weight");
        EXPECT_THROW(sidecar->stage(quote.manifest().stages(), DrafterStageWeight::KV), std::out_of_range);
        EXPECT_THROW(sidecar->global(DrafterGlobalWeight::TargetEmbedding), std::invalid_argument);
        EXPECT_THROW(sidecar->globalGemm(DrafterGlobalWeight::MainNorm), std::invalid_argument);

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
        initialize(deepseek4::DSPARK_CONTEXT_CAPTURE, 0);
        const auto captureWidth = quote.manifest().captureWidth();
        auto *capture = static_cast<float *>(tensor(deepseek4::DSPARK_CONTEXT_CAPTURE).raw_mutable_data());
        std::fill_n(capture, captureWidth, 1.f);
        std::fill_n(capture + captureWidth, captureWidth, -1.f);
        arena.markWritten(deepseek4::DSPARK_CONTEXT_CAPTURE, device, nullptr);
        initialize(deepseek4::DSPARK_RING, 0xA5);
        const std::array<std::int32_t, 2> positions{layout.window() - 1, layout.window()};
        const DSparkContextAppendArena operands{
            {tensor(deepseek4::DSPARK_CONTEXT_CAPTURE), deepseek4::DSPARK_CONTEXT_CAPTURE},
            {tensor(deepseek4::DSPARK_CONTEXT_PROJECTED), deepseek4::DSPARK_CONTEXT_PROJECTED},
            {tensor(deepseek4::DSPARK_CONTEXT_LATENT), deepseek4::DSPARK_CONTEXT_LATENT},
            NativeIntInput{device, positions.data(), positions.size()},
            {tensor(deepseek4::DSPARK_RING), deepseek4::DSPARK_RING}};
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
        EXPECT_EQ(std::memcmp(tensor(deepseek4::DSPARK_RING).raw_data(), expected.data(), expected.size()), 0);
    }
    EXPECT_EQ(memory->remainingAdmittedNewAllocationBytes(device, retained), quote.retainedBytes());
    EXPECT_EQ(memory->remainingAdmittedNewAllocationBytes(device, primary), targetRemaining);
}

TEST(DeepSeekV4DrafterWeightPlan, PreparedCPUProposalUsesOriginalTargetAndRealizedMarkovPredecessor)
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
    const auto quote = DrafterPairedWeightRequirements::declare(model->concreteLoader(), device);
    const auto &m = quote.manifest();
    const auto layout = m.contextLayout();
    const auto attention = makeDSparkCPUDraftAttentionWorkspace(m, device);
    const auto ffn = makeDSparkCPUDraftFFNWorkspace(m, device);
    const DSparkDraftHeadPolicy sampling{2, 1.f, 1.f};
    const auto head = makeDSparkCPUProposalWorkspace(m, device, sampling.topK);
    auto inventory = std::vector<GraphArenaStorageEntry>(attention.begin(), attention.end());
    inventory.insert(inventory.end(), ffn.begin(), ffn.end());
    inventory.insert(inventory.end(), head.begin(), head.end());
    const GraphArenaStorageEntry ringRoot{deepseek4::DSPARK_RING,
        {.name = deepseek4::bufferIdName(deepseek4::DSPARK_RING), .role = BufferRole::INOUT,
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
    using G = DrafterGlobalWeight;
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
    auto sidecar = std::make_shared<const DeepSeekV4PreparedDrafter>(
        DeepSeekV4PreparedDrafter::materializeCPU(model, quote, device, memory));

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
        upload(deepseek4::DSPARK_RING, std::as_bytes(std::span(ring)));
        ASSERT_TRUE(executor.execute(graph, context.get()));
        EXPECT_EQ(std::memcmp(tensor(deepseek4::DSPARK_RING).raw_data(), ring.data(), ring.size()), 0);
        EXPECT_NE(std::memcmp(tensor(deepseek4::DSPARK_TRUNK).raw_data(), trunk.data(), trunk.size() * sizeof(float)), 0);
        // The separate recorded kernel replay owns numerical correctness. Here
        // compare the graph's pointer/position handoff at the producer seam.
        runCPUDeepSeekV4DSparkBlockAttention({.blockRows = rows, .heads = g.heads, .format = format, .window = m.window(),
            .scale = 1.f / std::sqrt(static_cast<float>(format.headDim)), .rope = m.rope(), .positions = positions.data(),
            .query = readF(deepseek4::DSPARK_QUERY), .blockKV = readF(deepseek4::DSPARK_KV), .ring = ring.data(),
            .sinks = sinks.data(), .output = expected.data()}, decoded);
        EXPECT_EQ(std::memcmp(tensor(deepseek4::DSPARK_ATTN).raw_data(), expected.data(), expected.size() * sizeof(float)), 0);
        const auto *ids = readF(deepseek4::DSPARK_ROUTE_IDS), *weights = readF(deepseek4::DSPARK_ROUTE_WEIGHTS);
        const auto *routed = readF(deepseek4::DSPARK_ROUTED), *shared = readF(deepseek4::DSPARK_SHARED), *merged = readF(deepseek4::DSPARK_COMBINED);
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
        const auto *input = readI(deepseek4::DSPARK_BLOCK_IDS), *support = readI(deepseek4::DSPARK_SUPPORT), *proposal = readI(deepseek4::DSPARK_PROPOSALS);
        const auto *probabilities = readF(deepseek4::DSPARK_PROBABILITY), *confidence = readF(deepseek4::DSPARK_CONFIDENCE);
        const double firstMass = 1.0 / (1.0 + std::exp(-0.25));
        int previous = first;
        for (int row = 0; row < rows; ++row)
        {
            EXPECT_EQ(input[row], row == 0 ? first : m.noiseToken());
            EXPECT_EQ(readI(deepseek4::DSPARK_POSITIONS)[row], positions[row]);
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
        upload(deepseek4::DSPARK_SUPPORT, std::as_bytes(std::span(guardIds)));
        upload(deepseek4::DSPARK_PROBABILITY, std::as_bytes(std::span(guardMass)));
        ASSERT_TRUE(executor.execute(greedy, context.get()));
        EXPECT_EQ(std::memcmp(tensor(deepseek4::DSPARK_RING).raw_data(), ring.data(), ring.size()), 0);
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

TEST(DeepSeekV4DrafterWeightPlan, CPUExactTargetStorageRejectsMissingWrongAndAliasedRoots)
{
    using namespace deepseek4;
    using B = BufferId;
    auto model = deepSeekV4MetadataFixture();
    const auto draft = draftDirectory(model);
    const DeepSeekV4DrafterManifest manifest(model, draft);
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

TEST(DeepSeekV4DrafterWeightPlan, CPUCanonicalStorageBindsItsExactPMAAndRetiresTypedControls)
{
    using namespace deepseek4;
    auto model = deepSeekV4MetadataFixture();
    const auto draft = draftDirectory(model);
    const DeepSeekV4DrafterManifest manifest(model, draft);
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
            EXPECT_TRUE(unique.insert(entry.id).second) << deepseek4::bufferIdName(entry.id);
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

TEST(DeepSeekV4DrafterWeightPlan, CPUHCTapePublishesOnlySelectedLayersAndLiveSuffix)
{
    using namespace deepseek4;
    using B = BufferId;
    auto target = deepSeekV4MetadataFixture();
    const auto draft = draftDirectory(target);
    const DeepSeekV4DrafterManifest m(target, draft);
    const auto device = DeviceId::cpu();
    const int rows = m.window() + 3, hc = 4, hidden = m.hidden();
    const auto root = [&](B id, int n, int width) -> GraphArenaStorageEntry {
        return {id, {.name = deepseek4::bufferIdName(id), .role = BufferRole::INOUT,
            .shape = {static_cast<std::size_t>(n), static_cast<std::size_t>(width)},
            .tensor_type = BufferTensorType::FP32, .device = device}};
    };
    const std::array entries{root(B::HIDDEN_STATE, rows, hc * hidden), root(deepseek4::DSPARK_CONTEXT_CAPTURE, m.window(), m.captureWidth())};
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
    const auto view = [&](B id) { return FloatBinding(dynamic_cast<TensorBase &>(*arena.getTensor(id)), id); };
    const auto trunk = view(B::HIDDEN_STATE), tape = view(deepseek4::DSPARK_CONTEXT_CAPTURE);
    auto *trunkData = static_cast<float *>(trunk.tensor->raw_mutable_data());
    auto *tapeData = static_cast<float *>(tape.tensor->raw_mutable_data());
    const auto layers = m.targetLayers();
    ASSERT_TRUE(std::ranges::equal(layers, std::array{0, 2})); // GGUF boundaries are one past the selected layer.
    std::int32_t live = 0;
    const NativeIntInput count{device, &live, 1};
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
        arena.markWritten(deepseek4::DSPARK_CONTEXT_CAPTURE, device, nullptr);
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
