/**
 * @file DeepSeekV4DrafterManifest.cpp
 * @brief Authenticate a DSpark or NextN drafter directory against its target directory.
 */
#include "DeepSeekV4DrafterManifest.h"
#include "DeepSeekV4Config.h"
#include "kernels/common/NativeEmbeddingLayout.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace llaminar2::deepseek4
{
namespace
{
using Type = GGUFTensorType;

/** @brief Report a source contract failure without entering another model path. */
void require(bool valid, std::string_view field)
{
    if (!valid) throw std::invalid_argument("DeepSeek-V4 drafter source: " + std::string(field));
}

/** @return One mandatory field from the original directory. */
const GGUFValue &field(const GGUFModel &model, const std::string &key)
{
    const auto it = model.metadata.find(key);
    require(it != model.metadata.end(), key);
    return it->second;
}

/** @return A checked positive integer representable by native CPU kernel indices. */
int positive(std::uint64_t value, std::string_view key)
{
    require(value > 0 && value <= std::numeric_limits<int>::max(), key);
    return static_cast<int>(value);
}

/** @return Finite positive FP32 checkpoint policy value. */
float scalar(const GGUFModel &model, const std::string &key)
{
    const auto &v = field(model, key);
    require(v.type == GGUFValueType::FLOAT32 && v.data.size() == sizeof(float), key);
    const float f = v.asFloat32();
    require(f > 0 && std::isfinite(f), key);
    return f;
}

/** @return The exact GGUF bool; optional fields carry the upstream V4 meaning. */
bool flag(const GGUFModel &model, const char *key, bool defaultValue)
{
    if (!model.hasMetadata(key)) return defaultValue;
    const auto &value = field(model, key);
    require(value.type == GGUFValueType::BOOL && value.data.size() == 1 && value.data[0] <= 1, key);
    return value.data[0] == 1;
}

/** @brief Verify native row geometry and checked byte/offset extents. */
template <class Supports>
DrafterWeightSource bindTensorWith(const GGUFModel &model, DrafterFile file, const std::string &name,
                                  std::initializer_list<std::uint64_t> shape, Supports supports)
{
    const auto *info = model.findTensor(name);
    require(info && info->dimensions.size() == shape.size(), name + " rank");
    // ModelLoader normalizes only matrices to [out,in]. The role's source
    // shape stays in file order [in,out,(expert)] for native block accounting.
    if (shape.size() == 2)
        require(std::ranges::equal(info->dimensions.rbegin(), info->dimensions.rend(), shape.begin(), shape.end()), name + " shape");
    else
        require(std::ranges::equal(info->dimensions, shape), name + " shape");
    require(supports(info->type), name + " codebook");
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    const auto block = info->isQuantized() ? info->getBlockSize() : std::size_t{1};
    const auto bytes = info->getTypeSize();
    require(block && bytes && *shape.begin() % block == 0, name + " row block geometry");
    std::uint64_t extent = *shape.begin() / block;
    for (auto it = shape.begin() + 1; it != shape.end(); ++it)
    {
        const auto d = *it;
        require(d && extent <= max / d, name + " element extent");
        extent *= d;
    }
    require(extent && extent <= max / bytes && info->size_bytes == extent * bytes &&
            info->offset <= max - info->size_bytes, name + " byte extent");
    return {file, *info};
}

/** @brief Bind a draft operand from its explicitly supported original codebook set. */
DrafterWeightSource bindTensor(const GGUFModel &model, DrafterFile file, const std::string &name,
                              std::initializer_list<std::uint64_t> shape, std::initializer_list<Type> types)
{
    return bindTensorWith(model, file, name, shape, [&](Type t) { return std::ranges::find(types, t) != types.end(); });
}

/** @return True for an existing target-native embedding or matrix codebook; preparation remains backend-owned. */
bool targetTableType(Type type)
{
    return type == Type::F32 || type == Type::F16 || type == Type::BF16 ||
           NativeEmbeddingLayout::supports(ggufToTensorType(type));
}

/** @brief Check the shared token-ID namespace, not independent text-rendering defaults. */
void matchTokenizer(const GGUFModel &target, const GGUFModel &draft)
{
    const auto compare = [&](const std::string &key) {
        const auto &x = field(target, key);
        const auto &y = field(draft, key);
        require(x.type == y.type && x.data == y.data && x.array_length == y.array_length &&
                x.array_element_type == y.array_element_type && x.string_array_value == y.string_array_value, key);
    };
    for (const auto *model : {&target, &draft})
        for (const auto &[key, value] : model->metadata)
            if (key.starts_with("tokenizer.ggml.") && key != "tokenizer.ggml.mask_token_id" &&
                key != "tokenizer.ggml.add_bos_token" && key != "tokenizer.ggml.add_eos_token" &&
                key != "tokenizer.ggml.clean_spaces" && key != "tokenizer.ggml.padding_token_id")
                compare(key);
    // DSpark never tokenizes, renders text, or pads model inputs: the target
    // owns those policies. Its semantic BOS/EOS IDs, byte strings, token types
    // and preprocessing vocabulary still must identify the same space.
}

/** @return The method of a drafter directory, from its own architecture and layer declaration. */
DrafterMethod methodOf(const GGUFModel &draft)
{
    if (draft.architecture == "dflash") return DrafterMethod::DSparkBlock;
    require(draft.architecture == "deepseek4" && draft.hasMetadata("deepseek4.nextn_predict_layers"),
        "general.architecture must be dflash (DSpark) or deepseek4 with nextn_predict_layers (NextN)");
    return DrafterMethod::LearnedNextN;
}

/** @brief Source encodings of dense draft matrices; the exporter writes Q8_0 or lossless BF16. */
constexpr std::initializer_list<Type> kProjection{Type::Q8_0, Type::BF16, Type::F32};
constexpr std::initializer_list<Type> kFP32{Type::F32};
} // namespace

void DeepSeekV4DrafterManifest::bindGlobal(const GGUFModel &draft, DrafterGlobalWeight role, const std::string &name,
    std::initializer_list<std::uint64_t> shape, std::initializer_list<GGUFTensorType> types)
{
    globals_[static_cast<std::size_t>(role)] = bindTensor(draft, DrafterFile::Draft, name, shape, types);
    ++owned_tensors_;
}

DeepSeekV4DrafterManifest::DeepSeekV4DrafterManifest(const GGUFModel &target, const GGUFModel &draft)
    : method_(methodOf(draft))
{
    const DeepSeekV4Config main(target);
    const bool nextn = method_ == DrafterMethod::LearnedNextN;
    const std::string arch = draft.architecture + ".";
    const auto key = [&](const char *name) { return arch + name; };
    const auto count = [&](const char *name) { return field(draft, key(name)).asUInt64Checked(); };
    const auto dim = [&](const char *name) { return static_cast<std::uint64_t>(positive(count(name), name)); };
    const auto blocks = dim("block_count");
    if (nextn)
    {
        // An MTP-only file numbers its layer after the target's layers.
        require(count("nextn_predict_layers") == 1, "NextN requires exactly one learned layer");
        require(blocks == static_cast<std::uint64_t>(main.layers()) + 1, "NextN block_count must be the target's layers plus one");
        first_block_ = main.layers();
    }
    const auto stages = nextn ? std::uint64_t{1} : blocks;
    const auto ratios = field(draft, key("attention.compress_ratios")).asUInt64Array();
    require(ratios.size() == blocks && std::ranges::all_of(ratios.begin() + first_block_, ratios.end(), [](auto n) { return n == 0; }) &&
            count("hash_layer_count") <= static_cast<std::uint64_t>(first_block_),
            "draft requires uncompressed window attention and score-only routing");
    const auto clampArray = [&](const std::string &name) -> const GGUFValue & {
        const auto &values = field(draft, name);
        require(values.type == GGUFValueType::ARRAY && values.array_element_type == GGUFValueType::FLOAT32 &&
                values.array_length == blocks && values.data.size() == blocks * sizeof(float), name);
        return values;
    };
    const auto routedKey = key("swiglu_clamp_exp"), sharedKey = key("swiglu_clamp_shexp");
    const auto &routedClamps = clampArray(routedKey);
    const auto &sharedClamps = clampArray(sharedKey);
    const auto clamp = [](const GGUFValue &values, std::size_t layer, const std::string &name) {
        float value;
        std::memcpy(&value, values.data.data() + layer * sizeof(value), sizeof(value));
        require(std::isfinite(value) && value >= 0.0f, name);
        return ExpertSwiGLUActivationPolicy::fromOperandLimit(value);
    };
    require(count("expert_gating_func") == 4 && flag(draft, key("expert_weights_norm").c_str(), false), "requires normalized sqrtsoftplus routing");
    const auto hidden = dim("embedding_length");
    require(hidden == static_cast<std::uint64_t>(main.hidden()), "target/draft embedding width");
    hidden_ = main.hidden();
    context_limit_ = std::min(main.contextLength(), positive(count("context_length"), "context_length"));
    window_ = positive(count("attention.sliding_window"), "attention.sliding_window");
    require(window_ > 1 && window_ <= context_limit_, "draft position/window extent");
    const auto hd = dim("attention.key_length");
    const auto rd = dim("rope.dimension_count");
    require(hd <= kMaxHeadDim && rd < hd && count("attention.value_length") == hd &&
            count("attention.head_count_kv") == 1, "draft requires one representable shared key/value latent");
    kv_format_ = {static_cast<int>(hd), static_cast<int>(rd)};
    require(kv_format_.valid(), "packed draft key/value geometry");
    rope_ = RopePolicy::make(kv_format_.ropeDim, scalar(draft, key("rope.freq_base")), 0, 1.0f, 32.0f, 1.0f);
    norm_eps_ = scalar(draft, key("attention.layer_norm_rms_epsilon"));

    matchTokenizer(target, draft);
    const auto vocab = static_cast<std::uint64_t>(main.vocab());
    const auto &tokens = field(target, "tokenizer.ggml.tokens");
    require(tokens.type == GGUFValueType::ARRAY && tokens.array_element_type == GGUFValueType::STRING &&
            tokens.array_length == vocab && tokens.string_array_value.size() == vocab, "target vocabulary");

    const auto hc = dim("hyper_connection.count");
    require(hc <= 4, "native draft hyper-connection kernels require at most four streams");
    const auto mix = (2 + hc) * hc;
    const auto hcWidth = hc * hidden;
    using G = DrafterGlobalWeight;
    bindGlobal(draft, G::HCHeadFn, "output_hc_fn.weight", {hcWidth, hc}, kFP32);
    bindGlobal(draft, G::HCHeadBase, "output_hc_base.weight", {hc}, kFP32);
    bindGlobal(draft, G::HCHeadScale, "output_hc_scale.weight", {1}, kFP32);
    globals_[static_cast<std::size_t>(G::TargetEmbedding)] =
        bindTensorWith(target, DrafterFile::Target, "token_embd.weight", {hidden, vocab}, targetTableType);
    globals_[static_cast<std::size_t>(G::TargetOutput)] =
        bindTensorWith(target, DrafterFile::Target, "output.weight", {hidden, vocab}, targetTableType);
    if (nextn) bindNextN(draft, main.layers());
    else bindDSpark(target, draft, main.layers());
    require(!nextn || hc == static_cast<std::uint64_t>(main.hcMult()), "NextN must continue the target's residual streams");
    require(block_size_ <= context_limit_ && window_ <= std::numeric_limits<int>::max() - block_size_ &&
        window_ <= std::numeric_limits<int>::max() / static_cast<int>(hc), "draft position/window extent");

    const auto heads = dim("attention.head_count");
    const auto querySize = heads * hd;
    const auto groups = dim("attention.output_group_count");
    const auto outRank = dim("attention.output_lora_rank");
    const auto qr = dim("attention.q_lora_rank");
    const auto expert = dim("expert_count");
    const auto ff = dim("expert_feed_forward_length");
    const auto shared = ff * dim("expert_shared_count");
    const auto selected = dim("expert_used_count");
    require(selected <= expert && groups <= heads && heads % groups == 0, "expert top-k or output group geometry");
    // Native primitive task counters multiply rows by their feature or head width.
    const auto rowWidth = [&](std::uint64_t width, const char *what) {
        require(width <= static_cast<std::uint64_t>(std::numeric_limits<int>::max() / block_size_), what);
        return positive(width, what);
    };
    (void)rowWidth(selected * ff, "routed intermediate task extent");
    (void)rowWidth(selected * hidden, "routed output task extent");
    block_ = {
        .vocab = rowWidth(vocab, "vocabulary task extent"),
        .hc = static_cast<int>(hc),
        .hcWidth = rowWidth(hcWidth, "HC trunk task extent"),
        .hcMix = rowWidth(mix, "HC mix task extent"),
        .sinkhornIterations = positive(count("hyper_connection.sinkhorn_iterations"), "Sinkhorn iterations"),
        .heads = static_cast<int>(heads),
        .queryWidth = rowWidth(querySize, "query task extent"),
        .queryRank = rowWidth(qr, "query LoRA task extent"),
        .outputGroups = static_cast<int>(groups),
        .outputRank = static_cast<int>(outRank),
        .outputWidth = rowWidth(groups * outRank, "output LoRA task extent"),
        .experts = rowWidth(expert, "router task extent"),
        .selectedExperts = static_cast<int>(selected),
        .expertWidth = static_cast<int>(ff),
        .sharedWidth = rowWidth(shared, "shared expert task extent"),
        .hcEps = scalar(draft, key("hyper_connection.epsilon")),
        .routeScale = scalar(draft, key("expert_weights_scale")),
    };
    stages_.resize(stages);
    policies_.reserve(stages_.size());
    for (std::size_t i = 0; i < stages_.size(); ++i)
    {
        policies_.push_back({clamp(routedClamps, first_block_ + i, routedKey), clamp(sharedClamps, first_block_ + i, sharedKey)});
        const std::string prefix = "blk." + std::to_string(sourceLayer(i)) + ".";
        using S = DrafterStageWeight;
        const auto add = [&](S role, const char *name, std::initializer_list<std::uint64_t> shape,
                             std::initializer_list<Type> types) {
            stages_[i][static_cast<std::size_t>(role)] = bindTensor(draft, DrafterFile::Draft, prefix + name, shape, types);
            ++owned_tensors_;
        };
        add(S::AttentionNorm, "attn_norm.weight", {hidden}, kFP32);
        add(S::FFNNorm, "ffn_norm.weight", {hidden}, kFP32);
        add(S::HCAttnFn, "hc_attn_fn.weight", {hcWidth, mix}, kFP32);
        add(S::HCAttnBase, "hc_attn_base.weight", {mix}, kFP32);
        add(S::HCAttnScale, "hc_attn_scale.weight", {3}, kFP32);
        add(S::HCFFNFn, "hc_ffn_fn.weight", {hcWidth, mix}, kFP32);
        add(S::HCFFNBase, "hc_ffn_base.weight", {mix}, kFP32);
        add(S::HCFFNScale, "hc_ffn_scale.weight", {3}, kFP32);
        add(S::AttentionSinks, "attn_sinks.weight", {heads}, kFP32);
        add(S::QueryA, "attn_q_a.weight", {hidden, qr}, kProjection);
        add(S::QueryANorm, "attn_q_a_norm.weight", {qr}, kFP32);
        add(S::QueryB, "attn_q_b.weight", {qr, querySize}, kProjection);
        add(S::KV, "attn_kv.weight", {hidden, hd}, kProjection);
        add(S::KVNorm, "attn_kv_a_norm.weight", {hd}, kFP32);
        add(S::AttentionOutputA, "attn_output_a.weight", {querySize / groups, groups * outRank}, kProjection);
        add(S::AttentionOutputB, "attn_output_b.weight", {groups * outRank, hidden}, kProjection);
        add(S::Router, "ffn_gate_inp.weight", {hidden, expert}, kProjection);
        add(S::RouterBias, "exp_probs_b.bias", {expert}, kFP32);
        add(S::ExpertGate, "ffn_gate_exps.weight", {hidden, ff, expert}, {Type::MXFP4});
        add(S::ExpertDown, "ffn_down_exps.weight", {ff, hidden, expert}, {Type::MXFP4});
        add(S::ExpertUp, "ffn_up_exps.weight", {hidden, ff, expert}, {Type::MXFP4});
        add(S::SharedGate, "ffn_gate_shexp.weight", {hidden, shared}, kProjection);
        add(S::SharedDown, "ffn_down_shexp.weight", {shared, hidden}, kProjection);
        add(S::SharedUp, "ffn_up_shexp.weight", {hidden, shared}, kProjection);
    }

    // Every tensor has exactly one meaning. Only llama.cpp's MTP-only file may
    // repeat the target's own tables; they are compared, never materialized.
    std::size_t repeated = 0;
    if (nextn)
        for (const auto *name : {"token_embd.weight", "output.weight", "output_norm.weight"})
            repeated += draft.findTensor(name) != nullptr;
    require(draft.tensors.size() == owned_tensors_ + repeated, "unexpected draft tensor count");
}

void DeepSeekV4DrafterManifest::bindDSpark(const GGUFModel &target, const GGUFModel &draft, int targetLayers)
{
    block_size_ = positive(field(draft, "dflash.block_size").asUInt64Checked(), "block_size");
    require(flag(draft, "dflash.sample_from_anchor", true) && flag(draft, "dflash.has_confidence_head", true) &&
            !flag(draft, "dflash.hyper_connection.single_pass", false), "requires the V4 anchor/noise and confidence policy");
    const auto boundaries = field(draft, "dflash.target_layers").asUInt64Array();
    require(!boundaries.empty() && boundaries.size() <= static_cast<std::size_t>(targetLayers) &&
            boundaries.front() > 0 && boundaries.back() <= static_cast<std::uint64_t>(targetLayers) &&
            std::ranges::is_sorted(boundaries) && std::ranges::adjacent_find(boundaries) == boundaries.end(), "target_layers boundaries");
    for (const auto b : boundaries) target_layers_.push_back(static_cast<int>(b - 1));
    const auto hidden = static_cast<std::uint64_t>(hidden_), vocab = target.vocab_size;
    capture_width_ = positive(hidden * boundaries.size(), "main capture width");
    const auto noise = field(draft, "tokenizer.ggml.mask_token_id").asUInt64Checked();
    require(noise < vocab, "tokenizer.ggml.mask_token_id is outside target vocabulary");
    noise_token_ = static_cast<int>(noise);
    const auto *markov = draft.findTensor("markov_w1.weight");
    require(markov && markov->dimensions.size() == 2, "markov_w1.weight rank");
    markov_rank_ = positive(markov->dimensions.back(), "Markov rank");
    const auto rank = static_cast<std::uint64_t>(markov_rank_);
    require(hidden + rank <= static_cast<std::uint64_t>(std::numeric_limits<int>::max() / block_size_), "confidence task extent");
    using G = DrafterGlobalWeight;
    bindGlobal(draft, G::MainProjection, "fc.weight", {static_cast<std::uint64_t>(capture_width_), hidden}, kProjection);
    bindGlobal(draft, G::MainNorm, "enc.output_norm.weight", {hidden}, kFP32);
    bindGlobal(draft, G::OutputNorm, "output_norm.weight", {hidden}, kFP32);
    bindGlobal(draft, G::MarkovInput, "markov_w1.weight", {rank, vocab}, kProjection);
    bindGlobal(draft, G::MarkovOutput, "markov_w2.weight", {rank, vocab}, kProjection);
    bindGlobal(draft, G::Confidence, "conf_proj.weight", {hidden + rank, 1}, kProjection);
}

void DeepSeekV4DrafterManifest::bindNextN(const GGUFModel &draft, int targetLayers)
{
    // The layer continues the last target residual, not a mean of selected layers.
    block_size_ = 1;
    target_layers_ = {targetLayers - 1};
    const auto hidden = static_cast<std::uint64_t>(hidden_);
    capture_width_ = positive(hidden * field(draft, "deepseek4.hyper_connection.count").asUInt64Checked(), "residual capture width");
    const auto prefix = "blk." + std::to_string(targetLayers) + ".nextn.";
    using G = DrafterGlobalWeight;
    bindGlobal(draft, G::JointProjection, prefix + "eh_proj.weight", {2 * hidden, hidden}, kProjection);
    bindGlobal(draft, G::EmbeddingNorm, prefix + "enorm.weight", {hidden}, kFP32);
    bindGlobal(draft, G::HiddenNorm, prefix + "hnorm.weight", {hidden}, kFP32);
    bindGlobal(draft, G::OutputNorm, prefix + "shared_head_norm.weight", {hidden}, kFP32);
}

const DrafterWeightSource &DeepSeekV4DrafterManifest::global(DrafterGlobalWeight role) const
{
    const auto &source = globals_.at(static_cast<std::size_t>(role));
    require(source.file != DrafterFile::Absent, std::string(drafterMethodName(method_)) + " drafter has no such global role");
    return source;
}

const DrafterWeightSource &DeepSeekV4DrafterManifest::stage(std::size_t layer, DrafterStageWeight role) const
{
    return stages_.at(layer).at(static_cast<std::size_t>(role));
}
} // namespace llaminar2::deepseek4
