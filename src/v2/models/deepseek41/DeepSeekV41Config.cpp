/**
 * @file DeepSeekV41Config.cpp
 * @brief Fail-closed parsing of the `deepseek41` GGUF text contract.
 */
#include "DeepSeekV41Config.h"

#include "kernels/deepseek41/DeepSeekV41KVFormat.h"
#include "loaders/ImmutableRowTable.h"
#include "loaders/ModelLoader.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
namespace
{
[[noreturn]] void reject(const std::string &key, const std::string &reason)
{
    throw std::invalid_argument("deepseek41: " + key + ": " + reason);
}

/** @brief Checked access to the `deepseek41.*` directory. */
struct Directory
{
    const GGUFModel &model;

    static std::string name(const std::string &suffix) { return "deepseek41." + suffix; }
    const GGUFValue &at(const std::string &suffix) const
    {
        const auto found = model.metadata.find(name(suffix));
        if (found == model.metadata.end()) reject(name(suffix), "required metadata is missing");
        return found->second;
    }
    int nonNegative(const std::string &suffix) const
    {
        std::uint64_t value = 0;
        try { value = at(suffix).asUInt64Checked(); }
        catch (const std::invalid_argument &error) { reject(name(suffix), error.what()); }
        if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) reject(name(suffix), "exceeds int range");
        return static_cast<int>(value);
    }
    int positive(const std::string &suffix) const
    {
        const int value = nonNegative(suffix);
        if (value == 0) reject(name(suffix), "requires a positive value");
        return value;
    }
    float real(const std::string &suffix) const
    {
        const auto &raw = at(suffix);
        if (raw.type != GGUFValueType::FLOAT32 || raw.data.size() != sizeof(float)) reject(name(suffix), "requires a FLOAT32 scalar");
        const float value = raw.asFloat32();
        if (!std::isfinite(value)) reject(name(suffix), "requires a finite value");
        return value;
    }
    std::vector<std::int64_t> integers(const std::string &suffix) const
    {
        try { return at(suffix).asInt64Array(); }
        catch (const std::invalid_argument &error) { reject(name(suffix), error.what()); }
    }
    std::vector<float> reals(const std::string &suffix, std::size_t minimum) const
    {
        const auto &raw = at(suffix);
        if (raw.type != GGUFValueType::ARRAY || raw.array_element_type != GGUFValueType::FLOAT32 ||
            raw.data.size() != raw.array_length * sizeof(float))
            reject(name(suffix), "requires a FLOAT32 array");
        if (raw.array_length < minimum) reject(name(suffix), "shorter than block_count");
        std::vector<float> values(raw.array_length);
        std::memcpy(values.data(), raw.data.data(), raw.data.size());
        return values;
    }
    /** @brief Strictly increasing layer indices inside the model. */
    std::vector<int> layerList(const std::string &suffix, int layers) const
    {
        std::vector<int> result;
        for (const std::int64_t value : integers(suffix))
        {
            if (value < 0 || value >= layers || (!result.empty() && value <= result.back()))
                reject(name(suffix), "requires increasing layer indices below block_count");
            result.push_back(static_cast<int>(value));
        }
        return result;
    }
    void tensor(const std::string &tensorName, const std::vector<std::uint64_t> &shape) const
    {
        const auto *found = model.findTensor(tensorName);
        if (!found) reject(tensorName, "required tensor is missing");
        if (found->dimensions != shape) reject(tensorName, "tensor shape does not match declared geometry");
    }
};

bool contains(const std::vector<int> &values, int value) { return std::ranges::binary_search(values, value); }

DeepSeekV41EngramGeometry parseEngram(const Directory &in, int layers, int vocab, int hidden)
{
    DeepSeekV41EngramGeometry out;
    out.layers = in.layerList("ple.layers", layers);
    if (out.layers.empty()) reject("deepseek41.ple.layers", "requires at least one layer");
    out.maximumOrder = in.positive("ple.ngram_size");
    if (out.maximumOrder < 2) reject("deepseek41.ple.ngram_size", "requires at least bigrams");
    out.headsPerOrder = in.positive("ple.heads_per_ngram");
    out.rowElements = in.positive("embedding_length_per_layer_input");
    out.multipliers = in.integers("ple.layer_multipliers");
    out.offsets = in.integers("ple.head_offsets");
    out.primes = in.integers("ple.head_vocab_sizes");
    const std::size_t heads = out.layers.size() * static_cast<std::size_t>(out.rowsPerLayer());
    if (out.multipliers.size() != out.layers.size() * static_cast<std::size_t>(out.maximumOrder))
        reject("deepseek41.ple.layer_multipliers", "requires one multiplier per layer and order");
    if (out.offsets.size() != heads || out.primes.size() != heads)
        reject("deepseek41.ple.head_offsets", "requires one offset and modulus per layer, order and head");
    const int compressed = in.positive("engram.compressed_vocab_size");
    // The running hash is signed 64-bit; a product that overflowed would silently select foreign rows.
    for (const std::int64_t value : out.multipliers)
        if (value <= 0 || value > std::numeric_limits<std::int64_t>::max() / compressed)
            reject("deepseek41.ple.layer_multipliers", "hash product exceeds 64 bits");
    std::int64_t next = 0;
    for (std::size_t i = 0; i < heads; ++i)
    {
        if (out.offsets[i] != next || out.primes[i] <= 0) reject("deepseek41.ple.head_offsets", "bucket ranges must be contiguous");
        next += out.primes[i];
    }
    out.rows = static_cast<std::uint64_t>(next);
    const auto map = in.integers("engram.token_map");
    if (map.size() != static_cast<std::size_t>(vocab)) reject("deepseek41.engram.token_map", "requires one entry per vocabulary id");
    out.tokenMap.reserve(map.size());
    for (const std::int64_t value : map)
    {
        if (value < 0 || value >= compressed) reject("deepseek41.engram.token_map", "entry outside the compressed vocabulary");
        out.tokenMap.push_back(static_cast<std::int32_t>(value));
    }
    const int pad = in.nonNegative("engram.pad_token_id");
    if (pad >= vocab) reject("deepseek41.engram.pad_token_id", "outside the vocabulary");
    out.compressedPad = out.tokenMap[static_cast<std::size_t>(pad)];

    const auto width = static_cast<std::uint64_t>(out.rowElements);
    in.tensor("per_layer_token_embd.weight", {out.rows, width});
    const auto type = in.model.findTensor("per_layer_token_embd.weight")->type;
    out.tableType = static_cast<std::uint32_t>(type);
    try { out.rowBytes = ImmutableRowTableSource{.rows = out.rows, .row_elements = width, .format = type}.rowBytes(); }
    catch (const std::invalid_argument &error) { reject("per_layer_token_embd.weight", error.what()); }
    const auto d = static_cast<std::uint64_t>(hidden);
    for (const int layer : out.layers)
    {
        const std::string p = "blk." + std::to_string(layer) + ".";
        in.tensor(p + "engram_kv.weight", {d * (DeepSeekV41Config::kHCMult + 1), width * out.rowsPerLayer()});
        in.tensor(p + "engram_gate.weight", {DeepSeekV41Config::kHCMult, d});
    }
    return out;
}
} // namespace

void DeepSeekV41EngramGeometry::hash(int layerIndex, std::span<const std::int32_t> history, std::span<std::int64_t> out) const
{
    const auto order = static_cast<std::size_t>(maximumOrder), width = static_cast<std::size_t>(headsPerOrder);
    if (layerIndex < 0 || static_cast<std::size_t>(layerIndex) >= layers.size() || history.size() != order ||
        out.size() != static_cast<std::size_t>(rowsPerLayer()))
        throw std::invalid_argument("deepseek41: Engram hash extents do not match the geometry");
    const std::int64_t *factor = multipliers.data() + static_cast<std::size_t>(layerIndex) * order;
    const std::size_t base = static_cast<std::size_t>(layerIndex) * out.size();
    // Products are positive and their xor stays below 2^63, so % equals the official floored modulus.
    std::int64_t rolling = history[0] * factor[0];
    for (std::size_t n = 1; n < order; ++n)
    {
        rolling ^= history[n] * factor[n];
        for (std::size_t h = 0; h < width; ++h)
        {
            const std::size_t i = (n - 1) * width + h;
            out[i] = rolling % primes[base + i] + offsets[base + i];
        }
    }
}

DeepSeekV41Config::DeepSeekV41Config(const GGUFModel &model)
{
    const Directory in{model};
    if (model.architecture != "deepseek41") reject("general.architecture", "requires deepseek41, got " + model.architecture);
    layers = in.positive("block_count");
    hidden = in.positive("embedding_length");
    heads = in.positive("attention.head_count");
    if (in.positive("attention.head_count_kv") != 1) reject("deepseek41.attention.head_count_kv", "attention is single-latent MQA");
    headDim = in.positive("attention.key_length");
    if (in.positive("attention.value_length") != headDim) reject("deepseek41.attention.value_length", "requires K == V width");
    ropeDim = in.positive("rope.dimension_count");
    if (ropeDim % 2 != 0 || ropeDim > headDim) reject("deepseek41.rope.dimension_count", "requires an even width within the head");
    qLoraRank = in.positive("attention.q_lora_rank");
    outputGroups = in.positive("attention.output_group_count");
    if (heads % outputGroups != 0) reject("deepseek41.attention.output_group_count", "must divide the head count");
    outputLoraRank = in.positive("attention.output_lora_rank");
    window = in.positive("attention.sliding_window");
    experts = in.positive("expert_count");
    expertsUsed = in.positive("expert_used_count");
    if (expertsUsed > experts) reject("deepseek41.expert_used_count", "exceeds expert_count");
    expertIntermediate = in.positive("expert_feed_forward_length");
    if (in.positive("expert_shared_count") != 1) reject("deepseek41.expert_shared_count", "requires exactly one shared expert");
    if (in.nonNegative("hash_layer_count") != 0) reject("deepseek41.hash_layer_count", "token-id routing is not part of this architecture");
    routeScale = in.real("expert_weights_scale");
    const auto &normalized = in.at("expert_weights_norm");
    if (normalized.type != GGUFValueType::BOOL || normalized.data.size() != 1 || normalized.data[0] == 0)
        reject("deepseek41.expert_weights_norm", "requires normalized top-k weights");
    if (in.positive("expert_gating_func") != 4) reject("deepseek41.expert_gating_func", "requires sqrtsoftplus gating (4)");
    indexerHeads = in.positive("attention.indexer.head_count");
    indexerHeadDim = in.positive("attention.indexer.key_length");
    if (indexerHeadDim < ropeDim) reject("deepseek41.attention.indexer.key_length", "must hold the rotary dims");
    indexerTopK = in.positive("attention.indexer.top_k");
    if (!deepseek41::WindowKVFormat{headDim}.valid() || !deepseek41::CompressedKVFormat{headDim}.valid() ||
        !deepseek41::IndexKeyFormat{indexerHeadDim}.valid())
        reject("deepseek41.attention.key_length", "stored records need widths that are multiples of 32");
    candidateSource = in.nonNegative("attention.indexer.candidate_source_layer");
    candidateBlocks = in.positive("attention.indexer.candidate_top_k_blocks");
    candidateBlockSize = in.positive("attention.indexer.candidate_block_size");
    // The newest block may hold one entry; the others are full. With fewer than top-k candidates the official
    // selection falls through to arbitrary excluded entries.
    if (static_cast<std::int64_t>(candidateBlocks - 1) * candidateBlockSize + 1 < indexerTopK)
        reject("deepseek41.attention.indexer.candidate_top_k_blocks", "candidates cannot fill the shortlist");
    if (in.positive("hyper_connection.count") != kHCMult) reject("deepseek41.hyper_connection.count", "kernels support four residual copies");
    sinkhornIters = in.positive("hyper_connection.sinkhorn_iterations");
    hcEps = in.real("hyper_connection.epsilon");
    normEps = in.real("attention.layer_norm_rms_epsilon");
    contextLength = in.positive("context_length");
    vocab = static_cast<int>(model.vocab_size);
    if (vocab <= 0) reject("tokenizer.ggml.tokens", "vocabulary size is unknown");

    const auto count = static_cast<std::size_t>(layers);
    const auto ratios = in.integers("attention.compress_ratios");
    if (ratios.size() < count) reject("deepseek41.attention.compress_ratios", "shorter than block_count");
    const auto routedLimit = in.reals("swiglu_clamp_exp", count), sharedLimit = in.reals("swiglu_clamp_shexp", count);
    const auto kvSources = in.layerList("attention.kv_source_layers", layers);
    const auto indexSources = in.layerList("attention.indexer.source_layers", layers);
    if (kvSources.empty()) reject("deepseek41.attention.kv_source_layers", "requires at least one layer");
    if (!contains(kvSources, candidateSource) || candidateSource != kvSources.back())
        reject("deepseek41.attention.indexer.candidate_source_layer", "must be the last KV source");
    last_kv_source_ = kvSources.back();
    engram = parseEngram(in, layers, vocab, hidden);

    const auto original = in.positive("rope.scaling.original_context_length");
    const auto windowRope = deepseek4::RopePolicy::make(ropeDim, in.real("rope.freq_base"), 0, 1.0f, 32.0f, 1.0f);
    const auto compressedRope = deepseek4::RopePolicy::make(
        ropeDim, in.real("attention.compress_rope_freq_base"), original, in.real("rope.scaling.factor"),
        in.real("rope.scaling.yarn_beta_fast"), in.real("rope.scaling.yarn_beta_slow"));
    const auto clamp = [](const char *key, float limit) {
        try { return ExpertSwiGLUActivationPolicy::fromOperandLimit(limit); }
        catch (const std::invalid_argument &error) { reject(key, error.what()); }
    };

    const auto d = static_cast<std::uint64_t>(hidden), hd = static_cast<std::uint64_t>(headDim),
               rank = static_cast<std::uint64_t>(qLoraRank), h = static_cast<std::uint64_t>(heads),
               e = static_cast<std::uint64_t>(experts), ff = static_cast<std::uint64_t>(expertIntermediate),
               low = static_cast<std::uint64_t>(outputGroups) * static_cast<std::uint64_t>(outputLoraRank),
               ih = static_cast<std::uint64_t>(indexerHeads), id = static_cast<std::uint64_t>(indexerHeadDim);
    in.tensor("token_embd.weight", {static_cast<std::uint64_t>(vocab), d});
    in.tensor("output.weight", {static_cast<std::uint64_t>(vocab), d});
    in.tensor("output_norm.weight", {d});

    policy_.resize(count);
    int kvSource = -1, shortlist = -1, imageBiases = 0;
    for (int il = 0; il < layers; ++il)
    {
        auto &policy = policy_[static_cast<std::size_t>(il)];
        const auto ratio = ratios[static_cast<std::size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";
        if (ratio < 0 || ratio > 2) reject("deepseek41.attention.compress_ratios", "unsupported ratio at layer " + std::to_string(il));
        policy.ratio = static_cast<int>(ratio);
        const bool ownsKV = contains(kvSources, il), selects = contains(indexSources, il);
        if (ownsKV) kvSource = il;
        if (selects) shortlist = il;
        if (ratio == 0)
        {
            if (ownsKV || selects) reject("deepseek41.attention.kv_source_layers", "a window-only layer cannot be a source");
        }
        else
        {
            if (ownsKV && !selects) reject("deepseek41.attention.indexer.source_layers", "every KV source must select its own shortlist");
            if (kvSource < 0 || policy_[static_cast<std::size_t>(kvSource)].ratio != policy.ratio)
                reject("deepseek41.attention.compress_ratios", "layer " + std::to_string(il) + " has no KV source with its ratio");
            policy.kind = ownsKV    ? DeepSeekV41AttentionKind::Source
                          : selects ? DeepSeekV41AttentionKind::Select
                                    : DeepSeekV41AttentionKind::Reuse;
            policy.kvSource = kvSource;
            policy.shortlistSource = shortlist;
            policy.publishesCandidates = il == candidateSource;
            policy.usesCandidates = selects && il > candidateSource;
        }
        policy.rope = ratio == 0 ? windowRope : compressedRope;
        policy.routedSwiGLU = clamp("deepseek41.swiglu_clamp_exp", routedLimit[static_cast<std::size_t>(il)]);
        policy.sharedSwiGLU = clamp("deepseek41.swiglu_clamp_shexp", sharedLimit[static_cast<std::size_t>(il)]);
        if (const auto at = std::ranges::find(engram.layers, il); at != engram.layers.end())
            policy.engramIndex = static_cast<int>(at - engram.layers.begin());

        // ModelLoader publishes 2D tensors as [rows, columns]; expert stacks keep GGUF order.
        constexpr std::uint64_t mix = (2 + kHCMult) * kHCMult;
        for (const char *part : {"attn", "ffn"})
        {
            const std::string hc = p + "hc_" + part;
            in.tensor(hc + "_fn.weight", {mix, d * kHCMult});
            // Its rounding error reaches every stream, so the mixer kernel reads the published FP32 values directly.
            if (model.findTensor(hc + "_fn.weight")->type != GGUFTensorType::F32) reject(hc + "_fn.weight", "the mixer reads FP32 only");
            in.tensor(hc + "_base.weight", {mix});
            in.tensor(hc + "_scale.weight", {3});
            in.tensor(p + part + "_norm.weight", {d});
        }
        in.tensor(p + "attn_q_a.weight", {rank, d});
        in.tensor(p + "attn_q_a_norm.weight", {rank});
        in.tensor(p + "attn_q_b.weight", {hd * h, rank});
        in.tensor(p + "attn_kv.weight", {hd, d});
        in.tensor(p + "attn_kv_a_norm.weight", {hd});
        in.tensor(p + "attn_sinks.weight", {h});
        in.tensor(p + "attn_output_a.weight", {low, hd * h / static_cast<std::uint64_t>(outputGroups)});
        // The grouped kernel reads the native payload; every other matrix goes through a prepared engine.
        if (const auto type = model.findTensor(p + "attn_output_a.weight")->type;
            type != GGUFTensorType::F32 && type != GGUFTensorType::BF16 && type != GGUFTensorType::Q8_0)
            reject(p + "attn_output_a.weight", "the grouped output projection reads FP32, BF16 and Q8_0 only");
        in.tensor(p + "attn_output_b.weight", {d, low});
        if (ownsKV)
        {
            in.tensor(p + "attn_compressor_kv.weight", {hd, d});
            in.tensor(p + "attn_compressor_norm.weight", {hd});
            if (ratio > 1) in.tensor(p + "attn_compressor_gate.weight", {hd, d});
            in.tensor(p + "indexer.attn_k.weight", {id, hd});
            in.tensor(p + "indexer.k_norm.weight", {id});
        }
        if (selects)
        {
            in.tensor(p + "indexer.attn_q_b.weight", {ih * id, rank});
            in.tensor(p + "indexer.proj.weight", {ih, d});
        }
        in.tensor(p + "ffn_gate_inp.weight", {e, d});
        in.tensor(p + "exp_probs_b.bias", {e});
        in.tensor(p + "ffn_gate_exps.weight", {d, ff, e});
        in.tensor(p + "ffn_up_exps.weight", {d, ff, e});
        in.tensor(p + "ffn_down_exps.weight", {ff, d, e});
        in.tensor(p + "ffn_gate_shexp.weight", {ff, d});
        in.tensor(p + "ffn_up_shexp.weight", {ff, d});
        in.tensor(p + "ffn_down_shexp.weight", {d, ff});
        if (model.findTensor(p + "exp_probs_b_vl.bias"))
        {
            in.tensor(p + "exp_probs_b_vl.bias", {e});
            ++imageBiases;
        }
    }
    if (imageBiases != 0 && imageBiases != layers) reject("exp_probs_b_vl.bias", "a vision checkpoint needs it on every layer");
    visionCapable = imageBiases == layers;
}

int DeepSeekV41Config::suffixInputs(int layer, int length) const noexcept
{
    if (layer <= last_kv_source_) return length;
    const std::int64_t needed = 1 + static_cast<std::int64_t>(window - 1) * (layers - layer);
    return static_cast<int>(std::min<std::int64_t>(length, needed));
}

int DeepSeekV41Config::chunkInputs(int layer, int chunk, int rowsAfter) const noexcept
{
    if (layer <= last_kv_source_) return chunk;
    return std::clamp(suffixInputs(layer, chunk + rowsAfter) - rowsAfter, 0, chunk);
}

std::uint64_t DeepSeekV41Config::compressedStateBytes(std::uint64_t positions) const noexcept
{
    const auto entry = static_cast<std::uint64_t>(deepseek41::CompressedKVFormat{headDim}.bytes() +
                                                  deepseek41::IndexKeyFormat{indexerHeadDim}.bytes());
    std::uint64_t total = 0;
    for (const auto &policy : policy_)
        if (policy.kind == DeepSeekV41AttentionKind::Source) total += positions / static_cast<std::uint64_t>(policy.ratio) * entry;
    return total;
}
} // namespace llaminar2
