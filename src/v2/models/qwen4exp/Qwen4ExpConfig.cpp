/**
 * @file Qwen4ExpConfig.cpp
 * @brief Fail-closed parsing of the published qwen4exp GGUF text-model contract.
 *
 * Metadata names and dimensions follow llama.cpp converter revision
 * 1b70350c92563449576bcbbf552994b1d1ed847d and Qwen checkpoint revision
 * de4b8e4d43b917e7706784d8bb445c9af86a3540. Array subtypes are decoded exactly;
 * no model payload, hash mirror, prepared weight, or independent storage ledger
 * is created here. GGUF norm weights are the converter's final gains.
 */
#include "Qwen4ExpConfig.h"
#include "Qwen4ExpPublishedGeometry.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace llaminar2
{
    namespace
    {
        /** @brief Reject an unauthenticated model contract with a precise source key. */
        [[noreturn]] void reject(const std::string &key, const std::string &reason)
        {
            throw std::invalid_argument("qwen4exp: " + key + ": " + reason);
        }

        /** @brief Resolve a required raw metadata value without synthesizing defaults. */
        const GGUFValue &required(const GGUFModel &model, const std::string &key)
        {
            const auto found = model.metadata.find(key);
            if (found == model.metadata.end())
                reject(key, "required metadata is missing");
            return found->second;
        }

        /** @brief Read an unsigned scalar with exact subtype, size and range validation. */
        uint32_t unsignedValue(const GGUFModel &model, const std::string &key)
        {
            uint64_t value;
            try { value = required(model, key).asUInt64Checked(); }
            catch (const std::invalid_argument &error) { reject(key, error.what()); }
            if (value > std::numeric_limits<uint32_t>::max())
                reject(key, "value exceeds uint32 geometry");
            return static_cast<uint32_t>(value);
        }

        /** @brief Authenticate an explicitly declared published-checkpoint dimension. */
        uint32_t dimension(const GGUFModel &model, const std::string &suffix, uint32_t expected)
        {
            const std::string key = "qwen4exp." + suffix;
            const auto value = unsignedValue(model, key);
            if (value != expected)
                reject(key, "published Flash Next geometry requires " + std::to_string(expected) +
                            ", got " + std::to_string(value));
            return value;
        }

        /** @brief Decode a required exact-width metadata array with contextual diagnostics. */
        std::vector<uint64_t> integers(const GGUFModel &model, const std::string &suffix)
        {
            const std::string key = "qwen4exp." + suffix;
            try { return required(model, key).asUInt64Array(); }
            catch (const std::invalid_argument &error) { reject(key, error.what()); }
        }

        /** @brief Require a finite positive exported floating scalar rather than a loader default. */
        float positiveFloat(const GGUFModel &model, const std::string &suffix)
        {
            const std::string key = "qwen4exp." + suffix;
            const auto &raw = required(model, key);
            if (raw.type != GGUFValueType::FLOAT32 || raw.data.size() != sizeof(float))
                reject(key, "requires an exact FLOAT32 scalar");
            const float value = raw.asFloat32();
            if (!std::isfinite(value) || value <= 0)
                reject(key, "requires a finite positive value");
            return value;
        }

        /** @brief Resolve a source tensor and authenticate its canonical loader shape. */
        const GGUFTensorInfo &tensor(
            const GGUFModel &model, const std::string &name, const std::vector<uint64_t> &shape)
        {
            const auto *source = model.findTensor(name);
            if (!source)
                reject(name, "required tensor directory entry is missing");
            if (source->dimensions != shape)
                reject(name, "tensor shape does not match declared model geometry");
            return *source;
        }
    }

    Qwen4ExpConfig::Qwen4ExpConfig(const GGUFModel &model)
    {
        namespace published = qwen4exp::published;
        if (model.architecture != "qwen4exp")
            reject("general.architecture", "requires qwen4exp, got " + model.architecture);

        const uint32_t raw_compute = unsignedValue(model, "qwen4exp.embedding_length");
        const auto *spec = published::findByComputeWidth(raw_compute);
        if (!spec)
            reject("qwen4exp.embedding_length",
                   "published qwen4exp geometry requires 2048 or 2560, got " + std::to_string(raw_compute));

        activations_.compute = raw_compute;
        hc_.branches = dimension(model, "hyper_connection.count", spec->branches);
        hc_.gate_rank = dimension(model, "hyper_connection.low_rank", spec->gate_rank);
        // Only HC branches widen the residual. Attention, experts and LM head
        // retain compute width even at the predictor and pipeline boundaries.
        activations_.trunk = activations_.compute * hc_.branches;
        activations_.terminal_head = activations_.compute;
        context_length_ = dimension(model, "context_length", spec->context_length);
        const uint32_t total_layers = unsignedValue(model, "qwen4exp.block_count");
        predictor_layers_ = model.hasMetadata("qwen4exp.nextn_predict_layers")
            ? unsignedValue(model, "qwen4exp.nextn_predict_layers") : 0;
        if (predictor_layers_ > 1 || total_layers != spec->main_layers + predictor_layers_)
            reject("qwen4exp.block_count", "requires " + std::to_string(spec->main_layers) +
                   " main blocks and zero or one exported nextn block");
        main_layers_ = total_layers - predictor_layers_;
        const uint32_t attention_interval = dimension(model, "full_attention_interval", spec->attention_interval);

        gdn_ = {
            .key_heads = dimension(model, "ssm.group_count", spec->ssm_key_heads),
            .value_heads = dimension(model, "ssm.time_step_rank", spec->ssm_value_heads),
            .head_dimension = dimension(model, "ssm.state_size", spec->ssm_head_dim),
            .value_width = dimension(model, "ssm.inner_size", spec->ssm_value_width),
            .convolution_kernel = dimension(model, "ssm.conv_kernel", spec->ssm_conv_kernel)};
        qsa_.query_heads = dimension(model, "attention.head_count", spec->query_heads);
        qsa_.kv_heads = dimension(model, "attention.head_count_kv", spec->kv_heads);
        qsa_.head_dimension = dimension(model, "attention.key_length", spec->head_dim);
        dimension(model, "attention.value_length", qsa_.head_dimension);
        qsa_.rotary_dimension = dimension(model, "rope.dimension_count", spec->rotary_dim);
        qsa_.indexer_query_heads = dimension(model, "attention.indexer.head_count", spec->indexer_query_heads);
        qsa_.indexer_dimension = dimension(model, "attention.indexer.key_length", spec->indexer_dim);
        // The converter splits indexer Q/K: K has exactly one head, proved by
        // the actual projection shape below (there is no GGUF KV-head key).
        qsa_.indexer_key_heads = spec->indexer_key_heads;
        qsa_.selected_token_budget = dimension(model, "attention.indexer.top_k", spec->selected_token_budget);
        const auto ratios = integers(model, "attention.compress_ratios");
        if (ratios.size() != total_layers)
            reject("qwen4exp.attention.compress_ratios", "requires one entry per main/predictor block");
        qsa_.compression_ratio = spec->compression_ratio;
        qsa_.selected_complete_blocks = qsa_.selected_token_budget / qsa_.compression_ratio;
        qsa_.maximum_selected_tokens = qsa_.selected_token_budget + qsa_.compression_ratio - 1;
        const auto recurrent = model.metadata.find("qwen4exp.attention.recurrent_layers");
        if (recurrent != model.metadata.end())
        {
            const auto &raw = recurrent->second;
            if (raw.type != GGUFValueType::ARRAY || raw.array_element_type != GGUFValueType::BOOL ||
                raw.array_length != total_layers || raw.data.size() != total_layers)
                reject(recurrent->first, "requires one BOOL per main/predictor block");
        }
        for (uint32_t layer = 0; layer < total_layers; ++layer)
        {
            const bool sparse = layer >= main_layers_ || (layer + 1) % attention_interval == 0;
            if (ratios[layer] != (sparse ? qsa_.compression_ratio : 0u))
                reject("qwen4exp.attention.compress_ratios", "invalid compression at block " + std::to_string(layer));
            if (recurrent != model.metadata.end() && recurrent->second.data[layer] != (sparse ? 0u : 1u))
                reject(recurrent->first, "mixer identity disagrees at block " + std::to_string(layer));
            mixers_.push_back(sparse ? Qwen4ExpMixer::SparseAttention : Qwen4ExpMixer::GatedDeltaNet);
            retained_gdn_sources_.push_back(sparse ? Qwen4ExpRetainedGDNSources{} :
                qwen4ExpRetainedGDNSources(layer, [&](const std::string &name, GGUFTensorType format) {
                    const auto *source = model.findTensor(name);
                    return source && source->type == format;
                }));
            const bool has_m1_hc_ffn_sources = hasQwen4ExpRetainedM1HCFFNSources(
                layer, [&](const std::string &name, GGUFTensorType format) {
                    const auto *source = model.findTensor(name);
                    return source && source->type == format;
                });
            retained_m1_hc_ffn_sources_.push_back(layer < main_layers_ && has_m1_hc_ffn_sources);
            retained_m1_hc_ffn_predictor_sources_.push_back(layer >= main_layers_ && has_m1_hc_ffn_sources);
            if (sparse)
            {
                const std::string prefix = "blk." + std::to_string(layer) + ".indexer.";
                tensor(model, prefix + "q_proj.weight", {qsa_.indexer_query_heads * qsa_.indexer_dimension, activations_.compute});
                tensor(model, prefix + "k_proj.weight", {qsa_.indexer_dimension, activations_.compute});
            }
        }
        experts_ = {
            .count = dimension(model, "expert_count", spec->expert_count),
            .selected = dimension(model, "expert_used_count", spec->expert_used_count),
            .intermediate = dimension(model, "expert_feed_forward_length", spec->expert_intermediate),
            .shared_intermediate = dimension(model, "expert_shared_feed_forward_length", spec->expert_shared_intermediate)};

        const auto layers = integers(model, "ple.layers");
        if (layers != std::vector<uint64_t>{spec->ple_layer})
            reject("qwen4exp.ple.layers", "requires zero-based decoder layer 1");
        ple_.decoder_layer = static_cast<uint32_t>(layers.front());
        ple_.maximum_order = dimension(model, "ple.ngram_size", spec->ngram_order);
        ple_.heads_per_order = dimension(model, "ple.heads_per_ngram", spec->heads_per_order);
        ple_.heads = (ple_.maximum_order - 1) * ple_.heads_per_order;
        ple_.row_elements = dimension(model, "embedding_length_per_layer_input", spec->ple_row_elements);
        ple_.convolution_kernel = dimension(model, "ple.conv_kernel", spec->ple_kernel);
        // Qwen4 PLE dilates by maximum ngram order; this is operator semantics,
        // not a configurable GGUF field or GDN's kernel-minus-one history.
        ple_.convolution_dilation = ple_.maximum_order;
        ple_.convolution_history = (ple_.convolution_kernel - 1) * ple_.convolution_dilation;
        ple_.hash_reset_token = dimension(model, "ple.eos_token_id", generationStopTokens[0]);
        ple_.multipliers = integers(model, "ple.layer_multipliers");
        ple_.head_offsets = integers(model, "ple.head_offsets");
        ple_.head_vocab_sizes = integers(model, "ple.head_vocab_sizes");
        if (ple_.multipliers.size() != ple_.maximum_order ||
            ple_.head_offsets.size() != ple_.heads || ple_.head_vocab_sizes.size() != ple_.heads)
            reject("qwen4exp.ple", "hash multiplier/head arrays have incorrect lengths");
        for (auto multiplier : ple_.multipliers)
            if (multiplier == 0)
                reject("qwen4exp.ple.layer_multipliers", "zero multiplier destroys suffix identity");

        const auto *table = model.findTensor("per_layer_token_embd.weight");
        if (!table || table->dimensions.size() != 2 || table->dimensions[1] != ple_.row_elements ||
            table->dimensions[0] == 0)
            reject("per_layer_token_embd.weight", "requires canonical [rows," +
                   std::to_string(ple_.row_elements) + "] table directory entry");
        uint64_t previous_end = 0;
        for (uint32_t head = 0; head < ple_.heads; ++head)
        {
            const uint64_t offset = ple_.head_offsets[head];
            const uint64_t count = ple_.head_vocab_sizes[head];
            if (count == 0 || offset < previous_end || offset > table->dimensions[0] ||
                count > table->dimensions[0] - offset)
                reject("qwen4exp.ple.head_offsets", "overlapping or out-of-table head range " + std::to_string(head));
            previous_end = offset + count;
        }
        // Use the source tensor's true format; a Q4_K filename says nothing
        // about the PLE rows (published exports use IQ4_NL, Q5_1, Q8_0, BF16, etc.).
        (void)ggufToTensorType(table->type);
        const size_t block = table->isQuantized() ? table->getBlockSize() : 1;
        const size_t bytes = table->getTypeSize();
        if (block == 0 || bytes == 0 || ple_.row_elements % block != 0)
            reject(table->name, "source format cannot represent independently addressable " +
                   std::to_string(ple_.row_elements) + "-element rows");
        ple_.row_bytes = ple_.row_elements / block * bytes;
        if (table->dimensions[0] > std::numeric_limits<uint64_t>::max() / ple_.row_bytes ||
            table->size_bytes != table->dimensions[0] * ple_.row_bytes)
            reject(table->name, "source extent disagrees with native row block geometry");
        ple_.table = *table;

        vocabulary_size_ = spec->vocab_size;
        tensor(model, "token_embd.weight", {vocabulary_size_, activations_.compute});
        tensor(model, "output.weight", {vocabulary_size_, activations_.terminal_head});
        if (model.hasMetadata("qwen4exp.vocab_size"))
            dimension(model, "vocab_size", vocabulary_size_);
        norm_epsilon_ = positiveFloat(model, "attention.layer_norm_rms_epsilon");
        rotary_base_ = positiveFloat(model, "rope.freq_base");
        const auto sections = integers(model, "rope.dimension_sections");
        if (sections != std::vector<uint64_t>{11, 11, 10} && sections != std::vector<uint64_t>{11, 11, 10, 0})
            reject("qwen4exp.rope.dimension_sections", "requires interleaved sections [11,11,10] with optional zero terminator");
        rotary_sections_ = {11, 11, 10};
    }
}
