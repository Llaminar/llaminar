/**
 * @file NemoChonkConfig.cpp
 * @brief Fail-closed GGUF metadata and tensor-directory authentication for NemoChonk.
 */
#include "NemoChonkConfig.h"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace llaminar2
{
    namespace
    {
        [[noreturn]] void reject(const std::string &key, const std::string &reason)
        {
            throw std::invalid_argument("nemochonk: " + key + ": " + reason);
        }

        const GGUFValue &required(const GGUFModel &model, const std::string &key)
        {
            const auto it = model.metadata.find(key);
            if (it == model.metadata.end())
                reject(key, "required metadata is missing");
            return it->second;
        }

        uint32_t requiredUInt32(const GGUFModel &model, const std::string &key)
        {
            uint64_t val = 0;
            try
            {
                val = required(model, key).asUInt64Checked();
            }
            catch (const std::exception &e)
            {
                reject(key, e.what());
            }
            if (val > std::numeric_limits<uint32_t>::max())
                reject(key, "value exceeds uint32 range");
            return static_cast<uint32_t>(val);
        }

        float requiredPositiveFloat(const GGUFModel &model, const std::string &key)
        {
            const auto &raw = required(model, key);
            if (raw.type != GGUFValueType::FLOAT32 || raw.data.size() != sizeof(float))
                reject(key, "requires FLOAT32 scalar");
            const float val = raw.asFloat32();
            if (!std::isfinite(val) || val <= 0.0f)
                reject(key, "requires finite positive FLOAT32");
            return val;
        }

        std::vector<uint64_t> uintOrArray(const GGUFModel &model, const std::string &key, uint32_t expected_len)
        {
            const auto &raw = required(model, key);
            if (raw.type == GGUFValueType::ARRAY)
            {
                auto arr = raw.asUInt64Array();
                if (arr.size() != expected_len)
                    reject(key, "array length " + std::to_string(arr.size()) + " != block_count " + std::to_string(expected_len));
                return arr;
            }
            return std::vector<uint64_t>(expected_len, raw.asUInt64Checked());
        }

        void requireTensor(const GGUFModel &model, const std::string &name)
        {
            if (!model.findTensor(name))
                reject(name, "required tensor missing from GGUF directory");
        }
    } // namespace

    NemoChonkConfig::NemoChonkConfig(const GGUFModel &model)
    {
        if (model.architecture != "nemochonk")
            reject("general.architecture", "expected 'nemochonk', got '" + model.architecture + "'");

        const uint32_t total_blocks = requiredUInt32(model, "nemochonk.block_count");
        predictor_layers_ = model.hasMetadata("nemochonk.nextn_predict_layers")
                                ? requiredUInt32(model, "nemochonk.nextn_predict_layers")
                                : 0u;
        if (total_blocks == 0 || predictor_layers_ > 1 || total_blocks <= predictor_layers_)
            reject("nemochonk.block_count", "requires >=1 main block and 0 or 1 nextn block");
        main_layers_ = total_blocks - predictor_layers_;

        activations_.compute = requiredUInt32(model, "nemochonk.embedding_length");
        activations_.residual_streams = requiredUInt32(model, "nemochonk.hyper_connection.count");
        if (activations_.compute == 0 || activations_.residual_streams != 3u)
            reject("nemochonk.hyper_connection.count", "requires 3-stream wide residual and positive embedding_length");
        activations_.trunk = activations_.compute * activations_.residual_streams;
        activations_.terminal_head = activations_.compute;

        context_length_ = requiredUInt32(model, "nemochonk.context_length");
        rms_norm_eps_ = requiredPositiveFloat(model, "nemochonk.attention.layer_norm_rms_epsilon");

        // GDP geometry
        gdp_.num_heads = requiredUInt32(model, "nemochonk.ssm.group_count");
        const uint32_t dt_rank = requiredUInt32(model, "nemochonk.ssm.time_step_rank");
        gdp_.key_head_dim = requiredUInt32(model, "nemochonk.ssm.state_size");
        gdp_.inner_size = requiredUInt32(model, "nemochonk.ssm.inner_size");
        gdp_.conv_kernel = requiredUInt32(model, "nemochonk.ssm.conv_kernel");
        gdp_.householder_steps = 3u;
        if (gdp_.num_heads == 0 || dt_rank != gdp_.num_heads || gdp_.key_head_dim != 128u ||
            gdp_.inner_size != 64u * gdp_.num_heads || gdp_.conv_kernel != 4u)
            reject("nemochonk.ssm", "unsupported GDP geometry (requires d_state=128, d_v=64, conv_kernel=4, dt_rank=group_count)");
        gdp_.value_head_dim = gdp_.inner_size / gdp_.num_heads;
        gdp_.conv_channels = gdp_.num_heads * (gdp_.key_head_dim + gdp_.householder_steps * (gdp_.key_head_dim + gdp_.value_head_dim));
        if (const auto it = model.metadata.find("nemochonk.ssm.decay_min"); it != model.metadata.end())
        {
            gdp_.decay_min = it->second.asFloat32();
        }

        // MQA + DSA Lightning Indexer geometry
        mqa_.query_heads = requiredUInt32(model, "nemochonk.attention.head_count");
        mqa_.kv_heads = 1u;
        mqa_.head_dim = requiredUInt32(model, "nemochonk.attention.key_length");
        const uint32_t v_len = requiredUInt32(model, "nemochonk.attention.value_length");
        if (mqa_.query_heads == 0 || mqa_.head_dim == 0 || v_len != mqa_.head_dim)
            reject("nemochonk.attention", "invalid MQA head dimensions");
        mqa_.indexer_heads = requiredUInt32(model, "nemochonk.attention.indexer.head_count");
        mqa_.indexer_dim = requiredUInt32(model, "nemochonk.attention.indexer.key_length");
        mqa_.indexer_top_k = requiredUInt32(model, "nemochonk.attention.indexer.top_k");
        mqa_.layer_norm_eps = requiredPositiveFloat(model, "nemochonk.attention.layer_norm_epsilon");
        if (mqa_.indexer_heads == 0 || mqa_.indexer_dim == 0 || mqa_.indexer_top_k == 0)
            reject("nemochonk.attention.indexer", "invalid DSA indexer geometry");

        // MoE & Dense FFN geometry
        moe_.expert_count = requiredUInt32(model, "nemochonk.expert_count");
        moe_.top_k = requiredUInt32(model, "nemochonk.expert_used_count");
        moe_.shared_count = requiredUInt32(model, "nemochonk.expert_shared_count");
        moe_.latent_dim = requiredUInt32(model, "nemochonk.moe_latent_size");
        moe_.weights_scale = requiredPositiveFloat(model, "nemochonk.expert_weights_scale");
        const uint32_t gating = requiredUInt32(model, "nemochonk.expert_gating_func");
        if (gating != 2u || moe_.shared_count != 1u || moe_.expert_count == 0 ||
            moe_.top_k == 0 || moe_.top_k > moe_.expert_count || moe_.latent_dim == 0)
            reject("nemochonk.moe", "requires sigmoid gating (2), 1 shared expert, valid expert/latent geometry");
        if (const auto it = model.metadata.find("nemochonk.expert_weights_norm"); it != model.metadata.end())
        {
            moe_.weights_norm = (it->second.asUInt64() != 0);
        }
        const auto &bias_space_val = required(model, "nemochonk.router_bias_space");
        const std::string bias_space = bias_space_val.asString();
        if (bias_space != "score" && bias_space != "logit")
            reject("nemochonk.router_bias_space", "expected 'score' or 'logit', got '" + bias_space + "'");
        moe_.router_bias_on_logits = (bias_space == "logit");
        moe_.relu_clamp = 16.0f;

        // Per-layer arrays
        const auto kv_arr = uintOrArray(model, "nemochonk.attention.head_count_kv", total_blocks);
        const auto ff_arr = uintOrArray(model, "nemochonk.feed_forward_length", total_blocks);
        const auto exp_ff_arr = uintOrArray(model, "nemochonk.expert_feed_forward_length", total_blocks);

        mixers_.resize(total_blocks);
        ffns_.resize(total_blocks);
        gdp_ordinals_.assign(total_blocks, -1);
        mqa_ordinals_.assign(total_blocks, -1);

        for (uint32_t i = 0; i < total_blocks; ++i)
        {
            if (kv_arr[i] == 0)
            {
                mixers_[i] = NemoChonkMixer::GatedDeltaProduct;
                if (i < main_layers_)
                {
                    gdp_ordinals_[i] = static_cast<int>(gdp_layers_.size());
                    gdp_layers_.push_back(i);
                }
            }
            else if (kv_arr[i] == 1)
            {
                mixers_[i] = NemoChonkMixer::SparseMQA;
                if (i < main_layers_)
                {
                    mqa_ordinals_[i] = static_cast<int>(mqa_layers_.size());
                    mqa_layers_.push_back(i);
                }
            }
            else
            {
                reject("nemochonk.attention.head_count_kv", "layer " + std::to_string(i) + " must have 0 (GDP) or 1 (MQA) KV heads");
            }

            if (exp_ff_arr[i] > 0)
            {
                if (ff_arr[i] != 0)
                    reject("nemochonk.feed_forward_length", "layer " + std::to_string(i) + " cannot have both dense and MoE FFN");
                if (moe_.expert_intermediate == 0)
                    moe_.expert_intermediate = static_cast<uint32_t>(exp_ff_arr[i]);
                else if (moe_.expert_intermediate != static_cast<uint32_t>(exp_ff_arr[i]))
                    reject("nemochonk.expert_feed_forward_length", "non-uniform expert intermediate dim at layer " + std::to_string(i));
                ffns_[i] = NemoChonkFFN::LatentShortcutMoE;
            }
            else if (ff_arr[i] > 0)
            {
                if (moe_.dense_intermediate == 0)
                    moe_.dense_intermediate = static_cast<uint32_t>(ff_arr[i]);
                else if (moe_.dense_intermediate != static_cast<uint32_t>(ff_arr[i]))
                    reject("nemochonk.feed_forward_length", "non-uniform dense FFN dim at layer " + std::to_string(i));
                ffns_[i] = NemoChonkFFN::Dense;
            }
            else
            {
                ffns_[i] = NemoChonkFFN::None;
            }
        }

        // Authenticate vocabulary size from token_embd.weight
        const auto *embd = model.findTensor("token_embd.weight");
        const auto *head = model.findTensor("output.weight");
        if (!embd || embd->dimensions.size() != 2 || embd->dimensions[1] != activations_.compute)
            reject("token_embd.weight", "missing or mismatched embedding table shape");
        if (!head || head->dimensions != embd->dimensions)
            reject("output.weight", "missing or mismatched LM head shape");
        vocabulary_size_ = static_cast<uint32_t>(embd->dimensions[0]);
        if (model.hasMetadata("nemochonk.vocab_size"))
        {
            const uint32_t mv = requiredUInt32(model, "nemochonk.vocab_size");
            if (mv != vocabulary_size_)
                reject("nemochonk.vocab_size", "disagrees with token_embd.weight row count");
        }

        // Authenticate trunk global readout tensors when this is a trunk GGUF (not MTP-only sidecar).
        if (model.findTensor("output_norm.weight"))
        {
            requireTensor(model, "hc_head_read.weight");
        }
    }

} // namespace llaminar2
