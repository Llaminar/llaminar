/**
 * @file TinyModelGGUF.h
 * @brief Tiny random models for tests of graphs, state and serving.
 *
 * The weights are random, so the text of such a model means nothing. Its
 * geometry has every structural feature of the release model, which makes runs
 * comparable with each other: alone or grouped, cold or from a cached prefix.
 * The files have no tokenizer; tests pass token numbers.
 */
#pragma once

#include "loaders/ModelLoader.h"
#include "tensors/FP16Utils.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace llaminar2::test
{
    /** @brief Collects metadata and random tensors, then writes one GGUF file. */
    class TinyGGUF final
    {
    public:
        explicit TinyGGUF(const std::string &architecture) : architecture_(architecture)
        {
            number("general.architecture", architecture);
        }

        /** @brief Set a value of the model itself; @p key gets the architecture as its prefix. */
        template <class T>
        void set(const std::string &key, const T &value) { number(architecture_ + "." + key, value); }
        /** @brief Set a value under its full key: an integer, FP32, bool, string, or an array of them. */
        template <class T>
        void number(const std::string &key, const T &value)
        {
            string(metadata_, key);
            if constexpr (requires { value.begin(); value[0]; } && !std::is_same_v<T, std::string>)
            {
                scalar(metadata_, std::uint32_t(GGUFValueType::ARRAY));
                scalar(metadata_, std::uint32_t(typeOf<typename T::value_type>()));
                scalar(metadata_, std::uint64_t(value.size()));
                for (const auto &entry : value)
                {
                    if constexpr (std::is_same_v<typename T::value_type, std::string>) string(metadata_, entry);
                    else scalar(metadata_, entry);
                }
            }
            else
            {
                scalar(metadata_, std::uint32_t(typeOf<T>()));
                if constexpr (std::is_same_v<T, std::string>) string(metadata_, value);
                else scalar(metadata_, value);
            }
            ++values_;
        }

        /** @brief Add an FP32 tensor of values around @p mean. Shapes name the slowest dimension first. */
        void values(const std::string &name, const std::vector<int> &shape, float mean, float deviation)
        {
            add(name, shape, GGUFTensorType::F32, [&](std::string &out, std::size_t count) {
                while (count--) scalar(out, mean + deviation * normal_(random_));
            });
        }
        /** @brief Add the gains of a norm. */
        void norm(const std::string &name, int size) { values(name, {size}, 1.0f, 0.1f); }
        /** @brief Add a projection in Q8_0; its rows have a length of about @p gain. */
        void matrix(const std::string &name, const std::vector<int> &shape, float gain = 1.0f)
        {
            constexpr int kBlock = 32;
            if (shape.back() % kBlock) throw std::invalid_argument("Q8_0 needs rows of whole blocks: " + name);
            const float deviation = gain / std::sqrt(static_cast<float>(shape.back()));
            add(name, shape, GGUFTensorType::Q8_0, [&](std::string &out, std::size_t count) {
                for (; count; count -= kBlock)
                {
                    float block[kBlock], largest = 0.0f;
                    for (float &value : block) largest = std::max(largest, std::abs(value = deviation * normal_(random_)));
                    const float scale = largest / 127.0f;
                    scalar(out, fp32_to_fp16(scale));
                    for (const float value : block) scalar(out, static_cast<std::int8_t>(std::lround(value / scale)));
                }
            });
        }
        /** @brief Add random four-bit codes in blocks of 32 with one FP16 @p scale each (Q4_0 or IQ4_NL). */
        void nibbles(const std::string &name, const std::vector<int> &shape, GGUFTensorType type, float scale)
        {
            constexpr int kBlock = 32;
            if (shape.back() % kBlock) throw std::invalid_argument("Four-bit rows need whole blocks: " + name);
            add(name, shape, type, [&](std::string &out, std::size_t count) {
                for (; count; count -= kBlock)
                {
                    scalar(out, fp32_to_fp16(scale));
                    for (int word = 0; word < 4; ++word) scalar(out, std::uint32_t(random_()));
                }
            });
        }
        /** @brief Add a projection that the model stores in FP32. */
        void control(const std::string &name, const std::vector<int> &shape)
        {
            values(name, shape, 0.0f, 1.0f / std::sqrt(static_cast<float>(shape.back())));
        }
        /** @brief The same as matrix() in FP32. */
        void dense(const std::string &name, const std::vector<int> &shape, float gain = 1.0f)
        {
            values(name, shape, 0.0f, gain / std::sqrt(static_cast<float>(shape.back())));
        }
        /** @brief Add an FP32 projection that keeps the first @p rows of its @p columns inputs. */
        void identity(const std::string &name, int rows, int columns)
        {
            add(name, {rows, columns}, GGUFTensorType::F32, [&](std::string &out, std::size_t) {
                for (int row = 0; row < rows; ++row)
                    for (int column = 0; column < columns; ++column) scalar(out, row == column ? 1.0f : 0.0f);
            });
        }
        /** @brief Add an INT32 table with @p columns different numbers below @p limit in every row. */
        void choices(const std::string &name, int rows, int columns, int limit)
        {
            add(name, {rows, columns}, GGUFTensorType::I32, [&](std::string &out, std::size_t) {
                std::vector<std::int32_t> order(static_cast<std::size_t>(limit));
                std::iota(order.begin(), order.end(), 0);
                for (int row = 0; row < rows; ++row)
                {
                    std::shuffle(order.begin(), order.end(), random_);
                    for (int column = 0; column < columns; ++column) scalar(out, order[static_cast<std::size_t>(column)]);
                }
            });
        }

        void write(const std::string &path) const
        {
            std::string head = "GGUF";
            scalar(head, std::uint32_t{3});
            scalar(head, tensors_);
            scalar(head, values_);
            head += metadata_ + directory_;
            head.resize((head.size() + 31) / 32 * 32);
            std::ofstream file(path, std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file << head << data_;
        }

    private:
        template <class T>
        static constexpr GGUFValueType typeOf()
        {
            if constexpr (std::is_same_v<T, std::string>) return GGUFValueType::STRING;
            else if constexpr (std::is_same_v<T, bool>) return GGUFValueType::BOOL;
            else if constexpr (std::is_same_v<T, float>) return GGUFValueType::FLOAT32;
            else if constexpr (sizeof(T) == 8) return GGUFValueType::UINT64;
            else return std::is_signed_v<T> ? GGUFValueType::INT32 : GGUFValueType::UINT32;
        }
        template <class T>
        static void scalar(std::string &out, T value)
        {
            static_assert(sizeof(T) <= 8 && std::is_trivially_copyable_v<T>);
            out.append(reinterpret_cast<const char *>(&value), sizeof(value));
        }
        static void string(std::string &out, const std::string &value)
        {
            scalar(out, std::uint64_t(value.size()));
            out += value;
        }
        void add(const std::string &name, const std::vector<int> &shape, GGUFTensorType type,
                 const std::function<void(std::string &, std::size_t)> &fill)
        {
            string(directory_, name);
            scalar(directory_, std::uint32_t(shape.size()));
            std::size_t count = 1;
            for (auto size = shape.rbegin(); size != shape.rend(); ++size)
            {
                scalar(directory_, std::uint64_t(*size));
                count *= static_cast<std::size_t>(*size);
            }
            scalar(directory_, std::uint32_t(type));
            scalar(directory_, std::uint64_t(data_.size()));
            fill(data_, count);
            data_.resize((data_.size() + 31) / 32 * 32);
            ++tensors_;
        }

        std::string architecture_, metadata_, directory_, data_;
        std::uint64_t values_ = 0, tensors_ = 0;
        std::mt19937 random_{7};
        std::normal_distribution<float> normal_;
    };

    inline constexpr int kTinyVocabulary = 30720;

    /** @brief Qwen3: dense attention and FFN layers whose heads and widths divide among one, two, three or six participants. */
    inline void writeTinyQwen3(const std::string &path)
    {
        constexpr int kWidth = 192, kHeads = 12, kKVHeads = 6, kHeadDim = 32, kDense = 576, kLayers = 4;
        TinyGGUF model("qwen3");
        model.number("tokenizer.ggml.token_count", std::uint32_t(kTinyVocabulary));
        for (const auto &[key, value] : std::vector<std::pair<std::string, std::uint32_t>>{
                 {"block_count", kLayers}, {"context_length", 4096}, {"embedding_length", kWidth}, {"feed_forward_length", kDense},
                 {"attention.head_count", kHeads}, {"attention.head_count_kv", kKVHeads},
                 {"attention.key_length", kHeadDim}, {"attention.value_length", kHeadDim}})
            model.set(key, value);
        model.set("attention.layer_norm_rms_epsilon", 1e-6f);
        model.set("rope.freq_base", 1e6f);
        model.matrix("token_embd.weight", {kTinyVocabulary, kWidth}, std::sqrt(float{kWidth}));
        model.norm("output_norm.weight", kWidth);
        model.matrix("output.weight", {kTinyVocabulary, kWidth}, 4.0f);
        for (int layer = 0; layer < kLayers; ++layer)
        {
            const std::string block = "blk." + std::to_string(layer) + ".";
            model.norm(block + "attn_norm.weight", kWidth);
            model.matrix(block + "attn_q.weight", {kHeads * kHeadDim, kWidth});
            model.matrix(block + "attn_k.weight", {kKVHeads * kHeadDim, kWidth});
            model.matrix(block + "attn_v.weight", {kKVHeads * kHeadDim, kWidth});
            model.matrix(block + "attn_output.weight", {kWidth, kHeads * kHeadDim});
            model.norm(block + "attn_q_norm.weight", kHeadDim);
            model.norm(block + "attn_k_norm.weight", kHeadDim);
            model.norm(block + "ffn_norm.weight", kWidth);
            model.matrix(block + "ffn_gate.weight", {kDense, kWidth});
            model.matrix(block + "ffn_up.weight", {kDense, kWidth});
            model.matrix(block + "ffn_down.weight", {kWidth, kDense});
        }
        model.write(path);
    }

    /**
     * @brief Qwen3.5: gated delta nets with an attention layer after every two of them, an MTP
     * predictor, and the token embedding as its head. Everything divides among one, two, three or
     * six participants. All layers change their input little, so predictor and model often agree.
     *
     * @param experts Zero for a dense FFN. Otherwise Qwen3.5-MoE: this many routed experts, four of them for each row, and
     *        a shared one.
     * @param predictor Whether the model has its MTP predictor.
     */
    inline void writeTinyQwen35(const std::string &path, int experts, bool predictor)
    {
        constexpr int kWidth = 192, kHeads = 6, kKVHeads = 6, kHeadDim = 64, kDense = 576, kMainLayers = 6;
        constexpr int kStateHeads = 6, kKey = 64, kValue = 64;
        constexpr float kChange = 0.1f;
        const int predictors = predictor ? 1 : 0;
        const std::uint32_t used = 4;
        std::vector<bool> recurrent{true, true, false, true, true, false, false};
        recurrent.resize(static_cast<std::size_t>(kMainLayers + predictors));
        TinyGGUF model(experts ? "qwen35moe" : "qwen35");
        model.number("tokenizer.ggml.token_count", std::uint32_t(kTinyVocabulary));
        for (const auto &[key, value] : std::vector<std::pair<std::string, std::uint32_t>>{
                 {"block_count", kMainLayers + predictors}, {"context_length", 4096}, {"embedding_length", kWidth},
                 {"attention.head_count", kHeads}, {"attention.head_count_kv", kKVHeads},
                 {"attention.key_length", kHeadDim}, {"attention.value_length", kHeadDim},
                 {"ssm.conv_kernel", 4}, {"ssm.state_size", kKey}, {"ssm.group_count", kStateHeads},
                 {"ssm.time_step_rank", kStateHeads}, {"ssm.inner_size", kStateHeads * kValue},
                 {"full_attention_interval", 3}, {"rope.dimension_count", kHeadDim / 4}})
            model.set(key, value);
        for (const auto &[key, value] : experts
                 ? std::vector<std::pair<std::string, std::uint32_t>>{{"expert_count", static_cast<std::uint32_t>(experts)}, {"expert_used_count", used},
                       {"expert_feed_forward_length", kDense}, {"expert_shared_feed_forward_length", kDense}}
                 : std::vector<std::pair<std::string, std::uint32_t>>{{"feed_forward_length", kDense}})
            model.set(key, value);
        if (predictor) model.set("nextn_predict_layers", std::uint32_t{1});
        model.set("attention.layer_norm_rms_epsilon", 1e-6f);
        model.set("rope.freq_base", 1e7f);
        model.set("rope.dimension_sections", std::vector<std::int32_t>{3, 3, 2, 0});
        model.set("attention.recurrent_layers", recurrent);
        model.matrix("token_embd.weight", {kTinyVocabulary, kWidth}, 4.0f);
        model.norm("output_norm.weight", kWidth);
        for (int layer = 0; layer < kMainLayers + predictors; ++layer)
        {
            const std::string block = "blk." + std::to_string(layer) + ".";
            if (layer == kMainLayers)
            {
                model.identity(block + "nextn.eh_proj.weight", kWidth, 2 * kWidth);
                for (const char *name : {"enorm", "hnorm", "shared_head_norm"}) model.norm(block + "nextn." + name + ".weight", kWidth);
            }
            model.norm(block + "attn_norm.weight", kWidth);
            if (recurrent[static_cast<std::size_t>(layer)])
            {
                constexpr int kKeys = kStateHeads * kKey, kValues = kStateHeads * kValue;
                model.matrix(block + "attn_qkv_gate.weight", {2 * kKeys + 2 * kValues, kWidth});
                model.matrix(block + "ssm_beta_alpha.weight", {2 * kStateHeads, kWidth});
                model.control(block + "ssm_conv1d.weight", {2 * kKeys + kValues, 4});
                model.values(block + "ssm_a", {kStateHeads}, -0.5f, 0.1f); // Negative: the state decays.
                model.values(block + "ssm_dt.bias", {kStateHeads}, 0.0f, 0.5f);
                model.norm(block + "ssm_norm.weight", kValue);
                model.matrix(block + "ssm_out.weight", {kWidth, kValues}, kChange);
            }
            else
            {
                model.matrix(block + "attn_q.weight", {2 * kHeads * kHeadDim, kWidth}); // The query and its gate.
                model.matrix(block + "attn_k.weight", {kKVHeads * kHeadDim, kWidth});
                model.matrix(block + "attn_v.weight", {kKVHeads * kHeadDim, kWidth});
                model.matrix(block + "attn_output.weight", {kWidth, kHeads * kHeadDim}, kChange);
                model.norm(block + "attn_q_norm.weight", kHeadDim);
                model.norm(block + "attn_k_norm.weight", kHeadDim);
            }
            model.norm(block + "post_attention_norm.weight", kWidth);
            if (experts)
            {
                model.values(block + "ffn_gate_inp.weight", {experts, kWidth}, 0.0f, 0.3f);
                model.values(block + "ffn_gate_inp_shexp.weight", {1, kWidth}, 0.0f, 0.1f);
                for (const char *part : {"gate", "up", "down"})
                {
                    const bool down = std::string(part) == "down";
                    const int rows = down ? kWidth : kDense, columns = down ? kDense : kWidth;
                    model.matrix(block + "ffn_" + part + "_exps.weight", {experts, rows, columns}, down ? kChange : 1.0f);
                    model.matrix(block + "ffn_" + part + "_shexp.weight", {rows, columns}, down ? kChange : 1.0f);
                }
                continue;
            }
            model.matrix(block + "ffn_gate.weight", {kDense, kWidth});
            model.matrix(block + "ffn_up.weight", {kDense, kWidth});
            model.matrix(block + "ffn_down.weight", {kWidth, kDense}, kChange);
        }
        model.write(path);
    }
    inline void writeTinyQwen35(const std::string &path) { writeTinyQwen35(path, 0, true); }
    inline void writeTinyQwen35MoE(const std::string &path) { writeTinyQwen35(path, 16, false); }
    inline void writeTinyQwen35MoEWithPredictor(const std::string &path) { writeTinyQwen35(path, 16, true); }

    /**
     * @brief NemoChonk: gated delta product and sparse attention layers in turn, each
     * with a dense FFN, routed experts or no FFN, and a residual of three streams.
     * @param predictor Add an MTP predictor. It starts from the embedding of the next token and all
     *        layers change their input little, so predictor and model often agree on a token.
     */
    inline void writeTinyNemoChonk(const std::string &path, bool predictor)
    {
        constexpr int kWidth = 256, kHeads = 4, kHeadDim = 64, kDense = 256;
        constexpr int kGDPHeads = 4, kKey = 128, kValue = 64, kSteps = 3;
        constexpr int kIndexHeads = 4, kIndexDim = 128;
        constexpr int kExperts = 8, kExpertWidth = 128, kLatent = 64;
        const std::vector<bool> attends{false, true, false, true, false, true, true};
        const std::string ffn = "ddmmnmm"; // d: dense, m: experts, n: none.
        constexpr int kMainLayers = 6;
        const int layers = kMainLayers + predictor;
        const float change = predictor ? 0.1f : 1.0f;
        const auto perLayer = [&](const auto &value) {
            std::vector<std::int32_t> all;
            for (int layer = 0; layer < layers; ++layer) all.push_back(value(layer));
            return all;
        };
        TinyGGUF model("nemochonk");
        model.number("tokenizer.ggml.token_count", std::uint32_t(kTinyVocabulary));
        for (const auto &[key, value] : std::vector<std::pair<std::string, std::uint32_t>>{
                 {"block_count", std::uint32_t(layers)}, {"context_length", 4096}, {"embedding_length", kWidth},
                 {"attention.head_count", kHeads}, {"attention.key_length", kHeadDim}, {"attention.value_length", kHeadDim},
                 {"attention.indexer.head_count", kIndexHeads}, {"attention.indexer.key_length", kIndexDim},
                 {"attention.indexer.top_k", 24}, {"hyper_connection.count", 3}, {"ssm.group_count", kGDPHeads},
                 {"ssm.time_step_rank", kGDPHeads}, {"ssm.state_size", kKey}, {"ssm.inner_size", kValue * kGDPHeads},
                 {"ssm.conv_kernel", 4}, {"expert_count", kExperts}, {"expert_used_count", 3}, {"expert_shared_count", 1},
                 {"expert_gating_func", 2}, {"moe_latent_size", kLatent}})
            model.set(key, value);
        if (predictor) model.set("nextn_predict_layers", std::uint32_t{1});
        model.set("attention.head_count_kv", perLayer([&](int layer) { return attends[layer] ? 1 : 0; }));
        model.set("feed_forward_length", perLayer([&](int layer) { return ffn[layer] == 'd' ? kDense : 0; }));
        model.set("expert_feed_forward_length", perLayer([&](int layer) { return ffn[layer] == 'm' ? kExpertWidth : 0; }));
        model.set("attention.layer_norm_rms_epsilon", 1e-5f);
        model.set("attention.layer_norm_epsilon", 1e-6f);
        model.set("expert_weights_scale", 1.0f);
        model.set("expert_weights_norm", true);
        model.set("router_bias_space", std::string("logit"));

        model.dense("token_embd.weight", {kTinyVocabulary, kWidth}, std::sqrt(float{kWidth}));
        model.norm("output_norm.weight", kWidth);
        model.dense("output.weight", {kTinyVocabulary, kWidth}, 4.0f);
        model.values("hc_head_read.weight", {3}, 1.0f / 3, 0.1f);
        for (int layer = 0; layer < layers; ++layer)
        {
            const std::string block = "blk." + std::to_string(layer) + ".";
            const auto connection = [&](const std::string &part) {
                if (layer == kMainLayers) return; // The predictor has one plain residual.
                model.values(block + "hc_" + part + "_read.weight", {3}, 1.0f / 3, 0.1f);
                model.values(block + "hc_" + part + "_write.weight", {3}, 0.5f, 0.1f);
                model.values(block + "hc_" + part + "_mix.weight", {3, 3}, 0.3f, 0.1f);
            };
            if (layer == kMainLayers)
            {
                model.identity(block + "nextn.eh_proj.weight", kWidth, 2 * kWidth);
                for (const char *name : {"enorm", "hnorm", "shared_head_norm"}) model.norm(block + "nextn." + name + ".weight", kWidth);
            }
            connection("attn");
            model.norm(block + "attn_norm.weight", kWidth);
            if (attends[layer])
            {
                model.dense(block + "attn_q.weight", {kHeads * kHeadDim, kWidth});
                model.dense(block + "attn_k.weight", {kHeadDim, kWidth});
                model.dense(block + "attn_v.weight", {kHeadDim, kWidth});
                model.dense(block + "attn_output.weight", {kWidth, kHeads * kHeadDim}, change);
                model.norm(block + "indexer.q_norm.weight", kWidth);
                model.values(block + "indexer.q_norm.bias", {kWidth}, 0.0f, 0.1f);
                model.norm(block + "indexer.k_norm.weight", kIndexDim);
                model.values(block + "indexer.k_norm.bias", {kIndexDim}, 0.0f, 0.1f);
                model.dense(block + "indexer.attn_q_b.weight", {kIndexHeads * kIndexDim, kWidth});
                model.dense(block + "indexer.attn_k.weight", {kIndexDim, kWidth});
                model.control(block + "indexer.proj.weight", {kIndexHeads, kWidth});
            }
            else
            {
                constexpr int kKeys = kGDPHeads * kKey, kValues = kGDPHeads * kValue;
                model.dense(block + "attn_q.weight", {kKeys, kWidth});
                model.dense(block + "attn_k.weight", {kSteps * kKeys, kWidth});
                model.dense(block + "attn_v.weight", {kSteps * kValues, kWidth});
                model.dense(block + "attn_gate.weight", {kValues, kWidth});
                model.dense(block + "attn_output.weight", {kWidth, kValues}, change);
                model.control(block + "ssm_alpha.weight", {kGDPHeads, kWidth});
                model.control(block + "ssm_beta.weight", {kSteps * kGDPHeads, kWidth});
                model.control(block + "ssm_conv1d.weight", {kKeys + kSteps * (kKeys + kValues), 4});
                model.values(block + "ssm_a.weight", {kGDPHeads}, -0.5f, 0.1f); // Negative: the state decays.
                model.values(block + "ssm_dt.bias", {kGDPHeads}, 0.0f, 0.5f);
                model.norm(block + "ssm_norm.weight", kValues);
            }
            if (ffn[layer] == 'n') continue;
            connection("ffn");
            model.norm(block + "ffn_norm.weight", kWidth);
            if (ffn[layer] == 'd')
            {
                model.dense(block + "ffn_up.weight", {kDense, kWidth});
                model.dense(block + "ffn_down.weight", {kWidth, kDense}, change);
                continue;
            }
            model.norm(block + "ffn_pre_exp_norm.weight", kWidth);
            if (layer < kMainLayers) model.values(block + "hc_moe_read.weight", {3}, 1.0f / 3, 0.1f);
            model.control(block + "ffn_gate_inp.weight", {kExperts, kWidth});
            model.values(block + "exp_probs_b.bias", {kExperts}, 0.0f, 0.1f);
            model.dense(block + "ffn_latent_down.weight", {kLatent, kWidth});
            model.dense(block + "ffn_latent_up.weight", {kWidth, kLatent}, change);
            model.norm(block + "ffn_routed_norm.weight", kLatent);
            model.dense(block + "ffn_up_shexp.weight", {kExpertWidth, kWidth});
            model.dense(block + "ffn_down_shexp.weight", {kWidth, kExpertWidth}, change);
            model.dense(block + "ffn_up_exps.weight", {kExperts, kExpertWidth, kLatent});
            model.dense(block + "ffn_down_exps.weight", {kExperts, kLatent, kExpertWidth});
        }
        model.write(path);
    }

    inline void writeTinyNemoChonk(const std::string &path) { writeTinyNemoChonk(path, false); }
    inline void writeTinyNemoChonkWithPredictor(const std::string &path) { writeTinyNemoChonk(path, true); }

    /**
     * @brief DeepSeek-V4: layers with only the raw window, layers that also compress every
     * four tokens and select rows with an indexer, and layers that compress every 128
     * tokens; hash-routed and score-routed experts and a residual of four streams.
     */
    inline void writeTinyDeepSeekV4(const std::string &path, bool vision)
    {
        // The ids of its image placeholders are fixed.
        const int vocabulary = vision ? 129280 : kTinyVocabulary;
        constexpr int kWidth = 256, kHeads = 4, kHeadDim = 256, kRope = 64, kQueryRank = 128;
        constexpr int kGroups = 2, kGroupRank = 64, kStreams = 4, kIndexHeads = 32, kIndexDim = 128;
        constexpr int kExperts = 16, kUsed = 6, kExpertWidth = 128, kHashLayers = 3;
        const std::vector<std::int32_t> ratios{0, 0, 4, 128, 4, 128};
        TinyGGUF model("deepseek4");
        model.number("tokenizer.ggml.token_count", std::uint32_t(vocabulary));
        for (const auto &[key, value] : std::vector<std::pair<std::string, std::uint32_t>>{
                 {"block_count", std::uint32_t(ratios.size())}, {"context_length", 65536}, {"embedding_length", kWidth},
                 {"vocab_size", std::uint32_t(vocabulary)}, {"feed_forward_length", kExpertWidth}, {"attention.head_count", kHeads},
                 {"attention.head_count_kv", 1}, {"attention.key_length", kHeadDim}, {"attention.value_length", kHeadDim},
                 {"rope.dimension_count", kRope}, {"attention.q_lora_rank", kQueryRank},
                 {"attention.output_group_count", kGroups}, {"attention.output_lora_rank", kGroupRank},
                 {"attention.sliding_window", 16}, {"attention.indexer.head_count", kIndexHeads},
                 {"attention.indexer.key_length", kIndexDim}, {"attention.indexer.top_k", 8}, {"expert_count", kExperts},
                 {"expert_used_count", kUsed}, {"expert_feed_forward_length", kExpertWidth}, {"expert_shared_count", 1},
                 {"expert_gating_func", 4}, {"hash_layer_count", kHashLayers}, {"hyper_connection.count", kStreams},
                 {"hyper_connection.sinkhorn_iterations", 3}})
            model.set(key, value);
        for (const auto &[key, value] : std::vector<std::pair<std::string, float>>{
                 {"attention.layer_norm_rms_epsilon", 1e-6f}, {"rope.freq_base", 10000.0f},
                 {"attention.compress_rope_freq_base", 10000.0f}, {"expert_weights_scale", 1.5f},
                 {"hyper_connection.epsilon", 1e-6f}})
            model.set(key, value);
        model.set("expert_weights_norm", true);
        model.set("attention.compress_ratios", ratios);
        model.set("swiglu_clamp_exp", std::vector<float>(ratios.size(), 10.0f));

        const auto connection = [&](const std::string &name, int mixes, int scales) {
            model.control(name + "_fn.weight", {mixes, kStreams * kWidth});
            model.values(name + "_base.weight", {mixes}, 0.0f, 0.5f);
            model.values(name + "_scale.weight", {scales}, 0.5f, 0.1f);
        };
        const auto compressor = [&](const std::string &name, int ratio, int width) {
            const int channels = (ratio == 4 ? 2 : 1) * width;
            model.matrix(name + "_kv.weight", {channels, kWidth});
            model.matrix(name + "_gate.weight", {channels, kWidth});
            model.values(name + "_ape.weight", {ratio, channels}, 0.0f, 0.1f);
            model.norm(name + "_norm.weight", width);
        };
        model.matrix("token_embd.weight", {vocabulary, kWidth}, std::sqrt(float{kWidth}));
        model.norm("output_norm.weight", kWidth);
        model.matrix("output.weight", {vocabulary, kWidth}, 4.0f);
        connection("output_hc", kStreams, 1);
        for (int layer = 0; layer < static_cast<int>(ratios.size()); ++layer)
        {
            const std::string block = "blk." + std::to_string(layer) + ".";
            for (const char *part : {"hc_attn", "hc_ffn"}) connection(block + part, (2 + kStreams) * kStreams, 3);
            model.norm(block + "attn_norm.weight", kWidth);
            model.norm(block + "ffn_norm.weight", kWidth);
            model.matrix(block + "attn_q_a.weight", {kQueryRank, kWidth});
            model.norm(block + "attn_q_a_norm.weight", kQueryRank);
            model.matrix(block + "attn_q_b.weight", {kHeads * kHeadDim, kQueryRank});
            model.matrix(block + "attn_kv.weight", {kHeadDim, kWidth});
            model.norm(block + "attn_kv_a_norm.weight", kHeadDim);
            model.values(block + "attn_sinks.weight", {kHeads}, 0.0f, 1.0f);
            model.matrix(block + "attn_output_a.weight", {kGroups * kGroupRank, kHeads * kHeadDim / kGroups});
            model.matrix(block + "attn_output_b.weight", {kWidth, kGroups * kGroupRank});
            if (ratios[layer]) compressor(block + "attn_compressor", ratios[layer], kHeadDim);
            if (ratios[layer] == 4)
            {
                compressor(block + "indexer_compressor", 4, kIndexDim);
                model.matrix(block + "indexer.attn_q_b.weight", {kIndexHeads * kIndexDim, kQueryRank});
                model.matrix(block + "indexer.proj.weight", {kIndexHeads, kWidth});
            }
            model.control(block + "ffn_gate_inp.weight", {kExperts, kWidth});
            if (layer < kHashLayers) model.choices(block + "ffn_gate_tid2eid.weight", vocabulary, kUsed, kExperts);
            else model.values(block + "exp_probs_b.bias", {kExperts}, 0.0f, 0.1f);
            if (vision) model.values(block + "exp_probs_b_vl.bias", {kExperts}, 0.0f, 0.1f);
            for (const char *part : {"gate", "up", "down"})
            {
                const bool down = part[0] == 'd';
                const int rows = down ? kWidth : kExpertWidth, columns = down ? kExpertWidth : kWidth;
                model.matrix(block + "ffn_" + part + "_exps.weight", {kExperts, rows, columns});
                model.matrix(block + "ffn_" + part + "_shexp.weight", {rows, columns});
            }
        }
        model.write(path);
    }
    inline void writeTinyDeepSeekV4(const std::string &path) { writeTinyDeepSeekV4(path, false); }
    inline void writeTinyDeepSeekV4Vision(const std::string &path) { writeTinyDeepSeekV4(path, true); }
} // namespace llaminar2::test
