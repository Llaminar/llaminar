/**
 * @file NemoChonkConfig.h
 * @brief Authenticated GGUF metadata contract for the Mistral 5 NemoChonk family.
 *
 * Parses and validates canonical upstream llama.cpp PR #35028 `nemochonk`
 * GGUF headers (3-stream constant Wide Residual, Gated DeltaProduct with P=3
 * Householder steps, NoPE Sparse MQA + DSA Lightning Indexer, Latent Shortcut
 * MoE with clamped ReLU^2, and optional blk.N MTP sidecar).
 *
 * Parsing consumes only the immutable GGUF directory and metadata; no tensor
 * payload is materialized here. Invalid or inconsistent geometry fails closed.
 */
#pragma once

#include "../../loaders/ModelLoader.h"
#include <cstdint>
#include <string>
#include <vector>

namespace llaminar2
{
    /** @brief Per-layer sequence mixer identity. */
    enum class NemoChonkMixer : uint8_t
    {
        GatedDeltaProduct, ///< Recurrent GDP with P=3 Householder steps and conv1d (k=4).
        SparseMQA,         ///< NoPE MQA (n_kv_heads=1) + DSA Lightning Indexer (top_k=2048).
    };

    /** @brief Per-layer feed-forward sublayer identity. */
    enum class NemoChonkFFN : uint8_t
    {
        None,              ///< Mixer-only block (e.g. L2, 6, 11, 16, 21, 26, 31, 35).
        Dense,             ///< Dense clamped-ReLU^2 FFN (e.g. L0, 1, 38, 39).
        LatentShortcutMoE, ///< Pre-mixer shortcut router + latent down/up + 512 routed + 1 shared.
    };

    /** @brief Explicit activation widths across NemoChonk residual and head boundaries. */
    struct NemoChonkActivationGeometry
    {
        uint32_t compute = 0;       ///< Model hidden dimension H (3072 for Nano-95B).
        uint32_t residual_streams = 0; ///< Wide residual stream count (3).
        uint32_t trunk = 0;         ///< Flattened wide residual width (3 * H = 9216).
        uint32_t terminal_head = 0; ///< LMHead input width (H = 3072).
    };

    /** @brief Gated DeltaProduct (GDP) recurrent mixer geometry. */
    struct NemoChonkGDPGeometry
    {
        uint32_t num_heads = 0;          ///< Q/K/V head count (24).
        uint32_t key_head_dim = 0;       ///< State/key head dim d_k (128).
        uint32_t value_head_dim = 0;     ///< Value head dim d_v (64, half of d_k!).
        uint32_t inner_size = 0;         ///< Total value width (num_heads * value_head_dim = 1536).
        uint32_t householder_steps = 3;  ///< Householder update count P (3).
        uint32_t conv_kernel = 4;        ///< Depthwise conv1d kernel width (4).
        uint32_t conv_channels = 0;      ///< Total conv channels: h * (d_k + P * (d_k + d_v)) = 16896.
        float decay_min = 0.0f;          ///< Optional negative lower clamp on log-decay g (0 = unclamped).
    };

    /** @brief NoPE Sparse MQA and DSA Lightning Indexer geometry. */
    struct NemoChonkMQADSAGeometry
    {
        uint32_t query_heads = 0;     ///< Attention query heads (16).
        uint32_t kv_heads = 1;        ///< Attention KV heads (1 for MQA).
        uint32_t head_dim = 0;        ///< Attention head dimension (256).
        uint32_t indexer_heads = 0;   ///< Lightning Indexer heads (4).
        uint32_t indexer_dim = 0;     ///< Lightning Indexer head dimension (128).
        uint32_t indexer_top_k = 0;   ///< Sparse attention top-k budget (2048).
        float layer_norm_eps = 1e-6f; ///< LayerNorm epsilon for indexer q_norm/k_norm (1e-6).
    };

    /** @brief Dense FFN and Latent Shortcut MoE geometry. */
    struct NemoChonkMoEGeometry
    {
        uint32_t dense_intermediate = 0;   ///< Dense FFN hidden dim (12288).
        uint32_t expert_count = 0;         ///< Routed expert pool size E (512).
        uint32_t top_k = 0;                ///< Active experts per token (10).
        uint32_t shared_count = 1;         ///< Shared expert count (1).
        uint32_t expert_intermediate = 0;  ///< Routed & shared FFN intermediate dim F (4096).
        uint32_t latent_dim = 0;           ///< Latent bottleneck width (768).
        float weights_scale = 3.16f;       ///< Post-renorm expert weight multiplier (3.16).
        bool weights_norm = true;          ///< L1 normalize top-k sigmoid probabilities.
        bool router_bias_on_logits = false;///< false = "score" space (sigmoid + bias), true = "logit".
        float relu_clamp = 16.0f;          ///< Clamped ReLU^2 tanh scale limit (16.0).
    };

    /**
     * @brief Validated immutable configuration for a loaded `nemochonk` GGUF model.
     */
    class NemoChonkConfig final
    {
    public:
        /**
         * @brief Parse and authenticate GGUF metadata and tensor directory.
         * @param model Complete split-merged GGUF model directory.
         * @throws std::invalid_argument on missing, invalid, or inconsistent metadata/tensors.
         */
        explicit NemoChonkConfig(const GGUFModel &model);

        const NemoChonkActivationGeometry &activations() const noexcept { return activations_; }
        const NemoChonkGDPGeometry &gdp() const noexcept { return gdp_; }
        const NemoChonkMQADSAGeometry &mqa() const noexcept { return mqa_; }
        const NemoChonkMoEGeometry &moe() const noexcept { return moe_; }

        uint32_t mainLayers() const noexcept { return main_layers_; }
        uint32_t predictorLayers() const noexcept { return predictor_layers_; }
        uint32_t contextLength() const noexcept { return context_length_; }
        uint32_t vocabularySize() const noexcept { return vocabulary_size_; }
        float rmsNormEps() const noexcept { return rms_norm_eps_; }

        const std::vector<NemoChonkMixer> &mixers() const noexcept { return mixers_; }
        const std::vector<NemoChonkFFN> &ffns() const noexcept { return ffns_; }
        const std::vector<uint32_t> &gdpLayers() const noexcept { return gdp_layers_; }
        const std::vector<uint32_t> &mqaLayers() const noexcept { return mqa_layers_; }

        bool isGDPLayer(uint32_t layer) const noexcept
        {
            return layer < mixers_.size() && mixers_[layer] == NemoChonkMixer::GatedDeltaProduct;
        }
        bool isMQALayer(uint32_t layer) const noexcept
        {
            return layer < mixers_.size() && mixers_[layer] == NemoChonkMixer::SparseMQA;
        }
        bool isMoELayer(uint32_t layer) const noexcept
        {
            return layer < ffns_.size() && ffns_[layer] == NemoChonkFFN::LatentShortcutMoE;
        }
        bool isDenseFFNLayer(uint32_t layer) const noexcept
        {
            return layer < ffns_.size() && ffns_[layer] == NemoChonkFFN::Dense;
        }
        bool hasFFN(uint32_t layer) const noexcept
        {
            return layer < ffns_.size() && ffns_[layer] != NemoChonkFFN::None;
        }

        /** @brief Map global layer index to compact 0..num_gdp_layers-1 ordinal, or -1. */
        int gdpLayerOrdinal(uint32_t layer) const noexcept
        {
            return layer < gdp_ordinals_.size() ? gdp_ordinals_[layer] : -1;
        }
        /** @brief Map global layer index to compact 0..num_mqa_layers-1 ordinal, or -1. */
        int mqaLayerOrdinal(uint32_t layer) const noexcept
        {
            return layer < mqa_ordinals_.size() ? mqa_ordinals_[layer] : -1;
        }

    private:
        NemoChonkActivationGeometry activations_{};
        NemoChonkGDPGeometry gdp_{};
        NemoChonkMQADSAGeometry mqa_{};
        NemoChonkMoEGeometry moe_{};
        uint32_t main_layers_ = 0;
        uint32_t predictor_layers_ = 0;
        uint32_t context_length_ = 0;
        uint32_t vocabulary_size_ = 0;
        float rms_norm_eps_ = 1e-5f;
        std::vector<NemoChonkMixer> mixers_;
        std::vector<NemoChonkFFN> ffns_;
        std::vector<uint32_t> gdp_layers_;
        std::vector<uint32_t> mqa_layers_;
        std::vector<int> gdp_ordinals_;
        std::vector<int> mqa_ordinals_;
    };

} // namespace llaminar2
