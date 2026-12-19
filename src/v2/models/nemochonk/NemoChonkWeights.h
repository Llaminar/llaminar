/**
 * @file NemoChonkWeights.h
 * @brief Typed per-layer and global weight handles for NemoChonk.
 */
#pragma once

#include <array>

namespace llaminar2
{
    class TensorBase;
    /** @brief Constant 3-stream Wide Residual weights for one sublayer (attn or ffn). */
    struct NemoChonkWideResWeights
    {
        TensorBase *read = nullptr;  ///< [3]
        TensorBase *write = nullptr; ///< [3]
        TensorBase *mix = nullptr;   ///< [3, 3]
    };

    /** @brief Gated DeltaProduct (GDP, P=3) per-layer weights (TP-sharded per head). */
    struct NemoChonkGDPLayerWeights
    {
        TensorBase *wq = nullptr;                      ///< [h_local * 128, 3072]
        std::array<TensorBase *, 3> wk{};              ///< 3 x [h_local * 128, 3072]
        std::array<TensorBase *, 3> wv{};              ///< 3 x [h_local * 64, 3072]
        TensorBase *wg = nullptr;                      ///< [h_local * 64, 3072]
        TensorBase *wo = nullptr;                      ///< [3072, h_local * 64]
        TensorBase *ssm_alpha = nullptr;               ///< [h_local, 3072]
        std::array<TensorBase *, 3> ssm_beta{};        ///< 3 x [h_local, 3072]
        TensorBase *ssm_a = nullptr;                   ///< [h_local]
        TensorBase *ssm_dt_bias = nullptr;             ///< [h_local]
        TensorBase *ssm_norm = nullptr;                ///< [h_local * 64]
        TensorBase *conv_q = nullptr;                  ///< [h_local * 128, 4]
        std::array<TensorBase *, 3> conv_k{};          ///< 3 x [h_local * 128, 4]
        std::array<TensorBase *, 3> conv_v{};          ///< 3 x [h_local * 64, 4]
    };

    /** @brief NoPE Sparse MQA + DSA Lightning Indexer per-layer weights. */
    struct NemoChonkMQADSALayerWeights
    {
        TensorBase *wq = nullptr;             ///< [local_q_heads * 256, 3072]
        TensorBase *wk = nullptr;             ///< [256, 3072] (replicated 1 KV head)
        TensorBase *wv = nullptr;             ///< [256, 3072] (replicated 1 KV head)
        TensorBase *wo = nullptr;             ///< [3072, local_q_heads * 256]
        TensorBase *idx_q_norm_w = nullptr;   ///< [3072]
        TensorBase *idx_q_norm_b = nullptr;   ///< [3072]
        TensorBase *idx_k_norm_w = nullptr;   ///< [128]
        TensorBase *idx_k_norm_b = nullptr;   ///< [128]
        TensorBase *idx_q_b = nullptr;        ///< [512, 3072] (4 * 128)
        TensorBase *idx_k = nullptr;          ///< [128, 3072]
        TensorBase *idx_proj = nullptr;       ///< [4, 3072]
    };

    /** @brief Dense FFN or Latent Shortcut MoE per-layer weights. */
    struct NemoChonkFFNLayerWeights
    {
        TensorBase *ffn_norm = nullptr;         ///< [3072]
        TensorBase *ffn_pre_exp_norm = nullptr; ///< [3072] (MoE shortcut norm)
        TensorBase *hc_moe_read = nullptr;      ///< [3] (pre-mixer wide-res read for MoE)
        // Dense FFN (L0, 1, 38, 39)
        TensorBase *dense_up = nullptr;         ///< [12288 / TP, 3072]
        TensorBase *dense_down = nullptr;       ///< [3072, 12288 / TP]
        // Latent Shortcut MoE (28 layers + MTP)
        TensorBase *router = nullptr;           ///< [512, 3072] F32
        TensorBase *router_bias = nullptr;      ///< [512] F32
        TensorBase *latent_down = nullptr;      ///< [768, 3072]
        TensorBase *latent_up = nullptr;        ///< [3072, 768]
        TensorBase *routed_norm = nullptr;      ///< [768]
        TensorBase *shared_up = nullptr;        ///< [4096 / TP, 3072]
        TensorBase *shared_down = nullptr;      ///< [3072, 4096 / TP]
        TensorBase *routed_up_exps = nullptr;   ///< [768, 4096, 512] (or TP-sharded along F)
        TensorBase *routed_down_exps = nullptr; ///< [4096, 768, 512] (or TP-sharded along F)
    };

    /** @brief Complete per-layer NemoChonk weight bundle. */
    struct NemoChonkLayerWeights
    {
        TensorBase *attn_norm = nullptr; ///< [3072]
        NemoChonkWideResWeights hc_attn{};
        NemoChonkWideResWeights hc_ffn{};
        NemoChonkGDPLayerWeights gdp{};
        NemoChonkMQADSALayerWeights mqa{};
        NemoChonkFFNLayerWeights ffn{};
    };

} // namespace llaminar2
