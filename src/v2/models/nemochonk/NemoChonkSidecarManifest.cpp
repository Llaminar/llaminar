/**
 * @file NemoChonkSidecarManifest.cpp
 * @brief Fail-closed authentication of an external NemoChonk MTP sidecar GGUF.
 */
#include "NemoChonkSidecarManifest.h"

#include <stdexcept>
#include <string>

namespace llaminar2
{
    NemoChonkSidecarManifest::NemoChonkSidecarManifest(const GGUFModel &main, const GGUFModel &predictor)
    {
        const NemoChonkConfig main_cfg(main);
        const NemoChonkConfig pred_cfg(predictor);

        if (main_cfg.predictorLayers() != 0)
            throw std::invalid_argument("nemochonk sidecar: main GGUF already embeds an inline predictor");
        if (pred_cfg.predictorLayers() != 1 || pred_cfg.mainLayers() != main_cfg.mainLayers())
            throw std::invalid_argument("nemochonk sidecar: predictor block_count/nextn disagrees with trunk");
        if (pred_cfg.activations().compute != main_cfg.activations().compute ||
            pred_cfg.vocabularySize() != main_cfg.vocabularySize() ||
            pred_cfg.mqa().query_heads != main_cfg.mqa().query_heads ||
            pred_cfg.mqa().head_dim != main_cfg.mqa().head_dim ||
            pred_cfg.mqa().indexer_heads != main_cfg.mqa().indexer_heads ||
            pred_cfg.mqa().indexer_dim != main_cfg.mqa().indexer_dim ||
            pred_cfg.mqa().indexer_top_k != main_cfg.mqa().indexer_top_k ||
            pred_cfg.moe().expert_count != main_cfg.moe().expert_count ||
            pred_cfg.moe().top_k != main_cfg.moe().top_k ||
            pred_cfg.moe().latent_dim != main_cfg.moe().latent_dim ||
            pred_cfg.moe().expert_intermediate != main_cfg.moe().expert_intermediate)
            throw std::invalid_argument("nemochonk sidecar: predictor geometry disagrees with trunk");

        source_layer_ = main_cfg.mainLayers();
        const std::string prefix = "blk." + std::to_string(source_layer_) + ".";

        // Borrow trunk embeddings and LM head so we never duplicate 1.7 GB of globals.
        for (const char *shared_global : {"token_embd.weight", "output.weight"})
        {
            const auto *t = main.findTensor(shared_global);
            if (!t)
                throw std::invalid_argument(std::string("nemochonk sidecar: trunk missing ") + shared_global);
            sources_.push_back({NemoChonkTensorSource::Main, *t});
        }

        const char *required_pred_suffixes[] = {
            "nextn.eh_proj.weight",
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "nextn.shared_head_norm.weight",
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "indexer.q_norm.weight",
            "indexer.q_norm.bias",
            "indexer.k_norm.weight",
            "indexer.k_norm.bias",
            "indexer.attn_q_b.weight",
            "indexer.attn_k.weight",
            "indexer.proj.weight",
            "ffn_norm.weight",
            "ffn_gate_inp.weight",
            "exp_probs_b.bias",
            "ffn_latent_down.weight",
            "ffn_latent_up.weight",
            "ffn_routed_norm.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        };
        for (const char *suffix : required_pred_suffixes)
        {
            const std::string full = prefix + suffix;
            const auto *t = predictor.findTensor(full);
            if (!t)
                throw std::invalid_argument("nemochonk sidecar: missing required tensor " + full);
            sources_.push_back({NemoChonkTensorSource::Predictor, *t});
        }
        if (const auto *pre_exp = predictor.findTensor(prefix + "ffn_pre_exp_norm.weight"))
        {
            has_pre_exp_norm_ = true;
            sources_.push_back({NemoChonkTensorSource::Predictor, *pre_exp});
        }
    }

    std::vector<std::string> NemoChonkSidecarManifest::predictorOwnedNames() const
    {
        std::vector<std::string> names;
        for (const auto &entry : sources_)
        {
            if (entry.source == NemoChonkTensorSource::Predictor)
                names.push_back(entry.tensor.name);
        }
        return names;
    }

} // namespace llaminar2
