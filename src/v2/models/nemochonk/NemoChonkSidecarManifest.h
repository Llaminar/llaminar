/**
 * @file NemoChonkSidecarManifest.h
 * @brief Exact metadata-only contract for an external NemoChonk MTP sidecar GGUF.
 *
 * Authentic upstream NemoChonk exports place `blk.40.*` (MTP layer 0: eh_proj,
 * enorm, hnorm, shared_head_norm, MQA+DSA, Latent Shortcut MoE) in a separate
 * sidecar GGUF (e.g. `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`).
 * Shared embeddings (`token_embd.weight`) and vocabulary head (`output.weight`)
 * are borrowed from the trunk so zero duplicate 1.7 GB global weights are loaded.
 */
#pragma once

#include "NemoChonkConfig.h"
#include <string>
#include <vector>

namespace llaminar2
{
    enum class NemoChonkTensorSource : uint8_t
    {
        Main,
        Predictor,
    };

    struct NemoChonkSidecarTensor
    {
        NemoChonkTensorSource source;
        GGUFTensorInfo tensor;
    };

    class NemoChonkSidecarManifest final
    {
    public:
        NemoChonkSidecarManifest(const GGUFModel &main, const GGUFModel &predictor);

        uint32_t sourceLayer() const noexcept { return source_layer_; }
        bool hasPreExpNorm() const noexcept { return has_pre_exp_norm_; }
        const std::vector<NemoChonkSidecarTensor> &sources() const noexcept { return sources_; }
        std::vector<std::string> predictorOwnedNames() const;

    private:
        uint32_t source_layer_ = 0;
        bool has_pre_exp_norm_ = false;
        std::vector<NemoChonkSidecarTensor> sources_;
    };

} // namespace llaminar2
