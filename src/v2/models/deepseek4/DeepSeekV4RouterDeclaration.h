/**
 * @file DeepSeekV4RouterDeclaration.h
 * @brief Translate original DeepSeek-V4 layer metadata into the common MoE router contract.
 *
 * The identical score/hash policy applies to whole experts and original
 * native F fragments. Neither placement nor capture may choose a new scoring
 * expression, reindex the original hash table, or mirror token rows on host.
 */
#pragma once

#include "DeepSeekV4BufferLayout.h"
#include "DeepSeekV4Config.h"
#include "DeepSeekV4GraphExtension.h"
#include "DeepSeekV4ImagePreprocess.h"
#include "models/GraphTypes.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"
#include "execution/local_execution/graph/IGraphBuilder.h"

#include <stdexcept>

namespace llaminar2::deepseek4
{
    /**
     * @brief The one graph-side image policy shared by schema, bank, attention and routing.
     * @param config Graph configuration carrying the checkpoint and, under TP, the sealed assignment.
     * @return CheckpointBank when this participant installs and reads request images.
     * @details A singleton keeps checkpoint capability; a dense TP participant
     * follows only the publication rank admission sealed from `--mmproj`.
     */
    [[nodiscard]] inline DeepSeekV4PromptImageLayout graphPromptImageLayout(const GraphConfig &config)
    {
        const auto &dsv4_cfg = deepseek4::config(config);
        if (!dsv4_cfg || config.pp_layer_offset != 0) return DeepSeekV4PromptImageLayout::None;
        const int participants = config.tp_config ? config.tp_config->worldSize() : 1;
        return deepSeekV4PromptImageLayout(dsv4_cfg->visionCapable(), participants,
            participants > 1 ? config.tp_config->promptEmbeddingPublication() : PromptEmbeddingPeerPublication::None);
    }

    /** @return Whether this participant's graph routes and attends over request image spans. */
    [[nodiscard]] inline bool graphAdmitsPromptImages(const GraphConfig &config)
    {
        return graphPromptImageLayout(config) == DeepSeekV4PromptImageLayout::CheckpointBank;
    }

    /**
     * @brief Declare original sqrt-softplus, score/hash selection and optional vision bias.
     * @param route Original participant's router operands, before stage construction.
     * @param model Source metadata owning router arithmetic and layer policy.
     * @param layer Original model layer index.
     * @param weights Layer's original bias/hash weight bindings.
     * @param input Exact forward invocation owning token IDs on the execution backend.
     * @param textOnly True for the explicitly admitted dense CUDA text domain.
     */
    inline void bindRouterDeclaration(MoERoutingStage::Params &route, const DeepSeekV4Config &model,
        int layer, const LayerWeights &weights, const ForwardInput &input, bool textOnly)
    {
        route.scoring_function = MoERouterScoringPolicy::Function::SqrtSoftplus;
        route.scoring_route_scale = model.routeScale();
        const auto *const ids = route.device_id.is_gpu() ? static_cast<const std::int32_t *>(input.token_ids_device)
                                                        : reinterpret_cast<const std::int32_t *>(input.token_ids);
        const auto &dsv4_weights = deepseek4::layerWeights(weights);
        if (model.visionCapable() && !textOnly)
        {
            route.scoring_image_bias = dsv4_weights.router_bias_vl;
            route.scoring_image_sentinel_base = kImageSentinelBase;
            route.scoring_image_sentinel_count = kImageSentinelCount;
            route.scoring_token_ids = ids;
            if (!route.scoring_image_bias || !ids)
                throw std::invalid_argument("DeepSeek-V4 vision routing requires exp_probs_b_vl and token ids");
        }
        if (model.layer(layer).hashRouted)
        {
            route.scoring_hash_table = dsv4_weights.hash_table;
            route.scoring_token_ids = ids;
            if (!route.scoring_hash_table || !ids)
                throw std::invalid_argument("DeepSeek-V4 hash routing requires its table and execution-device token ids");
        }
        else
        {
            route.scoring_selection_bias = dsv4_weights.router_bias;
            if (!route.scoring_selection_bias)
                throw std::invalid_argument("DeepSeek-V4 score routing requires exp_probs_b.bias");
        }
    }
}
