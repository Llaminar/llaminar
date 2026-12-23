/**
 * @file NemoChonkMemoryGeometry.h
 * @brief NemoChonk dimensions for memory planning, without the graph or the model file.
 */
#pragma once

#include "../../execution/serving/ModelServingState.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2
{
    class NemoChonkConfig;

    /** @brief Metadata-only NemoChonk geometry; memory planning prices the arena that the graph allocates. */
    struct NemoChonkMemoryGeometry
    {
        uint32_t hidden = 0, latent = 0, gdp_heads = 0, gdp_key_dim = 0, gdp_value_dim = 0;
        uint32_t query_heads = 0, head_dim = 0, index_heads = 0, index_dim = 0, index_top_k = 0;
        uint32_t experts = 0, experts_used = 0, expert_width = 0, dense_width = 0;
        uint32_t gdp_layers = 0, mqa_layers = 0;
        static NemoChonkMemoryGeometry fromConfig(const NemoChonkConfig &config);
        /** @return Short-convolution history channels of @p heads GDP heads. */
        std::size_t convolutionChannels(std::size_t heads) const
        {
            return heads * (gdp_key_dim + 3 * (std::size_t{gdp_key_dim} + gdp_value_dim));
        }
        /** @return K, V and indexer key of every token per MQA layer; convolution history and state per GDP layer. */
        ModelServingState servingState() const;
    };
} // namespace llaminar2
