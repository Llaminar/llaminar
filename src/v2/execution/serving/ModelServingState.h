/**
 * @file ModelServingState.h
 * @brief What a model with attention state of its own keeps for a serving request.
 *
 * Most models keep K and V per token, in a codec the user selects. Others fix
 * the form of their state themselves. They declare it here once; memory
 * planning, the serving pages and the graph all read this declaration.
 */
#pragma once

#include "kernels/kvcache/KVStorageLayout.h"

#include <cstddef>
#include <numeric>
#include <span>
#include <vector>

namespace llaminar2
{
    /** @return @p block tokens, rounded up so that a page ends with a whole row in every section. */
    inline int servingPageTokens(int block, std::span<const KVPageSection> sections)
    {
        for (const auto &section : sections) block = std::lcm(block, section.row_tokens);
        return block;
    }

    struct ModelServingState
    {
        std::vector<KVPageSection> sections;  ///< Rows kept in pages, in the order the graph writes them.
        std::vector<KVPageSection> predictor; ///< The same for the MTP predictor.
        std::vector<std::size_t> regions;     ///< FP32 extents of the state that has a fixed size per request.
    };

    /** @brief What a model with sparse attention keeps for a serving request beside K and V. */
    struct SparseServingState
    {
        KVPageSection index;          ///< Rows that every main attention layer keeps in pages, after its K and V.
        std::size_t arena_floats = 0; ///< FP32 extent of the state with a fixed size per request, in the graph's arena.
    };
} // namespace llaminar2
