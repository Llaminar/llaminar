/**
 * @file PagedKVTestPools.h
 * @brief Page contents for tests that build a page pool by hand.
 */
#pragma once

#include "planning/PagedKVInstancePlan.h"

#include <cstddef>
#include <vector>

namespace llaminar2::test
{
    /** @brief Pages of single bytes: one token is one byte in every section. */
    inline PageFrameLayout bytePage(std::size_t bytes, std::size_t sections = 1)
    {
        return {.tokens = static_cast<int>(bytes / sections),
                .sections = std::vector<KVPageSection>(sections, KVPageSection{.row_bytes = 1})};
    }

    /** @brief Pages with K and V of some attention layers. */
    inline PageFrameLayout kvPage(int tokens, int heads, int dimension,
        KVStorageFormat format = KVStorageFormat::FP32, std::size_t layers = 1)
    {
        return attentionPage(KVNativeStorageLayout::forCPUPages(format, heads, dimension), tokens, layers);
    }

    inline PhysicalPagePoolGeometry testPool(std::size_t frames, PageFrameLayout page, std::size_t records, std::size_t pages)
    {
        return {.frames = frames, .request_records = records, .max_pages_per_request = pages, .page = std::move(page)};
    }

    /** @brief The pool of a server for a model whose pages hold K and V of @p layers layers. */
    inline std::optional<PagedKVInstancePlan> planServingKV(const PhysicalMemoryBOM &mandatory, const PagedKVTierLimits &tiers,
        const ServingGeometry &geometry, int seats, int context, int layers, int heads, int dimension, KVStorageFormat format)
    {
        auto plans = planPackedCPUServing(mandatory, tiers, geometry, seats, context,
            ServingPageContent::attention(layers, 0, heads, dimension, format));
        return plans ? std::optional(std::move(plans->main)) : std::nullopt;
    }
} // namespace llaminar2::test
