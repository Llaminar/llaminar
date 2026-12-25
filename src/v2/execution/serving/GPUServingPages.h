/**
 * @file GPUServingPages.h
 * @brief How a page of a GPU serving pool holds K and V of all attention layers.
 *
 * The bytes of a section are those of the native storage layout, so a page has the same content wherever it lies.
 * Only the place of a section in its frame belongs to the GPU: every section starts at a multiple of 256 bytes.
 */
#pragma once

#include "kernels/common/PagedAttentionGeometry.h"
#include "kernels/kvcache/KVStorageLayout.h"

#include <cstdint>
#include <vector>

namespace llaminar2
{
/** @brief Attention of the model, the same in all its layers. */
struct GPUServingAttention
{
    KVCacheFamily family = KVCacheFamily::AttentionOnly;
    KVStorageFormat format = KVStorageFormat::FP16;
    int layers = 0, query_heads = 0, kv_heads = 0, head_dim = 0;
};
struct GPUServingPages
{
    /** @brief Where one kind of row lies in a frame. */
    struct Section { std::uint64_t offset; std::uint32_t lead_bytes, row_bytes, row_tokens; };
    std::uint64_t frame_bytes = 0;
    std::vector<Section> sections;
    std::vector<paged_attention::Layer> layers; ///< Without pool, table and codec tables, which the window owns.

    /**
     * @brief Lay out a page of @p page_tokens tokens.
     * @throws std::invalid_argument for heads, a codec or a page size that the GPU page kernels do not have.
     */
    static GPUServingPages of(const GPUServingAttention &attention, int page_tokens, DeviceId device);
};
} // namespace llaminar2
