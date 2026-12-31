/**
 * @file GPUServingPages.h
 * @brief How a page of a GPU serving pool holds K and V of all attention layers.
 *
 * The bytes of a section are those of the native storage layout, so a page has the same content wherever it lies.
 * Only the place of a section in its frame belongs to the GPU: every section starts at a multiple of 256 bytes.
 */
#pragma once

#include "execution/serving/ModelServingState.h"
#include "kernels/common/PagedAttentionGeometry.h"
#include "kernels/kvcache/KVStorageLayout.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace llaminar2
{
/** @brief Attention of the model, the same in all its layers. */
struct GPUServingAttention
{
    KVCacheFamily family = KVCacheFamily::AttentionOnly;
    KVStorageFormat format = KVStorageFormat::FP16;
    int layers = 0, query_heads = 0, kv_heads = 0, head_dim = 0;
    int predictor_layers = 0; ///< Trailing dense predictor attention layers (never carry sparse index sections).
    std::optional<KVPageSection> sparse_index{}; ///< Per-main-layer sparse pooled-index section (e.g. Qwen4Exp QSA).
};
struct GPUServingPages
{
    /** @brief Where one kind of row lies in a frame. */
    struct Section { std::uint64_t offset; std::uint32_t lead_bytes, row_bytes, row_tokens; };
    std::uint64_t frame_bytes = 0;
    std::vector<Section> sections;
    std::vector<paged_attention::Layer> layers; ///< Without pool, table and codec tables, which the window owns. Empty for a model that keeps its attention state itself.

    /**
     * @brief Lay out a page of @p page_tokens tokens.
     * @throws std::invalid_argument for heads, a codec or a page size that the GPU page kernels do not have.
     */
    static GPUServingPages of(const GPUServingAttention &attention, int page_tokens, DeviceId device);
    /**
     * @brief Lay out a page for a model that keeps its attention state itself, one section for each that it declares.
     * @param page_tokens A multiple of the tokens of every row, see servingPageTokens().
     * @throws std::invalid_argument for a page that would cut a row, or a declaration without rows.
     */
    static GPUServingPages of(const ModelServingState &state, int page_tokens, DeviceId device);
};
} // namespace llaminar2
