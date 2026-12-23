/**
 * @file PagedKVPoolGeometry.cpp
 * @brief Pure whole-frame pool-geometry resolution implementation.
 */
#include "PagedKVPoolGeometry.h"
#include <limits>

namespace llaminar2
{
PagedKVPoolBudget pricePagedKVAttentionFrames(std::size_t remaining_bytes,
    const KVNativeStorageLayout &layout, int page_tokens, std::size_t layers,
    std::size_t request_records, std::size_t max_pages_per_request)
{
    if (page_tokens <= 0 || !layers || !request_records || !max_pages_per_request)
        throw std::invalid_argument("Paged KV attention frames require positive block and layer geometry");
    const auto layer_bytes = layout.archivePayload(page_tokens).totalBytes();
    if (!layer_bytes || layers > std::numeric_limits<std::size_t>::max() / layer_bytes)
        throw std::overflow_error("Paged KV block frame byte cost overflows");
    return {.remaining_budget_bytes = remaining_bytes, .frame_bytes = layers * layer_bytes,
        .request_records = request_records, .max_pages_per_request = max_pages_per_request,
        .layers = layers};
}

std::optional<PagedKVPoolResolution> resolvePagedKVPoolGeometry(
    const PagedKVPoolBudget &budget)
{
    if (!budget.frame_bytes || !budget.layers || budget.frame_bytes % budget.layers != 0)
        throw std::invalid_argument("Paged KV pool requires exact positive layer strides");
    if (!budget.request_records || !budget.max_pages_per_request)
        throw std::invalid_argument("Paged KV pool geometry requires positive request/bound geometry");
    if (budget.capped && !budget.cap_bytes)
        throw std::invalid_argument("Paged KV pool explicit cap requires a positive byte budget");
    const std::size_t effective =
        budget.capped && budget.cap_bytes < budget.remaining_budget_bytes
            ? budget.cap_bytes
            : budget.remaining_budget_bytes;
    const std::size_t frames = effective / budget.frame_bytes;
    if (frames < budget.max_pages_per_request) return std::nullopt;
    PhysicalPagePoolGeometry geometry{
        frames, budget.frame_bytes, budget.request_records, budget.max_pages_per_request, budget.layers};
    geometry.validate();
    PagedKVPoolResolution resolution;
    resolution.geometry = geometry;
    resolution.budget_bytes = frames * budget.frame_bytes;
    return resolution;
}
} // namespace llaminar2
