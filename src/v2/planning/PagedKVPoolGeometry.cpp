/**
 * @file PagedKVPoolGeometry.cpp
 * @brief Pure whole-frame pool-geometry resolution implementation.
 */
#include "PagedKVPoolGeometry.h"
#include <limits>

namespace llaminar2
{
PageFrameLayout attentionPage(const KVNativeStorageLayout &layout, int page_tokens, std::size_t layers)
{
    return {.tokens = page_tokens, .sections = std::vector<KVPageSection>(layers, layout.page().section())};
}

std::optional<PagedKVPoolResolution> resolvePagedKVPoolGeometry(
    const PagedKVPoolBudget &budget)
{
    budget.page.validate();
    if (!budget.request_records || !budget.max_pages_per_request)
        throw std::invalid_argument("Paged KV pool geometry requires positive request/bound geometry");
    if (budget.capped && !budget.cap_bytes)
        throw std::invalid_argument("Paged KV pool explicit cap requires a positive byte budget");
    const std::size_t effective =
        budget.capped && budget.cap_bytes < budget.remaining_budget_bytes
            ? budget.cap_bytes
            : budget.remaining_budget_bytes;
    const std::size_t frames = effective / budget.page.bytes();
    if (frames < budget.max_pages_per_request) return std::nullopt;
    PhysicalPagePoolGeometry geometry{
        .frames = frames, .request_records = budget.request_records,
        .max_pages_per_request = budget.max_pages_per_request, .page = budget.page};
    geometry.validate();
    PagedKVPoolResolution resolution;
    resolution.geometry = geometry;
    resolution.budget_bytes = frames * budget.page.bytes();
    return resolution;
}
} // namespace llaminar2
