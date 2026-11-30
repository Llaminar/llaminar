/**
 * @file PagedKVInstancePlan.cpp
 * @brief Single-candidate pooled-KV instance bundling implementation.
 */
#include "PagedKVInstancePlan.h"
#include "execution/prefix_cache/PagedKVArchiveStore.h"
#include <algorithm>
#include <numeric>

namespace llaminar2
{
std::optional<PagedKVInstancePlan> planPagedKVInstance(
    const PagedKVTierConfig &config, const PagedKVPoolBudget &remaining,
    const PagedKVInstancePolicy &policy, DeviceId device,
    CPUStoragePlacement placement)
{
    std::string error;
    if (!config.valid(&error)) throw std::invalid_argument(error);
    if (device.is_cpu() && config.host_tier_mode != PagedKVHostTierMode::Off)
        throw std::invalid_argument(
            "paged KV host retained tier (auto/cap) is the discrete GPU/RAM "
            "tier's consumer (the O3 GPU route); a CPU pooled route admits "
            "host_tier_mode=off only — the CPU pool's retained tier is the "
            "configured disk route, never an inert parsed-but-unconsumed cap");
    if (policy.page_tokens <= 0 || !policy.bank_count || !policy.readers_per_bank ||
        !policy.request_records)
        throw std::invalid_argument("Paged KV instance policy requires positive exact geometry");
    if (remaining.frame_bytes == 0 || remaining.max_pages_per_request == 0)
        throw std::invalid_argument("Paged KV instance budget requires exact frame and per-request geometry");
    auto pool_budget = remaining;
    pool_budget.request_records = policy.request_records;
    if (config.pool_budget_mode == PagedKVPoolBudgetMode::Cap)
    {
        pool_budget.cap_bytes = pool_budget.capped
            ? std::min(pool_budget.cap_bytes, config.pool_cap_bytes)
            : config.pool_cap_bytes;
        pool_budget.capped = true;
    }
    const auto raw_pool = resolvePagedKVPoolGeometry(pool_budget);
    if (!raw_pool) return std::nullopt;

    // Raw payload only bounds the search. Materialized table/map, pool
    // frame handles, witness storage and allocator rounding are monotone
    // with frame count. Find the largest legal seat against their exact BOM
    // rather than applying a marginal-cost estimate to a rounded root.
    auto pool_geometry = raw_pool->geometry;
    const auto make_table = [&](std::size_t frames) {
        // A retained version can outlive the next in-place content commit.
        return CPUFP32PagedKVTableGeometry{remaining.max_pages_per_request,
            policy.bank_count, policy.readers_per_bank, policy.page_tokens, 2 * frames + 4};
    };
    const auto price = [&](std::size_t frames) -> std::optional<std::size_t> {
        auto candidate = pool_geometry;
        candidate.frames = frames;
        try
        {
            const auto pool = PhysicalPagePool::physicalBytes(candidate, device, placement);
            const auto table = CPUFP32PagedKVTable::physicalBytes(make_table(frames), device, placement);
            if (pool <= remaining.remaining_budget_bytes &&
                table <= remaining.remaining_budget_bytes - pool)
                return pool + table;
        }
        catch (const std::overflow_error &)
        {
            // An unrepresentable physical BOM cannot fit a size_t budget.
        }
        return std::nullopt;
    };
    const auto max_indexed_frames = (CPUFP32PagedKVTableGeometry::kMaximumDescriptorCapacity - 4) / 2;
    auto largest = std::min(pool_geometry.frames, max_indexed_frames);
    auto smallest = pool_geometry.max_pages_per_request;
    if (smallest > largest || !price(smallest)) return std::nullopt;
    while (smallest < largest)
    {
        // Round up so measuring the lower endpoint never stalls.
        const auto candidate = std::midpoint(largest, smallest);
        if (price(candidate))
            smallest = candidate;
        else
            largest = candidate - 1;
    }
    pool_geometry.frames = smallest;
    const auto table_geometry = make_table(smallest);
    const auto total = price(smallest);
    if (!total)
        throw std::logic_error("Paged KV exact seat changed after pricing");
    if (config.disk_enabled)
    {
        // Composed route: the disk membership is sized from the PLANNED
        // geometry's typed need — one record per admitted frame, plus one
        // in-flight write, one pending replacement, one retained old
        // generation (old+new extents are both admitted until retired) and
        // one journal/rounding record. The quota must hold at least one
        // rounded extent of the admitted frame geometry (floor note: without
        // the archive header; a per-section put refuses precisely when its
        // exact serialized size crosses a block boundary). An authored cap
        // below the need, or a quota that cannot hold the smallest possible
        // section, fails closed here with a precise diagnostic (never a
        // silent boundary, never a default).
        const std::size_t membership_need =
            pool_geometry.frames + 4; // + in-flight + pending + old gen + rounding.
        if (config.disk_journal_membership < membership_need)
            throw std::invalid_argument("paged KV disk membership " +
                std::to_string(config.disk_journal_membership) +
                " is below the planned geometry's typed extent need (" +
                std::to_string(membership_need) + ")");
        const auto smallest_extent =
            pagedKVArchiveExtentBytes(pool_geometry.layerBytes());
        if (config.disk_cap_bytes < smallest_extent)
            throw std::invalid_argument("paged KV disk quota " +
                std::to_string(config.disk_cap_bytes) +
                " cannot hold one rounded extent of the admitted frame geometry (" +
                std::to_string(smallest_extent) + " bytes)");
    }
    PagedKVInstancePlan plan;
    plan.pool_geometry = pool_geometry;
    plan.table_geometry = table_geometry;
    plan.total_bytes = *total;
    if (config.disk_enabled)
    {
        auto route = validatePagedKVDiskRoute(config);
        if (!route.valid)
            throw std::invalid_argument(route.refusal);
        plan.disk_route = route;
    }
    return plan;
}
} // namespace llaminar2
