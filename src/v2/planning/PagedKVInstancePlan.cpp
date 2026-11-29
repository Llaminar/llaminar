/**
 * @file PagedKVInstancePlan.cpp
 * @brief Single-candidate pooled-KV instance bundling implementation.
 */
#include "PagedKVInstancePlan.h"
#include "execution/prefix_cache/PagedKVArchiveStore.h"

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
    // One pooled-KV instance is ONE admitted consumer: table metadata and
    // pool frames both compete for the same remaining budget, so the typed
    // table metadata is priced FIRST and the pool frames come out of what is
    // left. That keeps the complete BOM inside the supplied budget (the
    // all-resource rule) and makes the metadata never cheaper than reality.
    CPUFP32PagedKVTableGeometry table_geometry{
        remaining.max_pages_per_request, policy.bank_count,
        policy.readers_per_bank, policy.page_tokens,
        0, 0};
    if (policy.bank_count > std::numeric_limits<std::uint64_t>::max() - policy.request_records)
        throw std::overflow_error("Paged KV instance issuance envelope overflows");
    table_geometry.issuance_budget =
        static_cast<std::uint64_t>(policy.bank_count) +
        static_cast<std::uint64_t>(policy.request_records);
    table_geometry.issuance_headroom = static_cast<std::uint64_t>(policy.bank_count);
    // S4/D4: the frame descriptor capacity is the POOL's resolved frame count
    // (the table metadata is proportional to live frames, never lifetime
    // issuance). The pool and table couple: resolve the pool against the
    // base metadata first, seat it exactly, then build the table geometry
    // (frame descriptors + root ordinals) against the resolved frames.
    const auto seat_pool = [&](std::size_t table_bytes)
        -> std::optional<PagedKVPoolResolution>
    {
        if (table_bytes >= remaining.remaining_budget_bytes)
            return std::nullopt;
        PagedKVPoolBudget pool_budget = remaining;
        pool_budget.remaining_budget_bytes =
            remaining.remaining_budget_bytes - table_bytes;
        pool_budget.request_records = policy.request_records;
        if (config.pool_budget_mode == PagedKVPoolBudgetMode::Cap)
        {
            pool_budget.capped = true;
            pool_budget.cap_bytes = config.pool_cap_bytes;
            if (config.pool_cap_bytes / pool_budget.frame_bytes <
                pool_budget.max_pages_per_request)
                return std::nullopt;
        }
        return resolvePagedKVPoolGeometry(pool_budget);
    };
    const auto base_table_bytes = CPUFP32PagedKVTable::physicalBytes(
        table_geometry, device, placement);
    auto pool = seat_pool(base_table_bytes);
    if (!pool || pool->geometry.frames < pool->geometry.max_pages_per_request)
        return std::nullopt;
    // (The exact-seat loop below adjusts the provisional pool.)
    table_geometry.frame_capacity = pool->geometry.frames;
    const auto full_table_bytes = CPUFP32PagedKVTable::physicalBytes(
        table_geometry, device, placement);
    auto refit = seat_pool(full_table_bytes);
    if (refit)
        pool = std::move(refit);
    if (!pool || pool->geometry.frames < pool->geometry.max_pages_per_request)
        return std::nullopt;
    table_geometry.frame_capacity = pool->geometry.frames;

    if (!pool || pool->geometry.frames < pool->geometry.max_pages_per_request)
        return std::nullopt; // No frame or under-cap per-request bound: no instance.
    // Exact seat (independent-review finding 6): the geometry resolves at the
    // raw frame cost, but the complete BOM also prices per-frame allocator
    // roots, fixed request/witness roots AND the D4 frame descriptors. Step
    // the frame count down by the exact marginal cost so the planned BOM
    // NEVER exceeds the admitted budget — price-all-metadata-before-choosing-
    // frames. The table bytes track the provisional frame count (descriptors
    // grow with seals) and are recomputed on every step.
    for (;;)
    {
        table_geometry.frame_capacity = pool->geometry.frames;
        const auto seat_table_bytes = CPUFP32PagedKVTable::physicalBytes(
            table_geometry, device, placement);
        const auto candidate_bytes = PhysicalPagePool::physicalBytes(
            pool->geometry, device, placement);
        if (seat_table_bytes <= std::numeric_limits<std::size_t>::max() - candidate_bytes &&
            seat_table_bytes + candidate_bytes <= remaining.remaining_budget_bytes)
            break;
        if (pool->geometry.frames <= pool->geometry.max_pages_per_request)
            return std::nullopt; // The boundary itself cannot fit: no instance.
        auto smaller = pool->geometry;
        --smaller.frames;
        const auto smaller_bytes = PhysicalPagePool::physicalBytes(
            smaller, device, placement);
        // The per-frame marginal can be zero when the allocator roots round
        // whole allocations up; the byte root priced per geometry frame is
        // the exact lower bound of the per-frame cost, so the seat uses the
        // MAXIMUM of the observed diff and the geometric frame cost (never
        // zero — an over-budget plan can always shed at least one frame).
        const auto marginal = std::max<std::size_t>(
            candidate_bytes - smaller_bytes, pool->geometry.frame_bytes);
        const auto over = (seat_table_bytes + candidate_bytes >
                           remaining.remaining_budget_bytes)
            ? (seat_table_bytes + candidate_bytes -
               remaining.remaining_budget_bytes)
            : 0u;
        const auto shrink = (over + marginal - 1u) / std::max<std::size_t>(marginal, 1u);
        if (shrink == 0u || shrink >= pool->geometry.frames)
            return std::nullopt;
        pool->geometry.frames -= shrink;
    }
    // Final D4 wiring: the table descriptor capacity = the exact-seated pool's
    // frame count; the complete BOM prices the FINAL geometry (descriptors +
    // ordinals) — never the provisional one.
    table_geometry.frame_capacity = pool->geometry.frames;
    const auto table_bytes = CPUFP32PagedKVTable::physicalBytes(
        table_geometry, device, placement);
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
            pool->geometry.frames + 4; // + in-flight + pending + old gen + rounding.
        if (config.disk_journal_membership < membership_need)
            throw std::invalid_argument("paged KV disk membership " +
                std::to_string(config.disk_journal_membership) +
                " is below the planned geometry's typed extent need (" +
                std::to_string(membership_need) + ")");
        const auto smallest_extent =
            pagedKVArchiveExtentBytes(pool->geometry.frame_bytes);
        if (config.disk_cap_bytes < smallest_extent)
            throw std::invalid_argument("paged KV disk quota " +
                std::to_string(config.disk_cap_bytes) +
                " cannot hold one rounded extent of the admitted frame geometry (" +
                std::to_string(smallest_extent) + " bytes)");
    }
    PagedKVInstancePlan plan;
    plan.pool_geometry = pool->geometry;
    plan.table_geometry = table_geometry;
    // The complete BOM is priced by the FACTORIES (exact object/allocator
    // overhead), never by the raw frame-product estimate: PMA charges what
    // the pool and table actually materialize, and admission must match it.
    const auto pool_bytes = PhysicalPagePool::physicalBytes(pool->geometry, device, placement);
    if (table_bytes > std::numeric_limits<std::size_t>::max() - pool_bytes)
        throw std::overflow_error("Paged KV instance complete BOM overflows");
    plan.total_bytes = pool_bytes + table_bytes;
    // The advertised budget must BOUND the planned bytes (independent-review
    // finding 6): the pool geometry resolved at raw frame cost, but the real
    // BOM prices per-frame metadata and allocator backing. A complete BOM
    // above the input budget is never an admitted candidate — fail closed
    // here with a precise diagnostic, never return an over-budget plan that
    // only later PMA materialization can refuse.
    if (plan.total_bytes > remaining.remaining_budget_bytes)
        return std::nullopt;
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
