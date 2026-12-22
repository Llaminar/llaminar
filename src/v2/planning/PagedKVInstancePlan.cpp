/**
 * @file PagedKVInstancePlan.cpp
 * @brief Single-candidate pooled-KV instance bundling implementation.
 */
#include "PagedKVInstancePlan.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/prefix_cache/PagedKVArchiveStore.h"
#include <algorithm>
#include <numeric>

namespace llaminar2
{
std::size_t PagedKVForwardWorkspacePlan::maxSuffixBlocks(int page_tokens) const
{
    if (max_rows <= 0 || page_tokens <= 0)
        throw std::invalid_argument("Paged KV forward workspace requires positive chunk and page geometry");
    return 1 + (static_cast<std::size_t>(max_rows) + page_tokens - 2) / page_tokens;
}

std::size_t PagedKVForwardWorkspacePlan::physicalBytes(int page_tokens, DeviceId device,
    CPUStoragePlacement placement) const
{
    static_assert(alignof(PooledKVBlockForward) <= AlignedVector<std::byte>::ALIGNMENT);
    if (!seats || seats > std::numeric_limits<std::size_t>::max() / sizeof(PooledKVBlockForward))
        throw std::invalid_argument("Paged KV forward workspace seat count is not representable");
    const auto objects = CPUStorageRoot<std::byte>(seats * sizeof(PooledKVBlockForward),
        PhysicalMemoryOwner::KVCache, device, placement).physicalBytes();
    const auto work = PooledKVBlockForward::physicalBytes(maxSuffixBlocks(page_tokens), device, placement);
    if (work > (std::numeric_limits<std::size_t>::max() - objects) / seats)
        throw std::overflow_error("Paged KV forward workspace BOM overflows");
    return objects + work * seats;
}

void PagedKVForwardWorkspacePlan::validate(const PhysicalPagePoolGeometry &pool,
    const CPUFP32PagedKVTableGeometry &table, DeviceId device) const
{
    if (table.format == KVStorageFormat::Q16_1 &&
        (dimension > Q16KVBlockLayout::kMaxAttentionHeadDimension ||
            !Q16KVBlockLayout::forHead(dimension).wholeHeadBlocks()))
        throw std::invalid_argument("Packed CPU Q16_1 KV head geometry exceeds its native block or scratch bound");
    const auto native = KVNativeStorageLayout::resolve(KVCacheFamily::AttentionOnly,
        heads, dimension, table.format, device).pagePayload(table.page_tokens).totalBytes();
    const auto suffix = maxSuffixBlocks(table.page_tokens);
    if (!device.is_cpu() || !seats || seats > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        seats > pool.request_records || seats > table.bank_count / 2 ||
        suffix > pool.max_pages_per_request || suffix > table.page_capacity || native != pool.layerBytes())
        throw std::invalid_argument("Paged KV workspace is outside the admitted native block and publication envelope");
}

std::optional<PagedKVInstancePlan> planPagedKVInstance(
    const PagedKVTierLimits &config, const PagedKVPoolBudget &remaining,
    const PagedKVInstancePolicy &policy, DeviceId device,
    CPUStoragePlacement placement)
{
    std::string error;
    if (!config.valid(&error)) throw std::invalid_argument(error);
    if (config.diskEnabled() && !PagedKVArchive::supports(policy.format))
        throw std::invalid_argument("Packed CPU KV has no native archive for this encoding");
    if (policy.page_tokens <= 0 || !policy.bank_count || !policy.readers_per_bank ||
        !policy.request_records)
        throw std::invalid_argument("Paged KV instance policy requires positive exact geometry");
    if (remaining.frame_bytes == 0 || remaining.max_pages_per_request == 0)
        throw std::invalid_argument("Paged KV instance budget requires exact frame and per-request geometry");
    auto pool_budget = remaining;
    pool_budget.request_records = policy.request_records;
    if (config.pool_cap_bytes > 0)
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
            policy.bank_count, policy.readers_per_bank, policy.page_tokens, 2 * frames + 4, policy.format, policy.role};
    };
    std::size_t forward_bytes = 0;
    if (policy.forward_workspaces)
    {
        policy.forward_workspaces->validate(pool_geometry, make_table(1), device);
        forward_bytes = policy.forward_workspaces->physicalBytes(policy.page_tokens, device, placement);
        if (forward_bytes > remaining.remaining_budget_bytes) return std::nullopt;
    }
    const auto pool_table_budget = remaining.remaining_budget_bytes - forward_bytes;
    const auto price = [&](std::size_t frames) -> std::optional<std::size_t> {
        auto candidate = pool_geometry;
        candidate.frames = frames;
        try
        {
            const auto pool = PhysicalPagePool::physicalBytes(candidate, device, placement);
            const auto table = CPUFP32PagedKVTable::physicalBytes(make_table(frames), device, placement);
            if (pool <= pool_table_budget && table <= pool_table_budget - pool)
                return pool + table + forward_bytes;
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
    // Composed route: one journal record per admitted frame, plus one
    // in-flight write, one pending replacement, one retained old generation
    // and one journal/rounding record. Derived, never authored.
    const std::size_t membership_need = pool_geometry.frames + 4;
    if (config.diskEnabled())
    {
        // The quota must hold at least one rounded extent of the admitted
        // frame geometry (floor note: without the archive header; a
        // per-section put refuses precisely when its exact serialized size
        // crosses a block boundary). A quota that cannot hold the smallest
        // possible section fails closed here with a precise diagnostic.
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
    plan.forward_workspaces = policy.forward_workspaces;
    if (config.diskEnabled())
    {
        auto route = validatePagedKVDiskRoute(config, membership_need);
        if (!route.valid)
            throw std::invalid_argument(route.refusal);
        plan.disk_route = route;
    }
    return plan;
}
namespace
{
/** @brief Startup inputs shared by the single-role and role-pair packed planners. */
struct PackedCPUServingInputs
{
    const PhysicalMemoryBOM &mandatory;
    const PagedKVTierLimits &config;
    const ServingGeometry &geometry;
    int seats, context, layers, shifted_layers, heads, dimension;
    KVStorageFormat format;
    CPUStoragePlacement placement;
};

/**
 * @brief Price the packed instance of every role within one complete budget.
 *
 * With `shifted_layers == 0` only the main instance exists. Otherwise the
 * bound is split between the roles by their per-token frame bytes (same head
 * geometry, so in proportion to their layer counts): both roles then reach
 * the same token capacity, and neither borrows the other's frames.
 */
std::optional<PackedCPUServingRolePlans> planPackedCPUServingRoles(const PackedCPUServingInputs &in)
{
    const auto device = in.mandatory.resource().device;
    if (!device.is_cpu() || in.mandatory.bytes(PhysicalMemoryOwner::KVCache) != 0 ||
        in.seats <= 0 || in.context <= 0 || in.layers <= 0 || in.shifted_layers < 0 ||
        in.heads <= 0 || in.dimension <= 0)
        throw std::invalid_argument("Packed CPU serving requires a non-KV CPU BOM and positive model/seat geometry");
    std::string refusal;
    if (!in.config.valid(&refusal)) throw std::invalid_argument(refusal);
    if (!in.geometry.aligned(&refusal)) throw std::invalid_argument(refusal);
    if (in.format != KVStorageFormat::FP32 && in.format != KVStorageFormat::Q16_1)
        throw std::invalid_argument("Packed CPU serving supports native FP32 and Q16_1 KV only");
    if (in.format == KVStorageFormat::Q16_1 &&
        (in.dimension > Q16KVBlockLayout::kMaxAttentionHeadDimension ||
            !Q16KVBlockLayout::forHead(in.dimension).wholeHeadBlocks()))
        throw std::invalid_argument("Packed CPU Q16_1 KV head geometry exceeds its native block or scratch bound");
    if (in.shifted_layers > 0 && in.config.diskEnabled())
        throw std::invalid_argument("Packed CPU MTP serving keeps no disk tier: its shifted history has no archive");
    const auto count = static_cast<std::size_t>(in.seats);
    if (count > (std::numeric_limits<std::size_t>::max() - 2) / 3)
        throw std::overflow_error("Packed CPU serving seat envelope overflows");
    const auto page_tokens = in.geometry.page_tokens;
    const auto policy_for = [&](PagedKVPageRole role, std::size_t idle) {
        return PagedKVInstancePolicy{
            .page_tokens = page_tokens,
            // Current, preparing and retired-reader roots per seat, plus one
            // retention transition and one reader-qualified replacement root.
            // Every idle prompt keeps one immutable root of its own.
            .bank_count = 3 * count + 2 + idle,
            .readers_per_bank = 4,
            .request_records = 2 * count + 2,
            .forward_workspaces = PagedKVForwardWorkspacePlan{
                .seats = count, .max_rows = std::min(in.context, in.geometry.chunk_tokens),
                .heads = in.heads, .dimension = in.dimension,
            },
            .format = in.format,
            .role = role,
        };
    };
    const auto native = KVNativeStorageLayout::resolve(
        KVCacheFamily::AttentionOnly, in.heads, in.dimension, in.format, device);
    const auto context_blocks = 1 + static_cast<std::size_t>(in.context - 1) / page_tokens;
    // Bound the COMPLETE candidate (including map, persistent seats and allocator rounding),
    // not just its payload frames. The BOM already accounts for retained credits.
    const auto remaining = in.mandatory.remainingBytes();
    // Every candidate must hold at least one full-context request
    // (max_pages_per_request); planPagedKVInstance returns empty otherwise.
    const auto plan_role = [&](std::size_t limit, int layers, PagedKVPageRole role,
                               bool disk) -> std::optional<PagedKVInstancePlan> {
        if (!limit) return std::nullopt;
        auto bounded = in.config;
        bounded.pool_cap_bytes = 0; // The limit below is the complete bound.
        if (!disk)
        {
            bounded.disk_cap_bytes = 0;
            bounded.disk_dir.clear();
        }
        const auto records = policy_for(role, 0).request_records;
        const auto budget = pricePagedKVAttentionFrames(limit, native, page_tokens,
            static_cast<std::size_t>(layers), records, context_blocks + 4);
        // An idle prompt worth keeping spans several pages. Scaling the index
        // with the pool keeps its metadata negligible in a small one.
        const auto idle = role == PagedKVPageRole::Main
            ? std::min(in.config.idle_prefixes, limit / budget.frame_bytes / 8) : 0;
        auto plan = planPagedKVInstance(bounded, budget, policy_for(role, idle), device, in.placement);
        if (plan) plan->idle_prefixes = idle;
        return plan;
    };
    const auto plan_within = [&](std::size_t limit) -> std::optional<PackedCPUServingRolePlans> {
        if (!limit) return std::nullopt;
        if (!in.shifted_layers)
        {
            auto main = plan_role(limit, in.layers, PagedKVPageRole::Main, true);
            if (!main) return std::nullopt;
            return PackedCPUServingRolePlans{.main = std::move(*main), .shifted = {}};
        }
        // Split by per-token frame bytes: give the main history the largest
        // share for which the shifted history, priced in the rest, still
        // has at least as many frames. A shifted history never has more rows
        // than the main history of the same request, so the shifted pool can
        // never run out before the main pool does; fixed per-instance
        // metadata is why the split is searched rather than proportional.
        const auto split = [&](std::size_t main_limit) -> std::optional<PackedCPUServingRolePlans> {
            auto main = plan_role(main_limit, in.layers, PagedKVPageRole::Main, false);
            if (!main || main->total_bytes > limit) return std::nullopt;
            auto shifted = plan_role(limit - main->total_bytes, in.shifted_layers, PagedKVPageRole::Shifted, false);
            if (!shifted || shifted->pool_geometry.frames < main->pool_geometry.frames) return std::nullopt;
            return PackedCPUServingRolePlans{.main = std::move(*main), .shifted = std::move(*shifted)};
        };
        // The smallest main bound that holds one full-context request.
        if (!plan_role(limit, in.layers, PagedKVPageRole::Main, false)) return std::nullopt;
        std::size_t low = 0, high = limit; // main plan absent at low, present at high
        while (high - low > 1)
        {
            const auto mid = low + (high - low) / 2;
            if (plan_role(mid, in.layers, PagedKVPageRole::Main, false))
                high = mid;
            else
                low = mid;
        }
        if (!split(high)) return std::nullopt;
        // The largest main bound whose split still leaves the shifted pool enough frames.
        low = high;
        high = limit;
        if (split(high)) low = high;
        while (high - low > 1)
        {
            const auto mid = low + (high - low) / 2;
            if (split(mid))
                low = mid;
            else
                high = mid;
        }
        return split(low);
    };
    if (in.config.pool_cap_bytes == 0)
        return plan_within(remaining);
    if (in.config.pool_cap_exact)
    {
        // An authored budget bounds ALL KV in the tier (running and idle). A
        // budget the allocator cannot admit is refused, never clamped.
        if (in.config.pool_cap_bytes > remaining)
            throw PhysicalMemoryCapacityExhausted("Packed CPU KV budget " +
                std::to_string(in.config.pool_cap_bytes) + " bytes exceeds the " +
                std::to_string(remaining) + " bytes remaining after the mandatory memory demand");
        return plan_within(in.config.pool_cap_bytes);
    }
    // Default budget: start at the default, shrink to what the allocator
    // admits, and grow (never past what it admits) until one full-context
    // request fits. The smallest such bound is chosen by bisection; plans are
    // pure arithmetic over the exact BOM.
    auto low = std::min(in.config.pool_cap_bytes, remaining);
    if (auto plan = plan_within(low)) return plan;
    if (!plan_within(remaining)) return std::nullopt;
    auto high = remaining; // Known to fit; low is known not to.
    while (high - low > 1)
    {
        const auto mid = low + (high - low) / 2;
        if (plan_within(mid))
            high = mid;
        else
            low = mid;
    }
    return plan_within(high);
}
} // namespace

std::optional<PagedKVInstancePlan> planPackedCPUServingKV(
    const PhysicalMemoryBOM &mandatory, const PagedKVTierLimits &config, const ServingGeometry &geometry,
    int seats, int context, int layers, int heads, int dimension, KVStorageFormat format, CPUStoragePlacement placement)
{
    auto plans = planPackedCPUServingRoles({mandatory, config, geometry, seats, context, layers, 0,
        heads, dimension, format, placement});
    if (!plans) return std::nullopt;
    return std::move(plans->main);
}

std::optional<PackedCPUServingRolePlans> planPackedCPUServingRoleKV(
    const PhysicalMemoryBOM &mandatory, const PagedKVTierLimits &config, const ServingGeometry &geometry,
    int seats, int context, int layers, int shifted_layers, int heads, int dimension, KVStorageFormat format,
    CPUStoragePlacement placement)
{
    if (shifted_layers <= 0)
        throw std::invalid_argument("Packed CPU MTP serving requires a positive shifted layer count");
    return planPackedCPUServingRoles({mandatory, config, geometry, seats, context, layers, shifted_layers,
        heads, dimension, format, placement});
}
} // namespace llaminar2
