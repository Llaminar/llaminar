/**
 * @file PagedKVInstancePlan.cpp
 * @brief Single-candidate pooled-KV instance bundling implementation.
 */
#include "PagedKVInstancePlan.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/prefix_cache/PooledPrefixStore.h"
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

KVPageSection PagedKVForwardWorkspacePlan::attentionSection(KVStorageFormat format) const
{
    return KVNativeStorageLayout::forCPUPages(format, heads, dimension).page().section();
}

std::size_t PagedKVForwardWorkspacePlan::physicalBytes(const PageFrameLayout &page,
    const CPUFP32PagedKVTableGeometry &table, DeviceId device, CPUStoragePlacement placement) const
{
    const auto with_kv = heads ? std::count(page.sections.begin(), page.sections.end(), attentionSection(table.format)) : 0;
    const auto mapped_pages = with_kv == static_cast<std::ptrdiff_t>(page.sections.size()) ? 0 : table.page_capacity;
    static_assert(alignof(PooledKVBlockForward) <= AlignedVector<std::byte>::ALIGNMENT);
    if (!seats || seats > std::numeric_limits<std::size_t>::max() / sizeof(PooledKVBlockForward))
        throw std::invalid_argument("Paged KV forward workspace seat count is not representable");
    const auto objects = CPUStorageRoot<std::byte>(seats * sizeof(PooledKVBlockForward),
        PhysicalMemoryOwner::KVCache, device, placement).physicalBytes();
    const auto work = PooledKVBlockForward::physicalBytes(maxSuffixBlocks(table.page_tokens), mapped_pages, device, placement);
    if (work > (std::numeric_limits<std::size_t>::max() - objects) / seats)
        throw std::overflow_error("Paged KV forward workspace BOM overflows");
    return objects + work * seats;
}

void PagedKVForwardWorkspacePlan::validate(const PhysicalPagePoolGeometry &pool,
    const CPUFP32PagedKVTableGeometry &table, DeviceId device) const
{
    const auto &sections = pool.page.sections;
    const bool has_kv = !heads ||
        std::find(sections.begin(), sections.end(), attentionSection(table.format)) != sections.end();
    const auto suffix = maxSuffixBlocks(table.page_tokens);
    if (!device.is_cpu() || !seats || seats > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        seats > pool.request_records || seats > table.bank_count / 2 ||
        suffix > pool.max_pages_per_request || suffix > table.page_capacity ||
        pool.page.tokens != table.page_tokens || !has_kv)
        throw std::invalid_argument("Paged KV workspace is outside the admitted page content and publication envelope");
}

std::optional<PagedKVInstancePlan> planPagedKVInstance(
    const PagedKVTierLimits &config, const PagedKVPoolBudget &remaining,
    const PagedKVInstancePolicy &policy, DeviceId device,
    CPUStoragePlacement placement)
{
    std::string error;
    if (!config.valid(&error)) throw std::invalid_argument(error);
    if (policy.page_tokens <= 0 || !policy.bank_count || !policy.readers_per_bank ||
        !policy.request_records)
        throw std::invalid_argument("Paged KV instance policy requires positive exact geometry");
    if (remaining.max_pages_per_request == 0)
        throw std::invalid_argument("Paged KV instance budget requires exact per-request geometry");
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
    // frame handles and allocator rounding are monotone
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
        forward_bytes = policy.forward_workspaces->physicalBytes(pool_geometry.page, make_table(1), device, placement);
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
    if (policy.max_frames) largest = std::min(largest, policy.max_frames);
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
    if (config.diskEnabled() && !PooledPrefixStore::slotCount(config.disk_cap_bytes, pool_geometry.page.bytes()))
        throw std::invalid_argument("--prefix-cache-disk-budget-mb gives " + std::to_string(config.disk_cap_bytes) +
            " bytes, which cannot hold one KV page of " + std::to_string(pool_geometry.page.bytes()) +
            " bytes and its index");
    PagedKVInstancePlan plan;
    plan.pool_geometry = pool_geometry;
    plan.table_geometry = table_geometry;
    plan.total_bytes = *total;
    plan.forward_workspaces = policy.forward_workspaces;
    if (config.diskEnabled()) plan.disk = PooledDiskTier{config.disk_dir, config.disk_cap_bytes};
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
    int seats, context;
    const ServingPageContent &content;
    CPUStoragePlacement placement;
    std::size_t max_frames = 0; ///< Of the main history.
};

/**
 * @brief Price the packed instance of every role within one complete budget.
 *
 * Without a shifted history only the main instance exists. Otherwise the
 * bound is split between the roles by their per-token frame bytes (same head
 * geometry, so in proportion to their layer counts): both roles then reach
 * the same token capacity, and neither borrows the other's frames.
 */
std::optional<PackedCPUServingRolePlans> planPackedCPUServingRoles(const PackedCPUServingInputs &in)
{
    const auto device = in.mandatory.resource().device;
    if (!device.is_cpu() || in.mandatory.bytes(PhysicalMemoryOwner::KVCache) != 0 ||
        in.seats <= 0 || in.context <= 0 || in.content.main.empty() || in.content.heads < 0 || in.content.dimension < 0)
        throw std::invalid_argument("Packed CPU serving requires a non-KV CPU BOM and positive model/seat geometry");
    std::string refusal;
    if (!in.config.valid(&refusal)) throw std::invalid_argument(refusal);
    if (!in.geometry.aligned(&refusal)) throw std::invalid_argument(refusal);
    const auto count = static_cast<std::size_t>(in.seats);
    if (count > (std::numeric_limits<std::size_t>::max() - 4) / 4)
        throw std::overflow_error("Packed CPU serving seat envelope overflows");
    const auto page_tokens = in.geometry.page_tokens;
    const auto policy_for = [&](PagedKVPageRole role, std::size_t idle) {
        return PagedKVInstancePolicy{
            .page_tokens = page_tokens,
            // The current and the next root of every seat, and two while the cache changes
            // one. Transfers that a request has left behind hold theirs until the disk is
            // done: PooledPrefixCache allows one more read, and one more write, than there
            // are seats. Every idle prompt keeps one immutable root of its own.
            .bank_count = 4 * count + 4 + idle,
            .readers_per_bank = 4,
            // The last page and the next pages of every seat, one copy for the cache, and
            // the reads of PooledPrefixCache::beginImport(): one more than there are seats.
            .request_records = 3 * count + 2,
            .forward_workspaces = PagedKVForwardWorkspacePlan{
                .seats = count, .max_rows = std::min(in.context, in.geometry.chunk_tokens),
                .heads = role == PagedKVPageRole::Shifted && in.content.shifted_heads ? in.content.shifted_heads : in.content.heads,
                .dimension = in.content.dimension,
            },
            .format = in.content.format,
            .role = role,
            .max_frames = role == PagedKVPageRole::Main ? in.max_frames : 0,
        };
    };
    const auto context_blocks = 1 + static_cast<std::size_t>(in.context - 1) / page_tokens;
    // Bound the COMPLETE candidate (including map, persistent seats and allocator rounding),
    // not just its payload frames. The BOM already accounts for retained credits.
    const auto remaining = in.mandatory.remainingBytes();
    // Every candidate must hold at least one full-context request
    // (max_pages_per_request); planPagedKVInstance returns empty otherwise.
    // The main instance owns the disk tier. Its slots hold both halves of a page.
    const auto plan_role = [&](std::size_t limit, PagedKVPageRole role,
                               std::optional<std::size_t> prompts = {}) -> std::optional<PagedKVInstancePlan> {
        if (!limit) return std::nullopt;
        auto bounded = in.config;
        bounded.pool_cap_bytes = 0; // The limit below is the complete bound.
        if (role != PagedKVPageRole::Main)
        {
            bounded.disk_cap_bytes = 0;
            bounded.disk_dir.clear();
        }
        const auto records = policy_for(role, 0).request_records;
        const PagedKVPoolBudget budget{.remaining_budget_bytes = limit,
            .page = {.tokens = page_tokens, .sections = role == PagedKVPageRole::Main ? in.content.main : in.content.shifted},
            .request_records = records, .max_pages_per_request = context_blocks + 4};
        // An idle prompt worth keeping spans several pages. Scaling the index
        // with the pool keeps its metadata negligible in a small one.
        const auto idle = prompts.value_or(std::min(in.config.idle_prefixes, limit / budget.page.bytes() / 8));
        auto plan = planPagedKVInstance(bounded, budget, policy_for(role, idle), device, in.placement);
        if (plan) plan->idle_prefixes = idle;
        return plan;
    };
    const auto plan_within = [&](std::size_t limit) -> std::optional<PackedCPUServingRolePlans> {
        if (!limit) return std::nullopt;
        if (in.content.shifted.empty())
        {
            auto main = plan_role(limit, PagedKVPageRole::Main);
            if (!main) return std::nullopt;
            return PackedCPUServingRolePlans{.main = std::move(*main), .shifted = {}};
        }
        // Split by per-token frame bytes: give the main history the largest
        // share for which the shifted history, priced in the rest, still
        // has as many frames and the spare ones it needs. The shifted pool
        // then never runs out before the main pool does. Fixed per-instance
        // metadata is why the split is searched rather than proportional.
        const auto split = [&](std::size_t main_limit) -> std::optional<PackedCPUServingRolePlans> {
            auto main = plan_role(main_limit, PagedKVPageRole::Main);
            if (!main || main->total_bytes > limit) return std::nullopt;
            auto shifted = plan_role(limit - main->total_bytes, PagedKVPageRole::Shifted, main->idle_prefixes);
            const auto needed = main->pool_geometry.frames + pooledShiftedSpareFrames(count, main->idle_prefixes);
            if (!shifted || shifted->pool_geometry.frames < needed) return std::nullopt;
            return PackedCPUServingRolePlans{.main = std::move(*main), .shifted = std::move(*shifted)};
        };
        // The smallest main bound that holds one full-context request.
        if (!plan_role(limit, PagedKVPageRole::Main)) return std::nullopt;
        std::size_t low = 0, high = limit; // main plan absent at low, present at high
        while (high - low > 1)
        {
            const auto mid = low + (high - low) / 2;
            if (plan_role(mid, PagedKVPageRole::Main))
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

ServingPageContent ServingPageContent::attention(int layers, int shifted_layers, int heads, int dimension,
    KVStorageFormat format, std::optional<KVPageSection> index, int shifted_heads)
{
    if (layers <= 0 || shifted_layers < 0)
        throw std::invalid_argument("Serving pages need at least one attention layer");
    if (!shifted_heads) shifted_heads = heads;
    const auto section = KVNativeStorageLayout::forCPUPages(format, heads, dimension).page().section();
    const auto shifted = KVNativeStorageLayout::forCPUPages(format, shifted_heads, dimension).page().section();
    ServingPageContent content{.shifted = std::vector(static_cast<std::size_t>(shifted_layers), shifted),
        .heads = heads, .dimension = dimension, .shifted_heads = shifted_heads, .format = format};
    for (int layer = 0; layer < layers; ++layer)
    {
        content.main.push_back(section);
        if (index) content.main.push_back(*index);
    }
    return content;
}

std::optional<PackedCPUServingRolePlans> planPackedCPUServing(
    const PhysicalMemoryBOM &mandatory, const PagedKVTierLimits &config, const ServingGeometry &geometry,
    int seats, int context, const ServingPageContent &content, CPUStoragePlacement placement, std::size_t max_frames)
{
    return planPackedCPUServingRoles({mandatory, config, geometry, seats, context, content, placement, max_frames});
}
} // namespace llaminar2
