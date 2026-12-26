/**
 * @file ServingPoolAgreement.cpp
 * @brief One pool shape for all ranks of a tensor-parallel server.
 */
#include "planning/ServingPoolAgreement.h"

#include "execution/prefix_cache/PooledPrefixStore.h"
#include "planning/PagedKVInstancePlan.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>

namespace llaminar2
{
namespace
{
/** @brief What a rank tells the others about its pool. */
struct Offer
{
    std::uint64_t planned = 0; ///< One when the rank has a plan.
    std::uint64_t frames = 0, idle_prefixes = 0, terminal_rows = 0, images = 0;
    std::uint64_t page_tokens = 0, pages_per_request = 0, seats = 0, chunk_rows = 0, disk_slots = 0; ///< Equal on all ranks, or nothing fits together.
    friend bool operator==(const Offer &, const Offer &) = default;
    ServingPoolShape shape() const { return {frames, idle_prefixes, terminal_rows, images}; }
};
static_assert(sizeof(Offer) == 10 * sizeof(std::uint64_t));

Offer offerOf(const MemoryPlan &plan)
{
    const auto &packed = plan.packedCPUServingKV();
    if (!packed || !plan.fits()) return {};
    const auto shape = packed->shape();
    return {1, shape.frames, shape.idle_prefixes, shape.terminal_rows, shape.images,
        static_cast<std::uint64_t>(packed->table_geometry.page_tokens), packed->pool_geometry.max_pages_per_request,
        packed->forward_workspaces ? packed->forward_workspaces->seats : 0,
        packed->forward_workspaces ? static_cast<std::uint64_t>(packed->forward_workspaces->max_rows) : 0,
        packed->disk ? PooledPrefixStore::slotCount(packed->disk->quota_bytes, packed->pool_geometry.page.bytes()) : 0};
}

std::vector<Offer> exchange(const IMPIContext &ranks, const Offer &own)
{
    std::vector<Offer> all(static_cast<std::size_t>(ranks.world_size()));
    ranks.allgather_bytes(&own, all.data(), sizeof(Offer));
    return all;
}
} // namespace

bool agreeWithAllRanks(const IMPIContext &ranks, bool yes)
{
    const std::uint8_t own = yes;
    std::vector<std::uint8_t> all(static_cast<std::size_t>(ranks.world_size()));
    ranks.allgather_bytes(&own, all.data(), sizeof(own));
    return std::all_of(all.begin(), all.end(), [](auto answer) { return answer != 0; });
}

MemoryPlan planServingPools(const ModelMemoryProfile &profile, std::vector<DevicePlanConfig> &devices, const IMPIContext *ranks)
{
    if (!ranks || ranks->world_size() == 1 || devices.size() != 1 || !devices.front().packed_cpu_serving_request)
        return MemoryPlanner::plan(profile, devices);

    std::optional<MemoryPlan> plan;
    std::exception_ptr refusal;
    // A rank without a plan still answers, so the others do not wait for it.
    const auto offers = [&] {
        try
        {
            plan = MemoryPlanner::plan(profile, devices);
        }
        catch (...)
        {
            plan.reset();
            refusal = std::current_exception();
        }
        auto all = exchange(*ranks, plan ? offerOf(*plan) : Offer{});
        if (refusal) std::rethrow_exception(refusal);
        if (!plan->fits()) return std::vector<Offer>{}; // The caller reports what is missing.
        if (std::any_of(all.begin(), all.end(), [](const Offer &offer) { return !offer.planned; }))
            throw std::runtime_error("another rank cannot hold its part of the KV pool");
        return all;
    };
    const auto first = offers();
    if (first.empty()) return std::move(*plan);
    auto shape = first.front().shape();
    for (const auto &offer : first) shape = ServingPoolShape::smallest(shape, offer.shape());
    if (std::all_of(first.begin(), first.end(), [&](const Offer &offer) { return offer == first.front(); }))
        return std::move(*plan);
    devices.front().packed_cpu_serving_request->agreed = shape;
    const auto second = offers();
    if (second.empty()) return std::move(*plan);
    if (std::any_of(second.begin(), second.end(), [&](const Offer &offer) { return offer != second.front(); }))
        throw std::runtime_error("the ranks of this server cannot agree on one shape for their KV pools");
    return std::move(*plan);
}
} // namespace llaminar2
