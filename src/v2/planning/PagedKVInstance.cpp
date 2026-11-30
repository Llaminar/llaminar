/**
 * @file PagedKVInstance.cpp
 * @brief One-admitted-instance construction and retirement implementation.
 */
#include "PagedKVInstance.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include <limits>
#include <new>
#include <utility>

namespace llaminar2
{
PagedKVInstance::PagedKVInstance(std::shared_ptr<PhysicalMemoryAuthority> authority,
    std::shared_ptr<PhysicalPagePool> pool,
    std::shared_ptr<CPUFP32PagedKVTable> table,
    std::unique_ptr<PagedKVArchiveStore> disk_store,
    PagedKVInstancePlan plan)
    : authority_(std::move(authority)), pool_(std::move(pool)),
      table_(std::move(table)), disk_store_(std::move(disk_store)),
      plan_(std::move(plan)) {}

std::optional<PagedKVInstance> PagedKVInstance::create(
    std::shared_ptr<PhysicalMemoryAuthority> authority,
    const PagedKVInstancePlan &plan, DeviceId device,
    CPUStoragePlacement placement, std::string *refusal)
{
    if (refusal) refusal->clear();
    if (!authority) throw std::invalid_argument("Paged KV instance requires its original PMA authority");
    if (!device.is_cpu()) throw std::invalid_argument("Paged KV instance requires a CPU device");
    // Complete plan validity first, before any construction, so a bad plan
    // never leaves a pool without its table (or vice versa).
    plan.pool_geometry.validate();
    plan.table_geometry.validate();
    if (plan.disk_route && plan.table_geometry.format != KVStorageFormat::FP32)
        throw std::invalid_argument("Packed CPU Q16_1 KV cannot materialize an FP32 archive route");
    // The plan's complete BOM must be EXACTLY what the factories charge;
    // a mismatched plan (stale/zero/hand-edited bytes) is never admitted.
    const auto exact_pool = PhysicalPagePool::physicalBytes(plan.pool_geometry, device, placement);
    const auto exact_table = CPUFP32PagedKVTable::physicalBytes(plan.table_geometry, device, placement);
    std::size_t exact_forward = 0;
    if (plan.forward_workspaces)
    {
        plan.forward_workspaces->validate(plan.pool_geometry, plan.table_geometry, device);
        exact_forward = plan.forward_workspaces->physicalBytes(plan.table_geometry.page_tokens, device, placement);
    }
    if (exact_table > std::numeric_limits<std::size_t>::max() - exact_pool ||
        exact_forward > std::numeric_limits<std::size_t>::max() - exact_pool - exact_table)
        throw std::overflow_error("Paged KV instance exact BOM overflows");
    if (plan.total_bytes != exact_pool + exact_table + exact_forward)
        throw std::invalid_argument("Paged KV instance plan BOM disagrees with its exact factories");
    // Same-authority admission: the pool and the table are bought from ONE
    // PMA instance; the plan's BOM is the total physical charge expected.
    auto pool = authority->createCPUPagePool(device, plan.pool_geometry, placement);
    std::shared_ptr<CPUFP32PagedKVTable> table;
    try
    {
        table = CPUFP32PagedKVTable::create(authority, device, plan.table_geometry, placement);
    }
    catch (...)
    {
        pool.reset(); // Retire the pool sub-authority first; no partial instance.
        throw;
    }
    // A partially materialized instance is the scope guard for every
    // constructed seat, table and pool. The shared handles keep the original
    // authorities stable through publication and moves of the instance.
    PagedKVInstance instance(std::move(authority), std::move(pool), std::move(table), nullptr, plan);
    instance.createForwardSeats(device, placement);
    // The composed disk store is opened as part of THIS instance (one
    // validated route, one quota, one retirement unit); a store that cannot
    // open its validated route refuses the WHOLE instance — no pool/table
    // partial survives and no disk store outlives a refused admission.
    if (plan.disk_route.has_value())
    {
        try
        {
            instance.disk_store_ = std::make_unique<PagedKVArchiveStore>(*plan.disk_route);
        }
        catch (const std::exception &e)
        {
            if (refusal)
                *refusal = std::string("composed disk route refused: ") + e.what();
            return std::nullopt;
        }
    }
    return instance;
}

void PagedKVInstance::createForwardSeats(DeviceId device, CPUStoragePlacement placement)
{
    if (!plan_.forward_workspaces) return;
    const auto &workspace = *plan_.forward_workspaces;
    forward_seat_storage_ = CPUStorageRoot<std::byte>(workspace.seats * sizeof(PooledKVBlockForward),
        PhysicalMemoryOwner::KVCache, device, placement, CPUStorageInitialization::Uninitialized)
        .allocate(authority_);
    const auto suffix = workspace.maxSuffixBlocks(plan_.table_geometry.page_tokens);
    for (; constructed_forward_seats_ < workspace.seats; ++constructed_forward_seats_)
        ::new (static_cast<void *>(forwardSeatStorage(constructed_forward_seats_))) PooledKVBlockForward(
            *pool_, *table_, device, placement, suffix, static_cast<int>(constructed_forward_seats_),
            workspace.heads, workspace.dimension);
}

std::byte *PagedKVInstance::forwardSeatStorage(std::size_t seat) noexcept
{
    return forward_seat_storage_.data() + seat * sizeof(PooledKVBlockForward);
}

PooledKVBlockForward &PagedKVInstance::forwardSeat(std::size_t seat)
{
    if (seat >= constructed_forward_seats_)
        throw std::out_of_range("Paged KV forward seat is outside the admitted workspace");
    return *std::launder(reinterpret_cast<PooledKVBlockForward *>(forwardSeatStorage(seat)));
}

PagedKVInstance::~PagedKVInstance() { retire(); }
PagedKVInstance::PagedKVInstance(PagedKVInstance &&other) noexcept
    : authority_(std::move(other.authority_)), pool_(std::move(other.pool_)),
      table_(std::move(other.table_)), disk_store_(std::move(other.disk_store_)),
      plan_(std::move(other.plan_)), forward_seat_storage_(std::move(other.forward_seat_storage_)),
      constructed_forward_seats_(std::exchange(other.constructed_forward_seats_, 0)) {}
PagedKVInstance &PagedKVInstance::operator=(PagedKVInstance &&other) noexcept
{
    if (this != &other)
    {
        retire();
        authority_ = std::move(other.authority_);
        pool_ = std::move(other.pool_);
        table_ = std::move(other.table_);
        disk_store_ = std::move(other.disk_store_);
        plan_ = std::move(other.plan_);
        forward_seat_storage_ = std::move(other.forward_seat_storage_);
        constructed_forward_seats_ = std::exchange(other.constructed_forward_seats_, 0);
    }
    return *this;
}
void PagedKVInstance::retire() noexcept
{
    while (constructed_forward_seats_)
    {
        const auto seat = constructed_forward_seats_ - 1;
        std::destroy_at(&forwardSeat(seat));
        --constructed_forward_seats_;
    }
    forward_seat_storage_ = {};
    // Disk store next: it outlives nothing it does not own, and the instance
    // is the single retirement unit for the composed route. R55 (finding 5):
    // teardown retires EVERY admitted extent (file + quota) — a clean exit
    // leaves no ledger-less physical usage; failures stay admitted (the
    // ledger dies with the store but never silently drops owned bytes).
    if (disk_store_) (void)disk_store_->retireAll();
    disk_store_.reset();
    if (table_) { table_.reset(); } // Table roots release their original frame references.
    if (pool_) { pool_.reset(); }
    authority_.reset();
}
} // namespace llaminar2
