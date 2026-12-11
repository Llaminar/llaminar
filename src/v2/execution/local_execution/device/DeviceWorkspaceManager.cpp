/**
 * @file DeviceWorkspaceManager.cpp
 * @brief Stable named workspaces with canonical physical-allocation ownership.
 *
 * Names and serial-family layouts belong to the manager. Each backend block
 * and its original PMA claim belong to one shared physical owner, retained by
 * any captured buffer leases. Dropping names cannot free captured bytes, and
 * a live retained region prevents whole-block semantic reuse. No live state
 * is copied to another mailbox and no allocation enters graph replay.
 *
 * @author David Sanftenberg
 * @date January 2026
 * A complete transient CPU grouped-MoE declaration is carried beside named
 * slab regions. Its owned roots share this allocator lifetime and sole PMA
 * issuer; the serial-family envelope freezes before any consumer is bound.
 */

#include "DeviceWorkspaceManager.h"
#include "memory/CPUGroupedMoEStorageBacking.h"
#include <optional>
#include <cstring>
#include "../../../backends/BackendManager.h"
#include "../../../backends/IBackend.h"
#include "../../../utils/Logger.h"
#include "../../../utils/PerfStatsCollector.h"
#include "../../../utils/VramBillOfMaterials.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace llaminar2
{
    size_t SerialWorkspaceFamilyPlan::totalPhysicalBytes() const
    {
        WorkspaceRequirements typed;
        typed.cpu_grouped_moe_storage = cpu_grouped_moe_storage;
        typed.cpu_router_q8_storage = cpu_router_q8_storage;
        const auto extra = typed.cpu_grouped_bytes();
        if(extra>std::numeric_limits<size_t>::max()-total_bytes)throw std::overflow_error("Workspace family root sum overflows");
        return total_bytes+extra;
    }
    size_t DeviceWorkspaceManager::used() const
    {return used_bytes_+typedCPUPhysicalBytes();}
    size_t DeviceWorkspaceManager::retainedBackingBytes() const
    {return block_size_+typedCPUPhysicalBytes();}
    size_t DeviceWorkspaceManager::allocatedPhysicalBytes() const
    {
        size_t total=block_size_;
        for(const auto &extension:extension_blocks_)total+=extension.size;
        return total+typedCPUPhysicalBytes();
    }

    size_t DeviceWorkspaceManager::typedCPUPhysicalBytes() const
    {
        return cpu_grouped_moe_storage_ ? cpu_grouped_moe_storage_->physicalBytes()
            : (cpu_router_q8_storage_ ? cpu_router_q8_storage_->allocationBytes() : 0);
    }

    std::shared_ptr<AlignedVector<Q8_1Block>> DeviceWorkspaceManager::cpuRouterQ8Storage() const noexcept
    {
        return cpu_grouped_moe_storage_ ? cpu_grouped_moe_storage_->kernel_router_q8 : cpu_router_q8_storage_;
    }

    namespace detail
    {
        /** @brief Sole physical owner of a workspace block and its accounting claim. */
        struct WorkspaceAllocation final
        {
            /** @brief Adopt the existing claim before allocating the backend block.
             * A failed native allocation leaves a null owner whose destruction
             * rolls back the claim. No second live ledger is maintained here. */
            WorkspaceAllocation(DeviceId device, IBackend *backend, size_t bytes,
                size_t buffer_count, PhysicalMemoryAllocationLease claim,
                bool peer_coherent = false)
                : claim(std::move(claim)), device(device), backend(backend),
                  bytes(bytes), buffer_count(buffer_count),
                  base(peer_coherent
                           ? backend->allocatePeerCoherent(bytes, device.is_cpu() ? 0 : device.ordinal)
                           : backend->allocate(bytes, device.is_cpu() ? 0 : device.ordinal)) {}
            WorkspaceAllocation(const WorkspaceAllocation &) = delete;
            WorkspaceAllocation &operator=(const WorkspaceAllocation &) = delete;

            /** @brief Free actual bytes before returning their canonical capacity.
             * The graph owner joins submitted work before retiring its leases;
             * this destructor adds neither a stream wait nor a synchronization. */
            ~WorkspaceAllocation()
            {
                if (!base) return;
                backend->free(base, device.is_cpu() ? 0 : device.ordinal);
                PerfStatsCollector::addCounter("memory", "workspace_release_bytes",
                    static_cast<double>(bytes), "release", device.to_string(),
                    {{"buffer_count", std::to_string(buffer_count)},
                     {"bytes", std::to_string(bytes)}});
                // claim is the last field retired, after the physical free.
            }
            PhysicalMemoryAllocationLease claim;
            const DeviceId device;
            IBackend *const backend;
            const size_t bytes;
            const size_t buffer_count;
            void *const base;
        };
    }

    WorkspaceBufferLease::WorkspaceBufferLease(
        std::shared_ptr<detail::WorkspaceAllocation> allocation, size_t offset, size_t bytes)
        : allocation_(std::move(allocation)), offset_(offset), bytes_(bytes) {}
    WorkspaceBufferLease::~WorkspaceBufferLease() = default;
    DeviceId WorkspaceBufferLease::device() const noexcept { return allocation_->device; }
    IBackend *WorkspaceBufferLease::backend() const noexcept { return allocation_->backend; }
    bool WorkspaceBufferLease::contains(size_t offset, size_t bytes) const noexcept
    { return bytes > 0 && offset <= bytes_ && bytes <= bytes_ - offset; }
    void *WorkspaceBufferLease::data(size_t offset) const
    {
        if (offset > bytes_) throw std::out_of_range("Workspace lease offset exceeds its named region");
        return static_cast<unsigned char *>(allocation_->base) + offset_ + offset;
    }

    namespace
    {
        std::atomic<uint64_t> g_next_workspace_manager_id{1};

        size_t mixPublicationHash(size_t seed, std::uint64_t word) noexcept
        {
            const size_t value = std::hash<std::uint64_t>{}(word);
            return seed ^ (value + size_t{0x9e3779b9U} +
                           (seed << 6U) + (seed >> 2U));
        }

        constexpr size_t kMaximumAliasComponentMembers = 12; ///< Exact clique solver bound.

        /** @return Exact maximum weight of a simultaneous clique over the given members. */
        size_t maximumSimultaneousCliqueWeight(
            const std::vector<WorkspaceDescriptor> &descriptors,
            const std::vector<size_t> &members)
        {
            if (members.size() > kMaximumAliasComponentMembers)
                throw std::invalid_argument(
                    "Workspace alias component exceeds the exact clique solver limit");
            const size_t count = members.size();
            const auto simultaneous = [&](size_t lhs, size_t rhs) {
                return descriptors[members[lhs]].simultaneousWith(descriptors[members[rhs]].name) ||
                       descriptors[members[rhs]].simultaneousWith(descriptors[members[lhs]].name);
            };
            size_t best = 0;
            for (size_t mask = 1; mask < (size_t{1} << count); ++mask)
            {
                bool clique = true;
                for (size_t lhs = 0; lhs < count && clique; ++lhs)
                {
                    if (!(mask & (size_t{1} << lhs))) continue;
                    for (size_t rhs = lhs + 1; rhs < count; ++rhs)
                    {
                        if (!(mask & (size_t{1} << rhs))) continue;
                        if (!simultaneous(lhs, rhs)) { clique = false; break; }
                    }
                }
                if (!clique) continue;
                size_t weight = 0;
                for (size_t member = 0; member < count; ++member)
                {
                    if (!(mask & (size_t{1} << member))) continue;
                    const auto &descriptor = descriptors[members[member]];
                    if (descriptor.size_bytes > std::numeric_limits<size_t>::max() - weight)
                        throw std::overflow_error("Workspace alias component weight overflows");
                    weight += descriptor.size_bytes;
                }
                best = std::max(best, weight);
            }
            return best;
        }
    }

    size_t PersistentWorkspacePublicationKeyHash::operator()(
        const PersistentWorkspacePublicationKey &key) const noexcept
    {
        size_t hash = 0;
        hash = mixPublicationHash(hash, key.word0);
        hash = mixPublicationHash(hash, key.word1);
        hash = mixPublicationHash(hash, key.word2);
        hash = mixPublicationHash(hash, key.word3);
        for (const std::uint64_t word : key.identity_words)
        {
            hash = mixPublicationHash(hash, word);
        }
        return hash;
    }

    // =========================================================================
    // Construction / Destruction
    // =========================================================================

    PersistentWorkspaceSlotLease::~PersistentWorkspaceSlotLease()
    {
        auto registry = registry_.lock();
        if (!registry)
            return;

        std::lock_guard<std::mutex> lock(registry->mutex);
        auto domain_it = registry->occupied_slots.find(domain_);
        if (domain_it == registry->occupied_slots.end() ||
            slot_ >= domain_it->second.size())
        {
            return;
        }
        domain_it->second[slot_] = false;
    }

    void DeviceWorkspaceManager::setMemoryCoherence(MemoryCoherence coherence)
    {
        if (block_ != nullptr || !extension_blocks_.empty())
        {
            throw std::logic_error(
                "DeviceWorkspaceManager::setMemoryCoherence must be called before allocation");
        }
        memory_coherence_ = coherence;
    }

    DeviceWorkspaceManager::DeviceWorkspaceManager(
        DeviceId device,
        size_t budget_bytes)
        : device_(device),
          id_(g_next_workspace_manager_id.fetch_add(
              1, std::memory_order_relaxed)),
          budget_bytes_(budget_bytes)
    {
        LOG_DEBUG("[DeviceWorkspaceManager] Created test/unbound manager for device "
                  << device_.to_string() << " id=" << id_
                  << " with budget " << budget_bytes_ << " bytes");
    }

    DeviceWorkspaceManager::DeviceWorkspaceManager(
        DeviceId device,
        size_t budget_bytes,
        std::shared_ptr<PhysicalMemoryAuthority>
            physical_memory_authority)
        : DeviceWorkspaceManager(
              device,
              budget_bytes,
              std::move(physical_memory_authority),
              PhysicalMemoryOwner::ExecutionWorkspace)
    {
    }

    DeviceWorkspaceManager::DeviceWorkspaceManager(
        DeviceId device,
        size_t budget_bytes,
        std::shared_ptr<PhysicalMemoryAuthority>
            physical_memory_authority,
        PhysicalMemoryOwner physical_memory_owner)
        : device_(device),
          id_(g_next_workspace_manager_id.fetch_add(1, std::memory_order_relaxed)),
          budget_bytes_(budget_bytes),
          physical_memory_authority_(
              std::move(physical_memory_authority)),
          physical_memory_owner_(physical_memory_owner)
    {
        if (!physical_memory_authority_ ||
            !physical_memory_authority_->contains(device_))
        {
            throw std::invalid_argument(
                "DeviceWorkspaceManager requires the canonical authority for " +
                device_.toString());
        }
        if (physical_memory_owner_ == PhysicalMemoryOwner::Count)
        {
            throw std::invalid_argument(
                "DeviceWorkspaceManager requires a concrete physical-memory owner");
        }
        LOG_DEBUG("[DeviceWorkspaceManager] Created for device " << device_.to_string()
                                                                 << " id=" << id_
                                                                 << " owner=" << toString(physical_memory_owner_)
                                                                 << " with budget " << budget_bytes_ << " bytes");
    }

    DeviceWorkspaceManager::~DeviceWorkspaceManager()
    {
        release();
    }

    PhysicalMemoryAllocationLease
    DeviceWorkspaceManager::claimPhysicalAllocation(size_t bytes)
    {
        if (!physical_memory_authority_)
            return {};
        return physical_memory_authority_->claimNewAllocation(
            device_, physical_memory_owner_, bytes);
    }

    // =========================================================================
    // Allocation
    // =========================================================================

    bool DeviceWorkspaceManager::allocate(
        const WorkspaceRequirements &requirements,
        size_t minimum_primary_block_bytes)
    {
        if (requirements.cpu_grouped_moe_storage || requirements.cpu_router_q8_storage)
        {
            if (allocated_)
                throw std::logic_error("CPU typed roots must be declared before workspace publication");
            // Validate the complete family before claiming any root, including
            // router/grouped source identity and capacity compatibility.
            const size_t named = std::max(requirements.named_bytes_with_alignment(), minimum_primary_block_bytes);
            if (requirements.addCPUGrouped(named) > budget_bytes_)
                throw std::logic_error("Complete CPU workspace exceeds admitted owner budget");
            const auto allocator = requirements.cpu_grouped_moe_storage
                ? requirements.cpu_grouped_moe_storage->batch.allocator()
                : requirements.cpu_router_q8_storage->root.allocator();
            if (device_ != allocator || physical_memory_owner_ != PhysicalMemoryOwner::ExecutionWorkspace ||
                !physical_memory_authority_)
                throw std::invalid_argument("CPU typed roots require their exact admitted workspace allocator");
            std::shared_ptr<CPUGroupedMoEStorageBacking> grouped;
            std::shared_ptr<AlignedVector<Q8_1Block>> router;
            if (requirements.cpu_grouped_moe_storage)
                grouped = std::make_shared<CPUGroupedMoEStorageBacking>(
                    *requirements.cpu_grouped_moe_storage, physical_memory_authority_);
            else
                router = std::make_shared<AlignedVector<Q8_1Block>>(
                    requirements.cpu_router_q8_storage->root.allocate(physical_memory_authority_));
            auto named_requirements = requirements;
            named_requirements.cpu_grouped_moe_storage.reset();
            named_requirements.cpu_router_q8_storage.reset();
            if (!allocate(named_requirements, minimum_primary_block_bytes))
                return false;
            cpu_grouped_moe_storage_ = std::move(grouped);
            cpu_router_q8_storage_ = std::move(router);
            cpu_router_q8_layout_ = cpu_grouped_moe_storage_ ? nullptr : requirements.cpu_router_q8_storage;
            return true;
        }
        if (allocated_)
        {
            LOG_WARN("[DeviceWorkspaceManager] Already allocated, call release() first");
            return false;
        }

        // Typed alias regions are placed by the serial-family planner only; the
        // exclusive single-participant path has no interval-conflict view and
        // must not silently under-price an alias component.
        for (const WorkspaceDescriptor &descriptor : requirements.buffers)
            if (!descriptor.alias_with.empty() || !descriptor.simultaneous_with.empty())
                throw std::logic_error(
                    "Workspace alias regions require serial-family planning: '" +
                    descriptor.name + "'");

        if (minimum_primary_block_bytes > budget_bytes_)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Required primary family capacity "
                      << minimum_primary_block_bytes << " bytes exceeds budget "
                      << budget_bytes_ << " bytes on " << device_.to_string());
            return false;
        }

        // Handle a genuinely empty allocation. A serial family may have no
        // names in its first participant while still reserving physical space
        // for a later participant, so a non-zero minimum continues below.
        if (requirements.buffers.empty() &&
            minimum_primary_block_bytes == 0)
        {
            LOG_DEBUG("[DeviceWorkspaceManager] Empty requirements, marking as allocated with no buffers");
            PerfStatsCollector::addCounter(
                "memory",
                "workspace_allocate_requests",
                1.0,
                "allocate",
                device_.to_string(),
                {{"result", "empty"},
                 {"budget_bytes", std::to_string(budget_bytes_)},
                 {"buffer_count", "0"}});
            allocated_ = true;
            return true;
        }

        // Phase 1: Calculate total size needed with alignment
        size_t total_size = 0;
        for (const auto &buf : requirements.buffers)
        {
            // Align the current offset
            total_size = alignUp(total_size, buf.alignment);
            total_size += buf.size_bytes;
        }
        total_size = std::max(total_size, minimum_primary_block_bytes);

        // Log all buffer requirements
        LOG_DEBUG("[DeviceWorkspaceManager] Workspace requirements (" << requirements.buffers.size() << " buffers):");
        for (const auto &buf : requirements.buffers)
        {
            LOG_TRACE("[DeviceWorkspaceManager]   - " << buf.name << ": " << (buf.size_bytes / (1024 * 1024)) << " MB"
                                                      << (buf.required ? " (required)" : " (optional)"));
        }
        LOG_DEBUG("[DeviceWorkspaceManager] Total size needed: " << (total_size / (1024 * 1024)) << " MB, budget: " << (budget_bytes_ / (1024 * 1024)) << " MB");

        // Check budget
        if (total_size > budget_bytes_)
        {
            // Check if any required buffers exceed budget
            for (const auto &buf : requirements.buffers)
            {
                if (buf.required && buf.size_bytes > budget_bytes_)
                {
                    LOG_ERROR("[DeviceWorkspaceManager] Required buffer '" << buf.name
                                                                           << "' (" << buf.size_bytes << " bytes) exceeds budget ("
                                                                           << budget_bytes_ << " bytes)");
                    return false;
                }
            }

            // Recalculate with only buffers that fit.
            total_size = 0;
            std::vector<const WorkspaceDescriptor *> fitting_buffers;
            for (const auto &buf : requirements.buffers)
            {
                size_t aligned_offset = alignUp(total_size, buf.alignment);
                size_t end_offset = aligned_offset + buf.size_bytes;

                if (end_offset <= budget_bytes_)
                {
                    fitting_buffers.push_back(&buf);
                    total_size = end_offset;
                }
                else if (buf.required)
                {
                    LOG_ERROR("[DeviceWorkspaceManager] Required buffer '" << buf.name
                                                                           << "' doesn't fit in remaining budget");
                    return false;
                }
                else
                {
                    LOG_DEBUG("[DeviceWorkspaceManager] Skipping optional buffer '" << buf.name
                                                                                    << "' (doesn't fit)");
                }
            }
            total_size = std::max(
                total_size,
                minimum_primary_block_bytes);

            // If nothing fits, succeed with zero allocation
            if (fitting_buffers.empty())
            {
                LOG_DEBUG("[DeviceWorkspaceManager] No buffers fit in budget, marking as allocated with no buffers");
                allocated_ = true;
                return true;
            }

            // Allocate what fits
            return allocateBuffers(fitting_buffers, total_size);
        }

        // All buffers fit - allocate them all
        std::vector<const WorkspaceDescriptor *> all_buffers;
        for (const auto &buf : requirements.buffers)
        {
            all_buffers.push_back(&buf);
        }
        return allocateBuffers(all_buffers, total_size);
    }

    SerialWorkspaceFamilyPlan DeviceWorkspaceManager::planSerialFamily(
        const std::vector<WorkspaceRequirements> &participants)
    {
        SerialWorkspaceFamilyPlan plan;

        try
        {
            for(const auto &participant:participants)
                if(participant.cpu_grouped_moe_storage)
                {
                    participant.cpu_grouped_moe_storage->validate();
                    plan.cpu_grouped_moe_storage=std::make_shared<const CPUGroupedMoEStorageLayout>(
                        plan.cpu_grouped_moe_storage?plan.cpu_grouped_moe_storage->merge(*participant.cpu_grouped_moe_storage):*participant.cpu_grouped_moe_storage);
                }
            for (const auto &participant : participants)
                if (participant.cpu_router_q8_storage)
                {
                    participant.cpu_router_q8_storage->validate();
                    plan.cpu_router_q8_storage = std::make_shared<const CPURouterQ8StorageLayout>(
                        plan.cpu_router_q8_storage
                            ? plan.cpu_router_q8_storage->merge(*participant.cpu_router_q8_storage)
                            : *participant.cpu_router_q8_storage);
                }
            (void)plan.totalPhysicalBytes();
        }
        catch(const std::exception &error){plan.error=error.what();return plan;}

        /*
         * A sorted map gives every workspace ABI name a deterministic index.
         * The canonical descriptor records the capacity that must be published
         * before capture, independent of which participant happened to be
         * discovered first.
         */
        std::map<std::string, WorkspaceDescriptor> canonical_by_name;
        for (const WorkspaceRequirements &participant : participants)
        {
            for (const WorkspaceDescriptor &descriptor : participant.buffers)
            {
                if (descriptor.name.empty())
                {
                    plan.error =
                        "Serial workspace family contains an empty buffer name";
                    return plan;
                }
                if (descriptor.alignment == 0 ||
                    (descriptor.alignment & (descriptor.alignment - 1)) != 0)
                {
                    plan.error =
                        "Serial workspace buffer '" + descriptor.name +
                        "' has non-power-of-two alignment " +
                        std::to_string(descriptor.alignment);
                    return plan;
                }

                auto [it, inserted] =
                    canonical_by_name.emplace(descriptor.name, descriptor);
                if (inserted)
                    continue;

                WorkspaceDescriptor &canonical = it->second;
                canonical.size_bytes =
                    std::max(canonical.size_bytes, descriptor.size_bytes);
                canonical.alignment =
                    std::max(canonical.alignment, descriptor.alignment);
                canonical.required =
                    canonical.required || descriptor.required;
                if (canonical.regime != descriptor.regime)
                    canonical.regime = WorkspaceExecutionRegime::Any;
                if (descriptor.content_lifetime ==
                    WorkspaceContentLifetime::SerialGraphFamily)
                {
                    canonical.content_lifetime =
                        WorkspaceContentLifetime::SerialGraphFamily;
                }
            }
        }

        if (canonical_by_name.empty())
            return plan;

        std::vector<WorkspaceDescriptor> descriptors;
        descriptors.reserve(canonical_by_name.size());
        std::unordered_map<std::string, size_t> index_by_name;
        index_by_name.reserve(canonical_by_name.size());
        for (const auto &[name, descriptor] : canonical_by_name)
        {
            index_by_name.emplace(name, descriptors.size());
            descriptors.push_back(descriptor);
        }

        /*
         * A typed simultaneity declaration is part of the workspace ABI:
         * both sides must name one another. Alias targets may be absent when
         * the family genuinely lacks the referenced plane (a different
         * architecture/policy selected only part of the region); the accounting
         * treats a missing target as a no-op edge.
         */
        for (const WorkspaceDescriptor &descriptor : descriptors)
        {
            for (const std::string &other : descriptor.simultaneous_with)
            {
                const auto found = index_by_name.find(other);
                if (found == index_by_name.end())
                {
                    plan.error =
                        "Serial workspace simultaneous target '" + other +
                        "' of '" + descriptor.name + "' is not a family member";
                    return plan;
                }
                if (!descriptors[found->second].simultaneousWith(descriptor.name))
                {
                    plan.error =
                        "Serial workspace simultaneity must be symmetric for '" +
                        descriptor.name + "'/'" + other + "'";
                    return plan;
                }
            }
        }

        /*
         * Each participant is a clique in the interval-conflict graph, but a
         * shared name may expose a larger family capacity than one participant
         * actually touches. Record directional live extents for each co-resident
         * pair: [A][B] is the largest prefix of A used by any participant that
         * also contains B. This lets a compact-only arena reuse the unused tail
         * of a large prefill buffer without lying about A's published capacity.
         *
         * A typed alias pair that is not simultaneous is treated like two
         * event-separated participants: the pair's extents are NOT recorded, so
         * the planner may share bytes between the two names (rule 15, proven
         * non-concurrency).
         *
         * A dense size matrix is intentional: production families have
         * hundreds, not millions, of names, and the representation remains
         * negligible beside model materialization.
         */
        const size_t count = descriptors.size();
        std::vector<std::vector<size_t>> coexistent_live_extents(
            count,
            std::vector<size_t>(count, size_t{0}));
        for (const WorkspaceRequirements &participant : participants)
        {
            std::unordered_map<size_t, size_t> live_extent_by_index;
            live_extent_by_index.reserve(participant.buffers.size());
            for (const WorkspaceDescriptor &descriptor : participant.buffers)
            {
                const size_t index = index_by_name.at(descriptor.name);
                live_extent_by_index[index] =
                    std::max(
                        live_extent_by_index[index],
                        descriptor.size_bytes);
            }

            std::vector<std::pair<size_t, size_t>> participant_buffers(
                live_extent_by_index.begin(),
                live_extent_by_index.end());
            for (size_t left = 0; left < participant_buffers.size(); ++left)
            {
                for (size_t right = left + 1;
                     right < participant_buffers.size();
                     ++right)
                {
                    const auto [lhs, lhs_extent] =
                        participant_buffers[left];
                    const auto [rhs, rhs_extent] =
                        participant_buffers[right];
                    const bool simultaneous =
                        descriptors[lhs].simultaneousWith(descriptors[rhs].name) ||
                        descriptors[rhs].simultaneousWith(descriptors[lhs].name);
                    if (simultaneous)
                    {
                        coexistent_live_extents[lhs][rhs] =
                            std::max(
                                coexistent_live_extents[lhs][rhs],
                                lhs_extent);
                        coexistent_live_extents[rhs][lhs] =
                            std::max(
                                coexistent_live_extents[rhs][lhs],
                                rhs_extent);
                        continue;
                    }
                    const bool aliased =
                        descriptors[lhs].mayAlias(descriptors[rhs].name) ||
                        descriptors[rhs].mayAlias(descriptors[lhs].name);
                    if (aliased)
                        continue; // Proven disjoint intervals: bytes may overlap.
                    coexistent_live_extents[lhs][rhs] =
                        std::max(
                            coexistent_live_extents[lhs][rhs],
                            lhs_extent);
                    coexistent_live_extents[rhs][lhs] =
                        std::max(
                            coexistent_live_extents[rhs][lhs],
                            rhs_extent);
                }
            }
        }

        /*
         * Participant cliques model scratch whose contents die at each event
         * boundary. Initialize-once buffers are different: their bytes remain
         * live while every other serial participant runs. Make that lifetime a
         * conflict with the maximum published extent of every other name so
         * the placement algorithm cannot reuse the interval merely because a
         * particular graph omits the persistent consumer.
         */
        for (size_t persistent = 0; persistent < count; ++persistent)
        {
            if (descriptors[persistent].content_lifetime !=
                WorkspaceContentLifetime::SerialGraphFamily)
            {
                continue;
            }
            for (size_t other = 0; other < count; ++other)
            {
                if (other == persistent)
                    continue;
                coexistent_live_extents[persistent][other] = std::max(
                    coexistent_live_extents[persistent][other],
                    descriptors[persistent].size_bytes);
                coexistent_live_extents[other][persistent] = std::max(
                    coexistent_live_extents[other][persistent],
                    descriptors[other].size_bytes);
            }
        }

        std::vector<size_t> placement_order(count);
        for (size_t index = 0; index < count; ++index)
            placement_order[index] = index;
        std::sort(
            placement_order.begin(),
            placement_order.end(),
            [&](size_t lhs, size_t rhs)
            {
                if (descriptors[lhs].size_bytes !=
                    descriptors[rhs].size_bytes)
                {
                    return descriptors[lhs].size_bytes >
                           descriptors[rhs].size_bytes;
                }
                if (descriptors[lhs].alignment !=
                    descriptors[rhs].alignment)
                {
                    return descriptors[lhs].alignment >
                           descriptors[rhs].alignment;
                }
                return descriptors[lhs].name < descriptors[rhs].name;
            });

        struct ConflictInterval
        {
            size_t begin = 0;
            size_t end = 0;
            size_t current_live_extent = 0;
        };
        std::vector<size_t> offsets(count, 0);
        std::vector<uint8_t> placed(count, uint8_t{0});

        for (const size_t index : placement_order)
        {
            const WorkspaceDescriptor &descriptor = descriptors[index];
            std::vector<ConflictInterval> forbidden;
            forbidden.reserve(count);
            for (size_t other = 0; other < count; ++other)
            {
                const size_t current_live_extent =
                    coexistent_live_extents[index][other];
                const size_t other_live_extent =
                    coexistent_live_extents[other][index];
                if (!placed[other] ||
                    current_live_extent == 0 ||
                    other_live_extent == 0)
                {
                    continue;
                }
                if (other_live_extent >
                    std::numeric_limits<size_t>::max() - offsets[other])
                {
                    plan.error =
                        "Serial workspace interval overflow for '" +
                        descriptors[other].name + "'";
                    return plan;
                }
                forbidden.push_back(ConflictInterval{
                    .begin = offsets[other],
                    .end = offsets[other] + other_live_extent,
                    .current_live_extent = current_live_extent,
                });
            }
            std::sort(
                forbidden.begin(),
                forbidden.end(),
                [](const ConflictInterval &lhs,
                   const ConflictInterval &rhs)
                {
                    if (lhs.begin != rhs.begin)
                        return lhs.begin < rhs.begin;
                    return lhs.end < rhs.end;
                });

            size_t candidate = 0;
            for (const ConflictInterval &interval : forbidden)
            {
                candidate = alignUp(candidate, descriptor.alignment);
                if (candidate <= interval.begin &&
                    interval.current_live_extent <=
                        interval.begin - candidate)
                {
                    continue;
                }
                if (interval.end > candidate)
                    candidate = interval.end;
            }
            candidate = alignUp(candidate, descriptor.alignment);
            if (descriptor.size_bytes >
                std::numeric_limits<size_t>::max() - candidate)
            {
                plan.error =
                    "Serial workspace placement overflow for '" +
                    descriptor.name + "'";
                return plan;
            }

            offsets[index] = candidate;
            placed[index] = uint8_t{1};
            plan.total_bytes = std::max(
                plan.total_bytes,
                candidate + descriptor.size_bytes);
        }

        plan.placements.reserve(count);
        for (size_t index = 0; index < count; ++index)
        {
            plan.placements.push_back(SerialWorkspaceBufferPlacement{
                .descriptor = descriptors[index],
                .offset = offsets[index],
            });
        }

        /*
         * Keep a final independent validation close to the planner. A future
         * heuristic change must fail here instead of publishing overlapping
         * addresses to a captured graph.
         */
        for (size_t lhs = 0; lhs < count; ++lhs)
        {
            for (size_t rhs = lhs + 1; rhs < count; ++rhs)
            {
                const size_t lhs_live_extent =
                    coexistent_live_extents[lhs][rhs];
                const size_t rhs_live_extent =
                    coexistent_live_extents[rhs][lhs];
                if (lhs_live_extent == 0 || rhs_live_extent == 0)
                    continue;
                const size_t lhs_end =
                    offsets[lhs] + lhs_live_extent;
                const size_t rhs_end =
                    offsets[rhs] + rhs_live_extent;
                if (offsets[lhs] < rhs_end && offsets[rhs] < lhs_end)
                {
                    plan.error =
                        "Serial workspace planner overlapped co-resident names '" +
                        descriptors[lhs].name + "' and '" +
                        descriptors[rhs].name + "'";
                    plan.placements.clear();
                    plan.total_bytes = 0;
                    return plan;
                }
            }
        }

        /*
         * Alias components are admitted at their exact maximum-clique capacity.
         * Verify the greedy placement never spilled a component past that
         * bound; a violation is a declaration or heuristic defect.
         */
        {
            std::vector<size_t> alias_parent(count);
            std::iota(alias_parent.begin(), alias_parent.end(), size_t{0});
            const auto alias_find = [&](size_t x) {
                while (alias_parent[x] != x)
                {
                    alias_parent[x] = alias_parent[alias_parent[x]];
                    x = alias_parent[x];
                }
                return x;
            };
            for (size_t lhs = 0; lhs < count; ++lhs)
                for (size_t rhs = lhs + 1; rhs < count; ++rhs)
                    if (descriptors[lhs].mayAlias(descriptors[rhs].name) ||
                        descriptors[rhs].mayAlias(descriptors[lhs].name))
                    {
                        const size_t a = alias_find(lhs), b = alias_find(rhs);
                        if (a != b) alias_parent[std::max(a, b)] = std::min(a, b);
                    }
            std::unordered_map<size_t, std::vector<size_t>> alias_components;
            for (size_t member = 0; member < count; ++member)
                alias_components[alias_find(member)].push_back(member);
            for (const auto &[root, members] : alias_components)
            {
                const size_t capacity = maximumSimultaneousCliqueWeight(descriptors, members);
                size_t begin = std::numeric_limits<size_t>::max(), end = 0;
                for (const size_t member : members)
                {
                    begin = std::min(begin, offsets[member]);
                    end = std::max(end, offsets[member] + descriptors[member].size_bytes);
                }
                if (begin != std::numeric_limits<size_t>::max() && end - begin > capacity)
                {
                    plan.error =
                        "Serial workspace alias component for '" +
                        descriptors[root].name + "' exceeds its admitted capacity";
                    plan.placements.clear();
                    plan.total_bytes = 0;
                    return plan;
                }
            }
        }

        return plan;
    }

    bool DeviceWorkspaceManager::allocateSerialFamily(
        const SerialWorkspaceFamilyPlan &plan)
    {
        if (plan.cpu_grouped_moe_storage || plan.cpu_router_q8_storage)
        {
            if (allocated_)
                throw std::logic_error("CPU serial envelope was already published");
            if (!plan.valid())
                return false;
            if (plan.totalPhysicalBytes() > budget_bytes_)
                throw std::logic_error("Complete CPU serial workspace exceeds admitted owner budget");
            const auto allocator = plan.cpu_grouped_moe_storage
                ? plan.cpu_grouped_moe_storage->batch.allocator()
                : plan.cpu_router_q8_storage->root.allocator();
            if (device_ != allocator || physical_memory_owner_ != PhysicalMemoryOwner::ExecutionWorkspace ||
                !physical_memory_authority_)
                throw std::invalid_argument("CPU serial roots require their admitted workspace allocator");
            std::shared_ptr<CPUGroupedMoEStorageBacking> grouped;
            std::shared_ptr<AlignedVector<Q8_1Block>> router;
            if (plan.cpu_grouped_moe_storage)
                grouped = std::make_shared<CPUGroupedMoEStorageBacking>(
                    *plan.cpu_grouped_moe_storage, physical_memory_authority_);
            else
                router = std::make_shared<AlignedVector<Q8_1Block>>(
                    plan.cpu_router_q8_storage->root.allocate(physical_memory_authority_));
            auto named_plan = plan;
            named_plan.cpu_grouped_moe_storage.reset();
            named_plan.cpu_router_q8_storage.reset();
            if (!allocateSerialFamily(named_plan))
                return false;
            cpu_grouped_moe_storage_ = std::move(grouped);
            cpu_router_q8_storage_ = std::move(router);
            cpu_router_q8_layout_ = cpu_grouped_moe_storage_ ? nullptr : plan.cpu_router_q8_storage;
            return true;
        }
        if (allocated_)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Cannot allocate a serial family after workspace publication on "
                      << device_.to_string());
            return false;
        }
        if (!plan.valid())
        {
            LOG_ERROR("[DeviceWorkspaceManager] Refusing invalid serial workspace family plan on "
                      << device_.to_string() << ": " << plan.error);
            return false;
        }
        if (plan.total_bytes > budget_bytes_)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Serial workspace family requires "
                      << plan.total_bytes << " bytes but budget is "
                      << budget_bytes_ << " bytes on " << device_.to_string());
            /*
             * A family-sized budget miss is a declaration defect, not a
             * recoverable allocation failure. Attribute the largest canonical
             * names while the complete plan is still available so operators
             * can identify an accidental M/K multiplier or lifetime-policy
             * error without enabling millions of per-stage DEBUG messages.
             */
            std::vector<const SerialWorkspaceBufferPlacement *>
                largest_placements;
            largest_placements.reserve(plan.placements.size());
            for (const auto &placement : plan.placements)
                largest_placements.push_back(&placement);
            std::sort(
                largest_placements.begin(),
                largest_placements.end(),
                [](const SerialWorkspaceBufferPlacement *lhs,
                   const SerialWorkspaceBufferPlacement *rhs)
                {
                    if (lhs->descriptor.size_bytes !=
                        rhs->descriptor.size_bytes)
                    {
                        return lhs->descriptor.size_bytes >
                               rhs->descriptor.size_bytes;
                    }
                    return lhs->descriptor.name <
                           rhs->descriptor.name;
                });
            constexpr size_t kMaximumDiagnosticPlacements = 12;
            const size_t diagnostic_count = std::min(
                kMaximumDiagnosticPlacements,
                largest_placements.size());
            for (size_t index = 0;
                 index < diagnostic_count;
                 ++index)
            {
                const auto &placement =
                    *largest_placements[index];
                LOG_ERROR("[DeviceWorkspaceManager] Oversized serial-family contributor rank="
                          << index
                          << " name="
                          << placement.descriptor.name
                          << " bytes="
                          << placement.descriptor.size_bytes
                          << " offset="
                          << placement.offset
                          << " regime="
                          << static_cast<int>(
                                 placement.descriptor.regime)
                          << " required="
                          << placement.descriptor.required);
            }
            return false;
        }
        if (plan.placements.empty())
        {
            if (plan.total_bytes != 0)
            {
                LOG_ERROR("[DeviceWorkspaceManager] Empty serial workspace family has non-zero physical size on "
                          << device_.to_string());
                return false;
            }
            allocated_ = true;
            return true;
        }

        return allocatePlacedBuffers(plan.placements, plan.total_bytes);
    }

    bool DeviceWorkspaceManager::sealPrimaryBlockForReuse(
        std::string *error) noexcept
    {
        if (error)
            error->clear();

        try
        {
            if(cpu_grouped_moe_storage_ && cpu_grouped_moe_storage_->physicalBytes()!=cpu_grouped_moe_storage_->layout().physicalBytes())
            {
                if(error)*error="CPU grouped-MoE backing was retired before reusable sealing";
                return false;
            }
            if(cpu_grouped_moe_storage_ && (cpu_grouped_moe_storage_.use_count()!=1 || cpu_grouped_moe_storage_->hasExternalOwners()))
            {
                if(error)*error="CPU grouped-MoE workspace still has retained backing consumers";
                return false;
            }
            if (cpu_router_q8_storage_ &&
                (cpu_router_q8_storage_.use_count() != 1 || !cpu_router_q8_layout_ ||
                 cpu_router_q8_storage_->allocationBytes() != cpu_router_q8_layout_->physicalBytes()))
            {
                if (error) *error = "CPU router workspace still has retained consumers or retired backing";
                return false;
            }
            // A consumer retaining even one word still owns its captured
            // meaning. Reject before clearing names/publications, so failure
            // leaves the current graph family completely unchanged.
            if (primary_allocation_ && primary_allocation_.use_count() != 1)
            {
                if (error) *error = "workspace primary block still has retained buffer leases";
                return false;
            }
            if (!extension_blocks_.empty())
            {
                if (error)
                {
                    *error =
                        "workspace owns append-only extension blocks that cannot form one reusable serial-family allocation";
                }
                return false;
            }

            /*
             * Publication objects can own backend events and immutable device
             * metadata. The graph topology has already been retired by the
             * caller, so replacing this registry closes the final host owner
             * before the same bytes receive a new semantic layout.
             */
            persistent_slot_registry_ =
                std::make_shared<detail::PersistentWorkspaceSlotRegistry>();
            buffers_.clear();
            used_bytes_ = 0;

            if ((!block_ || block_size_ == 0) && !cpu_grouped_moe_storage_ && !cpu_router_q8_storage_)
            {
                allocated_ = false;
                reusable_primary_block_ = false;
                return true;
            }

            allocated_ = true;
            reusable_primary_block_ = true;
            PerfStatsCollector::addCounter(
                "memory",
                "workspace_primary_block_reuse_seals",
                1.0,
                "model_teardown",
                device_.to_string(),
                {{"bytes", std::to_string(block_size_)},
                 {"manager_id", std::to_string(id_)}});
            return true;
        }
        catch (const std::exception &exception)
        {
            if (error)
                *error = exception.what();
        }
        catch (...)
        {
            if (error)
                *error = "workspace reuse sealing raised a non-standard exception";
        }
        return false;
    }

    bool DeviceWorkspaceManager::reusePrimaryBlockForSerialFamily(
        const SerialWorkspaceFamilyPlan &plan)
    {
        requireCPUGroupedMoEStorage(plan.cpu_grouped_moe_storage);
        requireCPURouterQ8Storage(plan.cpu_router_q8_storage);
        if (!reusable_primary_block_ || !allocated_ ||
            (plan.total_bytes>0 && (!block_ || block_size_==0)))
        {
            LOG_ERROR(
                "[DeviceWorkspaceManager] Serial-family reuse requires one sealed primary block on "
                << device_.to_string());
            return false;
        }
        if (!plan.valid())
        {
            LOG_ERROR(
                "[DeviceWorkspaceManager] Refusing invalid reused serial workspace family on "
                << device_.to_string() << ": " << plan.error);
            return false;
        }
        if (plan.total_bytes > block_size_)
        {
            LOG_ERROR(
                "[DeviceWorkspaceManager] Reused serial workspace family requires "
                << plan.total_bytes << " bytes but retained block owns "
                << block_size_ << " bytes on " << device_.to_string());
            return false;
        }

        std::unordered_map<std::string, BufferInfo> republished;
        republished.reserve(plan.placements.size());
        for (const auto &placement : plan.placements)
        {
            const WorkspaceDescriptor &descriptor = placement.descriptor;
            if (descriptor.name.empty() || descriptor.alignment == 0 ||
                (descriptor.alignment & (descriptor.alignment - 1)) != 0 ||
                placement.offset > plan.total_bytes ||
                descriptor.size_bytes > plan.total_bytes - placement.offset)
            {
                LOG_ERROR(
                    "[DeviceWorkspaceManager] Invalid placement while republishing reused workspace name='"
                    << descriptor.name << "' on " << device_.to_string());
                return false;
            }
            void *const pointer =
                static_cast<char *>(block_) + placement.offset;
            if (!device_.is_cpu() &&
                (reinterpret_cast<std::uintptr_t>(pointer) &
                 (descriptor.alignment - 1)) != 0)
            {
                LOG_ERROR(
                    "[DeviceWorkspaceManager] Reused workspace placement is misaligned for '"
                    << descriptor.name << "' on " << device_.to_string());
                return false;
            }
            const auto [_, inserted] = republished.emplace(
                descriptor.name,
                BufferInfo{
                    .base = block_,
                    .offset = placement.offset,
                    .size = descriptor.size_bytes,
                });
            if (!inserted)
            {
                LOG_ERROR(
                    "[DeviceWorkspaceManager] Reused serial family publishes duplicate name '"
                    << descriptor.name << "' on " << device_.to_string());
                return false;
            }
        }

        buffers_ = std::move(republished);
        used_bytes_ = plan.total_bytes;
        reusable_primary_block_ = false;
        PerfStatsCollector::addCounter(
            "memory",
            "workspace_primary_block_reuses",
            1.0,
            "graph_setup",
            device_.to_string(),
            {{"retained_bytes", std::to_string(block_size_)},
             {"planned_bytes", std::to_string(plan.total_bytes)},
             {"buffer_count", std::to_string(plan.placements.size())},
             {"manager_id", std::to_string(id_)}});
        return true;
    }

    bool DeviceWorkspaceManager::extend(
        const WorkspaceRequirements &requirements)
    {
        requireCPUGroupedMoEStorage(requirements.cpu_grouped_moe_storage);
        requireCPURouterQ8Storage(requirements.cpu_router_q8_storage);
        if (!allocated_)
        {
            LOG_ERROR("[DeviceWorkspaceManager] extend called before initial allocation on "
                      << device_.to_string());
            return false;
        }

        std::vector<const WorkspaceDescriptor *> additions;
        additions.reserve(requirements.buffers.size());
        for (const auto &buffer : requirements.buffers)
        {
            const auto existing = buffers_.find(buffer.name);
            if (existing == buffers_.end() ||
                existing->second.size < buffer.size_bytes)
            {
                additions.push_back(&buffer);
            }
        }
        if (additions.empty())
            return true;

        size_t extension_size = 0;
        std::vector<const WorkspaceDescriptor *> fitting;
        fitting.reserve(additions.size());
        for (const WorkspaceDescriptor *buffer : additions)
        {
            const size_t aligned_offset =
                alignUp(extension_size, buffer->alignment);
            const bool fits =
                aligned_offset <= budget_bytes_ &&
                buffer->size_bytes <= budget_bytes_ - aligned_offset &&
                used() <= budget_bytes_ -
                                   (aligned_offset + buffer->size_bytes);
            if (!fits)
            {
                if (buffer->required)
                {
                    LOG_ERROR("[DeviceWorkspaceManager] Append-only workspace extension for required buffer '"
                              << buffer->name << "' (" << buffer->size_bytes
                              << " bytes) exceeds remaining budget "
                              << remaining() << " on " << device_.to_string());
                    return false;
                }
                LOG_TRACE("[DeviceWorkspaceManager] Skipping optional append-only buffer '"
                          << buffer->name << "' because it exceeds remaining budget");
                continue;
            }

            fitting.push_back(buffer);
            extension_size = aligned_offset + buffer->size_bytes;
        }

        if (fitting.empty())
            return true;

        /*
         * Keep descriptor-level evidence for every late graph-family request.
         * A late extension is a lifetime-planning signal: if its producer graph
         * is serialized with an already-resident graph, these names may be
         * candidates for one preplanned largest-participant slot. Recording
         * both the previous and requested capacities makes that analysis
         * possible without a TRACE-sized execution log.
         */
        for (const WorkspaceDescriptor *buffer : fitting)
        {
            const auto existing = buffers_.find(buffer->name);
            const size_t previous_bytes =
                existing == buffers_.end() ? 0 : existing->second.size;
            logVramBomLine(
                "workspace_extension_buffer",
                "device=" + device_.to_string() +
                    " manager_id=" + std::to_string(id_) +
                    " name=" + buffer->name +
                    " previous_bytes=" + std::to_string(previous_bytes) +
                    " requested_bytes=" +
                    std::to_string(buffer->size_bytes) +
                    " required=" +
                    (buffer->required ? "true" : "false"));
        }
        return allocateExtensionBuffers(fitting, extension_size);
    }

    bool DeviceWorkspaceManager::bindSerialParticipant(
        const WorkspaceRequirements &requirements)
    {
        requireCPUGroupedMoEStorage(requirements.cpu_grouped_moe_storage);
        requireCPURouterQ8Storage(requirements.cpu_router_q8_storage);
        if(allocated_ && requirements.buffers.empty())return true;
        if (!allocated_ || !block_ || block_size_ == 0)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Cannot bind a serial participant before the primary workspace allocation on "
                      << device_.to_string());
            return false;
        }

        struct Interval
        {
            size_t begin = 0;
            size_t end = 0;
            std::string name;
        };
        struct PendingAlias
        {
            const WorkspaceDescriptor *descriptor = nullptr;
            size_t offset = 0;
        };

        std::vector<Interval> occupied;
        std::vector<const WorkspaceDescriptor *> missing;
        occupied.reserve(requirements.buffers.size());
        missing.reserve(requirements.buffers.size());

        // Typed launch-scratch alias region: overlapping published intervals are
        // legal only for a declared non-simultaneous alias pair (same rule as
        // planSerialFamily). Any other overlap remains a declaration defect.
        std::unordered_map<std::string, const WorkspaceDescriptor *>
            descriptors_by_name;
        for (const WorkspaceDescriptor &descriptor : requirements.buffers)
            descriptors_by_name.emplace(descriptor.name, &descriptor);
        const auto mayOverlap = [&](const std::string &lhs, const std::string &rhs) {
            const auto lhs_it = descriptors_by_name.find(lhs);
            const auto rhs_it = descriptors_by_name.find(rhs);
            if (lhs_it == descriptors_by_name.end() || rhs_it == descriptors_by_name.end())
                return false;
            const auto *left = lhs_it->second;
            const auto *right = rhs_it->second;
            if (left->simultaneousWith(right->name) || right->simultaneousWith(left->name))
                return false;
            return left->mayAlias(right->name) || right->mayAlias(left->name);
        };

        for (const WorkspaceDescriptor &descriptor : requirements.buffers)
        {
            const auto existing = buffers_.find(descriptor.name);
            if (existing == buffers_.end())
            {
                missing.push_back(&descriptor);
                continue;
            }

            if (existing->second.size < descriptor.size_bytes)
            {
                LOG_ERROR("[DeviceWorkspaceManager] Serial graph-family name '"
                          << descriptor.name << "' was captured with "
                          << existing->second.size << " bytes but a later participant requires "
                          << descriptor.size_bytes << " bytes on "
                          << device_.to_string()
                          << "; compact/largest-participant preflight is incomplete");
                return false;
            }

            /*
             * An existing name in an old exclusive extension remains a valid
             * fixed address, but it consumes no interval in the primary block.
             * Fresh production families should never reach this case; retaining
             * it makes mixed diagnostic setup deterministic.
             */
            if (existing->second.base != block_)
                continue;

            occupied.push_back(Interval{
                .begin = existing->second.offset,
                .end = existing->second.offset + descriptor.size_bytes,
                .name = descriptor.name,
            });
        }

        auto intervalOrder = [](const Interval &lhs, const Interval &rhs)
        {
            if (lhs.begin != rhs.begin)
                return lhs.begin < rhs.begin;
            if (lhs.end != rhs.end)
                return lhs.end < rhs.end;
            return lhs.name < rhs.name;
        };
        std::sort(occupied.begin(), occupied.end(), intervalOrder);
        for (size_t i = 1; i < occupied.size(); ++i)
        {
            if (occupied[i].begin >= occupied[i - 1].end)
                continue;
            if (mayOverlap(occupied[i - 1].name, occupied[i].name))
                continue; // Declared launch-scratch alias region (rule 15).
            LOG_ERROR("[DeviceWorkspaceManager] Serial graph participant requests previously published aliases '"
                      << occupied[i - 1].name << "' and '" << occupied[i].name
                      << "' whose primary-block lifetimes overlap; the graph-family declaration is invalid");
            return false;
        }

        /*
         * Largest-first placement reduces fragmentation for model-sized state
         * captures. Name ordering makes the resulting addresses reproducible
         * across runs even if consumer discovery order changes.
         */
        std::sort(
            missing.begin(),
            missing.end(),
            [](const WorkspaceDescriptor *lhs,
               const WorkspaceDescriptor *rhs)
            {
                if (lhs->size_bytes != rhs->size_bytes)
                    return lhs->size_bytes > rhs->size_bytes;
                return lhs->name < rhs->name;
            });

        std::vector<PendingAlias> pending;
        pending.reserve(missing.size());
        for (const WorkspaceDescriptor *descriptor : missing)
        {
            size_t candidate = 0;
            bool placed = false;
            std::sort(occupied.begin(), occupied.end(), intervalOrder);
            for (const Interval &interval : occupied)
            {
                candidate = alignUp(candidate, descriptor->alignment);
                if (candidate <= interval.begin &&
                    descriptor->size_bytes <= interval.begin - candidate)
                {
                    placed = true;
                    break;
                }
                candidate = std::max(candidate, interval.end);
            }

            if (!placed)
            {
                candidate = alignUp(candidate, descriptor->alignment);
                placed =
                    candidate <= block_size_ &&
                    descriptor->size_bytes <= block_size_ - candidate;
            }
            if (!placed)
            {
                LOG_ERROR("[DeviceWorkspaceManager] Serial graph participant cannot fit buffer '"
                          << descriptor->name << "' (" << descriptor->size_bytes
                          << " bytes) into the " << block_size_
                          << "-byte primary family workspace on "
                          << device_.to_string()
                          << "; no append-only fallback is permitted");
                return false;
            }

            pending.push_back(PendingAlias{
                .descriptor = descriptor,
                .offset = candidate,
            });
            occupied.push_back(Interval{
                .begin = candidate,
                .end = candidate + descriptor->size_bytes,
                .name = descriptor->name,
            });
        }

        for (const PendingAlias &alias : pending)
        {
            const WorkspaceDescriptor &descriptor = *alias.descriptor;
            buffers_[descriptor.name] = BufferInfo{
                .base = block_,
                .offset = alias.offset,
                .size = descriptor.size_bytes,
            };
            logVramBomLine(
                "workspace_serial_alias",
                "device=" + device_.to_string() +
                    " manager_id=" + std::to_string(id_) +
                    " name=" + descriptor.name +
                    " offset_bytes=" + std::to_string(alias.offset) +
                    " primary_block_bytes=" + std::to_string(block_size_) +
                    " requested_bytes=" +
                    std::to_string(descriptor.size_bytes));
            PerfStatsCollector::addCounter(
                "memory",
                "workspace_serial_alias_bytes",
                static_cast<double>(descriptor.size_bytes),
                "materialize",
                device_.to_string(),
                {{"name", descriptor.name},
                 {"offset_bytes", std::to_string(alias.offset)},
                 {"primary_block_bytes", std::to_string(block_size_)}});
        }

        PerfStatsCollector::addCounter(
            "memory",
            "workspace_serial_participant_bindings",
            1.0,
            "materialize",
            device_.to_string(),
            {{"buffer_count", std::to_string(requirements.buffers.size())},
             {"new_alias_count", std::to_string(pending.size())},
             {"physical_growth_bytes", "0"}});
        return true;
    }

    bool DeviceWorkspaceManager::zeroAll(void *stream)
    {
        if (!allocated_)
        {
            LOG_ERROR("[DeviceWorkspaceManager] zeroAll called before allocation on "
                      << device_.to_string());
            return false;
        }
        if (device_.is_gpu() && !stream)
        {
            LOG_ERROR("[DeviceWorkspaceManager] zeroAll requires an explicit GPU stream on "
                      << device_.to_string());
            return false;
        }

        if (cpu_grouped_moe_storage_)
            cpu_grouped_moe_storage_->zero();
        else if (cpu_router_q8_storage_)
        {
            requireCPURouterQ8Storage(cpu_router_q8_layout_);
            std::memset(static_cast<void *>(cpu_router_q8_storage_->data()), 0,
                cpu_router_q8_storage_->size() * sizeof(Q8_1Block));
        }
        IBackend *backend = getBackendFor(device_);
        if (!backend)
        {
            LOG_ERROR("[DeviceWorkspaceManager] zeroAll has no backend for "
                      << device_.to_string());
            return false;
        }
        const int device_ordinal = device_.is_cpu() ? 0 : device_.ordinal;
        if (block_ && block_size_ > 0 &&
            !backend->memset(
                block_,
                0,
                block_size_,
                device_ordinal,
                stream))
        {
            return false;
        }
        for (const ExtensionBlock &extension : extension_blocks_)
        {
            if (extension.base && extension.size > 0 &&
                !backend->memset(
                    extension.base,
                    0,
                    extension.size,
                    device_ordinal,
                    stream))
            {
                return false;
            }
        }
        return true;
    }

    bool DeviceWorkspaceManager::allocateBuffers(
        const std::vector<const WorkspaceDescriptor *> &buffers,
        size_t total_size)
    {
        std::vector<SerialWorkspaceBufferPlacement> placements;
        placements.reserve(buffers.size());
        size_t current_offset = 0;
        for (const WorkspaceDescriptor *buffer : buffers)
        {
            current_offset = alignUp(current_offset, buffer->alignment);
            placements.push_back(SerialWorkspaceBufferPlacement{
                .descriptor = *buffer,
                .offset = current_offset,
            });
            current_offset += buffer->size_bytes;
        }
        const bool allocated =
            allocatePlacedBuffers(placements, total_size);
        if (allocated)
        {
            /*
             * The generic allocator may reserve an unmapped tail for legacy
             * callers. Preserve its historical logical-usage accounting;
             * allocateSerialFamily owns and reports its complete physical plan.
             */
            used_bytes_ = current_offset;
        }
        return allocated;
    }

    bool DeviceWorkspaceManager::allocatePlacedBuffers(
        const std::vector<SerialWorkspaceBufferPlacement> &placements,
        size_t total_size)
    {
        // Get backend for device
        IBackend *backend = getBackendFor(device_);
        if (!backend)
        {
            LOG_ERROR("[DeviceWorkspaceManager] No backend available for device " << device_.to_string());
            return false;
        }

        // The accounting edge precedes the physical edge. If allocation fails,
        // the local lease rolls back without publishing a stale live claim.
        PhysicalMemoryAllocationLease allocation_lease;
        try
        {
            allocation_lease = claimPhysicalAllocation(total_size);
        }
        catch (const std::exception &error)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Physical-memory authority rejected "
                      << total_size << " workspace bytes on "
                      << device_.to_string() << ": " << error.what());
            return false;
        }

        // Allocate single contiguous block
        int device_ordinal = device_.is_cpu() ? 0 : device_.ordinal;
        auto allocation = std::make_shared<detail::WorkspaceAllocation>(
            device_, backend, total_size, placements.size(), std::move(allocation_lease),
            memory_coherence_ == MemoryCoherence::PeerCoherent);
        block_ = allocation->base;
        if (!block_)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Failed to allocate " << total_size
                                                                     << " bytes on device " << device_.to_string());
            return false;
        }
        block_size_ = total_size;
        reusable_primary_block_ = false;

        if (!device_.is_cpu())
        {
            size_t max_alignment = 1;
            for (const auto &placement : placements)
            {
                max_alignment =
                    std::max(
                        max_alignment,
                        placement.descriptor.alignment);
            }
            const auto block_addr = reinterpret_cast<std::uintptr_t>(block_);
            if ((block_addr & (max_alignment - 1)) != 0)
            {
                LOG_ERROR("[DeviceWorkspaceManager] Backend allocation for " << device_.to_string()
                                                                              << " returned block " << block_
                                                                              << " not aligned to " << max_alignment
                                                                              << " bytes");
                block_ = nullptr;
                block_size_ = 0;
                return false;
            }
        }

        LOG_TRACE("[WORKSPACE_ALLOC] block_ptr=" << block_
                                                 << " bytes=" << total_size
                                                 << " device=" << device_.to_string()
                                                 << " ordinal=" << device_ordinal);
        logVramBomLine(
                "workspace_block",
                "device=" + device_.to_string() +
                " manager_id=" + std::to_string(id_) +
                " buffer_count=" + std::to_string(placements.size()) +
                " budget_bytes=" + std::to_string(budget_bytes_) +
                " budget_mib=" + vramBomMiB(budget_bytes_) +
                " " + vramBomBytes(total_size));
        PerfStatsCollector::addCounter(
            "memory",
            "workspace_block_bytes",
            static_cast<double>(total_size),
            "allocate",
            device_.to_string(),
             {{"budget_bytes", std::to_string(budget_bytes_)},
             {"buffer_count", std::to_string(placements.size())},
             {"bytes", std::to_string(total_size)}});

        // Publish every planned name at its stable pre-capture offset.
        for (const auto &placement : placements)
        {
            const WorkspaceDescriptor &buffer = placement.descriptor;
            if (placement.offset > total_size ||
                buffer.size_bytes > total_size - placement.offset)
            {
                LOG_ERROR("[DeviceWorkspaceManager] Workspace placement for '"
                          << buffer.name << "' exceeds the primary block on "
                          << device_.to_string());
                block_ = nullptr;
                block_size_ = 0;
                buffers_.clear();
                used_bytes_ = 0;
                return false;
            }

            BufferInfo info;
            info.base = block_;
            info.offset = placement.offset;
            info.size = buffer.size_bytes;
            buffers_[buffer.name] = info;

            void *buf_ptr =
                static_cast<char *>(block_) + placement.offset;
            if (!device_.is_cpu())
            {
                const auto addr = reinterpret_cast<std::uintptr_t>(buf_ptr);
                if ((addr & (buffer.alignment - 1)) != 0)
                {
                    LOG_ERROR("[DeviceWorkspaceManager] Workspace buffer '" << buffer.name
                                                                            << "' on " << device_.to_string()
                                                                            << " is not aligned to " << buffer.alignment
                                                                            << " bytes (ptr=" << buf_ptr
                                                                            << ", offset=" << placement.offset << ")");
                    block_ = nullptr;
                    block_size_ = 0;
                    buffers_.clear();
                    used_bytes_ = 0;
                    return false;
                }
            }
            LOG_TRACE("[WORKSPACE_SUBALLOC] '" << buffer.name << "'"
                                               << " ptr=" << buf_ptr
                                               << " offset=" << placement.offset
                                               << " size=" << buffer.size_bytes
                                               << " device=" << device_.to_string());
            logVramBomLine(
                "workspace_buffer",
                "device=" + device_.to_string() +
                " manager_id=" + std::to_string(id_) +
                " name=" + buffer.name +
                " required=" + (buffer.required ? "true" : "false") +
                " alignment=" + std::to_string(buffer.alignment) +
                " offset_bytes=" + std::to_string(placement.offset) +
                " " + vramBomBytes(buffer.size_bytes));
            PerfStatsCollector::addCounter(
                "memory",
                "workspace_suballoc_bytes",
                static_cast<double>(buffer.size_bytes),
                "allocate",
                device_.to_string(),
                {{"name", buffer.name},
                 {"required", buffer.required ? "true" : "false"},
                 {"alignment", std::to_string(buffer.alignment)},
                 {"offset_bytes", std::to_string(placement.offset)},
                 {"bytes", std::to_string(buffer.size_bytes)}});
        }

        used_bytes_ = total_size;
        allocated_ = true;
        primary_allocation_ = std::move(allocation);

        LOG_TRACE("[DeviceWorkspaceManager] Allocated " << buffers_.size() << " buffers, "
                                                        << used_bytes_ << "/" << budget_bytes_ << " bytes used");
        return true;
    }

    bool DeviceWorkspaceManager::allocateExtensionBuffers(
        const std::vector<const WorkspaceDescriptor *> &buffers,
        size_t total_size)
    {
        IBackend *backend = getBackendFor(device_);
        if (!backend)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Cannot extend workspace without backend for "
                      << device_.to_string());
            return false;
        }
        if (total_size == 0 || used_bytes_ > budget_bytes_ - total_size)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Invalid append-only extension size "
                      << total_size << " with " << remaining()
                      << " bytes remaining on " << device_.to_string());
            return false;
        }

        PhysicalMemoryAllocationLease allocation_lease;
        try
        {
            allocation_lease = claimPhysicalAllocation(total_size);
        }
        catch (const std::exception &error)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Physical-memory authority rejected append-only workspace extension of "
                      << total_size << " bytes on "
                      << device_.to_string() << ": " << error.what());
            return false;
        }

        auto allocation = std::make_shared<detail::WorkspaceAllocation>(
            device_, backend, total_size, buffers.size(), std::move(allocation_lease),
            memory_coherence_ == MemoryCoherence::PeerCoherent);
        void *extension_base = allocation->base;
        if (!extension_base)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Failed to allocate append-only workspace extension of "
                      << total_size << " bytes on " << device_.to_string());
            return false;
        }

        size_t max_alignment = 1;
        for (const WorkspaceDescriptor *buffer : buffers)
            max_alignment = std::max(max_alignment, buffer->alignment);
        if (!device_.is_cpu() &&
            (reinterpret_cast<std::uintptr_t>(extension_base) &
             (max_alignment - 1)) != 0)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Append-only workspace extension on "
                      << device_.to_string() << " is not aligned to "
                      << max_alignment << " bytes");
            return false;
        }

        size_t current_offset = 0;
        for (const WorkspaceDescriptor *buffer : buffers)
        {
            current_offset = alignUp(current_offset, buffer->alignment);
            void *buffer_ptr =
                static_cast<char *>(extension_base) + current_offset;
            if (!device_.is_cpu() &&
                (reinterpret_cast<std::uintptr_t>(buffer_ptr) &
                 (buffer->alignment - 1)) != 0)
            {
                LOG_ERROR("[DeviceWorkspaceManager] Append-only buffer '"
                          << buffer->name << "' on " << device_.to_string()
                          << " is not aligned to " << buffer->alignment
                          << " bytes");
                return false;
            }

            buffers_[buffer->name] = BufferInfo{
                .base = extension_base,
                .offset = current_offset,
                .size = buffer->size_bytes,
            };
            LOG_TRACE("[WORKSPACE_APPEND_ONLY_SUBALLOC] '" << buffer->name
                                                           << "' ptr=" << buffer_ptr
                                                           << " offset=" << current_offset
                                                           << " size=" << buffer->size_bytes
                                                           << " device=" << device_.to_string());
            PerfStatsCollector::addCounter(
                "memory",
                "workspace_append_only_suballoc_bytes",
                static_cast<double>(buffer->size_bytes),
                "materialize",
                device_.to_string(),
                {{"name", buffer->name},
                 {"required", buffer->required ? "true" : "false"},
                 {"alignment", std::to_string(buffer->alignment)},
                 {"bytes", std::to_string(buffer->size_bytes)}});
            current_offset += buffer->size_bytes;
        }

        extension_blocks_.push_back(ExtensionBlock{
            .base = extension_base,
            .size = total_size,
            .allocation = std::move(allocation),
        });
        used_bytes_ += total_size;
        PerfStatsCollector::addCounter(
            "memory",
            "workspace_append_only_extension_bytes",
            static_cast<double>(total_size),
            "materialize",
            device_.to_string(),
            {{"buffer_count", std::to_string(buffers.size())},
             {"bytes", std::to_string(total_size)}});
        return true;
    }

    void DeviceWorkspaceManager::release()
    {
        /*
         * Invalidate the ownership namespace before releasing device memory.
         * Existing leases contain weak references, so their later destruction
         * is harmless and cannot mutate the registry for a future allocation.
         */
        persistent_slot_registry_ =
            std::make_shared<detail::PersistentWorkspaceSlotRegistry>();

        cpu_grouped_moe_storage_.reset();
        cpu_router_q8_storage_.reset();
        cpu_router_q8_layout_.reset();
        if (!allocated_)
        {
            return;
        }

        // Drop names before physical owners. A captured region keeps exactly
        // its old block and claim, not this manager or a future name map.
        buffers_.clear();
        block_ = nullptr;
        block_size_ = 0;
        primary_allocation_.reset();
        extension_blocks_.clear();
        used_bytes_ = 0;
        allocated_ = false;
        reusable_primary_block_ = false;
    }

    // =========================================================================
    // Buffer Access
    // =========================================================================

    void DeviceWorkspaceManager::requireCPURouterQ8Storage(
        const std::shared_ptr<const CPURouterQ8StorageLayout> &requested) const
    {
        if (!requested)
            return;
        requested->validate();
        const auto storage = cpuRouterQ8Storage();
        const auto grouped_layout = cpu_grouped_moe_storage_
            ? std::optional<CPURouterQ8StorageLayout>(cpu_grouped_moe_storage_->layout().routerLayout())
            : std::nullopt;
        const auto *layout = grouped_layout ? &*grouped_layout : cpu_router_q8_layout_.get();
        if (!layout || !storage || !layout->contains(*requested) ||
            storage->allocationBytes() != layout->physicalBytes())
            throw std::logic_error("CPU router workspace cannot introduce, grow, rebind or use retired backing after publication");
    }

    void DeviceWorkspaceManager::requireCPUGroupedMoEStorage(
        const std::shared_ptr<const CPUGroupedMoEStorageLayout> &requested) const
    {
        if(!requested)return;
        requested->validate();
        if(!cpu_grouped_moe_storage_ || !cpu_grouped_moe_storage_->layout().contains(*requested) ||
            cpu_grouped_moe_storage_->physicalBytes()!=cpu_grouped_moe_storage_->layout().physicalBytes())
            throw std::logic_error("CPU grouped-MoE workspace cannot introduce, grow, rebind or use retired backing after publication");
    }

    std::shared_ptr<const WorkspaceBufferLease> DeviceWorkspaceManager::retainBuffer(
        const std::string &name, size_t offset, size_t bytes) const
    {
        const auto found = buffers_.find(name);
        if (found == buffers_.end() || !bytes)
            throw std::invalid_argument("Workspace lease requires an existing name and positive extent");
        const auto &region = found->second;
        if (offset > region.size || bytes > region.size - offset)
            throw std::out_of_range("Workspace lease exceeds named buffer '" + name + "'");
        auto allocation = primary_allocation_;
        if (!allocation || allocation->base != region.base)
        {
            allocation.reset();
            for (const auto &extension : extension_blocks_)
                if (extension.base == region.base) { allocation = extension.allocation; break; }
        }
        if (!allocation || region.offset > allocation->bytes ||
            region.size > allocation->bytes - region.offset)
            throw std::logic_error("Named workspace buffer lost its physical allocation owner");
        return std::shared_ptr<const WorkspaceBufferLease>(
            new WorkspaceBufferLease(std::move(allocation), region.offset + offset, bytes));
    }

    void *DeviceWorkspaceManager::getBuffer(const std::string &name) const
    {
        auto it = buffers_.find(name);
        if (it == buffers_.end())
        {
            return nullptr;
        }

        return static_cast<char *>(it->second.base) + it->second.offset;
    }

    size_t DeviceWorkspaceManager::getBufferSize(const std::string &name) const
    {
        auto it = buffers_.find(name);
        if (it == buffers_.end())
        {
            return 0;
        }
        return it->second.size;
    }

    bool DeviceWorkspaceManager::hasBuffer(const std::string &name) const
    {
        return buffers_.find(name) != buffers_.end();
    }

    std::vector<std::string> DeviceWorkspaceManager::bufferNames() const
    {
        std::vector<std::string> names;
        names.reserve(buffers_.size());
        for (const auto &pair : buffers_)
        {
            names.push_back(pair.first);
        }
        return names;
    }

    void *DeviceWorkspaceManager::getPersistentSlotBuffer(
        const std::string &name,
        size_t slot_capacity,
        size_t slot,
        size_t payload_bytes) const
    {
        if (name.empty() || slot_capacity == 0 || slot >= slot_capacity ||
            payload_bytes == 0)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Invalid persistent slot address "
                      "request for buffer '" << name << "' (slots="
                      << slot_capacity << ", slot=" << slot
                      << ", payload_bytes=" << payload_bytes << ")");
            return nullptr;
        }

        void *base = getBuffer(name);
        const size_t total_bytes = getBufferSize(name);
        if (!base || total_bytes < slot_capacity)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Persistent slot buffer '"
                      << name << "' is missing or too small (bytes="
                      << total_bytes << ", slots=" << slot_capacity << ")");
            return nullptr;
        }

        const size_t slot_stride = total_bytes / slot_capacity;
        if (payload_bytes > slot_stride)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Persistent slot payload exceeds "
                      "the fixed stride in buffer '" << name << "' (payload="
                      << payload_bytes << ", stride=" << slot_stride
                      << ", slot=" << slot << ")");
            return nullptr;
        }

        const size_t offset = slot * slot_stride;
        if (offset > total_bytes || payload_bytes > total_bytes - offset)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Persistent slot address exceeds "
                      "buffer '" << name << "' (offset=" << offset
                      << ", payload=" << payload_bytes
                      << ", bytes=" << total_bytes << ")");
            return nullptr;
        }

        return static_cast<char *>(base) + offset;
    }

    std::shared_ptr<PersistentWorkspaceSlotLease>
    DeviceWorkspaceManager::acquirePersistentSlot(
        const std::string &domain,
        size_t slot_capacity)
    {
        if (domain.empty() || slot_capacity == 0)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Persistent slot acquisition "
                      "requires a non-empty domain and positive capacity");
            return nullptr;
        }

        auto registry = persistent_slot_registry_;
        std::lock_guard<std::mutex> lock(registry->mutex);
        auto &slots = registry->occupied_slots[domain];
        if (slots.empty())
        {
            slots.resize(slot_capacity, false);
        }
        else if (slots.size() != slot_capacity)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Persistent slot domain '"
                      << domain << "' changed capacity from " << slots.size()
                      << " to " << slot_capacity);
            return nullptr;
        }

        for (size_t slot = 0; slot < slots.size(); ++slot)
        {
            if (slots[slot])
                continue;
            slots[slot] = true;
            return std::shared_ptr<PersistentWorkspaceSlotLease>(
                new PersistentWorkspaceSlotLease(registry, domain, slot));
        }

        LOG_ERROR("[DeviceWorkspaceManager] Persistent slot domain '"
                  << domain << "' exhausted all " << slot_capacity << " slots");
        return nullptr;
    }

    PersistentWorkspacePublicationResult
    DeviceWorkspaceManager::getOrCreatePersistentPublication(
        const std::string &domain,
        const PersistentWorkspacePublicationKey &key,
        size_t slot_capacity,
        const PersistentWorkspacePublicationFactory &factory)
    {
        if (domain.empty() || slot_capacity == 0 || !factory)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Immutable publication requires "
                      "a non-empty domain, positive capacity, and factory");
            return {};
        }

        auto registry = persistent_slot_registry_;
        std::lock_guard<std::mutex> lock(registry->mutex);
        auto &slots = registry->occupied_slots[domain];
        if (slots.empty())
        {
            slots.resize(slot_capacity, false);
        }
        else if (slots.size() != slot_capacity)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Persistent publication domain '"
                      << domain << "' changed capacity from " << slots.size()
                      << " to " << slot_capacity);
            return {};
        }

        auto &publications = registry->immutable_publications[domain];
        const auto existing = publications.find(key);
        if (existing != publications.end())
        {
            if (!existing->second.publication ||
                existing->second.slot >= slots.size() ||
                !slots[existing->second.slot])
            {
                LOG_ERROR("[DeviceWorkspaceManager] Immutable publication registry "
                          "is internally inconsistent for domain '" << domain << "'");
                return {};
            }
            return {
                .publication = existing->second.publication,
                .slot = existing->second.slot,
                .created = false,
            };
        }

        const auto free_slot = std::find(slots.begin(), slots.end(), false);
        if (free_slot == slots.end())
        {
            LOG_ERROR("[DeviceWorkspaceManager] Persistent publication domain '"
                      << domain << "' exhausted all " << slot_capacity << " slots");
            return {};
        }

        const size_t slot =
            static_cast<size_t>(std::distance(slots.begin(), free_slot));
        slots[slot] = true;

        std::shared_ptr<void> publication;
        try
        {
            publication = factory(slot);
        }
        catch (...)
        {
            slots[slot] = false;
            throw;
        }
        if (!publication)
        {
            slots[slot] = false;
            LOG_ERROR("[DeviceWorkspaceManager] Immutable publication factory "
                      "failed for domain '" << domain << "' slot " << slot);
            return {};
        }

        publications.emplace(
            key,
            detail::PersistentWorkspacePublicationRecord{
                .slot = slot,
                .publication = publication,
            });
        return {
            .publication = std::move(publication),
            .slot = slot,
            .created = true,
        };
    }

    bool DeviceWorkspaceManager::rewritePersistentPublication(
            const std::string &domain,
            const PersistentWorkspacePublicationKey &new_key,
            const std::shared_ptr<void> &publication,
            size_t slot,
            size_t slot_capacity,
            const PersistentWorkspacePublicationRewrite &rewrite)
    {
        if (domain.empty() || !publication || slot_capacity == 0 ||
            slot >= slot_capacity || !rewrite)
        {
            LOG_ERROR("[DeviceWorkspaceManager] Ordered publication rewrite "
                      "requires a valid domain, publication, slot, capacity, "
                      "and producer");
            return false;
        }

        auto registry = persistent_slot_registry_;
        std::lock_guard<std::mutex> lock(registry->mutex);
        const auto slots_it = registry->occupied_slots.find(domain);
        if (slots_it == registry->occupied_slots.end() ||
            slots_it->second.size() != slot_capacity ||
            slot >= slots_it->second.size() ||
            !slots_it->second[slot])
        {
            LOG_ERROR("[DeviceWorkspaceManager] Ordered publication rewrite "
                      "does not own its declared slot in domain '"
                      << domain << "'");
            return false;
        }

        auto &publications = registry->immutable_publications[domain];
        if (!rewrite())
        {
            return false;
        }
        for (auto it = publications.begin(); it != publications.end();)
        {
            if (it->second.publication == publication)
            {
                if (it->second.slot != slot)
                {
                    LOG_ERROR("[DeviceWorkspaceManager] Ordered publication "
                              "changed physical slot in domain '" << domain
                              << "'");
                    return false;
                }
                it = publications.erase(it);
            }
            else
            {
                ++it;
            }
        }

        const auto canonical = publications.find(new_key);
        if (canonical == publications.end())
        {
            publications.emplace(
                new_key,
                detail::PersistentWorkspacePublicationRecord{
                    .slot = slot,
                    .publication = publication,
                });
        }
        return true;
    }

    // =========================================================================
    // Static Helpers
    // =========================================================================

    size_t DeviceWorkspaceManager::alignUp(size_t offset, size_t alignment)
    {
        if (alignment == 0)
        {
            return offset;
        }
        return (offset + alignment - 1) & ~(alignment - 1);
    }

} // namespace llaminar2
