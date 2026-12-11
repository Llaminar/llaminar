/**
 * @file WorkspaceDescriptor.cpp
 * @brief Out-of-line typed CPU root metadata composition for workspace requirements.
 *
 * Keeping CPU layout construction here preserves lightweight ubiquitous GPU
 * workspace headers. This composes declarations only; PMA owns live claims.
 */
#include "WorkspaceDescriptor.h"
#include "DeviceWorkspaceManager.h"
#include "memory/CPUGroupedMoEStorageLayout.h"
#include "memory/CPURouterQ8StorageLayout.h"
#include <algorithm>

namespace llaminar2
{
namespace
{
    /** @return Same legal interval placement used by runtime, with optional tail padding. */
    size_t namedBytesWithAliasing(const WorkspaceRequirements &requirements, bool align)
    {
        const auto extent = [align](const WorkspaceDescriptor &buffer) {
            if (!align) return buffer.size_bytes;
            if (!buffer.alignment || (buffer.alignment & (buffer.alignment - 1)))
                throw std::invalid_argument("Named workspace alignment must be a positive power of two");
            const size_t padding = buffer.alignment - 1;
            if (buffer.size_bytes > std::numeric_limits<size_t>::max() - padding)
                throw std::overflow_error("Aligned workspace extent overflows");
            return (buffer.size_bytes + padding) & ~padding;
        };
        const bool has_region = std::any_of(requirements.buffers.begin(), requirements.buffers.end(),
            [](const WorkspaceDescriptor &buffer) {
                return !buffer.alias_with.empty() || !buffer.simultaneous_with.empty();
            });
        if (!has_region)
        {
            size_t total = 0;
            for (const auto &buffer : requirements.buffers)
            {
                const size_t bytes = extent(buffer);
                if (bytes > std::numeric_limits<size_t>::max() - total)
                    throw std::overflow_error("Named workspace byte sum overflows");
                total += bytes;
            }
            return total;
        }

        WorkspaceRequirements layout{.buffers = requirements.buffers};
        if (!align)
            for (auto &buffer : layout.buffers)
                buffer.alignment = 1;
        const auto plan = DeviceWorkspaceManager::planSerialFamily({layout});
        if (!plan.valid())
            throw std::invalid_argument("Workspace region cannot be placed: " + plan.error);
        if (!align)
            return plan.total_bytes;

        // The runtime's raw interval layout establishes the lower bound. Keep
        // the established per-buffer tail allowance for the aligned estimate:
        // repack with padded extents, and retain the larger valid bound.
        for (auto &buffer : layout.buffers)
            buffer.size_bytes = extent(buffer);
        const auto padded = DeviceWorkspaceManager::planSerialFamily({layout});
        if (!padded.valid())
            throw std::invalid_argument("Aligned workspace region cannot be placed: " + padded.error);
        return std::max(plan.total_bytes, padded.total_bytes);
    }

}

size_t WorkspaceRequirements::named_bytes() const
{
    return namedBytesWithAliasing(*this, /*align=*/false);
}

size_t WorkspaceRequirements::named_bytes_with_alignment() const
{
    return namedBytesWithAliasing(*this, /*align=*/true);
}

size_t WorkspaceRequirements::cpu_grouped_bytes() const
{
    if (cpu_router_q8_storage)
        cpu_router_q8_storage->validate();
    if (cpu_grouped_moe_storage)
    {
        cpu_grouped_moe_storage->validate();
        if (cpu_router_q8_storage && !cpu_grouped_moe_storage->routerLayout().contains(*cpu_router_q8_storage))
            throw std::invalid_argument("CPU router publication exceeds its complete grouped workspace envelope");
        return cpu_grouped_moe_storage->physicalBytes();
    }
    return cpu_router_q8_storage ? cpu_router_q8_storage->physicalBytes() : 0;
}
void WorkspaceRequirements::merge(const WorkspaceRequirements &other)
{
    if (other.cpu_grouped_moe_storage)
    {
        other.cpu_grouped_moe_storage->validate();
        cpu_grouped_moe_storage = std::make_shared<const CPUGroupedMoEStorageLayout>(
            cpu_grouped_moe_storage
                ? cpu_grouped_moe_storage->merge(*other.cpu_grouped_moe_storage)
                : *other.cpu_grouped_moe_storage);
    }
    if (other.cpu_router_q8_storage)
    {
        other.cpu_router_q8_storage->validate();
        cpu_router_q8_storage = std::make_shared<const CPURouterQ8StorageLayout>(
            cpu_router_q8_storage
                ? cpu_router_q8_storage->merge(*other.cpu_router_q8_storage)
                : *other.cpu_router_q8_storage);
    }
    for (const auto &buf : other.buffers)
    {
        bool found = false;
        for (auto &existing : buffers)
        {
            if (existing.name == buf.name)
            {
                // Keep larger size
                if (buf.size_bytes > existing.size_bytes)
                {
                    existing.size_bytes = buf.size_bytes;
                }
                // Keep stricter alignment
                if (buf.alignment > existing.alignment)
                {
                    existing.alignment = buf.alignment;
                }
                // Keep required if either is required
                existing.required = existing.required || buf.required;
                // A name used in more than one regime is a common
                // participant buffer and must retain one stable address.
                if (existing.regime != buf.regime)
                {
                    existing.regime =
                        WorkspaceExecutionRegime::Any;
                }
                // Persistent content is the stronger contract. One
                // initialize-once user makes the shared name live for
                // the complete serial graph family.
                if (buf.content_lifetime ==
                    WorkspaceContentLifetime::SerialGraphFamily)
                {
                    existing.content_lifetime =
                        WorkspaceContentLifetime::SerialGraphFamily;
                }
                // Alias and simultaneity are the union of every declarer; a
                // participant that adds either side sees the shared contract.
                for (const auto &other : buf.alias_with)
                    if (!existing.mayAlias(other))
                        existing.alias_with.push_back(other);
                for (const auto &other : buf.simultaneous_with)
                    if (!existing.simultaneousWith(other))
                        existing.simultaneous_with.push_back(other);
                found = true;
                break;
            }
        }
        if (!found)
        {
            buffers.push_back(buf);
        }
    }
}
}
