/**
 * @file WorkspaceDescriptor.cpp
 * @brief Out-of-line typed CPU root metadata composition for workspace requirements.
 *
 * Keeping CPU layout construction here preserves lightweight ubiquitous GPU
 * workspace headers. This composes declarations only; PMA owns live claims.
 */
#include "WorkspaceDescriptor.h"
#include "memory/CPUGroupedMoEStorageLayout.h"
#include "memory/CPURouterQ8StorageLayout.h"
#include <algorithm>
#include <numeric>
#include <unordered_map>
#include <unordered_set>

namespace llaminar2
{
namespace
{
    constexpr size_t kMaximumAliasComponentMembers = 12; ///< Exact clique solver bound.

    /** @return Exact maximum weight of a clique in the member simultaneous graph. */
    size_t maximumSimultaneousCliqueWeight(
        const std::vector<const WorkspaceDescriptor *> &members,
        bool align)
    {
        const size_t count = members.size();
        if (count > kMaximumAliasComponentMembers)
            throw std::invalid_argument(
                "Workspace alias component exceeds the exact clique solver limit");
        // Edge: A and B are simultaneous when either side declares the other.
        const auto adjacent = [&](size_t lhs, size_t rhs) {
            return members[lhs]->simultaneousWith(members[rhs]->name) ||
                   members[rhs]->simultaneousWith(members[lhs]->name);
        };
        size_t best = 0;
        for (size_t mask = 1; mask < (size_t{1} << count); ++mask)
        {
            // Reject subsets that contain a non-simultaneous pair.
            bool clique = true;
            for (size_t lhs = 0; lhs < count && clique; ++lhs)
            {
                if (!(mask & (size_t{1} << lhs))) continue;
                for (size_t rhs = lhs + 1; rhs < count; ++rhs)
                {
                    if (!(mask & (size_t{1} << rhs))) continue;
                    if (!adjacent(lhs, rhs)) { clique = false; break; }
                }
            }
            if (!clique) continue;
            size_t weight = 0;
            for (size_t member = 0; member < count; ++member)
            {
                if (!(mask & (size_t{1} << member))) continue;
                const size_t size = members[member]->size_bytes;
                if (!align)
                {
                    if (size > std::numeric_limits<size_t>::max() - weight)
                        throw std::overflow_error("Workspace alias component weight overflows");
                    weight += size;
                    continue;
                }
                const size_t padding = members[member]->alignment - 1;
                if (size > std::numeric_limits<size_t>::max() - padding)
                    throw std::overflow_error("Aligned workspace extent overflows");
                const size_t aligned = (size + padding) & ~padding;
                if (aligned > std::numeric_limits<size_t>::max() - weight)
                    throw std::overflow_error("Aligned workspace extent overflows");
                weight += aligned;
            }
            best = std::max(best, weight);
        }
        return best;
    }

    /**
     * @return Total byte contribution honoring alias components.
     * @param align Whether to apply per-buffer alignment before summing clique
     *              weights (the physical layout must satisfy every alignment).
     */
    size_t namedBytesWithAliasing(const WorkspaceRequirements &requirements, bool align)
    {
        const auto &buffers = requirements.buffers;
        std::unordered_map<std::string, size_t> index_by_name;
        index_by_name.reserve(buffers.size());
        for (size_t index = 0; index < buffers.size(); ++index)
            index_by_name.emplace(buffers[index].name, index);

        // Union-find over declared alias edges; missing targets contribute no edge.
        std::vector<size_t> parent(buffers.size());
        std::iota(parent.begin(), parent.end(), size_t{0});
        const auto find = [&](size_t x) {
            while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
            return x;
        };
        for (const auto &buffer : buffers)
        {
            const auto self = index_by_name.at(buffer.name);
            const auto unite = [&](const std::string &other) {
                const auto found = index_by_name.find(other);
                if (found == index_by_name.end()) return;
                const size_t lhs = find(self), rhs = find(found->second);
                if (lhs != rhs) parent[std::max(lhs, rhs)] = std::min(lhs, rhs);
            };
            for (const auto &other : buffer.alias_with) unite(other);
            for (const auto &other : buffer.simultaneous_with) unite(other);
        }
        for (auto &entry : parent) entry = find(entry);

        std::unordered_map<size_t, std::vector<const WorkspaceDescriptor *>> components;
        size_t total = 0;
        for (size_t index = 0; index < buffers.size(); ++index)
        {
            components[parent[index]].push_back(&buffers[index]);
        }
        for (const auto &[root, members] : components)
        {
            if (members.size() == 1)
            {
                const auto &buffer = *members.front();
                const size_t size = buffer.size_bytes;
                if (!align)
                {
                    if (size > std::numeric_limits<size_t>::max() - total)
                        throw std::overflow_error("Named workspace byte sum overflows");
                    total += size;
                    continue;
                }
                if (buffer.alignment == 0 || (buffer.alignment & (buffer.alignment - 1)) != 0)
                    throw std::invalid_argument("Named workspace alignment must be a positive power of two");
                const size_t padding = buffer.alignment - 1;
                if (size > std::numeric_limits<size_t>::max() - padding)
                    throw std::overflow_error("Aligned workspace extent overflows");
                const size_t aligned = (size + padding) & ~padding;
                if (aligned > std::numeric_limits<size_t>::max() - total)
                    throw std::overflow_error("Aligned workspace byte sum overflows");
                total += aligned;
                continue;
            }
            size_t alignment = 1;
            for (const auto *member : members)
            {
                if (member->alignment == 0 || (member->alignment & (member->alignment - 1)) != 0)
                    throw std::invalid_argument("Named workspace alignment must be a positive power of two");
                alignment = std::max(alignment, member->alignment);
            }
            const size_t capacity = maximumSimultaneousCliqueWeight(members, align);
            const size_t padding = alignment - 1;
            if (capacity > std::numeric_limits<size_t>::max() - padding)
                throw std::overflow_error("Aligned workspace extent overflows");
            const size_t aligned_capacity = (capacity + padding) & ~padding;
            if (aligned_capacity > std::numeric_limits<size_t>::max() - total)
                throw std::overflow_error("Aligned workspace byte sum overflows");
            total += aligned_capacity;
        }
        return total;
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
