/**
 * @file HostMemoryCapacity.cpp
 * @brief Canonical host/NUMA memory observation implementation.
 *
 * The implementation intentionally performs one read per observation and
 * derives every published field from those same bytes.  This prevents a
 * capacity decision from mixing totals and availability sampled at different
 * points in a rapidly changing model-load lifecycle.
 */

#include "HostMemoryCapacity.h"
#include "utils/NUMATopology.h"
#include <stdexcept>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <limits>
#include <numa.h>
#include <sstream>
#include <string>
#include <string_view>
#include <unistd.h>
#include <utility>
#include <vector>

namespace llaminar2
{
    namespace
    {
        /** @brief Saturating byte addition for kernel counters. */
        [[nodiscard]] std::size_t saturatedAdd(
            std::size_t left,
            std::size_t right) noexcept
        {
            if (right > std::numeric_limits<std::size_t>::max() - left)
                return std::numeric_limits<std::size_t>::max();
            return left + right;
        }

        /** @brief Convert a kernel memory-info value to bytes without wrap. */
        [[nodiscard]] std::size_t valueToBytes(
            std::uint64_t value,
            const std::string &unit) noexcept
        {
            const std::uint64_t multiplier =
                unit.empty() ? 1ULL : unit == "kB" ? 1024ULL : 0ULL;
            if (multiplier == 0ULL ||
                value > std::numeric_limits<std::size_t>::max() / multiplier)
            {
                return 0;
            }
            return static_cast<std::size_t>(value * multiplier);
        }

        /** @brief Read a small kernel text file completely. */
        [[nodiscard]] std::string readTextFile(const std::string &path)
        {
            std::ifstream stream(path);
            if (!stream.is_open())
                return {};
            return std::string(
                std::istreambuf_iterator<char>(stream),
                std::istreambuf_iterator<char>());
        }

        /** @brief Parse one node id token; false for empty or non-digit text. */
        bool parseNodeId(std::string_view token, int &node) noexcept
        {
            if (token.empty() ||
                !std::all_of(token.begin(), token.end(),
                    [](unsigned char ch) { return std::isdigit(ch); }))
                return false;
            unsigned long long value = 0;
            for (const char ch : token)
            {
                value = value * 10ULL + static_cast<unsigned>(ch - '0');
                if (value > static_cast<unsigned long long>(std::numeric_limits<int>::max()))
                    return false;
            }
            node = static_cast<int>(value);
            return true;
        }

        /** @brief Finalize the one conservative admission-memory definition. */
        void finalizeObservation(
            HostMemoryCapacityObservation &observation,
            bool saw_file_lru,
            std::size_t dirty_bytes,
            std::size_t writeback_bytes,
            std::optional<std::size_t> held_active_bytes) noexcept
        {
            std::size_t available = observation.free_bytes;
            if (saw_file_lru)
            {
                /*
                 * Linux classifies regular filesystem-backed folios on the file
                 * LRU and swap-backed tmpfs/shmem folios on the anonymous LRU.
                 * Inactive(file) and Active(file) therefore already exclude
                 * non-discardable tmpfs pages (and mlocked/unevictable pages
                 * live on the Unevictable LRU). Subtracting Shmem would
                 * double-charge ramdisk pages and collapse admission to raw
                 * MemFree under a large tmpfs model.
                 *
                 * Repeated reads of container binaries/libraries/models promote
                 * clean page cache from Inactive(file) to Active(file). Admit
                 * 100% of Inactive(file) and, of clean Active(file) (excluding
                 * Dirty + Writeback), what the caller does not name as held, at
                 * least 50%. Without that evidence admit 50%. Never let
                 * active-file credit exceed kernel MemAvailable when reported.
                 */
                const std::size_t base_available = saturatedAdd(
                    observation.free_bytes,
                    observation.inactive_file_bytes);
                available = base_available;
                if (observation.active_file_bytes > 0)
                {
                    const std::size_t non_reclaimable_file =
                        saturatedAdd(dirty_bytes, writeback_bytes);
                    const std::size_t clean_active_file =
                        observation.active_file_bytes > non_reclaimable_file
                            ? observation.active_file_bytes - non_reclaimable_file
                            : 0;
                    const std::size_t reclaimable_active_file = held_active_bytes
                        ? clean_active_file - std::min(clean_active_file, *held_active_bytes) : 0;
                    available = saturatedAdd(available, std::max(clean_active_file / 2, reclaimable_active_file));
                    if (observation.kernel_available_bytes > 0)
                    {
                        const std::size_t upper = std::max(
                            base_available,
                            observation.kernel_available_bytes);
                        available = std::min(available, upper);
                    }
                }
            }
            else if (observation.kernel_available_bytes > 0)
            {
                // Older/non-NUMA views without LRU detail retain the kernel's
                // own availability estimate instead of falling back to total.
                available = observation.kernel_available_bytes;
            }

            observation.admission_available_bytes =
                observation.total_bytes > 0
                    ? std::min(available, observation.total_bytes)
                    : 0;
        }
    } // namespace

    std::optional<std::size_t> parseNodeReserveBytes(
        std::string_view zoneinfo, int numa_node, std::size_t page_bytes)
    {
        // "Node 0, zone   Normal" opens the lines of a zone; "  pages free     280343", "        low      76944" and
        // "        protection: (0, 0, 255985, 255985, 255985)" are some of them.
        std::istringstream lines(std::string{zoneinfo});
        std::optional<std::size_t> bytes;
        std::size_t free = 0, low = 0;
        bool own = false, counted = false;
        const auto closeZone = [&](std::size_t protection) {
            // Ordinary allocations leave the protected pages of a lower zone alone. They are only missing when they are free.
            bytes = saturatedAdd(bytes.value_or(0), (low + std::min(free - std::min(free, low), protection)) * page_bytes);
        };
        for (std::string line; std::getline(lines, line);)
        {
            std::istringstream words(line);
            std::string name;
            words >> name;
            if (name == "Node")
            {
                if (own && counted) closeZone(0); // A kernel that prints no protection.
                int node = -1;
                own = static_cast<bool>(words >> node) && node == numa_node;
                counted = false;
                free = low = 0;
            }
            if (!own) continue;
            if (std::string field; name == "pages" && words >> field && field == "free") (void)(words >> free);
            else if (name == "low") counted = static_cast<bool>(words >> low);
            else if (name == "protection:" && counted)
            {
                std::ranges::replace_if(line, [](unsigned char c) { return !std::isdigit(c); }, ' ');
                std::istringstream zones(line);
                std::size_t protection = 0;
                for (std::size_t pages = 0; zones >> pages;) protection = std::max(protection, pages);
                closeZone(protection);
                counted = false;
            }
        }
        if (own && counted) closeZone(0);
        return bytes;
    }

    HostMemoryCapacityObservation parseLinuxHostMemoryInfo(
        std::string_view text, std::optional<std::size_t> reserve_bytes)
    {
        HostMemoryCapacityObservation observation;
        bool saw_file_lru = false;
        std::size_t dirty_bytes = 0;
        std::size_t writeback_bytes = 0;
        std::optional<std::size_t> mapped_bytes;
        std::istringstream lines(std::string{text});
        std::string line;
        while (std::getline(lines, line))
        {
            const std::size_t colon = line.find(':');
            if (colon == std::string::npos)
                continue;

            // NUMA sysfs prepends "Node N "; the final whitespace-delimited
            // token before ':' is the same canonical field name as /proc.
            const std::string prefix = line.substr(0, colon);
            const std::size_t field_start = prefix.find_last_of(" \t");
            const std::string field =
                field_start == std::string::npos
                    ? prefix
                    : prefix.substr(field_start + 1);

            std::istringstream value_stream(line.substr(colon + 1));
            std::uint64_t value = 0;
            std::string unit;
            if (!(value_stream >> value))
                continue;
            (void)(value_stream >> unit);
            const std::size_t bytes = valueToBytes(value, unit);

            if (field == "MemTotal")
                observation.total_bytes = bytes;
            else if (field == "MemFree")
                observation.free_bytes = bytes;
            else if (field == "MemAvailable")
                observation.kernel_available_bytes = bytes;
            else if (field == "Inactive(file)")
            {
                observation.inactive_file_bytes = bytes;
                saw_file_lru = true;
            }
            else if (field == "Active(file)")
            {
                observation.active_file_bytes = bytes;
                saw_file_lru = true;
            }
            else if (field == "Dirty")
                dirty_bytes = bytes;
            else if (field == "Writeback")
                writeback_bytes = bytes;
            else if (field == "Mapped")
                mapped_bytes = bytes;
            else if (field == "Shmem")
                observation.shared_memory_bytes = bytes;
        }

        finalizeObservation(
            observation,
            saw_file_lru,
            dirty_bytes,
            writeback_bytes,
            // Another process may be using the mapped pages.
            reserve_bytes && mapped_bytes
                ? std::optional(saturatedAdd(*reserve_bytes, *mapped_bytes)) : std::nullopt);
        return observation;
    }

    HostMemoryCapacityObservation observeNUMAMemoryCapacity(int numa_node)
    {
        if (numa_node < 0)
            return {};

        const std::string path =
            "/sys/devices/system/node/node" +
            std::to_string(numa_node) + "/meminfo";
        const long page_bytes = ::sysconf(_SC_PAGESIZE);
        auto observation = parseLinuxHostMemoryInfo(readTextFile(path), page_bytes > 0
            ? parseNodeReserveBytes(readTextFile("/proc/zoneinfo"), numa_node, static_cast<std::size_t>(page_bytes)) : std::nullopt);
        if (observation.valid())
            return observation;

        // A kernel without NUMA support exposes no node directory at all: the
        // single implicit node 0 owns the whole machine's memory.
        if (nonNUMAKernelSingleNode(numa_node))
            return observeSystemMemoryCapacity();

        if (numa_available() < 0)
            return {};
        long long free_bytes = 0;
        const long long total_bytes =
            numa_node_size64(numa_node, &free_bytes);
        if (total_bytes <= 0)
            return {};
        observation.total_bytes = static_cast<std::size_t>(total_bytes);
        observation.free_bytes =
            free_bytes > 0 ? static_cast<std::size_t>(free_bytes) : 0;
        observation.admission_available_bytes = std::min(
            observation.free_bytes,
            observation.total_bytes);
        return observation;
    }

    HostMemoryCapacityObservation observeSystemMemoryCapacity()
    {
        return parseLinuxHostMemoryInfo(readTextFile("/proc/meminfo"));
    }

    std::string MemoryGroupAvailability::refusal(std::size_t planned, std::size_t ranks) const
    {
        const std::size_t spare = ranks * kUnplannedHostBytesPerRank;
        if (limit != Limit::Bytes || (planned <= bytes && spare <= bytes - planned)) return {};
        return "The ranks of this host plan " + std::to_string(planned) + " bytes of host memory and need " + std::to_string(spare) +
               " beyond the plan, and the memory control group of this rank still allows " + std::to_string(bytes) +
               ". The check takes all " + std::to_string(ranks) + " ranks of the host for members of this one group; ranks with limits of their own are refused here although they may fit";
    }

    MemoryGroupAvailability parseMemoryGroupAvailability(
        std::string_view limit, std::string_view usage, std::string_view stat)
    {
        const auto number = [](std::string_view text) -> std::optional<std::size_t>
        {
            std::istringstream stream{std::string(text)};
            std::size_t value = 0;
            if (!(stream >> value)) return std::nullopt;
            return value;
        };
        const auto most = number(limit), used = number(usage);
        // Version 1 writes the largest page-aligned number for "no limit", version 2 the word "max".
        if (limit.starts_with("max") || (most && *most >= std::size_t{1} << 62)) return {.limit = MemoryGroupAvailability::Limit::None};
        if (!most || !used) return {};
        std::istringstream lines{std::string(stat)};
        std::size_t cache = 0, all_cache = 0, value = 0;
        bool hierarchical = false;
        for (std::string name; lines >> name >> value;)
        {
            if (name == "inactive_file" || name == "active_file") cache = saturatedAdd(cache, value);
            if (name == "total_inactive_file" || name == "total_active_file")
            {
                all_cache = saturatedAdd(all_cache, value);
                hierarchical = true;
            }
        }
        const std::size_t held = *used - std::min(*used, hierarchical ? all_cache : cache);
        return {.limit = MemoryGroupAvailability::Limit::Bytes, .bytes = *most - std::min(*most, held)};
    }

    MemoryGroupAvailability observeMemoryGroupAvailability(const std::filesystem::path &mount, std::string_view groups)
    {
        // A line is "ID:CONTROLLERS:PATH". Version 2 has ID 0 and no controllers; version 1 joins several with commas.
        std::optional<std::string> memory, unified;
        std::istringstream lines{std::string(groups)};
        for (std::string line; std::getline(lines, line);)
        {
            const auto first = line.find(':'), second = first == std::string::npos ? first : line.find(':', first + 1);
            if (second == std::string::npos) continue;
            const auto controllers = "," + line.substr(first + 1, second - first - 1) + ",";
            if (line.starts_with("0::")) unified = line.substr(second + 1);
            else if (controllers.find(",memory,") != std::string::npos) memory = line.substr(second + 1);
        }
        const auto read = [&](bool version2, const std::filesystem::path &group)
        {
            const auto text = [&](const char *name) { return readTextFile((group / name).string()); };
            return version2 ? parseMemoryGroupAvailability(text("memory.max"), text("memory.current"), text("memory.stat"))
                            : parseMemoryGroupAvailability(text("memory.limit_in_bytes"), text("memory.usage_in_bytes"), text("memory.stat"));
        };
        using Limit = MemoryGroupAvailability::Limit;
        const auto smallest = [&](bool version2, const std::filesystem::path &root, const std::string &path)
        {
            const auto relative = std::filesystem::path(path).relative_path();
            // A group outside the namespace of the process begins with "..".
            const bool inside = std::ranges::none_of(relative, [](const auto &part) { return part == ".."; });
            std::error_code error;
            auto group = inside && std::filesystem::is_directory(root / relative, error) ? relative : std::filesystem::path{};
            auto least = read(version2, root / group);
            while (!group.empty())
            {
                group = group.parent_path();
                const auto above = read(version2, root / group);
                // The root of a host has no counters in version 2, so an unreadable group says nothing about the others.
                if (above.limit == Limit::Bytes && (least.limit != Limit::Bytes || above.bytes < least.bytes)) least = above;
                if (above.limit == Limit::None && least.limit == Limit::Unreadable) least = above;
            }
            return least;
        };
        if (memory) return smallest(false, mount / "memory", *memory);
        if (unified) return smallest(true, mount, *unified);
        const auto root = read(true, mount);
        return root.limit == Limit::Unreadable ? read(false, mount / "memory") : root;
    }

    MemoryGroupAvailability observeMemoryGroupAvailability()
    {
        return observeMemoryGroupAvailability("/sys/fs/cgroup", readTextFile("/proc/self/cgroup"));
    }

    std::size_t integratedAcceleratorPoolAvailableBytes(
        const HostMemoryCapacityObservation &pool, std::size_t device_total_bytes)
    {
        if (!pool.valid() || device_total_bytes == 0)
            throw std::runtime_error(
                "Integrated accelerator capacity is unobservable: its host memory pool has no valid observation");
        // The pool figure already caps itself at the pool total; the device
        // total additionally bounds what this accelerator can address.
        return std::min(pool.admission_available_bytes, device_total_bytes);
    }

    HostMemoryCapacityObservation observeIntegratedAcceleratorPool(int numa_node)
    {
        // Only the sysfs node view carries reclaimable-cache evidence; the
        // libnuma path of observeNUMAMemoryCapacity reports raw MemFree, the
        // very under-count this observation exists to remove.
        if (numa_node >= 0)
        {
            auto node = parseLinuxHostMemoryInfo(readTextFile(
                "/sys/devices/system/node/node" + std::to_string(numa_node) + "/meminfo"));
            if (node.valid())
                return node;
        }
        // A node-less accelerator is attributable to the machine-wide view
        // only when the host is one memory domain.
        if (NUMATopology::observedNodeCount() > 1)
            throw std::runtime_error(
                "Integrated accelerator on NUMA node " + std::to_string(numa_node) +
                " has no node memory observation on a multi-node host");
        return observeSystemMemoryCapacity();
    }
    AllowedMemoryNodesObservation parseProcessAllowedMemoryNodes(
        std::string_view status_text)
    {
        AllowedMemoryNodesObservation observation;
        constexpr std::string_view field = "Mems_allowed_list:";
        std::istringstream lines(std::string{status_text});
        std::string line;
        while (std::getline(lines, line))
        {
            const std::size_t found = line.find(field);
            if (found == std::string::npos)
                continue;
            const std::string list = line.substr(found + field.size());
            std::vector<int> ids;
            std::size_t begin = 0;
            while (begin <= list.size())
            {
                const std::size_t comma = list.find(',', begin);
                const std::size_t end =
                    comma == std::string::npos ? list.size() : comma;
                std::string piece = list.substr(begin, end - begin);
                piece.erase(0, piece.find_first_not_of(" \t"));
                piece.erase(piece.find_last_not_of(" \t") + 1);
                if (!piece.empty())
                {
                    const std::size_t dash = piece.find('-');
                    int first = 0;
                    int last = 0;
                    if (dash == std::string::npos)
                    {
                        if (!parseNodeId(piece, last))
                            return {}; // Malformed: keep Unknown.
                        first = last;
                    }
                    else
                    {
                        if (piece.find('-', dash + 1) != std::string::npos ||
                            !parseNodeId(piece.substr(0, dash), first) ||
                            !parseNodeId(piece.substr(dash + 1), last) ||
                            last < first)
                        {
                            return {}; // Malformed or reversed range: Unknown.
                        }
                        // A real machine has a handful of memory nodes; a
                        // huge range is malformed input, not a topology.
                        if (static_cast<unsigned>(last - first) > 65535u)
                            return {};
                    }
                    for (int node = first; node <= last; ++node)
                        ids.push_back(node);
                }
                if (comma == std::string::npos)
                    break;
                begin = comma + 1;
            }
            // A field present with zero id pieces is the parsed EMPTY set;
            // only a missing field or a malformed piece stays Unknown.
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            observation.nodes = std::move(ids);
            observation.outcome = observation.nodes.empty()
                ? AllowedMemoryNodesOutcome::Empty
                : AllowedMemoryNodesOutcome::Parsed;
            return observation;
        }
        return observation; // Field absent: Unknown, not an empty set.
    }

    AllowedMemoryNodesObservation observeProcessAllowedMemoryNodes(
        std::string_view status_path)
    {
        return parseProcessAllowedMemoryNodes(readTextFile(std::string(status_path)));
    }

    bool isProcessMemoryNodeAllowed(
        const AllowedMemoryNodesObservation &allowed,
        int memory_node) noexcept
    {
        // A negative node is the aggregate, intentionally unbound CPU backend
        // (resolveCPUBackendNUMANode returns -1 when nothing is node-bound).
        // It binds no memory anywhere, so no process restriction applies to
        // it whatever the observation: Parsed, Empty or Unknown. Only exact
        // NUMA-bound endpoints (node >= 0) are tested against the set.
        if (memory_node < 0)
            return true;
        if (allowed.outcome == AllowedMemoryNodesOutcome::Unknown)
            return true; // Unchanged behaviour: nothing parsed, nothing enforced.
        if (allowed.outcome == AllowedMemoryNodesOutcome::Empty)
            return false; // Every NUMA-bound endpoint is disallowed.
        return std::binary_search(
            allowed.nodes.begin(), allowed.nodes.end(), memory_node);
    }

    std::string describeAllowedMemoryNodes(
        const AllowedMemoryNodesObservation &allowed)
    {
        if (allowed.outcome == AllowedMemoryNodesOutcome::Unknown)
            return "unknown";
        if (allowed.outcome == AllowedMemoryNodesOutcome::Empty)
            return "none";
        std::ostringstream os;
        bool first_range = true;
        for (std::size_t index = 0; index < allowed.nodes.size();)
        {
            const int first = allowed.nodes[index];
            int last = first;
            while (index + 1 < allowed.nodes.size() &&
                   allowed.nodes[index + 1] == last + 1)
            {
                ++index;
                last = allowed.nodes[index];
            }
            if (!first_range)
                os << ',';
            first_range = false;
            if (first == last) os << first;
            else os << first << '-' << last;
            ++index;
        }
        return os.str();
    }

    std::string memoryNodeRestrictionReason(
        const AllowedMemoryNodesObservation &allowed,
        int requested_node)
    {
        if (isProcessMemoryNodeAllowed(allowed, requested_node))
            return {};
        std::ostringstream os;
        os << "CPU endpoint requires memory node " << requested_node
           << ", but this process is ";
        if (allowed.outcome == AllowedMemoryNodesOutcome::Empty)
            os << "allowed to allocate on no memory node";
        else
            os << "allowed to allocate only on memory node(s) "
               << describeAllowedMemoryNodes(allowed);
        os << " (memory-node restriction of this process, e.g. a cpuset); "
           << "the endpoint cannot be installed";
        return os.str();
    }
} // namespace llaminar2
