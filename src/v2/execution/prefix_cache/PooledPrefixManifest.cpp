/**
 * @file PooledPrefixManifest.cpp
 * @brief Manifest codec and producer identity of durable pooled prefixes.
 */
#include "execution/prefix_cache/PooledPrefixManifest.h"

#include "execution/prefix_cache/BlockHash.h"
#include "utils/CPUFeatures.h"

#include <algorithm>
#include <cstring>
#include <type_traits>

#if defined(__linux__)
#include <elf.h>
#include <link.h>
#endif

namespace llaminar2
{
namespace
{
/** @brief Fixed fields: identities, time, intent and the three counts. */
constexpr std::size_t kFixedBytes = 8 * 8;
constexpr std::size_t kExtentBytes = 5 * 8;

struct Writer
{
    std::vector<std::byte> bytes;
    void put(std::uint64_t value)
    {
        const auto at = bytes.size();
        bytes.resize(at + sizeof(value));
        std::memcpy(bytes.data() + at, &value, sizeof(value));
    }
    void put(const std::vector<std::int32_t> &values)
    {
        const auto at = bytes.size();
        bytes.resize(at + values.size() * sizeof(std::int32_t));
        if (!values.empty()) std::memcpy(bytes.data() + at, values.data(), values.size() * sizeof(std::int32_t));
    }
};

struct Reader
{
    std::span<const std::byte> bytes;
    std::uint64_t word()
    {
        std::uint64_t value;
        std::memcpy(&value, bytes.data(), sizeof(value));
        bytes = bytes.subspan(sizeof(value));
        return value;
    }
    std::vector<std::int32_t> list(std::size_t count)
    {
        std::vector<std::int32_t> values(count);
        if (count) std::memcpy(values.data(), bytes.data(), count * sizeof(std::int32_t));
        bytes = bytes.subspan(count * sizeof(std::int32_t));
        return values;
    }
};

#if defined(__linux__)
/** @brief GNU build ID of the loaded module that contains this function. */
struct BuildIdQuery
{
    std::uintptr_t address;
    std::uint64_t hash = 0;
};
int findBuildId(dl_phdr_info *info, std::size_t, void *data)
{
    auto &query = *static_cast<BuildIdQuery *>(data);
    bool contains = false;
    for (int i = 0; i < info->dlpi_phnum; ++i)
    {
        const auto &segment = info->dlpi_phdr[i];
        const auto first = info->dlpi_addr + segment.p_vaddr;
        contains |= segment.p_type == PT_LOAD && query.address >= first && query.address < first + segment.p_memsz;
    }
    if (!contains) return 0;
    for (int i = 0; i < info->dlpi_phnum; ++i)
    {
        const auto &segment = info->dlpi_phdr[i];
        if (segment.p_type != PT_NOTE) continue;
        const auto align = segment.p_align == 8 ? std::size_t{8} : std::size_t{4};
        const auto round = [&](std::size_t n) { return (n + align - 1) / align * align; };
        const auto *cursor = reinterpret_cast<const std::byte *>(info->dlpi_addr + segment.p_vaddr);
        const auto *end = cursor + segment.p_memsz;
        while (cursor + sizeof(ElfW(Nhdr)) <= end)
        {
            ElfW(Nhdr) note;
            std::memcpy(&note, cursor, sizeof(note));
            const auto *name = cursor + sizeof(note);
            const auto *body = name + round(note.n_namesz);
            const auto *next = body + round(note.n_descsz);
            if (next > end) break;
            if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 && !std::memcmp(name, "GNU", 4))
            {
                query.hash = hashPrefixBytes(body, note.n_descsz);
                return 1;
            }
            cursor = next;
        }
    }
    return 1; // The right module has no build ID: the producer is unproved.
}
#endif
} // namespace

std::uint64_t prefixProducerIdentity()
{
#if defined(__linux__)
    static const std::uint64_t build = [] {
        BuildIdQuery query{reinterpret_cast<std::uintptr_t>(&findBuildId)};
        dl_iterate_phdr(findBuildId, &query);
        return query.hash;
    }();
    if (!build) return 0;
    const std::uint64_t words[] = {build, static_cast<std::uint64_t>(activeISALevel())};
    return hashPrefixBytes(words, sizeof(words));
#else
    return 0;
#endif
}

std::size_t PooledPrefixManifest::sectionBytes(std::size_t tokens, std::size_t checkpoints,
    std::size_t extents) noexcept
{
    return PagedKVSectionHeader::kBytes + kFixedBytes + (tokens + checkpoints) * sizeof(std::int32_t) +
        extents * kExtentBytes;
}

PagedKVSection PooledPrefixManifest::section(std::uint64_t trust_domain, std::uint64_t ancestry) const
{
    Writer out;
    out.bytes.reserve(sectionBytes(tokens.size(), checkpoints.size(), extents.size()));
    out.put(producer);
    out.put(layer_map_identity);
    out.put(written_seconds);
    out.put(static_cast<std::uint64_t>(intent.cls));
    out.put(intent.priority_seconds);
    out.put(tokens.size());
    out.put(checkpoints.size());
    out.put(extents.size());
    out.put(tokens);
    out.put(checkpoints);
    for (const auto &extent : extents)
    {
        out.put(extent.generation);
        out.put(extent.namespace_id);
        out.put(extent.digest);
        out.put(extent.bytes);
        out.put(static_cast<std::uint64_t>(static_cast<std::uint32_t>(extent.layer)) |
            static_cast<std::uint64_t>(static_cast<std::uint8_t>(extent.part)) << 32 |
            static_cast<std::uint64_t>(extent.kind) << 40 |
            static_cast<std::uint64_t>(extent.role) << 56);
    }
    return PagedKVSection::manifest(std::move(out.bytes), tokens.size(), trust_domain, ancestry);
}

std::optional<PooledPrefixManifest> PooledPrefixManifest::parse(const PagedKVSection &section)
{
    const auto body = section.body();
    if (section.header().kind != PagedKVSectionKind::RecordManifest || body.size() < kFixedBytes)
        return std::nullopt;
    Reader in{body};
    PooledPrefixManifest result;
    result.producer = in.word();
    result.layer_map_identity = in.word();
    result.written_seconds = in.word();
    const auto cls = in.word(), priority = in.word();
    const auto tokens = in.word(), checkpoints = in.word(), extents = in.word();
    // Bound each count by the body before any product can overflow.
    if (tokens != section.header().boundary || !tokens || tokens > body.size() ||
        checkpoints > body.size() || !extents || extents > body.size() ||
        sectionBytes(tokens, checkpoints, extents) != PagedKVSectionHeader::kBytes + body.size())
        return std::nullopt;
    // Only a priority that a client can request is a valid stored one.
    for (const char *value : {"", "in_memory", "30m", "12h", "24h"})
        if (const auto known = RetentionClassMap::forValue(value);
            known && static_cast<std::uint64_t>(known->cls) == cls && known->priority_seconds == priority)
            result.intent = *known;
    if (static_cast<std::uint64_t>(result.intent.cls) != cls || result.intent.priority_seconds != priority)
        return std::nullopt;
    result.tokens = in.list(tokens);
    result.checkpoints = in.list(checkpoints);
    for (std::size_t i = 0; i < result.checkpoints.size(); ++i)
        if (result.checkpoints[i] <= (i ? result.checkpoints[i - 1] : 0) ||
            static_cast<std::uint64_t>(result.checkpoints[i]) > tokens)
            return std::nullopt;
    result.extents.reserve(extents);
    for (std::uint64_t i = 0; i < extents; ++i)
    {
        PagedKVArchiveExtentKey key;
        key.generation = in.word();
        key.namespace_id = in.word();
        key.digest = in.word();
        key.bytes = in.word();
        const auto identity = in.word();
        key.layer = static_cast<std::int32_t>(static_cast<std::uint32_t>(identity));
        key.part = static_cast<std::uint8_t>(identity >> 32);
        key.kind = static_cast<PagedKVSectionKind>(static_cast<std::uint16_t>(identity >> 40));
        key.role = static_cast<PagedKVPageRole>(static_cast<std::uint8_t>(identity >> 56));
        result.extents.push_back(key);
    }
    return result;
}
} // namespace llaminar2
