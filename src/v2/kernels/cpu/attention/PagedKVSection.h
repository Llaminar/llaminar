/**
 * @file PagedKVSection.h
 * @brief Typed section envelope of a prefix record: one header, one native body.
 *
 * A prefix record is a set of sections that together restore a request's
 * state at one token boundary. Every section carries the same fixed
 * little-endian header and a body in its kind's native form, never
 * transcoded:
 *
 *  - AttentionPages: the attention rows of one global layer and page role,
 *    as one PagedKVArchive serialization (codec in the archive's meta).
 *  - RecurrentState: one global recurrent layer's state at exactly the
 *    boundary, in the recurrent codec's own packed form (the encoding and
 *    arithmetic identity are in the header so a reader refuses a foreign
 *    form before parsing the body).
 *  - TerminalRow: the terminal state of the boundary for first-token
 *    sampling without a forward.
 *
 * A boundary is restored all-or-none: every section it needs must be
 * present and valid. Only AttentionPages bodies may be sliced or
 * concatenated (by the archive); the other kinds are indivisible.
 *
 * Header layout, 64 bytes: magic u64 ("LLKVSEC1"), version u16, kind u16,
 * role u8, three zero bytes, layer i32, encoding u32, arithmetic_id u64,
 * boundary u64, trust_domain u64, ancestry_id u64, body_bytes u64.
 */
#pragma once
#include "kernels/CPUGDNStateLayout.h"
#include "kernels/cpu/attention/PagedKVArchive.h"
#include "kernels/kvcache/PagedKVPageRole.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace llaminar2
{
/** @brief What a section restores. The values are part of the on-disk format. */
enum class PagedKVSectionKind : std::uint16_t
{
    AttentionPages = 1, ///< Attention rows of one layer and role (a PagedKVArchive body).
    RecurrentState = 2, ///< One recurrent layer's state at exactly the boundary.
    TerminalRow = 3,    ///< Terminal state of the boundary for first-token sampling.
    RecordManifest = 4, ///< Tokens and extent list of one complete prefix record.
};

/** @brief Fixed section header; equal headers describe the same section. */
struct PagedKVSectionHeader
{
    static constexpr std::uint64_t kMagic = 0x31434553564B4C4CULL; // "LLKVSEC1" in memory order.
    static constexpr std::uint16_t kVersion = 1;
    static constexpr std::size_t kBytes = 64;

    PagedKVSectionKind kind = PagedKVSectionKind::AttentionPages;
    PagedKVPageRole role = PagedKVPageRole::Main;
    int layer = -1;                 ///< Global model layer index (not the pool's layer ordinal); -1 = one untyped whole-record attention section.
    std::uint32_t encoding = 0;     ///< KVStorageFormat for attention; the recurrent codec's encoding.
    std::uint64_t arithmetic_id = 0; ///< Zero for attention; the recurrent arithmetic identity.
    std::uint64_t boundary = 0;     ///< Token boundary the record restores.
    std::uint64_t trust_domain = 0;
    std::uint64_t ancestry_id = 0;
    std::uint64_t body_bytes = 0;
    bool operator==(const PagedKVSectionHeader &) const = default;
};

/** @brief FNV-1a 64 over @p bytes, the identity hash of section metadata. */
inline std::uint64_t pagedKVSectionFnv1a(std::span<const std::byte> bytes) noexcept
{
    std::uint64_t hash = 1469598103934665603ULL;
    for (const auto byte : bytes)
        hash = (hash ^ static_cast<std::uint64_t>(byte)) * 1099511628211ULL;
    return hash;
}

/** @brief Arithmetic identity of a recurrent codec: FNV-1a 64 over its exact name bytes, no terminator. */
inline std::uint64_t pagedKVArithmeticId(std::string_view arithmetic) noexcept
{
    return pagedKVSectionFnv1a(std::as_bytes(std::span(arithmetic.data(), arithmetic.size())));
}

/**
 * @brief Identity of a participant's layer map, stored with every record.
 *
 * Hashes the attention list and then the recurrent list, each in the
 * participant's own order and preceded by its count, every value a
 * little-endian int32. A reordered map with the same members differs.
 */
inline std::uint64_t pagedKVLayerMapIdentity(std::span<const int> attention_layers,
    std::span<const int> recurrent_layers)
{
    std::vector<std::byte> bytes;
    bytes.reserve(4 * (2 + attention_layers.size() + recurrent_layers.size()));
    const auto put = [&](std::int64_t value) {
        if (value < INT32_MIN || value > INT32_MAX)
            throw std::invalid_argument("Layer map value is outside int32");
        const auto word = static_cast<std::uint32_t>(static_cast<std::int32_t>(value));
        for (int shift = 0; shift < 32; shift += 8)
            bytes.push_back(static_cast<std::byte>((word >> shift) & 0xFFu));
    };
    put(static_cast<std::int64_t>(attention_layers.size()));
    for (const int layer : attention_layers) put(layer);
    put(static_cast<std::int64_t>(recurrent_layers.size()));
    for (const int layer : recurrent_layers) put(layer);
    return pagedKVSectionFnv1a(bytes);
}

/** @brief One immutable section: a validated header and its native body. */
class PagedKVSection final
{
public:
    /** @brief Wrap one attention archive as the section of @p layer (-1: untyped) and @p role at @p boundary. */
    static PagedKVSection attention(const PagedKVArchive &archive, int layer, PagedKVPageRole role,
        std::uint64_t boundary)
    {
        if (archive.empty() || layer < -1)
            throw std::invalid_argument("An attention section needs a nonempty archive and a layer");
        PagedKVSectionHeader header;
        header.kind = PagedKVSectionKind::AttentionPages;
        header.role = role;
        header.layer = layer;
        header.encoding = static_cast<std::uint32_t>(archive.meta().format);
        header.boundary = boundary;
        header.trust_domain = archive.meta().trust_domain;
        header.ancestry_id = archive.meta().ancestry_id;
        auto body = archive.serialize();
        header.body_bytes = body.size();
        return PagedKVSection(header, std::move(body));
    }

    /** @brief Native terminal FP32 vocabulary row, never sampler state.
     * The final model layer is identified by its role, not an attention ordinal. */
    static PagedKVSection terminal(std::span<const float> logits, std::uint64_t boundary,
        std::uint64_t trust_domain, std::uint64_t ancestry)
    {
        const auto bytes = std::as_bytes(logits);
        PagedKVSectionHeader header{
            .kind = PagedKVSectionKind::TerminalRow,
            .role = PagedKVPageRole::Main,
            .layer = 0,
            .encoding = static_cast<std::uint32_t>(KVStorageFormat::FP32),
            .arithmetic_id = pagedKVArithmeticId("cpu-terminal-logits-fp32-v1"),
            .boundary = boundary, .trust_domain = trust_domain, .ancestry_id = ancestry,
            .body_bytes = bytes.size()};
        return fromParts(header, {bytes.begin(), bytes.end()});
    }

    /** @brief Description of one complete record; its body codec is PooledPrefixManifest. */
    static PagedKVSection manifest(std::vector<std::byte> body, std::uint64_t boundary,
        std::uint64_t trust_domain, std::uint64_t ancestry)
    {
        PagedKVSectionHeader header{
            .kind = PagedKVSectionKind::RecordManifest,
            .role = PagedKVPageRole::Main,
            .layer = 0,
            .encoding = 0,
            .arithmetic_id = pagedKVArithmeticId("pooled-prefix-record-v1"),
            .boundary = boundary, .trust_domain = trust_domain, .ancestry_id = ancestry,
            .body_bytes = body.size()};
        return fromParts(header, std::move(body));
    }

    /** @brief Build a section of any kind from its header and native body (sizes must agree). */
    static PagedKVSection fromParts(PagedKVSectionHeader header, std::vector<std::byte> body)
    {
        if (header.layer < -1 || header.body_bytes != body.size() || body.empty())
            throw std::invalid_argument("A section needs a layer and a nonempty body of the declared size");
        validateKind(header, body);
        return PagedKVSection(header, std::move(body));
    }

    /** @brief Parse a serialized section, checking the header before exposing the body. */
    static PagedKVSection parse(std::span<const std::byte> bytes)
    {
        if (bytes.size() < PagedKVSectionHeader::kBytes)
            throw std::invalid_argument("Prefix section is shorter than its header");
        std::size_t offset = 0;
        const auto read = [&](auto &value) {
            std::memcpy(&value, bytes.data() + offset, sizeof(value));
            offset += sizeof(value);
        };
        std::uint64_t magic = 0;
        std::uint16_t version = 0, kind = 0;
        std::uint8_t role = 0, reserved[3] = {};
        PagedKVSectionHeader header;
        read(magic);
        read(version);
        read(kind);
        read(role);
        read(reserved);
        read(header.layer);
        read(header.encoding);
        read(header.arithmetic_id);
        read(header.boundary);
        read(header.trust_domain);
        read(header.ancestry_id);
        read(header.body_bytes);
        if (magic != PagedKVSectionHeader::kMagic || version != PagedKVSectionHeader::kVersion)
            throw std::invalid_argument("Prefix section has an unknown magic or version");
        if (reserved[0] || reserved[1] || reserved[2])
            throw std::invalid_argument("Prefix section reserved header bytes are not zero");
        if (role > static_cast<std::uint8_t>(PagedKVPageRole::Shifted))
            throw std::invalid_argument("Prefix section has an unknown page role");
        header.kind = static_cast<PagedKVSectionKind>(kind);
        header.role = static_cast<PagedKVPageRole>(role);
        if (header.body_bytes != bytes.size() - PagedKVSectionHeader::kBytes)
            throw std::invalid_argument("Prefix section body length does not match its header");
        std::vector<std::byte> body(bytes.begin() + static_cast<std::ptrdiff_t>(PagedKVSectionHeader::kBytes),
            bytes.end());
        return fromParts(header, std::move(body));
    }

    /** @brief Serialize the fixed header followed by the body. */
    std::vector<std::byte> serialize() const
    {
        std::vector<std::byte> bytes(PagedKVSectionHeader::kBytes + body_.size());
        std::size_t offset = 0;
        const auto write = [&](const auto &value) {
            std::memcpy(bytes.data() + offset, &value, sizeof(value));
            offset += sizeof(value);
        };
        const std::uint8_t reserved[3] = {0, 0, 0};
        write(PagedKVSectionHeader::kMagic);
        write(PagedKVSectionHeader::kVersion);
        write(static_cast<std::uint16_t>(header_.kind));
        write(static_cast<std::uint8_t>(header_.role));
        write(reserved);
        write(header_.layer);
        write(header_.encoding);
        write(header_.arithmetic_id);
        write(header_.boundary);
        write(header_.trust_domain);
        write(header_.ancestry_id);
        write(header_.body_bytes);
        std::memcpy(bytes.data() + offset, body_.data(), body_.size());
        return bytes;
    }

    /** @return The validated header. */
    const PagedKVSectionHeader &header() const noexcept { return header_; }
    /** @return The native body, exactly as its kind's codec wrote it. */
    std::span<const std::byte> body() const noexcept { return body_; }

    /**
     * @brief The attention archive of an AttentionPages section.
     * @throws std::invalid_argument For any other kind, or when the archive's
     *         codec or provenance disagrees with the header.
     */
    PagedKVArchive attentionArchive() const
    {
        if (header_.kind != PagedKVSectionKind::AttentionPages)
            throw std::invalid_argument("Prefix section is not an attention section");
        auto archive = PagedKVArchive::parse(body_);
        if (static_cast<std::uint32_t>(archive.meta().format) != header_.encoding ||
            archive.meta().trust_domain != header_.trust_domain ||
            archive.meta().ancestry_id != header_.ancestry_id)
            throw std::invalid_argument("Attention section header disagrees with its archive");
        return archive;
    }

private:
    PagedKVSection(PagedKVSectionHeader header, std::vector<std::byte> body)
        : header_(header), body_(std::move(body)) {}

    /** @brief Refuse kinds this build cannot restore before any body is used. */
    static void validateKind(const PagedKVSectionHeader &header, std::span<const std::byte> body)
    {
        switch (header.kind)
        {
            case PagedKVSectionKind::AttentionPages:
                if (header.arithmetic_id != 0)
                    throw std::invalid_argument("Attention sections carry no arithmetic identity");
                return;
            case PagedKVSectionKind::RecurrentState:
            {
                // Only the durable packed form is portable across CPU seats.
                // Never interpret a rollback image as a prefix checkpoint.
                if (header.layer < 0 || header.role != PagedKVPageRole::Main ||
                    !header.trust_domain || !header.boundary ||
                    header.encoding != static_cast<std::uint32_t>(HybridPrefixHostEncoding::CPUFixedEpochPackedV2) ||
                    header.arithmetic_id != pagedKVArithmeticId(CPUGDNStateLayout::kArithmetic) ||
                    body.size() < sizeof(CPUGDNPrefixLayerHeader))
                    throw std::invalid_argument("Incompatible CPU recurrent prefix section");
                CPUGDNPrefixLayerHeader layer{};
                std::memcpy(&layer, body.data(), sizeof(layer));
                body = body.subspan(sizeof(layer));
                if (layer.global_layer != header.layer || layer.recurrence_bytes > body.size() ||
                    layer.conv_bytes != body.size() - layer.recurrence_bytes ||
                    layer.conv_bytes % sizeof(float) != 0)
                    throw std::invalid_argument("Invalid recurrent layer identity or section extent");
                const CPUGDNStateLayout layout(layer.heads, layer.key_width, layer.value_width);
                if (!layout.validPackedPrefix(body.first(layer.recurrence_bytes)))
                    throw std::invalid_argument("Invalid packed CPU recurrent checkpoint");
                return;
            }
            case PagedKVSectionKind::TerminalRow:
                if (header.layer != 0 || header.role != PagedKVPageRole::Main ||
                    !header.trust_domain || !header.boundary || body.size() % sizeof(float) ||
                    header.encoding != static_cast<std::uint32_t>(KVStorageFormat::FP32) ||
                    header.arithmetic_id != pagedKVArithmeticId("cpu-terminal-logits-fp32-v1"))
                    throw std::invalid_argument("Incompatible CPU terminal logits section");
                return;
            case PagedKVSectionKind::RecordManifest:
                if (header.layer != 0 || header.role != PagedKVPageRole::Main ||
                    !header.trust_domain || !header.boundary || header.encoding != 0 ||
                    header.arithmetic_id != pagedKVArithmeticId("pooled-prefix-record-v1"))
                    throw std::invalid_argument("Incompatible prefix record manifest");
                return;
        }
        throw std::invalid_argument("Prefix section has an unknown kind");
    }

    PagedKVSectionHeader header_;
    std::vector<std::byte> body_;
};
} // namespace llaminar2
