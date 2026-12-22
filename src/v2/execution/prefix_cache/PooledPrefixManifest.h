/**
 * @file PooledPrefixManifest.h
 * @brief Durable description of one complete pooled prefix record.
 *
 * A record on disk is a set of extents: attention pages per layer, an optional
 * terminal row and the recurrent checkpoints. Extent files alone do not say
 * which tokens they hold, so a restarted server could only count them. The
 * manifest is the last extent of a record. It is published through the same
 * durable write and the same quota, and it names every other extent. A record
 * is complete exactly when its manifest is readable and every named extent is
 * present; anything else on disk is residue of a crash and is removed.
 *
 * The producer identity covers the numerical program: the build of this
 * library and the CPU instruction set in use. Equal tokens do not prove equal
 * bytes when another build or kernel wrote them, so entries of another
 * producer are never adopted.
 */
#pragma once

#include "execution/prefix_cache/PagedKVArchiveStore.h"
#include "execution/prefix_cache/RetentionOwner.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace llaminar2
{
/** @brief Everything a later server needs to rebuild the in-memory record. */
struct PooledPrefixManifest
{
    std::uint64_t producer = 0;           ///< prefixProducerIdentity() of the writer.
    std::uint64_t layer_map_identity = 0; ///< Participant layer map of the sections.
    std::uint64_t written_seconds = 0;    ///< Wall time of the last use before the write; its priority counts from here.
    RetentionIntent intent;               ///< Client priority at the time of the write.
    std::vector<std::int32_t> tokens;     ///< Exact ancestry; its length is the stored row count.
    std::vector<std::int32_t> checkpoints; ///< Recurrent boundaries, in extent order.
    std::vector<PagedKVArchiveExtentKey> extents; ///< Every extent of the record except the manifest.

    /** @return The manifest as a typed section bound to its boundary and ancestry. */
    PagedKVSection section(std::uint64_t trust_domain, std::uint64_t ancestry) const;
    /** @return Serialized section bytes for these counts, before the extents exist. */
    static std::size_t sectionBytes(std::size_t tokens, std::size_t checkpoints, std::size_t extents) noexcept;
    /** @return The decoded manifest, or empty when any count, order or value is inconsistent. */
    static std::optional<PooledPrefixManifest> parse(const PagedKVSection &section);
};

/** @return Identity of the numerical program that writes prefix bytes, or 0 when it cannot be proved. */
std::uint64_t prefixProducerIdentity();
} // namespace llaminar2
