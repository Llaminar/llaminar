/**
 * @file PagedKVArchiveStore.h
 * @brief Durable finite-quota disk store for one immutable pooled KV archive section.
 *
 * Plan P3 ("Give disk extents one finite owner, including rounded quota,
 * metadata, pending/old replacement extents, durable completion and
 * namespace-safe cleanup"): a section is ONE extent with an exact identity
 * (namespace + generation + content digest + rounded bytes). The store
 * admits the extent in the route's finite quota BEFORE any byte reaches the
 * filesystem; a quota-full or impossible extent refuses without creating a
 * file. Publication is durable (write temp in the SAME directory -> fsync ->
 * rename -> directory fsync); a failed or cancelled write removes the temp
 * and releases the quota admission. Reads re-parse the section and verify the
 * provenance AND the content digest before serving a single payload byte
 * (partial/corrupt archives refuse). Retirement removes exactly the
 * advertised extent and releases its quota; replacement extents (old + new)
 * are BOTH admitted until the old one is retired, so the quota counts the
 * real on-disk set. Cleanup removes ONLY engine-named temp files whose
 * owning pid is provably gone — a live process's in-flight temp and any
 * foreign file are never touched.
 *
 * The store never derives quota, never probes free disk space and never
 * invents a default directory: the route (validated by validatePagedKVDiskRoute)
 * owns quota and directory, and the store verifies both at construction.
 */
#pragma once

#include "execution/prefix_cache/DiskExtentQuota.h"
#include "execution/prefix_cache/PagedKVDiskRoute.h"
#include "kernels/cpu/attention/PagedKVArchive.h"
#include "kernels/cpu/attention/PagedKVSection.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace llaminar2
{
/**
 * @brief Exact admitted byte size of one disk extent for a payload.
 *
 * The SAME rounding/metadata rule the store charges: payload rounded up to
 * the storage block plus a fixed metadata/rounding overhead, never a
 * payload-only number. The planner uses it against the admitted frame
 * geometry so a route that cannot hold even one rounded extent fails closed
 * before any backend opens.
 */
std::size_t pagedKVArchiveExtentBytes(std::size_t payload_bytes);

/** @brief One typed disk extent identity (generation, namespace, digest,
 * bytes, layer ordinal, head/tail part). The layer + part are PART OF the
 * identity: a store key typed for layer 1 can never resolve a layer-0 file,
 * so restore order comes from typed ordinals, not vector order. */
struct PagedKVArchiveExtentKey
{
    std::uint64_t generation = 0;
    std::uint64_t namespace_id = 0;
    std::uint64_t digest = 0;
    std::size_t bytes = 0;
    int layer = -1;
    int part = 0; ///< 0 = published head slice, 1 = demoted tail slice (attention only).
    /** @brief Section kind and page role, part of the identity and the file name. */
    PagedKVSectionKind kind = PagedKVSectionKind::AttentionPages;
    PagedKVPageRole role = PagedKVPageRole::Main;
    bool operator==(const PagedKVArchiveExtentKey &) const = default;
};

/**
 * @brief Durable section store bound to one validated route.
 *
 * Move-only; the store holds the route's quota ledger (the finite owner of
 * every extent it admits). Construction verifies the route, the quota and
 * the configured directory (must exist and be a directory; a wrong path is
 * refused, never substituted).
 */
class PagedKVArchiveStore final
{
public:
    /** @brief Open the store for a validated route. */
    explicit PagedKVArchiveStore(const PagedKVDiskRoute &route);
    PagedKVArchiveStore(PagedKVArchiveStore &&) noexcept;
    PagedKVArchiveStore &operator=(PagedKVArchiveStore &&) noexcept;
    PagedKVArchiveStore(const PagedKVArchiveStore &) = delete;
    PagedKVArchiveStore &operator=(const PagedKVArchiveStore &) = delete;
    ~PagedKVArchiveStore();

    /**
     * @brief Durably publish one section under an exact extent identity.
     * @param archive The immutable section (provenance must be supported native attention).
     * @param generation Monotonic replacement generation for this namespace.
     * @param namespace_id Engine-chosen namespace (content partition).
     * @return The admitted extent key (digest + rounded bytes), or empty with
     * a precise refusal when the quota is too small, the directory is not
     * writable, the write or directory-fsync fails, or the section is not
     * storable. A refused put NEVER leaves a file behind and NEVER leaves an
     * outstanding quota admission.
     */
    std::optional<PagedKVArchiveExtentKey> put(
        const PagedKVArchive &archive, std::uint64_t generation,
        std::uint64_t namespace_id, std::string *refusal = nullptr,
        int layer = -1, int part = 0);

    /** @brief Publish an indivisible recurrent checkpoint, terminal row or record manifest. */
    std::optional<PagedKVArchiveExtentKey> putCheckpoint(const PagedKVSection &section,
        std::uint64_t generation, std::uint64_t namespace_id, std::string *refusal = nullptr);

    /** @brief Read a typed section with its identity, exact charge and digest validated. */
    std::optional<PagedKVSection> getSection(const PagedKVArchiveExtentKey &key,
        std::string *refusal = nullptr) const;

    /**
     * @brief Read one extent back into a verified archive.
     * @param key Exact extent identity (digest and bytes are verified).
     * @return The re-parsed archive (provenance checked before payload
     * access), or empty when the file is missing, truncated, corrupt,
     * digest-mismatched or the identity was never admitted (fail closed).
     */
    std::optional<PagedKVArchive> get(const PagedKVArchiveExtentKey &key,
        std::string *refusal = nullptr) const;

    /**
     * @brief Retire one exact admitted extent: unlink + quota release.
     * @return True when the extent is gone (removed, or an admitted-but-
     * missing extent whose quota was released as defined healing); false only
     * when the identity was never admitted or removal itself failed
     * (no mutation).
     */
    bool retire(const PagedKVArchiveExtentKey &key);

    /** @brief R55 (finding 5): retire EVERY admitted extent (file + quota).
     * @return The number of extents fully gone; failures stay admitted. */
    std::size_t retireAll();

    /**
     * @brief Engine-only cleanup of orphaned temp files.
     *
     * Removes ONLY files matching the engine temp shape whose owning pid is
     * provably gone (crash-orphaned `.llaminar-kv-<pid>-<ordinal>.tmp` from
     * failed puts). A temp owned by a live process is an in-flight
     * concurrent operation and is never removed; a foreign file is never
     * removed; a named extent is never removed here (retirement owns
     * extents). The configured directory itself is never touched.
     * @return Number of temp files removed.
     */
    std::size_t cleanOrphanedTemps() const;

    /** @return Every admitted extent identity, for restart adoption. */
    std::vector<PagedKVArchiveExtentKey> extents() const;

    /** @return The admitted finite quota ledger (exact ownership view). */
    const DiskExtentQuota &quota() const noexcept { return quota_; }

    /** @return The locked engine-owned directory: the configured one, or its
     * numbered sibling when another live server owns that. */
    const std::string &directory() const noexcept { return directory_; }

private:
    /** @brief Shared quota admission and durable publication transaction. */
    std::optional<PagedKVArchiveExtentKey> publish(const PagedKVSection &section,
        std::uint64_t generation, std::uint64_t namespace_id, int part, std::string *refusal);
    /** @brief Encode the exact admitted extent identity as an engine-owned filename. */
    std::string pathFor(const PagedKVArchiveExtentKey &key) const;
    /** @brief Unlink an admitted extent without removing a directory or granting unproven absence. */
    bool removeExtentFile(const PagedKVArchiveExtentKey &key) const;
    /** @brief Lock one directory for this store's lifetime; see directory(). */
    void lockDirectory();
    struct CloseLock { void operator()(int *fd) const noexcept; };
    std::unique_ptr<int, CloseLock> lock_;
    DiskExtentQuota quota_;
    std::string directory_;
};
} // namespace llaminar2
