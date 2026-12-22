/**
 * @file PagedKVArchiveStore.cpp
 * @brief Durable finite-quota disk store implementation.
 */
#include "execution/prefix_cache/PagedKVArchiveStore.h"

#include "execution/prefix_cache/BlockHash.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <fcntl.h>
#include <filesystem>
#include <signal.h>
#include <stdexcept>
#include <map>
#include <string_view>
#include <sys/file.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace llaminar2
{
namespace
{
/** Rounding/block overhead charged per extent (metadata + rounding), so the
 * quota is complete and inclusive (never a payload-only budget). */
constexpr std::size_t kExtentOverheadBytes = 4096;
/** Engine-owned temp name shape: `.llaminar-kv-<pid>-<ordinal>.tmp` (fresh
 * exclusive per-operation names; a foreign file never matches this pattern
 * and a live process's temps are never removed). */
constexpr const char *kTempPrefix = ".llaminar-kv-";
constexpr const char *kTempSuffix = ".tmp";

std::atomic<std::uint64_t> gTempOrdinal{0};

std::size_t roundUp(std::size_t value, std::size_t block)
{
    if (block == 0) return value;
    const auto rem = value % block;
    return rem == 0 ? value : value + (block - rem);
}

/** @brief The attention body already embeds its provenance. Preserve its
 * existing extent identity; recurrent bodies need the envelope as well. */
std::uint64_t sectionDigest(const PagedKVSection &section, std::span<const std::byte> serialized)
{
    const auto bytes = section.header().kind == PagedKVSectionKind::AttentionPages
        ? section.body() : serialized;
    return hashPrefixBytes(bytes.data(), bytes.size());
}

/** @brief The quota identity of an extent key, including its section kind and role. */
DiskExtentKey diskKey(const PagedKVArchiveExtentKey &key)
{
    return {key.generation, key.namespace_id, key.digest, key.bytes, key.layer, key.part,
        static_cast<std::uint16_t>(key.kind), static_cast<std::uint8_t>(key.role)};
}

bool writeAll(int fd, std::span<const std::byte> bytes)
{
    std::size_t done = 0;
    while (done < bytes.size())
    {
        const auto n = ::write(fd, bytes.data() + done, bytes.size() - done);
        if (n < 0)
        {
            if (errno == EINTR) continue;
            return false;
        }
        done += static_cast<std::size_t>(n);
    }
    return true;
}

/** @return True when the pid is not provably alive in this pid namespace. */
bool pidIsGone(pid_t pid)
{
    if (pid <= 0) return true;
    if (::kill(pid, 0) != 0) return errno == ESRCH;
    return false; // Signal 0 delivered: the process (or a reused one) is alive.
}

/**
 * @brief Parse one engine temp name; returns the owning pid or nullopt when
 * the name does not match the exact engine temp pattern (`<pid>-<ordinal>`).
 */
std::optional<pid_t> parseTempOwner(const std::string &name)
{
    if (name.rfind(kTempPrefix, 0) != 0) return std::nullopt;
    if (name.size() <= std::string(kTempPrefix).size() + std::string(kTempSuffix).size())
        return std::nullopt;
    const std::string body =
        name.substr(std::string(kTempPrefix).size(),
            name.size() - std::string(kTempPrefix).size() - std::string(kTempSuffix).size());
    const auto dash = body.find('-');
    if (dash == std::string::npos || dash == 0) return std::nullopt;
    const std::string pid_text = body.substr(0, dash);
    const std::string ord_text = body.substr(dash + 1);
    if (pid_text.empty() || ord_text.empty()) return std::nullopt;
    if (pid_text.find_first_not_of("0123456789") != std::string::npos) return std::nullopt;
    if (ord_text.find_first_not_of("0123456789") != std::string::npos) return std::nullopt;
    const long pid = std::strtol(pid_text.c_str(), nullptr, 10);
    if (pid <= 0 || pid > 4194304) return std::nullopt;
    return static_cast<pid_t>(pid);
}
} // namespace

std::size_t pagedKVArchiveExtentBytes(std::size_t payload_bytes)
{
    // Same rule the store charges (single authority: one block rounding plus
    // the metadata/rounding overhead constant above).
    return roundUp(payload_bytes, kExtentOverheadBytes) + kExtentOverheadBytes;
}

void PagedKVArchiveStore::CloseLock::operator()(int *fd) const noexcept
{
    (void)::close(*fd); // Closing the descriptor releases its flock.
    delete fd;
}

void PagedKVArchiveStore::lockDirectory()
{
    // One live store owns a directory: adoption removes residue, so two
    // writers would delete each other's extents. A second server with the
    // same model, codec and geometry works in a numbered sibling.
    const std::string configured = directory_;
    for (int instance = 1; instance <= 64; ++instance)
    {
        directory_ = instance == 1 ? configured : configured + "." + std::to_string(instance);
        std::error_code ec;
        std::filesystem::create_directories(directory_, ec);
        const auto status = std::filesystem::status(directory_, ec);
        if (ec || !std::filesystem::is_directory(status))
            throw std::invalid_argument(
                "Paged KV archive store directory is not a directory and cannot be created: " + directory_);
        const int fd = ::open(directory_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd < 0)
            throw std::invalid_argument("Paged KV archive store cannot open " + directory_ + ": " +
                std::strerror(errno));
        std::unique_ptr<int, CloseLock> held(new int(fd));
        if (::flock(fd, LOCK_EX | LOCK_NB) == 0)
        {
            lock_ = std::move(held);
            return;
        }
        if (errno != EWOULDBLOCK)
            throw std::invalid_argument("Paged KV archive store cannot lock " + directory_ + ": " +
                std::strerror(errno));
    }
    throw std::invalid_argument("Paged KV archive store found no free instance directory beside " + configured);
}

PagedKVArchiveStore::PagedKVArchiveStore(const PagedKVDiskRoute &route)
    : quota_(makePagedKVDiskQuota(route)), directory_(route.directory)
{
    if (!route.valid)
        throw std::invalid_argument("Paged KV archive store requires a valid route: " + route.refusal);
    if (quota_.capacity() == 0)
        throw std::invalid_argument("Paged KV archive store requires a positive journal membership");
    // A DISABLED tier is the representable off state: no directory exists and
    // the quota already refuses every admit (quota 0); no directory check is
    // applied because no store ever touches storage.
    if (route.directory.empty())
        return;
    // The route names an engine-owned per-instance directory; create it on
    // demand (the shared parent, e.g. the default prefix directory, may not
    // exist yet). A path that exists as anything but a directory refuses.
    lockDirectory();
    (void)cleanOrphanedTemps();
    std::error_code ec;
    struct Found
    {
        std::filesystem::path path;
        PagedKVArchiveExtentKey key;
        std::filesystem::file_time_type written;
        bool older_name;
    };
    std::vector<Found> found;
    // R55 (finding 5) restart reconcile: the store's ledger is the single
    // quota authority — a NEW store over an EXISTING directory must adopt the
    // engine-shaped extent files (charged size = the same extent rule applied
    // to the file length) so restart NEVER leaves cumulative physical usage
    // unbounded. When the budget became smaller, the newest prefixes stay
    // and the rest is removed. Only engine-shaped names are ever touched.
    for (std::filesystem::directory_iterator it(directory_, ec),
             end = std::filesystem::directory_iterator();
         !ec && it != end; it.increment(ec))
    {
        const auto &entry = *it;
        if (!entry.is_regular_file(ec) || ec) continue;
        const auto name = entry.path().filename().string();
        // The typed suffix `.k<kind>.r<role>.l<layer>.p<part>` is stripped
        // first so the digest/namespace/generation fields parse from the
        // untyped base. An older `.l<layer>.p<part>` name is an attention
        // section of the main role; an untyped name stays layer=-1/part=0.
        std::string base = name;
        int layer = -1, part = 0;
        bool older_name = false; // `.l<layer>.p<part>` without kind and role.
        std::uint16_t kind = static_cast<std::uint16_t>(PagedKVSectionKind::AttentionPages);
        std::uint8_t role = static_cast<std::uint8_t>(PagedKVPageRole::Main);
        const auto digits = [](std::string_view text, std::size_t limit = 9) {
            return !text.empty() && text.size() <= limit && std::all_of(text.begin(), text.end(),
                [](unsigned char c) { return std::isdigit(c) != 0; });
        };
        if (const auto dotp = name.rfind(".p"); dotp != std::string::npos && dotp > 0)
        {
            const auto dotl = name.rfind(".l", dotp - 1);
            if (dotl != std::string::npos &&
                digits(std::string_view(name).substr(dotl + 2, dotp - dotl - 2)) &&
                digits(std::string_view(name).substr(dotp + 2)))
            {
                layer = std::stoi(name.substr(dotl + 2, dotp - dotl - 2));
                part = std::stoi(name.substr(dotp + 2));
                base = name.substr(0, dotl);
                older_name = true;
                const auto dotr = dotl > 0 ? base.rfind(".r") : std::string::npos;
                const auto dotk = dotr != std::string::npos && dotr > 0 ? base.rfind(".k", dotr - 1)
                                                                       : std::string::npos;
                if (dotk != std::string::npos &&
                    digits(std::string_view(base).substr(dotk + 2, dotr - dotk - 2)) &&
                    digits(std::string_view(base).substr(dotr + 2)))
                {
                    kind = static_cast<std::uint16_t>(std::stoi(base.substr(dotk + 2, dotr - dotk - 2)));
                    role = static_cast<std::uint8_t>(std::stoi(base.substr(dotr + 2)));
                    base = base.substr(0, dotk);
                    older_name = false;
                }
            }
        }
        const auto last1 = base.rfind('.');
        if (last1 == std::string::npos || last1 == 0) continue;
        const auto last2 = base.rfind('.', last1 - 1);
        if (last2 == std::string::npos) continue;
        std::uint64_t gen = 0, ns = 0, digest = 0;
        try
        {
            // Namespace and generation are full 64-bit hashes, not the small
            // layer and part ordinals. Ignore non-canonical foreign names.
            if (last2 != 16 || !digits(std::string_view(base).substr(last2 + 1, last1 - last2 - 1), 20) ||
                !digits(std::string_view(base).substr(last1 + 1), 20))
                continue;
            digest = std::stoull(base.substr(0, last2), nullptr, 16);
            ns = std::stoull(base.substr(last2 + 1, last1 - last2 - 1));
            gen = std::stoull(base.substr(last1 + 1));
            if (base != prefixHashHex(digest) + "." + std::to_string(ns) + "." + std::to_string(gen))
                continue;
        }
        catch (const std::exception &) { continue; /* Not engine-shaped. */ }
        std::error_code fec;
        const auto fsize = entry.file_size(fec);
        if (fec) continue; // Status error: cannot adopt what cannot be sized.
        const auto charged = pagedKVArchiveExtentBytes(
            static_cast<std::size_t>(fsize));
        const auto written = entry.last_write_time(fec);
        if (fec) continue;
        found.push_back({entry.path(), {gen, ns, digest, charged, layer, part,
            static_cast<PagedKVSectionKind>(kind), static_cast<PagedKVPageRole>(role)}, written, older_name});
    }
    // A prefix is useful only as a whole, so it is kept or removed as a whole.
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::vector<const Found *>> prefixes;
    for (const auto &file : found) prefixes[{file.key.namespace_id, file.key.generation}].push_back(&file);
    std::vector<std::pair<std::filesystem::file_time_type, const std::vector<const Found *> *>> newest;
    for (const auto &[identity, files] : prefixes)
    {
        auto latest = files.front()->written;
        for (const auto *file : files) latest = std::max(latest, file->written);
        newest.emplace_back(latest, &files);
    }
    std::stable_sort(newest.begin(), newest.end(),
        [](const auto &a, const auto &b) { return a.first > b.first; });
    std::vector<std::pair<std::filesystem::path, PagedKVArchiveExtentKey>> renames;
    for (const auto &[latest, files] : newest)
    {
        std::size_t bytes = 0;
        for (const auto *file : *files) bytes += file->key.bytes;
        const bool fits = bytes <= quota_.byteCapacity() - quota_.bytesAdmitted() &&
            files->size() <= quota_.capacity() - quota_.count();
        for (const auto *file : *files)
        {
            if (!fits)
            {
                if (::unlink(file->path.c_str()) != 0 && errno != ENOENT)
                    throw std::invalid_argument("paged KV store cannot remove an extent beyond its quota: " +
                        file->path.string());
                continue;
            }
            if (!quota_.admit(diskKey(file->key)))
                throw std::invalid_argument("paged KV store found one extent identity twice: " + file->path.string());
            if (file->older_name) renames.push_back({file->path, file->key});
        }
    }
    // Older typed names move to the current name after the scan, so every
    // later operation addresses the file by its full identity.
    for (const auto &[from, key] : renames)
    {
        std::error_code rename_error;
        std::filesystem::rename(from, pathFor(key), rename_error);
        if (rename_error)
            throw std::invalid_argument("paged KV store restart reconcile could not rename " +
                from.string() + ": " + rename_error.message());
    }
}

PagedKVArchiveStore::PagedKVArchiveStore(PagedKVArchiveStore &&) noexcept = default;
PagedKVArchiveStore &PagedKVArchiveStore::operator=(PagedKVArchiveStore &&) noexcept = default;
PagedKVArchiveStore::~PagedKVArchiveStore() = default;

std::string PagedKVArchiveStore::pathFor(const PagedKVArchiveExtentKey &key) const
{
    // Exact engine-ownable file name from the typed identity (never a caller
    // path input, never a traversal — the identity is fully encoded).
    auto path = directory_ + "/" + prefixHashHex(key.digest) + "." +
        std::to_string(key.namespace_id) + "." + std::to_string(key.generation);
    if (key.layer >= 0)
        path += ".k" + std::to_string(static_cast<unsigned>(key.kind)) + ".r" +
            std::to_string(static_cast<unsigned>(key.role)) + ".l" + std::to_string(key.layer) +
            ".p" + std::to_string(key.part);
    return path;
}

std::optional<PagedKVArchiveExtentKey> PagedKVArchiveStore::put(
    const PagedKVArchive &archive, std::uint64_t generation,
    std::uint64_t namespace_id, std::string *refusal,
    int layer, int part)
{
    // Validate native attention provenance before any quota mutation.
    if (archive.empty() || !PagedKVArchive::supports(archive.meta().format) ||
        archive.meta().family != KVCacheFamily::AttentionOnly)
    {
        if (refusal) *refusal = "only nonempty supported native attention sections are storable";
        return std::nullopt;
    }
    // The file is one typed section: the header names its kind, role,
    // global layer and boundary, and get() checks them against the key.
    const auto section = PagedKVSection::attention(archive, layer, PagedKVPageRole::Main,
        archive.meta().terminal_boundary);
    return publish(section, generation, namespace_id, part, refusal);
}

std::optional<PagedKVArchiveExtentKey> PagedKVArchiveStore::putCheckpoint(
    const PagedKVSection &section, std::uint64_t generation,
    std::uint64_t namespace_id, std::string *refusal)
{
    if ((section.header().kind != PagedKVSectionKind::RecurrentState &&
         section.header().kind != PagedKVSectionKind::TerminalRow &&
         section.header().kind != PagedKVSectionKind::RecordManifest) ||
        section.body().size() != section.header().body_bytes)
    {
        if (refusal) *refusal = "expected an intact checkpoint section";
        return std::nullopt;
    }
    return publish(section, generation, namespace_id, 0, refusal);
}

std::optional<PagedKVArchiveExtentKey> PagedKVArchiveStore::publish(
    const PagedKVSection &section, std::uint64_t generation,
    std::uint64_t namespace_id, int part, std::string *refusal)
{
    if (refusal) refusal->clear();
    const auto serialized = section.serialize();
    const std::size_t bytes = pagedKVArchiveExtentBytes(serialized.size());
    const auto &header = section.header();
    const PagedKVArchiveExtentKey key{generation, namespace_id, sectionDigest(section, serialized), bytes,
        header.layer, part, header.kind, header.role};
    // IDEMPOTENT identical put: the exact immutable extent is ALREADY owned by
    // an earlier write in the same generation — a hit/re-demotion reusing it
    // must NOT create a second file or double charge. Refuse only when the
    // identity is genuinely absent from the ledger.
    if (quota_.contains(diskKey(key)))
        return key;
    // Admit BEFORE any byte reaches storage; refused = no file, no admission.
    if (!quota_.admit(diskKey(key)))
    {
        if (refusal) *refusal = "disk quota cannot admit the rounded extent (quota full)";
        return std::nullopt;
    }
    // Durable completion: same-directory temp, write all, fsync, rename,
    // directory fsync — a crash never publishes a partial extent.
    // FRESH EXCLUSIVE TEMP: a per-operation unique name is created with
    // O_CREAT|O_EXCL (mkstemp-equivalent), so two concurrent puts can never
    // collide on (or truncate) each other's temp file, and a retry after a
    // stale temp collision gets a NEW name.
    const std::string final_path = pathFor(key);
    std::string temp_path;
    int fd = -1;
    bool ok = false;
    for (unsigned attempt = 0; attempt < 64; ++attempt)
    {
        const std::uint64_t ordinal = gTempOrdinal.fetch_add(1, std::memory_order_relaxed);
        temp_path = directory_ + "/" + kTempPrefix + std::to_string(::getpid()) +
            "-" + std::to_string(ordinal) + kTempSuffix;
        fd = ::open(temp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd >= 0) break;
        if (errno != EEXIST) break;
        fd = -1;
    }
    do
    {
        if (fd < 0) break;
        if (!writeAll(fd, std::as_bytes(std::span(serialized)))) break;
        if (::fsync(fd) != 0) break;
        if (::close(fd) != 0) { fd = -1; break; }
        fd = -1;
        if (::rename(temp_path.c_str(), final_path.c_str()) != 0) break;
        // Make the rename durable (the directory entry, not the data): a
        // dir-fsync failure REFUSES publication (never a voided durability
        // claim — the operation reports failure and cleans up).
        const int dir_fd = ::open(directory_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dir_fd < 0) break;
        if (::fsync(dir_fd) != 0) { (void)::close(dir_fd); break; }
        (void)::close(dir_fd);
        ok = true;
    } while (false);
    if (fd >= 0) (void)::close(fd);
    if (!ok)
    {
        (void)::unlink(temp_path.c_str());
        (void)::unlink(final_path.c_str());
        quota_.retire(diskKey(key));
        if (refusal)
            *refusal = "disk write failed (durable completion not achieved): " +
                std::string(std::strerror(errno));
        return std::nullopt;
    }
    return key;
}

std::optional<PagedKVSection> PagedKVArchiveStore::getSection(
    const PagedKVArchiveExtentKey &key, std::string *refusal) const
{
    if (!quota_.contains(diskKey(key)))
    {
        if (refusal) *refusal = "extent identity was never admitted";
        return std::nullopt;
    }
    std::error_code ec;
    const auto size = std::filesystem::file_size(pathFor(key), ec);
    if (ec || size > (1ull << 32) || pagedKVArchiveExtentBytes(size) != key.bytes)
    {
        if (refusal) *refusal = "extent file is missing, too large or outside its admitted charge";
        return std::nullopt;
    }
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    const int fd = ::open(pathFor(key).c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
    {
        if (refusal) *refusal = "extent file cannot be opened";
        return std::nullopt;
    }
    std::size_t done = 0;
    while (done < bytes.size())
    {
        const auto n = ::read(fd, bytes.data() + done, bytes.size() - done);
        if (n < 0)
        {
            if (errno == EINTR) continue;
            (void)::close(fd);
            if (refusal) *refusal = "extent read failed";
            return std::nullopt;
        }
        if (n == 0) break;
        done += static_cast<std::size_t>(n);
    }
    (void)::close(fd);
    if (done != bytes.size())
    {
        if (refusal) *refusal = "extent file is truncated";
        return std::nullopt;
    }
    try
    {
        // The section header must name exactly the requested extent before
        // its body is used; an attention body then parses with its own
        // provenance checks.
        auto section = PagedKVSection::parse(bytes);
        const auto &header = section.header();
        if (header.kind != key.kind || header.role != key.role || header.layer != key.layer)
        {
            if (refusal) *refusal = "extent section header names another kind, role or layer";
            return std::nullopt;
        }
        if (sectionDigest(section, bytes) != key.digest)
        {
            if (refusal) *refusal = "extent digest mismatch (corrupt or tampered)";
            return std::nullopt;
        }
        return section;
    }
    catch (const std::exception &e)
    {
        if (refusal) *refusal = std::string("extent parse refused: ") + e.what();
        return std::nullopt;
    }
}

std::optional<PagedKVArchive> PagedKVArchiveStore::get(
    const PagedKVArchiveExtentKey &key, std::string *refusal) const
{
    const auto section = getSection(key, refusal);
    if (!section) return std::nullopt;
    try
    {
        auto archive = section->attentionArchive();
        if (archive.meta().terminal_boundary != section->header().boundary)
            throw std::invalid_argument("Attention extent has a mismatched prompt boundary");
        return archive;
    }
    catch (const std::exception &e)
    {
        if (refusal) *refusal = std::string("extent parse refused: ") + e.what();
        return std::nullopt;
    }
}

bool PagedKVArchiveStore::retire(const PagedKVArchiveExtentKey &key)
{
    if (!quota_.contains(diskKey(key)))
        return false;
    if (!removeExtentFile(key)) return false;
    return quota_.retire(diskKey(key));
}

bool PagedKVArchiveStore::removeExtentFile(const PagedKVArchiveExtentKey &key) const
{
    const auto path = pathFor(key);
    // ENOENT is the defined missing-file healing. Unlike fs::remove, unlink
    // cannot mistake a directory substituted at this path for an extent.
    return ::unlink(path.c_str()) == 0 || errno == ENOENT;
}

std::vector<PagedKVArchiveExtentKey> PagedKVArchiveStore::extents() const
{
    std::vector<PagedKVArchiveExtentKey> keys;
    keys.reserve(quota_.count());
    for (const auto &key : quota_.admitted())
        keys.push_back({key.generation, key.namespace_id, key.digest, key.bytes, key.layer, key.part,
            static_cast<PagedKVSectionKind>(key.kind), static_cast<PagedKVPageRole>(key.role)});
    return keys;
}

std::size_t PagedKVArchiveStore::retireAll()
{
    return quota_.retireProvenExtents([&](const DiskExtentKey &key) {
        // The typed layer/part are part of the file name: rebuild the full
        // identity so teardown unlinks the exact extent (never a near miss
        // that ENOENT would report as removed).
        return removeExtentFile({key.generation, key.namespace_id, key.digest, key.bytes,
            key.layer, key.part, static_cast<PagedKVSectionKind>(key.kind),
            static_cast<PagedKVPageRole>(key.role)});
    });
}

std::size_t PagedKVArchiveStore::cleanOrphanedTemps() const
{
    std::size_t removed = 0;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(directory_, ec),
             end = std::filesystem::directory_iterator();
         !ec && it != end; it.increment(ec))
    {
        const auto &entry = *it;
        const auto name = entry.path().filename().string();
        // Engine-only namespace rule: ONLY the exact engine temp shape is
        // ever considered; named extents and foreign files are never touched.
        const auto owner = parseTempOwner(name);
        if (!owner.has_value()) continue;
        // OWNERSHIP PROOF: a temp owned by a LIVE process is a concurrent
        // in-flight operation of another job/thread — never deleted (an
        // orphan is only ever a temp whose owner pid is provably gone).
        if (!pidIsGone(*owner)) continue;
        if (!entry.is_regular_file(ec)) continue;
        if (std::filesystem::remove(entry.path(), ec) && !ec) ++removed;
    }
    return removed;
}
} // namespace llaminar2
