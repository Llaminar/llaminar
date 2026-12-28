/**
 * @file PooledPrefixStore.cpp
 * @brief File layout, slot ledger and worker thread of the pooled prefix store.
 */
#include "execution/prefix_cache/PooledPrefixStore.h"

#include "execution/prefix_cache/BlockHash.h"
#include "utils/CPUFeatures.h"
#include "utils/Logger.h"
#include "utils/ScopedOpenMPPartitionAffinity.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <iterator>
#include <limits>
#include <pthread.h>
#include <stdexcept>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <utility>

#if defined(__linux__)
#include <elf.h>
#include <link.h>
#endif

namespace llaminar2
{
namespace
{
static_assert(std::endian::native == std::endian::little, "The prefix file format is little-endian");

constexpr std::uint64_t kMagic = 0x3130544F4C53564BULL; // "KVSLOT01". A new format gets a new number.
constexpr std::size_t kBlock = 4096;
constexpr std::size_t kSector = 512; ///< Changes atomically, also when the power fails.
constexpr std::size_t kEntries = 1024;
constexpr std::size_t kManifestSlots = 116;
constexpr std::size_t kSharedPrompts = 256; ///< Most prompts listed from one other file.
constexpr std::uint64_t kFirstSlot = kBlock + kEntries * kSector;

struct FileHeader
{
    std::uint64_t magic = kMagic;
    std::uint64_t producer = 0;
    std::uint64_t layout = 0;
    std::uint64_t slot_bytes = 0;
    std::uint64_t digest = 0; ///< Of the words above.
};

struct ManifestHeader
{
    std::uint64_t tokens = 0;
    std::uint64_t pages = 0;
    std::uint64_t checkpoints = 0;
    std::uint64_t terminal = 0;
};
/** @brief Bytes of one extent in a manifest, before its slot numbers. */
constexpr std::size_t kExtentWords = 2 * sizeof(std::uint64_t);

std::string failure(const std::string &what, const std::string &path)
{
    return what + " " + path + ": " + std::strerror(errno);
}

/** @brief Streaming XXH64 with seed 0. */
class Digest final
{
public:
    void update(std::span<const std::byte> bytes)
    {
        total_ += bytes.size();
        if (held_)
        {
            const auto take = std::min(bytes.size(), buffer_.size() - held_);
            std::memcpy(buffer_.data() + held_, bytes.data(), take);
            held_ += take;
            bytes = bytes.subspan(take);
            if (held_ < buffer_.size()) return;
            block(buffer_.data());
            held_ = 0;
        }
        for (; bytes.size() >= buffer_.size(); bytes = bytes.subspan(buffer_.size())) block(bytes.data());
        if (!bytes.empty()) std::memcpy(buffer_.data(), bytes.data(), bytes.size());
        held_ = bytes.size();
    }
    std::uint64_t finish() const
    {
        std::uint64_t hash = P5;
        if (total_ >= buffer_.size())
        {
            hash = std::rotl(lanes_[0], 1) + std::rotl(lanes_[1], 7) + std::rotl(lanes_[2], 12) + std::rotl(lanes_[3], 18);
            for (const auto lane : lanes_) hash = (hash ^ round(0, lane)) * P1 + P4;
        }
        hash += total_;
        const auto *tail = buffer_.data();
        auto left = held_;
        for (; left >= 8; tail += 8, left -= 8) hash = std::rotl(hash ^ round(0, load<std::uint64_t>(tail)), 27) * P1 + P4;
        if (left >= 4)
        {
            hash = std::rotl(hash ^ (load<std::uint32_t>(tail) * P1), 23) * P2 + P3;
            tail += 4;
            left -= 4;
        }
        for (; left; ++tail, --left) hash = std::rotl(hash ^ (std::to_integer<std::uint64_t>(*tail) * P5), 11) * P1;
        hash = (hash ^ (hash >> 33)) * P2;
        hash = (hash ^ (hash >> 29)) * P3;
        return hash ^ (hash >> 32);
    }
    static std::uint64_t of(std::span<const std::byte> bytes)
    {
        Digest digest;
        digest.update(bytes);
        return digest.finish();
    }

private:
    static constexpr std::uint64_t P1 = 0x9E3779B185EBCA87ULL, P2 = 0xC2B2AE3D27D4EB4FULL, P3 = 0x165667B19E3779F9ULL,
                                   P4 = 0x85EBCA77C2B2AE63ULL, P5 = 0x27D4EB2F165667C5ULL;
    template <typename T> static T load(const std::byte *bytes)
    {
        T value;
        std::memcpy(&value, bytes, sizeof(value));
        return value;
    }
    static std::uint64_t round(std::uint64_t lane, std::uint64_t word) { return std::rotl(lane + word * P2, 31) * P1; }
    void block(const std::byte *bytes)
    {
        for (std::size_t lane = 0; lane < lanes_.size(); ++lane)
            lanes_[lane] = round(lanes_[lane], load<std::uint64_t>(bytes + 8 * lane));
    }
    std::array<std::uint64_t, 4> lanes_{P1 + P2, P2, 0, 0 - P1};
    std::array<std::byte, 32> buffer_{};
    std::size_t held_ = 0;
    std::uint64_t total_ = 0;
};

/** @return The last page of a prompt that ends before the first complete row of the page: it takes no slot. Null if the digest is not that of nothing. */
StoredExtentRef emptyExtent(std::uint64_t digest, std::shared_ptr<const PrefixStoreFile> file)
{
    return digest == Digest::of({}) ? std::make_shared<const StoredExtent>(StoredExtent{{}, 0u, digest, std::move(file)}) : nullptr;
}

bool writeAt(int fd, std::span<const std::byte> bytes, std::uint64_t offset)
{
    while (!bytes.empty())
    {
        const auto n = ::pwrite(fd, bytes.data(), bytes.size(), static_cast<off_t>(offset));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        bytes = bytes.subspan(static_cast<std::size_t>(n));
        offset += static_cast<std::uint64_t>(n);
    }
    return true;
}

/** @brief Fill @p bytes completely. The end of the file is an I/O error (EIO). */
bool readAt(int fd, std::span<std::byte> bytes, std::uint64_t offset)
{
    while (!bytes.empty())
    {
        const auto n = ::pread(fd, bytes.data(), bytes.size(), static_cast<off_t>(offset));
        if (n < 0 && errno == EINTR) continue;
        if (n == 0) errno = EIO;
        if (n <= 0) return false;
        bytes = bytes.subspan(static_cast<std::size_t>(n));
        offset += static_cast<std::uint64_t>(n);
    }
    return true;
}

template <typename T, std::size_t N>
void append(std::vector<std::byte> &out, std::span<const T, N> values)
{
    const auto bytes = std::as_bytes(values);
    out.insert(out.end(), bytes.begin(), bytes.end());
}

/** @brief Copy the next values out of a manifest. @return False when it is too short. */
template <typename T, std::size_t N>
bool take(std::span<const std::byte> &in, std::span<T, N> values)
{
    if (in.size() < values.size_bytes()) return false;
    if (!values.empty()) std::memcpy(values.data(), in.data(), values.size_bytes());
    in = in.subspan(values.size_bytes());
    return true;
}

/** @return The retention a client can ask for, or empty for any other stored pair. */
std::optional<RetentionIntent> knownIntent(std::uint64_t cls, std::uint64_t seconds)
{
    for (const char *value : {"", "in_memory", "30m", "12h", "24h"})
        if (const auto known = RetentionClassMap::forValue(value);
            known && static_cast<std::uint64_t>(known->cls) == cls && known->priority_seconds == seconds)
            return known;
    return std::nullopt;
}

/** @brief Serializes the servers that choose or remove files in one directory. */
class DirectoryLock final
{
public:
    DirectoryLock(const std::string &directory, bool wait)
        : fd_(::open((directory + "/prefixes.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600))
    {
        while (fd_ >= 0 && ::flock(fd_, LOCK_EX | (wait ? 0 : LOCK_NB)) != 0)
            if (errno != EINTR) ::close(std::exchange(fd_, -1));
    }
    ~DirectoryLock() { if (fd_ >= 0) ::close(fd_); }
    DirectoryLock(const DirectoryLock &) = delete;
    DirectoryLock &operator=(const DirectoryLock &) = delete;
    explicit operator bool() const noexcept { return fd_ >= 0; }

private:
    int fd_;
};

/** @return The store files in a directory, sorted by name. */
std::vector<std::string> storeFiles(const std::string &directory)
{
    std::vector<std::string> paths;
    std::error_code ec;
    for (std::filesystem::directory_iterator entry(directory, ec), end; !ec && entry != end; entry.increment(ec))
    {
        const auto name = entry->path().filename().string();
        if (!name.starts_with("prefixes") || !name.ends_with(".kv")) continue;
        const auto number = name.substr(8, name.size() - 11); // "" or ".2" and up
        if (number.empty() || (number.size() > 1 && number[0] == '.' && number.find_first_not_of("0123456789", 1) == std::string::npos))
            paths.push_back(entry->path().string());
    }
    std::sort(paths.begin(), paths.end());
    return paths;
}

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
        const std::size_t align = segment.p_align == 8 ? 8 : 4;
        const auto padded = [&](std::size_t bytes) { return (bytes + align - 1) / align * align; };
        const auto *cursor = reinterpret_cast<const std::byte *>(info->dlpi_addr + segment.p_vaddr);
        const auto *end = cursor + segment.p_memsz;
        while (cursor + sizeof(ElfW(Nhdr)) <= end)
        {
            ElfW(Nhdr) note;
            std::memcpy(&note, cursor, sizeof(note));
            const auto *name = cursor + sizeof(note);
            const auto *body = name + padded(note.n_namesz);
            const auto *next = body + padded(note.n_descsz);
            if (next > end) break;
            if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 && !std::memcmp(name, "GNU", 4))
            {
                query.hash = hashPrefixBytes(body, note.n_descsz);
                return 1;
            }
            cursor = next;
        }
    }
    return 1; // The right module has no build ID.
}
std::uint64_t moduleBuildIdentity()
{
    BuildIdQuery query{reinterpret_cast<std::uintptr_t>(&findBuildId)};
    dl_iterate_phdr(findBuildId, &query);
    return query.hash;
}
#else
std::uint64_t moduleBuildIdentity() { return 0; }
#endif
} // namespace

struct PrefixStoreFile
{
    const int fd;
    const std::string path;
    std::size_t bytes = 0;  ///< Size when it was opened.
    std::uint64_t inode = 0;

    PrefixStoreFile(int descriptor, std::string name) : fd(descriptor), path(std::move(name))
    {
        struct stat status{};
        if (fd >= 0 && ::fstat(fd, &status) == 0)
        {
            bytes = static_cast<std::size_t>(status.st_size);
            inode = status.st_ino;
        }
    }
    ~PrefixStoreFile() { if (fd >= 0) (void)::close(fd); } // Closing the descriptor releases its lock.
    PrefixStoreFile(const PrefixStoreFile &) = delete;
    PrefixStoreFile &operator=(const PrefixStoreFile &) = delete;

    /** @return Whether this build can read the file. */
    bool matches(const FileHeader &expected) const
    {
        FileHeader header;
        return bytes >= kFirstSlot && readAt(fd, std::as_writable_bytes(std::span(&header, 1)), 0) &&
            !std::memcmp(&header, &expected, sizeof(header));
    }
};

std::uint64_t prefixProducerIdentity(std::uint64_t arithmetic)
{
    static const std::uint64_t build = moduleBuildIdentity();
    if (!build) return 0;
    const std::uint64_t words[] = {build, static_cast<std::uint64_t>(activeISALevel()), arithmetic};
    return hashPrefixBytes(words, sizeof(words));
}

/** @brief One sector of the entry table. All zero is a free entry. */
struct PooledPrefixStore::FileEntry
{
    std::uint64_t digest = 0; ///< Of everything below.
    std::uint64_t manifest_bytes = 0;
    std::uint64_t manifest_digest = 0;
    std::uint64_t used_seconds = 0;
    std::uint64_t retention_class = 0;
    std::uint64_t priority_seconds = 0;
    std::uint32_t slots[kManifestSlots] = {};

    std::uint64_t expectedDigest() const
    {
        return Digest::of(std::as_bytes(std::span(this, 1)).subspan(sizeof(digest)));
    }
};

struct PooledPrefixStore::Job
{
    enum class Kind { Write, Suspend, Read, Erase, Touch, Look, Drop } kind = Kind::Erase;
    /** @return Whether poll() runs a handler for it. */
    bool transfers() const noexcept { return kind == Kind::Write || kind == Kind::Suspend || kind == Kind::Read; }
    std::uint64_t number = 0; ///< Of a transfer.
    std::uint32_t entry = 0;
    StoredPrompt prompt; ///< Write: complete. Touch: only the retention fields.
    StoredExtentRef manifest;
    std::vector<Write> writes;
    std::vector<Read> reads;
    SharedPromptRef shared; ///< Read: the prompt of another server, or null.
    std::string path;       ///< Drop: the abandoned file.
    Done done;
    Outcome outcome;
};

/** @brief Another server's file as the last look found it. */
struct PooledPrefixStore::Neighbour
{
    File file;
    std::vector<SharedPromptRef> prompts; ///< By entry; null where none was read.
};

std::size_t PooledPrefixStore::slotCount(std::size_t quota, std::size_t page_bytes) noexcept
{
    if (!page_bytes || page_bytes > std::numeric_limits<std::uint32_t>::max() || quota <= kFirstSlot) return 0;
    const auto count = (quota - kFirstSlot) / ((page_bytes + kBlock - 1) / kBlock * kBlock);
    return count < 2 ? 0 : std::min<std::size_t>(count, std::numeric_limits<std::uint32_t>::max());
}

std::uint64_t PooledPrefixStore::offsetOf(std::uint32_t slot) const noexcept
{
    return kFirstSlot + static_cast<std::uint64_t>(slot) * slot_bytes_;
}

PooledPrefixStore::PooledPrefixStore(Config config)
    : directory_(std::move(config.directory)), producer_(config.producer), layout_(config.layout),
      slot_bytes_((config.page_bytes + kBlock - 1) / kBlock * kBlock), slots_(slotCount(config.quota, config.page_bytes)),
      free_slots_(std::make_shared<std::vector<std::uint32_t>>()), wakeup_(std::move(config.wakeup)),
      look_interval_(config.look_interval), ranks_(config.ranks)
{
    if (directory_.empty()) throw std::invalid_argument("The prefix cache needs a directory for its disk tier");
    // Before any file is opened: without an identity this program could neither trust its own file later nor tell it from others.
    if (!producer_)
        throw std::invalid_argument("The disk tier of the prefix cache needs a program with a build ID, and this one has none, so no "
            "stored prompt could be recognised after a restart. Link it with a build ID (-Wl,--build-id=sha1), or turn the disk tier "
            "off with --prefix-cache-storage ram");
    if (!slots_)
        throw std::invalid_argument("The prefix cache disk budget of " + std::to_string(config.quota) +
            " bytes cannot hold one KV page of " + std::to_string(config.page_bytes) + " bytes and its index");
    chooseFile();
    adopt();
    if (!ranks_)
    {
        inspectNeighbours();
        installNeighbours();
    }
    // Disk work must progress beside a rank master that is bound to one core.
    const ScopedOpenMPPartitionAffinity worker_affinity;
    worker_ = std::thread([this] { run(); });
}

PooledPrefixStore::~PooledPrefixStore()
{
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    changed_.notify_all();
    worker_.join();
}

/** @brief The header of every file this build can read. */
static FileHeader headerOf(std::uint64_t producer, std::uint64_t layout, std::size_t slot_bytes)
{
    FileHeader header{.producer = producer, .layout = layout, .slot_bytes = slot_bytes};
    header.digest = Digest::of(std::as_bytes(std::span(&header, 1)).first(offsetof(FileHeader, digest)));
    return header;
}

void PooledPrefixStore::chooseFile()
{
    std::error_code ec;
    std::filesystem::create_directories(directory_, ec);
    const DirectoryLock choosing(directory_, /*wait=*/true);
    if (!choosing) throw std::invalid_argument(failure("The prefix cache cannot use its directory", directory_));
    const auto expected = headerOf(producer_, layout_, slot_bytes_);
    // Continue with the file that a stopped server of the same kind used last.
    // Other running servers keep theirs, and nobody else is choosing now.
    std::uint64_t latest = 0;
    for (const auto &path : storeFiles(directory_))
    {
        auto file = std::make_shared<const PrefixStoreFile>(::open(path.c_str(), O_RDWR | O_CLOEXEC), path);
        if (file->fd < 0 || ::flock(file->fd, LOCK_EX | LOCK_NB) != 0) continue;
        if (!file->matches(expected))
        {
            LOG_INFO("[PooledPrefixStore] Removed " << path << ", which another build or layout has written");
            (void)::unlink(path.c_str());
            continue;
        }
        std::vector<FileEntry> table(kEntries);
        std::uint64_t used = 0;
        if (readAt(file->fd, std::as_writable_bytes(std::span(table)), kBlock))
            for (const auto &entry : table) used = std::max(used, entry.manifest_bytes ? entry.used_seconds : 0);
        if (file_ && used <= latest) continue;
        latest = used;
        file_ = std::move(file);
    }
    for (int number = 1; !file_ && number <= 64; ++number)
    {
        const auto path = directory_ + "/prefixes" + (number > 1 ? "." + std::to_string(number) : "") + ".kv";
        // Prompts and their KV are private to the user who runs the server.
        const int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd < 0 && errno == EEXIST) continue;
        file_ = std::make_shared<const PrefixStoreFile>(fd, path);
        if (fd < 0) throw std::invalid_argument(failure("The prefix cache cannot create", path));
        const PrefixStoreFile parent(::open(directory_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC), directory_);
        if (::flock(fd, LOCK_EX | LOCK_NB) != 0 || ::ftruncate(fd, static_cast<off_t>(kFirstSlot)) != 0 ||
            !writeAt(fd, std::as_bytes(std::span(&expected, 1)), 0) || ::fsync(fd) != 0 || ::fsync(parent.fd) != 0)
        {
            const auto error = failure("The prefix cache cannot initialize", path);
            (void)::unlink(path.c_str());
            throw std::invalid_argument(error);
        }
    }
    if (!file_) throw std::invalid_argument("The prefix cache directory " + directory_ + " holds the files of 64 other servers");
    path_ = file_->path;
    if (ranks_) // Free space decides what the ranks do, so nothing that only one of them knows may take some.
        for (const auto &path : storeFiles(directory_))
            if (const PrefixStoreFile file(::open(path.c_str(), O_RDWR | O_CLOEXEC), path);
                path != path_ && file.fd >= 0 && ::flock(file.fd, LOCK_EX | LOCK_NB) == 0)
                (void)::unlink(path.c_str());
}

void PooledPrefixStore::adopt()
{
    const auto fail = [&](const char *what) { throw std::invalid_argument(failure(what, path_)); };
    table_.resize(kEntries);
    published_.resize(kEntries);
    if (!readAt(file_->fd, std::as_writable_bytes(std::span(table_)), kBlock)) fail("The prefix cache cannot read");
    free_slots_->reserve(slots_); // Releasing an extent then never allocates.
    std::vector<std::weak_ptr<const StoredExtent>> by_slot(slots_);
    const Claim claim = [&](std::vector<std::uint32_t> slots, std::uint64_t bytes, std::uint64_t digest) -> StoredExtentRef {
        const auto outside = [&](std::uint32_t slot) { return slot >= slots_; };
        if (slots.size() != slotsFor(bytes) || std::any_of(slots.begin(), slots.end(), outside)) return {};
        if (!bytes) return emptyExtent(digest, {});
        // Prompts that share a page name the same slots for it.
        if (auto known = by_slot[slots.front()].lock())
            return known->slots == slots && known->bytes == bytes && known->digest == digest ? known : nullptr;
        if (std::any_of(slots.begin(), slots.end(), [&](std::uint32_t slot) { return !by_slot[slot].expired(); })) return {};
        auto extent = std::shared_ptr<const StoredExtent>(new StoredExtent{slots, bytes, digest, {}},
            [free = free_slots_](const StoredExtent *held) {
                free->insert(free->end(), held->slots.rbegin(), held->slots.rend());
                delete held;
            });
        for (const auto slot : slots) by_slot[slot] = extent;
        return extent;
    };
    std::size_t removed = 0;
    for (std::uint32_t index = kEntries; index-- > 0;)
    {
        const auto &entry = table_[index];
        if (!entry.manifest_bytes) { free_entries_.push_back(index); continue; }
        if (auto prompt = readPrompt(*file_, entry, claim))
        {
            published_[index] = std::move(*prompt);
            found_.push_back({index, std::move(published_[index].prompt.tokens)});
            continue;
        }
        if (!writeEntry(index, FileEntry{})) fail("The prefix cache cannot repair");
        free_entries_.push_back(index);
        ++removed;
    }
    // A smaller quota gives the space behind the last slot back.
    const auto end = offsetOf(static_cast<std::uint32_t>(slots_));
    if (!sync() || (file_->bytes > end && ::ftruncate(file_->fd, static_cast<off_t>(end)) != 0))
        fail("The prefix cache cannot repair");
    // Rejected prompts have returned their slots already. Only what the kept
    // ones hold decides which slots are free.
    free_slots_->clear();
    std::vector<bool> used(slots_);
    for (const auto &extent : by_slot)
        if (const auto held = extent.lock())
            for (const auto slot : held->slots) used[slot] = true;
    for (std::size_t slot = slots_; slot-- > 0;) // The lowest slots are used first.
        if (!used[slot]) free_slots_->push_back(static_cast<std::uint32_t>(slot));
    std::stable_sort(found_.begin(), found_.end(), [&](const Found &a, const Found &b) {
        return prompt(a.entry).used_seconds < prompt(b.entry).used_seconds;
    });
    if (!found_.empty() || removed)
        LOG_INFO("[PooledPrefixStore] Found " << found_.size() << " cached prompts in " << path_ << " and removed "
                 << removed << " that are damaged or beyond the disk budget");
}

std::optional<PooledPrefixStore::Published> PooledPrefixStore::readPrompt(const PrefixStoreFile &file,
    const FileEntry &entry, const Claim &claim) const
{
    const auto intent = knownIntent(entry.retention_class, entry.priority_seconds);
    const auto count = slotsFor(entry.manifest_bytes);
    if (entry.digest != entry.expectedDigest() || !intent || count > kManifestSlots) return std::nullopt;
    auto manifest = claim({entry.slots, entry.slots + count}, entry.manifest_bytes, entry.manifest_digest);
    if (!manifest) return std::nullopt;
    std::vector<std::byte> bytes(entry.manifest_bytes);
    if (!transfer(*manifest, std::vector{std::span(bytes)},
            [&](std::span<std::byte> part, std::uint64_t offset) { return readAt(file.fd, part, offset); }) ||
        Digest::of(bytes) != entry.manifest_digest)
        return std::nullopt;

    std::span<const std::byte> in(bytes);
    ManifestHeader header;
    StoredPrompt prompt;
    // Bound every count by the manifest before it sizes an allocation.
    if (!take(in, std::span(&header, 1)) || !header.tokens || !header.pages || header.terminal > 1 ||
        header.tokens > in.size() / sizeof(std::int32_t) || header.pages > in.size() / kExtentWords ||
        header.checkpoints > in.size() / kExtentWords)
        return std::nullopt;
    prompt.tokens.resize(header.tokens);
    if (!take(in, std::span(prompt.tokens))) return std::nullopt;
    const auto extent = [&]() -> StoredExtentRef {
        std::array<std::uint64_t, 2> words{};
        if (!take(in, std::span(words)) || slotsFor(words[0]) > in.size() / sizeof(std::uint32_t)) return {};
        std::vector<std::uint32_t> slots(slotsFor(words[0]));
        return take(in, std::span(slots)) ? claim(std::move(slots), words[0], words[1]) : nullptr;
    };
    for (std::uint64_t page = 0; page < header.pages; ++page)
        if (!prompt.pages.emplace_back(extent())) return std::nullopt;
    if (header.terminal && !(prompt.terminal = extent())) return std::nullopt;
    for (std::uint64_t i = 0; i < header.checkpoints; ++i)
    {
        std::int32_t tokens = 0;
        if (!take(in, std::span(&tokens, 1)) || tokens <= 0 || static_cast<std::uint64_t>(tokens) > header.tokens ||
            (!prompt.checkpoints.empty() && tokens <= prompt.checkpoints.back().tokens))
            return std::nullopt;
        prompt.checkpoints.push_back({tokens, extent()});
        if (!prompt.checkpoints.back().state) return std::nullopt;
    }
    if (!in.empty()) return std::nullopt;
    prompt.intent = *intent;
    prompt.used_seconds = entry.used_seconds;
    return Published{std::move(prompt), std::move(manifest)};
}

std::size_t PooledPrefixStore::manifestBytes(std::size_t tokens, std::size_t checkpoints, std::size_t extents,
    std::size_t slots) noexcept
{
    return sizeof(ManifestHeader) + (tokens + checkpoints) * sizeof(std::int32_t) + extents * kExtentWords +
        slots * sizeof(std::uint32_t);
}

std::vector<std::byte> PooledPrefixStore::serialize(const StoredPrompt &prompt) const
{
    std::vector<std::byte> out;
    const ManifestHeader header{prompt.tokens.size(), prompt.pages.size(), prompt.checkpoints.size(),
        prompt.terminal ? 1u : 0u};
    append(out, std::span(&header, 1));
    append(out, std::span(std::as_const(prompt.tokens)));
    const auto extent = [&](const StoredExtentRef &ref) {
        const std::array<std::uint64_t, 2> words{ref->bytes, ref->digest};
        append(out, std::span(words));
        append(out, std::span(ref->slots));
    };
    for (const auto &page : prompt.pages) extent(page);
    if (prompt.terminal) extent(prompt.terminal);
    for (const auto &checkpoint : prompt.checkpoints)
    {
        const std::int32_t tokens = checkpoint.tokens;
        append(out, std::span(&tokens, 1));
        extent(checkpoint.state);
    }
    return out;
}

bool PooledPrefixStore::reserve(std::size_t slots)
{
    if (slots > freeSlots() + reserved_) return false;
    reserved_ = slots;
    return true;
}

std::shared_ptr<StoredExtent> PooledPrefixStore::allocate(std::size_t bytes, bool reserved)
{
    const auto count = slotsFor(bytes);
    if (count > (reserved ? reserved_ : freeSlots())) return {};
    if (reserved) reserved_ -= count;
    auto extent = std::make_unique<StoredExtent>();
    extent->bytes = bytes;
    extent->slots.assign(free_slots_->rbegin(), free_slots_->rbegin() + static_cast<std::ptrdiff_t>(count));
    free_slots_->resize(free_slots_->size() - count);
    return {extent.release(), [free = free_slots_](StoredExtent *held) {
        free->insert(free->end(), held->slots.rbegin(), held->slots.rend());
        delete held;
    }};
}

/** @brief Refuse a write that does not fill its extents. */
static void requireComplete(const std::vector<PooledPrefixStore::Write> &writes)
{
    for (const auto &write : writes)
    {
        std::size_t bytes = 0;
        for (const auto &part : write.source) bytes += part.size();
        if (!write.extent || bytes != write.extent->bytes)
            throw std::invalid_argument("A stored extent must be written completely");
    }
}

void PooledPrefixStore::write(std::vector<Write> writes, Done done)
{
    requireComplete(writes);
    auto job = std::make_unique<Job>();
    job->kind = Job::Kind::Suspend;
    job->writes = std::move(writes);
    job->done = std::move(done);
    submit(std::move(job));
}

std::optional<std::uint32_t> PooledPrefixStore::write(std::vector<Write> writes, StoredPrompt prompt, Done done)
{
    requireComplete(writes);
    std::size_t extents = 0, slots = 0;
    const auto list = [&](const StoredExtentRef &extent) {
        if (!extent) throw std::invalid_argument("A stored prompt names an extent it does not have");
        ++extents;
        slots += extent->slots.size();
    };
    for (const auto &page : prompt.pages) list(page);
    if (prompt.terminal) list(prompt.terminal);
    for (const auto &checkpoint : prompt.checkpoints) list(checkpoint.state);
    const auto bytes = manifestBytes(prompt.tokens.size(), prompt.checkpoints.size(), extents, slots);
    if (free_entries_.empty() || slotsFor(bytes) > kManifestSlots) return std::nullopt;
    auto manifest = allocate(bytes);
    if (!manifest) return std::nullopt;
    const auto entry = free_entries_.back();
    free_entries_.pop_back();
    auto job = std::make_unique<Job>();
    job->kind = Job::Kind::Write;
    job->entry = entry;
    job->prompt = std::move(prompt);
    job->manifest = std::move(manifest);
    job->writes = std::move(writes);
    job->done = std::move(done);
    submit(std::move(job));
    return entry;
}

std::size_t PooledPrefixStore::slotsFreedBy(std::span<const std::uint32_t> entries) const
{
    // An extent returns its slots when its last owner lets go of it.
    std::unordered_map<const StoredExtent *, long> released;
    std::size_t slots = 0;
    const auto release = [&](const StoredExtentRef &extent) {
        if (extent && ++released[extent.get()] == extent.use_count()) slots += extent->slots.size();
    };
    for (const auto entry : entries)
    {
        const auto &[prompt, manifest] = published_.at(entry);
        for (const auto &page : prompt.pages) release(page);
        release(prompt.terminal);
        for (const auto &checkpoint : prompt.checkpoints) release(checkpoint.state);
        release(manifest);
    }
    return slots;
}

void PooledPrefixStore::read(std::vector<Read> reads, SharedPromptRef shared, Done done)
{
    for (const auto &read : reads)
    {
        std::size_t bytes = 0;
        for (const auto &part : read.destination) bytes += part.size();
        if (!read.extent || bytes != read.extent->bytes)
            throw std::invalid_argument("A stored extent must be read completely");
    }
    auto job = std::make_unique<Job>();
    job->kind = Job::Kind::Read;
    job->reads = std::move(reads);
    job->shared = std::move(shared);
    job->done = std::move(done);
    submit(std::move(job));
}

void PooledPrefixStore::erase(std::uint32_t entry)
{
    auto job = std::make_unique<Job>();
    job->kind = Job::Kind::Erase;
    job->entry = entry;
    submit(std::move(job));
    // Later prompts may take the entry and the slots at once: their writes
    // run after this removal, and sync it first.
    published_.at(entry) = {};
    free_entries_.push_back(entry);
}

void PooledPrefixStore::touch(std::uint32_t entry, RetentionIntent intent, std::uint64_t used_seconds)
{
    auto job = std::make_unique<Job>();
    job->kind = Job::Kind::Touch;
    job->entry = entry;
    job->prompt.intent = intent;
    job->prompt.used_seconds = used_seconds;
    submit(std::move(job));
}

void PooledPrefixStore::submit(std::unique_ptr<Job> job)
{
    {
        std::lock_guard lock(mutex_);
        if (job->transfers())
        {
            ++in_flight_;
            job->number = next_transfer_++;
            pending_.insert(pending_.end(), job->number);
        }
        (job->kind == Job::Kind::Read ? reads_ : writes_).push_back(std::move(job));
    }
    changed_.notify_all();
}

void PooledPrefixStore::lookAround()
{
    const auto now = std::chrono::steady_clock::now();
    if (ranks_ || looking_ || (looked_ != std::chrono::steady_clock::time_point{} && now - looked_ < look_interval_)) return;
    looking_ = true;
    looked_ = now;
    auto job = std::make_unique<Job>();
    job->kind = Job::Kind::Look;
    submit(std::move(job));
}

void PooledPrefixStore::installNeighbours()
{
    std::vector<SharedPromptRef> previous; // Extents of other files are released outside the lock.
    {
        std::lock_guard lock(mutex_);
        look_finished_ = false;
        previous = std::exchange(shared_, found_shared_);
        abandoned_ = found_abandoned_;
    }
    looking_ = false;
    ++shared_revision_;
}

std::size_t PooledPrefixStore::abandonedSlots() const noexcept
{
    std::size_t slots = 0;
    for (const auto &file : abandoned_) slots += file.slots;
    return slots;
}

bool PooledPrefixStore::dropAbandonedFile()
{
    if (abandoned_.empty()) return false;
    const auto oldest = std::min_element(abandoned_.begin(), abandoned_.end(),
        [](const auto &a, const auto &b) { return a.used_seconds < b.used_seconds; });
    auto job = std::make_unique<Job>();
    job->kind = Job::Kind::Drop;
    job->path = oldest->path;
    std::erase_if(shared_, [&](const auto &prompt) { return prompt->file->path == oldest->path; });
    ++shared_revision_;
    abandoned_.erase(oldest);
    submit(std::move(job)); // Runs before any write that uses the space.
    return true;
}

std::vector<std::uint64_t> PooledPrefixStore::finished() const
{
    std::lock_guard lock(mutex_);
    std::vector<std::uint64_t> transfers;
    for (const auto &job : finished_) transfers.push_back(job->number);
    return transfers;
}

std::size_t PooledPrefixStore::poll(const std::vector<std::uint64_t> &transfers)
{
    std::vector<std::unique_ptr<Job>> finished;
    bool looked = false;
    {
        std::unique_lock lock(mutex_);
        for (const auto number : transfers)
        {
            if (!pending_.erase(number)) throw std::logic_error("The prefix store has no transfer " + std::to_string(number));
            auto at = finished_.end();
            changed_.wait(lock, [&] {
                at = std::find_if(finished_.begin(), finished_.end(), [&](const auto &job) { return job->number == number; });
                return at != finished_.end();
            });
            finished.push_back(std::move(*at));
            finished_.erase(at);
        }
        looked = look_finished_;
    }
    if (looked) installNeighbours();
    if (ranks_ && !finished.empty())
    {
        std::vector<std::uint8_t> failed;
        for (const auto &job : finished) failed.push_back(!job->outcome.ok());
        ranks_->worst(failed);
        for (std::size_t i = 0; i < finished.size(); ++i)
            if (auto &job = *finished[i]; failed[i] && job.outcome.ok())
            {
                job.outcome.error = "the same transfer failed on another rank";
                if (job.kind != Job::Kind::Write) continue;
                auto removal = std::make_unique<Job>(); // Here the prompt is visible already.
                removal->kind = Job::Kind::Erase;
                removal->entry = job.entry;
                submit(std::move(removal));
            }
    }
    for (auto &job : finished)
    {
        if (job->kind == Job::Kind::Write && !job->outcome.ok()) free_entries_.push_back(job->entry);
        else if (job->kind == Job::Kind::Write)
        {
            job->prompt.tokens = {};
            published_[job->entry] = {std::move(job->prompt), std::move(job->manifest)};
        }
        job->done(job->outcome);
        job.reset(); // Its extents and the memory it held return on this thread.
    }
    return finished.size();
}

bool PooledPrefixStore::ready() const
{
    std::lock_guard lock(mutex_);
    return !finished_.empty();
}

bool PooledPrefixStore::busy() const
{
    std::lock_guard lock(mutex_);
    return in_flight_ || !finished_.empty();
}

void PooledPrefixStore::wait() const
{
    std::unique_lock lock(mutex_);
    changed_.wait(lock, [&] { return !finished_.empty() || !in_flight_; });
}

void PooledPrefixStore::run()
{
#if defined(__linux__)
    (void)::pthread_setname_np(::pthread_self(), "prefix-store");
#endif
    for (;;)
    {
        std::unique_ptr<Job> job;
        {
            std::unique_lock lock(mutex_);
            changed_.wait(lock, [&] { return stopping_ || !reads_.empty() || !writes_.empty(); });
            auto &queue = reads_.empty() ? writes_ : reads_; // A waiting request comes before a move.
            if (queue.empty()) return;
            job = std::move(queue.front());
            queue.pop_front();
        }
        try
        {
            switch (job->kind)
            {
                case Job::Kind::Write: job->outcome.error = writePrompt(*job); break;
                case Job::Kind::Suspend: job->outcome.error = writeExtents(*job); break;
                case Job::Kind::Read: readExtents(*job); break;
                case Job::Kind::Look: inspectNeighbours(); break;
                case Job::Kind::Drop: removeAbandoned(job->path); break;
                case Job::Kind::Erase:
                    table_[job->entry] = {};
                    unsynced_removal_ = true; // Also after a failure: a write then retries the sync and reports it.
                    if (!writeEntry(job->entry, table_[job->entry]))
                        LOG_WARN("[PooledPrefixStore] " << failure("Cannot remove a cached prompt from", path_));
                    break;
                case Job::Kind::Touch:
                {
                    auto &entry = table_[job->entry];
                    entry.used_seconds = job->prompt.used_seconds;
                    entry.retention_class = static_cast<std::uint64_t>(job->prompt.intent.cls);
                    entry.priority_seconds = job->prompt.intent.priority_seconds;
                    entry.digest = entry.expectedDigest();
                    (void)writeEntry(job->entry, entry); // Only the rank after a restart depends on it.
                    break;
                }
            }
        }
        catch (const std::exception &error)
        {
            job->outcome.error = error.what();
        }
        if (!job->transfers())
        {
            std::lock_guard lock(mutex_);
            look_finished_ |= job->kind == Job::Kind::Look;
            continue;
        }
        {
            std::lock_guard lock(mutex_);
            --in_flight_;
            finished_.push_back(std::move(job));
        }
        // The external wakeup precedes the internal notification: a waiter that
        // returns on the notification must already observe this transfer's
        // wakeup, so a consumer that reaps the finished job in poll() can rely
        // on the callback having fired for it. The callback never runs under
        // the mutex, so it may call back into the store.
        if (wakeup_) wakeup_();
        changed_.notify_all();
    }
}

bool PooledPrefixStore::writeEntry(std::uint32_t index, const FileEntry &entry)
{
    static_assert(sizeof(FileEntry) == kSector && kBlock % kSector == 0);
    return writeAt(file_->fd, std::as_bytes(std::span(&entry, 1)), kBlock + std::uint64_t{index} * kSector);
}

bool PooledPrefixStore::sync()
{
    if (::fdatasync(file_->fd) != 0) return false;
    unsynced_removal_ = false;
    return true;
}

template <typename Byte, typename Transfer>
bool PooledPrefixStore::transfer(const StoredExtent &extent, const std::vector<std::span<Byte>> &parts,
    Transfer &&move) const
{
    std::size_t position = 0;
    for (auto part : parts)
        while (!part.empty())
        {
            const auto within = position % slot_bytes_;
            const auto piece = part.first(std::min(part.size(), slot_bytes_ - within));
            if (!move(piece, offsetOf(extent.slots[position / slot_bytes_]) + within)) return false;
            part = part.subspan(piece.size());
            position += piece.size();
        }
    return true;
}

bool PooledPrefixStore::put(const StoredExtent &extent, const std::vector<std::span<const std::byte>> &parts) const
{
    return transfer(extent, parts,
        [&](std::span<const std::byte> part, std::uint64_t offset) { return writeAt(file_->fd, part, offset); });
}

std::string PooledPrefixStore::writeExtents(Job &job)
{
    // A slot may still belong to a cleared entry. That must be durable first,
    // or a crash could leave the old prompt with the new bytes.
    if (unsynced_removal_ && !sync()) return failure("cannot sync", path_);
    for (auto &write : job.writes)
    {
        if (!put(*write.extent, write.source)) return failure("cannot write", path_);
        Digest digest;
        for (const auto &part : write.source) digest.update(part);
        write.extent->digest = digest.finish();
    }
    return {};
}

std::string PooledPrefixStore::writePrompt(Job &job)
{
    if (auto error = writeExtents(job); !error.empty()) return error;
    const auto manifest = serialize(job.prompt); // Needs the digests above.
    if (manifest.size() != job.manifest->bytes) return "a manifest does not have its reserved size";
    if (!put(*job.manifest, {std::span(manifest)}) || !sync()) return failure("cannot write", path_);
    FileEntry entry{
        .manifest_bytes = manifest.size(),
        .manifest_digest = Digest::of(manifest),
        .used_seconds = job.prompt.used_seconds,
        .retention_class = static_cast<std::uint64_t>(job.prompt.intent.cls),
        .priority_seconds = job.prompt.intent.priority_seconds,
    };
    std::copy(job.manifest->slots.begin(), job.manifest->slots.end(), entry.slots);
    entry.digest = entry.expectedDigest();
    if (!writeEntry(job.entry, entry) || !sync())
    {
        const auto error = failure("cannot publish a prompt in", path_);
        // Whether the entry reached the disk is unknown. Clear it before any
        // slot of this prompt can be written again.
        (void)writeEntry(job.entry, table_[job.entry]);
        unsynced_removal_ = true;
        return error;
    }
    table_[job.entry] = entry;
    return {};
}

void PooledPrefixStore::readExtents(Job &job) const
{
    const auto fail = [&](std::string error) {
        // Another server may have removed the prompt and used its slots again.
        if (const auto &shared = job.shared)
        {
            struct stat status{};
            FileEntry entry;
            if (::stat(shared->file->path.c_str(), &status) != 0 || status.st_ino != shared->file->inode ||
                !readAt(shared->file->fd, std::as_writable_bytes(std::span(&entry, 1)), kBlock + std::uint64_t{shared->entry} * kSector) ||
                entry.manifest_digest != shared->manifest_digest)
            {
                job.outcome.gone = true;
                return;
            }
        }
        job.outcome.error = std::move(error);
    };
    for (const auto &read : job.reads)
    {
        const auto &file = read.extent->file ? *read.extent->file : *file_;
        if (!transfer(*read.extent, read.destination,
                [&](std::span<std::byte> part, std::uint64_t offset) { return readAt(file.fd, part, offset); }))
            return fail(failure("cannot read a cached prompt from", file.path));
        Digest digest;
        for (const auto &part : read.destination) digest.update(part);
        if (digest.finish() != read.extent->digest)
            return fail("a cached prompt in " + file.path + " is damaged: slot " +
                std::to_string(read.extent->slots.front()) + " does not match its digest");
    }
}

void PooledPrefixStore::inspectNeighbours()
{
    // While a server chooses its file, an unlocked one may be about to get an
    // owner. The next look is soon enough then.
    const DirectoryLock choosing(directory_, /*wait=*/false);
    if (!choosing) return;
    const auto expected = headerOf(producer_, layout_, slot_bytes_);
    std::map<std::string, Neighbour> present;
    std::vector<SharedPromptRef> prompts;
    std::vector<Abandoned> abandoned;
    for (const auto &path : storeFiles(directory_))
    {
        if (path == path_) continue;
        auto file = std::make_shared<const PrefixStoreFile>(::open(path.c_str(), O_RDONLY | O_CLOEXEC), path);
        if (file->fd < 0) continue;
        std::uint64_t used = 0;
        std::vector<FileEntry> table(kEntries);
        if (file->matches(expected) && readAt(file->fd, std::as_writable_bytes(std::span(table)), kBlock))
        {
            auto &neighbour = present.emplace(path, Neighbour{file, {}}).first->second;
            std::vector<SharedPromptRef> known(kEntries);
            // An open descriptor keeps its inode, so the same number is the same file.
            if (const auto seen = neighbours_.find(path); seen != neighbours_.end() && seen->second.file->inode == file->inode)
            {
                neighbour.file = seen->second.file;
                known = std::move(seen->second.prompts);
            }
            neighbour.prompts.resize(kEntries);
            const auto slots = (file->bytes - kFirstSlot + slot_bytes_ - 1) / slot_bytes_;
            const Claim claim = [&](std::vector<std::uint32_t> named, std::uint64_t bytes, std::uint64_t digest) -> StoredExtentRef {
                const auto outside = [&](std::uint32_t slot) { return slot >= slots; };
                if (named.size() != slotsFor(bytes) || std::any_of(named.begin(), named.end(), outside)) return {};
                if (!bytes) return emptyExtent(digest, neighbour.file);
                return std::make_shared<const StoredExtent>(StoredExtent{std::move(named), bytes, digest, neighbour.file});
            };
            std::vector<std::uint32_t> recent;
            for (std::uint32_t index = 0; index < kEntries; ++index)
                if (table[index].manifest_bytes) recent.push_back(index);
            std::stable_sort(recent.begin(), recent.end(),
                [&](auto a, auto b) { return table[a].used_seconds > table[b].used_seconds; });
            if (!recent.empty()) used = table[recent.front()].used_seconds;
            if (recent.size() > kSharedPrompts) recent.resize(kSharedPrompts);
            for (const auto index : recent)
            {
                auto &prompt = neighbour.prompts[index];
                // The digest covers the tokens and the place of every page.
                if (known[index] && known[index]->manifest_digest == table[index].manifest_digest)
                    prompt = std::move(known[index]);
                else if (auto read = readPrompt(*neighbour.file, table[index], claim))
                {
                    auto tokens = std::move(read->prompt.tokens);
                    prompt = std::make_shared<const SharedPrompt>(SharedPrompt{std::move(tokens),
                        std::move(read->prompt), neighbour.file, index, table[index].manifest_digest});
                }
                if (prompt) prompts.push_back(prompt);
            }
        }
        // Nobody else is choosing, so a file without a lock has no running
        // server. The descriptor can stay open, so the lock has to go.
        if (::flock(file->fd, LOCK_EX | LOCK_NB) != 0) continue;
        (void)::flock(file->fd, LOCK_UN);
        abandoned.push_back({path, (file->bytes + slot_bytes_ - 1) / slot_bytes_, used});
    }
    neighbours_ = std::move(present);
    std::stable_sort(prompts.begin(), prompts.end(),
        [](const auto &a, const auto &b) { return a->parts.used_seconds > b->parts.used_seconds; });
    std::lock_guard lock(mutex_);
    found_shared_.swap(prompts);
    found_abandoned_.swap(abandoned);
}

void PooledPrefixStore::removeAbandoned(const std::string &path)
{
    {
        const DirectoryLock choosing(directory_, /*wait=*/true);
        const PrefixStoreFile file(::open(path.c_str(), O_RDWR | O_CLOEXEC), path);
        // A server that has started in the meantime pays for the file from its
        // own quota. Other servers may still read this one, and an open
        // descriptor keeps the space of a file that is only unlinked.
        if (choosing && file.fd >= 0 && ::flock(file.fd, LOCK_EX | LOCK_NB) == 0 &&
            (::ftruncate(file.fd, 0) != 0 || ::unlink(path.c_str()) != 0))
            LOG_WARN("[PooledPrefixStore] " << failure("Cannot remove the abandoned file", path));
    }
    neighbours_.erase(path);
    std::lock_guard lock(mutex_);
    std::erase_if(found_shared_, [&](const auto &prompt) { return prompt->file->path == path; });
    std::erase_if(found_abandoned_, [&](const auto &file) { return file.path == path; });
}
} // namespace llaminar2
