/**
 * @file Test__DiskPrefixStorageBackend.cpp
 * @brief Device-free durability and online prefix-archive lifecycle regressions.
 *
 * Exercises the production archive worker, concurrent appends, restart-visible
 * LRU, metadata validation and retained-inode hydration. Maintenance must never
 * require inference to rewrite old payloads or abandon a selected restore.
 * Every demotion revalidates backing through the actual archive authority;
 * revalidating identical backing must not append another payload copy.
 */

#include <gtest/gtest.h>

#include "execution/prefix_cache/DiskPrefixStorageBackend.h"
#if defined(HAVE_CUDA) && defined(__linux__)
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillGridControl.h"
#include "models/deepseek4/DeepSeekV4Graph.h"
#include "models/deepseek4/DeepSeekV4GraphConfigBuilder.h"
#include "models/deepseek4/DeepSeekV4GraphExtension.h"
#include "../models/deepseek4/DeepSeekV4MetadataFixture.h"
#endif
#include "execution/prefix_cache/PrefixArchiveIOGeometry.h"
#include "execution/prefix_cache/PrefixCacheFingerprint.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "execution/prefix_cache/RamPrefixStorageBackend.h"
#include "utils/Sha256.h"
#include "execution/prefix_cache/BlockHash.h"
#include "kernels/cpu/CPUHybridRingKVCache.h"
#include "kernels/cpu/gdn/CPUGatedDeltaNet.h"
#include "utils/MPIContext.h"
#include "utils/OpenMPUtils.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <bit>
#include <cstring>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>

#include <algorithm>
#include <array>
#include <iterator>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <fstream>
#include <string>
#include <thread>
#include <sys/mman.h>
#include <sys/file.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

using namespace llaminar2;

namespace
{
    /** @brief Resolve the one live immutable payload owned by a single-block fixture. */
    std::filesystem::path singlePayloadPath(const std::filesystem::path &archive)
    {
        std::filesystem::path selected;
        for (const auto &entry : std::filesystem::directory_iterator(archive.string() + ".blocks"))
        {
            if (!selected.empty() || !entry.is_regular_file() || entry.path().extension() != ".kvblock")
                throw std::runtime_error("single-block fixture has unexpected payload storage");
            selected = entry.path();
        }
        if (selected.empty()) throw std::runtime_error("single-block fixture has no payload");
        return selected;
    }

    /** @brief Thread-local native read receipt for one actual payload extent. */
    struct PayloadReadObservation
    {
        dev_t device;
        ino_t inode;
        uint64_t begin;
        uint64_t end;
        uint64_t bytes = 0u;
        static thread_local PayloadReadObservation *active;
        /** @brief Observe payload bytes only; archive metadata lies outside this extent. */
        PayloadReadObservation(const std::filesystem::path &path, uint64_t payload_bytes)
        {
            struct stat state{};
            if (::stat(path.c_str(), &state) != 0 || active)
                throw std::runtime_error("invalid native read observation");
            device = state.st_dev;
            inode = state.st_ino;
            end = static_cast<uint64_t>(state.st_size);
            begin = end - payload_bytes;
            active = this;
        }
        /** @brief Stop observing before this stack-owned receipt retires. */
        ~PayloadReadObservation() { active = nullptr; }
    };
    thread_local PayloadReadObservation *PayloadReadObservation::active = nullptr;

    /** @brief Cross-thread syscall evidence for maintenance reading immutable payloads. */
    struct MaintenancePayloadReads
    {
        dev_t device;
        ino_t inode;
        uint64_t begin;
        uint64_t end;
        std::atomic<uint64_t> bytes{0};
        static std::atomic<MaintenancePayloadReads *> active;
        /** @brief Watch an exact committed payload extent on the native inode. */
        MaintenancePayloadReads(const std::filesystem::path &path, uint64_t payload_bytes)
        {
            struct stat state{};
            if (::stat(path.c_str(), &state) != 0 || active.load())
                throw std::runtime_error("invalid maintenance read observation");
            device = state.st_dev;
            inode = state.st_ino;
            end = static_cast<uint64_t>(state.st_size);
            begin = end - payload_bytes;
            active.store(this);
        }
        /** @brief Retire only after the observed maintenance frontier is joined. */
        ~MaintenancePayloadReads() { active.store(nullptr); }
    };
    std::atomic<MaintenancePayloadReads *> MaintenancePayloadReads::active{nullptr};

    /** @brief Inject one EIO only for an exact stat-authenticated journal read extent. */
    struct JournalNativeReadFailure
    {
        dev_t device{};
        ino_t inode{};
        off_t offset = 0;
        size_t bytes = 0;
        std::atomic<bool> injected{false};
        static std::atomic<JournalNativeReadFailure *> active;
        /** @brief Arm metadata only; no open descriptor or payload is retained here. */
        JournalNativeReadFailure(const std::filesystem::path &journal, off_t begin, size_t count)
            : offset(begin), bytes(count)
        {
            struct stat state{};
            if (::stat(journal.c_str(), &state) != 0 || count == 0)
                throw std::runtime_error("invalid journal native-read failure extent");
            device = state.st_dev;
            inode = state.st_ino;
            JournalNativeReadFailure *empty = nullptr;
            if (!active.compare_exchange_strong(empty, this))
                throw std::runtime_error("overlapping journal read failures");
        }
        /** @brief All selected public reads have returned before disarming this owner. */
        ~JournalNativeReadFailure() { active.store(nullptr); }
        /** @return Whether this exact real read receives the sole injected EIO. */
        bool matches(int descriptor, off_t begin, size_t count)
        {
            if (begin != offset || count != bytes) return false;
            struct stat state{};
            return ::fstat(descriptor, &state) == 0 && state.st_dev == device && state.st_ino == inode &&
                !injected.exchange(true);
        }
    };
    std::atomic<JournalNativeReadFailure *> JournalNativeReadFailure::active{nullptr};

    /** @brief One exact native unlink failure after the new journal frontier commits. */
    struct PayloadRetirementFailure
    {
        std::string path;
        std::atomic<bool> injected{false};
        static std::atomic<PayloadRetirementFailure *> active;
        /** @brief Arm one owned file only; every other unlink remains native. */
        explicit PayloadRetirementFailure(const std::filesystem::path &target) : path(target.string())
        {
            PayloadRetirementFailure *expected = nullptr;
            if (!active.compare_exchange_strong(expected, this))
                throw std::runtime_error("overlapping retirement failure observers");
        }
        /** @brief Disarm before this exact pathname storage retires. */
        ~PayloadRetirementFailure() { active.store(nullptr); }
    };
    std::atomic<PayloadRetirementFailure *> PayloadRetirementFailure::active{nullptr};

    /** @brief Hold one actual journal-directory fsync before its durable publication. */
    class JournalPublicationBarrier
    {
    public:
        static std::atomic<JournalPublicationBarrier *> active;
        /** @brief Match only this archive's parent directory; payload fsyncs stay native. */
        explicit JournalPublicationBarrier(DiskPrefixStorageBackend &backend)
            : backend_(backend), entered_(entered_signal_.get_future()),
              resume_(resume_signal_.get_future().share())
        {
            struct stat state{};
            if (::stat(backend.archivePath().parent_path().c_str(), &state) != 0)
                throw std::runtime_error("invalid journal publication observation");
            device_ = state.st_dev;
            inode_ = state.st_ino;
            JournalPublicationBarrier *expected = nullptr;
            if (!active.compare_exchange_strong(expected, this))
                throw std::runtime_error("overlapping journal publication observers");
        }
        /** @brief Release and join the worker before observer storage retires, also on assertion failure. */
        ~JournalPublicationBarrier()
        {
            resume_signal_.set_value();
            (void)backend_.waitForCompaction();
            active.store(nullptr);
        }
        /** @return Whether the real native directory publication reached this observer. */
        bool waitForPublication()
        {
            return entered_.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        }
        /** @brief Suspend only the first fsync of the selected journal directory. */
        void observe(int fd)
        {
            struct stat state{};
            if (::fstat(fd, &state) != 0 || state.st_dev != device_ || state.st_ino != inode_ ||
                claimed_.exchange(true)) return;
            entered_signal_.set_value();
            resume_.wait();
        }

    private:
        DiskPrefixStorageBackend &backend_;
        dev_t device_{};
        ino_t inode_{};
        std::promise<void> entered_signal_;
        std::promise<void> resume_signal_;
        std::future<void> entered_;
        std::shared_future<void> resume_;
        std::atomic<bool> claimed_{false};
    };
    std::atomic<JournalPublicationBarrier *> JournalPublicationBarrier::active{nullptr};
}

/** @brief Preserve native fsync while allowing a test to hold one exact publication frontier. */
extern "C" int fsync(int fd)
{
    const int saved_errno = errno;
    if (auto *barrier = JournalPublicationBarrier::active.load()) barrier->observe(fd);
    errno = saved_errno;
    return static_cast<int>(::syscall(SYS_fsync, fd));
}

/** @brief Preserve real native unlink semantics except for one explicitly armed failure. */
extern "C" int unlink(const char *path) noexcept
{
    if (auto *failure = PayloadRetirementFailure::active.load();
        failure && failure->path == path && !failure->injected.exchange(true))
    {
        errno = EIO;
        return -1;
    }
    return static_cast<int>(::syscall(SYS_unlinkat, AT_FDCWD, path, 0));
}

/**
 * @brief Observe real foreground archive reads without changing their bytes or return value.
 * @param fd Native source descriptor.
 * @param destination Exact production read destination.
 * @param bytes Requested native extent.
 * @param offset Absolute source position.
 * @return Unmodified native syscall result; no synthetic payload path is used.
 */
extern "C" ssize_t pread(int fd, void *destination, size_t bytes, off_t offset)
{
    const int incoming_errno = errno;
    if (auto *failure = JournalNativeReadFailure::active.load(); failure && failure->matches(fd, offset, bytes))
    {
        errno = EIO;
        return -1;
    }
    errno = incoming_errno;
    const auto result = static_cast<ssize_t>(::syscall(SYS_pread64, fd, destination, bytes, offset));
    const int saved_errno = errno;
    if (auto *observer = PayloadReadObservation::active; observer && result > 0 && offset >= 0)
    {
        struct stat state{};
        if (::fstat(fd, &state) == 0 && state.st_dev == observer->device && state.st_ino == observer->inode)
        {
            const auto first = std::max<uint64_t>(offset, observer->begin);
            const auto last = std::min<uint64_t>(static_cast<uint64_t>(offset) + result, observer->end);
            if (last > first) observer->bytes += last - first;
        }
    }
    if (auto *observer = MaintenancePayloadReads::active.load(); observer && result > 0 && offset >= 0)
    {
        struct stat state{};
        if (::fstat(fd, &state) == 0 && state.st_dev == observer->device && state.st_ino == observer->inode)
        {
            const auto first = std::max<uint64_t>(offset, observer->begin);
            const auto last = std::min<uint64_t>(static_cast<uint64_t>(offset) + result, observer->end);
            if (last > first) observer->bytes.fetch_add(last - first);
        }
    }
    errno = saved_errno;
    return result;
}

namespace
{
    constexpr const char *kModelArtifactIdentity =
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    /** @brief Small valid attention block, with a terminal payload section. */
    PrefixPayloadLayout makeLayout()
    {
        PrefixPayloadLayout layout;
        layout.block_size = 2;
        layout.fa_layers = 1;
        layout.total_layers = 1;
        layout.bytes_per_fa_layer_k = 8;
        layout.bytes_per_fa_layer_v = 8;
        layout.includes_terminal_logits = true;
        layout.terminal_logits_bytes = 12;
        return layout;
    }

    /** @return Stable key independent of hardware, model files or timing. */
    PrefixCacheKey testKey()
    {
        return makePrefixCacheKey(0x12345678, 0, 0, 0, {1, 2});
    }

    /** @return One uniquely owned temporary directory for this test lifetime. */
    std::filesystem::path tempDir()
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        return std::filesystem::temp_directory_path() / ("llaminar_prefix_disk_" + std::to_string(stamp));
    }

    /** @return Model-addressed archive within the exact owned temporary root. */
    std::filesystem::path archivePath(const std::filesystem::path &directory)
    {
        return directory /
               (std::string(kModelArtifactIdentity) + ".kvcache");
    }

    /** @brief Admit exactly one production archive scratch on rank zero. */
    std::shared_ptr<PhysicalMemoryAuthority> makeArchiveAuthority()
    {
        constexpr size_t kHostBytes = 64u * 1024u * 1024u;
        PhysicalMemoryPlanBuilder builder;
        builder.add(
            PhysicalMemoryResource{
                .world_rank = 0,
                .device = DeviceId::cpu(),
                .total_bytes = kHostBytes,
                .admission_available_bytes = kHostBytes,
            },
            PhysicalMemoryOwner::PrefixArchiveStaging,
            PrefixArchiveIOGeometry::scratchBytes());
        auto admission = std::make_shared<
            const PhysicalMemoryPlanAdmissionCertificate>(builder.build());
        return std::make_shared<PhysicalMemoryAuthority>(
            std::move(admission), 0);
    }
} // namespace

/** @test Engine-only cleanup: a foreign payload-directory entry refuses recovery and survives. */
TEST(Test__DiskPrefixStorageBackend, ForeignPayloadEntryRefusesRecoveryAndSurvives)
{
    const auto dir = tempDir();
    const auto payload = std::filesystem::path(archivePath(dir).string() + ".blocks");
    std::filesystem::create_directories(payload);
    const auto foreign = payload / "user-notes.txt";
    {
        std::ofstream out(foreign);
        out << "not an engine payload";
    }
    std::string error;
    DiskPrefixStorageBackend disk(archivePath(dir), 1024, kModelArtifactIdentity);
    // A foreign (non-engine) entry must refuse recovery and must NEVER be
    // unlinked: cleanup is engine-only, the archive never owns this file.
    EXPECT_FALSE(disk.ready()) << disk.initializationError();
    EXPECT_NE(disk.initializationError().find(foreign.filename().string()),
        std::string::npos);
    EXPECT_TRUE(std::filesystem::exists(foreign)); // Never deleted.
    EXPECT_EQ(
        (std::ifstream(foreign).rdbuf()->in_avail()),
        static_cast<int>(std::string("not an engine payload").size()));
}

/**
 * @test Produce a retired archive through the actual current writer for the independent audit.
 *
 * With no export option this remains an ordinary small device-free native case.
 * The explicit preflight qualifier supplies an empty owned directory, runs only
 * this case, then observes journal metadata and payload inode extents in Python.
 * No fixture payload is read back or hashed by that audit. The native writer's
 * real put/touch/capacity-eviction path, including nonempty runtime state, prevents
 * an authored old-format fixture from silently certifying a changed writer.
 */
TEST(Test__DiskPrefixStorageBackend, MetadataAuditCurrentWriterProducesRetiredArchive)
{
    const char *const export_directory = std::getenv("LLAMINAR_TEST_PREFIX_METADATA_AUDIT_DIRECTORY");
    const bool exported = export_directory && export_directory[0] != '\0';
    const auto directory = exported ? std::filesystem::path(export_directory) : tempDir();
    if (exported)
    {
        ASSERT_TRUE(directory.is_absolute());
        ASSERT_FALSE(std::filesystem::is_symlink(directory));
        ASSERT_TRUE(std::filesystem::is_directory(directory));
        ASSERT_TRUE(std::filesystem::is_empty(directory));
    }
    struct Cleanup
    {
        std::filesystem::path directory;
        bool retained;
        /** @brief Qualifier owns exported evidence; ordinary Unit owns temporary cleanup. */
        ~Cleanup()
        {
            if (!retained) { std::error_code ignored; std::filesystem::remove_all(directory, ignored); }
        }
    } cleanup{directory, exported};
    const auto layout = makeLayout();
    RamPrefixStorageBackend ram(256u);
    auto a = ram.allocate(testKey(), layout);
    auto b = ram.allocate(makePrefixCacheKey(0x12345678, 0, 1, 2, {3, 4}), layout);
    ASSERT_TRUE(a.valid());
    ASSERT_TRUE(b.valid());
    ASSERT_TRUE(ram.attachModelRuntimeState(&a, std::make_shared<std::vector<uint8_t>>(8u, 0x18)));
    ASSERT_TRUE(ram.attachModelRuntimeState(&b, std::make_shared<std::vector<uint8_t>>(8u, 0x29)));
    ASSERT_EQ(a.total_bytes, b.total_bytes);
    for (const auto *handle : {&a, &b})
    {
        std::fill_n(static_cast<uint8_t *>(handle->kv_payload), handle->kvBytes(), uint8_t{0x31});
        std::fill_n(static_cast<uint8_t *>(handle->terminal_logits), handle->terminalLogitsBytes(), uint8_t{0x42});
    }
    const auto budget = a.total_bytes;
    {
        DiskPrefixStorageBackend disk(archivePath(directory), budget, kModelArtifactIdentity);
        ASSERT_TRUE(disk.ready()) << disk.initializationError();
        PrefixBlockHandle stored;
        std::string error;
        ASSERT_TRUE(disk.writeBlock(a, &stored, nullptr, &error)) << error;
        ASSERT_TRUE(disk.writeBlock(a, &stored, nullptr, &error)) << error; // Actual metadata-only touch.
        ASSERT_TRUE(disk.writeBlock(b, &stored, nullptr, &error)) << error; // Actual capacity retirement of a.
        ASSERT_TRUE(disk.writeBlock(b, &stored, nullptr, &error)) << error;
        ASSERT_TRUE(disk.waitForCompaction(&error)) << error;
        const auto usage = disk.telemetry()->snapshot();
        EXPECT_EQ(usage.entries, 1u);
        EXPECT_EQ(usage.used_bytes, budget);
    } // Join native writer/maintenance before the independent auditor may open metadata.
    std::ofstream metadata(directory / "native-writer-fixture.json");
    ASSERT_TRUE(metadata);
    metadata << nlohmann::json{{"schema", "llaminar.test.prefix_archive_native_fixture.v1"},
        {"budget_bytes", budget}, {"expected_entries", 1u}, {"expected_payload_bytes", budget},
        {"model_artifact_identity", kModelArtifactIdentity}}.dump() << '\n';
    metadata.flush();
    ASSERT_TRUE(metadata);
}

/** @brief Archive-owned gauges survive restart; counters distinguish writes, touches, selected reads and evictions. */
TEST(Test__DiskPrefixStorageBackend, TelemetryOccupancyTrafficAndRestart)
{
    const auto directory = tempDir();
    const auto layout = makeLayout();
    const auto bytes = layout.totalBytes();
    RamPrefixStorageBackend ram(bytes * 2);
    const auto a = ram.allocate(testKey(), layout);
    const auto b = ram.allocate(makePrefixCacheKey(0x12345678, 0, 1, 2, {3, 4}), layout);
    ASSERT_TRUE(a.valid());
    ASSERT_TRUE(b.valid());
    {
        auto disk = std::make_shared<DiskPrefixStorageBackend>(
            archivePath(directory), bytes, kModelArtifactIdentity);
        ASSERT_TRUE(disk->ready()) << disk->initializationError();
        const auto telemetry = disk->telemetry();
        PrefixBlockHandle stored;
        std::string error;
        ASSERT_TRUE(disk->writeBlock(a, &stored, nullptr, &error)) << error;
        ASSERT_TRUE(disk->writeBlock(a, &stored, nullptr, &error)) << error;
        auto observation = telemetry->snapshot();
        EXPECT_EQ(observation.used_bytes, bytes);
        EXPECT_EQ(observation.entries, 1u);
        EXPECT_EQ(observation.activity.operations[static_cast<size_t>(PrefixTierEvent::Write)], 1u);
        EXPECT_EQ(observation.activity.bytes[static_cast<size_t>(PrefixTierEvent::Write)], bytes);
        EXPECT_EQ(observation.activity.operations[static_cast<size_t>(PrefixTierEvent::BackingReuse)], 1u);
        EXPECT_EQ(observation.activity.bytes[static_cast<size_t>(PrefixTierEvent::BackingReuse)], 0u);
        RamPrefixStorageBackend target(bytes);
        auto ticket = disk->captureLookupSource(a.key, layout, &error);
        ASSERT_TRUE(ticket.has_value()) << error;
        ASSERT_TRUE(disk->selectHydrationSections(*ticket, PrefixPayloadReadSet::SequenceRows, &error)) << error;
        PrefixBlockHandle hydrated;
        ASSERT_TRUE(disk->hydrateSelected(*ticket, target, &hydrated, &error)) << error;
        observation = telemetry->snapshot();
        EXPECT_EQ(observation.activity.operations[static_cast<size_t>(PrefixTierEvent::Read)], 1u);
        EXPECT_EQ(observation.activity.bytes[static_cast<size_t>(PrefixTierEvent::Read)], a.kvBytes());
        EXPECT_LT(a.kvBytes(), bytes); // Endpoint logits were not transferred.
        ASSERT_TRUE(disk->writeBlock(b, &stored, nullptr, &error)) << error;
        observation = telemetry->snapshot();
        EXPECT_EQ(observation.used_bytes, bytes);
        EXPECT_EQ(observation.activity.operations[static_cast<size_t>(PrefixTierEvent::Eviction)], 1u);
        EXPECT_EQ(observation.activity.bytes[static_cast<size_t>(PrefixTierEvent::Eviction)], bytes);
        ASSERT_TRUE(disk->waitForCompaction(&error)) << error;
        const auto before_poll = telemetry->snapshot();
        PayloadReadObservation reads(singlePayloadPath(archivePath(directory)), bytes);
        for (int i = 0; i < 20; ++i) EXPECT_EQ(telemetry->snapshot().revision, before_poll.revision);
        EXPECT_EQ(reads.bytes, 0u);
    }
    {
        DiskPrefixStorageBackend reopened(archivePath(directory), bytes, kModelArtifactIdentity);
        ASSERT_TRUE(reopened.ready()) << reopened.initializationError();
        const auto observation = reopened.telemetry()->snapshot();
        EXPECT_EQ(observation.used_bytes, bytes);
        EXPECT_EQ(observation.entries, 1u);
        for (const auto count : observation.activity.operations) EXPECT_EQ(count, 0u);
    }
    std::filesystem::remove_all(directory);
}

/**
 * @brief Demotion reuses exact backing across append, replacement and compaction.
 *
 * An identical publication writes metadata only. Changed bytes and deleted
 * records require a new payload, while compaction retains the exact backing.
 * Native reads and actual file extents establish correctness and economy.
 */
TEST(Test__DiskPrefixStorageBackend, IdempotentPublicationPreservesPayloadAndBudget)
{
    const auto directory = tempDir();
    auto layout = makeLayout();
    layout.bytes_per_fa_layer_k = 16 * 1024;
    layout.bytes_per_fa_layer_v = 16 * 1024;
    RamPrefixStorageBackend ram(layout.totalBytes());
    auto source = ram.allocate(testKey(), layout);
    ASSERT_TRUE(source.valid());
    std::fill_n(static_cast<uint8_t *>(source.kv_payload), source.kvBytes(), 0x31);
    PrefixBlockHandle last;
    {
        DiskPrefixStorageBackend disk(archivePath(directory), layout.totalBytes(),
                                      kModelArtifactIdentity);
        ASSERT_TRUE(disk.ready()) << disk.initializationError();
        std::string error;
        PrefixArchiveWriteDisposition disposition;
        PrefixBlockHandle original;
        ASSERT_TRUE(disk.writeBlock(source, &original, nullptr, &error, &disposition)) << error;
        EXPECT_EQ(disposition, PrefixArchiveWriteDisposition::Stored);
        const auto before = std::filesystem::file_size(archivePath(directory));
        ASSERT_TRUE(disk.writeBlock(source, &last, nullptr, &error, &disposition)) << error;
        EXPECT_EQ(disposition, PrefixArchiveWriteDisposition::Reused);
        EXPECT_LT(std::filesystem::file_size(archivePath(directory)) - before, 1024u)
            << "Revalidation may append a touch, never another payload";

        // Recomputed bytes belong to a fresh immutable payload generation.
        ASSERT_TRUE(ram.release(source));
        source = ram.allocate(testKey(), layout);
        std::fill_n(static_cast<uint8_t *>(source.kv_payload), source.kvBytes(), 0x31);
        static_cast<uint8_t *>(source.kv_payload)[0] = 0x52;
        ASSERT_TRUE(disk.writeBlock(source, &last, nullptr, &error, &disposition)) << error;
        EXPECT_EQ(disposition, PrefixArchiveWriteDisposition::Stored);
        ASSERT_TRUE(disk.requestCompaction(&error)) << error;
        ASSERT_TRUE(disk.waitForCompaction(&error)) << error;
        const auto discovered = disk.compatibleEntries(testKey().fingerprint, layout, &error);
        ASSERT_EQ(discovered.size(), 1u) << error;
        PrefixBlockHandle hydrated;
        ASSERT_TRUE(disk.readBlock(testKey(), layout, &hydrated, &error)) << error;
        ASSERT_TRUE(hydrated.kv_storage);
        EXPECT_EQ(hydrated.kv_storage->front(), 0x52);
        EXPECT_TRUE(std::all_of(hydrated.kv_storage->begin() + 1,
                               hydrated.kv_storage->end(),
                               [](uint8_t value) { return value == 0x31; }));
        EXPECT_EQ(disk.usedBytes(), layout.totalBytes());
        const auto compacted_bytes = std::filesystem::file_size(archivePath(directory));
        ASSERT_TRUE(disk.writeBlock(source, &last, nullptr, &error, &disposition)) << error;
        EXPECT_EQ(disposition, PrefixArchiveWriteDisposition::Reused);
        EXPECT_LT(std::filesystem::file_size(archivePath(directory)) - compacted_bytes, 1024u);
        ASSERT_TRUE(disk.release(last));
        ASSERT_TRUE(disk.writeBlock(source, &last, nullptr, &error, &disposition)) << error;
        EXPECT_EQ(disposition, PrefixArchiveWriteDisposition::Stored);
    }
    std::filesystem::remove_all(directory);
}

/** @brief New payload generations and changed metadata cannot reuse an older record. */
TEST(Test__DiskPrefixStorageBackend, IdempotentPublicationAuthenticatesPayloadGeneration)
{
    const auto directory = tempDir();
    {
        auto layout = makeLayout();
        layout.includes_hybrid_state = true;
        layout.hybrid_state_bytes = 8;
        layout.hybrid_host_state_bytes = 8;
        layout.includes_mtp_state = true;
        layout.mtp_kv_bytes = 8;
        layout.includes_terminal_hidden = true;
        layout.terminal_hidden_bytes = 8;
        RamPrefixStorageBackend ram(256);
        auto source = ram.allocate(testKey(), layout);
        ASSERT_TRUE(source.valid());
        ASSERT_TRUE(ram.attachModelRuntimeState(&source,
            std::make_shared<std::vector<uint8_t>>(8, 0x18)));
        const std::array<std::pair<void *, size_t>, 6> sections{{
            {source.kv_payload, source.kvBytes()},
            {source.hybrid_payload, source.hybridBytes()},
            {source.mtp_payload, source.layout.mtpKVBytes()},
            {source.terminal_hidden, source.terminalHiddenBytes()},
            {source.terminal_logits, source.terminalLogitsBytes()},
            {source.model_runtime_state_storage->data(), source.model_runtime_state_storage->size()},
        }};
        DiskPrefixStorageBackend disk(archivePath(directory), 256, kModelArtifactIdentity);
        for (const auto &[address, bytes] : sections)
        {
            ASSERT_TRUE(address);
            ASSERT_GT(bytes, 0u);
            std::fill_n(static_cast<uint8_t *>(address), bytes, 0x18);
        }
        PrefixArchiveWriteDisposition disposition;
        std::string error;
        ASSERT_TRUE(disk.writeBlock(source, nullptr, nullptr, &error, &disposition)) << error;
        for (size_t section = 0; section < sections.size(); ++section)
        {
            SCOPED_TRACE(section);
            const auto prior_identity = source.payload_identity;
            ASSERT_TRUE(ram.release(source));
            source = ram.allocate(testKey(), layout);
            ASSERT_TRUE(ram.attachModelRuntimeState(&source,
                std::make_shared<std::vector<uint8_t>>(8, 0x39)));
            EXPECT_NE(source.payload_identity, prior_identity);
            ASSERT_TRUE(disk.writeBlock(source, nullptr, nullptr, &error, &disposition)) << error;
            EXPECT_EQ(disposition, PrefixArchiveWriteDisposition::Stored);
            ASSERT_TRUE(disk.writeBlock(source, nullptr, nullptr, &error, &disposition)) << error;
            EXPECT_EQ(disposition, PrefixArchiveWriteDisposition::Reused);
        }
        source.has_terminal_hidden = !source.has_terminal_hidden;
        ASSERT_TRUE(disk.writeBlock(source, nullptr, nullptr, &error, &disposition)) << error;
        EXPECT_EQ(disposition, PrefixArchiveWriteDisposition::Stored);
    }
    std::filesystem::remove_all(directory);
}

TEST(Test__DiskPrefixStorageBackend,
     SharedProductionArchiveOwnsExactlyOneCanonicalScratchClaim)
{
    const auto dir = tempDir();
    const auto cleanup = [&]() { std::filesystem::remove_all(dir); };
    auto authority = makeArchiveAuthority();
    std::string error;

    auto first = DiskPrefixStorageBackend::openShared(
        archivePath(dir),
        1024u,
        kModelArtifactIdentity,
        authority,
        &error);
    ASSERT_NE(first, nullptr) << error;
    EXPECT_EQ(
        authority->claimedBytes(
            DeviceId::cpu(),
            PhysicalMemoryOwner::PrefixArchiveStaging,
            PhysicalMemoryMaterializationKind::NewAllocation),
        PrefixArchiveIOGeometry::scratchBytes());

    auto second = DiskPrefixStorageBackend::openShared(
        archivePath(dir),
        1024u,
        kModelArtifactIdentity,
        authority,
        &error);
    ASSERT_EQ(second.get(), first.get());
    EXPECT_EQ(
        authority->claimedBytes(
            DeviceId::cpu(),
            PhysicalMemoryOwner::PrefixArchiveStaging,
            PhysicalMemoryMaterializationKind::NewAllocation),
        PrefixArchiveIOGeometry::scratchBytes())
        << "LocalTP users must share the one admitted archive I/O buffer.";

    second.reset();
    first.reset();
    EXPECT_EQ(
        authority->claimedBytes(
            DeviceId::cpu(),
            PhysicalMemoryOwner::PrefixArchiveStaging,
            PhysicalMemoryMaterializationKind::NewAllocation),
        0u);
    cleanup();
}

/** @test Explicit maintenance executes off the caller and preserves restart LRU. */
TEST(Test__DiskPrefixStorageBackend, BackgroundCompactionPreservesCommittedLRU)
{
    const auto dir = tempDir();
    auto layout = makeLayout();
    const auto a = testKey();
    const auto b = makePrefixCacheKey(a.fingerprint, 0, 1, 2, {3, 4});
    const auto c = makePrefixCacheKey(a.fingerprint, 0, 2, 4, {5, 6});
    const size_t budget = 2u * layout.totalBytes();
    {
        RamPrefixStorageBackend ram(3u * layout.totalBytes());
        DiskPrefixStorageBackend disk(archivePath(dir), budget, kModelArtifactIdentity);
        std::string error;
        for (const auto &key : {a, b})
        {
            auto handle = ram.allocate(key, layout);
            ASSERT_TRUE(handle.valid());
            std::fill(handle.kv_storage->begin(), handle.kv_storage->end(),
                      key == a ? 0x31 : 0x42);
            ASSERT_TRUE(disk.writeBlock(handle, nullptr, nullptr, &error)) << error;
        }
        PrefixBlockHandle hydrated;
        ASSERT_TRUE(disk.readBlock(a, layout, &hydrated, &error)) << error;
        ASSERT_TRUE(disk.requestCompaction(&error)) << error;
        ASSERT_TRUE(disk.waitForCompaction(&error)) << error;
        const auto status = disk.compactionStatus();
        EXPECT_EQ(status.state, DiskPrefixStorageBackend::CompactionState::Idle);
        EXPECT_EQ(status.publications, 1u);
        EXPECT_NE(status.last_executor, std::this_thread::get_id())
            << "Live inference must not execute archive payload maintenance";
    }
    {
        DiskPrefixStorageBackend reopened(archivePath(dir), budget, kModelArtifactIdentity);
        RamPrefixStorageBackend ram(layout.totalBytes());
        auto handle = ram.allocate(c, layout);
        std::vector<PrefixCacheKey> evicted;
        std::string error;
        ASSERT_TRUE(reopened.writeBlock(handle, nullptr, &evicted, &error)) << error;
        ASSERT_EQ(evicted.size(), 1u);
        EXPECT_EQ(evicted.front(), b) << "Compaction must preserve A's durable touch";
        PrefixBlockHandle hydrated;
        ASSERT_TRUE(reopened.readBlock(a, layout, &hydrated, &error)) << error;
        EXPECT_TRUE(std::all_of(hydrated.kv_storage->begin(), hydrated.kv_storage->end(),
                               [](uint8_t byte) { return byte == 0x31; }));
    }
    std::filesystem::remove_all(dir);
}

/** @test A selected, logically evicted record survives another backend's rename. */
TEST(Test__DiskPrefixStorageBackend, HydrationSurvivesBackgroundInodeReplacement)
{
    const auto dir = tempDir();
    auto layout = makeLayout();
    const auto key = testKey();
    {
        auto reader = std::make_shared<DiskPrefixStorageBackend>(
            archivePath(dir), layout.totalBytes(), kModelArtifactIdentity);
        RamPrefixStorageBackend ram(layout.totalBytes());
        auto original = ram.allocate(key, layout);
        std::fill(original.kv_storage->begin(), original.kv_storage->end(), 0xab);
        std::fill(original.terminal_logits_storage->begin(),
                  original.terminal_logits_storage->end(), 0xcd);
        std::string error;
        ASSERT_TRUE(reader->writeBlock(original, nullptr, nullptr, &error)) << error;
        auto ticket = reader->beginHydration(key, layout, &error);
        ASSERT_TRUE(ticket.has_value()) << error;

        DiskPrefixStorageBackend peer(archivePath(dir), layout.totalBytes(), kModelArtifactIdentity);
        auto replacement = original;
        replacement.key = makePrefixCacheKey(key.fingerprint, 0, 1, 2, {9, 10});
        ASSERT_TRUE(peer.writeBlock(replacement, nullptr, nullptr, &error)) << error;
        ASSERT_TRUE(peer.requestCompaction(&error)) << error;
        ASSERT_TRUE(peer.waitForCompaction(&error)) << error;
        EXPECT_EQ(peer.compactionStatus().publications, 1u);

        // Drop the RAM owner before filling final storage: the old inode, not
        // a second payload copy, is the ticket's only surviving byte authority.
        ram.release(original);
        original = {};
        replacement = {};
        PrefixBlockHandle restored;
        ASSERT_TRUE(reader->hydrateSelected(*ticket, ram, &restored, &error)) << error;
        EXPECT_EQ(restored.key, key);
        EXPECT_TRUE(std::all_of(restored.kv_storage->begin(), restored.kv_storage->end(),
                               [](uint8_t byte) { return byte == 0xab; }));
        EXPECT_TRUE(std::all_of(restored.terminal_logits_storage->begin(),
                               restored.terminal_logits_storage->end(),
                               [](uint8_t byte) { return byte == 0xcd; }));
        EXPECT_FALSE(reader->hydrateSelected(*ticket, ram, &restored, &error));
    }
    std::filesystem::remove_all(dir);
}

/** @test Metadata reuse must work even when every RAM payload address forbids reads. */
TEST(Test__DiskPrefixStorageBackend, MetadataOnlyReuseSkipsPayloadAccess)
{
    const auto directory = tempDir();
    {
        auto layout = makeLayout();
        layout.includes_hybrid_state = layout.includes_mtp_state = layout.includes_terminal_hidden = true;
        layout.hybrid_host_state_bytes = layout.hybrid_state_bytes = 32u;
        layout.mtp_kv_bytes = 16u;
        layout.terminal_hidden_bytes = 8u;
        RamPrefixStorageBackend ram(256u);
        auto source = ram.allocate(testKey(), layout);
        ASSERT_TRUE(ram.attachModelRuntimeState(&source, std::make_shared<std::vector<uint8_t>>(8u, 0x71)));
        DiskPrefixStorageBackend disk(archivePath(directory), 256u, kModelArtifactIdentity);
        std::string error;
        PrefixArchiveWriteDisposition disposition;
        ASSERT_TRUE(disk.writeBlock(source, nullptr, nullptr, &error, &disposition)) << error;
        ASSERT_EQ(disposition, PrefixArchiveWriteDisposition::Stored);
        const auto page_bytes = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
        void *page = ::mmap(nullptr, page_bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_NE(page, MAP_FAILED);
        auto owner = std::shared_ptr<void>(page, [page_bytes](void *address) { ::munmap(address, page_bytes); });
        auto retained = source;
        retained.kv_payload = retained.hybrid_payload = retained.mtp_payload = page;
        retained.terminal_hidden = retained.terminal_logits = page;
        retained.model_runtime_state_storage = std::make_shared<PrefixRuntimeStateStorage>(owner, 8u);
        PayloadReadObservation observation(singlePayloadPath(disk.archivePath()), source.total_bytes);
        ASSERT_TRUE(disk.writeBlock(retained, nullptr, nullptr, &error, &disposition)) << error;
        EXPECT_EQ(disposition, PrefixArchiveWriteDisposition::Reused);
        EXPECT_EQ(observation.bytes, 0u);
    }
    std::filesystem::remove_all(directory);
}

/** @test A retained version survives replacement without changing its successor's LRU. */
TEST(Test__DiskPrefixStorageBackend, MetadataSelectionRetainsVersionAndRecency)
{
    const auto directory = tempDir();
    {
        const auto layout = makeLayout();
        const auto a = testKey();
        const auto b = makePrefixCacheKey(a.fingerprint, 0, 1, 2, {3, 4});
        const auto c = makePrefixCacheKey(a.fingerprint, 0, 2, 4, {5, 6});
        RamPrefixStorageBackend ram(3u * layout.totalBytes());
        auto disk = std::make_shared<DiskPrefixStorageBackend>(
            archivePath(directory), 2u * layout.totalBytes(), kModelArtifactIdentity);
        auto source = ram.allocate(a, layout);
        std::fill_n(static_cast<uint8_t *>(source.kv_payload), source.kvBytes(), 0x31);
        const auto original_identity = source.payload_identity;
        std::string error;
        ASSERT_TRUE(disk->writeBlock(source, nullptr, nullptr, &error)) << error;
        auto ticket = disk->captureLookupSource(a, layout, &error);
        ASSERT_TRUE(ticket) << error;

        ASSERT_TRUE(ram.release(source));
        source = ram.allocate(a, layout);
        std::fill_n(static_cast<uint8_t *>(source.kv_payload), source.kvBytes(), 0x52);
        ASSERT_NE(source.payload_identity, original_identity);
        ASSERT_TRUE(disk->writeBlock(source, nullptr, nullptr, &error)) << error;
        auto second = ram.allocate(b, layout);
        ASSERT_TRUE(disk->writeBlock(second, nullptr, nullptr, &error)) << error;
        ASSERT_TRUE(disk->requestCompaction(&error)) << error;
        ASSERT_TRUE(disk->waitForCompaction(&error)) << error;

        ASSERT_TRUE(disk->selectHydrationSections(*ticket, PrefixPayloadReadSet::WholeArchive, &error)) << error;
        RamPrefixStorageBackend destination(layout.totalBytes());
        PrefixBlockHandle restored;
        ASSERT_TRUE(disk->hydrateSelected(*ticket, destination, &restored, &error)) << error;
        EXPECT_EQ(restored.payload_identity, original_identity);
        EXPECT_TRUE(std::all_of(restored.kv_storage->begin(), restored.kv_storage->end(),
            [](uint8_t byte) { return byte == 0x31; }));

        // Both selection and hydration of the old version must leave the new
        // A older than B. C therefore evicts A, proving actual victim order.
        auto third = ram.allocate(c, layout);
        std::vector<PrefixCacheKey> evicted;
        ASSERT_TRUE(disk->writeBlock(third, nullptr, &evicted, &error)) << error;
        ASSERT_EQ(evicted.size(), 1u);
        EXPECT_EQ(evicted.front(), a);
    }
    std::filesystem::remove_all(directory);
}

/** @test An incompatible archive is rejected intact rather than reinterpreted or erased. */
TEST(Test__DiskPrefixStorageBackend, MetadataFormatRejectsLegacyArchiveIntact)
{
    // Version 5 stored per-attention-layer auxiliary strides; v6 packs blocks.
    for (const char version : {1, 2, 3, 4, 5})
    {
        SCOPED_TRACE(static_cast<unsigned>(version));
        const auto directory = tempDir();
        {
            RamPrefixStorageBackend ram(1024u);
            auto source = ram.allocate(testKey(), makeLayout());
            DiskPrefixStorageBackend disk(archivePath(directory), 1024u, kModelArtifactIdentity);
            std::string error;
            ASSERT_TRUE(disk.writeBlock(source, nullptr, nullptr, &error)) << error;
        }
        std::fstream archive(archivePath(directory), std::ios::binary | std::ios::in | std::ios::out);
        archive.seekp(8);
        const std::array<char, 4> legacy_version{version, 0, 0, 0};
        archive.write(legacy_version.data(), legacy_version.size());
        archive.seekg(0);
        const std::string before((std::istreambuf_iterator<char>(archive)), {});
        archive.close();
        {
            DiskPrefixStorageBackend reopened(archivePath(directory), 1024u, kModelArtifactIdentity);
            EXPECT_FALSE(reopened.ready());
            EXPECT_NE(reopened.initializationError().find("header"), std::string::npos);
            EXPECT_NE(reopened.initializationError().find("expected 6; use a fresh cache directory"), std::string::npos);
        }
        std::ifstream retained(archivePath(directory), std::ios::binary);
        const std::string after((std::istreambuf_iterator<char>(retained)), {});
        EXPECT_EQ(after, before);
        retained.close();
        std::filesystem::remove_all(directory);
    }
}

/** @test Deferred row reads copy exactly KV/MTP, leaving endpoint state on disk. */
TEST(Test__DiskPrefixStorageBackend, SelectedReadCopiesOnlyConsumedSections)
{
    const auto directory = tempDir();
    {
        auto layout = makeLayout();
        layout.includes_hybrid_state = true;
        layout.hybrid_host_state_bytes = layout.hybrid_state_bytes = 32;
        layout.includes_mtp_state = true;
        layout.mtp_kv_bytes = 16;
        layout.includes_terminal_hidden = true;
        layout.terminal_hidden_bytes = 8;
        RamPrefixStorageBackend source_ram(256);
        auto source = source_ram.allocate(testKey(), layout);
        ASSERT_TRUE(source.valid());
        source.has_hybrid_state = source.has_terminal_hidden = source.has_terminal_logits = true;
        std::fill_n(source.kvKData(), source.kvBytes(), 0xa5);
        std::fill_n(static_cast<uint8_t *>(source.mtp_payload), layout.mtpKVBytes(), 0x6e);
        ASSERT_TRUE(source_ram.attachModelRuntimeState(&source,
            std::make_shared<std::vector<uint8_t>>(8, 0x7f)));
        auto disk = std::make_shared<DiskPrefixStorageBackend>(
            archivePath(directory), 256, kModelArtifactIdentity);
        std::string error;
        ASSERT_TRUE(disk->writeBlock(source, nullptr, nullptr, &error)) << error;
        const auto payload_path = singlePayloadPath(disk->archivePath());
        PayloadReadObservation observation(payload_path, source.total_bytes);
        auto rows = disk->captureLookupSource(testKey(), layout, &error);
        auto whole = disk->captureLookupSource(testKey(), layout, &error);
        ASSERT_TRUE(rows && whole) << error;
        EXPECT_EQ(rows->hydratedPayloadBytes(), 0u);

        // Payload contents are opaque. Metadata selection must not scan them;
        // hydration copies the selected sections without a separate hash pass.
        const auto last_payload = std::filesystem::file_size(payload_path) - 1u;
        std::fstream archive(payload_path, std::ios::binary | std::ios::in | std::ios::out);
        archive.seekp(last_payload);
        archive.put('\0');
        archive.close();
        ASSERT_TRUE(disk->selectHydrationSections(*rows, PrefixPayloadReadSet::SequenceRows, &error)) << error;
        EXPECT_EQ(observation.bytes, 0u) << "Metadata selection must not pre-read any payload";
        const size_t row_bytes = layout.faKVBytes() + layout.mtpKVBytes();
        RamPrefixStorageBackend destination(row_bytes);
        PrefixBlockHandle restored;
        ASSERT_TRUE(disk->hydrateSelected(*rows, destination, &restored, &error)) << error;
        EXPECT_EQ(rows->hydratedPayloadBytes(), row_bytes);
        EXPECT_EQ(observation.bytes, row_bytes) << "Hydration must read the selected bytes exactly once";
        EXPECT_EQ(destination.usedBytes(), row_bytes);
        EXPECT_TRUE(std::all_of(restored.kv_storage->begin(), restored.kv_storage->end(),
            [](uint8_t byte) { return byte == 0xa5; }));
        EXPECT_TRUE(std::all_of(restored.mtp_storage->begin(), restored.mtp_storage->end(),
            [](uint8_t byte) { return byte == 0x6e; }));
        EXPECT_FALSE(restored.hybrid_storage);
        EXPECT_FALSE(restored.terminal_hidden_storage);
        EXPECT_FALSE(restored.terminal_logits_storage);
        EXPECT_FALSE(restored.model_runtime_state_storage);
        EXPECT_FALSE(restored.has_hybrid_state || restored.has_terminal_hidden ||
                     restored.has_terminal_logits || restored.has_model_runtime_state);
        EXPECT_FALSE(disk->hydrateSelected(*rows, destination, &restored, &error));
        ASSERT_TRUE(disk->selectHydrationSections(*whole, PrefixPayloadReadSet::WholeArchive, &error));
        EXPECT_FALSE(disk->selectHydrationSections(*whole, PrefixPayloadReadSet::SequenceRows, &error));
        RamPrefixStorageBackend endpoint(source.total_bytes);
        ASSERT_TRUE(disk->hydrateSelected(*whole, endpoint, &restored, &error)) << error;
        EXPECT_EQ(observation.bytes, row_bytes + source.total_bytes);
        EXPECT_EQ(restored.model_runtime_state_storage->bytes().back(), 0u);
        EXPECT_EQ(restored.payload_identity, source.payload_identity);
        EXPECT_FALSE(whole->valid());
    }
    std::filesystem::remove_all(directory);
}

/** @test An inaccessible archive is a storage failure, never an ordinary missing key. */
TEST(Test__DiskPrefixStorageBackend, SelectedReadReportsNativeOpenFailure)
{
    const auto directory = tempDir();
    {
        auto disk = std::make_shared<DiskPrefixStorageBackend>(
            archivePath(directory), 4096u, kModelArtifactIdentity);
        ASSERT_TRUE(disk->ready());
        std::string error = "stale diagnostic";
        EXPECT_FALSE(disk->captureLookupSource(testKey(), makeLayout(), &error));
        EXPECT_TRUE(error.empty()); // A genuinely absent key is an ordinary miss.
        const auto saved = directory / "retained-original.kvcache";
        std::filesystem::rename(archivePath(directory), saved);
        std::filesystem::create_directory(archivePath(directory));
        EXPECT_FALSE(disk->captureLookupSource(testKey(), makeLayout(), &error));
        EXPECT_NE(error.find("failed to open prefix archive lookup source"), std::string::npos)
            << error;
        std::filesystem::remove(archivePath(directory));
        std::filesystem::rename(saved, archivePath(directory));
    }
    std::filesystem::remove_all(directory);
}

/** @test Truncated KV or shifted-MTP extents fail before any destination allocation. */
TEST(Test__DiskPrefixStorageBackend, SelectedReadRejectsTruncatedExtent)
{
    for (const bool shifted_mtp : {false, true})
    {
        const auto directory = tempDir();
        {
            auto layout = makeLayout();
            layout.includes_terminal_logits = false;
            layout.includes_mtp_state = shifted_mtp;
            layout.mtp_kv_bytes = shifted_mtp ? 16u : 0u;
            RamPrefixStorageBackend source_ram(layout.totalBytes());
            auto source = source_ram.allocate(testKey(), layout);
            auto disk = std::make_shared<DiskPrefixStorageBackend>(
                archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
            std::string error;
            ASSERT_TRUE(disk->writeBlock(source, nullptr, nullptr, &error)) << error;
            auto ticket = disk->captureLookupSource(testKey(), layout, &error);
            ASSERT_TRUE(ticket) << error;
            const auto payload_path = singlePayloadPath(disk->archivePath());
            const auto last_payload = std::filesystem::file_size(payload_path) - 1u;
            std::filesystem::resize_file(payload_path, last_payload);
            EXPECT_FALSE(disk->selectHydrationSections(*ticket, PrefixPayloadReadSet::SequenceRows, &error));
            EXPECT_NE(error.find("file extent"), std::string::npos) << error;
            EXPECT_FALSE(ticket->valid());
            RamPrefixStorageBackend destination(layout.totalBytes());
            PrefixBlockHandle restored;
            EXPECT_FALSE(disk->hydrateSelected(*ticket, destination, &restored, &error));
            EXPECT_EQ(destination.usedBytes(), 0u);
            EXPECT_EQ(ticket->hydratedPayloadBytes(), 0u);
        }
        std::filesystem::remove_all(directory);
    }
}

/** @test A captured cohort shares one inode lease and survives deletion plus compaction. */
TEST(Test__DiskPrefixStorageBackend, SelectedReadCohortRetainsOneImmutableInode)
{
    const auto directory = tempDir();
    {
        const auto layout = makeLayout();
        auto disk = std::make_shared<DiskPrefixStorageBackend>(
            archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
        RamPrefixStorageBackend source_ram(layout.totalBytes());
        auto source = source_ram.allocate(testKey(), layout);
        std::fill(source.kv_storage->begin(), source.kv_storage->end(), 0xab);
        std::string error;
        ASSERT_TRUE(disk->writeBlock(source, nullptr, nullptr, &error)) << error;
        const auto retained_payload_path = singlePayloadPath(disk->archivePath());
        const auto archive_descriptors = [&]()
        {
            size_t count = 0u;
            for (const auto &entry : std::filesystem::directory_iterator("/proc/self/fd"))
            {
                std::error_code ignored;
                const auto target = std::filesystem::read_symlink(entry.path(), ignored).string();
                if (!ignored && (target == retained_payload_path.string() ||
                                 target == retained_payload_path.string() + " (deleted)")) ++count;
            }
            return count;
        };
        const auto initial_fds = archive_descriptors();
        std::vector<DiskPrefixStorageBackend::HydrationTicket> cohort;
        for (int index = 0; index < 128; ++index)
        {
            auto ticket = disk->captureLookupSource(testKey(), layout, &error);
            ASSERT_TRUE(ticket) << error;
            cohort.push_back(std::move(*ticket));
            EXPECT_FALSE(ticket->valid());
        }
        EXPECT_EQ(archive_descriptors(), initial_fds + 1u);
        PrefixBlockHandle output;
        RamPrefixStorageBackend destination(layout.faKVBytes());
        EXPECT_FALSE(disk->hydrateSelected(cohort.back(), destination, &output, &error));
        DiskPrefixStorageBackend peer(archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
        auto replacement = source;
        replacement.key = makePrefixCacheKey(testKey().fingerprint, 0, 1, 2, {9, 10});
        ASSERT_TRUE(peer.writeBlock(replacement, nullptr, nullptr, &error)) << error;
        ASSERT_TRUE(peer.requestCompaction(&error)) << error;
        ASSERT_TRUE(peer.waitForCompaction(&error)) << error;
        ASSERT_TRUE(disk->selectHydrationSections(cohort.back(), PrefixPayloadReadSet::SequenceRows, &error)) << error;
        ASSERT_TRUE(disk->hydrateSelected(cohort.back(), destination, &output, &error)) << error;
        EXPECT_TRUE(std::all_of(output.kv_storage->begin(), output.kv_storage->end(),
            [](uint8_t byte) { return byte == 0xab; }));
        EXPECT_EQ(cohort.back().hydratedPayloadBytes(), layout.faKVBytes());
        cohort.clear();
        EXPECT_EQ(archive_descriptors(), initial_fds);
    }
    std::filesystem::remove_all(directory);
}

/** @test A cached metadata index pins its original inode until actual refresh or shutdown.
 * The observer retains only dev/ino numbers; it never opens the old journal and
 * cannot mask the production lease defect. Every replacement uses the actual
 * peer worker and every key is checked through the real archive metadata API. */
TEST(Test__DiskPrefixStorageBackend, BackgroundCompactionRetainsCachedIndexInodeUntilRefresh)
{
    const auto directory = tempDir();
    const auto layout = makeLayout();
    struct stat cached{}, current{};
    const auto descriptors = [](const struct stat &identity) {
        size_t count = 0;
        for (const auto &entry : std::filesystem::directory_iterator("/proc/self/fd"))
        {
            const int descriptor = std::stoi(entry.path().filename().string());
            struct stat actual{};
            if (::fstat(descriptor, &actual) == 0 && actual.st_dev == identity.st_dev && actual.st_ino == identity.st_ino)
                ++count;
        }
        return count;
    };
    const auto key = [](int index) {
        return makePrefixCacheKey(testKey().fingerprint, 0, index, 2 * index,
            {2 * index + 1, 2 * index + 2});
    };
    const auto write = [&](DiskPrefixStorageBackend &backend, int index) {
        RamPrefixStorageBackend ram(layout.totalBytes());
        auto source = ram.allocate(key(index), layout);
        if (!source.valid()) return std::string("could not allocate authored block");
        std::fill(source.kv_storage->begin(), source.kv_storage->end(), static_cast<uint8_t>(index));
        std::string error;
        if (!backend.writeBlock(source, nullptr, nullptr, &error)) return error;
        return std::string{};
    };
    {
        DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
        ASSERT_EQ(write(disk, 0), "");
        ASSERT_EQ(::stat(disk.archivePath().c_str(), &cached), 0);
        EXPECT_EQ(descriptors(cached), 1u) << "The archive itself must pin the generation of its cached offsets";
        {
            DiskPrefixStorageBackend peer(archivePath(directory), 0u, kModelArtifactIdentity);
            struct stat intermediate{};
            for (int index = 1; index <= 2; ++index)
            {
                ASSERT_EQ(write(peer, index), "");
                std::string error;
                ASSERT_TRUE(peer.requestCompaction(&error)) << error;
                ASSERT_TRUE(peer.waitForCompaction(&error)) << error;
                ASSERT_EQ(::stat(disk.archivePath().c_str(), &current), 0);
                EXPECT_FALSE(current.st_dev == cached.st_dev && current.st_ino == cached.st_ino)
                    << "The still-indexed unlinked inode cannot be recycled as either replacement";
                EXPECT_EQ(descriptors(cached), 1u) << "The idle backend remains stale across BOTH peer compactions";
                EXPECT_EQ(descriptors(current), 1u) << "Only the peer has refreshed to its latest metadata generation";
                if (index == 1) intermediate = current;
                // Deliberately no disk lookup/write/maintenance/refresh here.
                // Stat and descriptor observation retain no native inode lease.
            }
            EXPECT_EQ(descriptors(intermediate), 0u) << "The peer releases its first replacement instead of retaining a history chain";
            std::string error;
            const auto entries = disk.compatibleEntries(testKey().fingerprint, layout, &error);
            ASSERT_EQ(entries.size(), 3u) << error;
            for (int expected = 0; expected <= 2; ++expected)
            {
                EXPECT_TRUE(std::any_of(entries.begin(), entries.end(), [&](const auto &entry) {
                    return entry.key == key(expected);
                }));
            }
            EXPECT_EQ(descriptors(cached), 0u) << "One actual refresh releases the original pre-two-compactions index lease";
            EXPECT_EQ(descriptors(current), 2u) << "Exactly one latest-generation lease per backend after refresh";
        }
        EXPECT_EQ(descriptors(current), 1u);
    }
    EXPECT_EQ(descriptors(current), 0u) << "Archive shutdown releases its final index lease";
    std::filesystem::remove_all(directory);
}

namespace
{
    /** @brief Exact metadata-only read extent derived from a real committed record. */
    struct JournalRecordReadRegion { off_t offset; size_t bytes; };

    /** @return Whole tiny authored metadata journal bytes, never a payload file or hash. */
    std::string authoredJournalBytes(const std::filesystem::path &path)
    {
        std::ifstream journal(path, std::ios::binary);
        if (!journal) throw std::runtime_error("could not read authored metadata journal");
        return {std::istreambuf_iterator<char>(journal), std::istreambuf_iterator<char>()};
    }

    /** @return Actual committed framing extents for preamble, metadata and footer. */
    std::array<JournalRecordReadRegion, 3> authoredJournalRecordRegions(
        const std::string &journal, size_t record_offset)
    {
        constexpr size_t preamble_bytes = 56, footer_bytes = 16;
        const auto word = [&](size_t position) {
            if (position > journal.size() || journal.size() - position < sizeof(uint64_t))
                throw std::runtime_error("short authored journal framing");
            uint64_t value = 0;
            for (size_t byte = 0; byte < sizeof(value); ++byte)
                value |= uint64_t(static_cast<unsigned char>(journal[position + byte])) << (8 * byte);
            return value;
        };
        const auto record_bytes = word(record_offset + 16);
        const auto metadata_bytes = word(record_offset + 24);
        if (record_offset > journal.size() || record_bytes > journal.size() - record_offset ||
            record_bytes < preamble_bytes + footer_bytes || metadata_bytes != record_bytes - preamble_bytes - footer_bytes)
            throw std::runtime_error("invalid authored metadata-only record extent");
        return {{{static_cast<off_t>(record_offset), preamble_bytes},
                 {static_cast<off_t>(record_offset + preamble_bytes), static_cast<size_t>(metadata_bytes)},
                 {static_cast<off_t>(record_offset + record_bytes - footer_bytes), footer_bytes}}};
    }

    /** @brief Author tiny actual committed blocks, then exercise the public native read boundary. */
    void proveJournalNativeReadFailurePreservesCommittedBytes(bool initialization)
    {
        for (size_t boundary = 0; boundary < 3; ++boundary)
        {
            SCOPED_TRACE(::testing::Message() << "initialization=" << initialization << " boundary=" << boundary);
            const auto directory = tempDir();
            const auto layout = makeLayout();
            const auto key = [](int index) {
                return makePrefixCacheKey(testKey().fingerprint, 0, index, 2 * index,
                    {2 * index + 1, 2 * index + 2});
            };
            {
                DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
                ASSERT_TRUE(disk.ready()) << disk.initializationError();
                RamPrefixStorageBackend ram(layout.totalBytes());
                auto put = [&](DiskPrefixStorageBackend &owner, int index) {
                    auto source = ram.allocate(key(index), layout);
                    if (!source.valid()) return std::string("could not allocate authored block");
                    std::string error;
                    const bool written = owner.writeBlock(source, nullptr, nullptr, &error);
                    ram.release(source);
                    return written ? std::string{} : (error.empty() ? std::string("authored journal put failed") : error);
                };
                ASSERT_EQ(put(disk, 0), "");
                const size_t first_tail_offset = authoredJournalBytes(disk.archivePath()).size();
                // A real independent owner appends beyond disk's cached scan offset.
                DiskPrefixStorageBackend peer(archivePath(directory), 0u, kModelArtifactIdentity);
                ASSERT_TRUE(peer.ready()) << peer.initializationError();
                ASSERT_EQ(put(peer, 1), "");
                ASSERT_EQ(put(peer, 2), "");
                const std::string original = authoredJournalBytes(disk.archivePath());
                // The production v5 header is 80 bytes; footer/metadata lengths
                // come from the actual committed framing, not payload geometry.
                const auto regions = authoredJournalRecordRegions(original, initialization ? 80u : first_tail_offset);
                const std::array<const char *, 3> names{"preamble", "metadata", "footer"};
                {
                    JournalNativeReadFailure failure(disk.archivePath(), regions[boundary].offset, regions[boundary].bytes);
                    if (initialization)
                    {
                        DiskPrefixStorageBackend reopened(archivePath(directory), 0u, kModelArtifactIdentity);
                        EXPECT_FALSE(reopened.ready());
                        EXPECT_NE(reopened.initializationError().find(std::string("stat-bounded prefix record ") + names[boundary]), std::string::npos);
                    }
                    else
                    {
                        std::string error;
                        EXPECT_TRUE(disk.compatibleEntries(testKey().fingerprint, layout, &error).empty());
                        EXPECT_NE(error.find(std::string("stat-bounded prefix record ") + names[boundary]), std::string::npos);
                    }
                    EXPECT_TRUE(failure.injected.load()) << "The exact journal extent must actually fail";
                    EXPECT_EQ(std::filesystem::file_size(disk.archivePath()), original.size());
                    EXPECT_EQ(authoredJournalBytes(disk.archivePath()), original);
                }
                std::string error;
                const auto entries = disk.compatibleEntries(testKey().fingerprint, layout, &error);
                ASSERT_EQ(entries.size(), 3u) << error;
                for (int index = 0; index < 3; ++index)
                {
                    EXPECT_TRUE(std::any_of(entries.begin(), entries.end(), [&](const auto &entry) { return entry.key == key(index); }));
                }
                DiskPrefixStorageBackend reopened(archivePath(directory), 0u, kModelArtifactIdentity);
                ASSERT_TRUE(reopened.ready()) << reopened.initializationError();
                EXPECT_EQ(reopened.compatibleEntries(testKey().fingerprint, layout, &error).size(), 3u) << error;
                EXPECT_EQ(authoredJournalBytes(disk.archivePath()), original);
            }
            std::filesystem::remove_all(directory);
        }
    }
}

/** @test A native stat-bounded journal read failure cannot initialize a truncated archive. */
TEST(Test__DiskPrefixStorageBackend, JournalNativeReadFailureDuringInitializationPreservesCommittedBytes)
{
    proveJournalNativeReadFailurePreservesCommittedBytes(true);
}

/** @test A native read failure in an appended suffix cannot truncate acknowledged commits. */
TEST(Test__DiskPrefixStorageBackend, JournalNativeReadFailureDuringRefreshPreservesCommittedBytes)
{
    proveJournalNativeReadFailurePreservesCommittedBytes(false);
}

/** @test Concurrent writers/touches/deletes survive the worker's exact tail frontier. */
TEST(Test__DiskPrefixStorageBackend, BackgroundCompactionPreservesConcurrentMutationTail)
{
    const auto dir = tempDir();
    const auto layout = makeLayout();
    std::vector<PrefixCacheKey> expected;
    {
        DiskPrefixStorageBackend disk(archivePath(dir), 0u, kModelArtifactIdentity);
        DiskPrefixStorageBackend peer(archivePath(dir), 0u, kModelArtifactIdentity);
        auto write = [&](DiskPrefixStorageBackend &backend, int begin)
        {
            RamPrefixStorageBackend ram(layout.totalBytes());
            for (int index = begin; index < begin + 40; ++index)
            {
                const auto key = makePrefixCacheKey(testKey().fingerprint, 0,
                    index, 2 * index, {2 * index + 1, 2 * index + 2});
                auto handle = ram.allocate(key, layout);
                if (!handle.valid())
                    return std::string("writer could not allocate its one block");
                std::fill(handle.kv_storage->begin(), handle.kv_storage->end(),
                          static_cast<uint8_t>(index));
                std::string error;
                if (!backend.writeBlock(handle, nullptr, nullptr, &error))
                    return error;
                if (index % 3 == 0 && !backend.release(handle))
                    return std::string("concurrent delete failed");
                ram.release(handle);
                handle = {};
                if (index % 4 == 0 && !backend.requestCompaction(&error))
                    return error;
            }
            return std::string{};
        };
        auto first = std::async(std::launch::async, [&] { return write(disk, 0); });
        auto second = std::async(std::launch::async, [&] { return write(peer, 40); });
        EXPECT_EQ(first.get(), "");
        EXPECT_EQ(second.get(), "");
        std::string error;
        ASSERT_TRUE(disk.waitForCompaction(&error)) << error;
        ASSERT_TRUE(peer.waitForCompaction(&error)) << error;
        ASSERT_TRUE(disk.requestCompaction(&error)) << error;
        ASSERT_TRUE(disk.waitForCompaction(&error)) << error;
        EXPECT_GT(disk.compactionStatus().publications, 0u);
        for (int index = 0; index < 80; ++index)
            if (index % 3 != 0)
                expected.push_back(makePrefixCacheKey(testKey().fingerprint, 0,
                    index, 2 * index, {2 * index + 1, 2 * index + 2}));
    }
    {
        DiskPrefixStorageBackend reopened(archivePath(dir), 0u, kModelArtifactIdentity);
        std::string error;
        const auto entries = reopened.compatibleEntries(testKey().fingerprint, layout, &error);
        ASSERT_EQ(entries.size(), expected.size()) << error;
        for (const auto &key : expected)
        {
            PrefixBlockHandle restored;
            ASSERT_TRUE(reopened.readBlock(key, layout, &restored, &error)) << error;
            EXPECT_TRUE(std::all_of(restored.kv_storage->begin(), restored.kv_storage->end(),
                [&](uint8_t byte) { return byte == static_cast<uint8_t>(key.block_index); }));
        }
    }
    std::filesystem::remove_all(dir);
}

/** @test Real stale metadata volume schedules automatic off-request reclamation. */
TEST(Test__DiskPrefixStorageBackend, BackgroundCompactionReclaimsAutomaticCapacityHistory)
{
    const auto dir = tempDir();
    {
        auto layout = makeLayout();
        layout.bytes_per_fa_layer_k = 128u;
        layout.bytes_per_fa_layer_v = 128u;
        layout.includes_terminal_logits = false;
        layout.terminal_logits_bytes = 0u;
        const auto bytes = layout.totalBytes();
        RamPrefixStorageBackend ram(bytes);
        auto handle = ram.allocate(testKey(), layout);
        ASSERT_TRUE(handle.valid());
        DiskPrefixStorageBackend disk(archivePath(dir), bytes, kModelArtifactIdentity);
        std::string error;
        for (uint8_t version = 0; version < 96; ++version)
        {
            if (version != 0)
            {
                // Published payloads are immutable. A new harvest owns a new
                // identity even when it replaces the same logical prefix key.
                ASSERT_TRUE(ram.release(handle));
                handle = ram.allocate(testKey(), layout);
                ASSERT_TRUE(handle.valid());
            }
            std::fill(handle.kv_storage->begin(), handle.kv_storage->end(), version);
            ASSERT_TRUE(disk.writeBlock(handle, nullptr, nullptr, &error)) << error;
        }
        ASSERT_TRUE(disk.waitForCompaction(&error)) << error;
        const auto status = disk.compactionStatus();
        EXPECT_GT(status.publications, 0u);
        EXPECT_NE(status.last_executor, std::this_thread::get_id());
        // Correct restored bytes alone cannot prove economical maintenance.
        // Check actual descriptor flags as well as completed writes. Successful
        // range-flush calls can do no work on a container OverlayFS mapping;
        // the native O_DSYNC contract must be present before any bulk copy.
        const auto &writeback = status.last_writeback;
        EXPECT_EQ(writeback.native_open_flags & O_DSYNC, O_DSYNC);
        EXPECT_GT(writeback.durable_writes, 0u);
        EXPECT_GE(writeback.durable_bytes, bytes);
        EXPECT_LE(writeback.largest_write_bytes,
                  PrefixArchiveIOGeometry::compactionBytes());
        EXPECT_EQ(disk.usedBytes(), bytes);
        EXPECT_LT(std::filesystem::file_size(disk.archivePath()), 64u * 1024u);
        EXPECT_EQ(std::filesystem::file_size(singlePayloadPath(disk.archivePath())), bytes);
        PrefixBlockHandle restored;
        ASSERT_TRUE(disk.readBlock(testKey(), layout, &restored, &error)) << error;
        EXPECT_TRUE(std::all_of(restored.kv_storage->begin(), restored.kv_storage->end(),
                               [](uint8_t byte) { return byte == 95u; }));
    }
    std::filesystem::remove_all(dir);
}

/** @test Maintenance never revisits payloads already made durable by a demotion. */
TEST(Test__DiskPrefixStorageBackend, CompactionNeverReadsPayloadBytes)
{
    const auto directory = tempDir();
    {
        const auto layout = makeLayout();
        RamPrefixStorageBackend ram(layout.totalBytes());
        const auto handle = ram.allocate(testKey(), layout);
        DiskPrefixStorageBackend disk(archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
        std::string error;
        ASSERT_TRUE(disk.writeBlock(handle, nullptr, nullptr, &error)) << error;
        MaintenancePayloadReads observed(singlePayloadPath(disk.archivePath()), handle.total_bytes);
        ASSERT_TRUE(disk.requestCompaction(&error)) << error;
        ASSERT_TRUE(disk.waitForCompaction(&error)) << error;
        EXPECT_EQ(observed.bytes.load(), 0u)
            << "Maintenance must compact metadata without repeatedly copying cache payloads";
        EXPECT_GT(disk.compactionStatus().publications, 0u);
    }
    std::filesystem::remove_all(directory);
}

/** @test Retired payloads are reclaimed even when another process owns maintenance. */
TEST(Test__DiskPrefixStorageBackend, ChurnStorageIsBoundedWithoutCompaction)
{
    const auto directory = tempDir();
    {
        auto layout = makeLayout();
        layout.bytes_per_fa_layer_k = 64u * 1024u;
        layout.bytes_per_fa_layer_v = 64u * 1024u;
        const auto bytes = layout.totalBytes();
        RamPrefixStorageBackend ram(bytes);
        DiskPrefixStorageBackend disk(archivePath(directory), bytes, kModelArtifactIdentity);
        const auto lock_path = disk.archivePath().string() + ".compact.lock";
        const int lease = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600);
        ASSERT_GE(lease, 0);
        const auto close_lease = [](int *fd) { ::close(*fd); delete fd; };
        std::unique_ptr<int, decltype(close_lease)> lease_owner(new int(lease), close_lease);
        ASSERT_EQ(::flock(lease, LOCK_EX), 0);
        std::string error;
        for (uint8_t version = 0; version < 32; ++version)
        {
            auto source = ram.allocate(testKey(), layout);
            ASSERT_TRUE(source.valid());
            std::fill(source.kv_storage->begin(), source.kv_storage->end(), version);
            ASSERT_TRUE(disk.writeBlock(source, nullptr, nullptr, &error)) << error;
            ASSERT_TRUE(disk.requestCompaction(&error)) << error;
            ASSERT_TRUE(disk.waitForCompaction(&error)) << error;
            ASSERT_TRUE(ram.release(source));
        }
        EXPECT_EQ(disk.compactionStatus().publications, 0u);
        uint64_t physical_bytes = 0;
        for (const auto &entry : std::filesystem::recursive_directory_iterator(directory))
            if (entry.is_regular_file()) physical_bytes += entry.file_size();
        EXPECT_LE(physical_bytes, bytes + 32u * 4096u)
            << "A blocked compactor may retain metadata history, never obsolete payload copies";
        PrefixBlockHandle restored;
        ASSERT_TRUE(disk.readBlock(testKey(), layout, &restored, &error)) << error;
        EXPECT_TRUE(std::all_of(restored.kv_storage->begin(), restored.kv_storage->end(),
            [](uint8_t byte) { return byte == 31; }));
    }
    std::filesystem::remove_all(directory);
}

/** @test Crash-orphaned files retire only after the recovered journal frontier is durable. */
TEST(Test__DiskPrefixStorageBackend, RestartReclaimsUncommittedPayloadFiles)
{
    const auto directory = tempDir();
    const auto layout = makeLayout();
    RamPrefixStorageBackend ram(layout.totalBytes());
    const auto source = ram.allocate(testKey(), layout);
    std::fill(source.kv_storage->begin(), source.kv_storage->end(), 0x62);
    {
        DiskPrefixStorageBackend disk(archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
        std::string error;
        ASSERT_TRUE(disk.writeBlock(source, nullptr, nullptr, &error)) << error;
    }
    const auto live = singlePayloadPath(archivePath(directory));
    const auto committed_end = std::filesystem::file_size(archivePath(directory));
    const auto orphan = live.parent_path() / "ffffffffffffffffffffffffffffffff.kvblock";
    ASSERT_NE(live, orphan);
    { std::ofstream abandoned(orphan, std::ios::binary); abandoned << "uncommitted opaque bytes"; }
    { std::ofstream interrupted(archivePath(directory), std::ios::binary | std::ios::app); interrupted << "LLKVR001-partial-put"; }
    {
        MaintenancePayloadReads observed(live, source.total_bytes);
        DiskPrefixStorageBackend reopened(archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
        ASSERT_TRUE(reopened.ready()) << reopened.initializationError();
        EXPECT_EQ(observed.bytes.load(), 0u);
        EXPECT_EQ(std::filesystem::file_size(archivePath(directory)), committed_end);
        EXPECT_EQ(singlePayloadPath(archivePath(directory)), live);
        EXPECT_FALSE(std::filesystem::exists(orphan));
        PrefixBlockHandle restored;
        std::string error;
        ASSERT_TRUE(reopened.readBlock(testKey(), layout, &restored, &error)) << error;
        EXPECT_EQ(*restored.kv_storage, *source.kv_storage);
        EXPECT_EQ(observed.bytes.load(), source.total_bytes);
    }
    std::filesystem::remove_all(directory);
}

/** @test A missing or truncated committed payload is fatal; the journal is retained intact. */
TEST(Test__DiskPrefixStorageBackend, InvalidCommittedPayloadFailsRestart)
{
    for (const bool missing : {false, true})
    {
        const auto directory = tempDir();
        const auto layout = makeLayout();
        {
            RamPrefixStorageBackend ram(layout.totalBytes());
            const auto source = ram.allocate(testKey(), layout);
            DiskPrefixStorageBackend disk(archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
            std::string error;
            ASSERT_TRUE(disk.writeBlock(source, nullptr, nullptr, &error)) << error;
        }
        const auto payload = singlePayloadPath(archivePath(directory));
        if (missing) std::filesystem::remove(payload);
        else std::filesystem::resize_file(payload, layout.totalBytes() - 1u);
        std::ifstream before_file(archivePath(directory), std::ios::binary);
        const std::string before((std::istreambuf_iterator<char>(before_file)), {});
        before_file.close();
        {
            DiskPrefixStorageBackend reopened(archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
            EXPECT_FALSE(reopened.ready());
            EXPECT_NE(reopened.initializationError().find("invalid committed extent"), std::string::npos);
        }
        std::ifstream after_file(archivePath(directory), std::ios::binary);
        const std::string after((std::istreambuf_iterator<char>(after_file)), {});
        EXPECT_EQ(after, before);
        after_file.close();
        std::filesystem::remove_all(directory);
    }
}

/** @test A failed native retirement poisons the writer; restart retains the new committed version. */
TEST(Test__DiskPrefixStorageBackend, RetirementFailureIsFatalAndRecoverable)
{
    const auto directory = tempDir();
    const auto layout = makeLayout();
    const auto replacement_key = makePrefixCacheKey(testKey().fingerprint, 0, 1, 2, {3, 4});
    std::filesystem::path old_payload;
    RamPrefixStorageBackend ram(layout.totalBytes() * 2u);
    const auto original = ram.allocate(testKey(), layout);
    const auto replacement = ram.allocate(replacement_key, layout);
    std::fill(replacement.kv_storage->begin(), replacement.kv_storage->end(), 0x83);
    {
        DiskPrefixStorageBackend disk(archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
        std::string error;
        ASSERT_TRUE(disk.writeBlock(original, nullptr, nullptr, &error)) << error;
        old_payload = singlePayloadPath(archivePath(directory));
        PayloadRetirementFailure failure(old_payload);
        EXPECT_FALSE(disk.writeBlock(replacement, nullptr, nullptr, &error));
        EXPECT_TRUE(failure.injected.load());
        EXPECT_FALSE(disk.ready());
        EXPECT_NE(error.find("failed to retire committed prefix payload"), std::string::npos);
        EXPECT_FALSE(disk.writeBlock(original, nullptr, nullptr, &error));
        EXPECT_TRUE(std::filesystem::exists(old_payload));
        EXPECT_EQ(disk.usedBytes(), replacement.total_bytes);
    }
    {
        DiskPrefixStorageBackend reopened(archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
        ASSERT_TRUE(reopened.ready()) << reopened.initializationError();
        EXPECT_FALSE(std::filesystem::exists(old_payload));
        EXPECT_EQ(std::filesystem::file_size(singlePayloadPath(archivePath(directory))), replacement.total_bytes);
        std::string error;
        PrefixBlockHandle restored;
        ASSERT_TRUE(reopened.readBlock(replacement_key, layout, &restored, &error)) << error;
        EXPECT_EQ(*restored.kv_storage, *replacement.kv_storage);
    }
    std::filesystem::remove_all(directory);
}

/** @test Payload retirement cannot pass a compacted journal's undurable rename. */
TEST(Test__DiskPrefixStorageBackend, JournalPublicationRetainsWriterLeaseUntilDurable)
{
    const auto directory = tempDir();
    {
        RamPrefixStorageBackend ram(1024u);
        const auto source = ram.allocate(testKey(), makeLayout());
        DiskPrefixStorageBackend disk(archivePath(directory), 1024u, kModelArtifactIdentity);
        std::string error;
        ASSERT_TRUE(disk.writeBlock(source, nullptr, nullptr, &error)) << error;
        {
            JournalPublicationBarrier barrier(disk);
            ASSERT_TRUE(disk.requestCompaction(&error)) << error;
            ASSERT_TRUE(barrier.waitForPublication());
            // A separate descriptor models another process's writer authority.
            // If it can enter before directory fsync, it can unlink a payload
            // still referenced by the pre-rename journal after a power loss.
            const auto path = disk.archivePath().string() + ".lock";
            const int peer = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
            ASSERT_GE(peer, 0);
            const int result = ::flock(peer, LOCK_EX | LOCK_NB);
            const int lock_error = errno;
            EXPECT_EQ(result, -1);
            if (result != 0) EXPECT_EQ(lock_error, EWOULDBLOCK);
            if (result == 0) (void)::flock(peer, LOCK_UN);
            ::close(peer);
        }
        EXPECT_GT(disk.compactionStatus().publications, 0u);
        EXPECT_TRUE(disk.ready()) << disk.initializationError();
    }
    std::filesystem::remove_all(directory);
}

/** @test Background failures are retained and reject further archive operations. */
TEST(Test__DiskPrefixStorageBackend, BackgroundCompactionFailureInvalidatesArchive)
{
    const auto dir = tempDir();
    {
        DiskPrefixStorageBackend disk(archivePath(dir), 1024u, kModelArtifactIdentity);
        // A directory at this exact, worker-owned output name deterministically
        // rejects native open without corrupting the committed source archive.
        std::filesystem::create_directory(
            disk.archivePath().string() + ".compact." + std::to_string(::getpid()));
        std::string error;
        ASSERT_TRUE(disk.requestCompaction(&error)) << error;
        EXPECT_FALSE(disk.waitForCompaction(&error));
        EXPECT_FALSE(disk.ready());
        EXPECT_EQ(disk.compactionStatus().state,
                  DiskPrefixStorageBackend::CompactionState::Failed);
        EXPECT_NE(error.find("failed to create compact prefix archive"), std::string::npos);
        EXPECT_FALSE(disk.requestCompaction(&error));
        RamPrefixStorageBackend ram(1024u);
        auto handle = ram.allocate(testKey(), makeLayout());
        EXPECT_FALSE(disk.writeBlock(handle, nullptr, nullptr, &error));
    }
    std::filesystem::remove_all(dir);
}

TEST(Test__DiskPrefixStorageBackend, UsesStableModelArtifactIdentityForArchiveNaming)
{
    const auto dir = tempDir();
    std::filesystem::create_directories(dir);
    const auto model = dir / "model.gguf";
    {
        std::ofstream out(model, std::ios::binary);
        out << "abc";
    }

    std::string error;
    const auto digest = sha256FileSetIdentityHex({model}, &error);
    ASSERT_TRUE(digest.has_value()) << error;
    ASSERT_EQ(digest->size(), 64u);
    EXPECT_EQ(
        (dir / (*digest + ".kvcache")).filename(),
        *digest + ".kvcache");
    std::filesystem::remove_all(dir);
}

TEST(Test__DiskPrefixStorageBackend, WritesAndReadsRamBlockWithMetadata)
{
    const auto dir = tempDir();
    const auto cleanup = [&]() { std::filesystem::remove_all(dir); };

    RamPrefixStorageBackend ram(1024);
    const auto layout = makeLayout();
    auto handle = ram.allocate(testKey(), layout);
    ASSERT_TRUE(handle.valid());
    for (size_t i = 0; i < handle.kv_storage->size(); ++i)
    {
        (*handle.kv_storage)[i] = static_cast<uint8_t>(i + 1);
    }
    for (size_t i = 0; i < handle.terminal_logits_storage->size(); ++i)
    {
        (*handle.terminal_logits_storage)[i] = static_cast<uint8_t>(100 + i);
    }

    DiskPrefixStorageBackend disk(
        archivePath(dir), 1024, kModelArtifactIdentity);
    ASSERT_TRUE(disk.ready()) << disk.initializationError();
    std::string error;
    PrefixBlockHandle disk_handle;
    ASSERT_TRUE(disk.writeBlock(handle, &disk_handle, nullptr, &error)) << error;
    EXPECT_EQ(disk.archivePath(), archivePath(dir));
    EXPECT_TRUE(std::filesystem::is_regular_file(disk.archivePath()));

    PrefixBlockHandle hydrated;
    ASSERT_TRUE(disk.readBlock(testKey(), layout, &hydrated, &error)) << error;
    EXPECT_EQ(*hydrated.kv_storage, *handle.kv_storage);
    EXPECT_EQ(*hydrated.terminal_logits_storage, *handle.terminal_logits_storage);
    EXPECT_EQ(hydrated.total_bytes, handle.total_bytes);
    cleanup();
}

TEST(Test__DiskPrefixStorageBackend, PreservesHybridPayloadAndStateFlag)
{
    const auto dir = tempDir();
    const auto cleanup = [&]() { std::filesystem::remove_all(dir); };

    RamPrefixStorageBackend ram(1024);
    auto layout = makeLayout();
    layout.includes_hybrid_state = true;
    layout.hybrid_host_state_bytes = 10;
    layout.hybrid_state_bytes = 10;
    auto handle = ram.allocate(testKey(), layout);
    ASSERT_TRUE(handle.valid());
    ASSERT_NE(handle.hybrid_storage, nullptr);
    std::fill(handle.hybrid_storage->begin(), handle.hybrid_storage->end(), 0x5a);
    handle.has_hybrid_state = true;
    handle.has_terminal_logits = true;

    DiskPrefixStorageBackend disk(
        archivePath(dir), 1024, kModelArtifactIdentity);
    ASSERT_TRUE(disk.ready()) << disk.initializationError();
    std::string error;
    PrefixBlockHandle disk_handle;
    ASSERT_TRUE(disk.writeBlock(handle, &disk_handle, nullptr, &error)) << error;

    PrefixBlockHandle hydrated;
    ASSERT_TRUE(disk.readBlock(testKey(), layout, &hydrated, &error)) << error;
    ASSERT_NE(hydrated.hybrid_storage, nullptr);
    EXPECT_EQ(*hydrated.hybrid_storage, *handle.hybrid_storage);
    EXPECT_TRUE(hydrated.has_hybrid_state);
    EXPECT_TRUE(hydrated.has_terminal_logits);
    cleanup();
}

TEST(Test__DiskPrefixStorageBackend, PreservesModelRuntimeStatePayload)
{
    const auto dir = tempDir();
    const auto cleanup = [&]() { std::filesystem::remove_all(dir); };

    RamPrefixStorageBackend ram(1024);
    const auto layout = makeLayout();
    auto handle = ram.allocate(testKey(), layout);
    ASSERT_TRUE(handle.valid());
    ASSERT_TRUE(ram.attachModelRuntimeState(&handle,
        std::make_shared<std::vector<uint8_t>>(
            std::initializer_list<uint8_t>{9, 8, 7, 6, 5})));

    DiskPrefixStorageBackend disk(
        archivePath(dir), 1024, kModelArtifactIdentity);
    ASSERT_TRUE(disk.ready()) << disk.initializationError();
    std::string error;
    PrefixBlockHandle disk_handle;
    ASSERT_TRUE(disk.writeBlock(handle, &disk_handle, nullptr, &error)) << error;

    PrefixBlockHandle hydrated;
    ASSERT_TRUE(disk.readBlock(testKey(), layout, &hydrated, &error)) << error;
    EXPECT_TRUE(hydrated.has_model_runtime_state);
    ASSERT_NE(hydrated.model_runtime_state_storage, nullptr);
    EXPECT_TRUE(std::ranges::equal(hydrated.model_runtime_state_storage->bytes(),
                                  handle.model_runtime_state_storage->bytes()));
    EXPECT_EQ(hydrated.total_bytes, handle.total_bytes);
    cleanup();
}

TEST(Test__DiskPrefixStorageBackend, PayloadContentsAreOpaqueToMetadataValidation)
{
    const auto dir = tempDir();
    const auto cleanup = [&]() { std::filesystem::remove_all(dir); };

    RamPrefixStorageBackend ram(1024);
    const auto layout = makeLayout();
    auto handle = ram.allocate(testKey(), layout);
    ASSERT_TRUE(handle.valid());
    (*handle.kv_storage)[0] = 42;

    DiskPrefixStorageBackend disk(
        archivePath(dir), 1024, kModelArtifactIdentity);
    ASSERT_TRUE(disk.ready()) << disk.initializationError();
    std::string error;
    PrefixBlockHandle disk_handle;
    ASSERT_TRUE(disk.writeBlock(handle, &disk_handle, nullptr, &error)) << error;

    const auto payload_path = singlePayloadPath(disk.archivePath());
    const auto archive_bytes = std::filesystem::file_size(payload_path);
    ASSERT_GT(archive_bytes, 17u);
    std::fstream archive(
        payload_path,
        std::ios::binary | std::ios::in | std::ios::out);
    archive.seekg(static_cast<std::streamoff>(archive_bytes - 1));
    char byte = 0;
    archive.read(&byte, 1);
    byte ^= 0x5a;
    archive.seekp(static_cast<std::streamoff>(archive_bytes - 1));
    archive.write(&byte, 1);
    archive.close();

    PrefixBlockHandle hydrated;
    ASSERT_TRUE(disk.readBlock(testKey(), layout, &hydrated, &error)) << error;
    EXPECT_EQ(hydrated.terminal_logits_storage->back(), static_cast<uint8_t>(byte));
    EXPECT_EQ(hydrated.payload_identity, handle.payload_identity);
    cleanup();
}

TEST(Test__DiskPrefixStorageBackend, DiscoversCommittedBlocksAfterRestart)
{
    const auto dir = tempDir();
    const auto cleanup = [&]() { std::filesystem::remove_all(dir); };
    const auto layout = makeLayout();
    PrefixPayloadIdentity original_identity;

    {
        RamPrefixStorageBackend ram(1024);
        auto handle = ram.allocate(testKey(), layout);
        ASSERT_TRUE(handle.valid());
        original_identity = handle.payload_identity;
        std::fill(handle.kv_storage->begin(), handle.kv_storage->end(), 0x39);

        DiskPrefixStorageBackend writer(
            archivePath(dir), 1024, kModelArtifactIdentity);
        ASSERT_TRUE(writer.ready()) << writer.initializationError();
        PrefixBlockHandle disk_handle;
        std::string error;
        ASSERT_TRUE(writer.writeBlock(handle, &disk_handle, nullptr, &error)) << error;
    }

    DiskPrefixStorageBackend reopened(
        archivePath(dir), 1024, kModelArtifactIdentity);
    ASSERT_TRUE(reopened.ready()) << reopened.initializationError();
    std::string error;
    const auto entries =
        reopened.compatibleEntries(testKey().fingerprint, layout, &error);
    ASSERT_EQ(entries.size(), 1u) << error;
    EXPECT_EQ(entries.front().key, testKey());
    EXPECT_EQ(entries.front().payload_identity, original_identity);

    PrefixBlockHandle hydrated;
    ASSERT_TRUE(reopened.readBlock(testKey(), layout, &hydrated, &error)) << error;
    EXPECT_EQ(hydrated.payload_identity, original_identity);
    EXPECT_TRUE(std::all_of(
        hydrated.kv_storage->begin(),
        hydrated.kv_storage->end(),
        [](uint8_t value) { return value == 0x39; }));
    cleanup();
}

TEST(Test__DiskPrefixStorageBackend, TruncatesInterruptedTailWithoutLosingCommittedBlocks)
{
    const auto dir = tempDir();
    const auto cleanup = [&]() { std::filesystem::remove_all(dir); };
    const auto layout = makeLayout();

    RamPrefixStorageBackend ram(1024);
    auto handle = ram.allocate(testKey(), layout);
    ASSERT_TRUE(handle.valid());

    {
        DiskPrefixStorageBackend writer(
            archivePath(dir), 1024, kModelArtifactIdentity);
        ASSERT_TRUE(writer.ready()) << writer.initializationError();
        PrefixBlockHandle disk_handle;
        std::string error;
        ASSERT_TRUE(writer.writeBlock(handle, &disk_handle, nullptr, &error)) << error;
    }
    const auto committed_bytes = std::filesystem::file_size(archivePath(dir));
    {
        std::ofstream interrupted(
            archivePath(dir),
            std::ios::binary | std::ios::app);
        interrupted << "LLKVR001partial";
    }
    ASSERT_GT(std::filesystem::file_size(archivePath(dir)), committed_bytes);

    DiskPrefixStorageBackend reopened(
        archivePath(dir), 1024, kModelArtifactIdentity);
    ASSERT_TRUE(reopened.ready()) << reopened.initializationError();
    EXPECT_EQ(std::filesystem::file_size(archivePath(dir)), committed_bytes);
    PrefixBlockHandle hydrated;
    std::string error;
    EXPECT_TRUE(reopened.readBlock(testKey(), layout, &hydrated, &error)) << error;
    cleanup();
}

TEST(Test__DiskPrefixStorageBackend, EvictsOldestActiveRecordAtBudget)
{
    const auto dir = tempDir();
    const auto cleanup = [&]() { std::filesystem::remove_all(dir); };

    auto layout = makeLayout();
    layout.includes_terminal_logits = false;
    layout.terminal_logits_bytes = 0;
    const size_t block_bytes = layout.totalBytes();
    ASSERT_GT(block_bytes, 0u);

    RamPrefixStorageBackend ram(block_bytes * 3);
    DiskPrefixStorageBackend disk(
        archivePath(dir),
        block_bytes * 2,
        kModelArtifactIdentity);
    ASSERT_TRUE(disk.ready()) << disk.initializationError();

    std::vector<PrefixCacheKey> keys;
    std::string error;
    for (int block = 0; block < 3; ++block)
    {
        const auto key = makePrefixCacheKey(
            testKey().fingerprint,
            0,
            block,
            block,
            {block + 1});
        keys.push_back(key);
        auto handle = ram.allocate(key, layout);
        ASSERT_TRUE(handle.valid());
        PrefixBlockHandle disk_handle;
        std::vector<PrefixCacheKey> evicted;
        ASSERT_TRUE(disk.writeBlock(
            handle,
            &disk_handle,
            &evicted,
            &error))
            << error;
        if (block == 2)
        {
            ASSERT_EQ(evicted.size(), 1u);
            EXPECT_EQ(evicted.front(), keys.front());
        }
    }

    EXPECT_LE(disk.usedBytes(), block_bytes * 2);
    PrefixBlockHandle hydrated;
    EXPECT_FALSE(disk.readBlock(keys.front(), layout, &hydrated, &error));
    EXPECT_TRUE(disk.readBlock(keys[1], layout, &hydrated, &error)) << error;
    cleanup();
}

TEST(Test__DiskPrefixStorageBackend, AccessedRecordSurvivesBudgetEvictionAndRestart)
{
    const auto dir = tempDir();
    const auto cleanup = [&]() { std::filesystem::remove_all(dir); };

    auto layout = makeLayout();
    layout.includes_terminal_logits = false;
    layout.terminal_logits_bytes = 0;
    const size_t block_bytes = layout.totalBytes();
    ASSERT_GT(block_bytes, 0u);

    const auto make_key =
        [&](int block)
    {
        return makePrefixCacheKey(
            testKey().fingerprint,
            0,
            block,
            block,
            {100 + block});
    };
    const PrefixCacheKey a_key = make_key(0);
    const PrefixCacheKey b_key = make_key(1);
    const PrefixCacheKey c_key = make_key(2);

    {
        RamPrefixStorageBackend ram(block_bytes * 3);
        DiskPrefixStorageBackend disk(
            archivePath(dir),
            block_bytes * 2,
            kModelArtifactIdentity);
        ASSERT_TRUE(disk.ready()) << disk.initializationError();

        std::string error;
        for (const PrefixCacheKey &key : {a_key, b_key})
        {
            auto handle = ram.allocate(key, layout);
            ASSERT_TRUE(handle.valid());
            PrefixBlockHandle disk_handle;
            ASSERT_TRUE(disk.writeBlock(
                handle,
                &disk_handle,
                nullptr,
                &error))
                << error;
        }

        PrefixBlockHandle touched;
        ASSERT_TRUE(disk.readBlock(
            a_key,
            layout,
            &touched,
            &error))
            << error;

        auto c = ram.allocate(c_key, layout);
        ASSERT_TRUE(c.valid());
        PrefixBlockHandle c_disk;
        std::vector<PrefixCacheKey> evicted;
        ASSERT_TRUE(disk.writeBlock(
            c,
            &c_disk,
            &evicted,
            &error))
            << error;
        ASSERT_EQ(evicted.size(), 1u);
        EXPECT_EQ(evicted.front(), b_key)
            << "A's payload-free touch must make untouched B the oldest record";
    }

    /*
     * Reopening forces recency to be reconstructed from committed archive
     * records. This catches implementations that update only an in-memory LRU.
     */
    DiskPrefixStorageBackend reopened(
        archivePath(dir),
        block_bytes * 2,
        kModelArtifactIdentity);
    ASSERT_TRUE(reopened.ready()) << reopened.initializationError();
    std::string error;
    PrefixBlockHandle hydrated;
    EXPECT_TRUE(reopened.readBlock(
        a_key,
        layout,
        &hydrated,
        &error))
        << error;
    EXPECT_FALSE(reopened.readBlock(
        b_key,
        layout,
        &hydrated,
        &error));
    EXPECT_TRUE(reopened.readBlock(
        c_key,
        layout,
        &hydrated,
        &error))
        << error;
    cleanup();
}

/** @test RAM/SSD roundtrips preserve compact QFN sections and row-only hydration never reads endpoints. */
TEST(Test__DiskPrefixStorageBackend, FlashNextCompactAuxiliarySectionsPersistAndSelectLiveRows)
{
    const auto directory = tempDir();
    auto layout = makeLayout();
    layout.mtp_layers = 1;
    layout.includes_mtp_state = true;
    layout.mtp_kv_bytes = 8;
    layout.main_auxiliary = {CacheAuxiliaryStateKind::QwenFlashNext, 8, 12, true};
    layout.mtp_auxiliary = {CacheAuxiliaryStateKind::QwenFlashNext, 4, 16, true};
    {
        RamPrefixStorageBackend ram(1024u);
        auto source = ram.allocate(testKey(), layout);
        ASSERT_TRUE(source.valid());
        ASSERT_TRUE(source.model_auxiliary_storage);
        for (size_t i = 0; i < source.model_auxiliary_storage->size(); ++i)
            (*source.model_auxiliary_storage)[i] = static_cast<uint8_t>(i + 1);
        DiskPrefixStorageBackend disk(archivePath(directory), 1024u, kModelArtifactIdentity);
        std::string error;
        ASSERT_TRUE(disk.writeBlock(source, nullptr, nullptr, &error)) << error;
    }
    {
        auto disk = std::make_shared<DiskPrefixStorageBackend>(archivePath(directory), 1024u, kModelArtifactIdentity);
        RamPrefixStorageBackend ram(1024u);
        std::string error;
        auto ticket = disk->captureLookupSource(testKey(), layout, &error);
        ASSERT_TRUE(ticket) << error;
        ASSERT_TRUE(disk->selectHydrationSections(*ticket, PrefixPayloadReadSet::SequenceRows, &error)) << error;
        PayloadReadObservation reads(singlePayloadPath(disk->archivePath()), layout.totalBytes());
        PrefixBlockHandle rows;
        ASSERT_TRUE(disk->hydrateSelected(*ticket, ram, &rows, &error)) << error;
        EXPECT_EQ(rows.layout.modelAuxiliaryBytes(), 12u);
        EXPECT_EQ(reads.bytes, 16u + 8u + 12u);
        ASSERT_EQ(rows.model_auxiliary_storage->size(), 12u);
        for (size_t i = 0; i < 12; ++i) EXPECT_EQ((*rows.model_auxiliary_storage)[i], i + 1);
        EXPECT_EQ(rows.mainAuxiliaryEndpointData(), nullptr);
        EXPECT_EQ(rows.mtpAuxiliaryEndpointData(), nullptr);
        ASSERT_TRUE(ram.release(rows));
    }
    {
        DiskPrefixStorageBackend disk(archivePath(directory), 1024u, kModelArtifactIdentity);
        PrefixBlockHandle whole;
        std::string error;
        ASSERT_TRUE(disk.readBlock(testKey(), layout, &whole, &error)) << error;
        EXPECT_EQ(whole.layout.main_auxiliary, layout.main_auxiliary);
        EXPECT_EQ(whole.layout.mtp_auxiliary, layout.mtp_auxiliary);
        ASSERT_EQ(whole.model_auxiliary_storage->size(), 40u);
        for (size_t i = 0; i < 40; ++i) EXPECT_EQ((*whole.model_auxiliary_storage)[i], i + 1);
        EXPECT_EQ(*whole.mainAuxiliaryEndpointData(), 13u);
        EXPECT_EQ(*whole.mtpAuxiliaryEndpointData(), 25u);
    }
    std::filesystem::remove_all(directory);
}

/** @brief Restart preserves the authenticated format and refuses same-size foreign hydration. */
TEST(Test__DiskPrefixStorageBackend,
     HybridRecurrenceLayoutSurvivesRestartAndRejectsForeignHydration)
{
    using L = GDNRecurrenceStateLayout;
    const auto dir = tempDir();
    auto layout = makeLayout();
    layout.includes_hybrid_state = true;
    layout.hybrid_device_state_bytes = 6 * sizeof(float);
    layout.hybrid_state_bytes = layout.hybrid_device_state_bytes;
    layout.hybrid_device_recurrence_layout = L::ValueMajorKeyContiguous;
    RamPrefixStorageBackend ram(1024);
    auto source = ram.allocate(testKey(), layout);
    ASSERT_TRUE(source.valid());
    ASSERT_NE(source.hybrid_storage, nullptr);
    std::fill(source.hybrid_storage->begin(), source.hybrid_storage->end(), 0x5a);
    source.has_hybrid_state = true;
    std::string error;
    {
        DiskPrefixStorageBackend disk(archivePath(dir), 1024, kModelArtifactIdentity);
        ASSERT_TRUE(disk.ready()) << disk.initializationError();
        PrefixBlockHandle stored;
        ASSERT_TRUE(disk.writeBlock(source, &stored, nullptr, &error)) << error;
    }
    {
        DiskPrefixStorageBackend disk(archivePath(dir), 1024, kModelArtifactIdentity);
        ASSERT_TRUE(disk.ready()) << disk.initializationError();
        PrefixBlockHandle restored;
        auto foreign = layout;
        foreign.hybrid_device_recurrence_layout = L::KeyMajorValueContiguous;
        EXPECT_FALSE(disk.readBlock(testKey(), foreign, &restored, &error));
        ASSERT_TRUE(disk.readBlock(testKey(), layout, &restored, &error)) << error;
        EXPECT_EQ(restored.layout.hybrid_device_recurrence_layout, L::ValueMajorKeyContiguous);
        ASSERT_NE(restored.hybrid_storage, nullptr);
        EXPECT_EQ(*source.hybrid_storage, *restored.hybrid_storage);
    }
    std::filesystem::remove_all(dir);
}

namespace
{
    /**
     * @brief Rewrite only tiny authored journal metadata with valid v5 framing.
     * @param path Real test archive, after every writer has retired.
     * @param fingerprint Exact CPU generation whose layout is reauthored.
     * @param edit Mutation of bounded metadata; immutable payload files are never read.
     * @param entire_record True permits record mutation; default retains existing layout-only callers.
     * @param authored_type Nonzero explicitly reauthors a committed type for bounded corruption tests.
     */
    void reauthorCPUArchiveMetadata(const std::filesystem::path &path, uint64_t fingerprint,
                                   const std::function<void(nlohmann::json &)> &edit,
                                   bool entire_record = false, uint32_t authored_type = 0)
    {
        const auto original = authoredJournalBytes(path);
        std::string result = original.substr(0, 80);
        const auto load = [&](size_t offset, size_t bytes) {
            uint64_t word = 0;
            for (size_t b = 0; b < bytes; ++b)
                word |= uint64_t(static_cast<unsigned char>(original.at(offset + b))) << (8 * b);
            return word;
        };
        const auto store = [](std::string &bytes, size_t offset, uint64_t word, size_t count) {
            for (size_t b = 0; b < count; ++b) bytes.at(offset + b) = static_cast<char>(word >> (8 * b));
        };
        size_t changed = 0;
        for (size_t cursor = 80; cursor < original.size();)
        {
            const auto regions = authoredJournalRecordRegions(original, cursor);
            const size_t record_bytes = regions[0].bytes + regions[1].bytes + regions[2].bytes;
            auto metadata = nlohmann::json::parse(original.substr(regions[1].offset, regions[1].bytes));
            if (load(cursor + 12, 4) == 1 && metadata.at("key").at("fingerprint").get<uint64_t>() == fingerprint)
            {
                edit(entire_record ? metadata : metadata.at("layout"));
                const auto text = metadata.dump();
                std::string preamble = original.substr(cursor, regions[0].bytes);
                std::string footer = original.substr(regions[2].offset, regions[2].bytes);
                const auto checksum = hashPrefixBytes(text.data(), text.size());
                const uint32_t type = authored_type ? authored_type : static_cast<uint32_t>(load(cursor + 12, 4));
                store(preamble, 12, type, 4);
                store(preamble, 16, preamble.size() + text.size() + footer.size(), 8);
                store(preamble, 24, text.size(), 8);
                store(preamble, 48, checksum, 8);
                uint64_t commit = combinePrefixHash(checksum, type);
                commit = combinePrefixHash(commit, load(cursor + 40, 8));
                for (const auto &section : metadata.at("sections"))
                    commit = combinePrefixHash(commit, section.at("bytes").get<uint64_t>());
                store(footer, 8, commit, 8);
                result += preamble + text + footer;
                ++changed;
            }
            else result.append(original, cursor, record_bytes);
            cursor += record_bytes;
        }
        if (changed != 1) throw std::logic_error("Expected exactly one authored CPU record");
        std::ofstream journal(path, std::ios::binary | std::ios::trunc);
        journal.write(result.data(), static_cast<std::streamsize>(result.size()));
        if (!journal) throw std::runtime_error("Failed to publish authored metadata framing");
    }

    /**
     * @brief Read one tiny committed layout for metadata-only preservation evidence.
     * @param path Authored journal, never its immutable payload file.
     * @param fingerprint Exact retained generation.
     * @return Original JSON layout including unknown bounded fields.
     */
    nlohmann::json authoredCPUArchiveLayout(const std::filesystem::path &path, uint64_t fingerprint)
    {
        const auto journal = authoredJournalBytes(path);
        for (size_t cursor = 80; cursor < journal.size();)
        {
            const auto regions = authoredJournalRecordRegions(journal, cursor);
            auto metadata = nlohmann::json::parse(journal.substr(regions[1].offset, regions[1].bytes));
            if (metadata.contains("layout") && metadata.at("key").at("fingerprint").get<uint64_t>() == fingerprint)
                return metadata.at("layout");
            cursor += regions[0].bytes + regions[1].bytes + regions[2].bytes;
        }
        throw std::logic_error("Missing authored CPU layout");
    }

    /** @return Actual square-head cache with one CPU epoch bank and convolution state. */
    std::unique_ptr<llaminar2::CPUHybridRingKVCacheFP32> diskEpochCache(int phase)
    {
        HybridKVCacheConfig config;
        config.layer_types = {"gdn"};
        config.gdn_conv_kernel_size = 3;
        config.gdn_state_size = 3;
        config.gdn_group_count = config.gdn_time_step_rank = config.n_heads = 1;
        static MPIContext context(0, 1, MPI_COMM_WORLD);
        auto cache = std::make_unique<CPUHybridRingKVCacheFP32>(config, context, 1, 1, 32, 1, 3, DeviceId::cpu());
        auto *state = cache->getGDNState(0);
        const CPUGDNStateLayout layout(1, 3, 3);
        std::fill(state->recurrence_state.begin(), state->recurrence_state.end(), -999.0f);
        state->recurrence_state[0] = static_cast<float>(phase);
        for (size_t i = 1; i < layout.packedHeadBytes(phase) / sizeof(float); ++i)
            state->recurrence_state[i] = float(static_cast<int>(i % 17) - 8) / 64.0f;
        for (size_t i = 0; i < state->conv_state.size(); ++i) state->conv_state[i] = float(i + 1) / 32.0f;
        return cache;
    }

    /** @return Exact durable descriptor for the retained layout extent. */
    HybridPrefixStateDescriptor diskEpochDescriptor(const PrefixPayloadLayout &layout)
    {
        HybridPrefixStateDescriptor descriptor;
        descriptor.host_encoding = HybridPrefixHostEncoding::CPUFixedEpochPackedV2;
        descriptor.host_payload_bytes = layout.hybrid_host_state_bytes;
        return descriptor;
    }
}

/** @test Real packed wire extent survives RAM/disk restart and exact subsequent recurrence. */
TEST(Test__DiskPrefixStorageBackend, CPUFixedEpochPackedRestartUsesLiveBytes)
{
    llaminar::v2::ThreadCountGuard threads(1);
    const auto directory = tempDir();
    auto source = diskEpochCache(6), restored = diskEpochCache(1);
    const auto schema = buildDensePrefixPayloadLayout(*source, DeviceId::cpu(), 16);
    auto live = schema;
    applyHybridPrefixPayloadExtent(live, *source, 0);
    ASSERT_LT(live.hybrid_host_state_bytes, schema.hybrid_host_state_bytes);
    // A coincident physical/local length must never infer a durable encoding.
    ASSERT_EQ(live.hybrid_host_state_bytes, source->hybridPrefixStateMetadata().host_bytes);
    RamPrefixStorageBackend ram(schema.totalBytes() * 2);
    auto record = ram.allocate(testKey(), live);
    ASSERT_TRUE(record.valid());
    ASSERT_TRUE(source->exportHybridPrefixState(diskEpochDescriptor(live), record.hybrid_payload, nullptr));
    record.has_hybrid_state = true;
    {
        DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
        std::string error;
        ASSERT_TRUE(disk.writeBlock(record, nullptr, nullptr, &error)) << error;
    }
    // A restart restore hydrates into a fresh RAM key owner, not alongside
    // the original source incarnation. Capacity alone never permits duplicate
    // ownership of one key in the same RAM backend.
    EXPECT_EQ(ram.allocationCount(), 1u);
    EXPECT_EQ(ram.usedBytes(), live.totalBytes());
    std::string duplicate_error;
    EXPECT_FALSE(ram.allocateWithDiagnostics(testKey(), live, &duplicate_error).valid());
    EXPECT_NE(duplicate_error.find("prefix key already owns a RAM archive allocation"), std::string::npos);
    EXPECT_EQ(ram.allocationCount(), 1u);
    EXPECT_EQ(ram.usedBytes(), live.totalBytes());
    ASSERT_TRUE(ram.release(record));
    record = {};
    EXPECT_EQ(ram.allocationCount(), 0u);
    EXPECT_EQ(ram.usedBytes(), 0u);
    {
        auto disk = std::make_shared<DiskPrefixStorageBackend>(archivePath(directory), 0u, kModelArtifactIdentity);
        ASSERT_TRUE(disk->ready()) << disk->initializationError();
        std::string error;
        auto ticket = disk->captureLookupSource(testKey(), schema, &error);
        ASSERT_TRUE(ticket) << error;
        PayloadReadObservation reads(singlePayloadPath(disk->archivePath()), live.totalBytes());
        PrefixBlockHandle hydrated;
        // Capturing immutable metadata does not authorize payload reads. The
        // production selection frontier fixes the read set and recency first.
        EXPECT_FALSE(disk->hydrateSelected(*ticket, ram, &hydrated, &error));
        EXPECT_FALSE(hydrated.valid());
        EXPECT_EQ(reads.bytes, 0u);
        ASSERT_TRUE(disk->selectHydrationSections(*ticket, PrefixPayloadReadSet::WholeArchive, &error)) << error;
        EXPECT_EQ(reads.bytes, 0u) << "Read-set admission is metadata-only";
        ASSERT_TRUE(disk->hydrateSelected(*ticket, ram, &hydrated, &error)) << error;
        EXPECT_EQ(reads.bytes, live.totalBytes());
        PrefixBlockHandle second;
        EXPECT_FALSE(disk->hydrateSelected(*ticket, ram, &second, &error));
        EXPECT_FALSE(second.valid());
        EXPECT_EQ(reads.bytes, live.totalBytes()) << "Consumed ticket cannot reread the payload";
        EXPECT_EQ(hydrated.total_bytes, live.totalBytes());
        EXPECT_EQ(hydrated.hybridBytes(), live.hybrid_host_state_bytes);
        EXPECT_EQ(ram.allocationCount(), 1u);
        EXPECT_EQ(ram.usedBytes(), live.totalBytes());
        ASSERT_TRUE(restored->importHybridPrefixState(diskEpochDescriptor(hydrated.layout), hydrated.hybrid_payload, nullptr));
        auto wrong = diskEpochDescriptor(hydrated.layout);
        wrong.host_encoding = HybridPrefixHostEncoding::CPUFixedEpochLocalImage;
        EXPECT_FALSE(restored->importHybridPrefixState(wrong, hydrated.hybrid_payload, nullptr));
        const auto *a = source->getGDNState(0);
        auto *b = restored->getGDNState(0);
        const CPUGDNStateLayout state_layout(1, 3, 3);
        const auto active = state_layout.packedHeadBytes(6);
        EXPECT_EQ(std::memcmp(a->recurrence_state.data(), b->recurrence_state.data(), active), 0);
        EXPECT_EQ(a->conv_state, b->conv_state);
        EXPECT_TRUE(std::all_of(b->recurrence_state.begin() + active / sizeof(float), b->recurrence_state.end(),
                                [](float value) { return std::bit_cast<uint32_t>(value) == 0u; }));
        auto oracle = a->recurrence_state;
        CPUGatedDeltaNet kernel;
        const float q[]{0.2f,-0.7f,0.4f}, k[]{-0.3f,0.6f,0.1f}, v[]{0.1f,0.3f,-0.4f};
        const float alpha=0.2f,beta=-0.1f,alog=-0.4f,bias=0.05f;
        float expected[3]{}, actual[3]{};
        ASSERT_TRUE(kernel.recurrent_step(q,k,v,&alpha,&beta,&alog,&bias,expected,oracle.data(),1,3,3,true));
        ASSERT_TRUE(kernel.recurrent_step(q,k,v,&alpha,&beta,&alog,&bias,actual,b->recurrence_state.data(),1,3,3,true));
        EXPECT_EQ(std::memcmp(expected, actual, sizeof(expected)), 0);
        ASSERT_TRUE(ram.release(hydrated));
        hydrated = {};
        EXPECT_EQ(ram.allocationCount(), 0u);
        EXPECT_EQ(ram.usedBytes(), 0u);
    }
    std::filesystem::remove_all(directory);
}

/** @test Unsupported CPU generations remain indexed/evictable but never hydrate in mixed archives. */
TEST(Test__DiskPrefixStorageBackend, CPUFixedEpochMixedLegacyArchivePreservesOpaqueRecords)
{
    for (int encoding : {-1, 1, 77})
    {
        SCOPED_TRACE(encoding);
        const auto directory = tempDir();
        auto cache = diskEpochCache(2);
        auto schema = buildDensePrefixPayloadLayout(*cache, DeviceId::cpu(), 16), live = schema;
        applyHybridPrefixPayloadExtent(live, *cache, 0);
        const auto key = [](uint64_t fingerprint) { return makePrefixCacheKey(fingerprint, 0, 0, 0, {1,2}); };
        const auto old_key=key(101), current_key=key(102), attention_key=key(103), gpu_key=key(104);
        auto attention = makeLayout(), gpu = makeLayout();
        gpu.device = DeviceId(DeviceType::ROCm, 0);
        gpu.gdn_layers = 1; gpu.total_layers = 2;
        gpu.includes_hybrid_state = true;
        gpu.hybrid_state_bytes = gpu.hybrid_device_state_bytes = 32;
        gpu.hybrid_device_recurrence_layout = GDNRecurrenceStateLayout::ValueMajorKeyContiguous;
        RamPrefixStorageBackend ram(8192u);
        std::filesystem::path old_payload;
        {
            DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
            std::string error;
            for (const auto &identity : {old_key, current_key, attention_key, gpu_key})
            {
                const auto &layout = identity == attention_key ? attention : identity == gpu_key ? gpu : live;
                auto item = ram.allocate(identity, layout);
                ASSERT_TRUE(item.valid());
                if (identity == old_key || identity == current_key)
                {
                    ASSERT_TRUE(cache->exportHybridPrefixState(diskEpochDescriptor(live), item.hybrid_payload, nullptr));
                }
                item.has_hybrid_state = layout.includes_hybrid_state;
                ASSERT_TRUE(disk.writeBlock(item, nullptr, nullptr, &error)) << error;
                if (identity == old_key) old_payload = singlePayloadPath(disk.archivePath());
                ASSERT_TRUE(ram.release(item));
            }
        }
        reauthorCPUArchiveMetadata(archivePath(directory), old_key.fingerprint, [&](auto &layout) {
            if (encoding < 0) { layout.erase("hybrid_host_encoding"); layout.erase("hybrid_host_state_capacity_bytes"); }
            else layout["hybrid_host_encoding"] = encoding;
            layout["future_opaque_cpu_field"] = {3, 7, 11};
        });
        const auto opaque_layout = authoredCPUArchiveLayout(archivePath(directory), old_key.fingerprint);
        const auto retained = [&] { struct stat state{}; if (::stat(old_payload.c_str(),&state))
            throw std::runtime_error("Missing retained unsupported CPU payload"); return state; }();
        {
            MaintenancePayloadReads reads(old_payload, live.totalBytes());
            DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
            ASSERT_TRUE(disk.ready()) << disk.initializationError();
            std::string error;
            EXPECT_TRUE(disk.compatibleEntries(old_key.fingerprint, schema, &error).empty());
            EXPECT_FALSE(disk.captureLookupSource(old_key, schema, &error));
            PrefixBlockHandle hydrated;
            EXPECT_FALSE(disk.readBlock(old_key, schema, &hydrated, &error));
            ASSERT_TRUE(disk.readBlock(current_key, schema, &hydrated, &error)) << error;
            ASSERT_TRUE(disk.readBlock(attention_key, attention, &hydrated, &error)) << error;
            ASSERT_TRUE(disk.readBlock(gpu_key, gpu, &hydrated, &error)) << error;
            EXPECT_EQ(disk.usedBytes(), 2 * live.totalBytes() + attention.totalBytes() + gpu.totalBytes());
            ASSERT_TRUE(disk.requestCompaction(&error)) << error;
            ASSERT_TRUE(disk.waitForCompaction(&error)) << error;
            EXPECT_EQ(reads.bytes.load(), 0u);
        }
        {
            DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
            ASSERT_TRUE(disk.ready()) << disk.initializationError();
            const auto after = [&] { struct stat state{}; EXPECT_EQ(::stat(old_payload.c_str(), &state),0); return state; }();
            EXPECT_EQ(after.st_dev, retained.st_dev); EXPECT_EQ(after.st_ino, retained.st_ino); EXPECT_EQ(after.st_size, retained.st_size);
            const auto metadata = authoredJournalBytes(disk.archivePath());
            EXPECT_NE(metadata.find("future_opaque_cpu_field"), std::string::npos);
            EXPECT_EQ(authoredCPUArchiveLayout(disk.archivePath(), old_key.fingerprint), opaque_layout);
            std::string error;
            PrefixBlockHandle restored;
            ASSERT_TRUE(disk.readBlock(current_key, schema, &restored, &error)) << error;
            EXPECT_FALSE(disk.readBlock(old_key, schema, &restored, &error));
        }
        // Unsupported entries remain ordinary capacity owners; no immortal side index.
        {
            DiskPrefixStorageBackend disk(archivePath(directory), attention.totalBytes(), kModelArtifactIdentity);
            ASSERT_TRUE(disk.ready()) << disk.initializationError();
            auto replacement = ram.allocate(key(105), attention);
            std::string error;
            ASSERT_TRUE(disk.writeBlock(replacement, nullptr, nullptr, &error)) << error;
            EXPECT_FALSE(std::filesystem::exists(old_payload));
        }
        std::filesystem::remove_all(directory);
    }
}

/** @test A malformed supported committed CPU layout never authorizes journal truncation or recreation. */
TEST(Test__DiskPrefixStorageBackend, CPUFixedEpochMalformedCommittedLayoutPreservesArchive)
{
    for (int malformed : {0, 1, 2})
    {
        SCOPED_TRACE(malformed);
        const auto directory = tempDir();
        auto cache = diskEpochCache(3);
        auto layout = buildDensePrefixPayloadLayout(*cache, DeviceId::cpu(), 16);
        applyHybridPrefixPayloadExtent(layout, *cache, 0);
        RamPrefixStorageBackend ram(layout.totalBytes());
        auto item = ram.allocate(testKey(), layout);
        ASSERT_TRUE(cache->exportHybridPrefixState(diskEpochDescriptor(layout), item.hybrid_payload, nullptr));
        item.has_hybrid_state = true;
        {
            DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
            std::string error;
            ASSERT_TRUE(disk.writeBlock(item, nullptr, nullptr, &error)) << error;
        }
        reauthorCPUArchiveMetadata(archivePath(directory), testKey().fingerprint, [&](auto &metadata) {
            if (malformed == 0) metadata["hybrid_host_state_capacity_bytes"] = 0u;
            if (malformed == 1) metadata.erase("block_size");
            if (malformed == 2) metadata["gdn_layers"] = "invalid";
        });
        const auto original = authoredJournalBytes(archivePath(directory));
        const auto payload = singlePayloadPath(archivePath(directory));
        for (int reopen = 0; reopen < 2; ++reopen)
        {
            DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
            EXPECT_FALSE(disk.ready());
            EXPECT_NE(disk.initializationError().find("Malformed committed CPU prefix layout"), std::string::npos);
            EXPECT_EQ(authoredJournalBytes(archivePath(directory)), original);
            EXPECT_TRUE(std::filesystem::exists(payload));
        }
        std::filesystem::remove_all(directory);
    }
}

namespace
{
    /** @return Minimal model-owned DeepSeek-V4 target archive with three auxiliary layers. */
    PrefixPayloadLayout dsparkArchiveTarget()
    {
        PrefixPayloadLayout target;
        target.block_size = 8;
        target.total_layers = target.model_state_layers = 3;
        target.main_auxiliary = {CacheAuxiliaryStateKind::DeepSeekV4, 16, 48, true};
        target.terminal_logits_bytes = 16;
        target.includes_terminal_logits = true;
        return target;
    }

    /** @return Same target with the independently packed draft endpoint and a bounded context. */
    PrefixPayloadLayout dsparkArchiveRecord(int frontier)
    {
        auto layout = dsparkArchiveTarget();
        layout.drafter_endpoint.emplace(deepseek4::DeepSeekV4DrafterContextLayout(512, 4, 3, 200), 128, frontier);
        return layout;
    }

    /** @brief Typed persisted-layout cases sharing the committed record invariant. */
    enum class CommittedArchiveFixtureLayout { PackedCPU, OpaqueCPU, PureAttention };
}

/** @test Existing v6 and DSpark v7 records reopen with disjoint geometry and exact selected byte extents. */
TEST(Test__DiskPrefixStorageBackend, DSparkEndpointLifecycle)
{
    const auto directory = tempDir();
    const auto target = dsparkArchiveTarget();
    const auto layout = dsparkArchiveRecord(7);
    const auto &draft = *layout.drafter_endpoint;
    const auto &geometry = draft.geometry();
    const auto key = makePrefixCacheKey(201u, 13u, 1, 4, {5, 6, 7});
    const auto target_key = makePrefixCacheKey(202u, 0u, 0, 0, {1, 2});
    const auto block = layout.main_auxiliary.blockBytes();
    const auto offset = layout.drafterEndpointOffset();
    ASSERT_EQ(offset, target.modelAuxiliaryBytes());
    ASSERT_EQ(layout.drafterEndpointBytes(), 4u * 3u * 200u);
    EXPECT_EQ(draft.atFrontier(2).bytes(), 2u * 3u * 200u);
    EXPECT_EQ(draft.atFrontier(0).bytes(), 0u);
    EXPECT_THROW(draft.atFrontier(129), std::invalid_argument);
    EXPECT_FALSE(target.compatiblePayloadShape(layout));
    EXPECT_TRUE(layout.compatiblePayloadShape(dsparkArchiveRecord(8)));
    std::vector<uint8_t> original(geometry.ringBytes());
    for (size_t byte = 0; byte < original.size(); ++byte) original[byte] = byte % 251u;
    const size_t budget = layout.totalBytes() + target.totalBytes();
    std::string error;
    {
        RamPrefixStorageBackend ram(budget);
        auto ordinary = ram.allocate(target_key, target);
        auto paired = ram.allocate(key, layout);
        ASSERT_TRUE(ordinary.valid() && paired.valid());
        ordinary.has_terminal_logits = paired.has_terminal_logits = true;
        std::fill_n(static_cast<uint8_t *>(ordinary.model_auxiliary_payload), target.modelAuxiliaryBytes(), 0x31);
        auto *auxiliary = static_cast<uint8_t *>(paired.model_auxiliary_payload);
        std::fill_n(auxiliary, offset, 0x6a);
        geometry.forEachEndpointRun(draft.frontier(), [&](const deepseek4::DrafterArchiveRun &run) {
            std::memcpy(auxiliary + offset + run.archiveOffset, original.data() + run.ringOffset, run.bytes);
        });
        auto wrong = paired;
        wrong.layout.drafter_endpoint = draft.atFrontier(6);
        DiskPrefixStorageBackend writer(archivePath(directory), budget, kModelArtifactIdentity);
        ASSERT_TRUE(writer.ready()) << writer.initializationError();
        EXPECT_FALSE(writer.writeBlock(wrong, nullptr, nullptr, &error));
        EXPECT_NE(error.find("record frontier"), std::string::npos);
        ASSERT_TRUE(writer.writeBlock(ordinary, nullptr, nullptr, &error)) << error;
        ASSERT_TRUE(writer.writeBlock(paired, nullptr, nullptr, &error)) << error;
    }
    const auto onDisk = authoredJournalBytes(archivePath(directory));
    const auto first = authoredJournalRecordRegions(onDisk, 80u);
    const auto second = first[2].offset + first[2].bytes;
    EXPECT_EQ(static_cast<unsigned char>(onDisk[88]), 6u);
    EXPECT_EQ(static_cast<unsigned char>(onDisk[second + 8]), 7u);
    EXPECT_FALSE(authoredCPUArchiveLayout(archivePath(directory), target_key.fingerprint).contains("drafter_endpoint"));

    {
        auto disk = std::make_shared<DiskPrefixStorageBackend>(archivePath(directory), budget, kModelArtifactIdentity);
        ASSERT_TRUE(disk->ready()) << disk->initializationError();
        PrefixBlockHandle v6;
        ASSERT_TRUE(disk->readBlock(target_key, target, &v6, &error)) << error;
        EXPECT_FALSE(v6.layout.drafter_endpoint);
        EXPECT_EQ(v6.layout.modelAuxiliaryBytes(), target.modelAuxiliaryBytes());
        EXPECT_FALSE(disk->captureLookupSource(target_key, layout, &error));
        EXPECT_FALSE(disk->captureLookupSource(key, target, &error));
        EXPECT_FALSE(disk->captureLookupSource(key, dsparkArchiveRecord(8), &error));
        auto wrongPair = key;
        ++wrongPair.fingerprint;
        EXPECT_FALSE(disk->captureLookupSource(wrongPair, layout, &error));

        auto rows = disk->captureLookupSource(key, layout, &error);
        auto whole = disk->captureLookupSource(key, layout, &error);
        ASSERT_TRUE(rows && whole) << error;
        ASSERT_TRUE(disk->selectHydrationSections(*rows, PrefixPayloadReadSet::SequenceRows, &error)) << error;
        ASSERT_TRUE(disk->selectHydrationSections(*whole, PrefixPayloadReadSet::WholeArchive, &error)) << error;
        RamPrefixStorageBackend blocks(block), complete(layout.totalBytes());
        PrefixBlockHandle block_only, restored;
        ASSERT_TRUE(disk->hydrateSelected(*rows, blocks, &block_only, &error)) << error;
        EXPECT_EQ(rows->hydratedPayloadBytes(), block);
        EXPECT_EQ(block_only.layout.modelAuxiliaryBytes(), block);
        EXPECT_EQ(block_only.layout.drafterEndpointBytes(), 0u);
        EXPECT_EQ(blocks.usedBytes(), block);
        ASSERT_TRUE(disk->hydrateSelected(*whole, complete, &restored, &error)) << error;
        ASSERT_EQ(restored.layout, layout);
        EXPECT_EQ(whole->hydratedPayloadBytes(), layout.totalBytes());
        const auto *auxiliary = static_cast<const uint8_t *>(restored.model_auxiliary_payload);
        ASSERT_NE(auxiliary, nullptr);
        EXPECT_TRUE(std::all_of(auxiliary, auxiliary + offset, [](uint8_t b) { return b == 0x6a; }));
        std::vector<uint8_t> imported(geometry.ringBytes(), 0xa5);
        geometry.forEachEndpointRun(restored.layout.drafter_endpoint->frontier(), [&](const deepseek4::DrafterArchiveRun &run) {
            std::memcpy(imported.data() + run.ringOffset, auxiliary + offset + run.archiveOffset, run.bytes);
        });
        EXPECT_EQ(imported, original);
        ASSERT_EQ(restored.layout.drafter_endpoint->frontier(), 7);
    }
    std::string foreign_artifact = kModelArtifactIdentity;
    foreign_artifact[0] = foreign_artifact[0] == '0' ? '1' : '0';
    DiskPrefixStorageBackend wrong_artifact(archivePath(directory), budget, foreign_artifact);
    EXPECT_FALSE(wrong_artifact.ready());
    std::filesystem::remove_all(directory);
}

/** @test Reject corrupted metadata or a truncated payload before a DSpark endpoint can hydrate. */
TEST(Test__DiskPrefixStorageBackend, DSparkEndpointRejectsCorruptOrTruncatedRecords)
{
    for (int defect = 0; defect < 6; ++defect)
    {
        SCOPED_TRACE(defect);
        const auto directory = tempDir();
        const auto key = makePrefixCacheKey(203u, 13u, 1, 4, {5, 6, 7});
        const auto layout = dsparkArchiveRecord(7);
        {
            RamPrefixStorageBackend ram(layout.totalBytes());
            auto original = ram.allocate(key, layout);
            ASSERT_TRUE(original.valid());
            original.has_terminal_logits = true;
            DiskPrefixStorageBackend writer(archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
            std::string error;
            ASSERT_TRUE(writer.writeBlock(original, nullptr, nullptr, &error)) << error;
        }
        const auto payload = singlePayloadPath(archivePath(directory));
        if (defect == 5)
            std::filesystem::resize_file(payload, std::filesystem::file_size(payload) - 1u);
        else
            reauthorCPUArchiveMetadata(archivePath(directory), key.fingerprint, [&](auto &record) {
                auto &descriptor = record["drafter_endpoint"];
                if (defect == 0) descriptor["version"] = 91u;
                if (defect == 1) descriptor["frontier"] = 6u;
                if (defect == 2) descriptor["stages"] = std::numeric_limits<uint64_t>::max();
                if (defect == 3) record.erase("drafter_endpoint");
                if (defect == 4) descriptor["entry_bytes"] = 199u;
            });
        const auto corrupt = authoredJournalBytes(archivePath(directory));
        {
            auto invalid = std::make_shared<DiskPrefixStorageBackend>(archivePath(directory), layout.totalBytes(), kModelArtifactIdentity);
            std::string error;
            EXPECT_FALSE(invalid->captureLookupSource(key, layout, &error));
            EXPECT_FALSE(invalid->ready());
            EXPECT_FALSE(invalid->initializationError().empty());
            EXPECT_EQ(authoredJournalBytes(archivePath(directory)), corrupt);
            EXPECT_TRUE(std::filesystem::exists(payload));
        }
        std::filesystem::remove_all(directory);
    }
}

/**
 * @test A framed committed identity error preserves all records and payload files.
 * @details Current/opaque CPU and pure-attention layouts share the universal Put identity
 * invariant. A bad middle record is never treated as an interrupted journal tail.
 */
TEST(Test__DiskPrefixStorageBackend, CommittedIdentityCorruptionPreservesArchive)
{
    for (const auto layout_kind : {CommittedArchiveFixtureLayout::PackedCPU,
                                   CommittedArchiveFixtureLayout::OpaqueCPU,
                                   CommittedArchiveFixtureLayout::PureAttention})
    for (const char *identity : {"payload_identity", "storage_identity"})
    for (int malformed : {0, 1, 2, 3, 4})
    {
        SCOPED_TRACE(static_cast<int>(layout_kind));
        SCOPED_TRACE(identity);
        SCOPED_TRACE(malformed);
        const auto directory = tempDir();
        auto cache = diskEpochCache(3);
        auto layout = layout_kind == CommittedArchiveFixtureLayout::PureAttention
            ? makeLayout() : buildDensePrefixPayloadLayout(*cache, DeviceId::cpu(), 16);
        if (layout_kind != CommittedArchiveFixtureLayout::PureAttention)
            applyHybridPrefixPayloadExtent(layout, *cache, 0);
        RamPrefixStorageBackend ram(layout.totalBytes());
        {
            DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
            ASSERT_TRUE(disk.ready()) << disk.initializationError();
            std::string error;
            for (uint64_t fingerprint : {101u, 102u, 103u})
            {
                auto key = makePrefixCacheKey(fingerprint, 0, 0, 0, {1, 2});
                auto item = ram.allocate(key, layout);
                ASSERT_TRUE(item.valid());
                if (layout_kind != CommittedArchiveFixtureLayout::PureAttention)
                {
                    ASSERT_TRUE(cache->exportHybridPrefixState(
                        diskEpochDescriptor(layout), item.hybrid_payload, nullptr));
                }
                item.has_hybrid_state = layout.includes_hybrid_state;
                ASSERT_TRUE(disk.writeBlock(item, nullptr, nullptr, &error)) << error;
                ASSERT_TRUE(ram.release(item));
            }
        }
        reauthorCPUArchiveMetadata(archivePath(directory), 102u, [&](auto &metadata) {
            if (layout_kind == CommittedArchiveFixtureLayout::OpaqueCPU)
                metadata["layout"]["hybrid_host_encoding"] = 77u;
            if (malformed == 0) metadata.erase(identity);
            if (malformed == 1) metadata[identity] = "invalid";
            if (malformed == 2) metadata[identity] = nlohmann::json::array({1u});
            if (malformed == 3) metadata[identity] = nlohmann::json::array({0u, 0u});
            if (malformed == 4) metadata[identity] = nlohmann::json::array({-1, 2});
        }, true);
        const auto original = authoredJournalBytes(archivePath(directory));
        std::vector<std::pair<std::filesystem::path, uintmax_t>> payloads;
        for (const auto &entry : std::filesystem::recursive_directory_iterator(directory))
            if (entry.is_regular_file() && entry.path() != archivePath(directory))
                payloads.emplace_back(entry.path(), entry.file_size());
        ASSERT_GE(payloads.size(), 3u);
        for (int reopen = 0; reopen < 2; ++reopen)
        {
            DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
            EXPECT_FALSE(disk.ready());
            EXPECT_NE(disk.initializationError().find("committed prefix"), std::string::npos);
            EXPECT_NE(disk.initializationError().find("identity; archive preserved"), std::string::npos);
            EXPECT_EQ(authoredJournalBytes(archivePath(directory)), original);
            for (const auto &[path, bytes] : payloads)
            {
                ASSERT_TRUE(std::filesystem::exists(path));
                EXPECT_EQ(std::filesystem::file_size(path), bytes);
            }
        }
        std::filesystem::remove_all(directory);
    }
}

/**
 * @test A framed committed semantic error preserves all records and payload files.
 * @details Current/opaque CPU and pure-attention layouts share the universal Put identity
 * invariant. A bad middle record is never treated as an interrupted journal tail.
 */
TEST(Test__DiskPrefixStorageBackend, CommittedMetadataCorruptionPreservesArchive)
{
    for (const auto layout_kind : {CommittedArchiveFixtureLayout::PackedCPU,
                                   CommittedArchiveFixtureLayout::OpaqueCPU,
                                   CommittedArchiveFixtureLayout::PureAttention})
    for (int malformed : {0, 1, 2, 3, 4, 5, 6, 7})
    {
        SCOPED_TRACE(static_cast<int>(layout_kind));
        SCOPED_TRACE(malformed);
        const auto directory = tempDir();
        auto cache = diskEpochCache(3);
        auto layout = layout_kind == CommittedArchiveFixtureLayout::PureAttention
            ? makeLayout() : buildDensePrefixPayloadLayout(*cache, DeviceId::cpu(), 16);
        if (layout_kind != CommittedArchiveFixtureLayout::PureAttention)
            applyHybridPrefixPayloadExtent(layout, *cache, 0);
        RamPrefixStorageBackend ram(layout.totalBytes());
        {
            DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
            ASSERT_TRUE(disk.ready()) << disk.initializationError();
            std::string error;
            for (uint64_t fingerprint : {101u, 102u, 103u})
            {
                auto key = makePrefixCacheKey(fingerprint, 0, 0, 0, {1, 2});
                auto item = ram.allocate(key, layout);
                ASSERT_TRUE(item.valid());
                if (layout_kind != CommittedArchiveFixtureLayout::PureAttention)
                {
                    ASSERT_TRUE(cache->exportHybridPrefixState(
                        diskEpochDescriptor(layout), item.hybrid_payload, nullptr));
                }
                item.has_hybrid_state = layout.includes_hybrid_state;
                ASSERT_TRUE(disk.writeBlock(item, nullptr, nullptr, &error)) << error;
                ASSERT_TRUE(ram.release(item));
            }
        }
        reauthorCPUArchiveMetadata(archivePath(directory), 102u, [&](auto &metadata) {
            if (layout_kind == CommittedArchiveFixtureLayout::OpaqueCPU)
                metadata["layout"]["hybrid_host_encoding"] = 77u;
            if (malformed == 0) metadata["layout"].erase("device_type");
            if (malformed == 1) metadata["sections"] = nlohmann::json::object();
            if (malformed == 2) metadata["sections"].erase(metadata["sections"].end() - 1);
            if (malformed == 3) metadata["sections"][0]["name"] = "foreign";
            if (malformed == 4) metadata["total_bytes"] = 0u;
            if (malformed == 5) metadata["sections"][0]["bytes"] =
                metadata["sections"][0]["bytes"].template get<uint64_t>() + 1u;
            if (malformed == 6) metadata["key"]["fingerprint"] = 999u;
            if (malformed == 7)
            {
                const size_t source = layout_kind == CommittedArchiveFixtureLayout::PureAttention ? 0u : 1u;
                const size_t destination = source == 0u ? 1u : 0u;
                metadata["sections"][source]["bytes"] =
                    metadata["sections"][source]["bytes"].template get<uint64_t>() - 1u;
                metadata["sections"][destination]["bytes"] =
                    metadata["sections"][destination]["bytes"].template get<uint64_t>() + 1u;
            }
        }, true, malformed == 6 ? 3u : 0u);
        const auto original = authoredJournalBytes(archivePath(directory));
        std::vector<std::pair<std::filesystem::path, uintmax_t>> payloads;
        for (const auto &entry : std::filesystem::recursive_directory_iterator(directory))
            if (entry.is_regular_file() && entry.path() != archivePath(directory))
                payloads.emplace_back(entry.path(), entry.file_size());
        ASSERT_GE(payloads.size(), 3u);
        for (int reopen = 0; reopen < 2; ++reopen)
        {
            DiskPrefixStorageBackend disk(archivePath(directory), 0u, kModelArtifactIdentity);
            EXPECT_FALSE(disk.ready());
            EXPECT_NE(disk.initializationError().find("committed"), std::string::npos);
            EXPECT_NE(disk.initializationError().find("archive preserved"), std::string::npos);
            EXPECT_EQ(authoredJournalBytes(archivePath(directory)), original);
            for (const auto &[path, bytes] : payloads)
            {
                ASSERT_TRUE(std::filesystem::exists(path));
                EXPECT_EQ(std::filesystem::file_size(path), bytes);
            }
        }
        std::filesystem::remove_all(directory);
    }
}

// ---------------------------------------------------------------------------
// Durable terminal-payload identity: legacy-absent fingerprint vs contract
// ---------------------------------------------------------------------------

/** @test A terminal-payload archive written under the LEGACY fingerprint
 * (head-mix contract field ABSENT) is a miss in RAM and in a reopened disk
 * archive under the contract-bearing fingerprint, so no stale terminal
 * logits/hidden can be consumed; the new-key archive hits with byte-exact
 * terminal bytes, stable across a backend restart.
 */
TEST(Test__DiskPrefixStorageBackend,
     HeadMixContractLegacyAbsentRejectedAndNewKeyHitIsStable)
{
    const auto directory = tempDir();
    const auto archive = archivePath(directory);
    {
        const auto layout = makeLayout();
        // Real fingerprint values: legacy key is the PRE-CONTRACT material
        // (no head-mix field); new key is the contract-bearing material.
        std::vector<PrefixFingerprintField> legacy_fields{
            {"activation_precision", "fp32"},
            {"kv_cache_precision", "fp16"},
            {"k_precision", "fp16"},
            {"v_precision", "fp16"},
            {"kv_layout", "0"},
            {"block_size", "64"},
            {"terminal_state", "mtp"},
        };
        appendProjectionArithmeticFingerprintFields(legacy_fields,
            GDNProjectionArithmetic::Native, MoERouterArithmetic::Native);
        legacy_fields.push_back({"deepseek4_prefill_output_arithmetic",
            "counted-hopper-bf16-fixed-k64-fp64-partitions-v1"});
        legacy_fields.push_back({"deepseek4_prefill_shared_arithmetic",
            "counted-hopper-bf16-fixed-k64-fp64-device-only-v1"});
        legacy_fields.push_back({"deepseek4_prefill_query_arithmetic",
            "counted-hopper-bf16-fixed-k64-fp64-device-only-v1"});
        auto contract_fields = legacy_fields;
        appendDeepSeekV4HeadMixArithmeticFingerprintField(contract_fields,
            PrefillProjectionArithmetic::MInvariantFixedOrder);
        const uint64_t legacy_fingerprint =
            hashPrefixFingerprintFields("runtime", legacy_fields);
        const uint64_t contract_fingerprint =
            hashPrefixFingerprintFields("runtime", contract_fields);
        ASSERT_NE(legacy_fingerprint, contract_fingerprint);

        // Legacy-arithmetic terminal bytes: the pre-fix TF32 head-mix produced
        // 0x40cda8a9-class logits; the fixed-order contract produces
        // 0x40cd9c4e-class. Both are stored as opaque float bytes here.
        const uint32_t legacy_word = 0x40cda8a9u;
        const uint32_t contract_word = 0x40cd9c4eu;

        auto authority = makeArchiveAuthority();
        std::string error;
        RamPrefixStorageBackend ram(256u);
        auto source = ram.allocate(
            makePrefixCacheKey(legacy_fingerprint, 0, 0, 0, {1, 2}), layout);
        ASSERT_TRUE(source.valid());
        ASSERT_TRUE(source.terminal_logits);
        std::fill_n(static_cast<uint8_t *>(source.terminal_logits),
            source.terminalLogitsBytes(), 0xaa);
        std::memcpy(source.terminal_logits, &legacy_word, 4);

        PrefixArchiveWriteDisposition disposition;
        {
            auto disk = DiskPrefixStorageBackend::openShared(
                archive, 256u, kModelArtifactIdentity, authority, &error);
            ASSERT_NE(disk, nullptr) << error;
            ASSERT_TRUE(disk->writeBlock(source, nullptr, nullptr, &error, &disposition)) << error;
        }
        // ALL disk handles are closed before any reopen below.
        ASSERT_TRUE(ram.release(source));

        // Contract-bearing lookup must MISS the legacy archive after a full
        // handle closure + reopen (fresh index, no shared lifetime).
        const auto contract_key =
            makePrefixCacheKey(contract_fingerprint, 0, 0, 0, {1, 2});
        {
            auto disk = DiskPrefixStorageBackend::openShared(
                archive, 256u, kModelArtifactIdentity, authority, &error);
            ASSERT_NE(disk, nullptr) << error;
            EXPECT_FALSE(disk->captureLookupSource(contract_key, layout, &error).has_value());
            EXPECT_FALSE(disk->beginHydration(contract_key, layout, &error).has_value());
        }

        // Exact-contract archive: same fingerprint → hit with byte-exact
        // terminal logits, surviving a fresh reopen of the same archive with
        // every previous handle closed.
        RamPrefixStorageBackend ram2(256u);
        auto fresh = ram2.allocate(contract_key, layout);
        ASSERT_TRUE(fresh.valid());
        ASSERT_TRUE(fresh.terminal_logits);
        std::fill_n(static_cast<uint8_t *>(fresh.terminal_logits),
            fresh.terminalLogitsBytes(), 0xbb);
        std::memcpy(fresh.terminal_logits, &contract_word, 4);
        {
            auto disk = DiskPrefixStorageBackend::openShared(
                archive, 256u, kModelArtifactIdentity, authority, &error);
            ASSERT_NE(disk, nullptr) << error;
            ASSERT_TRUE(disk->writeBlock(fresh, nullptr, nullptr, &error, &disposition)) << error;
        }
        ASSERT_TRUE(ram2.release(fresh));

        {
            auto reopened = DiskPrefixStorageBackend::openShared(
                archive, 256u, kModelArtifactIdentity, authority, &error);
            ASSERT_NE(reopened, nullptr) << error;
            auto ticket = reopened->captureLookupSource(contract_key, layout, &error);
            ASSERT_TRUE(ticket.has_value()) << error;
            ASSERT_TRUE(reopened->selectHydrationSections(*ticket,
                PrefixPayloadReadSet::WholeArchive, &error)) << error;
            RamPrefixStorageBackend ram3(256u);
            PrefixBlockHandle restored;
            ASSERT_TRUE(reopened->hydrateSelected(*ticket, ram3, &restored, &error)) << error;
            ASSERT_TRUE(restored.valid());
            ASSERT_TRUE(restored.terminal_logits);
            ASSERT_TRUE(restored.terminal_logits_storage);
            EXPECT_EQ(restored.key, contract_key);
            // Byte-exact terminal row: the contract word survives the disk
            // round trip; the remaining bytes keep the authored fill.
            uint32_t word = 0;
            std::memcpy(&word, restored.terminal_logits_storage->data(), 4);
            EXPECT_EQ(word, contract_word) << "terminal logits byte-exact";
            EXPECT_TRUE(std::all_of(restored.terminal_logits_storage->begin() + 4,
                restored.terminal_logits_storage->end(),
                [](uint8_t byte) { return byte == 0xbb; }));
        }
        {
            // Restart-stability: reopened after every prior handle closes and
            // admits the same key once more with byte-exact bytes.
            auto reopened_again = DiskPrefixStorageBackend::openShared(
                archive, 256u, kModelArtifactIdentity, authority, &error);
            ASSERT_NE(reopened_again, nullptr) << error;
            auto again = reopened_again->captureLookupSource(contract_key, layout, &error);
            ASSERT_TRUE(again.has_value()) << error;
            auto ticket = reopened_again->beginHydration(contract_key, layout, &error);
            ASSERT_TRUE(ticket.has_value()) << error;
        }
    }
    std::filesystem::remove_all(directory);
}

// ---------------------------------------------------------------------------
// M15: legacy v1 prefill-arithmetic keys miss; resolved family keys hit
// ---------------------------------------------------------------------------

namespace
{
    using DSV4Facts = deepseek4::DeepSeekV4PrefillFacts;
    using DSV4Boundary = deepseek4::PostAttentionBoundary;
    using DSV4Row = deepseek4::DeepSeekV4PrefillRowAuthority;

    DSV4Facts diskCudaFact(int sm_major, int sm_minor, DSV4Boundary boundary,
        DSV4Row row, bool base_ffn = false)
    {
        DSV4Facts facts;
        facts.cuda = true;
        facts.sm_major = sm_major;
        facts.sm_minor = sm_minor;
        facts.boundary = boundary;
        facts.row_authority = row;
        facts.base_ffn = base_ffn;
        return facts;
    }

    // Stored families (S11): values derive from the pure resolver, never from
    // literals typed into the test. TP-unanimous (9.0, 9.0) is deliberately
    // NOT stored: it resolves to the SAME three values as S0-resident (in
    // production the two are separated by dense-TP topology fields, not by
    // these three values), so storing it would hit the same key and a
    // writeBlock would report Reused instead of Stored. It stays exercised in
    // T1 (equal-keys-for-equivalent-rosters) of the fingerprint fixture.
    struct DiskFamily
    {
        const char *name;
        std::vector<DSV4Facts> roster;
        uint32_t word; ///< ONE word table: own terminal word per family.
    };
    const std::vector<DiskFamily> &diskFamilies()
    {
        static const std::vector<DiskFamily> families{{
            {"S0-resident", {diskCudaFact(9, 0, DSV4Boundary::DeviceOnly, DSV4Row::CountedMainPrefill)},
             0x10000000u},
            {"S1-hosted", {diskCudaFact(9, 0, DSV4Boundary::ColocatedCPU, DSV4Row::CountedMainPrefill)},
             0x20000000u},
            {"S2-base-ffn", {diskCudaFact(9, 0, DSV4Boundary::DeviceOnly, DSV4Row::CountedMainPrefill, true)},
             0x30000000u},
            {"S3b-verifier", {diskCudaFact(9, 0, DSV4Boundary::DeviceOnly, DSV4Row::ExactVerifier)},
             0x40000000u},
            {"TP-mixed-90-86", {diskCudaFact(9, 0, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill),
                                diskCudaFact(8, 6, DSV4Boundary::LocalIntermediateShard, DSV4Row::CountedMainPrefill)},
             0x50000000u},
        }};
        return families;
    }

    std::array<std::string, 3> diskResolved(const std::vector<DSV4Facts> &roster)
    {
        const auto values = deepseek4::deepSeekV4PrefillArithmeticFieldValues(roster);
        EXPECT_TRUE(values.has_value());
        return values ? *values : std::array<std::string, 3>{};
    }

    // ONE material helper differing ONLY in the three values (S10).
    std::vector<PrefixFingerprintField> diskM15Material(bool legacy,
        std::string_view output, std::string_view shared, std::string_view query)
    {
        std::vector<PrefixFingerprintField> fields{
            {"activation_precision", "fp32"},
            {"kv_cache_precision", "fp16"},
            {"k_precision", "fp16"},
            {"v_precision", "fp16"},
            {"kv_layout", "0"},
            {"block_size", "64"},
            {"terminal_state", "mtp"},
        };
        appendProjectionArithmeticFingerprintFields(fields,
            GDNProjectionArithmetic::Native, MoERouterArithmetic::Native);
        if (legacy)
        {
            fields.push_back({"deepseek4_prefill_output_arithmetic",
                "counted-hopper-bf16-fixed-k64-fp64-partitions-v1"});
            fields.push_back({"deepseek4_prefill_shared_arithmetic",
                "counted-hopper-bf16-fixed-k64-fp64-device-only-v1"});
            fields.push_back({"deepseek4_prefill_query_arithmetic",
                "counted-hopper-bf16-fixed-k64-fp64-device-only-v1"});
        }
        else
        {
            appendDeepSeekV4PrefillArithmeticFingerprintFields(fields, output, shared, query);
        }
        appendDeepSeekV4HeadMixArithmeticFingerprintField(fields,
            PrefillProjectionArithmetic::MInvariantFixedOrder);
        return fields;
    }

    uint64_t diskFamilyFingerprint(const DiskFamily &family)
    {
        const auto values = diskResolved(family.roster);
        return hashPrefixFingerprintFields("runtime",
            diskM15Material(false, values[0], values[1], values[2]));
    }

    void assertOnlyArithmeticValuesDiffer(
        const std::vector<PrefixFingerprintField> &current,
        const std::vector<PrefixFingerprintField> &legacy)
    {
        ASSERT_EQ(current.size(), legacy.size());
        int differences = 0;
        for (std::size_t index = 0; index < current.size(); ++index)
        {
            const bool arithmetic = current[index].name == "deepseek4_prefill_output_arithmetic" ||
                current[index].name == "deepseek4_prefill_shared_arithmetic" ||
                current[index].name == "deepseek4_prefill_query_arithmetic";
            if (current[index].name != legacy[index].name)
                FAIL() << "field names differ at " << index;
            if (current[index].value != legacy[index].value)
            {
                if (!arithmetic)
                    FAIL() << "non-arithmetic value differs at " << index;
                ++differences;
            }
            else if (arithmetic)
                FAIL() << "arithmetic value unexpectedly identical at " << index;
        }
        EXPECT_EQ(differences, 3);
    }
} // namespace

/** @test T2/T3 for the durable terminal-payload identity (S9-S11): the legacy
 * v1 archive stays readable under its OWN key (no purge), every resolved
 * family key misses it, each family restores its OWN word, directional misses
 * hold in both orders, and no write is ever Reused or evicts another block.
 * Every disk call here mirrors the existing HeadMix control at
 * Test__DiskPrefixStorageBackend.cpp:2770-2860 (openShared / captureLookupSource
 * / selectHydrationSections + hydrateSelected + fill/word pattern), plus the
 * writeBlock/evicted/disposition shape of :493-509. */
#if defined(HAVE_CUDA) && defined(__linux__)
namespace llaminar2
{
    // Cold identity construction consumes admitted facts, not a CUDA context.
    const CUDAHardwareInventory &cudaHardwareMetadata()
    {
        static const CUDAHardwareInventory inventory({CUDADeviceHardware{
            .ordinal=0, .name="Recorded H100", .pci_address="0000:01:00.0",
            .uuid={1}, .pci_domain=0, .pci_bus=1, .pci_device=0,
            .sm_major=9, .sm_minor=0, .sm_count=132, .native_warp_width=32,
            .maximum_threads_per_block=1024, .maximum_threads_per_sm=2048,
            .maximum_blocks_per_sm=32, .registers_per_block=65536, .registers_per_sm=65536,
            .shared_memory_per_block=49152, .shared_memory_optin_per_block=227328,
            .shared_memory_per_sm=233472, .total_memory=96ull<<30, .maximum_grid_y=65535}});
        return inventory;
    }
}

namespace
{
    /**
     * @brief Parent-side environment inherited by re-executed death-test children.
     *
     * Only the archive path crosses the process boundary. The arithmetic
     * family is typed and selected locally in each child. Re-exec rather
     * than inheriting the parent's initialized runtime and restore the
     * environment on every exit path, including fatal assertions.
     */
    class ScopedChildEnvironment final
    {
    public:
        explicit ScopedChildEnvironment(const char *name) : name_(name)
        {
            if (const char *value = std::getenv(name_))
                previous_ = value;
            GTEST_FLAG_SET(death_test_style, "threadsafe");
        }
        ~ScopedChildEnvironment() { select(previous_ ? previous_->c_str() : nullptr); }
        ScopedChildEnvironment(const ScopedChildEnvironment &) = delete;
        ScopedChildEnvironment &operator=(const ScopedChildEnvironment &) = delete;

        /** @brief Set, or with nullptr remove, the value the next child starts with. */
        void select(const char *value) const
        {
            if (value)
                setenv(name_, value, 1);
            else
                unsetenv(name_);
        }

    private:
        const char *name_;
        std::optional<std::string> previous_;
    };

    /** @brief Test-only handoff of the parent's archive root to its re-executed children. */
    constexpr const char *kIndexerArchiveRoot = "LLAMINAR_TEST_DSV4_INDEXER_ARCHIVE_ROOT";
}

TEST(Test__DiskPrefixStorageBackend, DeepSeekV4IndexerProductionCaptureSeparatesArithmetic)
{
    using Grid = deepseek4::cuda::DenseTPPrefillGridControl;
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    for (const bool fp8 : {false, true})
    {
        ASSERT_EXIT(([&] {
            const auto family = fp8 ? deepseek4::CountedRoutedArithmetic::GroupedBF16 : deepseek4::CountedRoutedArithmetic::ExactQ8;
            // Only pointer identity is read: no device work or host mirror.
            std::int32_t count = 0, position = 0;
            const auto rows = DeviceRowRange::deviceCounted(1, &count);
            const auto cut = fp8 ? Grid::WoCut::JoinedNativeGrouped : Grid::WoCut::JoinedOriginal;
            const Grid grid(DeviceId::cuda(0), rows, &position, true, cut, family,
                fp8 ? deepseek4::IndexQueryImage::SwizzledE4M3 : deepseek4::IndexQueryImage::FloatHeads);
            // Bit 11: this roster selects keys. Bits [8,11): two grids. Bits [3,8): the cut. Bits [0,3): the role.
            const auto published = 0x4453503454500a01ull | (static_cast<std::uint64_t>(cut) << 3u);
            const auto actual = grid.captureSignature(Grid::Role::Attention);
            if ((actual != published) != fp8) std::exit(6);
            if ((grid.captureSignature(Grid::Role::Ingress) != (published & ~1ull)) != fp8) std::exit(7);
            std::exit(0);
        }()), ::testing::ExitedWithCode(0), "");
    }
}

TEST(Test__DiskPrefixStorageBackend, DeepSeekV4IndexerProductionPrefixRejectsCrossArithmetic)
{
    // A re-executed child runs this body again. It must open the parent's
    // archive, so the FP8 child probes the block the exact child published
    // rather than an empty archive that would miss trivially.
    const char *inherited_root = std::getenv(kIndexerArchiveRoot);
    const bool child = inherited_root != nullptr;
    const auto directory = child ? std::filesystem::path(inherited_root) : tempDir();
    const ScopedChildEnvironment root(kIndexerArchiveRoot);
    root.select(directory.c_str());
    const auto archive = archivePath(directory);
    const auto layout = makeLayout();
    const auto capacity = 4 * layout.totalBytes();
    // Reopen the archive in an independent process with the other cohort's query contract.
    for (const bool fp8 : {false, true})
    {
        ASSERT_EXIT(([&] {
            GraphConfig config;
            config.default_device = DeviceId::cuda(0);
            DeepSeekV4GraphConfigBuilder::populateFromDirectory(test::deepSeekV4MetadataFixture(), config);
            config.max_seq_len = 512;
            config.max_activation_rows = 64;
            config.max_request_count = 1;
            deepseek4::updateGraphExtension(config, [](auto &ext) {
                ext.head_mix_arithmetic = PrefillProjectionArithmetic::MInvariantDecodeOperands;
            });
            DeepSeekV4Graph graph(config);
            PrefixFingerprintMaterial material;
            static_cast<const IGraphBuilder &>(graph).appendPrefixCacheFingerprintMaterial(material);
            // Isolate this one field; the full grouped family also changes shared, HC and routed identities.
            if (fp8) deepseek4::appendIndexerArithmeticFingerprint(material.runtime,
                deepseek4::prefillIndexerArithmetic(deepseek4::CountedRoutedArithmetic::GroupedBF16));
            const auto fingerprint = buildPrefixCacheFingerprint(std::move(material), true,
                PrefixCacheMoEPolicy::PlacementFingerprint);
            const auto key = makePrefixCacheKey(fingerprint.key, 0, 0, 0, {1, 2});
            auto authority = makeArchiveAuthority();
            std::string error;
            auto disk = DiskPrefixStorageBackend::openShared(archive, capacity, kModelArtifactIdentity, authority, &error);
            if (!disk || fingerprint.bypass) std::exit(2);
            if (fp8)
            {
                if (disk->captureLookupSource(key, layout, &error).has_value() ||
                    disk->beginHydration(key, layout, &error).has_value()) std::exit(3);
            }
            else
            {
                RamPrefixStorageBackend ram(capacity);
                auto source = ram.allocate(key, layout);
                if (!source.valid() || !disk->writeBlock(source, nullptr, nullptr, &error) ||
                    !disk->captureLookupSource(key, layout, &error).has_value()) std::exit(4);
                if (!ram.release(source)) std::exit(5);
            }
            disk.reset();
            std::exit(0);
        }()), ::testing::ExitedWithCode(0), "");
    }
    if (!child)
        std::filesystem::remove_all(directory);
}
#endif

TEST(Test__DiskPrefixStorageBackend, DeepSeekV4PrefillArithmeticSharedFP8ArchiveRejectsDroppedField)
{
    const auto values = diskResolved(diskFamilies()[0].roster);
    std::vector<PrefixFingerprintField> fp8;
    appendDeepSeekV4PrefillArithmeticFingerprintFields(fp8, values[0], values[1], values[2], {},
        deepseek4::SharedArithmetic::HopperFP8K128V2);
    auto dropped = fp8;
    ASSERT_EQ(std::erase_if(dropped, [](const auto &field) {
        return field.name == "deepseek4_shared_diagnostic";
    }), 1u);
    const auto key = [](const auto &fields) {
        return makePrefixCacheKey(hashPrefixFingerprintFields("runtime", fields), 0, 0, 0, {1, 2});
    };
    const auto layout = makeLayout();
    const auto capacity = 4 * layout.totalBytes();
    const auto directory = tempDir();
    const auto authority = makeArchiveAuthority();
    std::string error;
    RamPrefixStorageBackend ram(capacity);
    auto source = ram.allocate(key(fp8), layout);
    ASSERT_TRUE(source.valid());
    ASSERT_TRUE(source.terminal_logits);
    std::memset(source.terminal_logits, 0, source.terminalLogitsBytes());
    {
        auto disk = DiskPrefixStorageBackend::openShared(
            archivePath(directory), capacity, kModelArtifactIdentity, authority, &error);
        ASSERT_NE(disk, nullptr) << error;
        ASSERT_TRUE(disk->writeBlock(source, nullptr, nullptr, &error)) << error;
    }
    ASSERT_TRUE(ram.release(source));
    {
        auto disk = DiskPrefixStorageBackend::openShared(
            archivePath(directory), capacity, kModelArtifactIdentity, authority, &error);
        ASSERT_NE(disk, nullptr) << error;
        EXPECT_TRUE(disk->captureLookupSource(key(fp8), layout, &error).has_value());
        EXPECT_FALSE(disk->captureLookupSource(key(dropped), layout, &error).has_value());
        EXPECT_FALSE(disk->beginHydration(key(dropped), layout, &error).has_value());
    }
    std::filesystem::remove_all(directory);
}

TEST(Test__DiskPrefixStorageBackend, DeepSeekV4PrefillArithmeticLegacyMissAndFamilyHits)
{
    const auto layout = makeLayout();
    // T3(a): the stored families are pairwise distinct BY CONSTRUCTION.
    for (std::size_t a = 0; a < diskFamilies().size(); ++a)
        for (std::size_t b = a + 1; b < diskFamilies().size(); ++b)
            EXPECT_NE(diskFamilyFingerprint(diskFamilies()[a]),
                diskFamilyFingerprint(diskFamilies()[b]))
                << diskFamilies()[a].name << " vs " << diskFamilies()[b].name;

    const auto legacy_material = diskM15Material(true, "", "", "");
    const auto legacy_fingerprint = hashPrefixFingerprintFields("runtime", legacy_material);
    const uint32_t legacy_word = 0x40cda8a9u;
    // S10: current vs legacy differ exactly in the three values.
    const auto current_material = diskM15Material(false,
        diskResolved(diskFamilies()[0].roster)[0], diskResolved(diskFamilies()[0].roster)[1],
        diskResolved(diskFamilies()[0].roster)[2]);
    assertOnlyArithmeticValuesDiffer(current_material, legacy_material);

    // T3(c): capacity N * layout.totalBytes() with N >= blocks + 2; a too-small
    // budget would silently evict and turn a real hit into a false miss.
    const size_t capacity = (diskFamilies().size() + 2u) * layout.totalBytes();
    const auto directory = tempDir();
    const auto archive = archivePath(directory);
    {
        auto authority = makeArchiveAuthority();
        std::string error;

        // Publish the legacy terminal block under the ONE legacy key.
        RamPrefixStorageBackend ram(capacity);
        auto source = ram.allocate(
            makePrefixCacheKey(legacy_fingerprint, 0, 0, 0, {1, 2}), layout);
        ASSERT_TRUE(source.valid());
        ASSERT_TRUE(source.terminal_logits);
        std::fill_n(static_cast<uint8_t *>(source.terminal_logits),
            source.terminalLogitsBytes(), 0xaa);
        std::memcpy(source.terminal_logits, &legacy_word, 4);
        PrefixArchiveWriteDisposition disposition;
        std::vector<PrefixCacheKey> evicted;
        {
            auto disk = DiskPrefixStorageBackend::openShared(
                archive, capacity, kModelArtifactIdentity, authority, &error);
            ASSERT_NE(disk, nullptr) << error;
            ASSERT_TRUE(disk->writeBlock(source, nullptr, &evicted, &error, &disposition)) << error;
            EXPECT_EQ(disposition, PrefixArchiveWriteDisposition::Stored);
            EXPECT_TRUE(evicted.empty());
        }
        // ALL disk handles are closed before any reopen (existing HeadMix model).
        ASSERT_TRUE(ram.release(source));

        // T3(d): BEFORE publishing family i, its key must miss while the legacy
        // key and every family < i are present (directional misses for all
        // pairs). Then publish family i with disposition Stored and NO eviction.
        for (std::size_t index = 0; index < diskFamilies().size(); ++index)
        {
            const auto &family = diskFamilies()[index];
            const auto family_key =
                makePrefixCacheKey(diskFamilyFingerprint(family), 0, 0, 0, {1, 2});
            {
                auto disk = DiskPrefixStorageBackend::openShared(
                    archive, capacity, kModelArtifactIdentity, authority, &error);
                ASSERT_NE(disk, nullptr) << error;
                SCOPED_TRACE(family.name);
                EXPECT_FALSE(disk->captureLookupSource(family_key, layout, &error).has_value());
                EXPECT_FALSE(disk->beginHydration(family_key, layout, &error).has_value());
            }
            RamPrefixStorageBackend ram2(capacity);
            auto fresh = ram2.allocate(family_key, layout);
            ASSERT_TRUE(fresh.valid());
            ASSERT_TRUE(fresh.terminal_logits);
            std::fill_n(static_cast<uint8_t *>(fresh.terminal_logits),
                fresh.terminalLogitsBytes(), 0xbb);
            std::memcpy(fresh.terminal_logits, &family.word, 4);
            PrefixArchiveWriteDisposition disposition2;
            std::vector<PrefixCacheKey> evicted2;
            {
                auto disk = DiskPrefixStorageBackend::openShared(
                    archive, capacity, kModelArtifactIdentity, authority, &error);
                ASSERT_NE(disk, nullptr) << error;
                ASSERT_TRUE(disk->writeBlock(fresh, nullptr, &evicted2, &error, &disposition2)) << error;
                EXPECT_EQ(disposition2, PrefixArchiveWriteDisposition::Stored) <<
                    family.name << " must be a fresh key, never a reuse";
                EXPECT_TRUE(evicted2.empty()) << family.name;
            }
            ASSERT_TRUE(ram2.release(fresh));
        }
        // S9: the legacy block is still there under its OWN key with its legacy
        // word, even after every family block was appended (no purge).
        {
            auto disk = DiskPrefixStorageBackend::openShared(
                archive, capacity, kModelArtifactIdentity, authority, &error);
            ASSERT_NE(disk, nullptr) << error;
            auto legacy_ticket = disk->captureLookupSource(
                makePrefixCacheKey(legacy_fingerprint, 0, 0, 0, {1, 2}), layout, &error);
            ASSERT_TRUE(legacy_ticket.has_value()) << error;
            ASSERT_TRUE(disk->selectHydrationSections(*legacy_ticket,
                PrefixPayloadReadSet::WholeArchive, &error)) << error;
            RamPrefixStorageBackend raml(256u);
            PrefixBlockHandle restored;
            ASSERT_TRUE(disk->hydrateSelected(*legacy_ticket, raml, &restored, &error)) << error;
            ASSERT_TRUE(restored.valid());
            ASSERT_TRUE(restored.terminal_logits_storage);
            uint32_t word = 0;
            std::memcpy(&word, restored.terminal_logits_storage->data(), 4);
            EXPECT_EQ(word, legacy_word) << "legacy archive preserved under its own key";
        }

        // Fresh-archive B-only directional check (S11): from scratch, only the
        // hosted family is published and the resident key must miss.
        {
            const auto dir_b = tempDir();
            const auto archive_b = archivePath(dir_b);
            const auto &family_b = diskFamilies()[1];
            const auto values = diskResolved(family_b.roster);
            const uint64_t b_fingerprint = hashPrefixFingerprintFields("runtime",
                diskM15Material(false, values[0], values[1], values[2]));
            const size_t capacity_b = (2u + 2u) * layout.totalBytes();
            RamPrefixStorageBackend ramb(capacity_b);
            auto block_b = ramb.allocate(
                makePrefixCacheKey(b_fingerprint, 0, 0, 0, {1, 2}), layout);
            ASSERT_TRUE(block_b.valid());
            ASSERT_TRUE(block_b.terminal_logits);
            std::fill_n(static_cast<uint8_t *>(block_b.terminal_logits),
                block_b.terminalLogitsBytes(), 0xcc);
            std::memcpy(block_b.terminal_logits, &family_b.word, 4);
            PrefixArchiveWriteDisposition db;
            std::vector<PrefixCacheKey> evicted_b;
            {
                auto disk_b = DiskPrefixStorageBackend::openShared(
                    archive_b, capacity_b, kModelArtifactIdentity, authority, &error);
                ASSERT_NE(disk_b, nullptr) << error;
                ASSERT_TRUE(disk_b->writeBlock(block_b, nullptr, &evicted_b, &error, &db)) << error;
                EXPECT_EQ(db, PrefixArchiveWriteDisposition::Stored);
                EXPECT_TRUE(evicted_b.empty());
            }
            ASSERT_TRUE(ramb.release(block_b));
            {
                auto disk_b = DiskPrefixStorageBackend::openShared(
                    archive_b, capacity_b, kModelArtifactIdentity, authority, &error);
                ASSERT_NE(disk_b, nullptr) << error;
                EXPECT_FALSE(disk_b->captureLookupSource(
                    makePrefixCacheKey(diskFamilyFingerprint(diskFamilies()[0]), 0, 0, 0, {1, 2}),
                    layout, &error).has_value());
            }
            std::filesystem::remove_all(dir_b);
        }

        // Final reopen: EVERY family key restores ITS OWN word byte-exact.
        {
            auto disk = DiskPrefixStorageBackend::openShared(
                archive, capacity, kModelArtifactIdentity, authority, &error);
            ASSERT_NE(disk, nullptr) << error;
            for (std::size_t index = 0; index < diskFamilies().size(); ++index)
            {
                const auto &family = diskFamilies()[index];
                SCOPED_TRACE(family.name);
                const auto family_key =
                    makePrefixCacheKey(diskFamilyFingerprint(family), 0, 0, 0, {1, 2});
                auto ticket = disk->captureLookupSource(family_key, layout, &error);
                ASSERT_TRUE(ticket.has_value()) << error;
                ASSERT_TRUE(disk->selectHydrationSections(*ticket,
                    PrefixPayloadReadSet::WholeArchive, &error)) << error;
                RamPrefixStorageBackend ram3(256u);
                PrefixBlockHandle restored;
                ASSERT_TRUE(disk->hydrateSelected(*ticket, ram3, &restored, &error)) << error;
                ASSERT_TRUE(restored.valid());
                ASSERT_TRUE(restored.terminal_logits_storage);
                uint32_t word = 0;
                std::memcpy(&word, restored.terminal_logits_storage->data(), 4);
                EXPECT_EQ(word, family.word) << "own word, byte-exact";
                EXPECT_TRUE(std::all_of(restored.terminal_logits_storage->begin() + 4,
                    restored.terminal_logits_storage->end(),
                    [](uint8_t byte) { return byte == 0xbb; }));
            }
        }
    }
    std::filesystem::remove_all(directory);
}
