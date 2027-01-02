/**
 * @file Test__HostMemoryCapacity.cpp
 * @brief Unit proofs for canonical host/NUMA admission-memory accounting.
 *
 * These tests model the production parity layout directly: a large immutable
 * tmpfs model remains on the anonymous LRU, while cold source-GGUF filesystem
 * cache is reported independently on the file LRU and is reclaimable. The
 * suite is pure and device-free so the accounting contract remains part of the
 * fast unit gate.
 */

#include <gtest/gtest.h>

#include "backends/HostMemoryCapacity.h"
#include "backends/HardwareInventory.h"
#include "backends/PCIDeviceLocality.h"
#include "utils/NUMATopology.h"

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace llaminar2::test
{
    namespace
    {
        constexpr std::size_t kKiB = 1024;
    }

    /** @test The limit of a control group counts use that cannot be reclaimed, in both versions of the files. */
    TEST(HostMemoryCapacity, MemoryGroupLimitIgnoresReclaimableFileCache)
    {
        constexpr auto v1 = "cache 500\ninactive_file 1\nactive_file 1\ntotal_cache 600\ntotal_shmem 200\ntotal_inactive_file 300\ntotal_active_file 100\n";
        using Group = MemoryGroupAvailability;
        const auto left = [](std::size_t bytes) { return Group{.limit = Group::Limit::Bytes, .bytes = bytes}; };
        EXPECT_EQ(parseMemoryGroupAvailability("1000\n", "900\n", v1), left(500));
        EXPECT_EQ(parseMemoryGroupAvailability("1000\n", "900\n", "anon 500\ninactive_file 250\nactive_file 50\n"), left(400));
        EXPECT_EQ(parseMemoryGroupAvailability("1000\n", "1400\n", "inactive_file 100\nactive_file 0\n"), left(0));
        EXPECT_EQ(parseMemoryGroupAvailability("max\n", "900\n", v1).limit, Group::Limit::None);
        EXPECT_EQ(parseMemoryGroupAvailability("9223372036854771712\n", "900\n", v1).limit, Group::Limit::None) << "version 1 without a limit";
        EXPECT_EQ(parseMemoryGroupAvailability("", "", "").limit, Group::Limit::Unreadable);
        EXPECT_EQ(parseMemoryGroupAvailability("1000\n", "", v1).limit, Group::Limit::Unreadable);
    }

    /** @test Ranks hold more than they plan, so a plan that just fits would be killed while it loads. */
    TEST(HostMemoryCapacity, MemoryGroupCheckKeepsRoomForWhatNoPlanContains)
    {
        using Group = MemoryGroupAvailability;
        constexpr std::size_t planned = std::size_t{320} << 30;
        const auto refusal = [&](Group::Limit limit, std::size_t bytes) { return Group{.limit = limit, .bytes = bytes}.refusal(planned, 2); };
        EXPECT_EQ(refusal(Group::Limit::Bytes, planned + 2 * kUnplannedHostBytesPerRank), "");
        EXPECT_NE(refusal(Group::Limit::Bytes, planned + 2 * kUnplannedHostBytesPerRank - 1).find("still allows"), std::string::npos);
        EXPECT_NE(refusal(Group::Limit::Bytes, planned - 1).find("takes all 2 ranks of the host for members of this one group"), std::string::npos);
        EXPECT_EQ(refusal(Group::Limit::None, 0), "");
        EXPECT_EQ(refusal(Group::Limit::Unreadable, 0), "");
    }

    namespace
    {
        /** @brief A mounted control-group tree in a temporary directory. */
        class MemoryGroupTree
        {
        public:
            using Group = MemoryGroupAvailability;
            MemoryGroupTree()
            {
                static int count = 0;
                mount_ = std::filesystem::temp_directory_path() / ("llaminar-cgroup-" + std::to_string(::getpid()) + "-" + std::to_string(count++));
                std::filesystem::create_directories(mount_);
            }
            ~MemoryGroupTree() { std::filesystem::remove_all(mount_); }
            /** @brief Write the counters of a version 2 group; its path is relative to the mount. */
            void v2(const std::string &path, const std::string &limit, int used) const
            {
                write(path, {{"memory.max", limit}, {"memory.current", std::to_string(used)}, {"memory.stat", "inactive_file 0\nactive_file 10\n"}});
            }
            /** @brief Write those of a version 1 group below the directory of the memory controller. */
            void v1(const std::string &path, const std::string &limit, int used) const
            {
                write("memory/" + path, {{"memory.limit_in_bytes", limit}, {"memory.usage_in_bytes", std::to_string(used)},
                                         {"memory.stat", "total_inactive_file 10\ntotal_active_file 0\n"}});
            }
            /** @brief Create a group whose counters cannot be read. */
            void bare(const std::string &path) const { std::filesystem::create_directories(mount_ / path); }
            Group observe(const std::string &groups) const { return observeMemoryGroupAvailability(mount_, groups); }
            static Group left(std::size_t bytes) { return {.limit = Group::Limit::Bytes, .bytes = bytes}; }

        private:
            void write(const std::string &path, const std::vector<std::pair<const char *, std::string>> &files) const
            {
                bare(path);
                for (const auto &[name, text] : files) std::ofstream(mount_ / path / name) << text << "\n";
            }
            std::filesystem::path mount_;
        };
        constexpr auto kNoLimitV1 = "9223372036854771712";
        constexpr auto kV1Lines = "12:devices:/slurm/job_1\n7:cpuset,memory:/slurm/job_1/step_0\n1:name=systemd:/other\n0::/\n";
    } // namespace

    /** @test Without a namespace the limit of a process lies below the mount root, in both versions. */
    TEST(HostMemoryGroup, LimitOfTheProcessOwnGroup)
    {
        MemoryGroupTree two;
        two.v2("system.slice", "max", 900);
        two.v2("system.slice/job.scope", "1000", 410); // The root of a host has no counters.
        EXPECT_EQ(two.observe("0::/system.slice/job.scope\n"), two.left(600));
        MemoryGroupTree one;
        one.v1("", kNoLimitV1, 5000);
        one.v1("slurm/job_1", kNoLimitV1, 700);
        one.v1("slurm/job_1/step_0", "1000", 310);
        EXPECT_EQ(one.observe(kV1Lines), one.left(700));
    }

    /** @test A limit holds for every group below it, so the smallest one on the way to the root counts. */
    TEST(HostMemoryGroup, LimitOfAParentOnly)
    {
        MemoryGroupTree two;
        two.v2("user.slice", "800", 110);
        two.v2("user.slice/run.scope", "max", 50);
        two.v2("other", "20", 10); // Not on the way.
        EXPECT_EQ(two.observe("0::/user.slice/run.scope\n"), two.left(700));
        two.v2("user.slice/run.scope", "5000", 50);
        EXPECT_EQ(two.observe("0::/user.slice/run.scope\n"), two.left(700)) << "the larger limit of the group itself decided";
        MemoryGroupTree one;
        one.v1("slurm/job_1", "900", 410);
        one.v1("slurm/job_1/step_0", kNoLimitV1, 50);
        EXPECT_EQ(one.observe(kV1Lines), one.left(500));
    }

    /** @test A container sees the path of its group on the host, and its mount root is that group. A path outside the namespace is no better. */
    TEST(HostMemoryGroup, PathThatTheMountDoesNotContain)
    {
        MemoryGroupTree two;
        two.v2("", "1000", 210);
        for (const char *groups : {"0::/kubepods.slice/pod.slice/container.scope\n", "0::/../other.scope\n", "0::/\n", ""}) EXPECT_EQ(two.observe(groups), two.left(800)) << groups;
        MemoryGroupTree one;
        one.v1("", "1000", 310);
        for (const char *groups : {"7:memory:/kubepods.slice/container.scope\n0::/\n", ""}) EXPECT_EQ(one.observe(groups), one.left(700)) << groups;
    }

    /** @test No limit on the way differs from counters that nobody can read. */
    TEST(HostMemoryGroup, NoLimitAndUnreadableCounters)
    {
        using Limit = MemoryGroupAvailability::Limit;
        MemoryGroupTree two;
        two.v2("a", "max", 1);
        two.v2("a/b", "max", 1);
        EXPECT_EQ(two.observe("0::/a/b\n").limit, Limit::None);
        two.bare("a/b/c");
        EXPECT_EQ(two.observe("0::/a/b/c\n").limit, Limit::None) << "the groups above can be read";
        two.v2("a", "1000", 110);
        EXPECT_EQ(two.observe("0::/a/b/c\n"), two.left(900));
        MemoryGroupTree one;
        one.v1("", kNoLimitV1, 1);
        one.v1("slurm/job_1/step_0", kNoLimitV1, 1);
        EXPECT_EQ(one.observe(kV1Lines).limit, Limit::None);
        MemoryGroupTree none;
        none.bare("a");
        for (const char *groups : {"0::/a\n", "7:memory:/a\n", "", "no line of this file"}) EXPECT_EQ(none.observe(groups).limit, Limit::Unreadable) << groups;
    }

    TEST(Test__HostMemoryCapacity, ParsesNumaGrammarWithoutDoubleChargingTmpfs)
    {
        const auto observation = parseLinuxHostMemoryInfo(
            "Node 0 MemTotal:       100000 kB\n"
            "Node 0 MemFree:         10000 kB\n"
            "Node 0 Inactive(file):  50000 kB\n"
            "Node 0 Shmem:           20000 kB\n");

        ASSERT_TRUE(observation.valid());
        EXPECT_EQ(observation.total_bytes, 100000 * kKiB);
        EXPECT_EQ(observation.free_bytes, 10000 * kKiB);
        EXPECT_EQ(observation.inactive_file_bytes, 50000 * kKiB);
        EXPECT_EQ(observation.shared_memory_bytes, 20000 * kKiB);
        EXPECT_EQ(observation.admission_available_bytes, 60000 * kKiB);
    }

    TEST(Test__HostMemoryCapacity, SharedMemoryDoesNotOverlapTheFileLru)
    {
        const auto observation = parseLinuxHostMemoryInfo(
            "Node 1 MemTotal:       100000 kB\n"
            "Node 1 MemFree:         12000 kB\n"
            "Node 1 Inactive(file):   4000 kB\n"
            "Node 1 Shmem:           30000 kB\n");

        EXPECT_EQ(observation.admission_available_bytes, 16000 * kKiB);
    }

    /**
     * Regression (self-hosted 64 GiB CI runner): repeated test launches read
     * the same container binaries/libraries and promote tens of GiB of clean
     * filesystem cache from Inactive(file) onto Active(file). Excluding 100%
     * of Active(file) collapsed admission below 9.17 GB when ~57 GiB was
     * reclaimable. Admit half of clean Active(file) while keeping Shmem/tmpfs
     * and Dirty/Writeback excluded.
     */
    TEST(Test__HostMemoryCapacity, AdmitsHalfOfCleanActiveFileCacheOnNumaNode)
    {
        const auto observation = parseLinuxHostMemoryInfo(
            "Node 0 MemTotal:       65534816 kB\n"
            "Node 0 MemFree:         4854732 kB\n"
            "Node 0 Active(file):   46000000 kB\n"
            "Node 0 Inactive(file):  4000000 kB\n"
            "Node 0 Active(anon):    1656996 kB\n"
            "Node 0 Dirty:                 0 kB\n"
            "Node 0 Writeback:             0 kB\n"
            "Node 0 Shmem:            191444 kB\n");

        ASSERT_TRUE(observation.valid());
        EXPECT_EQ(observation.active_file_bytes, 46000000ull * kKiB);
        EXPECT_EQ(
            observation.admission_available_bytes,
            (4854732ull + 4000000ull + 23000000ull) * kKiB);
    }

    TEST(Test__HostMemoryCapacity, ExcludesDirtyAndWritebackFromActiveFileCredit)
    {
        const auto observation = parseLinuxHostMemoryInfo(
            "Node 0 MemTotal:       100000 kB\n"
            "Node 0 MemFree:         10000 kB\n"
            "Node 0 Inactive(file):   5000 kB\n"
            "Node 0 Active(file):    40000 kB\n"
            "Node 0 Dirty:           30000 kB\n"
            "Node 0 Writeback:        2000 kB\n");

        // Clean Active(file) = 40000 - 32000 = 8000 kB; half = 4000 kB.
        EXPECT_EQ(observation.admission_available_bytes, 19000 * kKiB);

        const auto all_dirty = parseLinuxHostMemoryInfo(
            "Node 0 MemTotal:       100000 kB\n"
            "Node 0 MemFree:         10000 kB\n"
            "Node 0 Inactive(file):   5000 kB\n"
            "Node 0 Active(file):    20000 kB\n"
            "Node 0 Dirty:           25000 kB\n");
        EXPECT_EQ(all_dirty.admission_available_bytes, 15000 * kKiB);
    }

    namespace
    {
        /// Recorded on a host with two nodes after other large models were read (Linux 4.18).
        constexpr std::string_view kNode0 =
            "Node 0 MemTotal:       263385692 kB\n"
            "Node 0 MemFree:        60782976 kB\n"
            "Node 0 Active(file):   102697420 kB\n"
            "Node 0 Inactive(file): 44545188 kB\n"
            "Node 0 Dirty:                88 kB\n"
            "Node 0 Writeback:             0 kB\n"
            "Node 0 Mapped:           635464 kB\n"
            "Node 0 Shmem:            657776 kB\n";
        constexpr std::string_view kNode1 =
            "Node 1 MemTotal:       264176056 kB\n"
            "Node 1 MemFree:        32368772 kB\n"
            "Node 1 Active(file):   111744604 kB\n"
            "Node 1 Inactive(file): 45274728 kB\n"
            "Node 1 Dirty:              1008 kB\n"
            "Node 1 Writeback:             0 kB\n"
            "Node 1 Mapped:          1447584 kB\n"
            "Node 1 Shmem:           1878072 kB\n";
        constexpr std::string_view kZones =
            "Node 0, zone      DMA\n  per-node stats\n      nr_inactive_file 11136297\n"
            "Node 0, zone    DMA32\n  pages free     280343\n        min      52\n        low      352\n        high     652\n        managed  310198\n"
            "        protection: (0, 0, 255985, 255985, 255985)\n"
            "Node 0, zone   Normal\n  pages free     14912695\n        min      11412\n        low      76944\n        high     142476\n        managed  65532385\n"
            "  pagesets\n    cpu: 0\n              count: 117\n              high:  378\n              batch: 63\n"
            "Node 0, zone  Movable\n  pages free     0\n        min      0\n        low      0\n        high     0\n"
            "Node 1, zone      DMA\n  pages free     0\n        min      0\n        low      0\n        high     0\n"
            "Node 1, zone   Normal\n  pages free     11800724\n        min      11501\n        low      77542\n        high     143583\n        managed  66044014\n";
        constexpr std::size_t kReserve0 = (352 + 255985 + 76944) * 4 * kKiB, kReserve1 = std::size_t{77542} * 4 * kKiB;
    } // namespace

    TEST(Test__HostMemoryCapacity, ReadsWhatANodeKeepsForItself)
    {
        EXPECT_EQ(parseNodeReserveBytes(kZones, 0, 4096), kReserve0);
        EXPECT_EQ(parseNodeReserveBytes(kZones, 1, 4096), kReserve1);
        EXPECT_EQ(parseNodeReserveBytes(kZones, 2, 4096), std::nullopt);
        EXPECT_EQ(parseNodeReserveBytes("", 0, 4096), std::nullopt);
        EXPECT_EQ(parseNodeReserveBytes("Node 0, zone Normal\n        low\n", 0, 4096), std::nullopt);
        // The protected pages of a lower zone count once, and only as far as they are free.
        const auto lower = [](const char *free, const char *protection) {
            return parseNodeReserveBytes(std::string("Node 0, zone DMA32\n  pages free     ") + free + "\n        low      352\n        protection: " + protection + "\n", 0, 4096).value() / 4096;
        };
        EXPECT_EQ(lower("280343", "(0, 0, 255985, 255985, 255985)"), 352u + 255985u);
        EXPECT_EQ(lower("2816", "(0, 1172, 257158, 257158, 257158)"), 2816u);
        EXPECT_EQ(lower("100", "(0, 0, 257158)"), 352u);
        EXPECT_EQ(lower("280343", "(0, 0, 0)"), 352u);
    }

    /**
     * Regression: the complete DeepSeek-V4.1 model was refused after other models had been read, although their cache was clean.
     * The kernel reclaims it for a bound allocation, so all of it counts but the mapped pages, the low watermark and the protected pages of lower zones.
     */
    TEST(Test__HostMemoryCapacity, AdmitsCleanActiveFileCacheDownToTheReserve)
    {
        const auto before = parseLinuxHostMemoryInfo(kNode0).admission_available_bytes + parseLinuxHostMemoryInfo(kNode1).admission_available_bytes;
        const auto first = parseLinuxHostMemoryInfo(kNode0, kReserve0).admission_available_bytes, second = parseLinuxHostMemoryInfo(kNode1, kReserve1).admission_available_bytes;
        EXPECT_EQ(first, (60782976ull + 44545188ull + 102697420ull - 88ull - 635464ull) * kKiB - kReserve0);
        EXPECT_EQ(second, (32368772ull + 45274728ull + 111744604ull - 1008ull - 1447584ull) * kKiB - kReserve1);
        // What the two ranks of a refused start planned. Its log has only the sums of the nodes (189 and 158 GB); the files above are of a later
        // moment on the same host, which would have been refused as well.
        constexpr std::size_t kPlanned = 281537800032ull + 65698460928ull;
        EXPECT_LT(before, kPlanned);
        EXPECT_GT(first + second, kPlanned);
    }

    TEST(Test__HostMemoryCapacity, ActiveFileCreditKeepsHalfWithoutEvidenceAndBesideMappedFiles)
    {
        const auto available = [](std::string_view more, std::optional<std::size_t> low) {
            return parseLinuxHostMemoryInfo("Node 0 MemTotal: 100000 kB\nNode 0 MemFree: 10000 kB\nNode 0 Inactive(file): 5000 kB\nNode 0 Active(file): 40000 kB\n" + std::string(more), low)
                       .admission_available_bytes / kKiB;
        };
        const std::string mapped = "Node 0 Mapped: 4000 kB\n", many = "Node 0 Mapped: 39000 kB\n", dirty = "Node 0 Dirty: 30000 kB\n";
        EXPECT_EQ(available(mapped, std::nullopt), 35000u) << "no /proc/zoneinfo";
        EXPECT_EQ(available("", 1000 * kKiB), 35000u) << "no Mapped field";
        EXPECT_EQ(available(mapped, 1000 * kKiB), 50000u);
        EXPECT_EQ(available(many, 1000 * kKiB), 35000u) << "never less than without the reserve";
        EXPECT_EQ(available(mapped + dirty, 1000 * kKiB), 20000u) << "dirty pages are not clean";
        EXPECT_EQ(available(mapped + dirty, 90000 * kKiB), 20000u);
        EXPECT_EQ(available(mapped, 1u << 30), 35000u);
    }

    TEST(Test__HostMemoryCapacity, CapsActiveFileCreditAtKernelMemAvailable)
    {
        const auto observation = parseLinuxHostMemoryInfo(
            "MemTotal:       100000 kB\n"
            "MemFree:         10000 kB\n"
            "MemAvailable:    25000 kB\n"
            "Inactive(file):  10000 kB\n"
            "Active(file):    40000 kB\n");

        // Uncapped would be 10000 + 10000 + 20000 = 40000 kB; MemAvailable caps at 25000 kB.
        EXPECT_EQ(observation.admission_available_bytes, 25000 * kKiB);
    }

    TEST(Test__HostMemoryCapacity, CapsReclaimableEstimateAtPhysicalTotal)
    {
        const auto observation = parseLinuxHostMemoryInfo(
            "MemTotal:       100000 kB\n"
            "MemFree:         80000 kB\n"
            "Inactive(file):  50000 kB\n"
            "Active(file):    40000 kB\n"
            "Shmem:               0 kB\n");

        EXPECT_EQ(observation.admission_available_bytes, 100000 * kKiB);
    }

    TEST(Test__HostMemoryCapacity, UsesKernelAvailableWhenLruDetailIsAbsent)
    {
        const auto observation = parseLinuxHostMemoryInfo(
            "MemTotal:       100000 kB\n"
            "MemFree:         10000 kB\n"
            "MemAvailable:    70000 kB\n");

        EXPECT_EQ(observation.kernel_available_bytes, 70000 * kKiB);
        EXPECT_EQ(observation.admission_available_bytes, 70000 * kKiB);
    }

    TEST(Test__HostMemoryCapacity, MissingPhysicalTotalCannotAuthorizeMemory)
    {
        const auto observation = parseLinuxHostMemoryInfo(
            "MemFree:         10000 kB\n"
            "Inactive(file):  50000 kB\n");

        EXPECT_FALSE(observation.valid());
        EXPECT_EQ(observation.admission_available_bytes, 0u);
    }

    TEST(Test__HostMemoryCapacity, LiveSystemObservationIsBounded)
    {
        const auto observation = observeSystemMemoryCapacity();
        ASSERT_TRUE(observation.valid());
        EXPECT_GT(observation.admission_available_bytes, 0u);
        EXPECT_LE(
            observation.admission_available_bytes,
            observation.total_bytes);
    }
    /**
     * @brief A host without NUMA memory topology is one memory domain.
     *
     * Regression: on Docker Desktop's linuxkit kernel (no node sysfs, libnuma
     * unavailable) every socket kept zero memory and `llaminar2 plan` failed
     * with "Physical memory BOM requires a valid resource" before reading the
     * model. The single package now receives the system observation; ambiguous
     * multi-package or partial topologies fail with a precise diagnostic.
     */
    TEST(HostMemoryCapacity, NonNUMAHostAttributesSystemMemoryToItsSinglePackage)
    {
        HostMemoryCapacityObservation system;
        system.total_bytes = 32ull << 30;
        system.free_bytes = 30ull << 30;
        system.admission_available_bytes = 29ull << 30;

        std::vector<CPUSocketInfo> single(1);
        single[0].socket_id = 0;
        single[0].numa_node = 0;
        assignNonNUMAHostMemory(single, system);
        EXPECT_EQ(single[0].memory_bytes, system.total_bytes);
        EXPECT_EQ(single[0].available_memory_bytes, system.admission_available_bytes);

        // NUMA-observed sockets are never replaced.
        std::vector<CPUSocketInfo> numa(2);
        numa[0].memory_bytes = numa[1].memory_bytes = 64ull << 30;
        numa[0].available_memory_bytes = numa[1].available_memory_bytes = 60ull << 30;
        assignNonNUMAHostMemory(numa, system);
        EXPECT_EQ(numa[0].memory_bytes, 64ull << 30);
        EXPECT_EQ(numa[1].available_memory_bytes, 60ull << 30);

        std::vector<CPUSocketInfo> ambiguous(2);
        EXPECT_THROW(assignNonNUMAHostMemory(ambiguous, system), std::runtime_error);
        std::vector<CPUSocketInfo> partial(2);
        partial[0].memory_bytes = 1;
        EXPECT_THROW(assignNonNUMAHostMemory(partial, system), std::runtime_error);
        std::vector<CPUSocketInfo> unobservable(1);
        EXPECT_THROW(assignNonNUMAHostMemory(unobservable, HostMemoryCapacityObservation{}), std::runtime_error);
    }
    /**
     * Regression (DGX Spark/GB10): an integrated GPU's driver free figure
     * tracks MemFree and omitted 39 GiB of reclaimable page cache, so a model
     * that fit the shared pool was rejected ("only 78.1 GB available") until
     * the cache was dropped by hand. The accelerator member of a shared pool
     * must admit the same canonical host observation as the CPU member,
     * bounded by its own addressable total, and must never invent capacity
     * for an unobservable pool.
     */
    TEST(HostMemoryCapacity, IntegratedAcceleratorAdmitsItsReclaimableHostPool)
    {
        // The Spark observation: 121 GiB total, 78 GiB MemFree, 39 GiB cold cache.
        const auto pool = parseLinuxHostMemoryInfo(
            "MemTotal:       127535104 kB\n"
            "MemFree:         81788928 kB\n"
            "MemAvailable:   121905332 kB\n"
            "Inactive(file):  38797312 kB\n"
            "Shmem:              80324 kB\n");
        ASSERT_TRUE(pool.valid());
        const std::size_t driver_total = 125000000000ull;
        const auto available = integratedAcceleratorPoolAvailableBytes(pool, driver_total);
        EXPECT_EQ(available, (81788928ull + 38797312ull) * kKiB);
        EXPECT_GT(available, pool.free_bytes) << "reclaimable cache must be admitted";

        // The accelerator can never address more than its own total.
        EXPECT_EQ(integratedAcceleratorPoolAvailableBytes(pool, 64ull << 30), 64ull << 30);

        EXPECT_THROW((void)integratedAcceleratorPoolAvailableBytes(HostMemoryCapacityObservation{}, driver_total),
                     std::runtime_error);
        EXPECT_THROW((void)integratedAcceleratorPoolAvailableBytes(pool, 0u), std::runtime_error);
    }

    /** Dedicated devices keep their driver figure; pooled ones adopt the pool. */
    TEST(HostMemoryCapacity, OnlyRankHostPoolDevicesAdoptThePoolObservation)
    {
        ComputeDevice dedicated{};
        dedicated.total_memory_bytes = 24ull << 30;
        dedicated.free_memory_bytes = 3ull << 30;
        dedicated.numa_node = -1;
        dedicated.memory_backing = PhysicalMemoryBacking::Dedicated;
        adoptIntegratedAcceleratorPoolCapacity(dedicated);
        EXPECT_EQ(dedicated.free_memory_bytes, 3ull << 30);

        const int valid_pool_node = NUMATopology::observedNodeCount() > 1 ? 0 : -1;
        ComputeDevice pooled = dedicated;
        pooled.memory_backing = PhysicalMemoryBacking::RankHostPool;
        pooled.numa_node = valid_pool_node;
        pooled.total_memory_bytes = std::size_t{1} << 50; // bound by the live pool, not the device
        pooled.free_memory_bytes = 1u;
        adoptIntegratedAcceleratorPoolCapacity(pooled);
        const auto live = observeIntegratedAcceleratorPool(valid_pool_node);
        ASSERT_TRUE(live.valid());
        // A live observation moves between samples; it must be the pool's
        // order of magnitude, never the 1-byte driver figure.
        EXPECT_GT(pooled.free_memory_bytes, 1u);
        EXPECT_LE(pooled.free_memory_bytes, live.total_bytes);

        if (NUMATopology::observedNodeCount() > 1)
        {
            ComputeDevice nodeless = dedicated;
            nodeless.memory_backing = PhysicalMemoryBacking::RankHostPool;
            nodeless.numa_node = -1;
            EXPECT_THROW(adoptIntegratedAcceleratorPoolCapacity(nodeless), std::runtime_error);
        }
    }
    /**
     * @brief The allowed-memory-node parser keeps three distinct outcomes.
     *
     * Regression for the M4 production defect: a placement on a memory node
     * outside the process allowed set (for example a cpuset) died late in
     * MmapRegion/TensorFactory with a misleading Docker/seccomp hint. The
     * parser below and the decision function lock the three outcomes
     * (parsed set, parsed EMPTY set, unknown) and the rejection text.
     */
    TEST(AllowedMemoryNodes, ParsesSingleAllowedNodeFromStatusText)
    {
        const auto observation = parseProcessAllowedMemoryNodes(
            "Name:\tllaminar2\n"
            "Mems_allowed:\t1\n"
            "Mems_allowed_list:\t0\n");
        ASSERT_EQ(observation.outcome, AllowedMemoryNodesOutcome::Parsed);
        EXPECT_EQ(observation.nodes, std::vector<int>({0}));
    }

    TEST(AllowedMemoryNodes, ParsesRangedList)
    {
        const auto observation = parseProcessAllowedMemoryNodes(
            "Mems_allowed_list:\t0-1\n");
        ASSERT_EQ(observation.outcome, AllowedMemoryNodesOutcome::Parsed);
        EXPECT_EQ(observation.nodes, std::vector<int>({0, 1}));
    }

    TEST(AllowedMemoryNodes, ParsesSparseAndRangedListWithoutDuplicates)
    {
        const auto observation = parseProcessAllowedMemoryNodes(
            "Mems_allowed_list:\t0,2-3,0\n");
        ASSERT_EQ(observation.outcome, AllowedMemoryNodesOutcome::Parsed);
        EXPECT_EQ(observation.nodes, std::vector<int>({0, 2, 3}));
    }

    TEST(AllowedMemoryNodes, ParsedEmptySetIsDistinctFromUnknown)
    {
        const auto empty = parseProcessAllowedMemoryNodes(
            "Mems_allowed_list:\t\n");
        ASSERT_EQ(empty.outcome, AllowedMemoryNodesOutcome::Empty);
        EXPECT_TRUE(empty.nodes.empty());
        const auto unknown = parseProcessAllowedMemoryNodes(
            "Name:\tllaminar2\n");
        ASSERT_EQ(unknown.outcome, AllowedMemoryNodesOutcome::Unknown);
    }

    TEST(AllowedMemoryNodes, MalformedListIsUnknown)
    {
        for (const char *text : {
                 "Mems_allowed_list:\t0-1,x\n",
                 "Mems_allowed_list:\t2-1\n",
                 "Mems_allowed_list:\t0-\n",
                 "Mems_allowed_list:\t-1\n"})
        {
            const auto observation = parseProcessAllowedMemoryNodes(text);
            ASSERT_EQ(observation.outcome, AllowedMemoryNodesOutcome::Unknown)
                << text;
        }
    }

    TEST(AllowedMemoryNodes, MissingFieldIsUnknown)
    {
        const auto observation = parseProcessAllowedMemoryNodes(
            "Name:\tllaminar2\nState:\tR (running)\n"
            "Cpus_allowed_list:\t0-31\n");
        ASSERT_EQ(observation.outcome, AllowedMemoryNodesOutcome::Unknown);
    }

    TEST(AllowedMemoryNodes, CompleteProcStatusTextParsesTheRestriction)
    {
        const auto observation = parseProcessAllowedMemoryNodes(
            "Name:\tllaminar2\n"
            "Umask:\t0022\n"
            "State:\tS (sleeping)\n"
            "Tgid:\t123\n"
            "Pid:\t123\n"
            "Cpus_allowed:\tffff\n"
            "Cpus_allowed_list:\t0-15\n"
            "Mems_allowed:\t1\n"
            "Mems_allowed_list:\t0\n");
        ASSERT_EQ(observation.outcome, AllowedMemoryNodesOutcome::Parsed);
        EXPECT_EQ(observation.nodes, std::vector<int>({0}));
    }

    TEST(AllowedMemoryNodes, ObserveMissingFileIsUnknownAndAuthoredFileIsParsed)
    {
        EXPECT_EQ(
            observeProcessAllowedMemoryNodes("/nonexistent/llaminar-mems-status")
                .outcome,
            AllowedMemoryNodesOutcome::Unknown);
        const auto path = std::filesystem::temp_directory_path() /
            ("llaminar-test-mems-" + std::to_string(::getpid()) + ".status");
        {
            std::ofstream out(path);
            out << "Mems_allowed_list:\t0,2-3\n";
        }
        const auto observation = observeProcessAllowedMemoryNodes(path.string());
        std::filesystem::remove(path);
        ASSERT_EQ(observation.outcome, AllowedMemoryNodesOutcome::Parsed);
        EXPECT_EQ(observation.nodes, std::vector<int>({0, 2, 3}));
    }

    TEST(AllowedMemoryNodes, AllowedEndpointIsAdmitted)
    {
        AllowedMemoryNodesObservation allowed;
        allowed.outcome = AllowedMemoryNodesOutcome::Parsed;
        allowed.nodes = {0, 1};
        EXPECT_TRUE(isProcessMemoryNodeAllowed(allowed, 1));
        EXPECT_TRUE(memoryNodeRestrictionReason(allowed, 1).empty());
    }

    TEST(AllowedMemoryNodes, DisallowedEndpointIsRejectedWithPreciseReason)
    {
        AllowedMemoryNodesObservation allowed;
        allowed.outcome = AllowedMemoryNodesOutcome::Parsed;
        allowed.nodes = {0};
        EXPECT_FALSE(isProcessMemoryNodeAllowed(allowed, 1));
        const std::string reason = memoryNodeRestrictionReason(allowed, 1);
        EXPECT_NE(reason.find("memory node 1"), std::string::npos);
        EXPECT_NE(reason.find("memory node(s) 0"), std::string::npos);
        EXPECT_NE(reason.find("cpuset"), std::string::npos);
        // The restriction reason must never blame Docker or seccomp.
        EXPECT_EQ(reason.find("Docker"), std::string::npos);
        EXPECT_EQ(reason.find("seccomp"), std::string::npos);
    }

    TEST(AllowedMemoryNodes, VisibleDisallowedNodeDoesNotRejectAllowedTopology)
    {
        AllowedMemoryNodesObservation allowed;
        allowed.outcome = AllowedMemoryNodesOutcome::Parsed;
        allowed.nodes = {0};
        EXPECT_TRUE(isProcessMemoryNodeAllowed(allowed, 0));
        EXPECT_TRUE(memoryNodeRestrictionReason(allowed, 0).empty());
    }

    TEST(AllowedMemoryNodes, EmptySetDisallowsEveryNUMABoundEndpoint)
    {
        AllowedMemoryNodesObservation allowed;
        allowed.outcome = AllowedMemoryNodesOutcome::Empty;
        EXPECT_FALSE(isProcessMemoryNodeAllowed(allowed, 0));
        EXPECT_FALSE(isProcessMemoryNodeAllowed(allowed, 7));
        EXPECT_NE(memoryNodeRestrictionReason(allowed, 0).find("no memory node"),
                  std::string::npos);
        EXPECT_EQ(memoryNodeRestrictionReason(allowed, 0).find("memory node(s) none"),
                  std::string::npos);
    }

    TEST(AllowedMemoryNodes, UnknownSetKeepsTodayBehaviour)
    {
        AllowedMemoryNodesObservation allowed;
        allowed.outcome = AllowedMemoryNodesOutcome::Unknown;
        EXPECT_TRUE(isProcessMemoryNodeAllowed(allowed, 0));
        EXPECT_TRUE(isProcessMemoryNodeAllowed(allowed, 7));
        EXPECT_TRUE(memoryNodeRestrictionReason(allowed, 7).empty());
    }

    /**
     * @brief The aggregate CPU backend (node -1) binds nothing and is never
     * restricted, whatever the observation.
     *
     * Regression for the M4 review finding: resolveCPUBackendNUMANode returns
     * -1 for every single-rank run without an explicit CPU NUMA declaration
     * (and for every one-rank GPU run); TensorFactory binds only for
     * numa_node_ >= 0, so a parsed set must never disallow the aggregate node.
     */
    TEST(AllowedMemoryNodes, AggregateNodeIsNeverRestricted)
    {
        for (const AllowedMemoryNodesOutcome outcome : {
                 AllowedMemoryNodesOutcome::Parsed,
                 AllowedMemoryNodesOutcome::Empty,
                 AllowedMemoryNodesOutcome::Unknown})
        {
            AllowedMemoryNodesObservation allowed;
            allowed.outcome = outcome;
            allowed.nodes = outcome == AllowedMemoryNodesOutcome::Parsed
                ? std::vector<int>({0, 1})
                : std::vector<int>{};
            EXPECT_TRUE(isProcessMemoryNodeAllowed(allowed, -1))
                << static_cast<int>(outcome);
            EXPECT_TRUE(memoryNodeRestrictionReason(allowed, -1).empty())
                << static_cast<int>(outcome);
        }
    }

    TEST(AllowedMemoryNodes, LiveProcessAggregateNodePassesTheProductionWiring)
    {
        // The exact production call in initializeDiscoveryRuntime: observe
        // this process's own set, then decide the resolved backend node.
        const auto allowed = observeProcessAllowedMemoryNodes();
        EXPECT_TRUE(isProcessMemoryNodeAllowed(allowed, -1));
        EXPECT_TRUE(memoryNodeRestrictionReason(allowed, -1).empty());
    }

    TEST(AllowedMemoryNodes, DescribeCompactsRanges)
    {
        AllowedMemoryNodesObservation allowed;
        allowed.outcome = AllowedMemoryNodesOutcome::Parsed;
        allowed.nodes = {0, 1, 3, 5, 6, 7};
        EXPECT_EQ(describeAllowedMemoryNodes(allowed), "0-1,3,5-7");
    }
} // namespace llaminar2::test

/**
 * @test WSL2 has no sysfs entry for its GPU. The CUDA inventory then reported an
 * unknown node even on a host with one node, and no server could own the GPU.
 */
TEST(PCIDeviceLocality, UnknownNodeIsTheOnlyNodeOrStaysUnknown)
{
    const auto path = std::filesystem::temp_directory_path() / ("llaminar_numa_node_" + std::to_string(::getpid()));
    std::filesystem::remove(path);
    EXPECT_EQ(llaminar2::pciDeviceNUMANode(path.string(), 1), 0) << "no entry";
    EXPECT_EQ(llaminar2::pciDeviceNUMANode(path.string(), 2), -1) << "no entry, two nodes";
    const auto with = [&](const char *text, int nodes) {
        std::ofstream(path) << text;
        return llaminar2::pciDeviceNUMANode(path.string(), nodes);
    };
    EXPECT_EQ(with("-1\n", 1), 0);
    EXPECT_EQ(with("-1\n", 2), -1);
    EXPECT_EQ(with("", 1), 0);
    EXPECT_EQ(with("", 2), -1);
    EXPECT_EQ(with("0\n", 2), 0);
    EXPECT_EQ(with("1\n", 2), 1);
    std::filesystem::remove(path);
}
