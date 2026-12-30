/**
 * @file PlanningStorageReadMeasurement.cpp
 * @brief Bounded cold random-row file read measurement for mmap-backed immutable lookup pricing.
 */
#include "planning/PlanningStorageReadMeasurement.h"
#include "loaders/ModelFileScatter.h"
#include "utils/Logger.h"
#include "utils/MPIContext.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <set>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace llaminar2
{
    namespace
    {
        using Json = nlohmann::json;
        constexpr const char *kSchema = "llaminar.planning-storage-read.v1";
        constexpr std::size_t kMaxSampleQueries = 128;
        constexpr int kMaxTimingBatches = 8;

        void require(bool condition, const char *detail)
        {
            if (!condition)
                throw std::invalid_argument(std::string("Planning storage read: ") + detail);
        }

        std::uint64_t splitmix64(std::uint64_t x) noexcept
        {
            x += 0x9e3779b97f4a7c15ull;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
            return x ^ (x >> 31);
        }

        std::size_t storagePageBytes()
        {
            const long value = ::sysconf(_SC_PAGESIZE);
            return value > 0 ? static_cast<std::size_t>(value) : std::size_t{4096};
        }

        void preadExact(int fd, std::uint8_t *dst, std::size_t count, std::uint64_t offset, const std::string &path)
        {
            std::size_t done = 0;
            while (done < count)
            {
                const ssize_t n = ::pread(fd, dst + done, count - done, static_cast<off_t>(offset + done));
                if (n < 0)
                {
                    if (errno == EINTR)
                        continue;
                    throw std::runtime_error("Planning storage read pread failed for " + path + ": " + std::strerror(errno));
                }
                if (n == 0)
                    throw std::runtime_error("Planning storage read encountered unexpected EOF in " + path);
                done += static_cast<std::size_t>(n);
            }
        }

        struct ScopedFd final
        {
            int fd = -1;
            ~ScopedFd()
            {
                if (fd >= 0)
                    ::close(fd);
            }
            ScopedFd(const ScopedFd &) = delete;
            ScopedFd &operator=(const ScopedFd &) = delete;
            explicit ScopedFd(int value) noexcept : fd(value) {}
        };

        std::vector<std::uint64_t> buildSampleOffsets(const PlanningStorageReadRequest &request, std::size_t page_bytes)
        {
            constexpr std::size_t kMaxSampleBytes = 24u * 1024u * 1024u;
            const std::size_t byte_capped_queries = request.row_bytes > 0
                ? std::max<std::size_t>(8u, kMaxSampleBytes / request.row_bytes)
                : kMaxSampleQueries;
            const std::size_t target = static_cast<std::size_t>(
                std::min<std::uint64_t>(
                    std::min<std::uint64_t>(kMaxSampleQueries, byte_capped_queries),
                    request.rows));
            std::vector<std::uint64_t> offsets;
            offsets.reserve(target);
            std::set<std::uint64_t> seen_pages;

            // Prefer distinct OS pages spread deterministically across the full table
            // so each sampled query triggers an independent storage random read rather
            // than hitting a page already brought in by a neighbor in the same batch.
            const std::size_t max_attempts = target * 8;
            for (std::size_t attempt = 0; attempt < max_attempts && offsets.size() < target; ++attempt)
            {
                const std::uint64_t row = splitmix64(static_cast<std::uint64_t>(attempt) + 1u) % request.rows;
                const std::uint64_t offset = request.file_offset + row * request.row_bytes;
                const std::uint64_t page_key = offset / page_bytes;
                if (seen_pages.insert(page_key).second)
                    offsets.push_back(offset);
            }
            // Tiny fixture tables may span fewer OS pages than target rows; fill
            // remaining queries deterministically from valid rows in the table.
            for (std::size_t idx = 0; offsets.size() < target; ++idx)
            {
                const std::uint64_t row = splitmix64(0x1000000ull + static_cast<std::uint64_t>(idx)) % request.rows;
                offsets.push_back(request.file_offset + row * request.row_bytes);
            }
            return offsets;
        }

        std::vector<std::uint8_t> encodeRequest(const PlanningStorageReadRequest &request)
        {
            request.validate();
            const Json wire{
                {"schema", kSchema},
                {"path", request.path},
                {"file_offset", request.file_offset},
                {"rows", request.rows},
                {"row_bytes", request.row_bytes},
            };
            const auto text = wire.dump();
            return {text.begin(), text.end()};
        }

        PlanningStorageReadRequest decodeRequest(std::span<const std::uint8_t> bytes)
        {
            const auto wire = Json::parse(bytes.begin(), bytes.end());
            require(wire.is_object() && wire.at("schema").get<std::string>() == kSchema, "invalid request schema");
            PlanningStorageReadRequest request{
                .path = wire.at("path").get<std::string>(),
                .file_offset = wire.at("file_offset").get<std::uint64_t>(),
                .rows = wire.at("rows").get<std::uint64_t>(),
                .row_bytes = wire.at("row_bytes").get<std::size_t>(),
            };
            request.validate();
            return request;
        }
    } // namespace

    PlanningStorageReadRequest PlanningStorageReadRequest::fromSource(const ImmutableRowTableSource &source)
    {
        PlanningStorageReadRequest request{
            .path = source.path,
            .file_offset = source.file_offset,
            .rows = source.rows,
            .row_bytes = source.rowBytes(),
        };
        request.validate();
        return request;
    }

    void PlanningStorageReadRequest::validate() const
    {
        require(!path.empty(), "empty source path");
        require(rows > 0 && row_bytes > 0, "empty immutable table geometry");
        if (rows > std::numeric_limits<std::uint64_t>::max() / row_bytes)
            throw std::overflow_error("Planning storage read extent overflow");
        const std::uint64_t extent = rows * row_bytes;
        if (file_offset > std::numeric_limits<std::uint64_t>::max() - extent)
            throw std::overflow_error("Planning storage read file offset overflow");
    }

    PlanningStorageReadCatalog::PlanningStorageReadCatalog(std::vector<PlanningStorageReadObservation> observations)
        : observations_(std::move(observations))
    {
        require(!observations_.empty(), "catalog requires at least one observation");
        for (std::size_t i = 0; i < observations_.size(); ++i)
        {
            const auto &obs = observations_[i];
            require(obs.discovery_rank >= 0 && obs.physical_node >= 0, "invalid observer identity");
            require(obs.row_bytes > 0 && obs.sampled_queries > 0, "invalid sampled row geometry");
            require(obs.service.unit() == PlanningWorkUnit::Bytes, "storage read observation must use Bytes unit");
            if (!by_rank_.emplace(obs.discovery_rank, i).second)
                throw std::invalid_argument("Planning storage read: duplicate discovery rank observation");
        }
    }

    PlanningStorageReadObservation PlanningStorageReadCatalog::measure(
        int discovery_rank, int physical_node, const PlanningStorageReadRequest &request)
    {
        require(discovery_rank >= 0 && physical_node >= 0, "invalid observer identity");
        request.validate();

        const int raw_fd = ::open(request.path.c_str(), O_RDONLY | O_CLOEXEC);
        if (raw_fd < 0)
            throw std::runtime_error("Planning storage read open failed for " + request.path + ": " + std::strerror(errno));
        ScopedFd scoped(raw_fd);

        struct stat st{};
        if (::fstat(scoped.fd, &st) != 0)
            throw std::runtime_error("Planning storage read fstat failed for " + request.path + ": " + std::strerror(errno));
        if (!S_ISREG(st.st_mode) || st.st_size < 0)
            throw std::invalid_argument("Planning storage read requires a regular immutable table file");
        const std::uint64_t table_bytes = request.rows * request.row_bytes;
        if (static_cast<std::uint64_t>(st.st_size) < request.file_offset + table_bytes)
            throw std::invalid_argument("Planning storage read extent exceeds source file size");

        const std::size_t page_bytes = storagePageBytes();
        const auto offsets = buildSampleOffsets(request, page_bytes);
#ifdef POSIX_FADV_RANDOM
        (void)::posix_fadvise(scoped.fd, static_cast<off_t>(request.file_offset),
                              static_cast<off_t>(table_bytes), POSIX_FADV_RANDOM);
#endif
        std::vector<std::uint8_t> scratch(request.row_bytes);
        volatile std::uint8_t sink = 0;

        auto evictSamplePages = [&]() {
#ifdef POSIX_FADV_DONTNEED
            for (const std::uint64_t offset : offsets)
            {
                const std::uint64_t page_start = (offset / page_bytes) * page_bytes;
                const std::uint64_t end = offset + request.row_bytes;
                const std::uint64_t page_len = ((end - page_start + page_bytes - 1) / page_bytes) * page_bytes;
                (void)::posix_fadvise(scoped.fd, static_cast<off_t>(page_start),
                                      static_cast<off_t>(page_len), POSIX_FADV_DONTNEED);
            }
#endif
        };

        // Measure bounded cold random-row reads. Repeat only if elapsed time is
        // too small for a reliable positive clock reading (e.g., tiny tmpfs fixtures).
        std::size_t total_queries = 0;
        double elapsed_seconds = 0.0;
        for (int batch = 0; batch < kMaxTimingBatches; ++batch)
        {
            evictSamplePages();
            const auto t0 = std::chrono::steady_clock::now();
            for (const std::uint64_t offset : offsets)
            {
                preadExact(scoped.fd, scratch.data(), request.row_bytes, offset, request.path);
                sink ^= scratch.front() ^ scratch.back();
            }
            const auto t1 = std::chrono::steady_clock::now();
            elapsed_seconds += std::chrono::duration<double>(t1 - t0).count();
            total_queries += offsets.size();
            if (elapsed_seconds >= 0.001)
                break;
        }
        (void)sink;
        if (!std::isfinite(elapsed_seconds) || elapsed_seconds <= 0.0)
            throw std::runtime_error("Planning storage read produced non-positive elapsed duration");

        const double completed_bytes = static_cast<double>(total_queries) * static_cast<double>(request.row_bytes);
        const std::string basename = std::filesystem::path(request.path).filename().string();
        const std::string provenance =
            "cold random-row storage pread; file=" + basename +
            "; row_bytes=" + std::to_string(request.row_bytes) +
            "; page_bytes=" + std::to_string(page_bytes) +
            "; queries=" + std::to_string(total_queries) +
            "; fadvise=DONTNEED+RANDOM; no page-cache hit credit";
        PlanningServiceObservation service(PlanningWorkUnit::Bytes, completed_bytes, elapsed_seconds, provenance);
        LOG_INFO("[PlanningStorageRead] discovery_rank=" << discovery_rank
                 << " node=" << physical_node
                 << " file=" << basename
                 << " row_bytes=" << request.row_bytes
                 << " queries=" << total_queries
                 << " elapsed_ms=" << (elapsed_seconds * 1000.0)
                 << " us_per_query=" << (elapsed_seconds * 1e6 / static_cast<double>(total_queries))
                 << " effective_mb_s=" << (service.unitsPerSecond() / 1e6));
        return PlanningStorageReadObservation{
            .discovery_rank = discovery_rank,
            .physical_node = physical_node,
            .row_bytes = request.row_bytes,
            .sampled_queries = total_queries,
            .service = std::move(service),
        };
    }

    std::optional<PlanningStorageReadCatalog> PlanningStorageReadCatalog::collect(
        const std::shared_ptr<IMPIContext> &mpi,
        const ClusterInventory &inventory,
        const std::function<PlanningStorageReadRequest()> &root_request)
    {
        const int rank = mpi ? mpi->rank() : 0;
        const bool is_root = (rank == 0);
        if (is_root && !root_request)
            throw std::invalid_argument("Planning storage read collection requires root request source");

        // Identify the designated observer rank per physical node (lowest rank ID on each node).
        std::map<int, int> node_observer_rank;
        for (const auto &member : inventory.ranks)
        {
            auto it = node_observer_rank.find(member.node_id);
            if (it == node_observer_rank.end() || member.rank < it->second)
                node_observer_rank[member.node_id] = member.rank;
        }

        std::optional<PlanningStorageReadCatalog> result;
        exchangePlanningSamples(
            mpi,
            [&](int count) {
                require(count == inventory.world_size, "inventory/communicator size mismatch");
                const auto payload = encodeRequest(root_request());
                return std::vector<std::vector<std::uint8_t>>(static_cast<std::size_t>(count), payload);
            },
            [&](std::span<const std::uint8_t> envelope) {
                const auto request = decodeRequest(envelope);
                const auto &self = inventory.ranks.at(static_cast<std::size_t>(rank));
                const bool designated = (node_observer_rank.at(self.node_id) == rank);
                if (!designated)
                {
                    const Json wire{{"schema", kSchema}, {"status", "delegated"}, {"node", self.node_id}};
                    const auto text = wire.dump();
                    return std::vector<std::uint8_t>(text.begin(), text.end());
                }
                auto local_request = request;
                local_request.path = ModelFileScatter::resolveLocalPath(request.path);
                if (!is_root && ::access(local_request.path.c_str(), R_OK) != 0)
                {
                    // Follower paths need not be locally readable unless this host is selected to serve mmap.
                    const Json wire{{"schema", kSchema}, {"status", "absent"}, {"node", self.node_id}};
                    const auto text = wire.dump();
                    return std::vector<std::uint8_t>(text.begin(), text.end());
                }
                const auto obs = measure(rank, self.node_id, local_request);
                const Json wire{
                    {"schema", kSchema},
                    {"status", "measured"},
                    {"node", obs.physical_node},
                    {"row_bytes", obs.row_bytes},
                    {"sampled_queries", obs.sampled_queries},
                    {"work", obs.service.completedWork()},
                    {"seconds", obs.service.elapsedSeconds()},
                    {"provenance", obs.service.provenance()},
                };
                const auto text = wire.dump();
                return std::vector<std::uint8_t>(text.begin(), text.end());
            },
            [&](std::span<const RankPlanningSample> receipts) {
                require(static_cast<int>(receipts.size()) == inventory.world_size, "incomplete storage read receipts");
                std::map<int, PlanningStorageReadObservation> by_node;
                for (const auto &receipt : receipts)
                {
                    const auto &member = inventory.ranks.at(static_cast<std::size_t>(receipt.discovery_rank));
                    const Json wire = Json::parse(receipt.bytes.begin(), receipt.bytes.end());
                    require(wire.is_object() && wire.at("schema").get<std::string>() == kSchema,
                            "invalid storage read receipt schema");
                    const auto status = wire.at("status").get<std::string>();
                    if (status == "delegated" || status == "absent")
                    {
                        if (receipt.discovery_rank == 0)
                            throw std::runtime_error("Discovery root failed to measure immutable storage read service");
                        continue;
                    }
                    require(status == "measured", "unknown storage read receipt status");
                    require(wire.at("node").get<int>() == member.node_id, "receipt node mismatch");
                    PlanningStorageReadObservation obs{
                        .discovery_rank = receipt.discovery_rank,
                        .physical_node = member.node_id,
                        .row_bytes = wire.at("row_bytes").get<std::size_t>(),
                        .sampled_queries = wire.at("sampled_queries").get<std::size_t>(),
                        .service = PlanningServiceObservation(
                            PlanningWorkUnit::Bytes,
                            wire.at("work").get<double>(),
                            wire.at("seconds").get<double>(),
                            wire.at("provenance").get<std::string>()),
                    };
                    if (!by_node.emplace(member.node_id, std::move(obs)).second)
                        throw std::invalid_argument("Duplicate physical-node storage read observation");
                }
                std::vector<PlanningStorageReadObservation> expanded;
                for (const auto &member : inventory.ranks)
                {
                    const auto it = by_node.find(member.node_id);
                    if (it == by_node.end())
                        continue;
                    auto copy = it->second;
                    copy.discovery_rank = member.rank;
                    expanded.push_back(std::move(copy));
                }
                result.emplace(std::move(expanded));
            });
        return result;
    }

    bool PlanningStorageReadCatalog::hasRank(int discovery_rank) const noexcept
    {
        return by_rank_.find(discovery_rank) != by_rank_.end();
    }

    double PlanningStorageReadCatalog::secondsFor(int discovery_rank, std::size_t row_bytes, std::size_t queries) const
    {
        const auto it = by_rank_.find(discovery_rank);
        if (it == by_rank_.end())
            throw std::out_of_range("Missing measured storage read service for discovery rank " +
                                    std::to_string(discovery_rank));
        const auto &obs = observations_[it->second];
        if (row_bytes == 0 || row_bytes != obs.row_bytes)
            throw std::invalid_argument("Storage read service row width disagrees with measured immutable row geometry");
        if (queries == 0)
            return 0.0;
        if (queries > std::numeric_limits<std::size_t>::max() / row_bytes)
            throw std::overflow_error("Storage read traffic overflow");
        return obs.service.secondsFor(PlanningWorkUnit::Bytes, static_cast<double>(queries * row_bytes));
    }

    double PlanningStorageReadCatalog::secondsForBytes(int discovery_rank, double bytes) const
    {
        const auto it = by_rank_.find(discovery_rank);
        if (it == by_rank_.end())
            throw std::out_of_range("Missing measured storage read service for discovery rank " +
                                    std::to_string(discovery_rank));
        if (!std::isfinite(bytes) || bytes < 0.0)
            throw std::invalid_argument("Storage read byte volume must be finite and non-negative");
        if (bytes == 0.0)
            return 0.0;
        const auto &obs = observations_[it->second];
        return obs.service.secondsFor(PlanningWorkUnit::Bytes, bytes);
    }
} // namespace llaminar2
