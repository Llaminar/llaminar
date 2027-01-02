/**
 * @file PlanningStorageReadMeasurement.h
 * @brief Bounded cold random-row storage observations for mmap-backed immutable tables.
 *
 * Automatic planning must never substitute DRAM streaming bandwidth for cold
 * SSD/file random-read latency. This setup-only sampler reads bounded
 * deterministic random-offset rows from the real immutable-table artifact after
 * evicting only the sampled pages with POSIX_FADV_DONTNEED. It introduces no
 * model warmup, persistent cache, or allocation ledger.
 */
#pragma once

#include "loaders/ImmutableRowTable.h"
#include "planning/OrchestrationPerformanceEvidence.h"
#include "planning/PlanningPublication.h"
#include "execution/mpi_orchestration/DeviceInventory.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    class IMPIContext;

    /** @brief Exact immutable-table file region and native row width to sample. */
    struct PlanningStorageReadRequest final
    {
        std::string path;
        std::uint64_t file_offset = 0;
        std::uint64_t rows = 0;
        std::size_t row_bytes = 0;

        /** @brief Derive a checked storage sample request from an immutable table source. */
        static PlanningStorageReadRequest fromSource(const ImmutableRowTableSource &source);
        /** @brief Validate nonempty path, positive dimensions and representable byte extent. */
        void validate() const;
        bool operator==(const PlanningStorageReadRequest &) const = default;
    };

    /** @brief Completed cold random-row storage read observation for one physical host/rank. */
    struct PlanningStorageReadObservation final
    {
        int discovery_rank = -1;
        int physical_node = -1;
        std::size_t row_bytes = 0;
        std::size_t sampled_queries = 0;
        PlanningServiceObservation service{PlanningWorkUnit::Bytes, 1.0, 1.0, "uninitialized"};
    };

    /**
     * @brief Immutable catalog of authenticated cold random-row storage observations.
     *
     * Keyed by discovery rank so pricing preserves exact rank/host ownership.
     * Missing rank coverage remains fatal rather than borrowing DRAM bandwidth
     * or another physical node's storage rate.
     */
    class PlanningStorageReadCatalog final
    {
    public:
        /** @brief Direct construction from validated observations (for unit tests and accepted receipts). */
        explicit PlanningStorageReadCatalog(std::vector<PlanningStorageReadObservation> observations);

        /**
         * @brief Measure bounded cold random-row reads on the real immutable-table file.
         * @param discovery_rank Observing discovery rank.
         * @param physical_node Physical node ID from canonical discovery inventory.
         * @param request Exact immutable table file path, offset, row count and native row width.
         * @return Completed cold random-read observation in PlanningWorkUnit::Bytes.
         * @throws std::exception On invalid request, unreadable/non-regular file, or short read.
         */
        static PlanningStorageReadObservation measure(
            int discovery_rank, int physical_node, const PlanningStorageReadRequest &request);

        /**
         * @brief Collect bounded cold storage-read evidence across discovery membership.
         * @param mpi Discovery communicator (null for single-process local planning).
         * @param inventory Canonical cluster inventory.
         * @param root_request Root-only factory resolving the immutable-table source request.
         * @return Completed catalog on root; peers return std::nullopt after consensus.
         *
         * One designated rank per physical node measures local storage access to the
         * artifact. Discovery root must succeed; followers where the file path is not
         * locally accessible report explicit absence so only hosts with real local
         * storage measurements can price mmap-backed immutable lookups.
         */
        static std::optional<PlanningStorageReadCatalog> collect(
            const std::shared_ptr<IMPIContext> &mpi,
            const ClusterInventory &inventory,
            const std::function<PlanningStorageReadRequest()> &root_request);

        /** @return Whether @p discovery_rank has authenticated cold storage-read evidence. */
        [[nodiscard]] bool hasRank(int discovery_rank) const noexcept;

        /**
         * @brief Predict cold random-row storage read seconds for @p queries rows of exact width @p row_bytes.
         * @throws std::out_of_range If @p discovery_rank lacks measured storage evidence.
         * @throws std::invalid_argument If @p row_bytes disagrees with the measured native row width.
         */
        [[nodiscard]] double secondsFor(int discovery_rank, std::size_t row_bytes, std::size_t queries) const;

        /**
         * @brief Predict cold random-read storage seconds for an explicit byte volume on @p discovery_rank.
         * @throws std::out_of_range If @p discovery_rank lacks measured storage evidence.
         * @throws std::invalid_argument If @p bytes is negative or non-finite.
         */
        [[nodiscard]] double secondsForBytes(int discovery_rank, double bytes) const;

        /** @return Complete immutable observations retained in discovery-rank order. */
        [[nodiscard]] const std::vector<PlanningStorageReadObservation> &observations() const noexcept
        {
            return observations_;
        }

    private:
        std::vector<PlanningStorageReadObservation> observations_;
        std::map<int, std::size_t> by_rank_;
    };
} // namespace llaminar2
