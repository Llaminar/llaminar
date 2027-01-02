/**
 * @file PlanningWeightServiceModel.h
 * @brief Bounded source-family service estimates from authenticated device observations.
 *
 * This setup-only model combines repeated native-kernel observations with an
 * independently measured streaming-memory limit. Its output is a weight-work
 * estimate, not a model benchmark or an allocation decision. An optional
 * separately observed CPU-only host-source stream preserves GPU-only
 * compute eligibility and the main arithmetic/streaming endpoint invariant.
 * Attention, KV/GDN, communication, dependency scheduling and MTP acceptance
 * remain separate; a
 * caller must not advertise this component as complete request latency.
 */
#pragma once
#include "PlanningForwardWeightWork.h"
#include "PlanningKernelServiceCatalog.h"
#include "PlanningStorageReadMeasurement.h"

namespace llaminar2
{
    class AutomaticPlanningPreparation;

    /** @brief One source representative of an ordinary executed format or complete expert family. */
    using PlanningWeightServiceSample = std::variant<PlanningModelSampleRequest, PlanningExpertSampleRequest>;

    /**
     * @brief Immutable, reusable component estimates; no sampling occurs per candidate.
     *
     * Shape extrapolation is deliberately explicit: use effective measured
     * operations/second for the same executed format and operation family, then
     * apply the independent streaming-byte lower bound. This is bounded ranking,
     * not an exhaustive per-shape performance simulator. Endpoint aliasing and
     * CPU worker scope remain owned by the authenticated catalogs.
     */
    class PlanningWeightServiceModel final
    {
    public:
        /**
         * @brief Select the largest aggregate-arithmetic source shape per format/operand policy/expert triplet.
         * @param model Root-published immutable GGUF directory, including main-layer boundary.
         * @return Stable ordered requests independent of tensor directory iteration order.
         *
         * Repeated layers do not create more samples. Ordinary matrices use at
         * most 1024 real source rows while preserving their complete K/codebook;
         * canonical loader promotions select the executed family without
         * manufacturing substitute source tensors or changing inference policy;
         * experts remain complete native triplets. Learned MTP sidecars are not
         * main-forward work. This reads no payload and estimates no capacity.
         */
        static std::vector<PlanningWeightServiceSample> samples(
            const PlanningModelMetadata &model,
            bool include_mtp_predictor = false);

        /**
         * @brief Gather bounded source and streaming observations once on discovery membership.
         * @param context Common plan/serve preparation transaction, before membership narrows.
         * @return Complete immutable evidence on root only; peers return absence.
         *
         * Uses the existing source publication, physical admission, worker and
         * failure-consensus owners. Root alone reads source bytes. The caller's
         * preparation completion consensus covers final model construction.
         */
        static std::optional<PlanningWeightServiceModel> collect(const AutomaticPlanningPreparation &context);

        /**
         * @brief Seal independently authenticated memory and source-family observations.
         * @param memory Source-free streaming catalog, not cached matrix service.
         * @param kernels Ordinary projection and complete-expert catalogs.
         * @param host_source_memory Optional CPU-only streaming service for immutable
         *        host-source roles when CPU is excluded from compute. It is not
         *        arithmetic evidence and never extends the main compute roster.
         * @param storage_read Optional cold random-row storage read service for
         *        mmap-backed immutable row tables; never substituted by DRAM.
         * @throws std::invalid_argument for wrong/duplicate families or missing endpoints.
         */
        PlanningWeightServiceModel(PlanningKernelServiceCatalog memory,
            std::vector<PlanningKernelServiceCatalog> kernels,
            std::optional<PlanningKernelServiceCatalog> host_source_memory = std::nullopt,
            std::optional<PlanningStorageReadCatalog> storage_read = std::nullopt,
            std::optional<PlanningStorageReadCatalog> expert_storage_read = std::nullopt);

        /**
         * @brief Estimate an ordinary projection using its actual prepared format and local N/K.
         * @param rank Discovery rank, not compact execution rank.
         * @param device Exact inventory endpoint visible to that rank.
         * @param weight Compiled source-native/FP32 representation and shard geometry.
         * @param rows Actual projection rows; terminal heads normally use one.
         * @return Estimated seconds including the weight streaming bound.
         * @throws std::exception for missing format/service or nonmatrix work.
         */
        double projectionSeconds(int rank, DeviceId device, const PlanningWeightOperand &weight, size_t rows) const;

        /**
         * @brief Estimate one combined same-format projection volume executed inside a fused layer launch.
         *
         * Persistent per-layer GPU megakernels execute multiple same-format
         * projections within a single cooperative launch rather than paying a
         * standalone graph launch floor per sub-matrix. Aggregating their
         * elements and activation widths amortizes fixed launch overhead across
         * the layer's actual volume while retaining exact streaming bandwidth.
         *
         * @param rank Discovery/execution rank owning the observed endpoint.
         * @param device Exact inventory endpoint visible to that rank.
         * @param format Executed projection format (e.g. Q5_K, Q8_0, F16, F32).
         * @param operand_precision Activation operand precision contract.
         * @param total_elements Sum of @f$N_i \cdot K_i@f$ across the fused projections.
         * @param activation_width_sum Sum of @f$(N_i + K_i)@f$ for FP32 activation traffic.
         * @param rows Actual projection rows.
         * @return Estimated seconds including the weight streaming bound.
         */
        double projectionVolumeSeconds(int rank, DeviceId device, std::string_view format,
            FloatingActivationOperandPrecision operand_precision,
            double total_elements, double activation_width_sum, size_t rows) const;

        /**
         * @brief Estimate actual routed projections under explicit uniform top-k routing.
         * @param work Compiled exact quotas/replication policy; not aggregate physical capacity.
         * @param token_rows Routing rows, not rows per individual expert.
         * @return Estimated seconds; zero only for zero issued work. Fixed down
         *         slices are charged even when this endpoint owns no gate/up.
         *
         * Charge expected nonempty groups, not K*T separate weight reads. No
         * future promotion benefit, observed hotness or MTP acceptance is invented.
         * Projection-distributed work borrows the measured complete-FFN family
         * operation rate, with explicit local N/K and per-role routing; it does
         * not claim independently measured projection throughput or overlap.
         */
        double expertSeconds(int rank, DeviceId device,
            const PlanningRoutedExpertWeightWork &work, size_t token_rows) const;

        /**
         * @brief Estimate routed projections for an explicitly supplied routing expectation.
         *
         * Used when a multi-participant disjoint whole-expert tier prices its
         * expected maximum per-participant barrier load @f$E[\max_i X_i]@f$
         * instead of the single-participant mean @f$E[X_i]@f$. Non-owner roles
         * (e.g., fixed down columns in GateUpOwnedDownColumns) still retain
         * their full replicated routing population.
         */
        double expertSecondsForExpectation(int rank, DeviceId device,
            const PlanningRoutedExpertWeightWork &work, size_t token_rows,
            PlanningExpertWorkExpectation expectation) const;

        /** @return Streaming service time for explicitly supplied traffic, not allocation capacity.
         * CPU host-source roles use their separate observed catalog when present;
         * missing rank evidence is fatal and never borrows another CPU service. */
        double memorySeconds(int rank, DeviceId device, double traffic_bytes) const;

        /** @return Whether @p rank has independently measured cold random-row storage read service. */
        bool hasStorageReadService(int rank) const noexcept;

        /** @return Cold random-row storage read seconds for @p queries rows of exact width @p row_bytes.
         * Missing rank evidence or mismatched row width throws; DRAM bandwidth never substitutes for SSD. */
        double storageReadSeconds(int rank, size_t row_bytes, size_t queries) const;

        /** @return Whether @p rank has measured cold random-read storage service for SSD-streamed MoE experts. */
        bool hasExpertStorageReadService(int rank) const noexcept;

        /** @return Cold storage read seconds for @p bytes of SSD-streamed routed MoE expert weights. */
        double expertStorageReadSeconds(int rank, double bytes) const;

        /** @return Immutable streaming evidence for joining other compute families by physical observer. */
        const PlanningKernelServiceCatalog &streamingEvidence() const noexcept { return memory_; }

    private:
        /** @return Required format-specific projection catalog; absence is fatal, never another codebook. */
        const PlanningKernelServiceCatalog &projection(std::string_view format, FloatingActivationOperandPrecision operand_precision) const;
        /** @return Required complete-FFN format triplet; ordinary GEMM cannot substitute for it. */
        const PlanningKernelServiceCatalog &expert(const std::array<std::string, 3> &formats) const;
        PlanningKernelServiceCatalog memory_;
        std::vector<PlanningKernelServiceCatalog> kernels_;
        std::optional<PlanningKernelServiceCatalog> host_source_memory_; ///< Separate CPU source role; not compute/arithmetic eligibility.
        std::optional<PlanningStorageReadCatalog> storage_read_; ///< Measured cold random-row file read service for mmap immutable tables.
        std::optional<PlanningStorageReadCatalog> expert_storage_read_; ///< Measured cold random-read file service for SSD-streamed MoE experts.
    };
}
