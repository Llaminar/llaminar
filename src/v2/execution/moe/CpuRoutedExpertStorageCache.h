/**
 * @file CpuRoutedExpertStorageCache.h
 * @brief PMA-admitted bounded RAM cache and 3-tier predictive prefetcher for SSD-backed routed MoE experts.
 *
 * Implements the CPU execution tier for Issue #76:
 * - Original GGUF shards on SSD are the sole source of truth (no sidecar files).
 * - All RAM slot pools (`RoutedExpertWeights`), O_DIRECT read/repack staging
 *   (`ExpertMigrationStaging`), and directory/policy metadata
 *   (`RetainedHostServiceStorage`) are admitted strictly through
 *   `PhysicalMemoryAuthority` (zero private memory ledger).
 * - Zero runtime heap allocations during steady-state inference: every expert
 *   slot is preallocated once per geometry size class and rewritten in-place
 *   through generation-sealed `CPUNativeQuantisedPublishedBytes` or preallocated
 *   floating-point tensors.
 * - Replacement uses TinyLFU 4-bit Count-Min Sketch + Segmented Probation/Protected
 *   LRU (SLRU) with pin refcounts and non-polluting speculative prefetch admission.
 * - 3-tier predictive prefetch on an async I/O + repack worker pool:
 *   - Tier 1: Exact hash-routed layer prefetch (e.g. DSV4 layers 0..2) from token IDs.
 *   - Tier 2: Exact intra-layer overlap (router-before-shared-expert + prefill wave-ahead).
 *   - Tier 3: Speculative cross-layer router lookahead (L+1 during L) into probation/free slots.
 * - Any storage I/O error permanently poisons the cache and throws (fatal, never a silent fallback).
 */
#pragma once

#include "execution/moe/CpuRoutedExpertStoragePolicy.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "loaders/IModelLoader.h"
#include "memory/CPUStorageRoot.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "tensors/TensorType.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    class ITensorGemm;
    class TensorBase;

    /** @brief Original on-disk GGUF coordinates and geometry for one routed MoE layer's 3 matrices. */
    struct MoERoutedExpertStorageLayerSpec
    {
        int layer_idx = -1;
        int num_experts = 0;
        int d_model = 0;
        int expert_intermediate = 0;
        int top_k = 0;
        bool has_gate = true; ///< False for non-gated 2-matrix MoE (up + down, e.g. NemoChonk).
        CPUProjectionNumericalPolicy numerical_policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;

        std::string gate_name;
        std::string up_name;
        std::string down_name;

        TensorType gate_type = TensorType::FP32;
        TensorType up_type = TensorType::FP32;
        TensorType down_type = TensorType::FP32;

        std::optional<IModelLoader::NativeWeightSourceFileLocation> gate_file;
        std::optional<IModelLoader::NativeWeightSourceFileLocation> up_file;
        std::optional<IModelLoader::NativeWeightSourceFileLocation> down_file;

        std::size_t gate_raw_bytes_per_expert = 0;
        std::size_t up_raw_bytes_per_expert = 0;
        std::size_t down_raw_bytes_per_expert = 0;

        std::size_t gate_prepared_bytes_per_expert = 0;
        std::size_t up_prepared_bytes_per_expert = 0;
        std::size_t down_prepared_bytes_per_expert = 0;

        [[nodiscard]] std::size_t totalPreparedBytesPerExpert() const noexcept
        {
            return (has_gate ? gate_prepared_bytes_per_expert : std::size_t{0}) +
                   up_prepared_bytes_per_expert +
                   down_prepared_bytes_per_expert;
        }
    };

    /**
     * @brief Immutable size-class geometry and exact PMA BOM for a storage-backed CPU expert cache.
     *
     * Grouping layers by exact `(has_gate, gate_type, up_type, down_type, d_model, expert_intermediate,
     * numerical_policy)` eliminates slot fragmentation on mixed-precision UD quants (e.g.
     * DeepSeek-V4-Flash UD-Q2_K_XL mixing IQ2_XS/IQ3_XXS and MXFP4 layers) while preserving
     * zero-allocation in-place slot reuse.
     */
    class CpuRoutedExpertStorageCacheGeometry final
    {
    public:
        struct SizeClass
        {
            bool has_gate = true;
            TensorType gate_type = TensorType::FP32;
            TensorType up_type = TensorType::FP32;
            TensorType down_type = TensorType::FP32;
            int d_model = 0;
            int expert_intermediate = 0;
            CPUProjectionNumericalPolicy numerical_policy = CPUProjectionNumericalPolicy::GPUAlignedExpert;

            std::size_t gate_alloc_bytes = 0;
            std::size_t up_alloc_bytes = 0;
            std::size_t down_alloc_bytes = 0;
            std::size_t slot_alloc_bytes = 0;
            std::size_t layer_count = 0;
            std::size_t total_logical_experts = 0;
            std::size_t working_floor_slots = 0;
            std::size_t admitted_slots = 0;
        };

        /**
         * @brief Build one planning-ready layer spec from tensor types alone (without an open loader).
         */
        static MoERoutedExpertStorageLayerSpec makeLayerSpec(
            int layer_idx,
            int num_experts,
            int d_model,
            int expert_intermediate,
            int top_k,
            TensorType gate_type,
            TensorType up_type,
            TensorType down_type,
            CPUProjectionNumericalPolicy numerical_policy = CPUProjectionNumericalPolicy::GPUAlignedExpert,
            bool has_gate = true);

        /**
         * @brief Discover routed-layer specs directly from an open loader without reading expert payloads.
         */
        static std::vector<MoERoutedExpertStorageLayerSpec> discoverLayerSpecs(
            IModelLoader &loader,
            int first_layer,
            int num_layers,
            int num_experts,
            int d_model,
            int expert_intermediate,
            int top_k,
            CPUProjectionNumericalPolicy numerical_policy = CPUProjectionNumericalPolicy::GPUAlignedExpert);

        /**
         * @brief Resolve exact size classes, slot counts, staging bytes, and PMA BOM.
         * @param layers Complete immutable per-layer routed specifications.
         * @param policy Explicit user storage policy (must have `enabled() == true`).
         * @param available_ram_bytes Remaining admitted CPU RAM budget after fixed weights, KV, and activations.
         * @param placement CPU allocation placement for exact physical byte rounding.
         * @return Validated immutable geometry; rejects configurations below working floor with an exact diagnostic.
         * @throws std::invalid_argument For malformed specs or policy.
         * @throws std::runtime_error When working floor + staging + metadata exceed available_ram_bytes.
         */
        static CpuRoutedExpertStorageCacheGeometry resolve(
            std::vector<MoERoutedExpertStorageLayerSpec> layers,
            const MoERoutedExpertStoragePolicy &policy,
            std::size_t available_ram_bytes,
            CPUStoragePlacement placement = CPUStoragePlacement::local());

        /**
         * @brief Resolve geometry strictly within independent per-owner PMA budgets without shifting across owners.
         * @param layers Complete immutable per-layer routed specifications.
         * @param policy Explicit user storage policy (must have `enabled() == true`).
         * @param routed_expert_cap_bytes Maximum RoutedExpertWeights bytes available for slot pools.
         * @param staging_cap_bytes Maximum ExpertMigrationStaging bytes available for I/O + repack buffers.
         * @param metadata_cap_bytes Maximum RetainedHostServiceStorage bytes available for cache metadata.
         * @param placement CPU allocation placement for exact physical byte rounding.
         */
        static CpuRoutedExpertStorageCacheGeometry resolveWithinOwnerBudgets(
            std::vector<MoERoutedExpertStorageLayerSpec> layers,
            const MoERoutedExpertStoragePolicy &policy,
            std::size_t routed_expert_cap_bytes,
            std::size_t staging_cap_bytes,
            std::size_t metadata_cap_bytes,
            CPUStoragePlacement placement = CPUStoragePlacement::local());

        /**
         * @brief Return the exact minimum required bytes (working floor + base staging + metadata) for planning.
         */
        [[nodiscard]] static std::size_t minimumRequiredBytes(
            const std::vector<MoERoutedExpertStorageLayerSpec> &layers,
            const MoERoutedExpertStoragePolicy &policy,
            CPUStoragePlacement placement = CPUStoragePlacement::local());

        /**
         * @brief Bind open loader file locations onto a planner-admitted geometry without changing any byte counts or placement.
         */
        [[nodiscard]] CpuRoutedExpertStorageCacheGeometry bindLoaderFileLocations(IModelLoader &loader) const;

        /** @brief Contribute exact RoutedExpertWeights + ExpertMigrationStaging + RetainedHostServiceStorage BOM to PMA. */
        [[nodiscard]] PhysicalMemoryPlan bom(const PhysicalMemoryResource &resource) const;

        [[nodiscard]] const std::vector<MoERoutedExpertStorageLayerSpec> &layers() const noexcept { return layers_; }
        [[nodiscard]] const std::vector<SizeClass> &classes() const noexcept { return classes_; }
        [[nodiscard]] const std::vector<std::size_t> &layerClassIndices() const noexcept { return layer_class_idx_; }
        [[nodiscard]] const MoERoutedExpertStoragePolicy &policy() const noexcept { return policy_; }
        [[nodiscard]] CPUStoragePlacement placement() const noexcept { return placement_; }

        [[nodiscard]] std::size_t totalSlots() const noexcept { return total_slots_; }
        [[nodiscard]] std::size_t workingFloorSlots() const noexcept { return working_floor_slots_; }
        [[nodiscard]] std::size_t workingFloorBytes() const noexcept { return working_floor_bytes_; }
        [[nodiscard]] std::size_t slotPoolBytes() const noexcept { return slot_pool_bytes_; }
        [[nodiscard]] std::size_t perWorkerReadBufferBytes() const noexcept { return per_worker_read_buf_bytes_; }
        [[nodiscard]] std::size_t perWorkerRepackScratchBytes() const noexcept { return per_worker_repack_scratch_bytes_; }
        [[nodiscard]] std::size_t ioRingReadSlots() const noexcept { return io_ring_read_slots_; }
        [[nodiscard]] std::size_t repackScratchSlots() const noexcept { return repack_scratch_slots_; }
        [[nodiscard]] std::size_t stagingBytes() const noexcept { return staging_bytes_; }
        [[nodiscard]] std::size_t metadataBytes() const noexcept { return metadata_bytes_; }
        [[nodiscard]] std::size_t totalAdmittedBytes() const noexcept
        {
            return slot_pool_bytes_ + staging_bytes_ + metadata_bytes_;
        }

    private:
        std::vector<MoERoutedExpertStorageLayerSpec> layers_;
        std::vector<SizeClass> classes_;
        std::vector<std::size_t> layer_class_idx_;
        MoERoutedExpertStoragePolicy policy_;
        CPUStoragePlacement placement_ = CPUStoragePlacement::local();
        std::size_t total_slots_ = 0;
        std::size_t working_floor_slots_ = 0;
        std::size_t working_floor_bytes_ = 0;
        std::size_t slot_pool_bytes_ = 0;
        std::size_t per_worker_read_buf_bytes_ = 0;
        std::size_t per_worker_repack_scratch_bytes_ = 0;
        std::size_t io_ring_read_slots_ = 0;
        std::size_t repack_scratch_slots_ = 0;
        std::size_t staging_bytes_ = 0;
        std::size_t metadata_bytes_ = 0;
    };

    /** @brief Non-owning execution pointers for one pinned routed expert triplet. */
    struct PinnedRoutedExpertTriple
    {
        int expert_id = -1;
        ITensorGemm *gate = nullptr;
        ITensorGemm *up = nullptr;
        ITensorGemm *down = nullptr;
    };

    /**
     * @brief PMA-owned bounded RAM cache and async 3-tier prefetcher for SSD-backed routed MoE experts.
     *
     * Thread-safe: inference stages acquire pins on the compute thread while async
     * I/O + repack workers stream misses and prefetches from the original GGUF shards.
     */
    class CpuRoutedExpertStorageCache final
    {
        struct Impl;

    public:
        /** @brief Move-only RAII batch pin keeping acquired expert slots immune to eviction during compute. */
        class PinnedExpertBatch final
        {
        public:
            PinnedExpertBatch() = default;
            ~PinnedExpertBatch();
            PinnedExpertBatch(PinnedExpertBatch &&other) noexcept;
            PinnedExpertBatch &operator=(PinnedExpertBatch &&other) noexcept;
            PinnedExpertBatch(const PinnedExpertBatch &) = delete;
            PinnedExpertBatch &operator=(const PinnedExpertBatch &) = delete;

            [[nodiscard]] std::span<const PinnedRoutedExpertTriple> experts() const noexcept
            {
                return triples_;
            }
            [[nodiscard]] bool empty() const noexcept { return triples_.empty(); }
            void release() noexcept;

        private:
            friend class CpuRoutedExpertStorageCache;
            PinnedExpertBatch(
                std::shared_ptr<Impl> owner,
                std::vector<std::uint32_t> slot_indices,
                std::vector<PinnedRoutedExpertTriple> triples) noexcept;

            std::shared_ptr<Impl> owner_;
            std::vector<std::uint32_t> slot_indices_;
            std::vector<PinnedRoutedExpertTriple> triples_;
        };

        /**
         * @brief Move-only RAII handle for in-flight SSD misses enabling intra-layer hit-first overlap.
         *
         * Holds compute pins on the destination slots while `io_uring` streams misses in the background.
         * Call `wait()` after finishing compute on `ready_hits` to receive the materialized `PinnedExpertBatch`.
         * If destroyed without calling `wait()`, cleanly releases all reserved compute pins.
         */
        class PendingExpertBatch final
        {
        public:
            struct Entry;
            PendingExpertBatch() noexcept;
            ~PendingExpertBatch();
            PendingExpertBatch(PendingExpertBatch &&other) noexcept;
            PendingExpertBatch &operator=(PendingExpertBatch &&other) noexcept;
            PendingExpertBatch(const PendingExpertBatch &) = delete;
            PendingExpertBatch &operator=(const PendingExpertBatch &) = delete;

            [[nodiscard]] bool empty() const noexcept;
            [[nodiscard]] PinnedExpertBatch wait();
            /**
             * @brief Incrementally drain a micro-wave of completed experts while remaining I/O stays in flight.
             *
             * Blocks until at least `min(min_batch, remaining)` experts finish reading and repacking
             * (helping drain the demand repack queue while waiting), then returns up to `max_batch`
             * completed experts in a `PinnedExpertBatch` so compute can overlap the remaining NVMe reads.
             */
            [[nodiscard]] PinnedExpertBatch waitNextBatch(
                std::size_t min_batch = 8u,
                std::size_t max_batch = 32u);
            void release() noexcept;

        private:
            friend class CpuRoutedExpertStorageCache;
            struct State;
            explicit PendingExpertBatch(std::unique_ptr<State> state) noexcept;
            std::unique_ptr<State> state_;
        };

        /** @brief Split acquisition result: resident hits ready immediately + async in-flight misses. */
        struct SplitExpertAcquisition
        {
            PinnedExpertBatch ready_hits;
            PendingExpertBatch pending_misses;
        };

        /**
         * @brief Create and materialize the complete PMA-admitted slot pool, staging buffers, and I/O workers.
         * @param loader Original sealed model loader (must outlive the cache).
         * @param geometry Checked size-class and BOM geometry.
         * @param authority Optional PMA authority (required in production; nullptr permitted only in isolated unit tests).
         * @param device Exact CPU allocator device admitted in @p authority.
         */
        static std::shared_ptr<CpuRoutedExpertStorageCache> create(
            IModelLoader &loader,
            CpuRoutedExpertStorageCacheGeometry geometry,
            std::shared_ptr<PhysicalMemoryAuthority> authority,
            DeviceId device = DeviceId::cpu());

        ~CpuRoutedExpertStorageCache();
        CpuRoutedExpertStorageCache(const CpuRoutedExpertStorageCache &) = delete;
        CpuRoutedExpertStorageCache &operator=(const CpuRoutedExpertStorageCache &) = delete;

        /** @return True when @p layer_idx is backed by this storage cache. */
        [[nodiscard]] bool managesLayer(int layer_idx) const noexcept;

        /** @return Maximum unique experts that can be pinned simultaneously for @p layer_idx (wave chunk cap). */
        [[nodiscard]] std::size_t maxBatchPinSlots(int layer_idx) const noexcept;

        /**
         * @brief Materialize (if missed) and pin every expert in @p active_experts for @p layer_idx.
         * @param layer_idx Model-global layer index.
         * @param active_experts Deduplicated expert IDs (size must be <= maxBatchPinSlots(layer_idx)).
         * @param phase Execution phase for telemetry and replacement filtering.
         * @return RAII PinnedExpertBatch keeping all requested experts resident until destroyed.
         * @throws std::runtime_error If the cache is poisoned or any storage read fails (fatal, no fallback).
         */
        [[nodiscard]] PinnedExpertBatch acquireLayerExperts(
            int layer_idx,
            std::span<const int> active_experts,
            CpuRoutedExpertAccessPhase phase);

        /**
         * @brief Non-blocking split acquisition for intra-layer hit-first compute/I/O overlap.
         *
         * Pins all already-resident experts immediately in `ready_hits` and submits all missing
         * experts at full async queue depth in `pending_misses`, allowing the caller to compute
         * resident experts concurrently while NVMe DMA streams the missing experts.
         */
        [[nodiscard]] SplitExpertAcquisition acquireLayerExpertsSplit(
            int layer_idx,
            std::span<const int> active_experts,
            CpuRoutedExpertAccessPhase phase);

        /** @brief Tier 1/2: enqueue exact non-blocking async prefetches for @p layer_idx (high priority). */
        void prefetchExact(int layer_idx, std::span<const int> expert_ids);

        /**
         * @brief Register an immutable INT32 hash-routing table for Tier 1 pre-attention prefetch.
         * @param layer_idx Hash-routed layer index (e.g. DSV4 layers 0, 1, 2).
         * @param table Resident INT32 table `[vocab_size, top_k]`.
         * @param vocab_size Number of rows in @p table.
         * @param top_k Experts per token row.
         */
        void registerHashRoutedLayer(
            int layer_idx,
            const std::int32_t *table,
            int vocab_size,
            int top_k);

        /**
         * @brief Register a score-routed layer's resident gate weights for Tier 3 cross-layer lookahead.
         * @param layer_idx Score-routed layer index.
         * @param gate_weights Resident router gate tensor `[num_experts, d_model]` (BF16/FP16/FP32).
         * @param score_bias Optional resident FP32/BF16 router bias (`exp_probs_b`, length `num_experts`).
         * @param top_k Number of experts selected per token.
         * @param use_sigmoid True for sigmoid-scored routers (e.g. DeepSeek-V4); false for softmax.
         */
        void registerScoreRoutedLayer(
            int layer_idx,
            const TensorBase *gate_weights,
            const TensorBase *score_bias,
            int top_k,
            bool use_sigmoid);

        /** @brief Tier 1: enqueue exact experts for all registered hash-routed layers from prompt/decode token IDs. */
        void prefetchHashRoutedLayers(std::span<const std::int32_t> token_ids);

        /**
         * @brief H-OPT (arXiv:2612.35846): publish speculative draft horizon `[base, draft_1..draft_Kd]`
         *        before target verification to drive tiered next-use eviction and budgeted horizon prefetch.
         *
         * Maps token position `d` to target-step offset `j(d) = d / (verify_depth + 1)` and logical access
         * time `tau(d, l) = L * (step_id + j(d)) + l`, populating exact hash-routed layers (e.g. DSV4
         * layers 0..2) across all drafted tokens (`K_d >= K_v`) plus online token-routing priors for
         * score-routed layers, and immediately enqueueing exact `j == 0` prefetches before layer 0 starts.
         *
         * @param step_id Monotonically increasing target verification step ordinal.
         * @param verify_depth Number of drafted tokens verified in the upcoming target step (`K_v >= 0`).
         * @param horizon_tokens Anchor token at index 0 followed by `K_d >= K_v` drafted tokens.
         * @param draft_confidences Optional per-token confidences aligned with @p horizon_tokens (empty = 1.0).
         */
        void publishDraftHorizon(
            std::uint64_t step_id,
            int verify_depth,
            std::span<const std::int32_t> horizon_tokens,
            std::span<const float> draft_confidences = {});

        /** @brief Invalidate any active H-OPT speculative draft horizon (e.g. on request reset or forced step). */
        void clearDraftHorizon() noexcept;

        /**
         * @brief Record the active step's input token IDs for online `(token_id, layer) -> experts` learning
         *        during prefill or non-speculative decode.
         */
        void setActiveStepTokens(
            std::span<const std::int32_t> token_ids,
            CpuRoutedExpertAccessPhase phase);

        /**
         * @brief Observe actual target routing for @p layer_idx to train the zero-sidecar online
         *        token-routing prior and advance H-OPT's logical clock and overrun controller.
         *
         * @param layer_idx Model-global layer index.
         * @param routing_expert_ids Flat `[rows, top_k]` selected expert IDs for this layer.
         * @param rows Number of tokens in this step (`seq_len`).
         * @param top_k Experts per token.
         * @param phase Execution phase (Prefill/Decode/Verifier).
         */
        void observeLayerRouting(
            int layer_idx,
            const int *routing_expert_ids,
            int rows,
            int top_k,
            CpuRoutedExpertAccessPhase phase);

        /**
         * @brief Tier 3 + H-OPT: speculatively predict and budget-prefetch upcoming experts using layer L's hidden state.
         *
         * Projects `hidden @ W_gate_{next_layer}^T` to populate H-OPT `nu_top` (top-k) and `nu_sec` (ranks
         * `k+1..4k`), checks preceding prefetch batch completion for H-OPT overrun feedback, and dispatches
         * up to `b_l = floor(s * W_l / c)` nonresident candidates ordered by earliest `nu_top` (including
         * future-step draft-horizon experts at the end of the final layer).
         */
        void prefetchSpeculativeFromHidden(
            int next_layer,
            const float *hidden_fp32,
            int rows,
            int d_model);

        /** @brief Record a wave split triggered when prefill active experts exceeded maxBatchPinSlots. */
        void recordWaveSplit() noexcept;

        /**
         * @brief Drain in-flight background prefetches and optionally clear cached slots for clean replay testing.
         * @param clear_cached_slots If true, invalidates all cached slots (verifying zero leaked pins).
         */
        void resetForReplay(bool clear_cached_slots = false);

        /** @brief Test-only deterministic fault injection: return false or throw to simulate a fatal storage read error. */
        using FaultInjector = std::function<void(int layer_idx, int expert_id, const char *role)>;
        void setFaultInjectorForTest(FaultInjector injector);

        /** @brief Test-only helper: inspect whether `(layer_idx, expert_id)` is currently resident in RAM. */
        [[nodiscard]] bool isResidentForTest(int layer_idx, int expert_id) const noexcept;

        /** @brief Live portable per-step SSD I/O latency estimate for adaptive speculative stopping. */
        struct LiveStepIoEstimate
        {
            double base_step_io_us = 0.0;    ///< Estimated SSD I/O wall time (us) for 1 decode row (d=0).
            double marginal_row_io_us = 0.0; ///< Estimated incremental SSD I/O wall time (us) per extra verifier row.
            double miss_rate = 0.0;          ///< Live decode+verifier miss rate in [0, 1].
            double avg_expert_io_us = 0.0;   ///< Live mean NVMe+repack time per missed expert (us).
            double row_dedup_factor = 0.75;  ///< Live measured incremental unique experts per extra row / top_k.
            int max_safe_draft_depth = 15;   ///< Cache-capacity-safe verifier draft cap avoiding single-step thrashing.
            bool valid = false;              ///< True once live storage latency observations exist.
        };

        /**
         * @brief Estimate live SSD I/O latency per 1-row step and per marginal verifier row.
         *
         * Derived strictly from runtime-measured storage wait/repack timings, live cache miss
         * rate, and measured cross-row expert deduplication (zero hardcoded device constants).
         */
        [[nodiscard]] LiveStepIoEstimate liveStepIoEstimate() const noexcept;

        /** @return Coherent snapshot of lifetime storage, cache, and prefetch telemetry. */
        [[nodiscard]] CpuRoutedExpertStorageStats stats() const;

        /** @brief Publish current delta/snapshot counters to PerfStatsCollector under `"moe_storage_cache"`. */
        void publishPerfStats(const std::string &device_label = "cpu") const;

        [[nodiscard]] const CpuRoutedExpertStorageCacheGeometry &geometry() const noexcept;

    private:
        explicit CpuRoutedExpertStorageCache(std::shared_ptr<Impl> impl) noexcept;
        std::shared_ptr<Impl> impl_;
    };
} // namespace llaminar2
