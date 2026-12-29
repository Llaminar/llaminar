#pragma once
#include "kernels/cpu/gemm/CPUPreparedWeightWriter.h"

/**
 * @file PreparedWeightStore.h
 * @brief Model-owned prepared weight and kernel lifetime registry.
 *
 * Owns prepared GEMM handles, fused gate/up adapters, prepared embeddings, and
 * MoE expert slabs for a single model context. The store separates long-lived
 * weight residency from per-request kernel execution state so orchestrators can
 * reset dynamic state at session boundaries without unloading weights.
 *
 * Thread-safety: Public methods acquire an internal mutex. Expert slab entries
 * additionally use per-slab shared mutexes for expert-level availability.
 *
 * Lifecycle: Created by DeviceGraphOrchestrator/WeightManager and kept for the
 * model lifetime. releaseAllPreparedState() frees all owned prepared state at
 * model teardown.
 */

#include "ExpertSlabTypes.h"
#include "WeightPlan.h"
#include "kernels/common/OriginalOutputSlice.h"
#include "kernels/common/LMHeadShadowScreenContract.h"
#include "../kernels/KernelFactory.h"
#include "../kernels/common/PreparedEmbeddingWeights.h"

#include <atomic>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

namespace llaminar2
{
    namespace deepseek4 { struct SharedFP8PreparedOwner; struct ProjectionFP8PreparedOwner; }
    class ITensorGemm;
    class ITensorFusedGateUpGemm;
    class PhysicalMemoryAuthority;
    class TensorBase;

    /**
     * @brief Model-context-owned prepared weight store (Phase 8 KernelFactory slimming).
     *
     * This store owns all model-weight-lifetime state: prepared GEMM handles, fused
     * gate/up kernels, and embedding handles. KernelFactory is reduced to a
     * KernelRegistry role (device-scoped kernel selection, no model-weight ownership).
     *
     * Kernel resolution is direct: gemmKernel() returns the kernel from the owned
     * handle without delegating to KernelFactory's static registries.
     */
    class PreparedWeightStore
    {
    public:
        explicit PreparedWeightStore(ModelContextId model_id = {});
        ~PreparedWeightStore();

        ModelContextId modelId() const;

        /// Bind a previously-unbound store to a model id. Returns true when the
        /// store was unbound or already bound to the same id; false on mismatch.
        bool bindModelIdIfUnset(ModelContextId model_id);

        /**
         * @brief Publish the model context's sole physical-memory authority.
         *
         * Graph builders and prepared expert services already share this
         * model-owned store.  Carrying the admitted authority through that
         * existing lifetime avoids introducing a process-global registry or a
         * second graph-local accountant.  The store does not perform memory
         * arithmetic; it preserves object identity across setup workers.
         *
         * @param authority Rank-bound authority selected before materialization.
         * @throws std::invalid_argument for a null authority.
         * @throws std::logic_error when a different authority is already bound.
         */
        void installPhysicalMemoryAuthority(
            std::shared_ptr<PhysicalMemoryAuthority> authority);

        /**
         * @brief Return the model context's admitted allocation authority.
         * @return Shared authority, or null before memory admission.
         */
        [[nodiscard]] std::shared_ptr<PhysicalMemoryAuthority>
        physicalMemoryAuthority() const;

        /** @brief One Store-issued source transaction; partial final roots cannot become bindings. */
        class CPUPreparation final {
        public:
            ~CPUPreparation();
            CPUPreparation(const CPUPreparation&)=delete;
            CPUPreparation& operator=(const CPUPreparation&)=delete;
            /** @return The SAME consumer geometry used by planner and source transaction. */
            std::optional<NativeWeightLoadStagingRequest> stagingRequest() const;
            /** @return Original immutable matrix/range and precision, never inferred from converted storage. */
            const CPUPreparedWeightSource& source() const & noexcept;
            /** @brief Synchronously append the next actual original native window using admitted scratch. */
            void append(const NativeWeightSourceWindow&,std::span<const std::byte>,std::span<std::byte>,bool allow_omp=true);
            /** @brief Let the original reader fill a genuine final destination without an input shadow. */
            void readDirect(const NativeWeightSourceWindow&,const std::function<void(std::span<std::byte>)>&);
        private:
            friend class PreparedWeightStore;
            struct Impl;
            explicit CPUPreparation(std::unique_ptr<Impl>);
            std::unique_ptr<Impl> impl_;
        };

        /**
         * @brief Begin one final CPU weight owner from original unmaterialized binding metadata.
         * @param original Binding identity/selection from the actual frozen plan; tensor/prepared fields are absent.
         * @param source Actual original source/range plus code-owned resolved precision/consumer.
         * @param memory_owner Existing original persistent final-weight BOM family.
         * @param placement Original resolved final CPU placement, independent of read-buffer placement.
         * @return Store-issued incomplete preparation, retaining original model/PMA identity until commit.
         * @throws std::invalid_argument For foreign identity, invalid geometry, placement or owner.
         */
        std::unique_ptr<CPUPreparation> beginCPUPreparation(WeightBinding original,CPUPreparedWeightSource source,
            PhysicalMemoryOwner memory_owner,CPUStoragePlacement placement);
        /**
         * @brief Commit complete actual engine/root to the existing prepared registry and final binding.
         * @param preparation Actual transaction issued by this original model/PMA, consumed once.
         * @return Materialized binding with its real final tensor/prepared ref; no source-only placeholder.
         * @throws std::logic_error For incomplete, failed, foreign or duplicate preparation.
         */
        WeightBinding finishCPUPreparation(std::unique_ptr<CPUPreparation> preparation);

        // =========================================================================
        // GEMM Preparation & Resolution
        // =========================================================================

        /**
         * @brief Prepare a CPU GEMM binding under its admitted weight owner.
         * @param binding Immutable materialized weight binding.
         * @param memory_owner Exact persistent-weight BOM owner.
         */
        /** @brief Prepare an ordinary primary-model CPU GEMM binding. */
        PreparedWeightRef prepareGemm(const WeightBinding &binding);

        PreparedWeightRef prepareGemm(
            const WeightBinding &binding,
            PhysicalMemoryOwner memory_owner);
        PreparedWeightRef registerPreparedForTest(
            const WeightBinding &binding,
            PreparedWeightKind kind,
            DeviceId device);
        /**
         * @brief Register an existing physical handle without allocating another copy.
         * @param binding Immutable source identity retained by the handle.
         * @param kind Backend storage representation.
         * @param device Exact admitted physical allocator identity.
         * @param handle Existing independently owned prepared handle.
         * @param memory_owner Explicit persistent owner for any later derived CPU slices.
         * @return Stable store reference sharing the original physical storage.
         */
        PreparedWeightRef registerPreparedGemmHandle(
            const WeightBinding &binding,
            PreparedWeightKind kind,
            DeviceId device,
            std::shared_ptr<llaminar::v2::kernels::KernelFactory::PreparedGemmHandle> handle,
            std::optional<PhysicalMemoryOwner> memory_owner = std::nullopt,
            std::shared_ptr<const deepseek4::SharedFP8PreparedOwner> sharedFP8 = {},
            std::shared_ptr<const deepseek4::ProjectionFP8PreparedOwner> projectionFP8 = {},
            std::shared_ptr<const deepseek4::ProjectionFP8PreparedOwner> lowRankFP8 = {});
        /**
         * @brief Attach an existing prepared GEMM to a materialized binding.
         *
         * An exact `(binding_id, device)` hit also restores the store-owned
         * source tensor into `binding`.  Repeated graph materialization can
         * otherwise create an equivalent derived tensor (for example a GDN
         * FP32 projection override) while retaining the earlier packed handle.
         * Keeping the first model-lifetime tensor authoritative makes the
         * stage contract and the prepared kernel name the same live value.
         *
         * @param binding Mutable graph binding to adopt or canonicalize.
         * @param device Exact execution device for the prepared state.
         * @return True when compatible prepared state was found and attached.
         * @throws std::runtime_error when an exact stable identity names an
         *         incompatible tensor, slice, canonical name, or prepared kind.
         */
        bool adoptPreparedGemmForBinding(
            WeightBinding &binding,
            DeviceId device);

        /**
         * @brief Attach an existing prepared embedding to a rematerialized binding.
         *
         * Binding ids are local to one frozen-weight materialization. A later
         * graph may assign the same immutable embedding a different id, including
         * an id already used by a GEMM entry from an earlier graph. This typed
         * adoption path resolves only embedding state and installs an alias for
         * the new binding without rebuilding or copying device weights.
         *
         * @param binding Mutable embedding binding to adopt or canonicalize.
         * @param device Exact execution device for the prepared state.
         * @return True when compatible prepared embedding state was adopted.
         * @throws std::runtime_error for an incompatible exact embedding-id hit.
         */
        bool adoptPreparedEmbeddingForBinding(
            WeightBinding &binding,
            DeviceId device);

        /**
         * @brief Adopt the representation declared by `binding.prepared`.
         *
         * This is the materialization boundary for callers that handle mixed
         * graph roles. It dispatches embedding and GEMM bindings to their
         * disjoint typed registries, preventing equal numeric binding ids from
         * being interpreted as the wrong prepared representation.
         *
         * @return True when compatible prepared state was attached; false for
         *         an unprepared binding, an expert-slab binding, or a miss.
         */
        bool adoptPreparedForBinding(
            WeightBinding &binding,
            DeviceId device);

        /// Resolve GEMM kernel from a prepared ref. O(1) lookup by binding_id.
        /// Returns nullptr if ref not found or handle missing.
        ITensorGemm *gemmKernel(const PreparedWeightRef &ref) const;

        /** @brief Retain the exact shared-FP8 payload for this immutable prepared reference. */
        [[nodiscard]] std::shared_ptr<const deepseek4::SharedFP8PreparedOwner>
        sharedFP8Lifetime(const PreparedWeightRef &ref) const;

        /** @brief Retain the immutable FP8 plane that holds the same values as this exact BF16 GEMM binding. */
        [[nodiscard]] std::shared_ptr<const deepseek4::ProjectionFP8PreparedOwner>
        projectionFP8Lifetime(const PreparedWeightRef &ref) const;
        /** @brief The same for the low-rank matrix in front of this output projection. */
        [[nodiscard]] std::shared_ptr<const deepseek4::ProjectionFP8PreparedOwner>
        lowRankFP8Lifetime(const PreparedWeightRef &ref) const;

        /**
         * @brief Retain the exact prepared handle allocation while borrowing its GEMM.
         * @param ref Original store reference, including kind/model/device/binding.
         * @return Shared alias of the owned handle, or null for an absent/incomplete entry.
         *
         * Registry/graph borrowers must not alias the store itself: clearing its
         * entries would then destroy engines while the store remained alive.
         */
        std::shared_ptr<ITensorGemm> gemmKernelLifetime(const PreparedWeightRef& ref) const;

        /// Resolve a prepared ref by frozen binding identity. O(1) lookup by binding id.
        /// Returns std::nullopt if the binding has not been prepared for this device.
        std::optional<PreparedWeightRef> preparedRefForBinding(
            uint64_t binding_id,
            DeviceId device) const;

        /**
         * @brief Resolve one exact prepared representation kind by binding id.
         *
         * GEMM and embedding entries deliberately occupy distinct typed
         * registries. Callers that know the graph role must use this overload so
         * a rematerialized id collision cannot select the wrong representation.
         */
        std::optional<PreparedWeightRef> preparedRefForBinding(
            uint64_t binding_id,
            DeviceId device,
            PreparedWeightKind expected_kind) const;

        // =========================================================================
        // Fused Gate/Up Kernel Resolution
        // =========================================================================

        ITensorFusedGateUpGemm *fusedGateUpKernel(
            const PreparedWeightRef &gate_ref,
            const PreparedWeightRef &up_ref) const;

        // =========================================================================
        // Track 70 Certified M=1 LMHead Shadow Screen Storage (PMA-Owned)
        // =========================================================================

        /**
         * @brief Materialize (cold, before graph capture) or borrow the PMA-owned Track 70 LMHead shadow slab.
         *
         * Claims `PhysicalMemoryOwner::AdditionalModelWeights` from the installed
         * `PhysicalMemoryAuthority`, allocates one 256B-aligned device slab, and invokes
         * `ILMHeadShadowProvider::buildLMHeadShadowWeights` on @p stream once per `(ref, device)`.
         * Shared automatically between main M=1 decode and all sequential MTP draft steps.
         */
        std::optional<LMHeadShadowDeviceView> getOrBuildLMHeadShadow(
            const PreparedWeightRef &ref,
            void *stream);

        /** @brief Lock-protected read-only lookup of an already-materialized LMHead shadow slab (capture-safe). */
        std::optional<LMHeadShadowDeviceView> findLMHeadShadow(
            const PreparedWeightRef &ref) const;

        // =========================================================================
        // Embedding Preparation & Resolution
        // =========================================================================

        /**
         * @brief Prepare unchanged native embedding blocks under the primary model owner.
         * @param binding Frozen original source and exact target device.
         * @param d_model Logical row width.
         * @param vocab_offset First owned global vocabulary row.
         * @param total_vocab Full vocabulary extent, or zero for an unsharded source.
         * @return Stable native prepared embedding reference owned by this store.
         * @throws std::runtime_error For an invalid binding or failed backend preparation.
         * @throws std::invalid_argument For unsupported source or geometry.
         * @throws std::overflow_error For backing-extent overflow.
         */
        PreparedWeightRef prepareEmbedding(
            const WeightBinding &binding,
            int d_model,
            size_t vocab_offset = 0,
            size_t total_vocab = 0);

        /**
         * @brief Prepare an embedding against an explicit persistent owner.
         * @param binding Immutable embedding binding.
         * @param d_model Logical embedding width.
         * @param vocab_offset First row in the global vocabulary.
         * @param total_vocab Global vocabulary size.
         * @param memory_owner Exact admitted persistent-weight owner.
         * @return Stable native prepared reference owning the admitted allocation.
         * @throws std::invalid_argument For invalid owner, source or geometry.
         * @throws std::runtime_error For an invalid binding or failed preparation.
         * @throws std::logic_error If GPU admission has no physical-memory authority.
         * @throws std::overflow_error For backing-extent overflow.
         */
        PreparedWeightRef prepareEmbedding(
            const WeightBinding &binding,
            int d_model,
            size_t vocab_offset,
            size_t total_vocab,
            PhysicalMemoryOwner memory_owner);

        /**
         * @brief Adopt existing native blocks after authenticating their complete source geometry.
         * @param binding Frozen original source and slice identity.
         * @param device Exact prepared allocation endpoint.
         * @param handle Existing pipeline-owned native embedding handle.
         * @return Store-owned alias preserving the original allocation lifetime.
         * @throws std::runtime_error For mismatched source, device, layout or vocabulary extent.
         * @throws std::invalid_argument For an unsupported native source representation.
         */
        PreparedWeightRef registerPreparedEmbeddingFromPipeline(
            const WeightBinding &binding,
            DeviceId device,
            const PreparedEmbeddingHandle *handle);

        /// Look up prepared embedding weights by ref. O(1).
        const PreparedEmbeddingHandle *embeddingHandle(const PreparedWeightRef &ref) const;

        // =========================================================================
        // Sliced GEMM (TP row-range) Resolution
        // =========================================================================

        /// Get or create a sliced GEMM kernel for a prepared weight ref.
        /// Uses the binding id as the store-owned cache identity.
        ITensorGemm *slicedGemmKernel(
            const PreparedWeightRef &ref,
            size_t row_start,
            size_t row_end) const;

        // =========================================================================
        // Query & Lifecycle
        // =========================================================================

        bool contains(const PreparedWeightRef &ref) const;
        std::optional<WeightBinding> binding(const PreparedWeightRef &ref) const;

        /**
         * @brief Authenticate one original output interval from the actual frozen binding.
         * @param ref Exact published prepared engine/device/model identity.
         * @param source Actual graph source tensor, including an already materialized TP view.
         * @return Immutable interval retaining the exact published source and engine owners.
         * @throws std::invalid_argument For foreign, unowned, mutable, missing, K-sliced or expert bindings.
         *
         * Source coordinates come only from WeightBinding::slice. A presliced
         * inner tensor remains valid: its original coordinates stay in that
         * existing binding rather than being reconstructed from local shape.
         * Canonical Factory-to-store publication remains the payload-affinity
         * trust boundary; matching format metadata is not a payload comparison.
         * A fact keeps its exact owned kernel and tensor owner alive across index
         * replacement/clear. A fresh stage still authenticates the current entry.
         */
        [[nodiscard]] OriginalOutputSlice originalOutputSlice(
            const PreparedWeightRef &ref, const TensorBase &source) const;
        size_t size() const;

        /**
         * @brief Count prepared model records owned by one exact device.
         *
         * The count includes GEMM handles, prepared embeddings, and registered
         * expert slabs. It is an existence/observability query, not a byte
         * estimate and not by itself a completeness certificate; callers that
         * make admission decisions must also require the WeightManager lifecycle
         * gates and a matching production-plan reuse contract.
         *
         * @param device Backend type and ordinal whose records are counted.
         * @return Number of prepared records registered for that device.
         */
        [[nodiscard]] size_t sizeForDevice(DeviceId device) const;

        /**
         * @brief Sum unique live GPU embedding allocations for one device.
         * @param device Exact backend and ordinal to inspect.
         * @return Checked bytes owned by distinct PreparedEmbeddingWeights.
         *
         * Embedding aliases may publish several binding ids over one allocation.
         * This query deduplicates by the allocation owner, not by logical entry,
         * and is used only at a quiescent reusable-model seal.
         */
        [[nodiscard]] size_t preparedEmbeddingAllocationBytesForDevice(
            DeviceId device) const;

        /**
         * @brief Reset input-dependent state on all prepared kernels.
         *
         * Preserves packed weights and prepared handles, but clears request-local
         * stream bindings, scratch contexts, and cached execution state held by
         * GEMM engines or fused adapters.
         */
        void resetDynamicState();
        void clear();

        /**
         * @brief Release all owned prepared weight state.
         *
         * Phase 8: This store OWNS prepared handles and fused kernels directly.
         * No delegation to KernelFactory static registries for cleanup.
         * TensorBase destructors never touch prepared state.
         */
        void releaseAllPreparedState();

        // Debug: dump all entries with tensor pointers for diagnosing lookup failures
        void dumpEntries(const char *prefix) const;

        // =========================================================================
        // MoE Expert Slab API
        // =========================================================================

        /// Register an expert slab (one global expert-id table × weight group × layer × device).
        ExpertSlabRef registerExpertSlab(const ExpertSlabDescriptor &desc);

        /// Find an existing expert slab with the same global table identity.
        /// local_expert_start/count are residency metadata and do not split slabs.
        std::optional<ExpertSlabRef> findExpertSlab(const ExpertSlabDescriptor &desc) const;

        /// Get the GEMM engine for a specific expert within a slab.
        ITensorGemm *expertGemmKernel(const ExpertSlabRef &slab, int expert_id) const;

        /// Get the owned GEMM lifetime for a specific expert within a slab.
        std::shared_ptr<ITensorGemm> expertGemmKernelLifetime(const ExpertSlabRef &slab, int expert_id) const;

        /// Get a pending GPU-direct readiness event for an arrived expert, if any.
        std::optional<GpuDirectTransferCompletion> expertGpuDirectCompletion(
            const ExpertSlabRef &slab,
            int expert_id) const;

        /// Register newly-arrived expert engines (from initial load or rebalance transfer).
        std::vector<int> registerArrivedExperts(
            const ExpertSlabRef &slab,
            const std::vector<ExpertArrival> &arrivals);

        /// Release departed expert engines (free memory for evicted/migrated experts).
        void releaseDepartedExperts(
            const ExpertSlabRef &slab,
            const std::vector<int> &expert_ids);

        /// Query which experts in this slab have prepared engines.
        std::vector<bool> expertAvailabilityMask(const ExpertSlabRef &slab) const;

        /// Release an entire slab (model unload). Frees all engines and removes the slab.
        void releaseExpertSlab(const ExpertSlabRef &slab);

        /// Number of expert slabs registered.
        size_t expertSlabCount() const;

        /// Total number of populated expert engines across all slabs.
        size_t totalPopulatedExperts() const;

        /// Monotonic lock-free epoch incremented on every entry/embedding mutation or clear.
        [[nodiscard]] uint64_t mutationEpoch() const noexcept
        {
            return mutation_epoch_.load(std::memory_order_acquire);
        }

    private:
        /**
         * @brief Device-scoped identity for a frozen model-weight binding.
         *
         * LocalTP participants materialize symmetric plans, so binding ids are
         * intentionally reused across devices. PreparedWeightRef already carries
         * the device; the registry key must preserve the same identity instead
         * of allowing the last participant to overwrite earlier entries.
         */
        struct PreparedBindingKey
        {
            uint64_t binding_id = 0;
            DeviceId device = DeviceId::invalid();

            bool operator==(const PreparedBindingKey &other) const
            {
                return binding_id == other.binding_id &&
                       device == other.device;
            }
        };

        struct PreparedBindingKeyHash
        {
            size_t operator()(const PreparedBindingKey &key) const noexcept
            {
                size_t hash = std::hash<uint64_t>{}(key.binding_id);
                hash ^= std::hash<DeviceId>{}(key.device) +
                        0x9e3779b9U + (hash << 6U) + (hash >> 2U);
                return hash;
            }
        };

        static PreparedBindingKey keyFor(
            uint64_t binding_id,
            DeviceId device)
        {
            return PreparedBindingKey{
                .binding_id = binding_id,
                .device = device,
            };
        }

        static PreparedBindingKey keyFor(const PreparedWeightRef &ref)
        {
            return keyFor(ref.binding_id, ref.device);
        }

        struct Entry
        {
            WeightBinding binding;
            PreparedWeightRef ref;
            // Phase 8: Store owns the prepared handle directly (not borrowed from KernelFactory).
            std::shared_ptr<llaminar::v2::kernels::KernelFactory::PreparedGemmHandle> owned_handle;
            std::optional<PhysicalMemoryOwner> memory_owner; ///< Explicit allocator owner retained for derived physical slices.
            std::shared_ptr<const deepseek4::SharedFP8PreparedOwner> sharedFP8 = {};
            std::shared_ptr<const deepseek4::ProjectionFP8PreparedOwner> projectionFP8 = {};
            std::shared_ptr<const deepseek4::ProjectionFP8PreparedOwner> lowRankFP8 = {}; ///< Only behind Wo-B: the raw matrix Wo-A has no entry of its own.

            /// Resolve the active handle (owned or legacy).
            const llaminar::v2::kernels::KernelFactory::PreparedGemmHandle *activeHandle() const
            {
                return owned_handle.get();
            }
        };

        /** @brief Non-owning original source-name lookup, scoped to the physical device. */
        struct AdoptionNameKey {
            std::string name;
            DeviceId device;
            bool operator==(const AdoptionNameKey&) const = default;
        };
        /** @brief Hash existing source names only; equality authenticates the full original name. */
        struct AdoptionNameHash {
            size_t operator()(const AdoptionNameKey& key) const noexcept {
                return std::hash<std::string>{}(key.name) ^ (std::hash<DeviceId>{}(key.device) << 1u);
            }
        };
        /** @brief Non-owning tensor identity lookup; no tensor or prepared handle is retained here. */
        struct AdoptionTensorKey {
            const TensorBase* tensor;
            DeviceId device;
            bool operator==(const AdoptionTensorKey&) const = default;
        };
        /** @brief Hash actual tensor address and exact physical device. */
        struct AdoptionTensorHash {
            size_t operator()(const AdoptionTensorKey& key) const noexcept {
                return std::hash<const TensorBase*>{}(key.tensor) ^ (std::hash<DeviceId>{}(key.device) << 1u);
            }
        };
        using AdoptionKeys = std::vector<PreparedBindingKey>;
        /** @brief Publish/replace the sole GEMM owner and both non-owning lookup memberships atomically.
         * @param key Exact original stable binding/device key.
         * @param entry Complete new owner; existing mutex must already be held.
         * @throws Allocation failure before replacing the previous owner or its memberships.
         */
        void publishGemmEntry(PreparedBindingKey key, Entry entry);
        /** @brief Remove one original membership without allocating, including an empty lookup bucket.
         * @param name Existing original name/device key, empty names have no name membership.
         * @param tensor Existing original tensor/device key, null tensors have no tensor membership.
         * @param key Original stable binding key to remove once.
         * @note Existing mutex must already be held; replacement may temporarily contain two identical keys.
         */
        void removeGemmMembership(const AdoptionNameKey& name, AdoptionTensorKey tensor,
            PreparedBindingKey key) noexcept;

        /// Fused gate/up kernel cache (Phase 8: owned by this store, not KernelFactory)
        struct FusedCacheKey
        {
            uint64_t gate_binding_id = 0;
            uint64_t up_binding_id = 0;
            DeviceId gate_device = DeviceId::invalid();
            DeviceId up_device = DeviceId::invalid();

            bool operator==(const FusedCacheKey &o) const
            {
                return gate_binding_id == o.gate_binding_id &&
                       up_binding_id == o.up_binding_id &&
                       gate_device == o.gate_device &&
                       up_device == o.up_device;
            }
        };
        struct FusedCacheHash
        {
            size_t operator()(const FusedCacheKey &k) const
            {
                size_t hash = std::hash<uint64_t>{}(k.gate_binding_id);
                hash ^= std::hash<uint64_t>{}(k.up_binding_id) +
                        0x9e3779b9U + (hash << 6U) + (hash >> 2U);
                hash ^= std::hash<DeviceId>{}(k.gate_device) +
                        0x9e3779b9U + (hash << 6U) + (hash >> 2U);
                hash ^= std::hash<DeviceId>{}(k.up_device) +
                        0x9e3779b9U + (hash << 6U) + (hash >> 2U);
                return hash;
            }
        };

        PreparedWeightKind inferPreparedKind(DeviceId device) const;
        PreparedWeightRef makeRef(uint64_t binding_id, PreparedWeightKind kind, DeviceId device) const;

        ModelContextId model_id_;
        mutable std::shared_mutex mutex_;
        std::atomic<uint64_t> mutation_epoch_{1u};
        /** Sole admitted authority carried to graph-owned allocation sites. */
        std::shared_ptr<PhysicalMemoryAuthority> physical_memory_authority_;
        std::unordered_map<PreparedBindingKey, Entry, PreparedBindingKeyHash> entries_;
        // Candidate indices contain keys only. Every compatibility/lifetime check
        // still reads the sole original Entry under mutex_; success is never cached.
        std::unordered_map<AdoptionNameKey, AdoptionKeys, AdoptionNameHash> adoption_names_;
        std::unordered_map<AdoptionTensorKey, AdoptionKeys, AdoptionTensorHash> adoption_tensors_;
        mutable std::unordered_map<FusedCacheKey, std::unique_ptr<ITensorFusedGateUpGemm>, FusedCacheHash> fused_cache_;

        // =========================================================================
        // Embedding Storage (Phase 8: owned by this store)
        // =========================================================================

        struct EmbeddingEntry
        {
            WeightBinding binding;
            PreparedWeightRef ref;
            std::shared_ptr<PreparedEmbeddingHandle> owned_handle;
            const PreparedEmbeddingHandle *legacy_handle = nullptr;

            const PreparedEmbeddingHandle *activeHandle() const
            {
                return owned_handle ? owned_handle.get() : legacy_handle;
            }
        };

        std::unordered_map<PreparedBindingKey, EmbeddingEntry, PreparedBindingKeyHash>
            embedding_entries_;

        // =========================================================================
        // Sliced GEMM Cache (Phase 8: owned by this store)
        // =========================================================================

        struct SlicedKey
        {
            uint64_t binding_id = 0;
            DeviceId device = DeviceId::invalid();
            const TensorBase *tensor = nullptr;
            size_t row_start = 0;
            size_t row_end = 0;
            bool operator==(const SlicedKey &o) const
            {
                return binding_id == o.binding_id &&
                       device == o.device &&
                       tensor == o.tensor &&
                       row_start == o.row_start &&
                       row_end == o.row_end;
            }
        };
        struct SlicedKeyHash
        {
            size_t operator()(const SlicedKey &k) const
            {
                auto h = std::hash<uint64_t>{}(k.binding_id);
                h ^= std::hash<DeviceId>{}(k.device) << 4;
                h ^= std::hash<const void *>{}(k.tensor) << 8;
                h ^= std::hash<size_t>{}(k.row_start) << 16;
                h ^= std::hash<size_t>{}(k.row_end) << 32;
                return h;
            }
        };

        mutable std::unordered_map<SlicedKey, std::unique_ptr<ITensorGemm>, SlicedKeyHash> sliced_cache_;

        // =========================================================================
        // Expert Slab Storage
        // =========================================================================

        struct ExpertEntry
        {
            ITensorGemm *engine = nullptr;
            std::shared_ptr<ITensorGemm> engine_lifetime;
            std::shared_ptr<TensorBase> view_lifetime;
            WeightDerivationKind derivation = WeightDerivationKind::ExpertSlice;
            std::optional<DeviceId> source_device;
            std::optional<GpuDirectTransferCompletion> gpu_direct_completion;
            bool available = false;
        };

        struct ExpertSlabEntry
        {
            ExpertSlabDescriptor descriptor;
            ExpertSlabRef ref;
            std::vector<ExpertEntry> experts;     // Indexed by expert_id
            mutable std::shared_mutex slab_mutex; // Per-slab: shared for reads, exclusive for writes
        };

        uint64_t next_slab_id_ = 1;
        std::unordered_map<uint64_t, std::shared_ptr<ExpertSlabEntry>> expert_slabs_;
        // Note: expert_slabs_ itself is protected by the existing mutex_ for insert/erase.
        // Per-slab reads/writes use slab_mutex inside ExpertSlabEntry.
        // shared_ptr ensures slab entries outlive concurrent readers even during erase.

        struct LMHeadShadowEntry;
        std::unordered_map<PreparedBindingKey, std::shared_ptr<LMHeadShadowEntry>, PreparedBindingKeyHash>
            lm_head_shadows_;
    };
}
