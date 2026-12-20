/**
 * @file MoEOverlayParticipantResidency.h
 * @brief Epoch-indexed prepared-expert banks for one overlay participant.
 *
 * Sparse ExpertOverlay packets may remain in flight while maintenance prepares
 * and publishes a new owner map.  A graph stage therefore cannot resolve an
 * expert through a mutable "current" mask.  It must resolve the exact epoch
 * carried by the packet and retain every prepared GEMM lifetime used by that
 * epoch until the residency authority retires it.  This file supplies that
 * participant-local RCU storage without owning routing or global publication.
 * Each bank binds one immutable global layer interval; storage is compact and
 * checked model-layer lookups prevent another pipeline stage from aliasing it.
 * Withdrawal removes ready publication immediately; the actual retired node
 * remains owned by this RCU state until its original readers have drained.
 */

#pragma once

#include "../../backends/DeviceId.h"
#include "DecodeExpertHistogram.h"
#include "MoEExpertOwnerMap.h"
#include "MoEOverlayPreparedExpertPayload.h"
#include "MoEExpertProjectionOwnership.h"
#include "loaders/ExpertGemmRegistry.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace llaminar2
{
    class MoEOverlayPhysicalResidencyFabric;
    struct MoEOverlayDevicePhysicalMovementBatch;
    struct MoEOverlayDevicePreparedPhysicalInventory;
    struct MoEOverlayDevicePhysicalSlotKey;

    class MoEExpertOverlayPreparationPlan;
    class ModelContext;
    class WeightManager;
    class ExpertGemmRegistry;
    class ITensorGemm;
    class MoEOverlayPreparedExpertArrival;
    struct MoEOverlayResidencySnapshot;
    struct MoEOverlayResidencyTransaction;

    /**
     * @brief Coherent raw service totals for one participant/layer coordinate.
     *
     * Durations cover the exact prepared gate/up/down execution boundary. The
     * setup certifier normalizes `total_nanoseconds` by `activation_count`
     * only after this participant has supplied every production phase. Raw
     * integer totals avoid rounding each short GPU event independently.
     */
    struct MoEOverlayParticipantLayerServiceTotals
    {
        int participant_id = -1;
        int layer = -1;
        std::array<uint64_t, kExpertHistogramProductionSourceCount>
            total_nanoseconds{};
        std::array<uint64_t, kExpertHistogramProductionSourceCount>
            activation_count{};
        std::array<uint64_t, kExpertHistogramProductionSourceCount>
            sample_count{};
        std::array<bool, kExpertHistogramProductionSourceCount> overflowed{};

        /** @return Whether the coordinate and accumulated arithmetic are coherent. */
        [[nodiscard]] bool valid() const noexcept;
    };

    /** @brief Nonblocking result of publishing one exact service observation. */
    enum class MoEOverlayServiceMeasurementRecordStatus
    {
        Recorded,  ///< The complete duration/activation pair was accumulated.
        Disabled,  ///< Static residency deliberately has no economy profiler.
        Contended, ///< Another writer owns this cell; inference did not wait.
        Invalid,   ///< Phase, layer, duration, or activation geometry was invalid.
        Overflow,  ///< The cell saturated and cannot be used for certification.
    };

    /**
     * @brief Resolve exact shared participant-scoped engine lifetimes for one layer.
     *
     * Raw graph-stage pointers are insufficient for RCU residency because the
     * mutable preparation registry may replace them during migration. This
     * helper converts the canonical participant mask into complete shared
     * payloads suitable for an immutable epoch bank.
     *
     * @param registry Model-owned prepared engine registry.
     * @param participant Canonical logical endpoint descriptor.
     * @param layer_idx Transformer layer index.
     * @param num_experts Exact global expert count.
     * @param resident_mask Canonical residents for this endpoint and layer.
     * @param output Receives one payload per global expert id.
     * @param error Optional failure diagnostic.
     * @param ownership Exact prepared layout; absent means ordinary complete experts.
     * @return True only when every resident has an exact owned payload and
     *         every non-resident output entry is empty.
     */
    bool resolveMoEOverlayPreparedExpertPayloads(
        const ExpertGemmRegistry &registry,
        const MoEExpertOwnerParticipant &participant,
        int layer_idx,
        int num_experts,
        const std::vector<bool> &resident_mask,
        std::vector<MoEOverlayPreparedExpertPayload> &output,
        std::string *error = nullptr,
        const std::optional<MoEExpertProjectionOwnership> &ownership = std::nullopt);

    /**
     * @brief Closed original CPU/GPU cohort/layout carried by the existing participant bank.
     * This is fixed geometry, not current expert membership or another epoch map.
     */
    class MoEOverlayFragmentFamily final
    {
    public:
        /** @return Exact original model, never a caller-supplied execution permit. */
        ModelContextId model() const noexcept { return model_; }
        /** @return Same immutable source preparation admitted for the endpoint. */
        const std::shared_ptr<const MoEExpertOverlayPreparationPlan>& preparation() const noexcept { return preparation_; }
        /** @return Original cohort with native source formats, cuts and ordered members. */
        const std::shared_ptr<const MoEExpertShardCohort>& cohort() const noexcept { return cohort_; }
        /** @return Original local member coordinate in that cohort. */
        size_t participantIndex() const noexcept { return member_; }
        /** @return Whether a completed fragment has this exact original family. */
        bool accepts(const MoEOverlayPreparedFragmentPayload& payload,int expert) const noexcept;
    private:
        friend class MoEOverlayParticipantResidencyRegistry;
        /**
         * @brief Retain only registry-authenticated original metadata, without source payload copies.
         * @param model Same original model identity.
         * @param preparation Same retained admission preparation.
         * @param cohort Same source-authenticated immutable cohort.
         * @param member Original canonical member coordinate.
         */
        MoEOverlayFragmentFamily(ModelContextId model,
            std::shared_ptr<const MoEExpertOverlayPreparationPlan> preparation,
            std::shared_ptr<const MoEExpertShardCohort> cohort,size_t member)
            :model_(model),preparation_(std::move(preparation)),cohort_(std::move(cohort)),member_(member){}
        ModelContextId model_;
        std::shared_ptr<const MoEExpertOverlayPreparationPlan> preparation_;
        std::shared_ptr<const MoEExpertShardCohort> cohort_;
        size_t member_;
    };

    /** @brief Immutable-ready engine table and local mask for one model layer. */
    struct MoEOverlayParticipantLayerBank
    {
        std::vector<bool> resident_mask;
        std::vector<MoEOverlayPreparedExpertPayload> experts;
        /** Closed alternative: only fragment payloads inhabit a CPU/GPU cohort bank. */
        std::shared_ptr<const MoEOverlayFragmentFamily> fragment_family;
        std::vector<MoEOverlayPreparedFragmentPayload> fragments;
        /** Sorted immutable index derived from the candidate mask, not frozen source IDs. */
        std::vector<int> fragment_expert_ids;
        /** Immutable family inherited from the endpoint, never inferred from pointers. */
        DeviceMoEProjectionSet movable_projections = DeviceMoEProjectionSet::CompleteExpert;

        /**
         * @brief Install a complete declared payload into this candidate bank.
         * @throws std::out_of_range When @p expert_id is outside the bank.
         * @throws std::invalid_argument When @p engines is empty or has the wrong family.
         */
        void setResidentExpert(
            int expert_id,
            MoEOverlayPreparedExpertPayload engines);

        /**
         * @brief Install a checked fragment into this unpublished fixed-family candidate.
         * @param expert_id Original logical expert selected by the candidate owner map.
         * @param fragment Closed prepared destination triplet, never a whole-expert payload.
         * @throws std::invalid_argument For a foreign family, expert or engine geometry.
         */
        void setResidentFragment(int expert_id,MoEOverlayPreparedFragmentPayload fragment);

        /**
         * @brief Remove one expert from this candidate without touching old banks.
         * @throws std::out_of_range When @p expert_id is outside the bank.
         */
        void clearExpert(int expert_id);

        /** @return Whether geometry and resident/engine totality are exact. */
        [[nodiscard]] bool valid(int num_experts) const noexcept;

        /** @return Whether masks and engine identities are identical. */
        [[nodiscard]] bool sameIdentity(
            const MoEOverlayParticipantLayerBank &other) const noexcept;
    };

    /**
     * @brief One complete participant-local prepared bank for a residency epoch.
     *
     * Candidate construction clones the previous bank, applies every arrival
     * and departure, validates the complete layer geometry, and only then hands
     * the value to @ref MoEOverlayParticipantResidency for publication-ready
     * retention.  After installation callers must treat their source value as
     * immutable; the owner stores an independent copy to enforce that rule.
     */
    struct MoEOverlayParticipantResidencyBank
    {
        uint64_t epoch = 0;
        int participant_id = -1;
        DeviceId device = DeviceId::invalid();
        std::vector<MoEOverlayParticipantLayerBank> layers;
        /** First global model layer represented by the compact bank. */
        int first_model_layer = 0;

        /**
         * @param layer Global main or routed-sidecar layer identity.
         * @return Whether that layer has a compact row in this bank.
         */
        [[nodiscard]] bool containsModelLayer(int layer) const noexcept
        {
            return first_model_layer >= 0 && layer >= first_model_layer &&
                   static_cast<std::size_t>(layer - first_model_layer) < layers.size();
        }

        /**
         * @brief Translate an owned model-layer identity into compact bank storage.
         * @param layer Global main or routed-sidecar layer.
         * @return Checked zero-based bank row.
         * @throws std::out_of_range For a layer outside this bank's interval.
         */
        [[nodiscard]] std::size_t storageIndexForModelLayer(int layer) const;

        /**
         * @param layer Global model layer owned by this bank.
         * @return Mutable pre-publication row for the requested layer.
         * @throws std::out_of_range For a layer outside this bank's interval.
         */
        [[nodiscard]] MoEOverlayParticipantLayerBank &layerForModelLayer(int layer);

        /**
         * @param layer Global model layer owned by this bank.
         * @return Immutable leased row for the requested layer.
         * @throws std::out_of_range For a layer outside this bank's interval.
         */
        [[nodiscard]] const MoEOverlayParticipantLayerBank &layerForModelLayer(int layer) const;

        /**
         * @param expected_participant_id Canonical endpoint identity.
         * @param expected_device Physical execution owner of the prepared engines.
         * @param num_layers Exact owned layer count, excluding other PP stages.
         * @param num_experts Routed expert count per owned layer.
         * @param expected_first_model_layer First global layer admitted for the endpoint.
         * @return Whether identity, interval, masks and engine payloads are exact.
         */
        [[nodiscard]] bool valid(
            int expected_participant_id,
            DeviceId expected_device,
            int num_layers,
            int num_experts,
            int expected_first_model_layer = 0) const noexcept;

        /** @return Whether two banks are the same immutable publication. */
        [[nodiscard]] bool sameIdentity(
            const MoEOverlayParticipantResidencyBank &other) const noexcept;
    };

    /** @brief Opaque retained-bank node owned only by the residency authority. */
    struct MoEOverlayParticipantPublishedBank;

    /** @brief Opaque lock-free reader and maintenance-side slot state. */
    class MoEOverlayParticipantResidencyState;

    /**
     * @brief Fully validated immutable bank prepared away from publication.
     *
     * Construction performs the allocation and complete geometry validation.
     * The maintenance transaction can therefore prepare every endpoint before
     * publishing its first one.  Installing this move-only value transfers one
     * already-built node into a fixed slot; it never copies an expert table or
     * allocates storage at the inference-visible publication boundary.
     */
    class MoEOverlayPreparedParticipantBank final
    {
    public:
        /** @brief Construct an empty, non-publishable value. */
        MoEOverlayPreparedParticipantBank() noexcept;

        /** @brief Destroy an unpublished prepared node, if one remains. */
        ~MoEOverlayPreparedParticipantBank();

        /** @brief Transfer the sole unpublished-node ownership. */
        MoEOverlayPreparedParticipantBank(
            MoEOverlayPreparedParticipantBank &&other) noexcept;

        /** @brief Replace this value with another unpublished node. */
        MoEOverlayPreparedParticipantBank &operator=(
            MoEOverlayPreparedParticipantBank &&other) noexcept;

        MoEOverlayPreparedParticipantBank(
            const MoEOverlayPreparedParticipantBank &) = delete;
        MoEOverlayPreparedParticipantBank &operator=(
            const MoEOverlayPreparedParticipantBank &) = delete;

        /** @return Whether this value still owns a publishable node. */
        [[nodiscard]] bool valid() const noexcept;

        /** @return Prepared residency epoch, or zero for an empty value. */
        [[nodiscard]] uint64_t epoch() const noexcept;

    private:
        friend class MoEOverlayParticipantResidency;

        /** @brief Adopt one validated, fully allocated unpublished node. */
        explicit MoEOverlayPreparedParticipantBank(
            std::unique_ptr<MoEOverlayParticipantPublishedBank> node) noexcept;

        std::unique_ptr<MoEOverlayParticipantPublishedBank> node_;
    };

    /**
     * @brief Allocation-free inference lease over one immutable epoch bank.
     *
     * Acquisition first enters a short lock-free hazard window, then increments
     * the selected bank's reader count. Retirement removes the raw publication
     * pointer immediately but reclaims the node only after both the hazard
     * window and every returned lease have drained. Copies retain the same node
     * with one atomic increment; no maintenance mutex participates.
     */
    class MoEOverlayParticipantBankLease final
    {
    public:
        /** @brief Construct an empty lease. */
        MoEOverlayParticipantBankLease() noexcept;

        /** @brief Release one reader from the retained immutable bank. */
        ~MoEOverlayParticipantBankLease();

        /** @brief Retain the same immutable bank for another local consumer. */
        MoEOverlayParticipantBankLease(
            const MoEOverlayParticipantBankLease &other) noexcept;

        /** @brief Release the old bank and retain @p other. */
        MoEOverlayParticipantBankLease &operator=(
            const MoEOverlayParticipantBankLease &other) noexcept;

        /** @brief Transfer one retained reader without changing its count. */
        MoEOverlayParticipantBankLease(
            MoEOverlayParticipantBankLease &&other) noexcept;

        /** @brief Release the old bank and transfer @p other. */
        MoEOverlayParticipantBankLease &operator=(
            MoEOverlayParticipantBankLease &&other) noexcept;

        /** @return Immutable bank pointer, or null for an empty lease. */
        [[nodiscard]] const MoEOverlayParticipantResidencyBank *get()
            const noexcept;

        /** @return Immutable bank referenced by this non-empty lease. */
        [[nodiscard]] const MoEOverlayParticipantResidencyBank &operator*()
            const noexcept;

        /** @return Immutable bank pointer for member access. */
        [[nodiscard]] const MoEOverlayParticipantResidencyBank *operator->()
            const noexcept;

        /** @return Whether this lease names a retained bank. */
        [[nodiscard]] explicit operator bool() const noexcept;

        /** @brief Release the retained reader and become empty. */
        void reset() noexcept;

        /** @return Whether @p lease is empty. */
        friend bool operator==(
            const MoEOverlayParticipantBankLease &lease,
            std::nullptr_t) noexcept
        {
            return lease.get() == nullptr;
        }

        /** @return Whether @p lease is empty. */
        friend bool operator==(
            std::nullptr_t,
            const MoEOverlayParticipantBankLease &lease) noexcept
        {
            return lease.get() == nullptr;
        }

    private:
        friend class MoEOverlayParticipantResidency;

        /** @brief Adopt one reader already counted by lock-free acquisition. */
        MoEOverlayParticipantBankLease(
            std::shared_ptr<MoEOverlayParticipantResidencyState> state,
            MoEOverlayParticipantPublishedBank *node) noexcept;

        /** @brief Increment the current node reader count for a copy. */
        void retain() noexcept;

        std::shared_ptr<MoEOverlayParticipantResidencyState> state_;
        MoEOverlayParticipantPublishedBank *node_ = nullptr;
    };

    /** @brief Typed result of installing one publication-ready epoch bank. */
    enum class MoEOverlayParticipantBankInstallStatus
    {
        Installed,
        AlreadyInstalled,
        CapacityUnavailable,
        Invalid,
        EpochConflict,
    };

    /**
     * @brief Participant-local multi-version prepared-engine authority.
     *
     * The global @ref MoEOverlayResidencyAuthority decides which epoch new
     * tickets acquire.  This object owns the corresponding physical prepared
     * banks for one endpoint.  Candidate banks may be installed before global
     * publication because no packet can name that epoch yet.  Old banks remain
     * addressable until the global authority invokes retirement after its last
     * ticket lease drains.
     */
    class MoEOverlayParticipantResidency final
    {
    public:
        /** @brief Immutable endpoint geometry and bounded shadow capacity. */
        struct Config
        {
            int participant_id = -1;
            DeviceId device = DeviceId::invalid();
            int num_layers = 0;
            int num_experts = 0;
            /**
             * Maximum simultaneously retained ready epochs.
             * Two represents one live bank plus one candidate/retiring bank.
             */
            std::size_t retained_epoch_capacity = 2;
            /**
             * Collect exact prepared-engine service observations for certification.
             *
             * Dynamic production overlays enable this once at endpoint
             * construction. Static overlays leave it false, proving their
             * no-movement path pays no timing-event or accounting cost.
             */
            bool collect_economy_service_measurements = false;
            /** Movable family fixed for this endpoint before its first epoch. */
            DeviceMoEProjectionSet movable_projections = DeviceMoEProjectionSet::CompleteExpert;
            /** First global model layer owned by every retained epoch. */
            int first_model_layer = 0;
            /** Original fixed Expert fragment family for each layer; empty denotes whole experts. */
            std::vector<std::shared_ptr<const MoEOverlayFragmentFamily>> fragment_families;
        };

        /**
         * @brief Construct one empty endpoint authority.
         * @throws std::invalid_argument For invalid identity, geometry, or capacity.
         */
        explicit MoEOverlayParticipantResidency(Config config);

        MoEOverlayParticipantResidency(
            const MoEOverlayParticipantResidency &) = delete;
        MoEOverlayParticipantResidency &operator=(
            const MoEOverlayParticipantResidency &) = delete;

        /** @return Stable logical participant id. */
        [[nodiscard]] int participantId() const noexcept
        {
            return config_.participant_id;
        }

        /** @return Exact execution device for this endpoint. */
        [[nodiscard]] DeviceId device() const noexcept
        {
            return config_.device;
        }

        /** @return Fixed transformer-layer count. */
        [[nodiscard]] int numLayers() const noexcept
        {
            return config_.num_layers;
        }

        /** @return First global model layer owned by this endpoint. */
        [[nodiscard]] int firstModelLayer() const noexcept { return config_.first_model_layer; }

        /** @return Exclusive end of this endpoint's validated model-layer interval. */
        [[nodiscard]] int endModelLayer() const noexcept { return firstModelLayer() + numLayers(); }

        /** @return Fixed routed-expert count per layer. */
        [[nodiscard]] int numExperts() const noexcept
        {
            return config_.num_experts;
        }

        /** @return The immutable family accepted by every placement epoch. */
        [[nodiscard]] DeviceMoEProjectionSet movableProjections() const noexcept
        {
            return config_.movable_projections;
        }

        /** @return Whether this endpoint accepts service timing observations. */
        [[nodiscard]] bool collectsEconomyServiceMeasurements() const noexcept
        {
            return config_.collect_economy_service_measurements;
        }

        /**
         * @brief Accumulate one exact prepared-expert execution without waiting.
         *
         * The method attempts one ownership CAS for the addressed phase/layer
         * cell. A collision drops this calibration sample and returns
         * `Contended`; it never spins, allocates, or delays inference. Duration
         * and activation totals are updated together while the cell is owned,
         * so maintenance cannot observe half of one sample.
         *
         * @param layer Transformer layer measured by the local expert stage.
         * @param source Decode, prefill, or grouped-verifier semantic phase.
         * @param elapsed_nanoseconds Complete packet-to-return-row wall time.
         * @param activations Number of routed expert activations in that duration.
         */
        [[nodiscard]] MoEOverlayServiceMeasurementRecordStatus
        recordServiceMeasurement(
            int layer,
            ExpertHistogramSource source,
            uint64_t elapsed_nanoseconds,
            uint64_t activations) noexcept;

        /**
         * @brief Install one complete device-produced cumulative snapshot.
         *
         * The maintenance thread uses this once after a participant graph has
         * release-published device-local timing totals into its mapped page.
         * Every cell is try-owned before any value changes. Existing identical
         * totals make the operation idempotent; different nonempty totals are
         * rejected so host and device evidence can never be silently mixed.
         *
         * @param rows Exact layer-ordered rows for this participant.
         * @param error Optional rejection diagnostic.
         * @return True when the full snapshot is installed or already present.
         */
        [[nodiscard]] bool importServiceMeasurements(
            const std::vector<MoEOverlayParticipantLayerServiceTotals> &rows,
            std::string *error = nullptr);

        /**
         * @brief Try to copy a coherent maintenance-side service snapshot.
         *
         * Each phase/layer cell is acquired at most once. If inference owns any
         * cell, the method clears @p output and returns false immediately; the
         * maintenance worker retries later instead of waiting on inference.
         * Returned rows are ordered by layer.
         *
         * @param output Destination replaced with one row per layer on success.
         * @return True when every cell was copied coherently.
         */
        [[nodiscard]] bool trySnapshotServiceMeasurements(
            std::vector<MoEOverlayParticipantLayerServiceTotals> *output) const;

        /** @return Exact samples dropped rather than blocking inference. */
        [[nodiscard]] uint64_t droppedServiceMeasurementCount() const noexcept
        {
            return dropped_service_measurements_.load(
                std::memory_order_relaxed);
        }

        /**
         * @brief Build an independently mutable candidate cloned from @p epoch.
         * @param previous_epoch Installed source epoch.
         * @param candidate_epoch Strictly newer target epoch.
         * @throws std::out_of_range When the source epoch is not retained.
         * @throws std::invalid_argument When the target epoch is not newer.
         */
        [[nodiscard]] MoEOverlayParticipantResidencyBank cloneCandidate(
            uint64_t previous_epoch,
            uint64_t candidate_epoch) const;

        /**
         * @brief Validate and allocate an immutable bank on maintenance work.
         *
         * This is the deliberately heavy half of publication. It validates all
         * layers and payloads, moves the supplied value into an independently
         * owned node, and returns that node without changing inference-visible
         * state. A transaction prepares every local endpoint before installing
         * any endpoint, so allocation can never lengthen a partial publication.
         *
         * @param bank Mutable candidate value consumed into immutable storage.
         * @param error Optional exact validation/allocation diagnostic.
         * @return Prepared move-only node, or nullopt on invalid input/failure.
         */
        [[nodiscard]] std::optional<MoEOverlayPreparedParticipantBank>
        prepareReadyBank(
            MoEOverlayParticipantResidencyBank bank,
            std::string *error = nullptr) const noexcept;

        /**
         * @brief Atomically install one prebuilt bank without changing routing.
         *
         * The endpoint maintenance mutex serializes only writer lifecycle. The
         * operation itself scans fixed slots, transfers one unique pointer, and
         * release-publishes one raw pointer. It performs no allocation, expert
         * table copy, device work, or inference-reader synchronization.
         * CapacityUnavailable is backpressure: defer the complete closed cycle;
         * never evict a live bank. An identical epoch is idempotent and a
         * different identity under the same epoch is an EpochConflict.
         */
        [[nodiscard]] MoEOverlayParticipantBankInstallStatus installReadyBank(
            MoEOverlayPreparedParticipantBank &&bank,
            std::string *error = nullptr);

        /**
         * @brief Acquire one exact immutable bank for packet execution.
         *
         * This hot-path operation takes no mutex, allocates no storage, and
         * cannot wait for maintenance. The returned lease keeps the exact node
         * alive even when maintenance concurrently removes its publication.
         *
         * @return Reader lease, or an empty lease when the epoch is absent.
         */
        [[nodiscard]] MoEOverlayParticipantBankLease acquire(
            uint64_t epoch) const noexcept;

        /**
         * @brief Acquire the highest-epoch currently published immutable bank.
         *
         * Uses the same lock-free hazard protocol as acquire(epoch) so cold
         * post-migration graph construction (e.g. device-generation decode or
         * lazy prefill buckets built after initial_epoch has retired) can read
         * the live fragment family's metadata without resurrecting a retired
         * epoch.
         *
         * @return Reader lease for the latest published bank, or empty if none.
         */
        [[nodiscard]] MoEOverlayParticipantBankLease acquireLatest() const noexcept;

        /**
         * @brief Remove an unpublished candidate during asynchronous abort.
         * @return Whether the named bank existed and was removed.
         *
         * The global transport calls this only for a candidate epoch that was
         * never exposed through ticket publication.  Ready packet execution
         * retains any previously acquired shared pointer until it returns.
         */
        bool abortUnpublished(uint64_t epoch) noexcept;

        /**
         * @brief Retire one old epoch after its global ticket leases drain.
         * @return Whether the named retained bank was removed.
         */
        bool retire(uint64_t epoch) noexcept;

        /**
         * @return Number of published ready epochs, excluding withdrawn retired nodes
         *         even while their original readers still prevent reclamation.
         */
        [[nodiscard]] std::size_t retainedEpochCount() const noexcept;

        /**
         * @brief Observe one actual retired node's readers at a cold lifecycle boundary.
         * @param epoch Original withdrawn bank epoch, never a candidate readiness claim.
         * @return Its actual atomic reader count while the retired node remains present,
         *         or no value if absent/reclaimed. Zero may precede the next maintenance sweep.
         * @note Takes the existing maintenance writer mutex to protect node traversal.
         *       It does not acquire a reader, publish, reclaim, allocate, or retain a
         *       mirror/ledger. Never use this diagnostic in inference or to admit bytes;
         *       the original hazard/readers protocol remains the reclamation authority.
         */
        [[nodiscard]] std::optional<uint64_t> retiredEpochReaders(uint64_t epoch) const noexcept;

        /** @return Whether another complete candidate bank can be installed. */
        [[nodiscard]] bool hasCandidateCapacity() const noexcept;

    private:
        /** @brief One allocation-free, try-owned phase/layer accumulation cell. */
        struct ServiceMeasurementCell
        {
            mutable std::atomic_flag owned = ATOMIC_FLAG_INIT;
            uint64_t total_nanoseconds = 0;
            uint64_t activation_count = 0;
            uint64_t sample_count = 0;
            bool overflowed = false;
        };

        /** @brief Flatten one validated layer/phase coordinate. */
        [[nodiscard]] std::size_t serviceMeasurementOffset(
            int layer,
            ExpertHistogramSource source) const noexcept;

        Config config_;
        std::shared_ptr<MoEOverlayParticipantResidencyState> state_;
        std::unique_ptr<ServiceMeasurementCell[]> service_measurements_;
        std::atomic<uint64_t> dropped_service_measurements_{0};
        /** True after device snapshots become this endpoint's sole evidence. */
        std::atomic<bool> device_service_measurements_imported_{false};
    };

    /**
     * @brief Process-local registry of residency endpoints owned by one rank.
     *
     * The global owner map assigns stable logical participant ids independently
     * of rank numbering.  This registry materializes only the participant ids
     * physically hosted by the current process and assembles their epoch-one
     * banks from model-owned prepared engine lifetimes. Graph construction may
     * register a layer early when it resolves that exact lifetime; one explicit
     * setup finalization then supplies every retained graph-family layer before
     * maintenance starts. Subsequent cached graph variants verify the same
     * identities idempotently instead of creating another residency authority.
     */
    class MoEOverlayParticipantResidencyRegistry final
    {
    public:
        /**
         * @brief Scoped cold source use retaining the actual original context/manager.
         * No bank or byte ledger is duplicated. This permit cannot be constructed
         * from an engine pointer or a passive ModelContextId.
         */
        class PreparedSourceUse final
        {
        public:
            /** @return Actual engine registry owned by this original manager. */
            const ExpertGemmRegistry &registry() const noexcept
            {
                return *registry_;
            }
            /** @return Same immutable preparation control block supplied at admission. */
            const std::shared_ptr<const MoEExpertOverlayPreparationPlan> &
            preparation() const noexcept
            {
                return preparation_;
            }

        private:
            friend class MoEOverlayParticipantResidencyRegistry;
            /**
             * @brief Retain authenticated original owners for one cold preparation use.
             * @param context Original context authenticated by the residency registry.
             * @param manager Exact manager owned by that context.
             * @param registry Exact engine registry belonging to that manager.
             * @param preparation Same admitted immutable preparation control block.
             */
            PreparedSourceUse(std::shared_ptr<ModelContext> context,
                              std::shared_ptr<WeightManager> manager,
                              const ExpertGemmRegistry *registry,
                              std::shared_ptr<const MoEExpertOverlayPreparationPlan> preparation)
                : context_(std::move(context)), manager_(std::move(manager)), registry_(registry),
                  preparation_(std::move(preparation))
            {
            }
            std::shared_ptr<ModelContext> context_;
            std::shared_ptr<WeightManager> manager_;
            const ExpertGemmRegistry *registry_;
            std::shared_ptr<const MoEExpertOverlayPreparationPlan> preparation_;
        };
        /**
         * @brief Bind once to the actual original model/manager/engine-registry source.
         * @param context Genuine original ModelContext owning the WeightManager.
         * @param preparation Exact admission preparation, including shared ownership; null matches
         * only null.
         * @param error Precise identity/lifetime failure, without changing the original binding.
         * @return True for first installation or an identical live idempotent bind.
         * @note Weak retained owners avoid context/registry cycles. A failed or
         * expired source cannot rebind to a new owner at the same address.
         */
        bool bindOriginalPreparedContext(
            const std::shared_ptr<ModelContext> &context,
            const std::shared_ptr<const MoEExpertOverlayPreparationPlan> &preparation,
            std::string *error = nullptr);
        /**
         * @brief Seal original local Expert fragment sources after weight preparation, before graphs.
         * @param context Actual original ModelContext owning the completed prepared registry.
         * @param error Original identity or incomplete/retired bootstrap diagnostic.
         * @return True after original context binding and every local fragment source publication.
         * @note This cold admission never reconstructs a retired initial bank. Lazy graph
         * declarations use acquireOriginalPreparedSource instead of repeating admission.
         */
        bool admitInitialJointGraphSources(const std::shared_ptr<ModelContext> &context,
                                             std::string *error = nullptr);
        /**
         * @brief Retain only the successfully bound live original source for cold preparation.
         * @param error Exact missing/expired/replaced-owner diagnostic.
         * @return A real source use or no value; unbound component APIs grant no permit.
         */
        std::optional<PreparedSourceUse>
        acquireOriginalPreparedSource(std::string *error = nullptr) const;
        /** @return Original model identity; zero denotes an explicitly unbound component fixture.
         */
        ModelContextId originalModel() const noexcept
        {
            return config_.original_model;
        }

        /** @brief Distinguish real joint fragments from whole-expert prepared banks. */
        enum class InitialOwnershipKind { WholeExperts, JointFragments };
        /** @brief Immutable source-bound fragment publication; only the original registry can construct it. */
        class JointLayer final {
        public:
            /** @return Exact acquired bank epoch; a cold construction frame names the original initial epoch. */
            uint64_t epoch()const noexcept{return epoch_;}
            /** @return Exact canonical participant identity. */
            int participantId()const noexcept{return participant_;}
            /** @return Original model layer. */
            int layer()const noexcept{return layer_;}
            /** @return Immutable authenticated original selection, including a source-proven empty
             * selection. It owns complete family metadata and no prepared engine bytes. */
            const std::shared_ptr<const ExpertShardSourceSelection>& sourceSelection()const noexcept{return source_;}
            /**
             * @brief Borrow actual original engines only while constructing the fixed graph.
             * @return Initial bank reader, or empty after that epoch has retired.
             * @note No cold graph field permanently retains this construction borrow.
             */
            MoEOverlayParticipantBankLease acquireInitialConstruction() const noexcept
            { return endpoint_ ? endpoint_->acquire(initial_epoch_) : MoEOverlayParticipantBankLease{}; }
            /**
             * @brief Borrow a live installed bank of the exact original fragment family
             *        for post-migration graph construction after initial_epoch has retired.
             * @return Reader lease verified against participant, layer, and family identity,
             *         or empty if absent/foreign.
             */
            MoEOverlayParticipantBankLease acquireLiveConstruction() const noexcept;
            /**
             * @brief Borrow one exact installed epoch without allocating or changing this cold source.
             * @param epoch Packet placement epoch, never an inferred current value.
             * @return An immutable view retaining the existing RCU reader, or no value if absent/foreign.
             */
            std::optional<JointLayer> acquireEpoch(uint64_t epoch) const noexcept;
            /** @return Exact epoch bank retained by an acquired invocation view. */
            const MoEOverlayParticipantBankLease& bankLease() const noexcept { return bank_; }
            /** @return Fixed original cohort and local projection contract. */
            const std::shared_ptr<const MoEOverlayFragmentFamily>& family() const noexcept { return family_; }
        private:
            friend class MoEOverlayParticipantResidencyRegistry;
            /** @brief Publish only after exact original source registration validation. */
            JointLayer(uint64_t epoch, int participant, int layer,
                          std::shared_ptr<const ExpertShardSourceSelection> source,
                          std::shared_ptr<const MoEOverlayFragmentFamily> family = {},
                          std::shared_ptr<MoEOverlayParticipantResidency> endpoint = {})
                : epoch_(epoch), initial_epoch_(epoch), participant_(participant), layer_(layer),
                  source_(std::move(source)), family_(std::move(family)),
                  endpoint_(std::move(endpoint))
            {
            }
            uint64_t epoch_,initial_epoch_;
            int participant_,layer_;
            std::shared_ptr<const ExpertShardSourceSelection> source_;
            std::shared_ptr<const MoEOverlayFragmentFamily> family_;
            std::shared_ptr<MoEOverlayParticipantResidency> endpoint_;
            MoEOverlayParticipantBankLease bank_; // Cold frames do not pin an initial RCU slot.
        };

        /**
         * @brief One layer selection read from an installed initial bank.
         *
         * This value is setup-only evidence of physical prepared-weight
         * publication. It is deliberately derived from the immutable bank,
         * not reconstructed from the desired owner map, so parity campaigns
         * can distinguish a correct plan from a correctly materialized plan.
         */
        struct InitialBankExpertSelection
        {
            /** Stable overlay-wide participant that owns this physical bank. */
            int participant_id = -1;
            /** Exact backend device on which the prepared bank was published. */
            DeviceId device = DeviceId::invalid();
            /** Integer-priority tier containing @ref participant_id. */
            int tier_idx = -1;
            /** Number of whole-expert participants sharing that exact tier. */
            int tier_participant_count = 0;
            /** Main-model or retained sidecar layer represented by the bank. */
            int layer_idx = -1;
            /** Sorted logical expert IDs proven resident in the immutable bank. */
            std::vector<int> expert_ids;
            /**
             * Whether the installed resident mask exactly equals the frozen
             * owner map for this participant and layer.
             *
             * This is stronger than classifying the IDs as contiguous: a
             * typed initial-order override may deliberately make ordinal
             * ownership non-contiguous while still installing the exact
             * planner-authorized bank.
             */
            bool matches_frozen_owner_map = false;
            InitialOwnershipKind ownership_kind = InitialOwnershipKind::WholeExperts; ///< Fragment IDs are not whole-expert duplicates.
        };

        /**
         * @brief Exact process-local initial-bank publication deficit.
         *
         * Missing layers identify preparation/finalization that never supplied
         * a canonical prepared engine set. An empty @ref missing_layers with
         * @ref publication_pending set means every layer was registered but
         * the endpoint still has no immutable bank for the initial epoch; that
         * state is a publication/lifecycle defect rather than a graph omission.
         */
        struct IncompleteInitialBank
        {
            int participant_id = -1;
            DeviceId device;
            std::vector<int> missing_layers;
            bool publication_pending = false;
        };

        /** @brief Immutable topology and initial publication identity. */
        struct Config
        {
            MoEExpertOwnerMap owner_map;
            std::vector<int> local_participant_ids;
            int num_layers = 0;
            int num_experts = 0;
            uint64_t initial_epoch = 0;
            std::size_t retained_epoch_capacity = 2;
            /** Enable exact service evidence on every process-local endpoint. */
            bool collect_economy_service_measurements = false;
            /**
             * Frozen projected preparation, when fixed down slices are used.
             * Absence retains complete-expert placement. Every local layer is
             * authenticated from this plan before an endpoint can be created;
             * payload arrival cannot change the endpoint's projection family.
             */
            std::shared_ptr<const MoEExpertOverlayPreparationPlan> projection_preparation;
            /** First global model layer owned by all endpoints in this registry. */
            int first_model_layer = 0;
            ModelContextId original_model; ///< Actual production context identity; zero component-only banks grant no prepared-source use.
        };

        /**
         * @brief Create every process-local endpoint and its expected initial mask.
         * Relay-only ranks may supply no local participant ids; their registry
         * is vacuously ready while still preserving the process-wide typed
         * topology contract.
         *
         * @throws std::invalid_argument For incomplete geometry or invalid ids.
         */
        explicit MoEOverlayParticipantResidencyRegistry(Config config);

        MoEOverlayParticipantResidencyRegistry(
            const MoEOverlayParticipantResidencyRegistry &) = delete;
        MoEOverlayParticipantResidencyRegistry &operator=(
            const MoEOverlayParticipantResidencyRegistry &) = delete;

        /**
         * @brief Register one graph-resolved initial layer for an endpoint.
         *
         * The supplied mask must equal the canonical owner map. Resident
         * experts require complete shared payloads and non-residents require
         * empty payloads. Once every layer with resident experts is registered,
         * the complete initial bank is installed atomically in that endpoint.
         * Repeated cached-graph registration is accepted only for identical
         * engine identities.
         *
         * @return true on first or identical idempotent registration.
         */
        bool registerInitialLayer(
            int participant_id,
            int layer_idx,
            const std::vector<bool> &resident_mask,
            const std::vector<MoEOverlayPreparedExpertPayload> &experts,
            std::string *error = nullptr);

        /**
         * @brief Bind one retained layer to its canonical already-prepared payloads.
         * @param registry Model-owned participant-scoped expert engine authority.
         * @param layer_idx Exact global source layer within the frozen interval.
         * @param error Optional missing membership/payload/publication diagnostic.
         * @return True after every local participant's exact mask and engine
         * lifetimes have been authenticated and idempotently registered.
         * @note Constructs setup metadata without preparing, allocating, or
         * replacing weight backing. Other layers
         * may remain unpublished until complete setup finalization.
         */
        bool registerInitialLayerFromPreparedRegistry(
            const ExpertGemmRegistry &registry, int layer_idx,
            std::string *error = nullptr);

        /**
         * @brief Complete the initial banks from the model-owned engine registry.
         *
         * This is the sole setup-time completion transition for process-local
         * physical residency. It walks the frozen owner map in deterministic
         * layer/participant order, resolves exact shared engine lifetimes, and
         * feeds them through @ref registerInitialLayer. Layers already supplied
         * by graph construction are identity-checked idempotently; dormant
         * retained graph-family layers are materialized without executing or
         * capturing that graph family.
         *
         * The method performs no fallback preparation and never fabricates an
         * engine. Missing or inconsistent prepared entries fail startup with a
         * participant/layer diagnostic.
         *
         * @param registry Model-owned registry containing the frozen prepared
         *        engine set for every local participant.
         * @param error Optional exact rejection diagnostic.
         * @return True only when every process-local initial bank has completed
         *         its one-way publication transition.
         */
        bool finalizeInitialBanksFromPreparedRegistry(
            const ExpertGemmRegistry &registry,
            std::string *error = nullptr);

        /**
         * @brief Publish one complete initial Expert fragment bank before any graph borrows a layer.
         * @param registry Same original model-owned prepared source registry.
         * @param original_model Exact original model identity.
         * @param participant_id Canonical local cohort member.
         * @param error Precise source, completeness or retired-publication diagnostic.
         * @return True after every real layer is installed, or on authenticated live re-entry.
         * @note First entry validates all layers before one bank publication. Completed entry
         * never replays source loading, rescans every engine or resurrects a retired initial epoch.
         */
        bool registerInitialJointBank(const ExpertGemmRegistry &registry,
                                         ModelContextId original_model, int participant_id,
                                         std::string *error = nullptr);
        /**
         * @brief Obtain immutable cold declaration metadata for an original joint layer.
         * @param participant_id Exact local cohort member.
         * @param layer_idx Original model-global layer within the retained interval.
         * @return Cold declaration; acquireInitialConstruction()/acquireEpoch() must borrow actual
         * engines.
         * @throws std::invalid_argument For a foreign participant/layer.
         * @throws std::logic_error For an original layer not yet published.
         */
        std::shared_ptr<const JointLayer> initialJointLayer(int participant_id,
                                                                  int layer_idx) const;
        /**
         * @brief Resolve a declaration or an exact later installed packet epoch.
         * @param participant_id Exact local cohort member.
         * @param layer_idx Original model-global layer.
         * @param actual_epoch Actual packet epoch, at least the configured initial epoch.
         * @return Cold declaration for the initial epoch, or a reader-owning later bank view.
         * @throws std::invalid_argument For a foreign coordinate or epoch below the initial epoch.
         * @throws std::logic_error For an unpublished, absent or retired bank.
         */
        std::shared_ptr<const JointLayer> jointLayer(int participant_id, int layer_idx,
                                                           uint64_t actual_epoch) const;
        /**
         * @brief Issue a fragment arrival only from this live original source and candidate cohort.
         * @param candidate Existing candidate placement epoch, retaining original fixed cohort/cuts.
         * @param participant_id Exact local canonical CPU/GPU cohort member.
         * @param layer_idx Original model layer.
         * @param expert_id Original logical expert assigned to that candidate member.
         * @param error Exact foreign source, cohort, scope or candidate-membership rejection.
         * @return Closed arrival retaining the original preparation; no payload is ready yet.
         */
        std::shared_ptr<MoEOverlayPreparedExpertArrival> prepareJointArrival(
            const MoEOverlayResidencySnapshot& candidate,int participant_id,int layer_idx,int expert_id,
            std::string* error=nullptr) const;
        /**
         * @brief Issue an unready Expert fragment destination for a genuine shadow calibration edge.
         * @param transaction Original validated unpublishable EconomyCalibration transaction.
         * @param migration_index Exact logical edge in that original transaction.
         * @param participant_id Original local destination member, never a scalar cohort alias.
         * @param error Optional source/family/edge rejection diagnostic.
         * @return Unready arrival with actual fixed geometry, or null on rejection.
         * @note This does not assign live ownership, install a bank or publish an epoch.
         */
        std::shared_ptr<MoEOverlayPreparedExpertArrival> prepareJointCalibrationArrival(
            const MoEOverlayResidencyTransaction &transaction, std::size_t migration_index,
            int participant_id, std::string *error = nullptr) const;

        /**
         * @brief Issue an unready arrival from an exact installed fragment-bank borrow.
         * @param bank Retained original endpoint node; caller keeps this borrow through copy/drain.
         * @param participant_id Exact local original cohort member.
         * @param layer_idx Original model-global layer present in the installed bank.
         * @param expert_id Original resident expert whose physical source is retained by the borrow.
         * @param error Precise source, node, family or membership rejection.
         * @return Unready arrival bound to the installed epoch, never a global publication permit.
         *
         * An installed candidate may remain globally unpublished. The terminal caller must
         * separately authenticate its selected/current snapshot before publication. Keeping
         * one caller-owned bank borrow for the complete copy wave avoids per-expert readers.
         */
        std::shared_ptr<MoEOverlayPreparedExpertArrival> prepareJointArrivalFromInstalledBank(
            const MoEOverlayParticipantBankLease &bank, int participant_id, int layer_idx,
            int expert_id, std::string *error = nullptr) const;
        /** @return Whether this registered endpoint is a typed Joint-fragment participant. */
        bool isJointParticipant(int participant_id)const noexcept;

        /** @return Existing process-local RCU endpoint, or null if nonlocal; each layer retains its checked whole or fragment arm. */
        [[nodiscard]] std::shared_ptr<MoEOverlayParticipantResidency>
        endpoint(int participant_id) const;

        /** @return Sorted process-local participant ids. */
        [[nodiscard]] std::vector<int> localParticipantIds() const;

        /** @return Frozen projection preparation, or null for complete-expert ownership. */
        [[nodiscard]] const std::shared_ptr<const MoEExpertOverlayPreparationPlan> &projectionPreparation() const noexcept
        { return config_.projection_preparation; }

        /**
         * @return Whether every process-local initial bank completed its
         *         one-way publication transition.
         *
         * Completion remains true after maintenance retires the initial epoch;
         * this is setup certification, not a claim that epoch is still live.
         */
        [[nodiscard]] bool allInitialBanksReady() const noexcept;

        /**
         * @brief Authenticate immutable prepared sources after their native readers retire.
         * @param registry The original model-owned engine registry.
         * @return Exact count of authenticated resident expert payloads.
         * @throws std::logic_error for missing banks, changed masks or replaced engine identities.
         *
         * This checks scoped handles and projection metadata only. It performs
         * no device operation or payload read. Callers must select the immutable
         * prepared-source contract (native transfer directory or authenticated
         * NoPeer geometry) and retire its producers first; this method cannot
         * certify recycled physical-fabric payload bytes.
         */
        [[nodiscard]] std::size_t verifyImmutablePreparedSources(const ExpertGemmRegistry &registry) const;

        /**
         * @brief Snapshot expert selections from every installed initial bank.
         *
         * Results are ordered by participant and then layer. The method is a
         * setup/diagnostic boundary and may allocate; inference never calls it.
         * Each returned selection comes from a retained immutable bank lease,
         * proving that setup finalization published complete prepared engines
         * for the corresponding resident mask.
         *
         * @return Process-local physical selections in deterministic order.
         * @throws std::logic_error If any initial bank is not yet installed or
         *         an installed bank no longer has the configured geometry.
         */
        [[nodiscard]] std::vector<InitialBankExpertSelection>
        initialBankExpertSelections() const;

        /**
         * @brief Describe every process-local initial bank that is not ready.
         *
         * The result is sorted by participant id so startup failures remain
         * deterministic across unordered-map implementations.  This method is
         * diagnostic-only and does not publish, repair, or otherwise mutate a
         * partially assembled bank.
         *
         * @return Structured participant and layer deficits.
         */
        [[nodiscard]] std::vector<IncompleteInitialBank>
        incompleteInitialBanks() const;

        /**
         * @brief Install one local participant's immutable device snapshot.
         * @param participant_id Exact process-local participant identity.
         * @param rows Complete layer-ordered cumulative service totals.
         * @param error Optional rejection diagnostic.
         * @return True when the endpoint accepted the complete snapshot.
         */
        [[nodiscard]] bool importDeviceServiceMeasurements(
            int participant_id,
            const std::vector<MoEOverlayParticipantLayerServiceTotals> &rows,
            std::string *error = nullptr);

        /**
         * @brief Try to gather coherent service totals from all local endpoints.
         *
         * The result is sorted by participant then layer. A busy endpoint
         * causes an immediate false result with an empty output; maintenance
         * retries instead of contending with inference.
         */
        [[nodiscard]] bool trySnapshotServiceMeasurements(
            std::vector<MoEOverlayParticipantLayerServiceTotals> *output) const;

        /** @return Canonical initial residency epoch. */
        [[nodiscard]] uint64_t initialEpoch() const noexcept
        {
            return config_.initial_epoch;
        }

        /**
         * @return Immutable setup ownership used to authenticate initial banks.
         * This is the initial epoch's identity, never the live device placement.
         * Stage handoff checks it before graph construction or maintenance starts.
         */
        [[nodiscard]] const MoEExpertOwnerMap &initialOwnerMap() const noexcept;

    private:
        /**
         * @brief One-way bootstrap publication lifecycle for a local endpoint.
         *
         * `Completed` records that the canonical initial bank was published at
         * least once.  It deliberately remains completed after that epoch is
         * retired: later graph-cache materialization may validate the frozen
         * engine identities, but must never resurrect the bootstrap epoch.
         */
        enum class InitialPublicationState
        {
            Assembling,
            Completed,
        };

        friend class MoEOverlayPhysicalResidencyFabric;
        /**
         * @brief Issue an unready fragment for an already-begun device physical wave.
         * @param batch Exact durable batch retained by the physical ledger.
         * @param migration_index Original logical destination edge in that batch.
         * @param participant_id Exact local original destination member.
         * @param error Original source, family, geometry or wave rejection.
         * @return Original registry-issued receipt; no host bank or live ownership changes.
         *
         * Only the existing physical fabric may cross this infrastructure boundary.
         * Its ledger validates every source and destination before reservation and
         * accepts the completed receipts before the original device publication.
         */
        std::shared_ptr<MoEOverlayPreparedExpertArrival> prepareJointDeviceArrival(
            const MoEOverlayDevicePhysicalMovementBatch &batch, std::size_t migration_index,
            int participant_id, std::string *error) const;

        /**
         * @brief Issue a terminal compaction receipt from the retained physical inventory.
         * @param inventory Exact quiescent ledger snapshot retained throughout compaction.
         * @param key Original local source member/layer/expert coordinate.
         * @param error Missing source, family, epoch or original-context diagnostic.
         * @return Unready receipt bound to that physical epoch, never host RCU publication.
         */
        std::shared_ptr<MoEOverlayPreparedExpertArrival> prepareJointDeviceInventoryArrival(
            const MoEOverlayDevicePreparedPhysicalInventory &inventory,
            const MoEOverlayDevicePhysicalSlotKey &key, std::string *error) const;

        /**
         * @brief Authenticate original source metadata shared by device-wave and terminal receipts.
         * @param cohort Same original complete target retained by batch or physical source.
         * @param participant_id Original local GPU member.
         * @param layer Original model-global layer.
         * @param expert Logical expert received or compacted.
         * @param epoch Exact checked physical epoch of that caller-owned transaction.
         * @param error Original ownership or scope diagnostic.
         * @return Unready fixed-family receipt; caller retains its transaction/source proof.
         */
        std::shared_ptr<MoEOverlayPreparedExpertArrival> prepareJointPhysicalArrival(
            const std::shared_ptr<const MoEExpertShardCohort> &cohort,
            int participant_id, int layer, int expert, std::uint64_t epoch, std::string *error) const;

        struct EndpointAssembly
        {
            /** Closed fragment arm; no ordinary MoEOverlayPreparedExpertPayload is created. */
            std::optional<std::vector<std::shared_ptr<const JointLayer>>> joint_layers;
            std::shared_ptr<MoEOverlayParticipantResidency> endpoint;
            MoEOverlayParticipantResidencyBank initial_bank;
            std::vector<bool> registered_layers;
            InitialPublicationState publication_state =
                InitialPublicationState::Assembling;
        };

        /**
         * @brief Retain actual owners under the cold source mutex.
         * @param error Receives missing, expired or replaced-owner diagnostics.
         * @return Scoped actual owners, or no value; never creates a context.
         */
        std::optional<PreparedSourceUse> acquireOriginalPreparedSourceLocked(std::string *error) const;
        /**
         * @brief Reject substitution of the first successful registry producer.
         * @param registry Actual candidate registry object, never a key-equivalent substitute.
         * @param error Receives an exact original-producer mismatch diagnostic.
         * @return Whether the object matches; caller owns the cold source mutex.
         */
        bool acceptsPreparedRegistryLocked(const ExpertGemmRegistry &registry, std::string *error) const;
        /**
         * @brief Authenticate existing nonempty component banks before a model bind.
         * @param registry Actual model-owned registry used to resolve original scoped engines.
         * @param error Receives missing or foreign engine/control-block diagnostics.
         * @return True only when every published row matches; performs no publication.
         */
        bool authenticatePublishedPreparedSourceLocked(const ExpertGemmRegistry &,
                                                       std::string *) const;
        /**
         * @brief Validate/install one layer while the cold producer lock is held.
         * @param participant_id Exact local participant.
         * @param layer_idx Global model layer.
         * @param resident_mask Original owner-map selection.
         * @param experts Complete payload table for that selection.
         * @param error Receives publication/identity failures.
         * @return Whether the original initial bank is ready or identically reused.
         */
        bool registerInitialLayerImpl(int participant_id, int layer_idx,
                                      const std::vector<bool> &resident_mask,
                                      const std::vector<MoEOverlayPreparedExpertPayload> &experts,
                                      std::string *error);
        /**
         * @brief Construct/publish the one cold bank with the source mutex already held.
         * @param registry Authenticated original prepared registry.
         * @param model Same original model identity.
         * @param participant Canonical local cohort member.
         * @param error Precise incomplete or retired source diagnostic.
         * @return True only for a complete actual initial publication.
         */
        bool registerInitialJointBankImpl(const ExpertGemmRegistry &registry,
                                             ModelContextId model, int participant,
                                             std::string *error);

        Config config_;
        // Cold identity synchronization only, never a physical-byte/source ledger.
        mutable std::mutex prepared_source_mutex_;
        bool prepared_source_bound_ = false;
        std::weak_ptr<ModelContext> prepared_source_context_;
        std::weak_ptr<WeightManager> prepared_source_manager_;
        const ExpertGemmRegistry *prepared_source_registry_ = nullptr;
        mutable std::shared_mutex mutex_;
        std::unordered_map<int, EndpointAssembly> endpoints_;
    };
} // namespace llaminar2
