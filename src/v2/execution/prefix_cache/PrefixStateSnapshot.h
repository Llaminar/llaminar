/**
 * @file PrefixStateSnapshot.h
 * @brief Owned prefix lookup and persistent-state checkpoint contracts.
 *
 * Lookups retain the placement admission span alongside payload leases.
 * Checkpoints own their exact memory and readiness events so asynchronous
 * restore cannot outlive its sources or relabel state after expert movement.
 */
#pragma once

#include "backends/DeviceId.h"
#include "execution/prefix_cache/PrefixStorageBackend.h"
#include "execution/prefix_cache/PrefixPlacementEpochSpan.h"
#include "execution/prefix_cache/HostCacheAuxiliaryCheckpoint.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
    class Qwen4ExpReplicatedPLEPrefixOrigin;
    /**
     * @brief One immutable lookup cohort, resolved only after participant coordination.
     *
     * Selection owns RAM sources or immutable archive offsets, without hydrating
     * every historical recurrent image. A single chosen frontier seals the read
     * set; a second, different frontier is rejected instead of reusing a partial
     * materialization. Concrete tier ownership remains with PrefixStateCache.
     */
    class IPrefixLookupPayloadPlan
    {
    public:
        virtual ~IPrefixLookupPayloadPlan() = default;
        /**
         * @brief Select and retain the longest available authenticated block prefix.
         * @param fingerprint Model, geometry and policy namespace of the lookup.
         * @param parent_hash Stable identity of the preceding authenticated block.
         * @param block_index Logical block ordinal in the requested sequence.
         * @param token_start First token position covered by this block.
         * @param tokens Candidate block tokens, including a possible short tail.
         * @return Metadata without payload ownership, or no match.
         * @throws std::logic_error if selection has already been sealed.
         * @throws std::runtime_error if retained storage cannot be authenticated.
         */
        virtual std::optional<PrefixBlockHandle> selectLongest(
            uint64_t fingerprint, uint64_t parent_hash, int block_index,
            int token_start, const std::vector<int32_t> &tokens) = 0;
        /**
         * @brief Select the longest endpoint whose consumed RAM sections fit the tier.
         * @param selected Candidate chain in lookup order, possibly already shortened.
         * @return End token of the largest bounded restore window, or zero.
         */
        virtual int boundedTokenCount(const std::vector<PrefixBlockHandle> &selected) const = 0;
        /**
         * @brief Seal the coordinated block chain and materialize only its consumed sections.
         * @param selected Authenticated identities after every participant agrees on the frontier.
         * @return Owners for historical sequence rows and the complete final checkpoint.
         * @throws std::logic_error if identities or lifecycle differ from this cohort.
         * @throws std::invalid_argument if the selected working set exceeds the tier window.
         * @throws std::runtime_error if actual storage admission or a selected read fails.
         */
        virtual std::vector<PrefixBlockHandle> materialize(
            const std::vector<PrefixBlockHandle> &selected) = 0;
        /**
         * @brief Borrow the complete endpoint after that same frontier was materialized.
         * @param key Exact identity of the materialized endpoint.
         * @return Shared ownership of the complete terminal payload.
         * @throws std::logic_error for another frontier or an unmaterialized cohort.
         */
        virtual PrefixBlockHandle terminal(const PrefixCacheKey &key) const = 0;
        /**
         * @brief Retire row ownership across every lookup alias after restoration.
         * @param endpoint Selected terminal identity, or no identity for a cache miss.
         * @return Complete endpoint owner for harvest; an empty handle for a miss.
         * @throws std::logic_error if a nonempty frontier was never materialized or changed.
         */
        virtual PrefixBlockHandle retireForHarvest(std::optional<PrefixCacheKey> endpoint) = 0;
    };

    enum class PrefixStateProvenance
    {
        Unknown,
        PayloadCheckpoint,
        LogicalCheckpoint,
        DecodeEquivalent,
        VerifierPrefillRows,
        VerifierPrefillRowsDecodeEquivalent,
        SidecarDraftOnly,
    };

    const char *toString(PrefixStateProvenance provenance);
    bool isDecodeEquivalent(PrefixStateProvenance provenance);

    /**
     * @brief Typed terminal-block action selected at prefix harvest.
     *
     * A full prefix hit restores an immutable terminal archive and does not
     * mutate that prompt state before harvest. Replacing the same archive in
     * that case wastes D2H bandwidth and can temporarily require two physical
     * RAM allocations while the restore event still owns the admitted block.
     * Partial hits and incomplete terminal records must archive the newly
     * computed live state instead.
     */
    enum class PrefixTerminalHarvestDisposition
    {
        ArchiveLiveState,
        ReuseAdmittedArchive,
    };

    /**
     * @brief Archive boundaries required by the participant's live state.
     *
     * Attention blocks can reconstruct earlier boundaries independently.
     * Recurrent state cannot be rewound from a later image, so it also needs
     * a checkpoint before the mutable final prompt block.
     */
    enum class PrefixCheckpointPolicy
    {
        TerminalOnly,
        ReusableBoundary,
    };

    /**
     * @brief Opaque device-owned checkpoint of one KV cache sequence.
     *
     * The checkpoint contains backend-private canonical ring metadata, never
     * KV payload bytes and never a host mirror. @ref cache_depth identifies
     * the primary cache with -1 and shifted MTP cache N with N. The allocation
     * is retained through shared ownership so an asynchronous capture cannot
     * outlive or race reuse of its pool slot.
     */
    struct DeviceKVSequenceStateCheckpoint
    {
        int cache_depth = -1;
        int sequence_index = -1;
        int metadata_layer_count = 0;
        size_t bytes = 0;
        DeviceId device = DeviceId::invalid();

        /**
         * Canonical SequenceMetadata claim retained with the pooled storage.
         *
         * This member precedes the allocation owner deliberately: reverse
         * destruction frees VRAM before releasing its admitted byte claim.
         */
        std::shared_ptr<void> physical_memory_lease;
        std::shared_ptr<void> storage;
        std::shared_ptr<void> ready_event;

        void *data() const
        {
            return storage.get();
        }

        /** @return Exact native checkpoint metadata and original ownership/event identities. */
        bool operator==(const DeviceKVSequenceStateCheckpoint &) const = default;

        bool valid() const
        {
            return cache_depth >= -1 &&
                   sequence_index >= 0 &&
                   metadata_layer_count > 0 &&
                   bytes > 0 &&
                   device.is_gpu() &&
                   storage != nullptr &&
                   ready_event != nullptr;
        }
    };

    struct PrefixLookupResult
    {
        bool supported = false;
        bool cache_enabled = false;
        int cached_tokens = 0;
        int block_size = 0;
        uint64_t fingerprint_key = 0;
        PrefixPlacementEpochSpan placement_epochs;
        PrefixCheckpointPolicy checkpoint_policy = PrefixCheckpointPolicy::TerminalOnly;
        bool requires_terminal_hidden = true;
        bool requires_terminal_logits = true;
        bool has_terminal_hidden = false;
        bool has_terminal_logits = false;
        bool restore_model_runtime_state = true;
        bool restore_hybrid_state_for_suffix_prefill = false;
        std::string bypass_reason;
        std::vector<PrefixBlockHandle> blocks;
        /** Immutable tier-source cohort shared across coordinated clamps. */
        std::shared_ptr<IPrefixLookupPayloadPlan> payload_plan;

        bool hit() const { return supported && cached_tokens > 0 && !blocks.empty(); }

        /**
         * @brief Decide whether harvest can retain an exact terminal archive.
         *
         * The decision is purely about the admitted immutable payload. It
         * never probes mutable cache state and therefore cannot turn an old
         * lookup into a new authority. The caller must separately prove that
         * the same key remains installed under the admitted fingerprint.
         *
         * @param terminal_key Terminal block reconstructed from request bytes.
         * @param prompt_token_count Exact logical prompt width being harvested.
         * @return Reuse only for a complete full-hit terminal record.
         */
        PrefixTerminalHarvestDisposition terminalHarvestDisposition(
            const PrefixCacheKey &terminal_key,
            int prompt_token_count) const;

        /**
         * @brief Select one reusable recurrent checkpoint before the prompt tail.
         *
         * A chat template may replace the final generation marker on the next
         * turn. Save state at the preceding complete cache block while it is
         * live; a later recurrent image cannot reconstruct that state. The
         * boundary also respects an optional routed-prefill assignment window.
         * Exact hits, attention-only participants, and already restored
         * boundaries need no additional archive.
         *
         * @param prompt_token_count Complete incoming prompt length.
         * @param restored_tokens Actual boundary restored after coordination.
         * @param stable_segment_tokens Optional immutable routing-window width.
         * @return A boundary strictly between restored state and the prompt end.
         */
        std::optional<int> reusablePrefillCheckpoint(
            int prompt_token_count,
            int restored_tokens,
            int stable_segment_tokens = 0) const;

        /**
         * @brief Retain only payloads that can restore a boundary at or before a limit.
         *
         * Recurrent blocks without a state image cannot become terminal. When
         * an earlier checkpoint is selected, its own hidden/logit availability
         * describes the result; later terminal state cannot authenticate it.
         *
         * @param token_count Inclusive logical token-count limit from coordination.
         * @return Owned lookup with complete restorable blocks and terminal metadata.
         */
        PrefixLookupResult clampedTo(int token_count) const;

        /**
         * @brief Select archive admission after the coordinated restore consumed its block chain.
         *
         * Restoration owns its asynchronous source leases through the exact
         * completion event. Harvest needs only the selected terminal archive
         * to authenticate full-hit reuse; retaining every restored block here
         * would prevent physical eviction during a long conversation.
         *
         * @param restored_tokens Actual common boundary consumed by restoration, or zero on a miss.
         * @return Participant identity and terminal owner for harvest, without the restore chain.
         */
        PrefixLookupResult forHarvest(int restored_tokens) const;

        /**
         * @brief Borrow the complete chain for restoration, rejecting terminal-only harvest admission.
         * @return Original admitted restore sources, including all attention blocks.
         * @throws std::logic_error when this lookup has already become a harvest witness.
         */
        const std::vector<PrefixBlockHandle> &restoreBlocks() const;

        /**
         * @brief Resolve this selected restore chain through its immutable source cohort.
         * @return Owned payloads for this exact frontier; preceding blocks own rows only.
         * @throws std::logic_error for consumed harvest witnesses or a conflicting frontier.
         */
        std::vector<PrefixBlockHandle> materializeRestoreBlocks() const;

    private:
        /** @brief Payload ownership phase; harvest witnesses cannot reenter block restoration. */
        enum class PayloadPurpose { RestoreSources, HarvestWitness };
        PayloadPurpose payload_purpose_ = PayloadPurpose::RestoreSources;
    };

    /**
     * @brief Immutable publication frontiers selected before prefix computation.
     *
     * The request coordinator selects the common restored boundary once. Both
     * early storage preparation and later execution consume this same schedule,
     * so a participant cannot invent a different recurrent checkpoint.
     * Sparse checkpoints retain earlier causal prefixes when a client rewrites
     * history. Their geometric spacing bounds archive traffic logarithmically;
     * they are actual live states, never reconstructed from a later snapshot.
     */
    class PrefixHarvestSchedule final
    {
    public:
        /**
         * @brief Seal the existing admission's exact prefill checkpoint policy.
         * @param admission Coordinated, enabled participant lookup.
         * @param prompt_tokens Actual incoming prompt length.
         * @param restored_tokens Actual common restored boundary.
         * @param stable_segment_tokens Optional routed-prefill alignment.
         * @param shared_tokens Beginning that other conversations share, saved as it is; 0 for none.
         * @return Immutable reusable and terminal publication boundaries.
         * @throws std::invalid_argument for an invalid admission or token range.
         */
        static PrefixHarvestSchedule forPrefill(
            const PrefixLookupResult &admission, int prompt_tokens,
            int restored_tokens, int stable_segment_tokens = 0, int shared_tokens = 0);
        /** @return The checkpoint that other conversations share; 0 for none. */
        int sharedTokens() const noexcept { return shared_tokens_; }
        /** @return Exact final prompt frontier, never graph bucket capacity. */
        int promptTokens() const noexcept { return prompt_tokens_; }
        /** @return Strictly increasing live frontiers after restore and before the tail. */
        const std::vector<int> &reusableCheckpoints() const noexcept { return checkpoints_; }

    private:
        /** @brief Construct only after the factory authenticates every frontier. */
        PrefixHarvestSchedule(int prompt_tokens, std::vector<int> checkpoints, int shared_tokens)
            : prompt_tokens_(prompt_tokens), shared_tokens_(shared_tokens), checkpoints_(std::move(checkpoints)) {}
        int prompt_tokens_;
        int shared_tokens_;
        std::vector<int> checkpoints_;
    };

    /**
     * @brief Scheduler-owned identity for one live rollback checkpoint.
     *
     * A GPU checkpoint archives device-owned KV and recurrent state
     * asynchronously.  It must not rediscover the logical request cursor from
     * a host mirror because that mirror may legitimately lag a graph-captured
     * publication.  The request scheduler already owns the exact transaction
     * position, so it supplies that immutable control-plane fact alongside the
     * sequence being archived.
     *
     * The append limits describe the admitted transaction, not the retained
     * graph family's maximum width. Logical rollback preserves resident KV
     * bytes only while those appends cannot wrap over the archived prefix.
     * A later transaction must acquire its own checkpoint and append limits.
     *
     * The fields intentionally have invalid defaults so callers cannot obtain
     * a meaningful checkpoint by default construction.  Concrete runners must
     * reject a request unless @ref valid returns true.
     */
    /**
     * @brief Payload scope requested for a live prefix checkpoint.
     *
     * Complete checkpoints archive KV metadata, host auxiliary state, hybrid
     * recurrent state, and terminal hidden so full live-prefix rollback is
     * possible. TerminalHiddenOnly checkpoints are restricted to host-owned
     * grouped verifier lanes whose sidecar proves main-state preservation and
     * whose accepted-state publisher owns recurrent/KV publication; they capture
     * only cursor metadata, headroom checks, and the terminal hidden row, and
     * are structurally rejected by restoreLivePrefixState().
     */
    enum class PrefixCheckpointPayloadPolicy : uint8_t
    {
        Complete = 0,
        TerminalHiddenOnly = 1,
    };

    struct PrefixCheckpointCaptureRequest
    {
        int sequence_index = -1;
        int logical_cached_tokens = -1;
        int maximum_main_append_tokens = -1;
        int maximum_shifted_append_tokens = -1;
        PrefixCheckpointPayloadPolicy payload_policy =
            PrefixCheckpointPayloadPolicy::Complete;

        /**
         * @brief Whether the request names a cursor and explicit append bounds.
         */
        bool valid() const
        {
            return sequence_index >= 0 && logical_cached_tokens >= 0 &&
                   maximum_main_append_tokens >= 0 &&
                   maximum_shifted_append_tokens >= 0;
        }
    };

    struct PrefixStateSnapshot
    {
        PrefixStateSnapshot() = default;
        ~PrefixStateSnapshot() = default;
        PrefixStateSnapshot(const PrefixStateSnapshot &) = default;
        PrefixStateSnapshot &operator=(const PrefixStateSnapshot &) = default;
        PrefixStateSnapshot(PrefixStateSnapshot &&other) noexcept
        {
            swap(other);
        }
        PrefixStateSnapshot &operator=(PrefixStateSnapshot &&other) noexcept
        {
            if (this != &other)
            {
                PrefixStateSnapshot old;
                swap(old);
                swap(other);
            }
            return *this;
        }

        bool valid = false;
        bool logical_checkpoint = false;
        bool terminal_hidden_only = false;
        PrefixStateProvenance provenance = PrefixStateProvenance::Unknown;
        int cached_tokens = 0;
        MTPShiftedCacheOrigin mtp_shifted_origin=MTPShiftedCacheOrigin::SuccessorPairsOnly; ///< Authenticated cache coordinates retained across restore.
        std::vector<int> mtp_cached_tokens;
        std::vector<DeviceKVSequenceStateCheckpoint>
            device_sequence_state_checkpoints;
        /** Accepted CPU endpoint state; append-only pool banks remain in the canonical cache. */
        std::vector<HostCacheAuxiliaryCheckpoint> host_auxiliary_checkpoints;
        std::vector<PrefixBlockHandle> blocks;
        std::vector<PrefixBlockHandle> mtp_blocks;
        std::vector<PrefixStateSnapshot> participant_snapshots;
        /**
         * @brief Optional GPU event proving asynchronous snapshot payloads are ready.
         *
         * Logical MTP checkpoints can export recurrent/hybrid state into
         * device-resident payload buffers without synchronizing the host.  The
         * event lets later restores wait on the producing stream before they
         * import from that payload.  The producing runner also keeps a pending
         * copy of the same event so the next live-state mutation cannot
         * overwrite the source state while the snapshot copy is still queued.
         */
        std::shared_ptr<void> ready_event;
        void *ready_producer_stream = nullptr;
        DeviceId ready_device = DeviceId::invalid();
        bool ready_event_valid = false;

        /**
         * Actual process-local Rank rollback origin for fixed-head PLE only.
         * Durable disk/RAM prefix lookup uses its existing payload-plan authority
         * and never requires this process-local declaration. The origin retains
         * only these existing handles, not copies of device or host payloads.
         */
        std::shared_ptr<const Qwen4ExpReplicatedPLEPrefixOrigin> fixed_head_rollback_origin;

        /** @return Complete snapshot metadata/handle identity; payload bytes are never compared. */
        bool operator==(const PrefixStateSnapshot &) const = default;

        bool decodeEquivalent() const
        {
            return isDecodeEquivalent(provenance);
        }

        void swap(PrefixStateSnapshot &other) noexcept
        {
            using std::swap;
            swap(valid, other.valid);
            swap(logical_checkpoint, other.logical_checkpoint);
            swap(terminal_hidden_only, other.terminal_hidden_only);
            swap(provenance, other.provenance);
            swap(cached_tokens, other.cached_tokens);
            std::swap(mtp_shifted_origin,other.mtp_shifted_origin);
            mtp_cached_tokens.swap(other.mtp_cached_tokens);
            device_sequence_state_checkpoints.swap(
                other.device_sequence_state_checkpoints);
            host_auxiliary_checkpoints.swap(other.host_auxiliary_checkpoints);
            blocks.swap(other.blocks);
            mtp_blocks.swap(other.mtp_blocks);
            participant_snapshots.swap(other.participant_snapshots);
            ready_event.swap(other.ready_event);
            swap(ready_producer_stream, other.ready_producer_stream);
            swap(ready_device, other.ready_device);
            swap(ready_event_valid, other.ready_event_valid);
            fixed_head_rollback_origin.swap(other.fixed_head_rollback_origin);
        }
    };

    inline void swap(PrefixStateSnapshot &lhs, PrefixStateSnapshot &rhs) noexcept
    {
        lhs.swap(rhs);
    }

} // namespace llaminar2
