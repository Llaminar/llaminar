/**
 * @file MoEOverlayNodeLocalRouteExchangeABI.h
 * @brief Fixed-width ABI for sparse canonical-route exchange within one node.
 *
 * A continuation domain may contain several accelerators while routed experts
 * are assigned whole to exactly one participant.  A dense reduce of every
 * `[row, route, hidden]` slot therefore transports mostly zeroes.  This ABI
 * describes a single-producer/single-consumer lane that publishes only the
 * original router slots assigned to one non-root participant through mapped
 * node-local memory.  The root consumes those slots in original router order,
 * selecting local device memory for its own routes and mapped memory only for
 * peer routes.
 *
 * The control words are monotonic and device-owned.  The producer is the sole
 * writer of `produced_epoch`; the root is the sole writer of `consumed_epoch`.
 * A producer never overwrites the one reusable payload bank until the prior
 * epoch has been consumed.  This is safe because the following dense
 * continuation publication prevents a participant from entering the next MoE
 * layer before the root has acknowledged the current layer.  No host shadow,
 * callback, stream synchronization, or replay-time topology decision exists.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD __host__ __device__
#else
#define LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD
#endif

namespace llaminar2
{
    /**
     * Route slots of the one-CTA forms for a serving session: eight requests with up to eight routes each.
     * A layer of a graph may have eight kernels, and the forms with an acquire and a release of their own need three here.
     */
    inline constexpr std::size_t kCUDASessionDecodeRouteSlots = 64u;

    /** Binary identity of a node-local canonical-route lane (`NLRE`). */
    inline constexpr std::uint32_t kMoENodeLocalRouteExchangeMagic =
        0x45524c4eu;

    /** Current binary layout version. */
    inline constexpr std::uint32_t kMoENodeLocalRouteExchangeVersion = 1u;

    /** Terminal monotonic value that releases a peer wait after a fatal fault. */
    inline constexpr std::uint64_t kMoENodeLocalRouteExchangeAbortEpoch =
        std::numeric_limits<std::uint64_t>::max();

    /**
     * @brief High-bit flags encoded in per-slot `slot_epochs[slot]` words under FixedPoint32Adaptive16.
     *
     * Low 62 bits hold the monotonic publication epoch (`1 .. (1<<62)-1`).
     * - `kMoENodeLocalSlotEpochWideBit` (bit 63): payload holds `d_model` `int32_t` values (`10 KB`)
     *   rather than compact `int16_t` (`5 KB`).
     * - `kMoENodeLocalSlotEpochFoldedZeroBit` (bit 62): this peer-owned slot's contribution was
     *   already pre-folded into an earlier owned slot for the same row (`owned[0]`) in exact
     *   commutative/associative `int32_t` arithmetic; no payload bytes were written and consumers
     *   skip reading `route_payload` for this slot (exact zero contribution, `0-ULP` identical).
     */
    inline constexpr std::uint64_t kMoENodeLocalSlotEpochWideBit = (std::uint64_t{1} << 63u);
    inline constexpr std::uint64_t kMoENodeLocalSlotEpochFoldedZeroBit = (std::uint64_t{1} << 62u);
    /**
     * @brief Bit 61: ContinuationCohort prefill (`M > 16`) peer row (`route_payload` and, when
     *        present, `shared_payload`) is packed as contiguous `FP16` (`2 B/elem`, 2x less PCIe
     *        traffic) matching FP16 TP allreduce/broadcast transport. Decode/MTP (`M <= 16`) and
     *        `--tp-allreduce-precision fp32` never set this bit and stay strictly FP32 (`0-ULP`).
     */
    inline constexpr std::uint64_t kMoENodeLocalSlotEpochFP16Bit = (std::uint64_t{1} << 61u);
    /**
     * @brief Bit 60: ContinuationCohort prefill (`M > 16`) peer row in `route_payload` already
     *        fuses `routed_p + gate(row) * shared_p` in contiguous FP16 (`2 B/elem`, 4x less PCIe
     *        traffic vs FP32 separate payloads), eliminating `shared_payload` writes/reads on
     *        peers and root. Never set for decode/MTP (`M <= 16`) or `--tp-allreduce-precision fp32`.
     */
    inline constexpr std::uint64_t kMoENodeLocalSlotEpochCombinedFP16Bit = (std::uint64_t{1} << 60u);
    inline constexpr std::uint64_t kMoENodeLocalSlotEpochFlagsMask =
        kMoENodeLocalSlotEpochWideBit | kMoENodeLocalSlotEpochFoldedZeroBit |
        kMoENodeLocalSlotEpochFP16Bit | kMoENodeLocalSlotEpochCombinedFP16Bit;

    /** Device-visible semantic state of one producer-to-root lane. */
    enum class MoENodeLocalRouteExchangeState : std::uint32_t
    {
        Ready = 1u, ///< Immutable topology is installed and no fault is present.
        Aborted = 2u, ///< The lane cannot be reused; peers must drain and fail.
    };

    /** Device-visible failure classification for one lane. */
    enum class MoENodeLocalRouteExchangeCode : std::uint32_t
    {
        Success = 0u,
        InvalidControl = 1u,
        EpochOverflow = 2u,
        RouteAssignmentMismatch = 3u,
        PeerAborted = 4u,
    };

    /**
     * @brief Shared cache-line-isolated ownership and progress record.
     *
     * Immutable fields are written once before either endpoint graph is built.
     * Mutable ownership is explicit: only the producer writes `produced_epoch`,
     * only the root writes `consumed_epoch`, and either endpoint may atomically
     * publish the first terminal failure into `state`/`code`.
     */
    struct alignas(64) MoENodeLocalRouteLaneControl
    {
        std::uint32_t magic = kMoENodeLocalRouteExchangeMagic;
        std::uint32_t version = kMoENodeLocalRouteExchangeVersion;
        std::int32_t producer_participant = -1;
        std::int32_t root_participant = -1;
        std::uint32_t route_capacity = 0u;
        std::uint32_t d_model = 0u;
        std::uint32_t state = static_cast<std::uint32_t>(
            MoENodeLocalRouteExchangeState::Ready);
        std::uint32_t code = static_cast<std::uint32_t>(
            MoENodeLocalRouteExchangeCode::Success);
        std::uint64_t produced_epoch = 0u;
        std::uint64_t consumed_epoch = 0u;
        std::uint64_t failed_epoch = 0u;
        std::uint64_t reserved = 0u;
    };

    static_assert(
        sizeof(MoENodeLocalRouteLaneControl) == 64u,
        "node-local route control must occupy one cache line");
    static_assert(
        std::is_trivially_copyable_v<MoENodeLocalRouteLaneControl>);

    /**
     * @brief One peer lane as addressed from an exact GPU endpoint.
     *
     * The same host allocation can have a different device virtual address on
     * every CUDA/HIP ordinal.  The fabric resolves those aliases once and puts
     * only endpoint-correct pointers in captured kernel descriptors.
     */
    struct MoENodeLocalRoutePeerDeviceBinding
    {
        MoENodeLocalRouteLaneControl *control = nullptr;
        std::uint64_t *slot_epochs = nullptr; ///< `[route_capacity]` publication tags.
        /** Producer-mapped rows or root-device staged rows, by endpoint role. */
        float *route_payload = nullptr;
        /** Exact mapped source alias used only by the root staging kernel. */
        const float *mapped_route_payload = nullptr;
        std::int32_t producer_participant = -1;
        std::uint32_t route_capacity = 0u;
        std::uint32_t d_model = 0u;
        /** Optional producer-mapped or direct-P2P root-VRAM shared-expert partial `[max_rows, d_model]`. */
        float *shared_payload = nullptr;
        /** Exact mapped source alias for root-side shared-expert reduction when non-P2P. */
        const float *mapped_shared_payload = nullptr;

        /** @return Whether every endpoint pointer and immutable scalar is valid. */
        [[nodiscard]] LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD constexpr bool
        valid() const noexcept
        {
            return control != nullptr && slot_epochs != nullptr &&
                   route_payload != nullptr && mapped_route_payload != nullptr &&
                   producer_participant >= 0 &&
                   route_capacity > 0u && d_model > 0u;
        }
    };

    /**
     * @brief Capture-stable final route-to-participant publication.
     *
     * Participant values are always local to the homogeneous continuation
     * domain represented by this channel. `-1` denotes an expert in another
     * ExpertOverlay domain; its contribution is intentionally folded by the
     * heterogeneous return protocol instead of this node-local exchange.
     *
     * Static, Dynamic, and LLEP differ only in how the upstream router/expert
     * transaction chooses these values. Every continuation-domain publisher
     * and reducer consumes this final local ledger verbatim. Overlay-wide
     * domain selection remains in the request-pinned placement bank; keeping
     * the two ID spaces explicit prevents reconstruction from stale setup-time
     * owner metadata.
     */
    struct MoEDomainRouteAssignmentLedger
    {
        /** Final continuation-domain participant, or `-1`, for every route slot. */
        const std::int32_t *participant_ids = nullptr;
        /** Number of route slots backed by @ref participant_ids. */
        std::uint32_t capacity = 0u;

        /**
         * @brief Validate this publication for one concrete graph invocation.
         * @param live_route_slots Number of route slots the consumer will read.
         * @return Whether the device pointer and declared capacity are complete.
         */
        [[nodiscard]] LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD constexpr bool
        validFor(std::uint32_t live_route_slots) const noexcept
        {
            return participant_ids != nullptr && live_route_slots > 0u &&
                   live_route_slots <= capacity;
        }
    };

    /**
     * @brief Authoritative source for routes outside the continuation domain.
     *
     * A negative entry in @ref MoEDomainRouteAssignmentLedger is meaningful,
     * not absent state. Portable inter-node returns are merged into the dense
     * output after the continuation-domain fold, whereas node-local mapped
     * returns first materialize the same original route slot in the root's
     * canonical bank. Encoding that distinction prevents the reducer from
     * guessing based on topology or pointer presence.
     */
    enum class MoEExternalCanonicalRouteSource : std::uint32_t
    {
        Unspecified = 0u, ///< Invalid graph construction state.
        DeferredDenseMerge = 1u, ///< Contribute exact zero; a later dense merge owns it.
        RootCanonicalRouteBank = 2u, ///< Read the materialized root canonical slot.
    };

    /** @brief Which original local participants contribute to an assigned route. */
    enum class MoENodeLocalRouteOwnership : std::uint32_t
    {
        ExclusiveParticipant = 0u, ///< Only the member named by the route assignment.
        ContinuationCohort = 1u, ///< Every member of the original continuation cohort.
    };

    /** @return Whether a launch encodes one of the original route ownership policies. */
    [[nodiscard]] LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD constexpr bool
    validMoENodeLocalRouteOwnership(MoENodeLocalRouteOwnership policy) noexcept
    {
        return policy == MoENodeLocalRouteOwnership::ExclusiveParticipant ||
               policy == MoENodeLocalRouteOwnership::ContinuationCohort;
    }

    /**
     * @brief Producer launch for sparse mapped route publication.
     *
     * `domain_assignment` is the final domain-local device publication used by
     * expert execution. A negative entry names a route owned by another overlay
     * domain; it is not an invalid global placement.
     * The publication kernel copies a route slot only when that ledger selects
     * this producer.
     */
    /** @brief Wire element precision for node-local peer route staging. */
    enum class MoENodeLocalRoutePayloadPrecision : std::uint32_t
    {
        FP32 = 0u,                   ///< Canonical FP32 route contributions (Decode / GroupedVerifier / default).
        FixedPoint32Adaptive16 = 1u, ///< Prefill-only placement-invariant exact fixed-point int32 (adaptive 16/32b wire).
    };

    struct MoENodeLocalRoutePublishLaunch
    {
        MoENodeLocalRoutePeerDeviceBinding lane{};
        const float *canonical_route_contributions = nullptr;
        MoEDomainRouteAssignmentLedger domain_assignment{};
        std::uint32_t live_route_slots = 0u;
        MoENodeLocalRouteOwnership ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant;
        MoENodeLocalRoutePayloadPrecision payload_precision = MoENodeLocalRoutePayloadPrecision::FP32;

        /** Counted CUDA cohort publications use live_route_slots as the checked
         * upper bound only. No assignment outside the current prefix is valid. */
        const std::int32_t *counted_rows = nullptr;
        std::uint32_t counted_top_k = 0u;
        /** The decode rows of a serving session: one CUDA CTA acquires, copies and releases, for up to kCUDASessionDecodeRouteSlots slots. */
        bool session_decode = false;

        /** @return Whether the fixed or device-counted producer launch is complete. */
        [[nodiscard]] LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD constexpr bool
        valid() const noexcept
        {
            return lane.valid() && canonical_route_contributions != nullptr &&
                   domain_assignment.validFor(live_route_slots) &&
                   validMoENodeLocalRouteOwnership(ownership) &&
                   live_route_slots <= lane.route_capacity &&
                   (counted_rows ? counted_top_k && live_route_slots % counted_top_k == 0u &&
                       ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
                       payload_precision == MoENodeLocalRoutePayloadPrecision::FP32 : counted_top_k == 0u) &&
                   (!session_decode || (!counted_rows && live_route_slots <= kCUDASessionDecodeRouteSlots &&
                       ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
                       payload_precision == MoENodeLocalRoutePayloadPrecision::FP32));
        }
    };

    /**
     * @brief Root launch for peer acquisition and canonical router-order fold.
     *
     * `peers` resides in root-device memory in ascending topology order.  Route
     * assignment, rather than completion timing, selects exactly one source
     * for each original slot.  Each output element has one writer and folds
     * routes `0..top_k-1` with explicit FP32 rounding.
     */
    struct MoENodeLocalRouteConsumeLaunch
    {
        const MoENodeLocalRoutePeerDeviceBinding *peers = nullptr;
        std::uint32_t peer_count = 0u;
        const float *root_canonical_route_contributions = nullptr;
        MoEDomainRouteAssignmentLedger domain_assignment{};
        MoEExternalCanonicalRouteSource external_route_source =
            MoEExternalCanonicalRouteSource::Unspecified;
        float *dense_output = nullptr;
        std::int32_t *validation_status = nullptr; ///< Root-device terminal status scalar.
        std::int32_t root_participant = -1;
        std::uint32_t physical_rows = 0u;
        std::uint32_t top_k = 0u;
        std::uint32_t d_model = 0u;
        MoENodeLocalRouteOwnership ownership = MoENodeLocalRouteOwnership::ExclusiveParticipant;
        const float *cohort_route_weights = nullptr; ///< Exact original-slot router factors for raw shard rows.
        std::uint32_t cohort_route_capacity = 0u; ///< Element extent of the router's published factor plane.
        const float *gated_shared_residual = nullptr; ///< Optional pre-gated shared expert row added after routed fold.
        MoENodeLocalRoutePayloadPrecision payload_precision = MoENodeLocalRoutePayloadPrecision::FP32;

        /** @return Whether the root owns an ordered FP32 reduction to the original
         * slots only. Router weights and dense output belong to the next grid. */
        [[nodiscard]] LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD constexpr bool
        validCohortSum(const float *slots) const noexcept
        {
            return slots == root_canonical_route_contributions && !dense_output && !gated_shared_residual &&
                ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
                payload_precision == MoENodeLocalRoutePayloadPrecision::FP32 &&
                !cohort_route_weights && !cohort_route_capacity && validSources();
        }

        /** @return Whether a complete dense fold can read each required factor. */
        [[nodiscard]] LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD constexpr bool
        valid() const noexcept
        {
            if (!dense_output || !validSources()) return false;
            const auto slots = static_cast<std::uint64_t>(physical_rows) * top_k;
            return ownership == MoENodeLocalRouteOwnership::ContinuationCohort
                ? cohort_route_weights && slots <= cohort_route_capacity
                : !cohort_route_weights && cohort_route_capacity == 0u;
        }

    private:
        /** @return Whether the peer acquire and source ledger cover this entire bucket. */
        [[nodiscard]] LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD constexpr bool
        validSources() const noexcept
        {
            if (peers == nullptr || peer_count == 0u ||
                root_canonical_route_contributions == nullptr ||
                validation_status == nullptr ||
                external_route_source ==
                    MoEExternalCanonicalRouteSource::Unspecified ||
                !validMoENodeLocalRouteOwnership(ownership) ||
                (ownership == MoENodeLocalRouteOwnership::ContinuationCohort &&
                    external_route_source != MoEExternalCanonicalRouteSource::RootCanonicalRouteBank) ||
                root_participant < 0 || physical_rows == 0u || top_k == 0u ||
                d_model == 0u)
            {
                return false;
            }
            const std::uint64_t slots =
                static_cast<std::uint64_t>(physical_rows) *
                static_cast<std::uint64_t>(top_k);
            return slots <= static_cast<std::uint64_t>(UINT32_MAX) &&
                   domain_assignment.validFor(
                       static_cast<std::uint32_t>(slots));
        }
    };

    /** Binary identity of the dense root-publication channel (`NLDP`). */
    inline constexpr std::uint32_t kMoENodeLocalDensePublicationMagic =
        0x50444c4eu;

    /** Current binary layout version of the dense publication records. */
    inline constexpr std::uint32_t kMoENodeLocalDensePublicationVersion = 1u;

    /** Device-visible lifecycle of the shared dense publication channel. */
    enum class MoENodeLocalDensePublicationState : std::uint32_t
    {
        Ready = 1u, ///< Immutable topology is installed and publication may run.
        Aborted = 2u, ///< A terminal peer/setup failure released every waiter.
    };

    /** Device-visible terminal result for dense publication progress. */
    enum class MoENodeLocalDensePublicationCode : std::uint32_t
    {
        Success = 0u,
        InvalidControl = 1u,
        EpochOverflow = 2u,
        PeerAborted = 3u,
    };

    /**
     * @brief Root-owned progress record for one reusable dense payload bank.
     *
     * The root is the sole writer of `produced_epoch`. A publication may reuse
     * the payload only after every peer acknowledgement equals that epoch. The
     * record occupies its own cache line so peer acknowledgement writes cannot
     * invalidate the root's hot progress word.
     */
    struct alignas(64) MoENodeLocalDensePublicationControl
    {
        std::uint32_t magic = kMoENodeLocalDensePublicationMagic;
        std::uint32_t version = kMoENodeLocalDensePublicationVersion;
        std::uint32_t state = static_cast<std::uint32_t>(
            MoENodeLocalDensePublicationState::Ready);
        std::uint32_t code = static_cast<std::uint32_t>(
            MoENodeLocalDensePublicationCode::Success);
        std::uint32_t peer_count = 0u;
        std::uint32_t d_model = 0u;
        std::uint64_t element_capacity = 0u;
        std::uint64_t produced_epoch = 0u;
        std::uint64_t failed_epoch = 0u;
        std::uint64_t reserved[2] = {};
    };

    static_assert(sizeof(MoENodeLocalDensePublicationControl) == 64u);
    static_assert(
        std::is_trivially_copyable_v<MoENodeLocalDensePublicationControl>);

    /**
     * @brief One peer-owned acknowledgement isolated on a cache line.
     *
     * `participant_id` is immutable setup identity. The named participant is
     * the sole live writer of `consumed_epoch`; the root only acquires it before
     * overwriting the shared payload bank.
     */
    struct alignas(64) MoENodeLocalDensePublicationPeer
    {
        std::int32_t participant_id = -1;
        std::uint32_t state = static_cast<std::uint32_t>(
            MoENodeLocalDensePublicationState::Ready);
        std::uint64_t consumed_epoch = 0u;
        /** Peer releases after publishing its exact combined_output VRAM VA & capacity. */
        std::uint64_t direct_p2p_ready_epoch = 0u;
        /** Root releases in ReturnFoldGate Phase 4 after Phase-3 P2P TX + system fence. */
        std::uint64_t direct_p2p_done_epoch = 0u;
        /** Exact capture-time GPU device VA of this peer's FP32 combined_output buffer. */
        std::uint64_t direct_p2p_dst_ptr = 0u;
        /** Admitted FP32 element capacity of `direct_p2p_dst_ptr`. */
        std::uint64_t direct_p2p_element_capacity = 0u;
        std::uint64_t reserved[2] = {};
    };

    static_assert(sizeof(MoENodeLocalDensePublicationPeer) == 64u);
    static_assert(
        std::is_trivially_copyable_v<MoENodeLocalDensePublicationPeer>);

    /**
     * @brief Root-VRAM mailbox slot (one per peer) for overlapped direct-P2P broadcast.
     *
     * Peer `p` writes `dst_ptr` and `element_capacity` via direct P2P and releases
     * `ready_epoch` directly into root VRAM; root polls `ready_epoch` locally in VRAM
     * with zero host-RAM PCIe round-trips on the live path. `done_shadow` is root-private
     * monotonic state stored in root VRAM.
     */
    struct alignas(64) MoENodeLocalDirectP2PRootMailboxSlot
    {
        std::uint64_t ready_epoch = 0u;
        std::uint64_t dst_ptr = 0u;
        std::uint64_t element_capacity = 0u;
        std::uint64_t done_shadow = 0u;
        std::uint64_t reserved[4] = {};
    };

    static_assert(sizeof(MoENodeLocalDirectP2PRootMailboxSlot) == 64u);
    static_assert(
        std::is_trivially_copyable_v<MoENodeLocalDirectP2PRootMailboxSlot>);

    /**
     * @brief Peer-VRAM mailbox (one per peer GPU) for overlapped direct-P2P broadcast.
     *
     * Root releases `done_epoch` directly into peer VRAM after Phase-3 P2P TX + grid.sync(),
     * strictly PCIe-ordered behind the payload writes; peer polls `done_epoch` locally in VRAM
     * with zero host-RAM PCIe reads on the live path.
     */
    struct alignas(64) MoENodeLocalDirectP2PPeerMailbox
    {
        std::uint64_t done_epoch = 0u;
        std::uint64_t local_ready_epoch = 0u;
        std::int32_t status_scratch = 0;
        std::uint32_t reserved0 = 0u;
        std::uint64_t reserved[5] = {};
    };

    static_assert(sizeof(MoENodeLocalDirectP2PPeerMailbox) == 64u);
    static_assert(
        std::is_trivially_copyable_v<MoENodeLocalDirectP2PPeerMailbox>);

    /** Role embedded in one endpoint's captured dense-publication binding. */
    enum class MoENodeLocalDensePublicationRole : std::uint32_t
    {
        RootProducer = 1u, ///< Publishes one dense matrix for every peer.
        PeerConsumer = 2u, ///< Imports that matrix and acknowledges its epoch.
    };

    /**
     * @brief Exact endpoint aliases for a captured root-to-peers publication.
     *
     * The root binding addresses the entire sorted peer array. A peer binding
     * additionally addresses only its own acknowledgement cache line. All
     * pointers are resolved through the endpoint's registration and may differ
     * numerically even though they refer to the same physical host pages.
     */
    struct MoENodeLocalDensePublicationDeviceBinding
    {
        MoENodeLocalDensePublicationControl *control = nullptr;
        MoENodeLocalDensePublicationPeer *peers = nullptr;
        MoENodeLocalDensePublicationPeer *local_peer = nullptr;
        float *payload = nullptr;
        std::int32_t participant_id = -1;
        std::int32_t root_participant = -1;
        std::uint32_t peer_count = 0u;
        std::uint64_t element_capacity = 0u;
        MoENodeLocalDensePublicationRole role =
            MoENodeLocalDensePublicationRole::PeerConsumer;
        /**
         * Root-VRAM direct-P2P mailbox pointer (nullptr unless bidirectional P2P is active).
         * RootProducer: array of `peer_count` slots in local VRAM.
         * PeerConsumer: direct-P2P pointer to this peer's slot `&root_slots[p]` in root VRAM.
         */
        MoENodeLocalDirectP2PRootMailboxSlot *direct_p2p_root_mailbox = nullptr;
        /**
         * Peer-VRAM direct-P2P mailbox pointer (PeerConsumer local VRAM only; nullptr on root).
         */
        MoENodeLocalDirectP2PPeerMailbox *direct_p2p_peer_mailbox = nullptr;
        /**
         * Root-VRAM array of `peer_count` device pointers to each peer's VRAM mailbox
         * (RootProducer local VRAM only; nullptr on peers).
         */
        MoENodeLocalDirectP2PPeerMailbox *const *direct_p2p_peer_mailboxes = nullptr;
        /**
         * Root-VRAM L2-cached scratch (`1 + 2 * peer_count` uint64_t, RootProducer only).
         */
        std::uint64_t *direct_p2p_root_scratch = nullptr;

        /** @return Whether every pointer, role, and immutable bound is valid. */
        [[nodiscard]] LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD constexpr bool
        valid() const noexcept
        {
            const bool role_valid =
                role == MoENodeLocalDensePublicationRole::RootProducer ||
                role == MoENodeLocalDensePublicationRole::PeerConsumer;
            const bool peer_pointer_valid =
                role == MoENodeLocalDensePublicationRole::RootProducer
                    ? local_peer == nullptr
                    : local_peer != nullptr;
            return control && peers && payload && participant_id >= 0 &&
                   root_participant >= 0 && peer_count > 0u &&
                   element_capacity > 0u && role_valid && peer_pointer_valid;
        }

        /** @return Whether this endpoint is the sole payload producer. */
        [[nodiscard]] LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD constexpr bool
        isRoot() const noexcept
        {
            return role ==
                   MoENodeLocalDensePublicationRole::RootProducer;
        }

        /** @return Whether bidirectional local-VRAM direct-P2P mailboxes are bound. */
        [[nodiscard]] LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD constexpr bool
        hasDirectP2PMailbox() const noexcept
        {
            if (!valid())
                return false;
            return isRoot()
                       ? (direct_p2p_root_mailbox != nullptr &&
                          direct_p2p_peer_mailboxes != nullptr &&
                          direct_p2p_root_scratch != nullptr)
                       : (direct_p2p_root_mailbox != nullptr &&
                          direct_p2p_peer_mailbox != nullptr);
        }
    };

    /**
     * @brief Fixed captured geometry for one dense publication invocation.
     *
     * Payload movement itself is lowered through TransferEngine between the
     * begin/finish kernels. Keeping element count here lets both endpoints
     * authenticate that the captured copy remains inside the setup envelope.
     */
    struct MoENodeLocalDensePublicationLaunch
    {
        MoENodeLocalDensePublicationDeviceBinding binding{};
        std::uint64_t element_count = 0u;

        /** @return Whether the invocation fits the immutable channel capacity. */
        [[nodiscard]] LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD constexpr bool
        valid() const noexcept
        {
            return binding.valid() && element_count > 0u &&
                   element_count <= binding.element_capacity;
        }
    };
} // namespace llaminar2

#undef LLAMINAR_MOE_NODE_LOCAL_ROUTE_HD
