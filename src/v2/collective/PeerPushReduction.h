/**
 * @file PeerPushReduction.h
 * @brief Immutable layout and participant binding for small lossless peer reductions.
 *
 * Each block owns a fixed range in two inbox slots and its own device epoch.
 * Retained graphs with different row counts therefore share storage without
 * changing which block protects a byte. Storage belongs to the collective's
 * physical owner; this value object neither allocates nor keeps an admission
 * ledger. Membership is a device table, never a fixed-size GPU array.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
    /** @brief One original participant's uncached, peer-visible native storage. */
    struct PeerPushEndpoint
    {
        float *inbox = nullptr; ///< Two slots, each participant-major with fixed block ranges.
        std::uint64_t *flags = nullptr; ///< Cache-line-separated readiness epochs; self entries own progress.
    };

    /** @brief Checked, exact storage geometry independent of a particular model. */
    struct PeerPushLayout
    {
        static constexpr std::size_t threads = 256;
        static constexpr std::size_t elements_per_block = 4 * threads;
        static constexpr std::size_t flag_stride = 64 / sizeof(std::uint64_t);
        /** Last word of a progress line that the CUDA collectives write: word 0 is the epoch, this one acknowledges a broadcast. */
        static constexpr std::size_t acknowledgement_word = 1;

        /** Columns of one sum that two adjacent kernels transport inline, and how many such sums may be open at once (rows of a grouped forward). */
        static constexpr std::size_t inline_channel_columns = 4096;
        static constexpr std::size_t inline_channels = 64;

        std::size_t bank_elements = 0; ///< Whole fixed-block bank extent, never the transfer extent.
        std::size_t blocks = 0; ///< Retained progress lanes; launch only the selected row geometry.
        int participants = 0; ///< Original communicator membership, with no engine count cap.

        /**
         * @brief Construct overflow-checked storage for an admitted payload range.
         * @param maximum_elements Largest selected FP32 operation, including partial final tiles.
         * @param members Original communicator size, at least two.
         * @param resident_blocks Smallest simultaneous block capacity across original devices.
         * @return Geometry whose whole grid can reside, avoiding inter-GPU scheduling deadlock.
         * @throws std::invalid_argument For absent membership/work or insufficient residency.
         * @throws std::overflow_error For an unrepresentable physical extent.
         */
        static PeerPushLayout create(std::size_t maximum_elements, int members,
                                     std::size_t resident_blocks)
        {
            if (!maximum_elements || members < 2 || !resident_blocks)
                throw std::invalid_argument("Peer push requires work, original members and resident block capacity");
            const auto n = (maximum_elements - 1) / elements_per_block + 1;
            if (n > resident_blocks)
                throw std::invalid_argument("Peer push grid exceeds simultaneous participant residency");
            constexpr auto limit = std::numeric_limits<std::size_t>::max();
            if (n > limit / elements_per_block / sizeof(float) / 2 / std::size_t(members))
                throw std::overflow_error("Peer push inbox extent overflow");
            PeerPushLayout result{n * elements_per_block, n, members};
            if (result.inboxBytes() > limit - result.flagBytes() - result.endpointBytes())
                throw std::overflow_error("Peer push total extent overflow");
            return result;
        }

        /** @return Exact local two-slot inbox capacity; only live values cross a peer edge. */
        [[nodiscard]] std::size_t inboxBytes() const noexcept
        { return 2 * std::size_t(participants) * bank_elements * sizeof(float); }
        /** @return Exact local flag capacity; one writer owns each source/block line. */
        [[nodiscard]] std::size_t flagBytes() const noexcept
        { return std::size_t(participants) * blocks * flag_stride * sizeof(std::uint64_t); }
        /** @return Exact device pointer-table bytes for the original membership. */
        [[nodiscard]] std::size_t endpointBytes() const noexcept
        { return std::size_t(participants) * sizeof(PeerPushEndpoint); }
        /** @return Inline channels that fit into one inbox slot of @p bank_elements, at least one. An inline column is one 8-byte packet. */
        [[nodiscard]] static constexpr std::size_t inlineChannelsFor(std::size_t bank_elements) noexcept
        {
            const auto fit = bank_elements / 2u / inline_channel_columns;
            return fit < 1u ? 1u : fit < inline_channels ? fit : inline_channels;
        }
        /** @return Inline channels that fit into one inbox slot, at least one. An inline column is one 8-byte packet. */
        [[nodiscard]] std::size_t inlineChannels() const noexcept
        {
            return inlineChannelsFor(bank_elements);
        }
        /** @return Device bytes of one pointer table per inline channel. The first table is the original directory. */
        [[nodiscard]] std::size_t channelTableBytes() const noexcept
        { return inlineChannels() * endpointBytes(); }
        /** @return Smallest nonempty grid covering the exact captured operand. */
        [[nodiscard]] static constexpr std::size_t blocksFor(std::size_t elements) noexcept
        { return elements ? (elements - 1) / elements_per_block + 1 : 0; }
    };

    /** @brief Borrowed immutable graph identity; all pointed-to resources outlive its captures. */
    struct PeerPushBinding
    {
        const PeerPushEndpoint *endpoints = nullptr; ///< Device table in original communicator order.
        PeerPushLayout layout; ///< Exact admitted layout, common to all participants.
        const volatile std::uint32_t *abort = nullptr; ///< Borrowed original communicator abort observation.
        int rank = -1; ///< Original member index, never a physical GPU ordinal.
        int channels = 1; ///< Tables that follow each other at `endpoints`, one per inline channel.

        /**
         * @brief The binding of one row of a grouped inline sum.
         * Column c of row r uses the packets and the progress lane of column r * inline_channel_columns + c of a flat bank, so rows are open
         * at the same time and any other form of the push may follow on the same communicator.
         * @throws std::out_of_range For a row without a published table.
         */
        [[nodiscard]] PeerPushBinding channel(std::size_t row) const
        {
            if (!endpoints || row >= static_cast<std::size_t>(channels)) throw std::out_of_range("Peer push has no inline channel for this row");
            auto one = *this;
            one.endpoints += row * static_cast<std::size_t>(layout.participants);
            one.channels = 1;
            return one;
        }
    };

    /** @return Where inline channel @p row of a participant begins: its first packet and its first progress lane. */
    [[nodiscard]] constexpr PeerPushEndpoint inlineChannelEndpoint(PeerPushEndpoint original, std::size_t row) noexcept
    {
        constexpr std::size_t lanes = PeerPushLayout::inline_channel_columns / (2u * PeerPushLayout::threads);
        return {original.inbox + row * PeerPushLayout::inline_channel_columns * 2u, original.flags + row * lanes * PeerPushLayout::flag_stride};
    }

    /**
     * @brief Query this kernel's cold simultaneous block capacity on the current GPU.
     * @param capacity Host result; not an execution-state observation.
     * @return False on runtime/property failure. Never called during capture or replay.
     */
    bool rocmPeerPushResidentCapacity(std::size_t &capacity);

    /**
     * @brief Exact ROCm small-payload direct-push launch geometry for FP16/FP32ViaFP16 collectives.
     *
     * Small FP16 / FP32-via-FP16 allreduces (<= 32,768 elements) use 5-wave 320-thread
     * Mode 2 CTAs (2,560 FP16 elements/block = 5,120 bytes/block, 16B Half8 bursts),
     * fitting H=2,560 hidden-state allreduces into a single CTA with zero idle threads,
     * halving remote PCIe release flag atomics and eliminating inter-CTA straggler tail
     * skew while keeping exact ascending rank order. Single-shot FP32 allgathers
     * (`launchROCmPeerPushAllGatherFP32`) launch with Mode 1 geometry
     * (`PeerPushLayout::blocksFor(capacity_elements)` x 256 threads) and adapt
     * dynamically on device to whichever epoch lane is active (`Mode 1 +0` when
     * lossless FP32 allreduces are active, or `Mode 2 +5` with 1,280 floats/block
     * when FP16 / FP32-via-FP16 allreduces are active), eliminating both cross-GPU
     * Mode 1 <-> Mode 2 transition barriers on every decode token (`lm_head_allgather`
     * and the next token's `embedding_allreduce`) across BOTH FP32 and FP16 decode
     * modes. Because `ceil(elements / 1280) <= ceil(elements / 1024)` and
     * `ceil(elements / 2560) <= ceil(elements / 1024)`, every admitted layout owns
     * sufficient flag lanes for both Mode 1 and Mode 2.
     *
     * Lossless FP32 allreduces (`launchROCmPeerPushFP32`) stay in Mode 1
     * (`PeerPushLayout::blocksFor`, 256 threads x 4 floats = 1,024 elements/block).
     */
    inline constexpr std::size_t rocmPeerPushSmallThreads = 320u;
    inline constexpr std::size_t rocmPeerPushSmallElementsPerBlock = 8u * rocmPeerPushSmallThreads;
    inline constexpr std::size_t rocmPeerPushSmallMaxElements = 32768u;
    inline constexpr std::size_t rocmPeerPushAllGatherMode2ElementsPerBlock = 4u * rocmPeerPushSmallThreads;
    static_assert(rocmPeerPushAllGatherMode2ElementsPerBlock * sizeof(float) ==
                  rocmPeerPushSmallElementsPerBlock * 2u,
                  "Mode 2 FP32 AllGather and FP16 AllReduce must share exact per-block inbox byte boundaries");

    [[nodiscard]] constexpr std::size_t rocmPeerPushAllGather1ShotBlocksFor(std::size_t elements) noexcept
    {
        return elements ? (elements - 1u) / rocmPeerPushAllGatherMode2ElementsPerBlock + 1u : 0u;
    }

    [[nodiscard]] constexpr bool rocmPeerPushFP16UsesSmallDirect(
        const PeerPushLayout &layout, std::size_t elements) noexcept
    {
        if (!elements || elements > rocmPeerPushSmallMaxElements || layout.participants < 2)
            return false;
        const std::size_t small_blocks = (elements - 1u) / rocmPeerPushSmallElementsPerBlock + 1u;
        return small_blocks <= layout.blocks;
    }

    [[nodiscard]] constexpr std::size_t rocmPeerPushFP16BlocksFor(
        const PeerPushLayout &layout, std::size_t elements) noexcept
    {
        if (!elements) return 0u;
        if (rocmPeerPushFP16UsesSmallDirect(layout, elements))
            return (elements - 1u) / rocmPeerPushSmallElementsPerBlock + 1u;
        return PeerPushLayout::blocksFor(elements);
    }

    /**
     * @brief Enqueue one lossless FP32 direct-push collective on its exact stream.
     * @param binding Prepared original participant and storage identities.
     * @param input Local FP32 contribution; may alias output exactly.
     * @param output Result; inactive capacity remains unchanged.
     * @param live_rows Ordered device-owned equal row count, or null for fully active rows.
     * @param rows Exact retained transaction row geometry, not arena capacity.
     * @param columns FP32 values per row.
     * @param payload_bytes Optional device-only receipt of useful outgoing bytes.
     * @param metadata_bytes Optional device-only receipt of readiness writes.
     * @param stream Exact non-default producer/consumer stream.
     * @return Whether arguments and the launch were accepted; no alternative path on failure.
     */
    bool launchROCmPeerPushFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /**
     * @brief Enqueue one lossless FP32 rooted direct-push sum reduction on its exact stream.
     * @param binding Prepared original participant and storage identities.
     * @param input Local FP32 contribution; may alias output on root.
     * @param output Root destination; untouched on non-root participants.
     * @param root Original communicator index receiving the rank-ordered sum.
     * @param count Exact live FP32 element count (must fit admitted bank capacity).
     * @param stream Exact non-default producer/consumer stream.
     * @return Whether arguments and the launch were accepted.
     */
    bool launchROCmPeerPushReduceFP32(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream);

    /** @brief One 32-bit-aligned field inside a multi-field packed direct-push broadcast. */
    struct PeerPushPackedBroadcastField
    {
        const void *send_ptr = nullptr; ///< Source device buffer on root (may alias recv_ptr).
        void *recv_ptr = nullptr;       ///< Destination device buffer on every participant.
        std::uint32_t offset_words = 0; ///< Packed 32-bit word offset within the wire packet.
        std::uint32_t words = 0;        ///< Positive 32-bit word count for this field.
    };

    /**
     * @brief Bounded by-value packet collapsing up to 8 small 32-bit broadcasts into 1 launch.
     *
     * Used by pipeline metadata fanout (`Verifier` tok/pos/len, `CommittedState`,
     * `Condition`) so 3–7 separate fields cross a direct-P2P clique in one epoch
     * and one kernel launch without temporary device staging or host sync.
     */
    struct PeerPushPackedBroadcastPacket
    {
        static constexpr unsigned kMaxFields = 8u;
        static constexpr std::uint32_t kMaxTotalWords = 512u;
        PeerPushPackedBroadcastField fields[kMaxFields]{};
        std::uint32_t field_count = 0u;
        std::uint32_t total_words = 0u;
    };

    /**
     * @brief Enqueue one bit-exact 32-bit (FP32/INT32) rooted direct-push broadcast on its exact stream.
     *
     * Supports arbitrary positive element counts via 2-slot streaming reuse of the
     * existing per-block inbox slices without allocating extra device memory.
     *
     * @param binding Prepared original participant and storage identities.
     * @param input Root 32-bit-aligned source buffer; may alias output.
     * @param output Participant 32-bit-aligned destination buffer.
     * @param root Original communicator index broadcasting its buffer.
     * @param count Exact live 32-bit element count.
     * @param stream Exact non-default producer/consumer stream.
     * @return Whether arguments and the launch were accepted.
     */
    bool launchROCmPeerPushBroadcastFP32(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream);

    /**
     * @brief Enqueue one fused FP32->FP16->FP32 rooted direct-push broadcast on its exact stream.
     *
     * Converts root FP32 activations to FP16 on the fly, streams 2x fewer bytes over P2P
     * across the existing 2-slot inbox (arbitrary positive count, zero extra VRAM), and
     * writes the identical widened FP32(FP16(x)) bit pattern to output on BOTH root and
     * non-root participants so all ranks stay bit-identical and batch-invariant.
     */
    bool launchROCmPeerPushBroadcastFP32ViaFP16(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream);

    /** @brief Enqueue one bit-exact packed multi-field 32-bit ROCm direct-push broadcast. */
    bool launchROCmPeerPushBroadcastPacked(const PeerPushBinding &binding,
        const PeerPushPackedBroadcastPacket &packet, int root, void *stream);

    /**
     * @brief Enqueue one direct-push FP16 allreduce sum in ascending rank order.
     * @param binding Prepared original participant and storage identities.
     * @param input Local FP16 contribution; may alias output exactly.
     * @param output FP16 result; inactive rows remain unchanged.
     * @param live_rows Ordered device-owned equal row count, or null for fully active rows.
     * @param rows Exact retained transaction row geometry, not arena capacity.
     * @param columns FP16 values per row.
     * @param payload_bytes Optional device-only receipt of useful outgoing bytes.
     * @param metadata_bytes Optional device-only receipt of readiness writes.
     * @param stream Exact non-default producer/consumer stream.
     * @return Whether arguments and the launch were accepted.
     */
    bool launchROCmPeerPushFP16(const PeerPushBinding &binding, const void *input, void *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /**
     * @brief Enqueue one fused FP32->FP16->rank-ordered-sum->FP32 direct-push allreduce.
     *
     * Preserves the exact FP16 transport arithmetic (__float2half -> __hadd in
     * ascending rank order -> __half2float) in one single kernel launch without
     * separate cast kernels or FP16 scratch staging.
     *
     * @param binding Prepared original participant and storage identities.
     * @param input Local FP32 contribution; may alias output exactly.
     * @param output FP32 result; inactive rows remain unchanged.
     * @param live_rows Ordered device-owned equal row count, or null for fully active rows.
     * @param rows Exact retained transaction row geometry, not arena capacity.
     * @param columns FP32 values per row.
     * @param payload_bytes Optional device-only receipt of useful outgoing bytes.
     * @param metadata_bytes Optional device-only receipt of readiness writes.
     * @param stream Exact non-default producer/consumer stream.
     * @return Whether arguments and the launch were accepted.
     */
    bool launchROCmPeerPushFP32ViaFP16(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /**
     * @brief Enqueue one bit-exact FP32 direct-push allgather on its exact stream.
     *
     * Uses single-pass direct push when `rows * columns <= bank_elements` and
     * 2-slot streaming direct push for larger payloads (e.g. grouped verifier
     * vocabulary allgather). Preserves exact bit patterns (including raw/NaN bits),
     * keeps rank-major capacity bank stride `rows * columns`, writes only the
     * `[0, live * columns)` prefix per rank, and leaves inactive tails untouched.
     *
     * @param binding Prepared original participant and storage identities.
     * @param input Disjoint local FP32 shard (`rows * columns` floats).
     * @param output Disjoint rank-major FP32 destination (`participants * rows * columns` floats).
     * @param live_rows Ordered device-owned equal row count, or null for fully active rows.
     * @param rows Exact retained transaction row capacity.
     * @param columns FP32 values per row.
     * @param payload_bytes Optional device-only receipt of useful outgoing bytes (`(P-1) * live * columns * 4`).
     * @param metadata_bytes Optional device-only receipt of readiness writes.
     * @param stream Exact non-default producer/consumer stream.
     * @return Whether arguments and the launch were accepted; no alternative path on failure.
     */
    bool launchROCmPeerPushAllGatherFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /**
     * @brief Enqueue one ROCm rank-ordered FP32 row-sharded ReduceScatter (0-ULP vs PeerPushFP32).
     *
     * Partitions `[0, live)` contiguously across `P` ranks with `chunk = ceil(live / P)`.
     * Rank `r` receives exact ascending rank-order `0..P-1` sums for rows
     * `[min(live, r*chunk), min(live, (r+1)*chunk))` stored contiguously at `output[0..r_count)`.
     */
    bool launchROCmPeerPushReduceScatterRowsFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /**
     * @brief Enqueue one ROCm rank-ordered FP32->FP16->FP32 row-sharded ReduceScatter (0-ULP vs PeerPushFP32ViaFP16).
     */
    bool launchROCmPeerPushReduceScatterRowsFP32ViaFP16(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /**
     * @brief Enqueue one ROCm bit-exact uint32 contiguous row-sharded AllGather (`local[r_count, cols] -> global[live, cols]`).
     */
    bool launchROCmPeerPushAllGatherRowsFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /**
     * @brief Enqueue one ROCm bit-exact broadcast of global row `(live - 1)` from its dynamic owner rank to all ranks.
     *
     * Copies `trunk_shard[local_last, 0..trunk_cols)` -> `trunk_row0[0..trunk_cols)` and
     * optional `gates_shard[local_last, 0..gate_cols)` -> `gates_row0[0..gate_cols)`.
     */
    bool launchROCmPeerPushBroadcastLastRowFP32(const PeerPushBinding &binding,
        const float *trunk_shard, float *trunk_row0, std::size_t trunk_cols,
        const float *gates_shard, float *gates_row0, std::size_t gate_cols,
        const std::int32_t *live_rows, std::size_t rows,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /**
     * @brief Query the CUDA direct peer-push kernel's cold simultaneous block capacity on the current GPU.
     * @param capacity Host result; not an execution-state observation.
     * @return False on runtime/property failure. Never called during capture or replay.
     */
    bool cudaPeerPushResidentCapacity(std::size_t &capacity);

    /** @brief Enqueue one lossless CUDA FP32 direct-push allreduce on its exact stream. */
    bool launchCUDAPeerPushFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /** @brief Enqueue one lossless CUDA FP32 rooted direct-push sum reduction on its exact stream. */
    bool launchCUDAPeerPushReduceFP32(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream);

    /** @brief Enqueue one bit-exact 32-bit (FP32/INT32) CUDA rooted direct-push broadcast (arbitrary count) on its exact stream. */
    bool launchCUDAPeerPushBroadcastFP32(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream);

    /**
     * @brief Enqueue one fused CUDA FP32->FP16->FP32 rooted direct-push broadcast (arbitrary count) on its exact stream.
     *
     * Writes the exact widened FP32(FP16(x)) value on BOTH root and non-root participants
     * so every rank stays bit-identical and batch-invariant across M=1..512+ while halving
     * P2P wire bytes with zero extra VRAM.
     */
    bool launchCUDAPeerPushBroadcastFP32ViaFP16(const PeerPushBinding &binding, const float *input,
        float *output, int root, std::size_t count, void *stream);

    /** @brief Enqueue one bit-exact packed multi-field 32-bit CUDA direct-push broadcast. */
    bool launchCUDAPeerPushBroadcastPacked(const PeerPushBinding &binding,
        const PeerPushPackedBroadcastPacket &packet, int root, void *stream);

    /** @brief Enqueue one CUDA FP16 direct-push allreduce sum in exact ascending rank order. */
    bool launchCUDAPeerPushFP16(const PeerPushBinding &binding, const void *input, void *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /** @brief Enqueue one fused CUDA FP32->FP16->rank-ordered-sum->FP32 direct-push allreduce. */
    bool launchCUDAPeerPushFP32ViaFP16(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /**
     * @brief Enqueue one bit-exact CUDA FP32 direct-push allgather on its exact stream.
     *
     * Preserves exact 32-bit raw bit patterns (including NaNs and bit-packed integer
     * indices), maintains rank-major capacity stride `rows * columns`, writes only
     * `[0, live * columns)` per participant, and leaves inactive tails untouched.
     */
    bool launchCUDAPeerPushAllGatherFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /** @brief Enqueue one CUDA rank-ordered FP32 row-sharded ReduceScatter (0-ULP vs CUDAPeerPushFP32). */
    bool launchCUDAPeerPushReduceScatterRowsFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /** @brief Enqueue one CUDA rank-ordered FP32->FP16->FP32 row-sharded ReduceScatter (0-ULP vs CUDAPeerPushFP32ViaFP16). */
    bool launchCUDAPeerPushReduceScatterRowsFP32ViaFP16(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /** @brief Enqueue one CUDA bit-exact uint32 contiguous row-sharded AllGather (`local[r_count, cols] -> global[live, cols]`). */
    bool launchCUDAPeerPushAllGatherRowsFP32(const PeerPushBinding &binding, const float *input, float *output,
        const std::int32_t *live_rows, std::size_t rows, std::size_t columns,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);

    /** @brief Enqueue one CUDA bit-exact broadcast of global row `(live - 1)` from its dynamic owner rank to all ranks. */
    bool launchCUDAPeerPushBroadcastLastRowFP32(const PeerPushBinding &binding,
        const float *trunk_shard, float *trunk_row0, std::size_t trunk_cols,
        const float *gates_shard, float *gates_row0, std::size_t gate_cols,
        const std::int32_t *live_rows, std::size_t rows,
        unsigned long long *payload_bytes, unsigned long long *metadata_bytes, void *stream);
}
