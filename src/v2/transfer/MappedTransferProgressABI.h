/**
 * @file MappedTransferProgressABI.h
 * @brief Fixed-width node-local command ABI for retained GPU transfer epochs.
 *
 * ExpertOverlay maintenance publishes bounded copy/conversion commands into host pages
 * that are mapped into one local GPU. A retained graph checks those commands
 * at entry and after a host-authored work notification, copies every active
 * physical lane in parallel, and release-publishes one completion record per
 * lane. The ABI contains process-local device virtual addresses and is
 * therefore intentionally invalid for inter-node transport.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace llaminar2
{
    /** Immutable direction owned by a mapped-copy command. */
    enum class MappedTransferDirection : std::uint8_t
    {
        DeviceToHost = 0u, ///< Immutable residency into mapped staging.
        HostToDevice = 1u, ///< Mapped staging into inactive residency.
    };

    /** Binary identity of a mapped transfer-progress command (`MTPR`). */
    inline constexpr std::uint32_t kMappedTransferProgressMagic =
        0x5250544du;

    /** Version shared by commands, device claims, and completions. */
    inline constexpr std::uint32_t kMappedTransferProgressVersion = 3u;

    /** Work executed under the same immutable command and GPU completion lease. */
    enum class MappedTransferWorkKind : std::uint32_t
    {
        Bytes = 0u, ///< Move already-prepared bytes without a compute producer.
        PackedGpuToCpu = 1u, ///< Reformat GPU weights, then publish CPU bytes.
        PackedCpuToGpu = 2u, ///< Consume received CPU bytes into inactive GPU weights.
    };

    /** Fixed node-local parameter envelope; physical concurrency bounds its BOM. */
    inline constexpr std::size_t kMappedTransferWorkWords = 16u;

    /** @return Generation-bound low identity word for a command snapshot. */
    constexpr std::uint32_t mappedTransferProgressGenerationMagic(
        std::uint64_t generation) noexcept
    {
        return kMappedTransferProgressMagic ^
               static_cast<std::uint32_t>(generation);
    }

    /** @return Generation-bound high identity word for a command snapshot. */
    constexpr std::uint32_t mappedTransferProgressGenerationVersion(
        std::uint64_t generation) noexcept
    {
        return kMappedTransferProgressVersion ^
               static_cast<std::uint32_t>(generation >> 32u);
    }

    /** Device-authored terminal status for one command generation. */
    enum class MappedTransferProgressError : std::uint32_t
    {
        None = 0u,
        InvalidIdentity = 1u,
        InvalidAddress = 2u,
        InvalidByteCount = 3u,
        InvalidWork = 4u,
        InvalidPackedPointers = 5u, ///< Missing staging or native metadata planes.
        InvalidPackedGeometry = 6u, ///< Invalid dimensions, block count or direction.
        InvalidPackedExtent = 7u, ///< Bytes do not end on an admitted unit boundary.
        InvalidPackedPopulation = 8u, ///< Chunk exceeds the admitted unit population.
        InvalidPackedDispatch = 9u, ///< No converter for the immutable format tuple.
    };

    /** @return Stable terminal-receipt diagnostic; unknown status values fail closed. */
    inline constexpr const char *mappedTransferProgressErrorName(
        MappedTransferProgressError error) noexcept
    {
        switch (error)
        {
        case MappedTransferProgressError::None:
            return "none";
        case MappedTransferProgressError::InvalidIdentity:
            return "invalid command identity";
        case MappedTransferProgressError::InvalidAddress:
            return "invalid source or destination address";
        case MappedTransferProgressError::InvalidByteCount:
            return "invalid byte count";
        case MappedTransferProgressError::InvalidWork:
            return "invalid transfer work description";
        case MappedTransferProgressError::InvalidPackedPointers:
            return "invalid packed transfer staging or metadata pointers";
        case MappedTransferProgressError::InvalidPackedGeometry:
            return "invalid packed transfer dimensions, units or direction";
        case MappedTransferProgressError::InvalidPackedExtent:
            return "invalid packed transfer encoded byte boundary";
        case MappedTransferProgressError::InvalidPackedPopulation:
            return "invalid packed transfer chunk population";
        case MappedTransferProgressError::InvalidPackedDispatch:
            return "invalid packed transfer format dispatch";
        }
        return "unknown transfer error";
    }


    /** Device word of one epoch: does an inference graph that carries a transfer service run right now? */
    enum class MappedTransferWakeState : std::uint64_t
    {
        InferenceActive = 0u, ///< Root opened the service interval.
        InferenceComplete = 1u, ///< Primary graph terminal closed the interval.
    };

    /** @return Whether a wake generation carries the primary terminal bit. */
    constexpr bool mappedTransferWakeIsComplete(std::uint64_t value) noexcept
    {
        return (value & static_cast<std::uint64_t>(
            MappedTransferWakeState::InferenceComplete)) != 0u;
    }

    /** Explicit graph-bounded versus independently queued service lifetime. */
    enum class MappedTransferServiceRun : std::uint8_t
    {
        CapturedInterval, ///< Progress until the primary graph closes the interval.
        /**
         * Like CapturedInterval, but retire as soon as no published command is outstanding.
         * A resident kernel delays every kernel launched beside it, which a short decode
         * graph with hundreds of launches pays for every token. Work published after the
         * retirement is served by the next graph, or by a finite pass when none runs.
         */
        CapturedWhileOutstanding,
        /**
         * Visit the published inbox once, and only while no inference graph runs. The pass leaves
         * within one copy quantum after a graph starts, and the service of that graph resumes at
         * the same byte. A pass that stayed would hold a processor beside that service, and every
         * cooperative inference kernel would wait until the whole inbox is copied.
         */
        FinitePass,
    };

    /** @return Whether a graph owns the service and a lifetime word bounds it. */
    constexpr bool mappedTransferServiceIsCaptured(MappedTransferServiceRun run) noexcept
    {
        return run == MappedTransferServiceRun::CapturedInterval ||
               run == MappedTransferServiceRun::CapturedWhileOutstanding;
    }

    /** @brief Exact CTA extent of every CUDA service launch. Inference graphs leave this many processors free. */
    inline constexpr unsigned kMappedTransferServiceBlocks = 1u;

    /**
     * @brief Device-only claimant and generation ledger for one bounded inbox.
     *
     * The GPU lock is acquired by executing work, never reserved by host enqueue.
     * A queued idle submission therefore cannot exclude a resident graph worker.
     * The owner retains the lock through copying and system publication, then
     * releases it. Both graph-owned and independently queued finite passes share
     * this claim, so exactly one of them completes a generation. This array is
     * sized by physical concurrency, not permanent topology slots.
     */
    struct alignas(64) MappedTransferServiceCursor
    {
        std::uint64_t generation = 0u; ///< Inbox generation owning the cursor.
        std::uint64_t copied_bytes = 0u; ///< Completion extent of the generation.
        std::uint64_t command_bytes = 0u; ///< Immutable extent of this generation.
        std::uint32_t claimed = 0u; ///< Device-scope exclusive claimant word.
        std::uint32_t reserved0 = 0u;
        std::uint64_t active_nanoseconds = 0u; ///< Sum of actual claimant intervals, excluding idle gaps.
        std::uint64_t reserved[3] = {};
    };

    static_assert(sizeof(MappedTransferServiceCursor) == 64u);
    static_assert(std::is_trivially_copyable_v<MappedTransferServiceCursor>);

    /**
     * @brief Host-authored immutable transfer request for one permanent lane slot.
     *
     * The owner writes every field except @ref generation, then release-stores
     * a positive generation. The GPU system-acquires that word before reading
     * the remaining fields. Generation-bound identity words and exact bitwise
     * complements make every address/count field self-validating, so even a
     * broken platform-coherence observation is rejected before dereferencing a
     * process-local address. A slot cannot be reused until its matching
     * completion has been acquired by the owner. Keeping this record on its own
     * cache-line-aligned extent prevents device completion traffic from
     * contending with the next host publication. The larger parameter envelope
     * authenticates conversion metadata under the same generation as the copy.
     */
    struct alignas(64) MappedTransferProgressCommand
    {
        /** Magic XOR the low generation bits; validates the release word. */
        std::uint32_t generation_magic =
            mappedTransferProgressGenerationMagic(0u);
        /** Version XOR the high generation bits; validates the release word. */
        std::uint32_t generation_version =
            mappedTransferProgressGenerationVersion(0u);
        /** Published last; zero means that this slot has never been armed. */
        std::uint64_t generation = 0u;
        /** Process-local source address in this GPU's address space. */
        std::uint64_t source_address = 0u;
        /** Process-local destination address in this GPU's address space. */
        std::uint64_t destination_address = 0u;
        /** Positive bytes, bounded by the epoch's immutable maximum. */
        std::uint64_t bytes = 0u;
        /** Exact complement checked before the source can be dereferenced. */
        std::uint64_t source_complement = ~std::uint64_t{0u};
        /** Exact complement checked before the destination can be dereferenced. */
        std::uint64_t destination_complement = ~std::uint64_t{0u};
        /** Exact complement checked before the byte count can be consumed. */
        std::uint64_t bytes_complement = ~std::uint64_t{0u};
        /**
         * Immutable transform parameters. Word zero starts with the typed work
         * kind; zero-filled parameters denote an ordinary byte copy. Integer
         * words preserve the complete object representation across host/device
         * snapshots, including any padding in the typed parameter structure.
         */
        std::uint64_t work[kMappedTransferWorkWords] = {};
        /** Exact complements authenticate every parameter before a GPU dereference. */
        std::uint64_t work_complements[kMappedTransferWorkWords] = {
            ~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull,
            ~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull, ~0ull};
    };

    /**
     * @brief Device-resident snapshot consumed by one retained graph replay.
     *
     * A claim kernel copies one command into ordinary device memory before the
     * payload kernel runs.  The host may consequently inspect only the separate
     * completion record without racing a device reread of mutable command pages.
     */
    struct alignas(64) MappedTransferProgressClaim
    {
        std::uint32_t generation_magic = 0u;
        std::uint32_t generation_version = 0u;
        std::uint64_t generation = 0u;
        std::uint64_t source_address = 0u;
        std::uint64_t destination_address = 0u;
        std::uint64_t bytes = 0u;
        std::uint64_t source_complement = 0u;
        std::uint64_t destination_complement = 0u;
        std::uint64_t bytes_complement = 0u;
    };

    /**
     * @brief Device-authored system-visible result for one command generation.
     *
     * The payload kernel writes status and byte count, executes a system-scope
     * fence, and publishes @ref completed_generation last.  A host acquire load
     * of that generation therefore covers the complete copied byte range and
     * both diagnostic fields.
     */
    struct alignas(64) MappedTransferProgressCompletion
    {
        /** Published last; monotonically matches a completed command. */
        std::uint64_t completed_generation = 0u;
        /** Exact bytes copied, or zero when @ref error is non-zero. */
        std::uint64_t completed_bytes = 0u;
        std::uint32_t error = static_cast<std::uint32_t>(
            MappedTransferProgressError::None);
        std::uint32_t reserved0 = 0u;
        /** GPU-measured active work, excluding time between graph intervals. */
        std::uint64_t device_active_nanoseconds = 0u;
        std::uint64_t reserved[4] = {};
    };

    /**
     * @brief Host publication counts behind the records of one service inbox.
     *
     * The owner increments `published` after release-storing a command's generation.
     * An idle graph-owned worker polls these words alone. Reading every inbox over
     * PCIe instead measurably slows the inference graph that it accompanies.
     */
    struct alignas(64) MappedTransferServiceDoorbell
    {
        std::uint64_t published = 0u; ///< Commands published so far, over all inboxes.
        std::uint64_t retired = 0u;   ///< Commands whose receipt the owner has acquired.
        std::uint64_t reserved[6] = {};
    };

    /** @return Mapped bytes of @p capacity commands, their completions and the doorbell behind them. */
    constexpr std::size_t mappedTransferServiceInboxBytes(std::size_t capacity) noexcept
    {
        return capacity * (sizeof(MappedTransferProgressCommand) + sizeof(MappedTransferProgressCompletion)) +
               sizeof(MappedTransferServiceDoorbell);
    }

    static_assert(sizeof(MappedTransferServiceDoorbell) == 64u);
    static_assert(sizeof(MappedTransferProgressCommand) == 320u);
    static_assert(sizeof(MappedTransferProgressClaim) == 64u);
    static_assert(sizeof(MappedTransferProgressCompletion) == 64u);
    static_assert(alignof(MappedTransferProgressCommand) == 64u);
    static_assert(alignof(MappedTransferProgressClaim) == 64u);
    static_assert(alignof(MappedTransferProgressCompletion) == 64u);
    static_assert(std::is_trivially_copyable_v<
                  MappedTransferProgressCommand>);
    static_assert(std::is_trivially_copyable_v<
                  MappedTransferProgressClaim>);
    static_assert(std::is_trivially_copyable_v<
                  MappedTransferProgressCompletion>);
} // namespace llaminar2
