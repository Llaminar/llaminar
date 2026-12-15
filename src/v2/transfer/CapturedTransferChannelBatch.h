/**
 * @file CapturedTransferChannelBatch.h
 * @brief Bounded native argument packet for independent original channel endpoints.
 *
 * This packet owns no allocation, cursor, progress or live count. TransferEngine
 * validates retained bindings before constructing it. Three entries bound native
 * kernel argument storage; larger exchanges use successive complete packets.
 * Each entry keeps its original protocol and endpoint-local copy coordinates.
 */
#pragma once
#include "CapturedTransferChannelProtocol.h"

namespace llaminar2
{
    /** @brief One original message plus its exact immutable copy aliases. */
    struct CapturedTransferChannelBatchEntry
    {
        CapturedTransferChannelDeviceBinding binding;
        void *destination = nullptr;
        const void *source = nullptr;
        unsigned copy_blocks = 0; ///< Backend-owned cold geometry, never a live extent.
        bool vector_aligned = false; ///< Frozen alias alignment, not count alignment.
    };

    /** @brief Stack/native-argument packet, retained by native graph recording by value. */
    struct CapturedTransferChannelBatch
    {
        static constexpr unsigned kCapacity = 3;
        CapturedTransferChannelBatchEntry entries[kCapacity]{};
        unsigned count = 0;

        /** @return Whether every active entry names a distinct same-role original endpoint. */
        [[nodiscard]] constexpr bool valid() const noexcept
        {
            if (!count || count > kCapacity) return false;
            for (unsigned i = 0; i < count; ++i)
            {
                const auto &entry = entries[i];
                if (!entry.binding.valid() || !entry.destination || !entry.source ||
                    entry.binding.skip_if_device_word_nonzero != nullptr ||
                    entry.binding.role != entries[0].binding.role) return false;
                for (unsigned j = 0; j < i; ++j)
                    if (entry.binding.cursor == entries[j].binding.cursor ||
                        entry.binding.control == entries[j].binding.control) return false;
            }
            return true;
        }
    };
    static_assert(std::is_trivially_copyable_v<CapturedTransferChannelBatch>);
    // Leave ample space under the CUDA/HIP common 4 KiB kernel-argument bound.
    static_assert(sizeof(CapturedTransferChannelBatch) < 3072);

    /** @brief One 4-byte-aligned field inside a single packed CapturedTransferChannel message. */
    struct CapturedTransferPackedField
    {
        void *device_bytes = nullptr;     ///< Local GPU source (Producer) or destination (Consumer) field pointer.
        std::uint32_t payload_offset = 0; ///< Contiguous byte offset in the channel mapped payload slot.
        std::uint32_t bytes = 0;          ///< Exact field byte length (positive, 4-byte aligned).
    };

    /**
     * @brief Bounded single-channel scatter/gather packet collapsing multiple small fields into 1 RTT.
     *
     * Used by `PipelineMetadataExchange` so `Verifier` (3 fields), `CommittedState` (4 fields),
     * `CommittedStateWithMoERounds` (7 fields), and `Condition` (3 fields) cross the cross-NUMA
     * `CapturedTransferChannel` in 1 fused kernel launch and 1 system-scope acquire/publish RTT
     * instead of 3–7 serialized launches/RTTs, without allocating any staging buffer.
     */
    struct CapturedTransferPackedMessage
    {
        static constexpr unsigned kMaxFields = 8;
        CapturedTransferChannelDeviceBinding binding{};
        void *mapped_payload = nullptr;
        CapturedTransferPackedField fields[kMaxFields]{};
        unsigned field_count = 0;

        /** @return Whether the binding, mapped payload, and contiguous 4-byte-aligned fields are valid. */
        [[nodiscard]] constexpr bool valid() const noexcept
        {
            if (!binding.valid() || binding.extent_source != CapturedTransferExtentSource::FixedMessage ||
                binding.source_slice != nullptr || binding.skip_if_device_word_nonzero != nullptr || !mapped_payload ||
                field_count == 0 || field_count > kMaxFields ||
                binding.message.bytes == 0 || (binding.message.bytes % sizeof(std::uint32_t)) != 0)
                return false;
            std::uint64_t expected_offset = 0;
            for (unsigned i = 0; i < field_count; ++i)
            {
                const auto &f = fields[i];
                if (!f.device_bytes || f.bytes == 0 || (f.bytes % sizeof(std::uint32_t)) != 0 ||
                    f.payload_offset != expected_offset)
                    return false;
                expected_offset += f.bytes;
            }
            return expected_offset == binding.message.bytes;
        }
    };
    static_assert(std::is_trivially_copyable_v<CapturedTransferPackedMessage>);
    static_assert(sizeof(CapturedTransferPackedMessage) < 1024);
}
