/** @file PeerPushBank.h
 * @brief A bulk BF16 sum of two participants whose transport runs inside the two adjacent megakernels.
 *
 * The producer stores every finished tile in its own bank and in the receive bank of its peer. The next kernel of the peer adds both
 * partial results. Compared with a separate collective the transfer overlaps the producer's last phase.
 *
 * No storage is added. The receive bank is the unused trailing half of an FP32 capacity bank whose packed BF16 sum fills only the leading half.
 * Its address travels in a spare word of the sender's first progress line. The line belongs to one writer. The CUDA collectives keep their
 * epoch in word 0 and the acknowledgement of a broadcast in word 1, so the address needs a word of its own: it has to outlive every broadcast.
 * The exchange takes one epoch of progress lane zero, so it may follow or precede any other form of the peer push.
 *
 * Consecutive sums share the one receive bank. Before its first store a producer reads the progress word of the peer in the peer's own storage
 * and waits until the peer has retired the preceding exchange. That retirement depends only on data that has already been sent.
 */
#pragma once
#include "collective/PeerPushReduction.h"
#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_BANK_HD __host__ __device__
#else
#define LLAMINAR_BANK_HD
#endif
namespace llaminar2 {
struct PeerPushBank {
    /** The transfer needs a receive bank per peer. The spare half of the capacity bank holds exactly one. */
    static constexpr int participants = 2;
    /** Word of the progress line that no CUDA collective writes. */
    static constexpr std::size_t address_word = PeerPushLayout::flag_stride - 1u;
    static_assert(address_word > PeerPushLayout::acknowledgement_word);

    /** @return First progress line that @p writer owns inside the flag storage of any participant. */
    LLAMINAR_BANK_HD static constexpr std::size_t line(const PeerPushLayout &layout, int writer) noexcept
    { return std::size_t(writer) * layout.blocks * PeerPushLayout::flag_stride; }
};

/** @brief Operands that both kernels embed. An inactive binding leaves the sum to the declared collective. */
struct PeerPushBankBinding {
    PeerPushBinding peer{};
    std::uint16_t *receive = nullptr; ///< This participant's receive bank, [rows][columns] of the peer's partial result.
    LLAMINAR_BANK_HD constexpr bool active() const noexcept { return receive != nullptr; }
};
}
#undef LLAMINAR_BANK_HD
