/** @file PeerPushPrefix.h
 * @brief Participant-independent chunk order for a contiguous, equal-prefix collective.
 */
#pragma once
#include "collective/PeerPushReduction.h"
#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_PREFIX_HD __host__ __device__
#else
#define LLAMINAR_PREFIX_HD
#endif
namespace llaminar2 {
/** @brief Two rows per exact 4 KiB packet. Occupied rank-major banks keep
 * their admitted stride, never their capacity on the wire. A lane owns one
 * pair of inbox slots across all invocations. Its chunk stride is the common
 * peer layout width, not a local CTA count (grid sizes may differ).
 */
struct PeerPushPrefix {
    static constexpr unsigned columns = PeerPushLayout::elements_per_block / 2;
    static constexpr unsigned vectors = PeerPushLayout::threads;
    static_assert(columns % 4u == 0 && vectors * 4 == columns * 2);
    unsigned chunks;     ///< Count of complete, live two-row packets per source.
    unsigned rankStride; ///< Distance between destination banks in rows, independent of chunks.
    unsigned lanes;      ///< Common progress lanes in the owning communicator.

    LLAMINAR_PREFIX_HD constexpr unsigned usedLanes() const noexcept {
        return chunks < lanes ? chunks : lanes;
    }
    LLAMINAR_PREFIX_HD constexpr std::size_t destination(unsigned peer, unsigned chunk, unsigned tid) const noexcept {
        return std::size_t(peer) * rankStride * (columns/4u) + std::size_t(chunk) * vectors + tid;
    }
    LLAMINAR_PREFIX_HD constexpr std::size_t packet(std::uint64_t epoch, unsigned degree, unsigned sender,
                                                  unsigned lane, unsigned tid) const noexcept {
        return (((epoch & 1u) * degree + sender) * lanes + lane) * vectors + tid;
    }
    LLAMINAR_PREFIX_HD constexpr std::size_t flag(unsigned sender, unsigned lane) const noexcept {
        return (std::size_t(sender) * lanes + lane) * PeerPushLayout::flag_stride;
    }
    LLAMINAR_PREFIX_HD constexpr std::size_t payload(unsigned degree) const noexcept {
        return std::size_t(chunks) * vectors * 16u * (degree - 1u);
    }
    LLAMINAR_PREFIX_HD constexpr std::size_t metadata(unsigned degree) const noexcept {
        return std::size_t(chunks) * sizeof(std::uint64_t) * (degree - 1u);
    }
};

/** @brief Bound operands of a graph-visible equal-prefix allgather. The source and
 * destination must not alias. Optional counters measure bytes per sender, excluding
 * the local copy. No operand owns, allocates or resets communication storage.
 */
struct PeerPushPrefixBinding {
    PeerPushBinding binding{};
    std::int32_t *rankMajor = nullptr;
    unsigned long long *payload = nullptr;
    unsigned long long *metadata = nullptr;
};
}
#undef LLAMINAR_PREFIX_HD
