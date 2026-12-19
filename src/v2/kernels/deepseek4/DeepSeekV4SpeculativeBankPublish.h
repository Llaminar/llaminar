/**
 * @file DeepSeekV4SpeculativeBankPublish.h
 * @brief Join all tentative target banks through one retained, device-sized publication.
 *
 * The controller supplies the executed verifier width and accepted prefix on
 * the owning device. Immutable arena descriptors borrow the original physical
 * banks; schedule storage belongs to the serial graph family and never holds
 * target values. No host observes a frontier, acceptance count, or live grid.
 */
#pragma once

#include "DeepSeekV4SpeculativeBankGeometry.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace llaminar2::deepseek4
{
inline constexpr unsigned kDeepSeekV4VerifierBankCopyTileWords = 128;
/** @brief One CUDA control/work pair covers the entire joined accepted-bank publication. */
inline constexpr std::size_t kDeepSeekV4CUDAVerifierBankPublicationSites = 1u;

/** @brief Cold bounds shared by descriptor validation and the retained commit operation. */
struct DeepSeekV4VerifierPublicationGeometry
{
    int contextLimit;       ///< Admitted request context, independent of the draft's RoPE envelope.
    int rawWindow;          ///< Original target causal window; never the pending width.
    int maxVerifierRows;    ///< Largest retained child including its initial input.
};

/** @brief One active bank region on the original participant. Zero-capacity banks have no descriptor. */
struct DeepSeekV4VerifierBankDescriptor
{
    DeepSeekV4PendingBank bank;
    int ratio;                  ///< Original layer's compression cadence, also for its raw ring.
    int wordsPerRecord;         ///< Packed metadata and padding are part of the native record.
    int pendingCapacityRows;
    int committedCapacityRows;
    const std::uint32_t *pending; ///< Read-only tentative interval, not a capacity transfer extent.
    std::uint32_t *committed;     ///< Borrowed original state; only the publisher may write these records now.
};

/** @brief Exclusive scratch per descriptor; endBlock is the exclusive compact grid offset. */
struct DeepSeekV4VerifierBankScheduleEntry
{
    DeepSeekV4VerifierCopyRuns runs;
    std::uint32_t endBlock;
};
static_assert(std::is_trivially_copyable_v<DeepSeekV4VerifierBankDescriptor>);
static_assert(std::is_trivially_copyable_v<DeepSeekV4VerifierBankScheduleEntry>);

/** @brief Typed native device operands for the entire accepted target prefix. */
struct DeepSeekV4CUDACommitBanks
{
    DeepSeekV4VerifierPublicationGeometry geometry;
    int bankCount;                                  ///< Cold admitted table extent, not the copy grid.
    const DeepSeekV4VerifierBankDescriptor *banks;  ///< Device copy of the validated immutable table.
    DeepSeekV4VerifierBankScheduleEntry *schedule;  ///< Exactly one disjoint scratch entry per descriptor.
    const std::int32_t *originalFrontier;           ///< Original pre-transaction frontier; never written here.
    const std::int32_t *verifierRows;               ///< Actual executed child width, not a response token count.
    const std::int32_t *acceptedInputRows;          ///< Transaction receipt including accepted anchor, if any.
};

/**
 * @brief Authenticate the cold host view before publishing its table to the owning device.
 * @param geometry Original owner geometry, exactly matching the retained operation.
 * @param banks One entry for each actual bank region of the participant, no empty intervals.
 * @throws std::invalid_argument For invalid shapes, aliased intervals or non-native alignment.
 * @throws std::overflow_error If the largest admitted live launch exceeds CUDA grid limits.
 * @details Validation does not materialize anything. Both the immutable table
 * and the schedule contribute named typed arena roots to physical admission.
 */
inline void validateDeepSeekV4VerifierBankDescriptors(DeepSeekV4VerifierPublicationGeometry geometry,
    std::span<const DeepSeekV4VerifierBankDescriptor> banks)
{
    const auto require = [](bool ok, const char *why) { if (!ok) throw std::invalid_argument(why); };
    require(geometry.rawWindow > 1 && geometry.maxVerifierRows > 0 && geometry.maxVerifierRows <= geometry.contextLimit &&
            !banks.empty() && banks.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
            "DeepSeek-V4 verifier commit has invalid original geometry or an empty descriptor table");
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> intervals;
    intervals.reserve(2 * banks.size());
    const auto interval = [&](const std::uint32_t *p, int rows, int columns) {
        const auto begin = reinterpret_cast<std::uintptr_t>(p);
        const auto bytes = static_cast<std::uint64_t>(rows) * columns * sizeof(std::uint32_t);
        require(p && begin % alignof(std::uint32_t) == 0 && bytes <= std::numeric_limits<std::uintptr_t>::max() - begin,
                "DeepSeek-V4 verifier commit has an invalid native address or bank extent");
        intervals.emplace_back(begin, begin + bytes);
    };
    std::uint64_t maximumTiles = 0;
    for (const auto &bank : banks)
    {
        using B = DeepSeekV4PendingBank;
        require(bank.bank < B::Count && (bank.ratio == 0 || bank.ratio == 4 || bank.ratio == 128) &&
                bank.wordsPerRecord > 0 && (bank.bank == B::Raw || bank.ratio != 0),
                "DeepSeek-V4 verifier commit names a foreign bank kind or cadence");
        const bool indexer = bank.bank == B::IndexerPool || bank.bank == B::IndexerKV || bank.bank == B::IndexerScoreWithAPE;
        require(!indexer || bank.ratio == 4, "DeepSeek-V4 verifier commit has no original indexer at this cadence");
        const bool pool = bank.bank == B::AttentionPool || bank.bank == B::IndexerPool;
        const int committed = bank.bank == B::Raw ? geometry.rawWindow : pool ? geometry.contextLimit / bank.ratio : 2 * bank.ratio;
        const int pending = pool ? std::min(committed, 1 + (geometry.maxVerifierRows - 1) / bank.ratio) : geometry.maxVerifierRows;
        require(pending > 0 && bank.pendingCapacityRows == pending && bank.committedCapacityRows == committed,
                "DeepSeek-V4 verifier commit bank differs from admitted capacity or is absent");
        interval(bank.pending, pending, bank.wordsPerRecord);
        interval(bank.committed, committed, bank.wordsPerRecord);
        const auto words = static_cast<std::uint64_t>(std::min(pending, committed)) * bank.wordsPerRecord;
        maximumTiles += 1 + (words - 1) / kDeepSeekV4VerifierBankCopyTileWords;
        if (maximumTiles > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
            throw std::overflow_error("DeepSeek-V4 verifier bank commit exceeds the native CUDA grid limit");
    }
    std::ranges::sort(intervals);
    for (std::size_t i = 1; i < intervals.size(); ++i)
        require(intervals[i - 1].second <= intervals[i].first, "DeepSeek-V4 verifier commit regions overlap across owners");
}

/**
 * @brief Record one exact device-sized copy fragment in the owning CUDA graph.
 * @param args Cold authenticated native addresses and original controller operands.
 * @param exactStream Non-null non-default stream belonging to the parent capture.
 * @pre The original pending producers and decision reducer order this fragment.
 * @pre Immutable descriptors were validated before admission and published on this timeline.
 * @details The first CTA schedules only surviving ring writes and completed pool
 * records. The work node has exactly those CTA tiles and is disabled for an
 * empty prefix. The parent joins this fragment and draft context publication
 * before advancing the canonical logical frontier once.
 */
void runCUDADeepSeekV4SpeculativeBankPublish(const DeepSeekV4CUDACommitBanks &args, void *exactStream);
} // namespace llaminar2::deepseek4
