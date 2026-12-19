/**
 * @file DeepSeekV4SpeculativeBankGeometry.h
 * @brief Checked addressing of target attention banks during one exact DSpark verifier leaf.
 *
 * Ordinary committed storage is borrowed read-only until the accepted prefix is
 * known. The position and pool-row coordinates in this header are the original
 * model coordinates, never a new counter or a mirrored frontier. CUDA callers
 * construct a frame from the device controller; CPU callers use its host owner.
 */
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_DSV4_SPEC_HD __host__ __device__ inline
#else
#define LLAMINAR_DSV4_SPEC_HD inline
#endif

namespace llaminar2::deepseek4
{
/** @brief Half-open range of original positions or pool rows, not allocation capacity. */
struct DeepSeekV4VerifierRange
{
    int begin = 0;
    int end = 0;
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD int size() const noexcept { return end - begin; }
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD bool contains(int x) const noexcept { return x >= begin && x < end; }
};

/** @brief Every valid read uses exactly one authority for its row. */
enum class DeepSeekV4VerifierBank : std::uint8_t { Invisible, Committed, Pending };

/** @brief Offset in the selected original bank's own stride. */
struct DeepSeekV4VerifierRowAddress
{
    DeepSeekV4VerifierBank bank = DeepSeekV4VerifierBank::Invisible;
    int row = -1;
};

/** @brief Physically distinct packed and FP32 target outputs surviving reuse of layer scratch. */
enum class DeepSeekV4PendingBank : std::uint8_t
{
    Raw,
    AttentionPool,
    IndexerPool,
    AttentionKV,
    AttentionScoreWithAPE,
    IndexerKV,
    IndexerScoreWithAPE,
    Count
};

/** @brief Contiguous native records to publish from pending storage into committed backing. */
struct DeepSeekV4VerifierCopyRun
{
    int sourceRow = 0;
    int destinationRow = 0;
    int rows = 0;
};

/** @brief A contiguous pool range or at most two ring runs across one physical wrap. */
struct DeepSeekV4VerifierCopyRuns
{
    DeepSeekV4VerifierCopyRun first;
    DeepSeekV4VerifierCopyRun second;
};

/** @brief Device-copyable state coordinates of a fixed-width verifier launch. */
class DeepSeekV4VerifierFrame
{
public:
    /**
     * @brief Bind original frontier to the exact admitted input width (anchor and proposals).
     * @param frontier Number of committed target input rows before this launch.
     * @param rows Exact number of input rows processed by the selected leaf.
     * @param contextLimit Authoritative request context capacity.
     * @param window Original causal raw-ring width in target rows.
     * @return Invalid frame on illegal geometry; checked before any buffer dereference.
     */
    [[nodiscard]] static LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierFrame fromFrontier(
        int frontier, int rows, int contextLimit, int window) noexcept
    {
        if (frontier < 0 || frontier > contextLimit || rows <= 0 || rows > contextLimit - frontier || window <= 1)
            return DeepSeekV4VerifierFrame(0, 0, 0);
        return DeepSeekV4VerifierFrame(frontier, rows, window);
    }

    /** @return True only for a legal nonempty leaf; an empty transaction launches no verifier. */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD bool valid() const noexcept { return rows_ > 0; }
    /** @return Immutable original positions in the leaf, including its anchor. */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierRange inputs() const noexcept
    {
        return {frontier_, frontier_ + rows_};
    }
    /** @return Original physical raw-ring slot count, independent of tentative width. */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD int rawWindow() const noexcept { return window_; }

    /** @return Serial-visible raw positions, in ascending chronological order, for one verifier row. */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierRange rawPositions(int query) const noexcept
    {
        if (!inputs().contains(query)) return {};
        return {query >= window_ - 1 ? query - (window_ - 1) : 0, query + 1};
    }

    /** @return True when an accepted prefix is legal for these tentative inputs, including discard. */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD bool admitsCommit(int rows) const noexcept
    {
        return valid() && rows >= 0 && rows <= rows_;
    }

    /**
     * @brief Map a visible raw key of one query to its immutable committed ring or staged chunk.
     * @param query Absolute position of one verifier input.
     * @param position Absolute candidate key position.
     * @return Typed address; stale, future, or non-window rows are invisible.
     */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierRowAddress raw(int query, int position) const noexcept
    {
        if (!inputs().contains(query) || position < 0 || position > query || query - position >= window_)
            return {};
        return position < frontier_ ? DeepSeekV4VerifierRowAddress{DeepSeekV4VerifierBank::Committed, position % window_}
                                    : DeepSeekV4VerifierRowAddress{DeepSeekV4VerifierBank::Pending, position - frontier_};
    }

    /**
     * @brief Map one main or indexer pool row visible to the serial query.
     * @details A verifier may read a newly completed row from pending storage,
     * but must never read a rejected/future pool row from either owner.
     */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierRowAddress pool(int ratio, int query, int row) const noexcept
    {
        if (!compresses(ratio) || !inputs().contains(query) || row < 0 || row >= (query + 1) / ratio)
            return {};
        const int base = frontier_ / ratio;
        return row < base ? DeepSeekV4VerifierRowAddress{DeepSeekV4VerifierBank::Committed, row}
                          : DeepSeekV4VerifierRowAddress{DeepSeekV4VerifierBank::Pending, row - base};
    }

    /**
     * @brief Read original projected KV/gate data for the newly completed pool row.
     * @details The first CSA block has no preceding block; later CSA rows read
     * the previous four positions plus their own. HCA reads only its own block.
     * Carried FP32 inputs come from the original 2*ratio ring and current rows
     * from the pending projections of this leaf.
     */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierRowAddress compressorInput(
        int ratio, int completedPoolRow, int position) const noexcept
    {
        if (!compresses(ratio) || !pendingPoolRows(ratio, rows_).contains(completedPoolRow)) return {};
        const int first = completedPoolRow * ratio;
        const int firstRead = ratio == 4 && first > 0 ? first - ratio : first;
        if (position < firstRead || position >= first + ratio) return {};
        return position < frontier_ ? DeepSeekV4VerifierRowAddress{DeepSeekV4VerifierBank::Committed, position % (2 * ratio)}
                                    : DeepSeekV4VerifierRowAddress{DeepSeekV4VerifierBank::Pending, position - frontier_};
    }

    /** @return Original pool rows emitted by this prefix, packed relative to the leaf's pool base. */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierRange pendingPoolRows(int ratio, int committed) const noexcept
    {
        if (!admitsCommit(committed) || !compresses(ratio)) return {};
        return {frontier_ / ratio, (frontier_ + committed) / ratio};
    }

    /** @return Pending positions whose writes survive publication into the original raw window. */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierRange rawWrites(int committed) const noexcept
    {
        return survivingWrites(committed, window_);
    }

    /** @return Pending positions whose FP32 writes survive into the original serial compressor ring. */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierRange carryWrites(int ratio, int committed) const noexcept
    {
        return compresses(ratio) ? survivingWrites(committed, 2 * ratio) : DeepSeekV4VerifierRange{};
    }

    /**
     * @brief Derive physical publication runs for one accepted prefix and native bank.
     * @details Pool source rows are compact relative to the original frontier.
     * A recycled ring slot is written exactly once, by its newest accepted row.
     * No copy can name a row from the rejected suffix, even across ring wrap.
     */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierCopyRuns copyRuns(
        DeepSeekV4PendingBank bank, int ratio, int committed) const noexcept
    {
        if (!admitsCommit(committed) || committed == 0) return {};
        switch (bank)
        {
        case DeepSeekV4PendingBank::Raw:
            return splitRing(rawWrites(committed), window_);
        case DeepSeekV4PendingBank::IndexerPool:
            if (ratio != 4) return {};
            [[fallthrough]];
        case DeepSeekV4PendingBank::AttentionPool:
        {
            const auto selected = pendingPoolRows(ratio, committed);
            return {{0, selected.begin, selected.size()}, {}};
        }
        case DeepSeekV4PendingBank::IndexerKV:
        case DeepSeekV4PendingBank::IndexerScoreWithAPE:
            if (ratio != 4) return {};
            [[fallthrough]];
        case DeepSeekV4PendingBank::AttentionKV:
        case DeepSeekV4PendingBank::AttentionScoreWithAPE:
            return compresses(ratio) ? splitRing(carryWrites(ratio, committed), 2 * ratio)
                                     : DeepSeekV4VerifierCopyRuns{};
        case DeepSeekV4PendingBank::Count:
            return {};
        }
        return {};
    }

private:
    /** @brief Prevent callers from bypassing the original coordinate checks. */
    LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierFrame(int frontier, int rows, int window) noexcept
        : frontier_(frontier), rows_(rows), window_(window) {}

    /** @return Whether this layer exposes the existing CSA or HCA compressor. */
    [[nodiscard]] static LLAMINAR_DSV4_SPEC_HD bool compresses(int ratio) noexcept { return ratio == 4 || ratio == 128; }

    /** @return Only final writes to each physical slot of a ring, in original position order. */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierRange survivingWrites(int committed, int slots) const noexcept
    {
        if (!admitsCommit(committed)) return {};
        const int count = committed < slots ? committed : slots;
        return {frontier_ + committed - count, frontier_ + committed};
    }

    /** @return Exact physical runs for surviving positions in a valid ring. */
    [[nodiscard]] LLAMINAR_DSV4_SPEC_HD DeepSeekV4VerifierCopyRuns splitRing(
        DeepSeekV4VerifierRange writes, int slots) const noexcept
    {
        const int offset = writes.begin % slots;
        const int contiguous = slots - offset;
        const int first = writes.size() < contiguous ? writes.size() : contiguous;
        return {{writes.begin - frontier_, offset, first}, {writes.begin + first - frontier_, 0, writes.size() - first}};
    }

    int frontier_, rows_, window_;
};
} // namespace llaminar2::deepseek4

#undef LLAMINAR_DSV4_SPEC_HD
