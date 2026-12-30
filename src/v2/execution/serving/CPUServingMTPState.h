/**
 * @file CPUServingMTPState.h
 * @brief Request-owned pending main hidden rows of the pooled CPU MTP route.
 *
 * Ownership. The predictor's shifted history pairs a main hidden state with
 * the token that follows it. That token is known only after the session
 * decides, so the hidden rows of a seat's latest main forward whose
 * successor is still unknown wait here: the final row of a prompt chunk, or
 * every row of a verifier forward (trimmed to the accepted rows when the
 * verifier settles). They belong to the request on that seat and survive the
 * forwards of other requests that run in between.
 *
 * The rows are fixed-size per seat and do not grow with the context, so they
 * are not paged. The bank claims its exact bytes as the
 * `PhysicalMemoryOwner::RecurrentCheckpointState` line (MTP rollback state)
 * before allocating; the planner prices the same `physicalBytes()`.
 * `resetSeat()` drops a seat's rows when its request retires, so a later
 * request never inherits them.
 */
#pragma once

#include "execution/mtp/MTPShiftedCacheOrigin.h"
#include "execution/serving/JoinedServingSeatState.h"
#include "planning/PhysicalMemoryAuthority.h"

#include <cstddef>
#include <span>
#include <vector>

namespace llaminar2
{
    /** @brief Exact geometry of the pooled serving MTP state bank. */
    struct CPUServingMTPGeometry
    {
        int seats = 0;          ///< Concurrent serving seats.
        int verifier_rows = 0;  ///< Fed token plus the admitted maximum draft depth.
        int residual_width = 0; ///< Main hidden width the predictor consumes.
        /** The predictor also sees a pair of a zero hidden row and the first token. */
        MTPShiftedCacheOrigin origin = MTPShiftedCacheOrigin::SuccessorPairsOnly;

        /** @return Whether the pair of every token is in the shifted history once the token is in the main one. */
        bool zeroStart() const noexcept { return origin == MTPShiftedCacheOrigin::VisibleZeroHiddenTokenZero; }

        /** @return FP32 elements of one seat's pending hidden rows. */
        std::size_t pendingElements() const;
        /** @return Exact physical bytes of the whole bank (all seats). */
        std::size_t physicalBytes() const;
        /** @throws std::invalid_argument For non-positive geometry. */
        void validate() const;
    };

    /** @brief Per-seat pending main hidden rows (see the file header). */
    class CPUServingMTPState final
    {
    public:
        /**
         * @brief Claim and allocate every seat's rows.
         * @param geometry Exact admitted geometry.
         * @param device CPU participant.
         * @param authority Rank-local authority; the claim must fit the priced line.
         */
        CPUServingMTPState(const CPUServingMTPGeometry &geometry, DeviceId device,
                           PhysicalMemoryAuthority &authority);
        CPUServingMTPState(const CPUServingMTPState &) = delete;
        CPUServingMTPState &operator=(const CPUServingMTPState &) = delete;

        /** @return The admitted geometry. */
        const CPUServingMTPGeometry &geometry() const noexcept { return geometry_; }

        /**
         * @brief Replace a seat's pending hidden rows with consecutive rows.
         * @param seat Serving seat.
         * @param source Row-major FP32 rows of the residual width.
         * @throws std::invalid_argument For a foreign seat, a partial row or more rows than verifier_rows.
         */
        void setPending(int seat, std::span<const float> source);
        /**
         * @brief Keep only the first @p rows pending rows of a seat.
         * @throws std::invalid_argument For more rows than are pending.
         */
        void keepPending(int seat, int rows);
        /** @return The seat's pending rows (row-major); empty when none are held. */
        std::span<const float> pending(int seat) const;
        /** @return Number of pending rows of the seat. */
        int pendingRows(int seat) const;

        /** @brief Give the seat what waits before the first token: a zero row, or nothing. */
        void resetSeat(int seat);
        /** @return The first waiting row of every seat, to be saved and restored with the rest of a seat's state. */
        ServingSeatPiece waitingRow() noexcept;

    private:
        /** @throws std::invalid_argument For a seat outside the admitted range. */
        std::size_t checkedSeat(int seat) const;

        // Declared first: destroyed last, after the storage below is freed.
        PhysicalMemoryAllocationLease lease_;
        CPUServingMTPGeometry geometry_;
        std::vector<float> pending_;
        std::vector<int> pending_rows_;
    };
} // namespace llaminar2
