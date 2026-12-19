/**
 * @file MoEOverlayHostedDispatchRows.h
 * @brief Device-owned directory for writing only CPU-demanded hidden rows.
 *
 * The directory is transient device scratch. It maps selected CTA ordinals to
 * original token coordinates, not to CPU participants or to a second placement
 * table. Only payload bytes and the original dispatch ticket's metadata are
 * published to mapped pages; no replay scheduling state crosses that boundary.
 */
#pragma once

#include "MoEOverlaySharedDispatchSelection.h"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_HOSTED_DISPATCH_HD __host__ __device__
#else
#define LLAMINAR_HOSTED_DISPATCH_HD
#endif

namespace llaminar2
{
    /**
     * @brief Pack immutable CPU membership and bulk row-directory scratch in one admitted device buffer.
     *
     * Capacity is setup-only accounting. Neither the directory's publication
     * nor the payload's native grid use this capacity as a live extent.
     */
    struct MoEOverlayHostedDispatchStorageLayout
    {
        std::size_t membership_bytes = 0u; ///< Original roster prefix.
        std::size_t directory_bytes = 0u;  ///< Device-only count followed by original row coordinates.

        /**
         * @brief Compute the exact typed BOM shared by the planner, owner and fixture.
         * @param members Positive original CPU member count.
         * @param capacity Admitted maximum rows of the shared native owner.
         * @return Immutable field sizes (zero directory for an exact one-row owner).
         */
        [[nodiscard]] static constexpr MoEOverlayHostedDispatchStorageLayout forGeometry(
            std::uint32_t members, std::int32_t capacity) noexcept
        {
            static_assert(sizeof(std::size_t) >= sizeof(std::uint64_t));
            static_assert(alignof(MoEOverlaySharedDispatchTarget) >= alignof(std::int32_t));
            return {static_cast<std::size_t>(members) * sizeof(MoEOverlaySharedDispatchTarget),
                    capacity > 1 ? (static_cast<std::size_t>(capacity) + 1u) * sizeof(std::int32_t) : 0u};
        }

        /** @return Minimum required logical device bytes, before native allocation alignment. */
        [[nodiscard]] constexpr std::size_t bytes() const noexcept
        { return membership_bytes + directory_bytes; }
    };

    /**
     * @brief Captured row-copy operands for one existing mapped dispatch ticket.
     *
     * CPU consumers retain their original token coordinate, so this operation
     * writes selected *physical* rows rather than exposing the CUDA directory.
     * A stale hole in the ticket is not a readable row. The same acquired
     * placement is used for producer selection and CPU route construction.
     */
    struct MoEOverlayHostedDispatchRows
    {
        const float *source = nullptr;       ///< Device source activation matrix.
        float *destination = nullptr;        ///< Mapped alias from the original ticket owner.
        std::int32_t *selected = nullptr;     ///< First word is live count, followed by selected original rows.
        std::int32_t capacity = 0;            ///< Admitted physical rows, not launch extent.
        std::int32_t width = 0;               ///< Original FP32 columns per row.

        /** @return Minimum bytes for the device-only count and all admitted directory entries. */
        [[nodiscard]] LLAMINAR_HOSTED_DISPATCH_HD constexpr std::size_t directoryBytes() const noexcept
        {
            return MoEOverlayHostedDispatchStorageLayout::forGeometry(0u, capacity).directory_bytes;
        }

        /** @return Whether fixed matrix and scratch identity can be captured. */
        [[nodiscard]] LLAMINAR_HOSTED_DISPATCH_HD constexpr bool valid() const noexcept
        {
            return source && destination && (capacity == 1 || selected) && capacity > 0 && width > 0;
        }

        /**
         * @brief Validate one exact payload CTA against the selector's preceding device publication.
         * @param ordinal Payload CTA ordinal in the submitted grid.
         * @param blocks Actual submitted row grid, not the captured bucket size.
         * @return Original row, or `-1` for invalid contract (caller must fail fatally).
         */
        [[nodiscard]] LLAMINAR_HOSTED_DISPATCH_HD std::int32_t rowForCTA(
            std::uint32_t ordinal, std::uint32_t blocks) const noexcept
        {
            if (!valid() || !selected) return -1;
            const auto count = selected[0];
            if (count <= 0 || count > capacity || static_cast<std::uint32_t>(count) != blocks || ordinal >= blocks)
                return -1;
            const auto row = selected[static_cast<std::size_t>(ordinal) + 1u];
            return row >= 0 && row < capacity ? row : -1;
        }

        /**
         * @brief Copy one FP32 word without arithmetic or conversion (including signed zero).
         * @param original_row Validated row from the device directory.
         * @param column Active source/destination column owned by this thread.
         */
        LLAMINAR_HOSTED_DISPATCH_HD void copyWord(std::int32_t original_row, std::int32_t column) const noexcept
        {
            const auto offset = static_cast<std::size_t>(original_row) * width + column;
            destination[offset] = source[offset];
        }
    };

    /**
     * @brief Device ABI for the original captured GPU-to-CPU dispatch publication.
     *
     * CPU routing still consumes the original top-k metadata in slot order and
     * validates the exact residency lease. Hidden payload has sparse physical
     * addresses; the GPU-only directory is never a host protocol. The bound
     * timeline is consumed by the single-row producer itself or, for a bulk
     * grid, by the distinct existing publication edge after whole-grid completion.
     */
    struct MoEOverlayHostedDispatchPackLaunch
    {
        MoEOverlayOriginalDispatchRouteRows routes{};             ///< Original live router operands.
        MoEOverlayRoutePlacementDeviceBinding placement{};        ///< Same request-selected banks as the CPU lease.
        const MoEOverlaySharedDispatchTarget *consumers = nullptr;///< Setup-admitted original CPU membership.
        std::uint32_t consumer_count = 0u;                        ///< No fixed worker count or dense participant ids.
        MoEOverlayHostedDispatchRows hidden{};                    ///< One original mapped ticket matrix.
        float *published_experts = nullptr;                      ///< Original route slot metadata, exact live prefix.
        float *published_weights = nullptr;                      ///< Original route coefficients (no conversion).
        std::int32_t *published_live_rows = nullptr;               ///< Exact router row count observed by CPU.
        std::uint64_t *published_epoch = nullptr;                  ///< Exact request-acquired epoch.
        MoEOverlayActivationTimelinePublishDeviceBinding publication{}; ///< Original release edge.

        /** @return Whether fixed identity and all capture operands are present. */
        [[nodiscard]] LLAMINAR_HOSTED_DISPATCH_HD constexpr bool valid() const noexcept
        {
            return routes.experts && routes.weights && routes.capacity == hidden.capacity &&
                   routes.top_k > 0 && routes.model_layer >= 0 && placement.valid() &&
                   routes.expert_count == placement.expert_count && consumers && consumer_count &&
                   hidden.valid() && published_experts && published_weights && published_live_rows &&
                   published_epoch && publication.valid();
        }
    };
}

#undef LLAMINAR_HOSTED_DISPATCH_HD
